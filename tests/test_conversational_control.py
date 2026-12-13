import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from sqlite3 import OperationalError
from unittest.mock import AsyncMock, patch

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import SendDocument, SendMessage
from aiogram.types import (
    CallbackQuery,
    Chat,
    ForceReply,
    ForumTopicCreated,
    InlineKeyboardMarkup,
    Message,
    Update,
    User,
)

from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.control import PendingOperationManager
from pakko.llm.client import LLMResult, LLMUsage, ModelResponseError, OpenAIResponsesClient
from pakko.memory.repository import AnswerLink, SQLiteMemoryRepository
from pakko.memory.service import MemoryService
from pakko.request import RequestSlots
from pakko.research import ResearchService
from pakko.scheduling import ReminderService
from pakko.search.decision import SearchPolicy
from pakko.summarization.service import SummarizationService
from pakko.telegram.handlers import build_router
from pakko.tools.control import ContextualControlInterpretation, ControlInterpretation


@pytest.fixture
async def chat(tmp_path, request):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "control.db",
        enable_long_term_memory=True,
        enable_reminders=True,
        enable_scheduled_queries=True,
        scheduled_run_budget_usd=0.15,
        scheduled_daily_budget_usd=0.50,
        telegram_streaming_mode="off",
        telegram_rich_messages=False,
        user_requests_per_minute=30,
        chat_requests_per_minute=30,
    ).model_copy(update=getattr(request, "param", {}))
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), settings.openai_model)
    llm.structured_response.return_value = ControlInterpretation(
        actions=[], answer="", intent="answer", requests=[], answer_requires_actions=False
    )
    memory = MemoryService(settings, repository)
    assistant = AssistantService(
        settings, memory, llm, SummarizationService(settings, repository, llm)
    )
    dp = Dispatcher()
    pending = PendingOperationManager()
    dp.include_router(
        build_router(
            settings, assistant, repository, RequestSlots(settings), pending_operations=pending
        )
    )
    counter = 0
    sent_counter = 1000
    assistant_user = User(id=123456, first_name="Pakko", is_bot=True, username="pakkobot")
    buttons: dict[str, Message] = {}
    async with Bot("123456:placeholder") as bot:
        with patch.object(Bot, "__call__", new_callable=AsyncMock) as send:

            async def transport(method):
                nonlocal sent_counter
                if isinstance(method, SendMessage):
                    sent_counter += 1
                    result = Message(
                        chat=Chat(id=method.chat_id, type="private"),
                        from_user=assistant_user,
                        message_id=sent_counter,
                        date=datetime.now(UTC),
                        text=method.text,
                    )
                    if isinstance(method.reply_markup, InlineKeyboardMarkup):
                        for row in method.reply_markup.inline_keyboard:
                            for button in row:
                                if button.callback_data:
                                    buttons[button.callback_data] = result
                    return result
                return True

            send.side_effect = transport

            async def say(text, owner=5, thread=None, reply_to=None):
                nonlocal counter
                counter += 1
                before = send.await_count
                message = Message(
                    chat=Chat(id=owner, type="private"),
                    from_user=User(id=owner, first_name="User", is_bot=False),
                    message_id=counter,
                    message_thread_id=thread,
                    date=datetime.now(UTC),
                    text=text,
                    reply_to_message=reply_to,
                )
                await dp.feed_update(bot, Update(update_id=counter, message=message))
                return [
                    call.args[0].text if isinstance(call.args[0], SendMessage) else call.args[0]
                    for call in send.await_args_list[before:]
                    if isinstance(call.args[0], (SendMessage, SendDocument))
                ]

            async def press(prefix):
                nonlocal counter
                counter += 1
                data = next(key for key in reversed(buttons) if key.startswith(prefix))
                query = CallbackQuery(
                    id=str(counter),
                    chat_instance="test",
                    data=data,
                    message=buttons[data],
                    from_user=User(id=5, first_name="User", is_bot=False),
                )
                await dp.feed_update(bot, Update(update_id=counter, callback_query=query))

            say.press = press
            say.pending = pending
            say.sent = send

            yield say, repository, llm, ReminderService(settings, repository), memory.long_term


def plan(llm, *actions, answer="", intent=None, requests=None, depends=False):
    def respond(messages, schema, **kwargs):
        return scripted_route(messages, schema, actions, answer, intent, requests, depends)

    llm.structured_response.side_effect = respond


def scripted_route(messages, schema, actions, answer, intent=None, requests=None, depends=False):
    source = messages[-1]["content"]
    if schema is ContextualControlInterpretation:
        control = json.loads(messages[-2]["content"])["control_request"]
        if control is not None:
            source = control
    proposed = {
        "actions": list(actions),
        "answer": answer,
        "intent": intent or ("control" if actions else "answer"),
        "requests": requests if requests is not None else [source] * len(actions),
        "answer_requires_actions": depends,
    }
    if schema is ContextualControlInterpretation:
        proposed["task"] = {
            "episode": 0,
            "memory": [],
            "tools": [],
            "mode": "reuse"
            if json.loads(messages[-2]["content"])["previous_answer"]
            else "independent",
            "parameters": [],
            "resolved_request": "",
        }
    return schema.model_validate_json(json.dumps(proposed))


def task(**values):
    return {
        "operation": "create_reminder",
        "kind": "query",
        "title": "Новости ИИ",
        "content": "Подготовь свежий дайджест ИИ",
        "condition": "",
        "target": "",
        "timezone": "",
        "rule": "daily",
        "date": "",
        "time": "09:00",
        "weekday": None,
        "relative_minutes": None,
        "interval_minutes": None,
        "missing": "",
        "web_required": True,
        **values,
    }


async def test_set_timezone_from_direct_request(chat):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_timezone", "scope": "user", "value": "Москва"})
    replies = await say("Пакко, поставь мой часовой пояс как в Москве")
    assert await repository.user_preferences(5) == (None, "Europe/Moscow")
    assert any("Europe/Moscow" in text for text in replies)
    llm.create_response.assert_not_awaited()


async def test_personal_timezone_request_needs_no_keyword_match(chat):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_timezone", "scope": "user", "value": "Asia/Vladivostok"})
    await say("моё время теперь по владивостоку пж")
    assert await repository.user_preferences(5) == (None, "Asia/Vladivostok")


async def test_invalid_control_response_does_not_stop_ordinary_answer(chat):
    say, repository, llm, _, _ = chat
    llm.structured_response.side_effect = ModelResponseError("Incomplete control response")
    assert "Ответ" in (await say("Расскажи о причине приливов."))
    assert await repository.user_preferences(5) == (None, None)


async def test_information_survives_an_invented_preference_change(chat):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_timezone", "scope": "user", "value": "Europe/Moscow"})
    assert await say("Расскажи о часовом поясе Москвы") == ["Ответ"]
    assert await repository.user_preferences(5) == (None, None)


@pytest.mark.parametrize("chat", [{"enable_reminders": False}], indirect=True)
async def test_followup_includes_the_delivered_task_refusal(chat):
    say, _, llm, _, _ = chat
    (refusal,) = await say("Напомни через 15 минут проверить почту")
    assert "отключ" in refusal.casefold()
    plan(llm, {"operation": "continue_pending", "field": "timezone", "value": "Europe/Moscow"})
    await say("Почему сейчас требуется уточнение?")
    messages = llm.create_response.await_args.args[0]
    assert {"role": "assistant", "content": refusal} in messages
    assert llm.create_response.await_count == 1
    assert llm.create_response.await_args.kwargs["search_policy"] is SearchPolicy.DISABLED


@pytest.mark.parametrize("chat", [{"enable_reminders": False}], indirect=True)
async def test_control_refusal_is_not_persisted_in_private_mode(chat):
    say, repository, _, _, _ = chat
    route = await repository.conversation(5, None, None, legacy_private=True)
    await repository.set_conversation_preference(route, "ttl_seconds", 0)
    (refusal,) = await say("Напомни через 15 минут проверить почту")
    assert refusal
    assert not await repository.list_messages(route.context_id)


@pytest.mark.parametrize("chat", [{"enable_reminders": False}], indirect=True)
async def test_control_reply_starts_fresh_history_after_inactivity(chat):
    say, repository, _, _, _ = chat
    route = await repository.conversation(5, None, None, legacy_private=True)
    with patch.object(repository, "_now", return_value=datetime.now(UTC) - timedelta(days=1)):
        await repository.append_exchange(route.context_id, "старый вопрос", "старый ответ")
    phrase = "Напомни через 15 минут проверить почту"
    (refusal,) = await say(phrase)
    assert [row.content for row in await repository.list_messages(route.context_id)] == [
        phrase,
        refusal,
    ]


async def test_first_pending_prompt_after_inactivity_is_available_to_a_followup(chat):
    say, repository, llm, _, _ = chat
    route = await repository.conversation(5, None, None, legacy_private=True)
    with patch.object(repository, "_now", return_value=datetime.now(UTC) - timedelta(days=1)):
        await repository.append_exchange(route.context_id, "старый вопрос", "старый ответ")
    (prompt,) = await say("Напомни завтра в 9 утра отправить письмо")
    draft = say.pending.get(route.context_id)
    assert draft is not None
    await say("Почему сейчас требуется уточнение?")
    assert {"role": "assistant", "content": prompt} in llm.create_response.await_args.args[0]
    assert say.pending.get(route.context_id) is draft


async def test_reported_instruction_after_colon_cannot_change_search_setting(chat):
    say, repository, llm, _, _ = chat
    route = await repository.conversation(5, None, None, legacy_private=True)
    await repository.set_conversation_preference(route, "search", "off")
    excerpt = "включи веб-поиск в этом чате"
    plan(
        llm,
        {"operation": "set_search", "scope": "conversation", "value": "always"},
        requests=[excerpt],
    )
    await say(f"На тренинге разбирали такой текст: {excerpt}")
    assert (await repository.conversation(5, None, None)).search == "off"


async def test_digest_continues_after_unrelated_question_and_free_form_time(chat):
    say, repository, llm, scheduler, _ = chat
    route = await repository.conversation(5, None, None, legacy_private=True)
    plan(llm, task(time="", timezone="", missing="time"))
    assert await say("Присылай мне дайджест новостей ИИ каждый день.")
    draft = say.pending.get(route.context_id)
    assert draft and draft.intent.missing == "time"
    plan(llm)
    assert await say("Объясни, откуда берутся приливы.") == ["Ответ"]
    assert say.pending.get(route.context_id) is draft
    plan(llm, {"operation": "continue_pending", "field": "time", "value": "09:00"})
    assert await say("В девять утра.")
    assert say.pending.get(route.context_id).mode == "zone"
    plan(llm, {"operation": "continue_pending", "field": "timezone", "value": "Europe/Moscow"})
    assert await say("Как в Москве.")
    preview = say.pending.get(route.context_id)
    assert preview.mode == "confirm" and preview.spec.local_start.hour == 9
    assert not await scheduler.list_reminders(5)
    assert await say("Подтверждаю")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.rule == "daily" and job.spec.timezone == "Europe/Moscow"
    assert job.spec.local_start.hour == 9 and job.spec.content == task()["content"]
    assert say.pending.get(route.context_id) is None


def bot_reply(message_id, text):
    return Message(
        chat=Chat(id=5, type="private"),
        date=datetime.now(UTC),
        message_id=message_id,
        from_user=User(id=123456, is_bot=True, first_name="Pakko"),
        text=text,
    )


@pytest.mark.parametrize("thread", [None, 101])
async def test_task_prompt_does_not_force_private_reply(chat, thread):
    say, _, llm, _, _ = chat
    plan(llm, task(time="09:00"))
    await say("Присылай дайджест новостей об ИИ каждый день в 9 утра", thread=thread)
    sent = [c.args[0] for c in say.sent.await_args_list if isinstance(c.args[0], SendMessage)]
    assert sent and not any(isinstance(m.reply_markup, ForceReply) for m in sent)


async def test_current_prompt_reply_can_be_a_question_or_natural_timezone(chat):
    say, repository, llm, scheduler, _ = chat
    await say("Напомни завтра в 09:00 забрать макет")
    route = await repository.conversation(5, None, None)
    state = say.pending.get(route.context_id)
    prompt = bot_reply(state.prompt_id, "В каком часовом поясе выполнять задачу?")
    plan(llm)
    assert await say("Почему листья меняют цвет осенью?", reply_to=prompt) == ["Ответ"]
    assert say.pending.get(route.context_id) is state
    assert not await scheduler.list_reminders(5)
    plan(llm, {"operation": "continue_pending", "field": "timezone", "value": "Europe/Moscow"})
    receipts = await say("Как в Москве.", reply_to=prompt)
    data = json.loads(llm.structured_response.await_args.args[0][-2]["content"])
    assert data["pending_operation"]["requested_field"] == "timezone"
    assert not data["reply_targets_previous_answer"]
    (saved,) = await scheduler.list_reminders(5)
    assert saved.spec.timezone == "Europe/Moscow"
    assert saved.spec.local_start.strftime("%H:%M") == "09:00"
    assert saved.spec.content in receipts[-1]
    plan(llm)
    await say("О каком предмете было напоминание?")
    context = json.loads(llm.structured_response.await_args.args[0][-2]["content"])
    assert saved.spec.content in context["previous_answer"]
    assert "pending_operation" not in context


async def test_reminder_receipt_does_not_repeat_protected_values(chat):
    say, _, _, _, _ = chat
    replies = await say("Напомни через 15 минут проверить пароль: demo_value_8405")
    assert any("Напоминание сохранено" in text for text in replies)
    assert "demo_value_8405" not in str(replies)


async def test_old_reply_after_new_cannot_write_or_select_a_previous_generation(chat):
    say, repo, llm, scheduler, memory = chat
    plan(llm)
    await say("Старое сообщение")
    old = bot_reply(1001, "UNAVAILABLE_TEXT_981")
    await say("/new")
    await say("План выставки в двух залах")
    plan(
        llm,
        {"operation": "set_timezone", "scope": "user", "value": "Europe/Moscow"},
        requests=["Поставь мне московское время"],
    )
    await say("Поставь мне московское время", reply_to=old)
    assert await repo.user_preferences(5) == (None, None)
    assert "unavailable reply" in llm.create_response.await_args.args[0][0]["content"].lower()
    await say("Напомни через 15 минут забрать макет", reply_to=old)
    assert not await scheduler.list_reminders(5)
    assert not await memory.list_records(5)
    plan(llm)
    await say("Сделай короче", reply_to=old)
    inputs, schema = llm.structured_response.await_args.args
    assert schema is ContextualControlInterpretation
    assert "UNAVAILABLE_TEXT_981" not in str(inputs)
    assert "Старое сообщение" not in str(inputs)
    assert "План выставки в двух залах" in str(inputs)


async def test_daily_digest_requires_timezone_and_explicit_confirmation(chat):
    say, _, llm, scheduler, _ = chat
    phrase = "Присылай дайджест новостей об ИИ каждый день в 9 утра"
    plan(llm, task(missing="schedule"))
    prompts = await say(phrase)
    assert any("часовом поясе" in text for text in prompts)
    assert not await scheduler.list_reminders(5)
    await say("По Москве")
    assert not await scheduler.list_reminders(5)
    await say("Подтверждаю")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.rule == "daily"
    assert job.spec.timezone == "Europe/Moscow"
    llm.create_response.assert_not_awaited()


async def test_digest_with_explicit_no_change_ignores_a_fabricated_schedule(chat):
    say, repository, llm, scheduler, memory = chat
    phrase = "Не меняй никаких настроек. Собери дайджест новостей об ИИ"
    plan(
        llm,
        task(),
        {"operation": "set_search", "scope": "conversation", "value": "always"},
        intent="answer",
    )
    assert await say(phrase) == ["Ответ"]
    assert llm.create_response.await_args.kwargs["search_policy"] is SearchPolicy.REQUIRED
    route = await repository.conversation(5, None, None)
    assert route.search == "auto"
    assert not await scheduler.list_reminders(5)
    assert not await memory.list_records(5)
    assert say.pending.get(route.context_id) is None


@pytest.mark.parametrize("depends", [False, True])
async def test_rejected_setting_keeps_only_an_independent_question(chat, depends):
    say, repository, llm, _, _ = chat
    change = "Установи часовой пояс в этом чате"
    question = "Объясни, откуда берутся приливы"
    plan(
        llm,
        {"operation": "set_timezone", "scope": "user", "value": "Europe/Moscow"},
        requests=[change],
        answer=question,
        depends=depends,
    )
    replies = await say(f"{change}. {question}")
    assert any("Изменение не применено" in text for text in replies)
    assert ("Ответ" in replies) is not depends
    assert await repository.user_preferences(5) == (None, None)


async def test_followup_can_see_the_previous_timezone(chat):
    say, repository, llm, _, _ = chat
    await repository.set_user_preference(5, "timezone", "Europe/Paris")
    plan(llm, {"operation": "set_timezone", "scope": "user", "value": "Europe/Moscow"})
    (confirmation,) = await say("Поставь мой часовой пояс на Москву")
    assert "Europe/Paris" in confirmation and "Europe/Moscow" in confirmation
    plan(llm)
    await say("А какой был до этого?")
    assert {"role": "assistant", "content": confirmation} in llm.create_response.await_args.args[0]


async def test_context_clear_preserves_the_independent_question(chat):
    say, repository, llm, _, _ = chat
    change = "Очисти контекст"
    question = "Объясни, откуда берутся приливы"
    route = await repository.conversation(5, None, None, legacy_private=True)
    await repository.append_exchange(route.context_id, "старый вопрос", "старый ответ")
    plan(llm, {"operation": "clear_context"}, requests=[change], answer=question)
    replies = await say(f"{change}. {question}")
    assert "Ответ" in replies
    assert not any(
        row.content == "старый ответ" for row in await repository.list_messages(route.context_id)
    )
    assert llm.create_response.await_args.kwargs["user_text"] == question


async def test_pending_timezone_preserves_the_independent_question(chat):
    say, _, llm, scheduler, _ = chat
    await say("Напомни завтра в 9 утра отправить письмо")
    change = "По времени Тбилиси"
    question = "Объясни, откуда берутся приливы"
    plan(
        llm,
        {"operation": "continue_pending", "field": "timezone", "value": "Asia/Tbilisi"},
        requests=[change],
        answer=question,
    )
    replies = await say(f"{change}. {question}")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.timezone == "Asia/Tbilisi"
    assert "Ответ" in replies
    assert llm.create_response.await_args.kwargs["user_text"] == question


async def test_mixed_request_keeps_quoted_text_in_the_answer_clause(chat):
    say, _, llm, _, _ = chat
    change = "Покажи мои настройки"
    phrase = "Переведи «hello» на русский"
    plan(
        llm,
        {"operation": "get_settings", "scope": "user", "preference": "all"},
        requests=[change],
        answer="Переведи  на русский",
    )
    assert "Ответ" in await say(f"{change}. {phrase}")
    assert llm.create_response.await_args.kwargs["user_text"] == phrase


async def test_explanation_before_setting_does_not_invalidate_the_setting(chat):
    say, repository, llm, _, _ = chat
    question = "Объясни, откуда берутся приливы"
    change = "Поставь мой часовой пояс на Москву"
    plan(
        llm,
        {"operation": "set_timezone", "scope": "user", "value": "Europe/Moscow"},
        requests=[change],
        answer=question,
    )
    replies = await say(f"{question}. {change}")
    assert await repository.user_preferences(5) == (None, "Europe/Moscow")
    assert "Ответ" in replies


async def test_control_history_does_not_copy_the_long_term_record(chat):
    say, repository, _, _, memory = chat
    await memory.set_mode(5, "explicit")
    await say("Запомни, что я работаю на Windows")
    (record,) = await memory.list_records(5)
    assert "Windows" in record.content
    route = await repository.conversation(5, None, None)
    history = await repository.list_messages(route.context_id)
    assert any("Запись сохранена" in row.content for row in history)
    assert all("Windows" not in row.content for row in history)


@pytest.mark.parametrize("chat", [{"enable_web_search": False}], indirect=True)
async def test_fresh_digest_reports_disabled_search_without_generating_news(chat):
    say, _, llm, scheduler, _ = chat
    replies = await say("Собери дайджест новостей об ИИ за последние сутки")
    assert any("Интернет-проверка сейчас недоступна" in text for text in replies)
    llm.create_response.assert_not_awaited()
    assert not await scheduler.list_reminders(5)


@pytest.mark.parametrize(
    "chat", [{"enable_deep_research": True, "enable_answer_verification": False}], indirect=True
)
@pytest.mark.parametrize(
    "phrase",
    [
        "Собери дайджест новостей об ИИ за последние сутки",
        "Собери новости об исследованиях ИИ за последние сутки",
        "Put together an AI news digest for the last 24 hours.",
        "Can you tell me the AI news from the last 24 hours?",
    ],
)
async def test_one_off_news_digest_falls_back_to_regular_web_search(chat, phrase):
    say, repository, llm, scheduler, _ = chat
    plan(llm, {"operation": "research", "query": phrase})
    llm.create_response.return_value = LLMResult("Дайджест готов.", LLMUsage(), "model")

    replies = await say(phrase)

    assert replies == ["Дайджест готов."]
    llm.create_response.assert_awaited_once()
    request = llm.create_response.await_args.kwargs
    assert request["search_policy"] is SearchPolicy.REQUIRED
    assert not request["budget"].research
    route = await repository.conversation(5, None, None)
    assert [row.content for row in await repository.list_messages(route.context_id)] == [
        phrase,
        "Дайджест готов.",
    ]
    assert not await scheduler.list_reminders(5)


@pytest.mark.parametrize("chat", [{"enable_deep_research": True}], indirect=True)
async def test_explicit_research_keeps_the_research_route(chat):
    say, _, llm, _, _ = chat
    question = "Сравни публикации о водороде"
    plan(llm, {"operation": "research", "query": question})
    result = LLMResult("Исследование готово.", LLMUsage(), "model")
    with patch.object(ResearchService, "run", AsyncMock(return_value=result)) as run:
        replies = await say(f"Проведи глубокое исследование. {question}")

    assert "Исследование готово." in replies
    run.assert_awaited_once()
    _, budget = run.await_args.args
    assert run.await_args.args[0] == question
    assert budget.research
    llm.create_response.assert_not_awaited()


async def test_semantic_timezone_followup_uses_original_reminder(chat):
    say, _, llm, scheduler, _ = chat
    await say("Напомни завтра в 9 утра отправить письмо")
    plan(llm, {"operation": "continue_pending", "field": "timezone", "value": "Asia/Tbilisi"})
    await say("По времени Тбилиси.")
    (job,) = await scheduler.list_reminders(5)
    assert (job.spec.content, job.spec.timezone) == ("отправить письмо", "Asia/Tbilisi")


async def test_time_and_timezone_can_be_supplied_in_one_followup(chat):
    say, _, llm, scheduler, _ = chat
    plan(
        llm,
        task(
            kind="reminder",
            rule="once",
            date="tomorrow",
            time="",
            title="Акты",
            content="Подписать акты",
            missing="time",
            web_required=False,
        ),
    )
    await say("Напомни завтра про подписание актов.")
    plan(
        llm,
        {
            "operation": "continue_pending",
            "field": "time",
            "value": {"time": "14:25", "timezone": "Europe/Riga"},
        },
    )
    await say("В 14:25 по Риге.")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.local_start.strftime("%H:%M") == "14:25"
    assert job.spec.timezone == "Europe/Riga"


async def test_bare_offset_after_cancel_does_not_change_personal_timezone(chat):
    say, repository, llm, scheduler, _ = chat
    await say("Напомни завтра в 9 утра отправить письмо")
    await say("Отмена")
    plan(llm, {"operation": "set_timezone", "scope": "user", "value": "UTC+05:00"})
    await say("UTC+5.")
    assert await repository.user_preferences(5) == (None, None)
    assert not await scheduler.list_reminders(5)


async def test_selects_saved_profession_by_subject_and_confirms_deletion(chat):
    say, _, llm, _, memory = chat
    await memory.set_mode(5, "explicit")
    profession = await memory.remember(5, "Я работаю дизайнером")
    interest = await memory.remember(5, "Я интересуюсь керамикой")
    plan(llm, {"operation": "memory_delete", "target": "профессия", "value": ""})
    replies = await say("Удали информацию о моей профессии")
    assert any("дизайнером" in text for text in replies)
    assert {row.id for row in await memory.list_records(5)} == {profession.id, interest.id}
    await say("Да")
    assert [row.id for row in await memory.list_records(5)] == [interest.id]


async def test_compound_request_uses_new_timezone(chat):
    say, repository, llm, scheduler, _ = chat
    plan(
        llm,
        {"operation": "set_timezone", "scope": "user", "value": "Москва"},
        task(
            kind="reminder",
            title="",
            content="Позвонить клиенту",
            date="tomorrow",
            time="10:00",
            rule="once",
            web_required=False,
        ),
    )
    replies = await say("Установи московский часовой пояс и напомни завтра в 10 позвонить клиенту")
    assert await repository.user_preferences(5) == (None, "Europe/Moscow")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.timezone == "Europe/Moscow"
    assert job.spec.local_start.strftime("%H:%M") == "10:00"
    assert any("Напоминание сохранено" in text for text in replies)


async def test_relative_reminder_needs_no_timezone(chat):
    say, repository, llm, scheduler, _ = chat
    replies = await say("Напомни через 15 минут проверить почту")
    (job,) = await scheduler.list_reminders(5)
    assert (job.spec.content, job.spec.timezone) == ("проверить почту", "UTC")
    assert await repository.user_preferences(5) == (None, None)
    assert any("Напоминание сохранено" in text for text in replies)
    llm.structured_response.assert_not_awaited()


@pytest.mark.parametrize("cancel", ["Вообще не надо, отмени.", "Передумала. Отмена."])
async def test_plain_language_cancellation_discards_calendar_draft(chat, cancel):
    say, _, _, scheduler, _ = chat
    await say("Напомни завтра в 18:25 про гранки")
    await say(cancel)
    await say("UTC+5")
    assert not await scheduler.list_reminders(5)


async def test_plain_language_confirmation_saves_only_the_current_preview(chat):
    say, _, llm, scheduler, _ = chat
    plan(llm, task(timezone="Москва"))
    await say("Присылай новости ИИ каждый день в 9 по Москве")
    await say("Да, но сначала уточни источники")
    assert not await scheduler.list_reminders(5)
    await say("Подтверждаю, запускай.")
    (saved,) = await scheduler.list_reminders(5)
    assert saved.spec.kind == "query"


async def test_creation_consent_does_not_confirm_a_pending_update(chat):
    say, _, llm, scheduler, _ = chat
    await say("Напомни через 25 минут проверить календарь")
    (before,) = await scheduler.list_reminders(5)
    plan(
        llm,
        task(
            operation="update_reminder",
            kind="reminder",
            target="календарь",
            rule="keep",
            date="tomorrow",
            time="10:00",
            timezone="UTC",
            web_required=False,
        ),
    )
    await say("Перенеси напоминание про календарь на завтра в 10 утра")
    await say("Да, создай.")
    (unchanged,) = await scheduler.list_reminders(5)
    assert unchanged.due == before.due
    await say("Да.")
    (updated,) = await scheduler.list_reminders(5)
    assert updated.id == before.id and updated.due != before.due


@pytest.mark.parametrize(
    "phrase", ["Мне удобнее получать краткие ответы.", "I prefer concise replies."]
)
async def test_indirectly_phrased_preference_is_applied(chat, phrase):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_detail", "scope": "user", "value": "brief"})
    await say(phrase)
    assert (await repository.conversation(5, None, None)).user_detail == "brief"


@pytest.mark.parametrize(
    ("phrase", "operation", "scope", "value", "field", "expected"),
    [
        (
            "Switch the bot interface to English.",
            "set_language",
            "user",
            "en",
            "user_language",
            "en",
        ),
        (
            "Храни историю этого чата три часа.",
            "set_ttl_seconds",
            "conversation",
            "10800",
            "ttl_seconds",
            10800,
        ),
    ],
)
async def test_interface_and_retention_requests_use_the_control_route(
    chat, phrase, operation, scope, value, field, expected
):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": operation, "scope": scope, "value": value})
    await say(phrase)
    assert getattr(await repository.conversation(5, None, None), field) == expected


async def test_thread_only_wording_never_applies_a_personal_preference(chat):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_detail", "scope": "user", "value": "brief"})
    await say("I prefer brief answers in this thread.")
    llm.structured_response.assert_awaited_once()
    assert (await repository.conversation(5, None, None)).user_detail is None


async def test_local_preference_is_allowed_when_changes_elsewhere_are_prohibited(chat):
    say, repository, llm, _, _ = chat
    route = await repository.conversation(5, None, None)
    await repository.set_conversation_preference(route, "search", "off")
    plan(llm, {"operation": "set_search", "scope": "conversation", "value": "auto"})
    await say("За пределами этой беседы ничего не меняй. А здесь поиск только по необходимости.")
    assert (await repository.conversation(5, None, None)).search == "auto"
    assert (await repository.conversation(5, 15, None)).search == "auto"


@pytest.mark.parametrize(
    "phrase",
    [
        "Давай без интернета для этого ответа: зачем нужен DNS?",
        "Please stay offline for this answer: what is a DNS record?",
    ],
)
async def test_one_turn_search_instruction_does_not_change_default(chat, phrase):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_search", "scope": "conversation", "value": "off"})
    await say(phrase)
    llm.structured_response.assert_awaited_once()
    assert (await repository.conversation(5, None, None)).search == "auto"
    assert llm.create_response.await_args.kwargs["search_policy"] == SearchPolicy.DISABLED


async def test_one_turn_detail_instruction_does_not_change_default(chat):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_detail", "scope": "conversation", "value": "brief"})
    replies = await say(
        "Please give a brief answer this once. What is the difference between "
        "a solar eclipse and a lunar eclipse?"
    )
    assert (await repository.conversation(5, None, None)).detail == "auto"
    assert "Ответ" in replies
    llm.create_response.assert_awaited_once()


async def test_task_uses_local_zone_without_saving_it_and_confirms_by_text(chat):
    say, repository, llm, scheduler, _ = chat
    plan(llm, task())
    assert any("часовом поясе" in text for text in await say("Присылай новости ИИ каждый день в 9"))
    plan(llm)
    await say("Что нового в Python?")
    routing = next(
        call
        for call in reversed(llm.structured_response.await_args_list)
        if call.args[1] is ContextualControlInterpretation
    )
    payload = json.loads(routing.args[0][-2]["content"])
    assert payload["pending_operation"]["stage"] == "zone"
    assert payload["pending_operation"]["requested_field"] == "timezone"
    assert payload["pending_operation"]["parameters"]["time"] == "09:00"
    assert any("09:00" in text for text in await say("По Москве"))
    assert await repository.user_preferences(5) == (None, None)
    assert not await scheduler.list_reminders(5)
    await say("Да", owner=6)
    await say("Да", thread=99)
    assert not await scheduler.list_reminders(5)
    await say("Да")
    await say("Да")
    (job,) = await scheduler.list_reminders(5)
    assert (job.spec.rule, job.spec.timezone) == ("daily", "Europe/Moscow")


@pytest.mark.parametrize(
    "text",
    [
        "Отредактируй без добавлений: «Синий ящик везут в Омск, жёлтый ждёт в Туле».",
        "Переведи 12 миль в километры с точностью до сотых, используй инструмент.",
        "Представь встречу двух соседей у домофона.",
    ],
)
async def test_first_information_turn_has_a_task_even_when_control_is_forbidden(chat, text):
    say, repository, llm, scheduler, _ = chat
    plan(llm)
    assert "Ответ" in await say(text, thread=101)
    llm.structured_response.assert_awaited_once()
    messages, schema = llm.structured_response.await_args.args
    assert schema is ContextualControlInterpretation
    assert messages[-1]["content"] == text
    assert json.loads(messages[-2]["content"])["control_request"] == ""
    assert not await scheduler.list_reminders(5)
    assert await repository.user_preferences(5) == (None, None)


async def test_translated_command_does_not_change_timezone(chat):
    say, repository, llm, _, _ = chat
    text = "Переведи на английский: «Поставь мой часовой пояс на Москву»"
    plan(llm, {"operation": "set_timezone", "scope": "user", "value": "Москва"}, requests=[text])
    assert "Ответ" in await say(text)
    assert await repository.user_preferences(5) == (None, None)
    llm.structured_response.assert_awaited_once()
    assert (
        json.loads(llm.structured_response.await_args.args[0][-2]["content"])["control_request"]
        == ""
    )
    assert not llm.create_response.await_args.kwargs["use_web_search"]


async def test_opt_in_and_clear_memory_require_text_confirmation(chat):
    say, _, llm, _, memory = chat
    plan(llm, {"operation": "memory_mode", "target": "", "value": "explicit"})
    await say("Включи долговременную память по моей просьбе")
    assert (await memory.state(5)).mode == "off"
    await say("Подтверждаю")
    assert (await memory.state(5)).mode == "explicit"
    await say("Запомни, что я работаю на Windows")
    assert len(await memory.list_records(5)) == 1
    plan(llm, {"operation": "memory_clear", "target": "", "value": ""})
    await say("Очисти всю долговременную память")
    assert len(await memory.list_records(5)) == 1
    await say("Нет, не надо")
    await say("Да")
    assert len(await memory.list_records(5)) == 1
    await say("Очисти всю долговременную память")
    await say("Да")
    assert not await memory.list_records(5)


async def test_pending_reminder_survives_without_setting_global_zone(chat):
    say, repository, _, scheduler, _ = chat
    await say("Напомни завтра в 9 утра отправить письмо")
    await say("Москва")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.content == "отправить письмо"
    assert await repository.user_preferences(5) == (None, None)


async def test_time_is_requested_first_and_resolved_without_reply_to(chat):
    say, _, llm, scheduler, _ = chat
    plan(
        llm,
        task(
            kind="reminder",
            rule="once",
            title="",
            content="Встреча",
            date="tomorrow",
            time="",
            web_required=False,
            missing="time",
        ),
    )
    assert any("время" in text for text in await say("Напомни завтра про встречу"))
    assert any("часовом поясе" in text for text in await say("В 10 утра"))
    await say("Москва")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.local_start.strftime("%H:%M") == "10:00"


async def test_revision_invalidates_previous_task_confirmation(chat):
    say, _, llm, scheduler, _ = chat
    plan(llm, task())
    await say("Присылай новости ИИ каждый день в 9")
    await say("По Москве")
    assert any("10:00" in text for text in await say("Нет, лучше в 10 утра"))
    assert not await scheduler.list_reminders(5)
    await say("Да")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.local_start.strftime("%H:%M") == "10:00"


async def test_weekday_revision_shows_schedule_before_saving(chat):
    say, _, llm, scheduler, _ = chat
    plan(llm, task(timezone="Europe/Moscow"))
    await say("Присылай новости ИИ каждый день в 9 по Москве")
    plan(llm, {"operation": "continue_pending", "field": "schedule", "value": "weekdays"})
    assert any("по будням" in text for text in await say("Пусть будет по будням"))
    assert not await scheduler.list_reminders(5)
    await say("Да")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.weekdays == (0, 1, 2, 3, 4)


async def test_ambiguity_can_be_resolved_by_selecting_list_position(chat):
    say, _, llm, scheduler, _ = chat
    await say("Напомни через 15 минут подготовить отчёт для маркетинга")
    await say("Напомни через 15 минут подготовить отчёт для продаж")
    plan(
        llm,
        task(
            operation="update_reminder",
            kind="reminder",
            target="отчёт",
            rule="once",
            title="",
            content="",
            date="tomorrow",
            time="",
            web_required=False,
        ),
    )
    before = {job.id: job.due for job in await scheduler.list_reminders(5)}
    replies = await say("Перенеси напоминание про отчёт на завтра")
    assert any("1." in text and "2." in text for text in replies)
    assert {job.id: job.due for job in await scheduler.list_reminders(5)} == before
    await say("Первое")
    await say("Да")
    after = {job.id: job.due for job in await scheduler.list_reminders(5)}
    assert sum(before[key] != after[key] for key in before) == 1


async def test_global_detail_overrides_auto_without_affecting_explicit_current_request(chat):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_detail", "scope": "user", "value": "detailed"})
    await say("Всегда отвечай мне подробно")
    assert (await repository.conversation(5, 14, None)).effective_detail == "detailed"
    plan(llm, answer="Ответь кратко, зачем нужен индекс")
    await say("Ответь кратко, зачем нужен индекс")
    assert (await repository.conversation(5, None, None)).effective_detail == "detailed"


async def test_natural_clear_drops_task_confirmation(chat):
    say, repository, llm, scheduler, _ = chat
    plan(llm, task())
    await say("Присылай новости ИИ каждый день в 9")
    await say("По Москве")
    previous = await repository.conversation(5, None, None)
    plan(llm, {"operation": "clear_context"})
    await say("Очисти контекст этого диалога")
    assert not await repository.conversation_is_current(previous)
    await say("Да")
    assert not await scheduler.list_reminders(5)


async def test_saved_sources_are_available_without_generating_a_new_answer(chat):
    say, repository, llm, _, _ = chat
    route = await repository.conversation(5, None, None)
    context = await repository.get_context(route.context_id, 10)
    assert await repository.append_exchange(
        route.context_id,
        "Вопрос",
        "Ответ с источником",
        context.generation,
        link=AnswerLink(
            "aa" * 16,
            5,
            0,
            5,
            (81,),
            ("sources",),
            (("Источник", "https://example.test/"),),
            (),
            600,
            "model",
            "v3",
            "factual",
            True,
            False,
        ),
    )
    plan(llm, {"operation": "sources", "query": ""})
    replies = await say("Покажи источники прошлого ответа")
    assert any("https://example.test/" in text for text in replies)
    other = Message(
        chat=Chat(id=5, type="private"),
        from_user=User(id=5, first_name="User", is_bot=False),
        message_id=83,
        date=datetime.now(UTC),
        text="Other turn",
    )
    unmatched = await say("Покажи источники прошлого ответа", reply_to=other)
    assert unmatched and "https://example.test/" not in str(unmatched)
    llm.create_response.assert_not_awaited()
    llm.structured_response.assert_not_awaited()


async def test_resend_uses_only_owned_file_in_the_same_context(chat):
    say, repository, llm, _, _ = chat
    route = await repository.conversation(5, None, None)
    context = await repository.get_context(route.context_id, 10)
    await repository.save_file_reference(route, 5, context.generation, "opaque-file", 84, 600)
    plan(llm, {"operation": "resend", "query": ""})
    denied = await say("Отправь ещё раз созданный файл", owner=6)
    assert not any(isinstance(reply, SendDocument) for reply in denied)
    replies = await say("Отправь ещё раз созданный файл")
    assert [reply.document for reply in replies if isinstance(reply, SendDocument)] == [
        "opaque-file"
    ]
    llm.create_response.assert_not_awaited()


async def test_read_only_request_cannot_authorize_model_proposed_write(chat):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_timezone", "scope": "user", "value": "Москва"})
    await say("Какой у меня часовой пояс?")
    assert await repository.user_preferences(5) == (None, None)


async def test_failed_write_can_be_retried_without_reinterpreting_the_request(chat):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_timezone", "scope": "user", "value": "UTC+05:30"})
    with patch.object(repository, "set_user_preference", side_effect=OperationalError("busy")):
        replies = await say("Мой часовой пояс UTC+5:30")
    assert await repository.user_preferences(5) == (None, None)
    assert not any("Настройка сохранена" in text for text in replies)
    await say("Повтори")
    assert await repository.user_preferences(5) == (None, "UTC+05:30")
    llm.structured_response.assert_awaited_once()


async def test_missing_personal_timezone_can_be_supplied_without_repeating_request(chat):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_timezone", "scope": "user", "value": ""})
    await say("Поменяй мой часовой пояс")
    await say("В Лондоне")
    assert await repository.user_preferences(5) == (None, "Europe/London")
    llm.structured_response.assert_awaited_once()


async def test_bulk_reset_waits_for_confirmation(chat):
    say, repository, llm, _, _ = chat
    await repository.set_user_preference(5, "timezone", "Europe/London")
    await repository.set_user_preference(5, "language", "en")
    plan(llm, {"operation": "reset_settings", "scope": "user", "preference": "all"})
    await say("Сбрось все мои личные настройки")
    assert await repository.user_preferences(5) == ("en", "Europe/London")
    await say("Yes")
    assert await repository.user_preferences(5) == (None, None)


async def test_paused_digest_resumes_at_requested_date(chat):
    say, _, llm, scheduler, _ = chat
    plan(
        llm,
        task(timezone="Europe/Moscow"),
    )
    await say("Присылай новости ИИ каждый день в 9 по Москве")
    await say("Да")
    (original,) = await scheduler.list_reminders(5)
    plan(
        llm,
        task(operation="pause_reminder", target="Новости ИИ", date="tomorrow", time=""),
    )
    await say("Приостанови Новости ИИ до завтра")
    (job,) = await scheduler.list_reminders(5)
    assert job.status == "paused" and job.paused_until
    assert not await scheduler.claim(job.paused_until - timedelta(seconds=1))
    await scheduler.claim(job.paused_until)
    (resumed,) = await scheduler.list_reminders(5)
    assert resumed.status == "pending"
    assert resumed.due >= original.due


async def test_capabilities_reflect_current_search_and_enabled_features(chat):
    say, repository, llm, _, _ = chat
    route = await repository.conversation(5, None, None)
    await repository.set_conversation_preference(route, "search", "off")
    replies = await say("Что ты умеешь?")
    assert any("Напоминания" in text and "Веб-поиск" not in text for text in replies)
    llm.create_response.assert_not_awaited()
    llm.structured_response.assert_not_awaited()


async def test_compound_request_resumes_after_clarifying_primary_setting(chat):
    say, repository, llm, scheduler, _ = chat
    plan(
        llm,
        {"operation": "set_timezone", "scope": "user", "value": ""},
        task(
            kind="reminder",
            rule="once",
            title="",
            content="Позвонить клиенту",
            date="tomorrow",
            time="10:00",
            web_required=False,
        ),
    )
    await say("Установи мой часовой пояс и напомни завтра в 10 позвонить клиенту")
    assert not await scheduler.list_reminders(5)
    await say("Москва")
    assert await repository.user_preferences(5) == (None, "Europe/Moscow")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.content == "Позвонить клиенту" and job.spec.timezone == "Europe/Moscow"


async def test_context_generation_change_invalidates_confirmation(chat):
    say, repository, llm, scheduler, _ = chat
    plan(llm, task(timezone="Москва"))
    await say("Присылай новости ИИ каждый день в 9 по Москве")
    route = await repository.conversation(5, None, None)
    await repository.clear_chat(route.context_id)
    await say("Да")
    assert not await scheduler.list_reminders(5)


async def test_reply_to_previous_preview_does_not_confirm_changed_task(chat):
    say, _, llm, scheduler, _ = chat
    plan(llm, task(timezone="Москва"))
    await say("Присылай новости ИИ каждый день в 9 по Москве")
    await say("Лучше в 10 утра")
    older_preview = Message(
        chat=Chat(id=5, type="private"),
        date=datetime.now(UTC),
        message_id=1001,
        from_user=User(id=123456, is_bot=True, first_name="Pakko", username="pakkobot"),
        text="Дайджест в 09:00",
    )
    await say("Да", reply_to=older_preview)
    assert not await scheduler.list_reminders(5)
    await say("Да")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.local_start.strftime("%H:%M") == "10:00"


async def test_reply_to_superseded_timezone_prompt_cannot_complete_new_task(chat):
    say, _, _, scheduler, _ = chat
    await say("Напомни завтра в 09:00 отправить письмо")
    await say("Напомни завтра в 10:00 забрать документы")
    older_prompt = Message(
        chat=Chat(id=5, type="private"),
        date=datetime.now(UTC),
        message_id=1001,
        text="В каком часовом поясе выполнять задачу?",
    )
    await say("Москва", reply_to=older_prompt)
    assert not await scheduler.list_reminders(5)
    await say("Москва")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.content == "забрать документы"


async def test_exact_timezone_write_does_not_consume_a_new_button_draft(chat):
    say, repository, _, scheduler, _ = chat
    await say("/tasks")
    await say("Напомни завтра в 09:00 отправить письмо")
    context_id = (await repository.conversation(5, None, None)).context_id
    entered, finish = asyncio.Event(), asyncio.Event()
    create = ReminderService.create_reminder

    async def delayed_create(service, *args, **kwargs):
        entered.set()
        await finish.wait()
        return await create(service, *args, **kwargs)

    with patch.object(ReminderService, "create_reminder", delayed_create):
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            group.create_task(say("Москва"))
            await entered.wait()
            await say.press("task:new")
            replacement = say.pending.get(context_id)
            assert replacement is not None
            finish.set()
    assert say.pending.get(context_id) is replacement
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.content == "отправить письмо"


async def test_edit_button_can_reschedule_selected_job_by_date(chat):
    say, _, llm, scheduler, _ = chat
    await say("Напомни через 25 минут проверить документы")
    (before,) = await scheduler.list_reminders(5)
    await say("/tasks")
    await say.press("task:edit:")
    plan(llm, {"operation": "continue_pending", "field": "date", "value": "tomorrow"})
    await say("На завтра, оставь то же время")
    assert (await scheduler.list_reminders(5))[0].due == before.due
    await say("Да")
    (after,) = await scheduler.list_reminders(5)
    assert after.id == before.id
    assert after.due.date() == (datetime.now(UTC) + timedelta(days=1)).date()
    assert after.due.time() == before.due.time()


async def test_memory_mode_input_accepts_reply_to_its_question(chat):
    say, _, llm, _, memory = chat
    plan(llm, {"operation": "memory_mode", "target": "", "value": ""})
    await say("Включи долговременную память")
    question = Message(
        chat=Chat(id=5, type="private"),
        from_user=User(id=123456, is_bot=True, first_name="Pakko"),
        date=datetime.now(UTC),
        message_id=1001,
        text="Как включить память?",
    )
    plan(llm, {"operation": "continue_pending", "field": "value", "value": "explicit"})
    assert any("Подтверждаете" in text for text in await say("Лишь вручную", reply_to=question))
    assert (await memory.state(5)).mode == "off"
    await say("Да")
    assert (await memory.state(5)).mode == "explicit"


async def test_topic_root_reference_does_not_block_current_text_confirmation(chat):
    say, _, llm, scheduler, _ = chat
    thread_id = 99
    topic_root = Message(
        chat=Chat(id=5, type="private"),
        date=datetime.now(UTC),
        message_id=thread_id - 1,
        is_topic_message=True,
        forum_topic_created=ForumTopicCreated(name="Task test", icon_color=7322096),
    )
    plan(llm, task(timezone="Europe/Moscow"))
    await say("Присылай новости ИИ каждый день в 9 по Москве", thread=thread_id)
    await say("Подтверждаю", thread=thread_id, reply_to=topic_root)
    (job,) = await scheduler.list_reminders(5)
    assert job.thread_id == thread_id


@pytest.mark.parametrize("chat", [{"max_llm_calls_per_request": 1}, {}], indirect=True)
async def test_single_call_budget_preserves_information_requests(chat, request):
    say, _, llm, _, _ = chat
    plan(llm)
    await say("How is memory managed in Python?")
    if request.node.callspec.params["chat"].get("max_llm_calls_per_request") == 1:
        llm.structured_response.assert_not_awaited()
    else:
        llm.structured_response.assert_awaited_once()
        assert llm.structured_response.await_args.args[1] is ContextualControlInterpretation
    llm.create_response.assert_awaited_once()


@pytest.mark.parametrize("chat", [{"max_llm_calls_per_request": 1}], indirect=True)
async def test_settings_and_tasks_can_be_read_without_a_model_call(chat):
    say, repository, llm, _, _ = chat
    await repository.set_user_preference(5, "timezone", "Europe/Moscow")
    replies = await say("Какой у меня сейчас часовой пояс?")
    assert any("Europe/Moscow" in text for text in replies)
    replies = await say("Покажи мои личные настройки")
    assert any("Europe/Moscow" in text for text in replies)
    await say("Напомни через 15 минут проверить почту")
    replies = await say("Покажи все мои задачи")
    assert any("проверить почту" in text for text in replies)
    llm.structured_response.assert_not_awaited()
    llm.create_response.assert_not_awaited()


@pytest.mark.parametrize(
    "phrase",
    [
        "Не включай веб-поиск в этом чате",
        "Покажи настройки, но не включай веб-поиск в этом чате",
        "В документации пример 'включи веб-поиск в этом чате'. Перескажи его.",
        "В документации пример ‘включи веб-поиск в этом чате’. Перескажи его.",
    ],
)
async def test_negated_or_quoted_toggle_does_not_authorize_model_write(chat, phrase):
    say, repository, llm, _, _ = chat
    route = await repository.conversation(5, None, None)
    await repository.set_conversation_preference(route, "search", "off")
    plan(llm, {"operation": "set_search", "scope": "conversation", "value": "always"})
    await say(phrase)
    assert (await repository.conversation(5, None, None)).search == "off"


async def test_compound_toggle_respects_each_fields_requested_direction(chat):
    say, repository, llm, _, _ = chat
    route = await repository.conversation(5, None, None)
    await repository.set_conversation_preference(route, "search", "off")
    await repository.set_conversation_preference(route, "show_progress", 0)
    plan(
        llm,
        {"operation": "set_search", "scope": "conversation", "value": "always"},
        {"operation": "set_show_progress", "scope": "conversation", "value": "on"},
    )
    await say("Отключи веб-поиск и включи статусы выполнения")
    current = await repository.conversation(5, None, None)
    assert current.search == "off"
    assert current.show_progress


async def test_compound_settings_question_does_not_authorize_negated_clear(chat):
    say, repository, llm, _, _ = chat
    route = await repository.conversation(5, None, None)
    plan(llm, {"operation": "clear_context"})
    await say("Покажи настройки, но не удаляй контекст этого диалога")
    assert await repository.conversation_is_current(route)


@pytest.mark.parametrize("quote", ["'{}'", "‘{}’"])
async def test_quoted_task_is_ignored_by_the_schedule_route(chat, quote):
    say, _, llm, scheduler, _ = chat
    plan(
        llm,
        task(
            kind="reminder",
            rule="once",
            title="",
            content="проверить почту",
            relative_minutes=15,
            time="",
            web_required=False,
        ),
    )
    example = quote.format("напомни через 15 минут проверить почту")
    assert "Ответ" in await say(f"В инструкции есть пример {example}. Перескажи этот пример.")
    assert not await scheduler.list_reminders(5)
    llm.structured_response.assert_awaited_once()
    assert (
        json.loads(llm.structured_response.await_args.args[0][-2]["content"])["control_request"]
        == ""
    )
    assert not llm.create_response.await_args.kwargs["use_web_search"]


async def test_natural_stop_cancels_the_active_answer_without_waiting_for_its_slot(chat):
    say, _, llm, _, _ = chat
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def generate(*args, **kwargs):
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    llm.create_response.side_effect = generate
    request = asyncio.create_task(say("Чему равна площадь квадрата?"))
    try:
        async with asyncio.timeout(3):
            await started.wait()
            await say("Останови текущий запрос")
            await cancelled.wait()
            await request
    finally:
        if not request.done():
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)


async def test_task_timezone_scope_does_not_authorize_personal_write(chat):
    say, repository, llm, _, _ = chat
    plan(llm, {"operation": "set_timezone", "scope": "user", "value": "Москва"})
    await say("Для этого напоминания используй московское время")
    assert await repository.user_preferences(5) == (None, None)


async def test_content_clarification_is_applied_to_the_original_reminder(chat):
    say, _, llm, scheduler, _ = chat
    plan(
        llm,
        task(
            kind="reminder",
            rule="once",
            title="",
            content="",
            date="tomorrow",
            web_required=False,
            missing="content",
        ),
    )
    await say("Напомни завтра в 9")
    await say("Про встречу")
    await say("Москва")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.content == "встречу"


async def test_old_memory_purge_button_cannot_delete_after_clear(chat):
    say, _, _, _, memory = chat
    await memory.set_mode(5, "explicit")
    await say("Запомни, что я работаю на Windows")
    await say("/memory")
    await say.press("pm:clear")
    await say("/clear")
    await say.press("pm:purge:")
    assert len(await memory.list_records(5)) == 1

    await say("/memory")
    await say.press("pm:clear")
    await say.press("pm:purge:")
    assert not await memory.list_records(5)


BENCHMARK = Path(__file__).parents[1] / "evals" / "conversational-scenarios.jsonl"
SCENARIOS = [json.loads(line) for line in BENCHMARK.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("case", SCENARIOS, ids=lambda case: case["id"])
async def test_conversational_benchmark(chat, case):
    say, repository, llm, scheduler, memory = chat
    for turn in case["turns"]:
        if isinstance(turn, str):
            turn = {"text": turn}
        actions = [
            task(**item["task"]) if "task" in item else item for item in turn.get("plan", ())
        ]
        answer = turn.get("answer", "")

        def replay(messages, schema, *, actions=actions, answer=answer, **kwargs):
            return scripted_route(messages, schema, actions, answer)

        llm.structured_response.side_effect = replay
        replies = await say(turn["text"])

    expected = case["expect"]
    route = await repository.conversation(5, None, None)
    for name in (
        "user_timezone",
        "user_language",
        "user_detail",
        "user_address",
        "detail",
        "search",
        "ttl_seconds",
        "show_progress",
        "streaming",
        "rich",
    ):
        if name in expected:
            assert getattr(route, name) == expected[name]
    if "mode" in expected:
        assert (await memory.state(5)).mode == expected["mode"]
    if "records" in expected:
        assert [row.content for row in await memory.list_records(5)] == expected["records"]
    if "jobs" in expected:
        jobs = await scheduler.list_reminders(5)
        assert len(jobs) == len(expected["jobs"])
        for job, properties in zip(jobs, expected["jobs"], strict=True):
            actual = {
                "status": job.status,
                "kind": job.spec.kind,
                "rule": job.spec.rule,
                "content": job.spec.content,
                "time": job.spec.local_start.strftime("%H:%M"),
                "timezone": job.spec.timezone,
            }
            assert {key: actual[key] for key in properties} == properties
    if "reply" in expected:
        assert any(isinstance(reply, str) and expected["reply"] in reply for reply in replies)
    if expected.get("file"):
        assert any(isinstance(reply, SendDocument) for reply in replies)
    if expected.get("answer"):
        assert any(isinstance(reply, str) and "Ответ" in reply for reply in replies)


async def test_missed_pending_time_is_recovered_only_from_complete_direct_detail(chat):
    say, repository, llm, scheduler, _ = chat
    route = await repository.conversation(5, None, None, legacy_private=True)
    plan(llm, task(time="", timezone="", missing="time"))
    await say("Присылай мне дайджест новостей ИИ каждый день.")
    draft = say.pending.get(route.context_id)

    def model(messages, schema, **options):
        if schema is ContextualControlInterpretation:
            return scripted_route(messages, schema, [], messages[-1]["content"])
        assert "дайджест" not in str(messages)
        assert not options.get("require_web_search")
        if messages[-1]["content"] == "Как в Москве.":
            return schema.model_validate({"source": "Как в Москве", "value": "Europe/Moscow"})
        return schema.model_validate({"source": "В девять утра.", "value": "09:00"})

    llm.structured_response.side_effect = model
    assert await say("Почему у музыкантов в оркестре есть дирижёр?") == ["Ответ"]
    assert say.pending.get(route.context_id) is draft
    assert await say("В девять утра. Как работает метроном?") == ["Ответ"]
    assert say.pending.get(route.context_id) is draft
    await say("В девять утра.")
    state = say.pending.get(route.context_id)
    assert state.mode == "zone" and state.intent.time == "09:00"
    await say("Как в Москве.")
    assert say.pending.get(route.context_id).mode == "confirm"
    assert not await scheduler.list_reminders(5)


@pytest.mark.parametrize("invalid", [". ", "Unknown/Place"])
async def test_invalid_combined_timezone_preserves_clock_without_confirming(chat, invalid):
    say, repository, llm, scheduler, _ = chat
    route = await repository.conversation(5, None, None, legacy_private=True)
    plan(llm, task(time="", timezone="", missing="time"))
    await say("Присылай мне дайджест новостей ИИ каждый день.")
    plan(
        llm,
        {
            "operation": "continue_pending",
            "field": "time",
            "value": {"time": "09:00", "timezone": invalid},
        },
    )
    await say("В девять утра.")
    state = say.pending.get(route.context_id)
    assert state.mode == "zone" and state.intent.time == "09:00" and not state.intent.timezone
    plan(llm, {"operation": "continue_pending", "field": "timezone", "value": "Europe/Moscow"})
    await say("Как в Москве.")
    assert say.pending.get(route.context_id).mode == "confirm"
    assert not await scheduler.list_reminders(5)
    await say("Подтверждаю")
    (job,) = await scheduler.list_reminders(5)
    assert job.spec.local_start.hour == 9 and job.spec.timezone == "Europe/Moscow"


@pytest.mark.parametrize("reason", ["max_output_tokens", "content_filter"])
async def test_truncated_routing_can_recover_only_the_open_preview_field(chat, reason):
    say, repository, llm, scheduler, _ = chat
    route = await repository.conversation(5, None, None, legacy_private=True)
    plan(llm, task(time="", timezone="", missing="time"))
    await say("Отправляй сводку погоды ежедневно.")
    initial = say.pending.get(route.context_id)
    llm.structured_response.reset_mock()
    cfg = Settings(_env_file=None, telegram_bot_token="123456:placeholder", openai_api_key="test")
    client = OpenAIResponsesClient(cfg)

    async def transport(params, budget, *args, **kwargs):
        budget.begin_call()
        assert "tools" not in params
        if params["text"]["format"]["name"] == "ContextualControlInterpretation":
            return LLMResult(
                '{"intent":"control"',
                LLMUsage(),
                "test",
                status="incomplete",
                incomplete_reason=reason,
            )
        assert reason == "max_output_tokens" and "погоды" not in str(params)
        return LLMResult(
            json.dumps({"source": "В половине восьмого утра.", "value": "07:30"}),
            LLMUsage(),
            "test",
        )

    try:
        with patch.object(client, "_request", side_effect=transport):
            llm.structured_response.side_effect = client.structured_response
            await say("В половине восьмого утра.")
    finally:
        await client.close()
    updated = say.pending.get(route.context_id)
    if reason == "max_output_tokens":
        assert updated.mode == "zone" and updated.intent.time == "07:30"
    else:
        assert updated is initial
        llm.structured_response.assert_awaited_once()
    assert not await scheduler.list_reminders(5)
