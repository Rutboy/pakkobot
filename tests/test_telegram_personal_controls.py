import json
from datetime import UTC, datetime, timedelta
from sqlite3 import OperationalError
from unittest.mock import AsyncMock, patch

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import SendMessage
from aiogram.types import CallbackQuery, Chat, Message, MessageEntity, Update, User

from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.llm.client import LLMResult, LLMUsage, OpenAIResponsesClient
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.memory.service import MemoryService
from pakko.request import RequestSlots
from pakko.scheduling import ReminderService, ReminderSpec
from pakko.summarization.service import SummarizationService
from pakko.telegram.handlers import build_router
from pakko.tools.control import ControlInterpretation


async def test_private_controls_ignore_quoted_commands_and_unauthorized_callbacks(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "personal-controls.db",
        enable_long_term_memory=True,
        enable_reminders=True,
        telegram_streaming_mode="off",
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.structured_response.return_value = ControlInterpretation(
        actions=[], answer="", intent="answer", requests=[], answer_requires_actions=False
    )
    llm.create_response.return_value = LLMResult("Ответ на цитату.", LLMUsage(), "model")
    memory = MemoryService(settings, repository)
    assistant = AssistantService(
        settings, memory, llm, SummarizationService(settings, repository, llm)
    )
    dp = Dispatcher()
    dp.include_router(build_router(settings, assistant, repository, RequestSlots(settings)))
    private = Chat(id=5, type="private")
    owner = User(id=5, first_name="User", is_bot=False)

    def message(id, text, *, chat=private, entity=None):
        return Message(
            chat=chat,
            from_user=owner,
            message_id=id,
            date=datetime.now(UTC),
            text=text,
            entities=[MessageEntity(type=entity, offset=0, length=len(text))] if entity else None,
        )

    await memory.long_term.set_mode(owner.id, "explicit")
    async with Bot("123456:placeholder") as bot:
        with patch.object(Bot, "__call__", new_callable=AsyncMock) as send:
            await dp.feed_update(
                bot, Update(update_id=1, message=message(1, "Запомни, что я работаю на Windows"))
            )
            (record,) = await memory.long_term.list_records(owner.id)
            assert record.content == "я работаю на Windows"
            for index, chat in enumerate(
                (Chat(id=-10, type="group"), Chat(id=6, type="private")), 2
            ):
                button = CallbackQuery(
                    id=str(index),
                    chat_instance="test",
                    from_user=owner,
                    data=f"pm:delete:{record.id}:{record.revision}",
                    message=message(index, "panel", chat=chat),
                )
                await dp.feed_update(bot, Update(update_id=index, callback_query=button))
            assert (await memory.long_term.list_records(owner.id))[0].id == record.id
            await dp.feed_update(
                bot, Update(update_id=5, message=message(5, "/timezone Europe/Moscow"))
            )
            quoted = message(6, "Напомни через три часа проверить документ", entity="blockquote")
            await dp.feed_update(bot, Update(update_id=6, message=quoted))
            llm.create_response.assert_awaited_once()
            reminders = ReminderService(settings, repository)
            assert not await reminders.list_reminders(owner.id)
            direct = message(7, "Напомни через три часа проверить документ")
            await dp.feed_update(bot, Update(update_id=7, message=direct))
            await dp.feed_update(bot, Update(update_id=8, message=direct))
            jobs = await reminders.list_reminders(owner.id)
            assert [job.spec.content for job in jobs] == ["проверить документ"]
            assert any(
                isinstance(call.args[0], SendMessage)
                and "Напоминание сохранено" in call.args[0].text
                for call in send.await_args_list
            )


async def test_daily_news_requires_confirmation_and_preserves_intent_after_timezone(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        telegram_bot_username="pakkkobot",
        openai_api_key="placeholder",
        database_path=tmp_path / "scheduled.db",
        enable_reminders=True,
        enable_web_search=True,
        enable_scheduled_queries=True,
        scheduled_run_budget_usd=0.15,
        scheduled_daily_budget_usd=0.50,
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.structured_response.return_value = ControlInterpretation(
        actions=[], answer="", intent="answer", requests=[], answer_requires_actions=False
    )

    def extract(messages, model, **kwargs):
        assert messages[-1]["content"] == "присылай главные новости об ИИ каждый день в 9 утра"
        return model.model_validate(
            {
                "actions": [
                    {
                        "operation": "create_reminder",
                        "kind": "query",
                        "title": "Главные новости ИИ",
                        "content": "Подготовь дайджест главных новостей об ИИ со ссылками",
                        "condition": "",
                        "target": "",
                        "timezone": "",
                        "rule": "daily",
                        "date": "",
                        "time": "09:00",
                        "weekday": None,
                        "relative_minutes": None,
                        "missing": "",
                        "web_required": True,
                        "interval_minutes": None,
                    }
                ],
                "answer": "",
                "intent": "control",
                "task": {
                    "mode": "independent",
                    "episode": 0,
                    "parameters": [],
                    "memory": [],
                    "tools": [],
                    "resolved_request": "",
                },
                "requests": [messages[-1]["content"]],
                "answer_requires_actions": False,
            }
        )

    llm.structured_response.side_effect = extract
    assistant = AssistantService(
        settings,
        MemoryService(settings, repository),
        llm,
        SummarizationService(settings, repository, llm),
    )
    dp = Dispatcher()
    dp.include_router(build_router(settings, assistant, repository, RequestSlots(settings)))
    chat = Chat(id=5, type="private")
    owner = User(id=5, first_name="User", is_bot=False, language_code="ru")
    service = ReminderService(settings, repository)

    def message(id, text):
        return Message(
            chat=chat,
            from_user=owner,
            message_id=id,
            date=datetime.now(UTC),
            text=text,
        )

    async with Bot("123456:placeholder") as bot:
        with patch.object(Bot, "__call__", new_callable=AsyncMock) as send:
            await dp.feed_update(
                bot,
                Update(
                    update_id=1,
                    message=message(
                        1,
                        "Пакко, присылай главные новости об ИИ каждый день в 9 утра",
                    ),
                ),
            )
            assert "В каком часовом поясе" in send.await_args.args[0].text
            await dp.feed_update(bot, Update(update_id=2, message=message(2, "Москва")))
            assert not await service.list_reminders(owner.id)
            card = send.await_args.args[0]
            assert isinstance(card, SendMessage)
            assert "09:00" in card.text
            confirm = card.reply_markup.inline_keyboard[0][0]
            assert confirm.style == "success"
            for index in (3, 4):
                button = CallbackQuery(
                    id=str(index),
                    chat_instance="test",
                    from_user=owner,
                    data=confirm.callback_data,
                    message=message(100, card.text),
                )
                await dp.feed_update(bot, Update(update_id=index, callback_query=button))
    (job,) = await service.list_reminders(owner.id)
    assert job.spec.kind == "query"
    assert job.spec.rule == "daily"
    assert job.spec.timezone == "Europe/Moscow"
    assert job.spec.local_start.strftime("%H:%M") == "09:00"
    assert "дайджест" in job.spec.content

    from pakko.llm.client import LLMResult, LLMUsage
    from pakko.llm.evidence import Citation, EvidenceBundle, Source
    from pakko.search.decision import SearchPolicy
    from pakko.telegram.reminders import deliver_reminder

    source = "https://example.org/news"

    async def perform_search(messages, **kwargs):
        assert kwargs["search_policy"] == SearchPolicy.REQUIRED
        assert "дайджест главных новостей об ИИ" in repr(messages)
        return LLMResult(
            f"Сегодня опубликован отчёт. [Источник]({source})",
            LLMUsage(web_search_calls=1),
            settings.openai_model,
            web_search_used=True,
            evidence=EvidenceBundle(
                (Source("s1", source, None, "example.org", datetime.now(UTC)),),
                (Citation("s1", 0, 0, 7, "Release"),),
            ),
        )

    llm.create_response.side_effect = perform_search
    (lease,) = await service.claim(job.due)
    transport = AsyncMock()
    await deliver_reminder(transport, service, lease, assistant=assistant, clock=lambda: job.due)
    digest = transport.send_message.await_args.args[1]
    assert "Сегодня опубликован отчёт" in digest and source in digest
    (next_run,) = await service.list_reminders(owner.id)
    assert next_run.last_outcome == "sent"
    assert next_run.due.date().toordinal() == job.due.date().toordinal() + 1


async def test_settings_home_has_sections_without_flat_options(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "settings.db",
        enable_web_search=False,
        enable_long_term_memory=True,
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.structured_response.return_value = ControlInterpretation(
        actions=[], answer="", intent="answer", requests=[], answer_requires_actions=False
    )
    assistant = AssistantService(
        settings,
        MemoryService(settings, repository),
        llm,
        SummarizationService(settings, repository, llm),
    )
    dp = Dispatcher()
    dp.include_router(build_router(settings, assistant, repository, RequestSlots(settings)))
    user = User(id=5, first_name="User", is_bot=False, language_code="en")
    message = Message(
        chat=Chat(id=5, type="private"),
        from_user=user,
        message_id=1,
        date=datetime.now(UTC),
        text="/settings",
    )
    async with Bot("123456:placeholder") as bot:
        with patch.object(Bot, "__call__", new_callable=AsyncMock) as send:
            await dp.feed_update(bot, Update(update_id=1, message=message))
            panel = send.await_args.args[0]
            assert "Pakko settings" in panel.text
            labels = [button.text for row in panel.reply_markup.inline_keyboard for button in row]
            assert any("Scheduled tasks" in label for label in labels)
            assert any("Privacy" in label for label in labels)
            assert "Brief" not in labels

            def button_for(markup, suffix):
                return next(
                    button
                    for row in markup.inline_keyboard
                    for button in row
                    if button.callback_data.endswith(suffix)
                )

            async def click(button, callback_id, actor=user):
                await dp.feed_update(
                    bot,
                    Update(
                        update_id=callback_id,
                        callback_query=CallbackQuery(
                            id=str(callback_id),
                            chat_instance="settings",
                            from_user=actor,
                            message=message,
                            data=button.callback_data,
                        ),
                    ),
                )
                return send.await_args.args[0]

            home = panel.reply_markup
            for index, (section, heading) in enumerate(
                (
                    ("answers", "Answers"),
                    ("search", "Web search"),
                    ("memory", "Memory"),
                    ("tasks", "Scheduled tasks"),
                    ("appearance", "Appearance"),
                    ("personal", "Personal settings"),
                    ("privacy", "Privacy"),
                ),
                2,
            ):
                view = await click(button_for(home, "nav:" + section), index * 2)
                assert heading in view.text
                if section == "search":
                    assert "Disabled on this installation" in view.text
                    assert len(view.reply_markup.inline_keyboard) == 1
                panel = await click(button_for(view.reply_markup, "nav:home"), index * 2 + 1)
                assert "Pakko settings" in panel.text

            view = await click(button_for(home, "nav:answers"), 20)
            brief = button_for(view.reply_markup, "set:detail:brief")
            other = User(id=6, first_name="Other", is_bot=False, language_code="en")
            await click(brief, 21, other)
            route = await repository.conversation(5, None, None)
            assert route.detail == "auto"
            with patch.object(
                repository,
                "set_conversation_preference",
                side_effect=OperationalError("test failure"),
            ):
                error = await click(brief, 22)
            assert "couldn't save" in error.text
            assert (await repository.conversation(5, None, None)).detail == "auto"
            changed = await click(brief, 23)
            selected = button_for(changed.reply_markup, "set:detail:brief")
            assert selected.style == "success" and selected.text.startswith("✓ ")
            assert (await repository.conversation(5, None, None)).detail == "brief"
            with patch("pakko.telegram.settings_menu.monotonic", return_value=float("inf")):
                stale = await click(button_for(changed.reply_markup, "set:detail:detailed"), 24)
            assert "expired" in stale.text
            assert (await repository.conversation(5, None, None)).detail == "brief"


@pytest.mark.parametrize(
    ("text", "normalized", "rule", "value"),
    [
        (
            "Пакко, Не дай мне забыть про встречу завтра в 15:00",
            "Не дай мне забыть про встречу завтра в 15:00",
            "once",
            "15:00",
        ),
        (
            "@pakkkobot Напоминай каждый день в девять утра пить воду",
            "Напоминай каждый день в девять утра пить воду",
            "daily",
            "09:00",
        ),
        (
            "Pakko, Remind me tomorrow at 9 AM to check Pakko",
            "Remind me tomorrow at 9 AM to check Pakko",
            "once",
            "09:00",
        ),
        (
            "Remind me every Monday at 10 to check Pakko",
            "Remind me every Monday at 10 to check Pakko",
            "weekly",
            "10:00",
        ),
        ("Переведи: «Напомни завтра в 16:00 оплатить счёт»", "", "", ""),
    ],
)
async def test_task_selection_handles_direct_text_but_skips_translation(
    tmp_path,
    text,
    normalized,
    rule,
    value,
):
    from pakko.llm.client import LLMResult, LLMUsage

    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        telegram_bot_username="pakkkobot",
        database_path=tmp_path / "intents.db",
        enable_reminders=True,
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    await repository.set_user_preference(5, "timezone", "UTC")
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.structured_response.return_value = ControlInterpretation(
        actions=[], answer="", intent="answer", requests=[], answer_requires_actions=False
    )
    llm.create_response.return_value = LLMResult(
        "Translated text",
        LLMUsage(),
        settings.openai_model,
    )

    def extract(messages, model, **kwargs):
        assert messages[-1]["content"] == (normalized if rule else text)
        if not rule:
            assert json.loads(messages[-2]["content"])["control_request"] == ""
        return model.model_validate(
            {
                "actions": [
                    {
                        "operation": "create_reminder",
                        "kind": "reminder",
                        "title": "",
                        "content": "check Pakko",
                        "condition": "",
                        "target": "",
                        "timezone": "",
                        "rule": rule or "once",
                        "date": "tomorrow" if rule == "once" else "",
                        "time": value or "16:00",
                        "weekday": 0 if rule == "weekly" else None,
                        "relative_minutes": None,
                        "missing": "",
                        "web_required": False,
                        "interval_minutes": None,
                    }
                ],
                "answer": "",
                "intent": "control",
                "task": {
                    "mode": "independent",
                    "episode": 0,
                    "parameters": [],
                    "memory": [],
                    "tools": [],
                    "resolved_request": "",
                },
                "requests": [messages[-1]["content"]],
                "answer_requires_actions": False,
            }
        )

    llm.structured_response.side_effect = extract
    assistant = AssistantService(
        settings,
        MemoryService(settings, repository),
        llm,
        SummarizationService(settings, repository, llm),
    )
    dispatcher = Dispatcher()
    dispatcher.include_router(build_router(settings, assistant, repository, RequestSlots(settings)))
    message = Message(
        chat=Chat(id=5, type="private"),
        from_user=User(id=5, first_name="User", is_bot=False),
        message_id=1,
        date=datetime.now(UTC),
        text=text,
    )
    async with Bot("123456:placeholder") as bot:
        with patch.object(Bot, "__call__", new_callable=AsyncMock):
            await dispatcher.feed_update(bot, Update(update_id=1, message=message))
    jobs = await ReminderService(settings, repository).list_reminders(5)
    if not rule:
        assert not jobs
        llm.structured_response.assert_awaited_once()
        llm.create_response.assert_awaited_once()
        assert not llm.create_response.await_args.kwargs["use_web_search"]
        return
    (job,) = jobs
    assert (job.spec.rule, job.spec.local_start.strftime("%H:%M")) == (rule, value)
    assert job.spec.content == "check Pakko"
    if rule == "weekly":
        assert job.spec.local_start.weekday() == 0


async def test_natural_management_requires_confirmation_before_task_is_changed(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "manage-tasks.db",
        enable_reminders=True,
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    await repository.set_user_preference(5, "timezone", "UTC")
    now = datetime.now(UTC)
    first_due = (now + timedelta(days=2)).replace(
        hour=9,
        minute=0,
        second=0,
        microsecond=0,
    )
    service = ReminderService(settings, repository)
    original = await service.create_reminder(
        5,
        ReminderSpec("Проверить отчёт", first_due.replace(tzinfo=None), "UTC"),
        now,
    )
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.structured_response.return_value = ControlInterpretation(
        actions=[], answer="", intent="answer", requests=[], answer_requires_actions=False
    )
    client_intents = {
        "Какие у меня есть напоминания?": ("list_reminders", ""),
        "Перенеси напоминание про отчёт на завтра": ("update_reminder", "tomorrow"),
        "Отмени напоминание про отчёт": ("cancel_reminder", ""),
    }

    def extract(messages, model, **kwargs):
        operation, date = client_intents[messages[-1]["content"]]
        return model.model_validate(
            {
                "actions": [
                    {
                        "operation": operation,
                        "kind": "reminder",
                        "title": "",
                        "content": "",
                        "condition": "",
                        "target": "отчёт",
                        "timezone": "",
                        "rule": "once",
                        "date": date,
                        "time": "",
                        "weekday": None,
                        "relative_minutes": None,
                        "missing": "",
                        "web_required": False,
                        "interval_minutes": None,
                    }
                ],
                "answer": "",
                "intent": "control",
                "task": {
                    "mode": "independent",
                    "episode": 0,
                    "parameters": [],
                    "memory": [],
                    "tools": [],
                    "resolved_request": "",
                },
                "requests": [messages[-1]["content"]],
                "answer_requires_actions": False,
            }
        )

    llm.structured_response.side_effect = extract
    assistant = AssistantService(
        settings,
        MemoryService(settings, repository),
        llm,
        SummarizationService(settings, repository, llm),
    )
    dp = Dispatcher()
    dp.include_router(build_router(settings, assistant, repository, RequestSlots(settings)))
    chat = Chat(id=5, type="private")
    owner = User(id=5, first_name="User", is_bot=False, language_code="ru")

    def message(id, text):
        return Message(
            chat=chat,
            from_user=owner,
            message_id=id,
            date=datetime.now(UTC),
            text=text,
        )

    async with Bot("123456:placeholder") as bot:
        with patch.object(Bot, "__call__", new_callable=AsyncMock) as send:

            async def submit(index, text):
                await dp.feed_update(bot, Update(update_id=index, message=message(index, text)))
                return send.await_args.args[0]

            async def click(index, card):
                button = card.reply_markup.inline_keyboard[0][0]
                await dp.feed_update(
                    bot,
                    Update(
                        update_id=index,
                        callback_query=CallbackQuery(
                            id=str(index),
                            chat_instance="tasks",
                            from_user=owner,
                            message=message(index + 100, card.text),
                            data=button.callback_data,
                        ),
                    ),
                )

            panel = await submit(1, "Какие у меня есть напоминания?")
            assert "Проверить отчёт" in panel.text
            preview = await submit(2, "Перенеси напоминание про отчёт на завтра")
            assert (await service.list_reminders(5))[0].due == first_due
            await click(3, preview)
            (rescheduled,) = await service.list_reminders(5)
            assert rescheduled.id == original.id and rescheduled.due == first_due - timedelta(
                days=1
            )
            remove = await submit(4, "Отмени напоминание про отчёт")
            assert "Удалить задачу" in remove.text
            assert len(await service.list_reminders(5)) == 1
            await click(5, remove)
            assert not await service.list_reminders(5)
