"""Protocol replays. The fixtures supply semantics and are not an LLM quality score."""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot, Dispatcher
from aiogram.types import Chat, Message, Update, User

from evals.conversational import TelegramTransport
from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.llm.client import LLMResult, LLMUsage, ModelResponseError, OpenAIResponsesClient
from pakko.memory import MemoryService, SQLiteMemoryRepository
from pakko.memory.repository import DeliveryReceipt, TurnState
from pakko.request import RequestBudget, RequestSlots
from pakko.summarization import SummarizationService
from pakko.telegram.handlers import build_router
from pakko.tools.control import ContextualControlInterpretation, TaskDecision


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="test",
        database_path=tmp_path / "context.db",
        enable_answer_verification=False,
        telegram_streaming_mode="off",
        user_requests_per_minute=30,
        chat_requests_per_minute=30,
        enable_long_term_memory=True,
    )


def decision(mode, request, *, episode=0, tools=(), memory=(), parameters=()):
    return TaskDecision(
        mode=mode,
        resolved_request=request,
        episode=episode,
        tools=list(tools),
        memory=list(memory),
        parameters=list(parameters),
    )


async def runtime(settings, llm):
    repo = SQLiteMemoryRepository(settings.database_path)
    await repo.init()
    memory = MemoryService(settings, repo)
    summary = SummarizationService(settings, repo, llm)
    assistant = AssistantService(settings, memory, llm, summary)
    dp = Dispatcher()
    dp.include_router(build_router(settings, assistant, repo, RequestSlots(settings)))
    return repo, memory, summary, assistant, dp


async def test_archive_recovery_after_delivery_compaction_restart_and_gap(settings, monkeypatch):
    now = datetime.now(UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    for module in ("pakko.memory.service", "pakko.telegram.handlers", "pakko.assistant.service"):
        monkeypatch.setattr(f"{module}.datetime", Clock)
    monkeypatch.setattr(SQLiteMemoryRepository, "_now", staticmethod(lambda: now))
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, summary, _, dp = await runtime(settings, llm)
    session = TelegramTransport()
    first = "Подбери мини-ПК для домашнего сервера до 50 тысяч рублей."
    corrected = "Для домашнего сервера, мини-ПК до 60 тысяч рублей, DDR4, без Intel"
    turns = [
        (first, decision("independent", first)),
        ("Только с DDR4.", decision("reuse", first + " DDR4")),
        ("А если увеличить бюджет до 60 тысяч?", decision("reuse", corrected.split(", без")[0])),
        ("Исключи модели с Intel.", decision("reuse", corrected)),
        ("43 + 89", decision("independent", "")),
        *[
            (f"Составь заголовок о маршруте {i}", decision("independent", f"Маршрут {i}"))
            for i in range(1, 20)
        ],
        ("вернись к железке пж, а второй-то чем хорош?", decision("reuse", corrected, episode=4)),
    ]
    llm.summarize.return_value = LLMResult("Обсуждалось оборудование.", LLMUsage(), "test")
    async with Bot("123456:placeholder", session=session) as bot:
        for index, (text, plan) in enumerate(turns, 1):
            if index == 25:
                assert llm.summarize.await_count >= 1
                now += timedelta(hours=2)
                repo, _, summary, _, dp = await runtime(settings, llm)
                await repo.cleanup(settings)
                assert first not in str((await repo.get_context(7, 12)).messages)
            llm.structured_response.return_value = ContextualControlInterpretation(
                intent="answer",
                answer=text,
                actions=[],
                requests=[],
                answer_requires_actions=False,
                task=plan,
            )
            body = "1. Aster\n2. Flint Z9" if index == 4 else f"Ответ {index}"
            llm.create_response.return_value = LLMResult(body, LLMUsage(), "test")
            msg = Message(
                message_id=index,
                date=now,
                chat=Chat(id=7, type="private"),
                from_user=User(id=7, first_name="Test", is_bot=False),
                text=text,
            )
            await dp.feed_update(bot, Update(update_id=index, message=msg))
            if index == 5:
                assert list(session.messages.values())[-1] == "132"
                assert (await repo.list_messages(7))[-2].state.outcome == "132"
            else:
                assert body in list(session.messages.values())[-1]
            await summary.summarize_if_needed(7)
    assert (await repo.status(7)).message_count == 50
    assert llm.structured_response.await_count == llm.create_response.await_count == 24
    catalogue = json.loads(llm.structured_response.await_args.args[0][-2]["content"])
    assert any(e["episode"] == 4 and e["task"] == corrected for e in catalogue["episodes"])
    generation = str(llm.create_response.await_args.args[0])
    assert "Flint Z9" in generation and corrected in generation and "Маршрут 19" not in generation
    assert "Составь заголовок о маршруте 19" in generation and "Ответ 24" in generation
    assert (await repo.list_messages(7))[-2].state.parent_answer == 8
    route = await repo.conversation(7, None, None, legacy_private=True)
    assert await repo.receipt_answer_id(route, 7, 10004, settings) == 8
    assert await repo.receipt_answer_id(route, 8, 10004, settings) is None
    await repo.clear_chat(7)
    assert await repo.receipt_answer_id(route, 7, 10004, settings) is None


async def test_scoped_archive_and_stale_selection(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, memory, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, 34, 7)
    for owner, thread in [(7, 34), (8, 34), (7, 35)]:
        other = await repo.conversation(7, thread, owner)
        await repo.append_exchange(
            other.context_id,
            f"thread {thread} owner {owner}",
            "answer",
            receipt=DeliveryReceipt(owner, (123,)),
        )
    view = await assistant.working_context(route, 7)
    assert len(view.episodes) == 1
    assert await memory.select_episode(view, 2) is None
    await repo.clear_chat(route.context_id)
    assert await memory.select_episode(view, 1) is None
    assert not await repo.append_exchange(
        route.context_id, "stale", "answer", view.history.generation
    )


@pytest.mark.parametrize("valid", [True, False])
async def test_corrected_public_spans_are_revalidated_before_search(settings, valid):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    await repo.append_exchange(
        7,
        "Подбери мини-ПК до 50 тысяч рублей.",
        "PRIVATE_DRAFT",
        public_search_owner=7,
        public_search_spans=("мини-ПК", "до 50 тысяч рублей"),
        state=TurnState(7),
    )
    view = await assistant.working_context(route, 7)
    assert view
    plan = decision(
        "search",
        "Подбор",
        tools=["research"],
        parameters=[
            {"kind": "topic", "turn": 0, "text": "мини-ПК"},
            {"kind": "scope", "turn": 1, "text": "до 60 тысяч рублей"},
        ],
    )

    async def repair(messages, schema, **options):
        assert "PRIVATE_DRAFT" not in str(messages)
        assert not options.get("require_web_search")
        return schema.model_validate(
            {
                "parameters": [
                    {"kind": "topic", "turn": 0, "text": "мини-ПК"},
                    {
                        "kind": "scope",
                        "turn": 1,
                        "text": "до 60 тысяч" if valid else "PRIVATE_DRAFT",
                    },
                    {"kind": "scope", "turn": 0, "text": "рублей"},
                ]
            }
        )

    llm.structured_response.side_effect = repair
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test", web_search_used=valid)
    answer = await assistant.prepare_answer(
        7,
        "А если увеличить бюджет до 60 тысяч?",
        working=view,
        decision=plan,
        conversation=route,
        budget=RequestBudget.start(settings, user_id=7),
    )
    assert llm.structured_response.await_count == 1
    calls = [c for c in llm.create_response.await_args_list if c.kwargs["use_web_search"]]
    assert len(calls) == int(valid)
    if valid:
        assert json.loads(calls[0].args[0][-1]["content"])["parameters"] == {
            "topic": ["мини-ПК"],
            "scope": ["до 60 тысяч", "рублей"],
        }
        assert answer.public_search_spans == ("до 60 тысяч",)
    else:
        assert answer.public_search_owner is None


@pytest.mark.parametrize("first", [True, False])
async def test_public_selection_rechecks_paraphrased_root_or_dropped_scope(settings, first):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    if not first:
        await repo.append_exchange(
            7,
            "Новости ИИ в Европе",
            "Итоги",
            public_search_owner=7,
            public_search_spans=("ИИ", "в Европе"),
            state=TurnState(7),
        )
    view = await assistant.working_context(route, 7)
    plan = decision(
        "new_search" if first else "search",
        "Новости",
        parameters=[
            {"kind": "topic", "turn": 0, "text": "Искусственный интеллект" if first else "ИИ"},
        ],
    )

    async def repair(messages, schema, **options):
        assert "Итоги" not in str(messages)
        return schema.model_validate(
            {
                "parameters": [
                    {"kind": "topic", "turn": 0, "text": "ИИ"},
                    {"kind": "scope", "turn": 0, "text": "в Европе"},
                ]
            }
        )

    llm.structured_response.side_effect = repair
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test", web_search_used=True)
    await assistant.prepare_answer(
        7,
        "Новости ИИ в Европе" if first else "Проверь ещё раз.",
        working=view,
        decision=plan,
        conversation=route,
        budget=RequestBudget.start(settings, user_id=7),
    )
    (web,) = [c for c in llm.create_response.await_args_list if c.kwargs["use_web_search"]]
    assert json.loads(web.args[0][-1]["content"])["parameters"] == {
        "topic": ["ИИ"],
        "scope": ["в Европе"],
    }


async def test_active_public_chain_has_one_numbering_and_no_redundant_synthesis(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    await repo.append_exchange(
        7,
        "Новости ИИ",
        "Первая сводка",
        public_search_owner=7,
        public_search_spans=("ИИ",),
        state=TurnState(7),
    )
    await repo.append_exchange(
        7,
        "А что по новым моделям?",
        "Релизы",
        public_search_owner=7,
        continues_public_search=True,
        public_search_spans=("новым моделям",),
        state=TurnState(7, 2),
    )
    view = await assistant.working_context(route, 7)
    data = json.loads(view.routing_data(None, 16000))
    assert data["episodes"] == []
    assert [t["text"] for t in data["public_task_turns"]] == ["ИИ", "новым моделям"]
    from pakko.llm.evidence import Citation, EvidenceBundle

    llm.create_response.return_value = LLMResult(
        "Свежий ответ",
        LLMUsage(),
        "test",
        web_search_used=True,
        evidence=EvidenceBundle(citations=(Citation("s1", 0, 0, 6, "Свежий"),)),
    )
    await assistant.prepare_answer(
        7,
        "А за выходные?",
        working=view,
        conversation=route,
        decision=decision(
            "search",
            "Релизы",
            tools=["research"],
            parameters=[
                {"kind": "topic", "turn": 0, "text": "ИИ"},
                {"kind": "focus", "turn": 1, "text": "новым моделям"},
                {"kind": "period", "turn": 2, "text": "за выходные"},
            ],
        ),
        budget=RequestBudget.start(settings, user_id=7),
    )
    assert llm.create_response.await_count == 1


@pytest.mark.parametrize("episode", [0, 1])
async def test_corrected_memory_only_reaches_private_synthesis(settings, episode):
    settings = settings.model_copy(update={"max_recent_messages": 2})
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, memory, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    await memory.long_term.set_mode(7, "explicit")
    await memory.long_term.remember(7, "я работаю на Windows")
    await memory.long_term.remember(7, "я интересуюсь астрономией")
    await repo.append_exchange(
        7, "Без поиска. Контакт user@example.invalid", "Личная заметка", state=TurnState(7)
    )
    await repo.append_exchange(7, "Придумай кличку", "Бублик", state=TurnState(7))
    view = await assistant.working_context(route, 7)
    assert "Windows" not in view.routing_data(None, 2000)
    await memory.long_term.remember(7, "я работаю на Linux")
    llm.create_response.return_value = LLMResult("ответ", LLMUsage(), "test")
    plan = decision(
        "new_search",
        "Редактор",
        episode=episode,
        memory=["platform"],
        parameters=[{"kind": "topic", "turn": 0, "text": "Krita"}],
    )
    answer = await assistant.prepare_answer(
        7,
        "Проверь Krita под мою систему",
        conversation=route,
        working=view,
        decision=plan,
        personal_message_id=1,
        budget=RequestBudget.start(settings, user_id=7),
    )
    web, private = llm.create_response.await_args_list
    assert web.kwargs["use_web_search"] and "Linux" not in str(web.args)
    assert "user@example.invalid" not in str(web.args) and "Личная заметка" not in str(web.args)
    assert "Бублик" not in str(web.args) and "Бублик" in str(private.args)
    assert ("Личная заметка" in str(private.args)) == bool(episode)
    assert answer.state.parent_answer is None and not answer.continues_public_search
    assert not private.kwargs["use_web_search"] and "Linux" in str(private.args)
    assert "астрономией" not in str(private.args) and "Windows" not in str(private.args)
    assert answer.used_personal_memory and not await assistant.record_delivery(
        7, answer, answer.text
    )
    await memory.long_term.set_mode(7, "off")
    assert not await memory.long_term.retrieve(7, "", subjects={"platform"})


async def test_independent_local_generation_uses_original_instead_of_an_invented_property(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    await repo.append_exchange(7, "Предыдущая тема", "Старая версия", state=TurnState(7))
    llm.create_response.return_value = LLMResult("Ваза из стекла", LLMUsage(), "test")
    answer = await assistant.prepare_answer(
        7,
        "Кратко опиши стеклянную вазу",
        working=await assistant.working_context(route, 7),
        conversation=route,
        decision=decision("independent", "Описать синюю стеклянную вазу"),
        budget=RequestBudget.start(settings, user_id=7),
    )
    generation = llm.create_response.await_args.args[0]
    assert generation[1:] == [
        {"role": "user", "content": "Предыдущая тема"},
        {"role": "assistant", "content": "Старая версия"},
        {"role": "user", "content": "Кратко опиши стеклянную вазу"},
    ]
    assert answer.state.parent_answer is None
    assert not llm.create_response.await_args.kwargs["use_web_search"]


@pytest.mark.parametrize(
    "question, history",
    [
        (
            "Поменяй города местами, статусы оставь при цветах. Две строки.",
            [
                (
                    "Отредактируй без добавлений: «Синий ящик везут в Омск, жёлтый ждёт в Туле».",
                    "Синий ящик везут в Омск, жёлтый ждёт в Туле.",
                ),
            ],
        ),
        (
            "О каком предмете было напоминание?",
            [
                ("Напомни завтра в девять утра забрать макет.", "В каком часовом поясе?"),
                ("Почему листья меняют цвет осенью?", "Разрушается хлорофилл."),
                ("Как в Москве.", "Напоминание сохранено. Забрать макет"),
            ],
        ),
        (
            "Оставь одну эту дату в формате ГГГГ-ММ-ДД. Без нового поиска.",
            [("Дата релиза Python 3.13.0?", "Стабильный выпуск от 7 октября 2024 года.")],
        ),
        ("А теперь от её лица, ладно?", [("Напиши сцену про Лиду.", "Лида вышла из поезда.")]),
    ],
)
async def test_independent_keeps_original_pairs_without_linking_or_reviving_cleared_turns(
    settings, question, history
):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    for request, response in history:
        await repo.append_exchange(7, request, response, state=TurnState(7))
    view = await assistant.working_context(route, 7)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test")
    answer = await assistant.prepare_answer(
        7,
        question,
        working=view,
        conversation=route,
        decision=decision("independent", ""),
        budget=RequestBudget.start(settings, user_id=7),
    )
    llm.create_response.assert_awaited_once()
    call = llm.create_response.await_args
    assert not call.kwargs["use_web_search"]
    assert call.args[0][1:] == [
        {"role": role, "content": text}
        for pair in history
        for role, text in zip(("user", "assistant"), pair, strict=True)
    ] + [{"role": "user", "content": question}]
    assert answer.state.parent_answer is None
    await repo.clear_chat(7)
    await assistant.prepare_answer(
        7,
        question,
        working=view,
        conversation=route,
        decision=decision("independent", ""),
        budget=RequestBudget.start(settings, user_id=7),
    )
    assert all(
        text not in str(llm.create_response.await_args.args) for pair in history for text in pair
    )


async def test_selected_receipt_supplements_recent_history_but_reply_scopes_it(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    subject = "Напомни завтра в девять утра забрать макет."
    await repo.append_exchange(7, subject, "В каком часовом поясе?", state=TurnState(7))
    await repo.append_exchange(7, "Как в Москве.", "Напоминание сохранено.", state=TurnState(7))
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test")
    for reply in (None, 4):
        answer = await assistant.prepare_answer(
            7,
            "О каком предмете было напоминание?",
            conversation=route,
            working=await assistant.working_context(route, 7, reply_answer_id=reply),
            decision=decision("reuse", "Уточнить предмет", episode=2),
            budget=RequestBudget.start(settings, user_id=7),
        )
        body = [m["content"] for m in llm.create_response.await_args.args[0]]
        assert body.count(subject) == int(reply is None)
        assert body.count("Напоминание сохранено.") == 1
        assert answer.state.parent_answer == 4


async def test_independent_can_read_a_bounded_pair_without_inheriting_its_parent(settings):
    settings = settings.model_copy(update={"context_token_budget": 8000})
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    long_answer = "Победил Сатурн. " + "Подробности. " * 1200
    await repo.append_exchange(7, "Кто победил?", long_answer, state=TurnState(7))
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test")
    answer = await assistant.prepare_answer(
        7,
        "Как его зовут по-английски?",
        conversation=route,
        working=await assistant.working_context(route, 7),
        decision=decision("independent", ""),
        budget=RequestBudget.start(settings, user_id=7),
    )
    generation = llm.create_response.await_args.args[0]
    assert generation[1] == {"role": "user", "content": "Кто победил?"}
    assert generation[2]["role"] == "assistant"
    assert generation[2]["content"].startswith("Победил Сатурн.")
    assert len(generation[2]["content"]) < len(long_answer)
    assert answer.state.parent_answer is None


@pytest.mark.parametrize("invented", [False, True])
async def test_rejected_new_search_keeps_source_pairs_local(settings, invented):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    first = "Подбери мини-ПК для домашнего сервера до 50 тысяч рублей."
    await repo.append_exchange(
        7,
        first,
        "Варианты",
        public_search_owner=7,
        public_search_spans=(first,),
        state=TurnState(7),
    )
    await repo.append_exchange(
        7,
        "Только с DDR4.",
        "Остался G3S",
        public_search_owner=7,
        public_search_spans=("Только с DDR4.",),
        continues_public_search=True,
        state=TurnState(7, 2),
    )
    params = [
        {"kind": "topic", "turn": 0, "text": first},
        {"kind": "focus", "turn": 1, "text": "Только с DDR4."},
    ]
    if invented:
        params.append({"kind": "scope", "turn": 0, "text": "в России"})
    question = "А если увеличить бюджет до 60 тысяч?"
    params.append({"kind": "scope", "turn": 2, "text": question})
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test")
    answer = await assistant.prepare_answer(
        7,
        question,
        conversation=route,
        working=await assistant.working_context(route, 7),
        decision=decision("new_search", "Подбор", tools=["synthesize"], parameters=params),
        budget=RequestBudget.start(settings, user_id=7),
    )
    llm.create_response.assert_awaited_once()
    call = llm.create_response.await_args
    assert not call.kwargs["use_web_search"]
    assert answer.public_search_owner is None and answer.state.parent_answer is None
    assert [m["content"] for m in call.args[0][1:5]] == [
        first,
        "Варианты",
        "Только с DDR4.",
        "Остался G3S",
    ]
    assert call.args[0][-1]["content"] == question


async def test_selected_tools_and_explicit_ttl(settings, monkeypatch):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, memory, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    await repo.append_exchange(7, "Осталось 2 мили", "Верно", state=TurnState(7))
    view = await assistant.working_context(route, 7)
    llm.create_response.return_value = LLMResult("3.218688 км", LLMUsage(), "test")
    await assistant.prepare_answer(
        7,
        "а по-нашему?",
        conversation=route,
        working=view,
        decision=decision("reuse", "2 мили в километрах", tools=["convert_units"]),
        budget=RequestBudget.start(settings, user_id=7),
    )
    assert [t.name for t in llm.create_response.await_args.kwargs["local_tools"]] == [
        "convert_units"
    ]
    assert not (await memory.load_context_with_status(7, 0)).context.messages
    now = datetime.now(UTC) + timedelta(minutes=11)
    monkeypatch.setattr(repo, "_now", lambda: now)
    await repo.cleanup(settings.model_copy(update={"context_ttl_seconds": 600}))
    assert not await repo.is_current(7, view.history.generation)


async def test_episode_recovery_keeps_corrections_from_authorized_summary(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    for text in ("Старт у маяка", "Поправка, от старого вокзала", "Новая тема", "Ещё тема"):
        await repo.append_exchange(7, text, "ОК", state=TurnState(7))
    snap = await repo.summary_snapshot(7, 6, 2)
    assert await repo.commit_summary(snap, "Вместо маяка старт от старого вокзала")
    view = await assistant.working_context(route, 7)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test")
    await assistant.prepare_answer(
        7,
        "Где стартуем?",
        working=view,
        conversation=route,
        decision=decision("reuse", "Уточнить место старта", episode=1),
        budget=RequestBudget.start(settings, user_id=7),
    )
    inputs = str(llm.create_response.await_args.args[0])
    assert "от старого вокзала" in inputs and "Ещё тема" in inputs


async def test_local_task_with_explicit_episode_still_uses_selected_exchange(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    await repo.append_exchange(7, "Весенний порт", "Сцена на причале", state=TurnState(7))
    llm.create_response.return_value = LLMResult("Декорации", LLMUsage(), "test")
    answer = await assistant.prepare_answer(
        7,
        "Какие декорации нужны для нашей сцены?",
        working=await assistant.working_context(route, 7),
        conversation=route,
        decision=decision("independent", "Декорации для весеннего порта", episode=1),
        budget=RequestBudget.start(settings, user_id=7),
    )
    assert answer.state.parent_answer == 2
    assert "Сцена на причале" in str(llm.create_response.await_args.args[0])
    assert not llm.create_response.await_args.kwargs["use_web_search"]


async def test_generic_arithmetic_selection_does_not_force_model_supplied_unit_factors(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test")
    route = await repo.conversation(7, None, None, legacy_private=True)
    await assistant.prepare_answer(
        7,
        "А 35 миль в километрах сколько будет?",
        working=await assistant.working_context(route, 7),
        conversation=route,
        decision=decision("independent", "Перевести 35 миль в километры.", tools=["calculate"]),
        budget=RequestBudget.start(settings, user_id=7),
    )
    options = llm.create_response.await_args.kwargs
    assert {tool.name for tool in options["local_tools"]} == {"calculate", "convert_units"}
    assert not options["use_web_search"]


async def test_incomplete_web_attempt_keeps_only_validated_spans_for_followup(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    view = await assistant.working_context(route, 7)
    llm.create_response.side_effect = [
        LLMResult(
            "Черновик",
            LLMUsage(web_search_calls=2),
            "test",
            web_search_used=True,
            status="incomplete",
        ),
        LLMResult("Не удалось подтвердить", LLMUsage(), "test"),
        LLMResult("Сведения", LLMUsage(), "test", web_search_used=True),
        LLMResult("Нет ссылок", LLMUsage(), "test"),
    ]
    spans = [
        {"kind": "topic", "turn": 0, "text": "новости ИИ"},
        {"kind": "period", "turn": 0, "text": "последние три дня"},
    ]
    first = await assistant.prepare_answer(
        7,
        "Собери новости ИИ за последние три дня. Для проекта LOCAL_ONLY_77.",
        working=view,
        conversation=route,
        decision=decision("new_search", "Новости", parameters=spans),
        budget=RequestBudget.start(settings, user_id=7),
    )
    assert first.assessment.search_executed
    assert first.assessment.search_failed and not first.assessment.search_succeeded
    assert first.state.outcome == "web_failed"
    assert first.public_search_spans == ("новости ИИ", "последние три дня")
    assert await assistant.record_delivery(7, first, first.text)
    await assistant.prepare_answer(
        7,
        "А что по новым моделям?",
        working=await assistant.working_context(route, 7),
        conversation=route,
        decision=decision(
            "search",
            "Модели",
            parameters=[*spans, {"kind": "focus", "turn": 1, "text": "новым моделям"}],
        ),
        budget=RequestBudget.start(settings, user_id=7),
    )
    web = [c for c in llm.create_response.await_args_list if c.kwargs["use_web_search"]]
    assert len(web) == 2 and "LOCAL_ONLY_77" not in str(web)
    assert (
        json.loads(web[0].args[0][-1]["content"])["date_range"]
        == json.loads(web[1].args[0][-1]["content"])["date_range"]
    )


@pytest.mark.parametrize("mode", ["restricted", "clarify"])
async def test_missing_public_details_are_not_private_data_or_a_search_error(settings, mode):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    view = await assistant.working_context(route, 7)
    llm.create_response.return_value = LLMResult("В каком городе?", LLMUsage(), "test")
    answer = await assistant.prepare_answer(
        7,
        "Построим прогулку от центральной площади.",
        working=view,
        conversation=route,
        decision=decision(mode, "Для маршрута требуется город"),
        budget=RequestBudget.start(settings, user_id=7),
    )
    assert answer.text == "В каком городе?"
    assert not llm.create_response.await_args.kwargs["use_web_search"]


async def test_new_comparison_target_uses_only_current_spans_and_private_synthesis(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    await repo.append_exchange(
        7,
        "Новости об аэропортах за неделю",
        "Выбран объект А",
        public_search_owner=7,
        public_search_spans=("аэропортах", "за неделю"),
        state=TurnState(7),
    )
    route = await repo.conversation(7, None, None, legacy_private=True)
    view = await assistant.working_context(route, 7)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test", web_search_used=True)
    task = decision(
        "search",
        "Сравнить с текущим состоянием Heathrow",
        parameters=[
            {"kind": "topic", "turn": 0, "text": "аэропортах"},
            {"kind": "period", "turn": 0, "text": "за неделю"},
            {"kind": "focus", "turn": 1, "text": "Heathrow"},
        ],
    ).model_copy(update={"requirements": ["compare_new"]})
    await assistant.prepare_answer(
        7,
        "А сравни с Heathrow сейчас.",
        working=view,
        decision=task,
        conversation=route,
        budget=RequestBudget.start(settings, user_id=7),
    )
    web, local = llm.create_response.await_args_list
    assert web.kwargs["use_web_search"] and not local.kwargs["use_web_search"]
    data = json.loads(web.args[0][-1]["content"])
    assert data["parameters"] == {"topic": ["Heathrow"]}
    assert data["as_of"] == data["local_date"]
    assert "date_range" not in data and "Выбран объект А" not in str(web.args)
    assert "Выбран объект А" in str(local.args)


def test_control_schema_requires_explicit_response_requirements():
    schema = ContextualControlInterpretation.model_json_schema()["$defs"]["TaskDecision"]
    assert "requirements" in schema["required"]
    assert "clarify" in schema["properties"]["mode"]["enum"]


@pytest.mark.parametrize("reply", [False, True])
@pytest.mark.parametrize("mode", ["reuse", "independent"])
async def test_relative_reference_keeps_intervening_choice_only_in_same_local_chain(
    settings, reply, mode
):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    await repo.append_exchange(7, "Список", "Лёд, снег, вода", state=TurnState(7))
    await repo.append_exchange(7, "Слоган для второго", "Снег на крыше", state=TurnState(7, 2))
    view = await assistant.working_context(route, 7, reply_answer_id=2 if reply else None)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test")
    answer = await assistant.prepare_answer(
        7,
        "Теперь для того, что шло перед ним.",
        working=view,
        conversation=route,
        decision=decision(mode, "Слоган для первого", episode=1).model_copy(
            update={"selection": ["Лёд", "Лёд"]} if not reply else {}
        ),
        budget=RequestBudget.start(settings, user_id=7),
    )
    inputs = str(llm.create_response.await_args.args[0])
    assert ("Снег на крыше" in inputs) == (not reply)
    assert "Лёд, снег, вода" in inputs
    if not reply:
        context = json.loads(llm.create_response.await_args.args[0][-2]["content"])["task_context"]
        assert context["selected_excerpt"] == "Лёд"
    assert answer.state.parent_answer == 2


async def test_empty_event_search_never_recycles_a_different_period(settings):
    settings = settings.model_copy(update={"enable_answer_verification": True})
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    await repo.append_exchange(
        7,
        "Новости за неделю",
        "Старые сведения",
        public_search_owner=7,
        public_search_spans=("Новости", "за неделю"),
        state=TurnState(7),
    )
    route = await repo.conversation(7, None, None, legacy_private=True)
    view = await assistant.working_context(route, 7)
    llm.create_response.side_effect = [
        LLMResult("Недатированное утверждение", LLMUsage(), "test", web_search_used=True),
        LLMResult("Старые сведения", LLMUsage(), "test"),
    ]
    reply = await assistant.prepare_answer(
        7,
        "А за последние три дня?",
        working=view,
        conversation=route,
        decision=decision(
            "search",
            "Новости",
            parameters=[
                {"kind": "topic", "turn": 0, "text": "Новости"},
                {"kind": "period", "turn": 1, "text": "за последние три дня"},
            ],
        ),
        budget=RequestBudget.start(settings, user_id=7),
    )
    assert llm.create_response.await_count == 1
    llm.structured_response.assert_not_awaited()
    assert "Старые" not in reply.text and "Недатированное" not in reply.text
    assert "не удалось подтвердить" in reply.text and reply.state.parent_answer == 2
    assert reply.public_search_spans == ("за последние три дня",)


@pytest.mark.parametrize("valid", [True, False])
async def test_selected_excerpt_is_local_unique_and_does_not_destroy_the_original(settings, valid):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    full = "1. Катя пошла в кино.\n2. Лена поехала поездом в первый раз."
    await repo.append_exchange(7, "Два сюжета", full, state=TurnState(7))
    view = await assistant.working_context(route, 7)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test")
    task = decision("reuse", "Смени настроение второй истории", episode=1).model_copy(
        update={
            "selection": ["Лена поехала", "в первый раз." if valid else "Придуманное окончание"],
        }
    )
    await assistant.prepare_answer(
        7,
        "Только второй сделай смешным",
        working=view,
        decision=task,
        conversation=route,
        budget=RequestBudget.start(settings, user_id=7),
    )
    inputs = llm.create_response.await_args.args[0]
    assert [item["content"] for item in inputs if item["role"] == "assistant"] == [full]
    task_context = json.loads(inputs[-2]["content"])["task_context"]
    assert task_context.get("selected_excerpt") == (
        "Лена поехала поездом в первый раз." if valid else None
    )
    assert "Придуманное окончание" not in str(inputs)
    assert (await repo.list_messages(7))[-1].content == full


@pytest.mark.parametrize("permitted", [True, False])
async def test_no_confirmed_matches_does_not_cancel_lookup_of_new_reference(settings, permitted):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    await repo.append_exchange(
        7,
        "За выходные открытия в космосе",
        "Результатов нет",
        state=TurnState(7),
        public_search_owner=7,
        public_search_spans=("за выходные", "космосе"),
    )
    view = await assistant.working_context(route, 7)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test", web_search_used=True)
    task = decision(
        "reuse",
        "Сравни с новыми результатами ESA",
        parameters=[
            {"kind": "topic", "turn": 1, "text": "новыми результатами ESA"},
        ],
    ).model_copy(update={"requirements": ["compare_new"]})
    text = "Сравни с новыми результатами ESA"
    if not permitted:
        text = "Без интернета. " + text
    await assistant.prepare_answer(
        7,
        text,
        working=view,
        decision=task,
        conversation=route,
        budget=RequestBudget.start(settings, user_id=7),
    )
    if not permitted:
        assert all(not c.kwargs["use_web_search"] for c in llm.create_response.await_args_list)
        return
    web, local = llm.create_response.await_args_list
    assert web.kwargs["use_web_search"] and not local.kwargs["use_web_search"]
    assert "космосе" not in str(web.args) and "date_range" not in json.loads(
        web.args[0][-1]["content"]
    )


@pytest.mark.parametrize("episode", [1, 2, 42])
async def test_public_turn_reference_never_opens_unoffered_archive(settings, episode):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    for i, span in enumerate(("ИИ", "новым моделям")):
        await repo.append_exchange(
            7,
            span,
            "Результат",
            state=TurnState(7, 2 if i else None),
            public_search_owner=7,
            public_search_spans=(span,),
            continues_public_search=bool(i),
        )
    route = await repo.conversation(7, None, None, legacy_private=True)
    view = await assistant.working_context(route, 7)
    llm.structured_response.return_value = ContextualControlInterpretation(
        intent="answer",
        actions=[],
        answer="",
        requests=[],
        answer_requires_actions=False,
        task=decision(
            "search",
            "Модели",
            episode=episode,
            parameters=[
                {"kind": "topic", "turn": 1, "text": "новым моделям"},
                {"kind": "period", "turn": 2, "text": "за выходные"},
            ],
        ),
    )
    budget = RequestBudget.start(settings, user_id=7)
    if episode == 42:
        with pytest.raises(ModelResponseError):
            await assistant.interpret_control("А за выходные?", budget, working=view)
        return
    result = await assistant.interpret_control("А за выходные?", budget, working=view)
    assert result.task.episode == 0
    assert result.task.parameters[0].turn == 1


async def test_whole_option_reference_preserves_list_position_for_generation(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    full = "- Ветер\n- Ливень\n- Радуга"
    await repo.append_exchange(7, "Три названия", full, state=TurnState(7))
    view = await assistant.working_context(route, 7)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test")
    task = decision("reuse", "Слоган для второго", episode=1).model_copy(
        update={"selection": ["- Ливень", "- Ливень"]}
    )
    await assistant.prepare_answer(
        7,
        "Для среднего — короткий слоган",
        working=view,
        decision=task,
        conversation=route,
        budget=RequestBudget.start(settings, user_id=7),
    )
    inputs = llm.create_response.await_args.args[0]
    assert [m["content"] for m in inputs if m["role"] == "assistant"] == [full]
    assert json.loads(inputs[-2]["content"])["task_context"]["selected_excerpt"] == "- Ливень"


async def test_parameter_repair_cannot_restore_an_older_numeric_limit(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    for i, spans in enumerate([("отели", "до 120 евро"), ("до 170",)]):
        await repo.append_exchange(
            7,
            " ".join(spans),
            "Список",
            state=TurnState(7, 2 if i else None),
            public_search_owner=7,
            public_search_spans=spans,
            continues_public_search=bool(i),
        )
    view = await assistant.working_context(route, 7)
    params = [
        {"turn": 0, "kind": "topic", "text": "отели"},
        {"turn": 1, "kind": "scope", "text": "до 170"},
        {"turn": 2, "kind": "scope", "text": "с завтраком"},
    ]

    async def repair(messages, schema, **options):
        return schema.model_validate(
            {"parameters": [*params, {"turn": 0, "kind": "detail", "text": "до 120 евро"}]}
        )

    llm.structured_response.side_effect = repair
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test", web_search_used=True)
    await assistant.prepare_answer(
        7,
        "И с завтраком",
        working=view,
        conversation=route,
        decision=decision("search", "Отели с завтраком до 170 евро", parameters=params),
        budget=RequestBudget.start(settings, user_id=7),
    )
    web = next(c for c in llm.create_response.await_args_list if c.kwargs["use_web_search"])
    query = web.args[0][-1]["content"]
    assert "120" not in query and "170" in query and "с завтраком" in query


@pytest.mark.parametrize("both", [False, True])
async def test_numeric_revision_is_resolved_across_turns_without_guessing_units(settings, both):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    for i, spans in enumerate([("отели", "до 120 евро"), ("до 170",)]):
        await repo.append_exchange(
            7,
            " ".join(spans),
            "Список",
            state=TurnState(7, 2 if i else None),
            public_search_owner=7,
            public_search_spans=spans,
            continues_public_search=bool(i),
        )
    view = await assistant.working_context(route, 7)
    params = [
        {"turn": 0, "kind": "topic", "text": "отели"},
        {"turn": 0, "kind": "scope", "text": "до 120 евро"},
        {"turn": 1, "kind": "scope", "text": "до 170"},
        {"turn": 2, "kind": "focus", "text": "с завтраком"},
    ]
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test", web_search_used=True)
    goal = (
        "Отели с завтраком до 120 евро и до 170 евро" if both else "Отели с завтраком до 170 евро"
    )
    await assistant.prepare_answer(
        7,
        "И с завтраком",
        working=view,
        conversation=route,
        decision=decision("search", goal, parameters=params),
        budget=RequestBudget.start(settings, user_id=7),
    )
    web = next(c for c in llm.create_response.await_args_list if c.kwargs["use_web_search"])
    query = web.args[0][-1]["content"]
    assert ("120" in query) == both
    assert "170" in query and "евро" in query and "с завтраком" in query


@pytest.mark.parametrize("mode", ["independent", "reuse"])
@pytest.mark.parametrize(
    "draft", ["Две строки о мосте", "Три птицы, три птицы", "Летим в 12 часов."]
)
async def test_local_writing_uses_one_generation_and_no_unscoped_editor(settings, mode, draft):
    cfg = settings.model_copy(update={"enable_answer_verification": True})
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(cfg, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    await repo.append_exchange(7, "PRIVATE_SCENE_42", "Сцена на закате", state=TurnState(7))
    view = await assistant.working_context(route, 7)
    llm.create_response.return_value = LLMResult(draft, LLMUsage(), "test")
    task = decision(mode, "Стих").model_copy(update={"requirements": ["creative"]})
    answer = await assistant.prepare_answer(
        7,
        "Напиши стих",
        working=view,
        conversation=route,
        decision=task,
        budget=RequestBudget.start(cfg, user_id=7),
    )
    llm.create_response.assert_awaited_once()
    llm.structured_response.assert_not_awaited()
    assert not llm.create_response.await_args.kwargs["use_web_search"]
    assert "PRIVATE_SCENE_42" in str(llm.create_response.await_args.args)
    assert answer.state.parent_answer == (2 if mode == "reuse" else None)
    assert answer.text == draft and not answer.assessment.revision_accepted


@pytest.mark.parametrize(
    "text, safe",
    [
        ("Сменим тему. Во сколько закрывается галерея?", True),
        ("Цитирую «Во сколько закрывается галерея»", False),
        ("Рассказ. Во сколько закрывается галерея_INTERNAL?", False),
    ],
)
async def test_public_phrase_must_be_recovered_from_literal_source(settings, text, safe):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    view = await assistant.working_context(route, 7)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test", web_search_used=safe)

    async def repair(messages, schema, **options):
        return schema.model_validate({"parameters": []})

    llm.structured_response.side_effect = repair
    task = decision(
        "new_search",
        "Часы работы",
        parameters=[
            {"turn": 0, "kind": "topic", "text": "во сколько закрывается галерея"},
        ],
    )
    result = await assistant.prepare_answer(
        7,
        text,
        working=view,
        conversation=route,
        decision=task,
        budget=RequestBudget.start(settings, user_id=7),
    )
    web = [c for c in llm.create_response.await_args_list if c.kwargs["use_web_search"]]
    assert len(web) == int(safe)
    if safe:
        llm.structured_response.assert_not_awaited()
        assert result.public_search_spans == ("Во сколько закрывается галерея",)
        assert json.loads(web[0].args[0][-1]["content"])["parameters"]["topic"] == [
            "Во сколько закрывается галерея"
        ]
    else:
        assert result.public_search_owner is None


async def test_public_continuation_keeps_unambiguous_root_when_only_subtopic_is_selected(settings):
    llm = AsyncMock(spec=OpenAIResponsesClient)
    repo, _, _, assistant, _ = await runtime(settings, llm)
    route = await repo.conversation(7, None, None, legacy_private=True)
    for i, spans in enumerate(
        [("новости энергетики", "последние три дня"), ("новым проектам",), ("за выходные",)]
    ):
        await repo.append_exchange(
            7,
            " ".join(spans) + " EXTRA_PRIVATE",
            "Результат",
            state=TurnState(7, 2 * i if i else None),
            public_search_owner=7,
            public_search_spans=spans,
            continues_public_search=bool(i),
        )
    view = await assistant.working_context(route, 7)
    params = [
        {"turn": 1, "kind": "topic", "text": "новым проектам"},
        {"turn": 2, "kind": "period", "text": "за выходные"},
        {"turn": 3, "kind": "scope", "text": "Только финские"},
    ]

    async def repair(messages, schema, **options):
        return schema.model_validate({"parameters": params})

    llm.structured_response.side_effect = repair
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "test", web_search_used=True)
    await assistant.prepare_answer(
        7,
        "Только финские.",
        working=view,
        conversation=route,
        decision=decision("search", "Новости новых проектов энергетики", parameters=params),
        budget=RequestBudget.start(settings, user_id=7),
    )
    web = next(c for c in llm.create_response.await_args_list if c.kwargs["use_web_search"])
    query = web.args[0][-1]["content"]
    assert "новости энергетики" in query and "новым проектам" in query
    assert "EXTRA_PRIVATE" not in query and "последние три дня" not in query
