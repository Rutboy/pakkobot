import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from sqlite3 import OperationalError
from struct import pack
from unittest.mock import AsyncMock, patch

import aiosqlite
import httpx2
import pytest
from aiogram import Bot, Dispatcher
from aiogram.exceptions import (
    ClientDecodeError,
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
)
from aiogram.methods import (
    AnswerCallbackQuery,
    DeleteMessage,
    EditMessageReplyMarkup,
    SendDocument,
    SendMessage,
    SendMessageDraft,
    SendRichMessage,
    SendRichMessageDraft,
)
from aiogram.types import (
    CallbackQuery,
    Chat,
    Document,
    Message,
    MessageGenerationStopped,
    PhotoSize,
    Update,
    User,
    Voice,
)
from openai import AsyncOpenAI

from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.files import validated_artifact
from pakko.llm.client import LLMResult, LLMUsage, OpenAIResponsesClient
from pakko.llm.evidence import Citation, EvidenceBundle, Source
from pakko.memory import MemoryService, SQLiteMemoryRepository
from pakko.memory.repository import AnswerLink, DeliveryReceipt
from pakko.request import RequestSlots, Stage
from pakko.search.decision import SearchPolicy
from pakko.summarization import SummarizationService
from pakko.telegram.handlers import build_router
from pakko.telegram.triggers import explicit_reply_id, has_direct_text, normalize_message
from pakko.tools.control import ContextualControlInterpretation, ControlInterpretation


@pytest.mark.parametrize("delivery", ["plain", "reply", "topic", "topic_reply"])
async def test_real_news_dialog_preserves_scope_and_resolves_weekend(
    runtime, monkeypatch, delivery, caplog
):
    bot, _, _, repository = runtime
    caplog.set_level("INFO", logger="pakko.telegram.handlers")
    thread = 7 if delivery.startswith("topic") else None
    now = datetime(2026, 12, 7, 12, tzinfo=UTC)

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz else now.replace(tzinfo=None)

    monkeypatch.setattr("pakko.assistant.service.datetime", FrozenDateTime)
    monkeypatch.setattr("pakko.memory.service.datetime", FrozenDateTime)
    monkeypatch.setattr("pakko.telegram.handlers.datetime", FrozenDateTime)
    monkeypatch.setattr(repository, "_now", lambda: now)
    transport_messages = []
    search_calls = []
    synthesis_calls = []
    routed_requests = []
    first = (
        "Пакко, собери дайджест новостей про ИИ за последние 3 дня. "
        "Давай без хуйни только. Только самое главное"
    )
    second = "А по релизам новых моделей что?"
    third = "Ты чо еблан? За выходные какие релизы были?"
    fourth = "Только китайские."
    fifth = "Сравни их с последними моделями OpenAI."

    def interpret(raw, schema):
        data = dict(
            actions=[], answer=raw, intent="answer", requests=[], answer_requires_actions=False
        )
        if (
            raw not in (second, third, fourth, fifth)
            and schema == "ContextualControlInterpretation"
        ):
            data["task"] = {
                "episode": 0,
                "memory": [],
                "tools": [],
                "mode": "new_search",
                "resolved_request": raw,
                "parameters": [
                    {"kind": "topic", "turn": 0, "text": "ИИ"},
                    {"kind": "period", "turn": 0, "text": "последние 3 дня"},
                    {"kind": "detail", "turn": 0, "text": "Только самое главное"},
                ],
            }
        if raw in (second, third, fourth, fifth) and schema == "ContextualControlInterpretation":
            period_turn, period = (0, "последние 3 дня") if raw == second else (2, "За выходные")
            data["task"] = {
                "episode": 0,
                "memory": [],
                "tools": [],
                "mode": "search",
                "resolved_request": raw,
                "parameters": [
                    {"kind": "topic", "turn": 0, "text": "ИИ"},
                    {"kind": "focus", "turn": 1, "text": "релизам новых моделей"},
                    {"kind": "detail", "turn": 0, "text": "Только самое главное"},
                    {"kind": "period", "turn": period_turn, "text": period},
                ],
            }
        if raw == fourth:
            data["task"]["parameters"].append({"kind": "scope", "turn": 3, "text": "китайские"})
        if raw == fifth:
            data["task"]["tools"] = ["synthesize"]
            data["task"]["resolved_request"] = (
                "Сравнить китайские релизы за выходные с последними моделями OpenAI"
            )
            data["task"]["parameters"] = [
                {"kind": "topic", "turn": 4, "text": "последними моделями OpenAI"}
            ]
        return json.dumps(data, ensure_ascii=False)

    def responses(request):
        assert request.method == "POST" and request.url.path == "/v1/responses"
        body = json.loads(request.content)
        messages = body["input"]
        output = []
        annotations = []
        if schema := body.get("text", {}).get("format", {}).get("name"):
            assert schema == "ContextualControlInterpretation"
            assert "ROOT_CANARY" not in str(messages)
            raw = messages[-1]["content"]
            routed_requests.append(raw)
            content = interpret(raw, schema)
        elif not body.get("tools"):
            synthesis_calls.append(messages)
            content = "Сравнение выпусков."
        else:
            assert body["tool_choice"] == SearchPolicy.REQUIRED
            assert [tool["type"] for tool in body["tools"]] == ["web_search"]
            search_calls.append(messages)
            output.append(
                {
                    "id": "ws_test",
                    "type": "web_search_call",
                    "status": "completed",
                    "action": {"type": "search", "queries": ["AI model release dates"]},
                }
            )
            content = "Сведения о релизах моделей. ANSWER_CANARY_42"
            if len(search_calls) == 4:
                content += " Ранее выбранный вариант А."
            if len(search_calls) == 5:
                content += " Дополнительный вариант Б."
            annotations.append(
                {
                    "type": "url_citation",
                    "start_index": 0,
                    "end_index": 26,
                    "url": "https://example.test/releases",
                    "title": "Release notes",
                }
            )
        output.append(
            {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": content, "annotations": annotations}],
            }
        )
        return httpx2.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": now.timestamp(),
                "status": "completed",
                "model": body["model"],
                "output": output,
                "usage": {"input_tokens": 30, "output_tokens": 20, "total_tokens": 50},
            },
        )

    async def telegram(current_bot, method, **kwargs):
        if isinstance(method, SendMessage):
            delivered = Message(
                message_id=100 + len(transport_messages),
                message_thread_id=thread,
                is_topic_message=True if thread else None,
                date=now,
                chat=Chat(id=1, type="private"),
                from_user=User(id=bot.id, first_name="Pakko", is_bot=True, username="pakkkobot"),
                text=method.text,
            ).as_(current_bot)
            transport_messages.append(delivered)
            return delivered
        return True

    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        enable_answer_verification=False,
        telegram_streaming_mode="off",
        openai_request_retries=0,
    )
    transport = httpx2.MockTransport(responses)
    async with AsyncOpenAI(
        api_key="placeholder",
        base_url="https://provider.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=transport, trust_env=False),
    ) as sdk:
        with patch("pakko.llm.client.AsyncOpenAI", return_value=sdk):
            llm = OpenAIResponsesClient(settings)
        summary = SummarizationService(settings, repository, llm)
        assistant = AssistantService(settings, MemoryService(settings, repository), llm, summary)
        dispatcher = Dispatcher()
        dispatcher.include_router(
            build_router(settings, assistant, repository, RequestSlots(settings))
        )
        with patch.object(bot.session, "make_request", telegram):
            for index, content in enumerate((first, second, third, fourth, fifth), 1):
                update = message_update(index, content, message_id=10 + index)
                if thread:
                    raw = update.model_dump(mode="json", by_alias=True, exclude_none=True)
                    raw["message"].update(
                        is_topic_message=True,
                        message_thread_id=7,
                        reply_to_message={
                            "message_id": 7,
                            "date": 1796600000,
                            "chat": {"id": 1, "type": "private", "first_name": "Test"},
                            "from": {"id": bot.id, "first_name": "Pakko", "is_bot": True},
                            "is_topic_message": True,
                            "message_thread_id": 7,
                            "forum_topic_created": {"name": "ROOT_CANARY", "icon_color": 7322096},
                        },
                    )
                    update = Update.model_validate(raw)
                if delivery.endswith("reply") and index > 1:
                    reply = update.message.model_copy(
                        update={"reply_to_message": transport_messages[-1]}
                    )
                    update = update.model_copy(update={"message": reply})
                await dispatcher.feed_update(bot, update)
                route = await repository.conversation(1, thread, None, legacy_private=not thread)
                records = await repository.list_messages(route.context_id)
                assert len(records) == index * 2
                assert records[-2].state.task
                assert records[-2].state.parent_answer == (records[-3].id if index > 1 else None)
                assert records[-2].public_search_owner == 1
                assert "https://example.test/releases" in transport_messages[-1].text

    assert len(search_calls) == 5
    followup, weekend, china, comparison = [
        json.loads(call[-1]["content"]) for call in search_calls[1:]
    ]
    assert china["date_range"] == weekend["date_range"]
    assert china["parameters"]["scope"] == ["китайские"]
    assert "date_range" not in comparison
    assert comparison["parameters"] == {"topic": ["последними моделями OpenAI"]}
    assert len(synthesis_calls) == 1
    assert "Ранее выбранный вариант А" in str(synthesis_calls)
    assert "Дополнительный вариант Б" in str(synthesis_calls)
    assert "Сравнение выпусков" in transport_messages[-1].text
    assert followup["date_range"] == {"from": "2026-12-05", "through": "2026-12-07"}
    assert weekend["date_range"] == {"from": "2026-12-05", "through": "2026-12-06"}
    for payload in (followup, weekend):
        assert payload["parameters"] == {
            "topic": ["ИИ"],
            "focus": ["релизам новых моделей"],
            "detail": ["Только самое главное"],
        }
    assert all("еблан" not in str(call) for call in search_calls)
    assert all("ANSWER_CANARY_42" not in str(call) for call in search_calls)
    assert len(routed_requests) == 5
    assert routed_requests[1:] == [second, third, fourth, fifth]
    assert caplog.text.count("context_route=task") == 5
    assert second not in caplog.text and "ANSWER_CANARY_42" not in caplog.text


def test_telegram_reply_metadata_and_forwarded_content_are_independent():
    chat = {"id": -100, "type": "supergroup", "title": "Forum", "is_forum": True}
    sender = {"id": 5, "is_bot": False, "first_name": "User"}
    bot = {"id": 123456, "is_bot": True, "first_name": "Bot", "username": "pakkkobot"}
    origin = {"type": "user", "date": 1796600000, "sender_user": sender}
    base = {
        "chat": chat,
        "from": sender,
        "date": 1796600000,
        "message_id": 41,
        "is_topic_message": True,
        "message_thread_id": 41,
    }
    root = {**base, "from": bot, "forum_topic_created": {"name": "Topic", "icon_color": 7322096}}
    quote = {"text": "fragment", "position": 0, "is_manual": True}

    def incoming(**fields):
        message = Update.model_validate(
            {
                "update_id": 99,
                "message": {**base, "message_id": 55, "text": "question", **fields},
            }
        ).message
        event = normalize_message(message, "pakkkobot")
        assert explicit_reply_id(message) == event.reply_id
        return event

    assert incoming().kind == "topic"
    service = incoming(reply_to_message=root)
    assert service.kind == "topic_root" and service.reply_id is None
    assert service.context_text is None
    manual = incoming(reply_to_message=root, quote=quote)
    assert manual.kind == "bot" and manual.reply_id == 41 and manual.context_text == "fragment"
    other = incoming(reply_to_message={**base, "text": "fragment and more"}, quote=quote)
    assert other.kind == "other" and other.reply_id == 41 and other.context_text == "fragment"
    external = incoming(external_reply={"origin": origin}, quote=quote)
    assert external.kind == "external" and external.reply_id == -1
    assert incoming(quote=quote).reply_id == -1
    cross = incoming(reply_to_message={**base, "message_thread_id": 9, "text": "foreign"})
    assert cross.kind == "external" and cross.context_text is None
    assert incoming(reply_to_message=root, forward_origin=origin).forwarded
    assert not has_direct_text(
        Message.model_validate({**base, "text": "yes", "forward_origin": origin})
    )


async def test_missing_receipt_preserves_current_context_without_importing_reply(runtime, caplog):
    caplog.set_level("INFO", logger="pakko.telegram.handlers")
    bot, dispatcher, llm, repo = runtime
    route = await repo.conversation(1, None, None, legacy_private=True)
    context = await repo.get_context(route.context_id, 0)
    assert await repo.append_exchange(
        route.context_id,
        "Новости о моделях ИИ",
        "Дайджест.",
        context.generation,
        receipt=DeliveryReceipt(1, (100,)),
        public_search_owner=1,
    )
    update = message_update(text="А что у китайцев?")
    wrong_reply = Message(
        message_id=200,
        date=datetime.now(UTC),
        chat=update.message.chat,
        from_user=User(id=bot.id, first_name="Pakko", is_bot=True),
        text="OTHER_ANSWER_CANARY",
    )
    update = update.model_copy(
        update={
            "message": update.message.model_copy(update={"reply_to_message": wrong_reply}),
        }
    )
    llm.create_response.return_value = LLMResult("Уточните тему.", LLMUsage(), "test")
    llm.structured_response.return_value = ContextualControlInterpretation.model_validate(
        dict(
            actions=[],
            answer="",
            intent="answer",
            requests=[],
            answer_requires_actions=False,
            task=dict(
                episode=0,
                memory=[],
                tools=[],
                mode="reuse",
                resolved_request="Китайские модели из дайджеста",
                parameters=[],
            ),
        )
    )
    delivered = wrong_reply.model_copy(update={"message_id": 201, "text": "Уточните тему."})
    with patch.object(bot.session, "make_request", AsyncMock(return_value=delivered.as_(bot))):
        await dispatcher.feed_update(bot, update)
    llm.structured_response.assert_awaited_once()
    inputs, schema = llm.structured_response.await_args.args
    assert schema is ContextualControlInterpretation
    route_input = json.loads(inputs[-2]["content"])
    assert route_input["previous_answer"] == "Дайджест."
    assert not route_input["reply_targets_previous_answer"]
    assert route_input["control_request"] == ""
    assert "OTHER_ANSWER_CANARY" not in repr(inputs)
    assert "OTHER_ANSWER_CANARY" not in repr(llm.create_response.await_args)
    llm.create_response.assert_awaited_once()
    assert llm.create_response.await_args.kwargs["use_web_search"] is False
    assert "context_route=task reason=resolved" in caplog.text
    assert "OTHER_ANSWER_CANARY" not in caplog.text


@pytest.mark.parametrize(
    ("reply", "new_evidence"),
    [("latest", True), ("earlier", True), (None, True), ("latest", False)],
)
async def test_film_profit_followup_uses_public_title_from_delivered_answer(
    runtime, reply, new_evidence
):
    bot, dispatcher, llm, repo = runtime
    title = "Последний богатырь. Колобок"
    first = "Пакко какие бюджет и сборы фильма колобок"
    question = "С фильма хоть что-то заработали?"
    first_answer = f"«{title}» (2026): бюджет около 1 млрд, сборы больше 1 млрд."
    source = Source(
        "s1", "https://example.test/box-office", title, "example.test", datetime.now(UTC)
    )
    evidence = EvidenceBundle((source,), (Citation("s1", 0, 0, len(first_answer), first_answer),))
    web_inputs = []
    sent = []

    async def interpret(messages, schema, *, budget, **kwargs):
        budget.begin_call()
        data = dict(
            actions=[], answer="", intent="answer", requests=[], answer_requires_actions=False
        )
        if schema is not ControlInterpretation:
            request = messages[-1]["content"]
            context = json.loads(messages[-2]["content"])
            if request == first.removeprefix("Пакко "):
                data["task"] = {
                    "episode": 0,
                    "memory": [],
                    "tools": [],
                    "mode": "new_search",
                    "resolved_request": request,
                    "parameters": [{"kind": "topic", "turn": 0, "text": "фильма колобок"}],
                }
            elif request == question:
                # The structured provider resolves the name from the selected answer.
                # Send the provenance reference through the real application validator.
                current = context["current_turn"]
                assert context["public_sources"] == [{"turn": current + 1, "title": title}]
                assert context["previous_request"] == first.removeprefix("Пакко ")
                data["task"] = {
                    "episode": 0,
                    "memory": [],
                    "tools": [],
                    "mode": "search",
                    "resolved_request": f"Установить, получил ли прибыль фильм «{title}».",
                    "parameters": [
                        {"kind": "topic", "turn": current + 1, "text": title},
                        {"kind": "focus", "turn": current, "text": "заработали"},
                    ],
                }
            else:
                data["task"] = {
                    "episode": 0,
                    "memory": [],
                    "tools": [],
                    "mode": "independent",
                    "parameters": [],
                    "resolved_request": request,
                }
        return schema.model_validate(data)

    async def generate(messages, *, user_text, use_web_search, budget, **kwargs):
        budget.begin_call()
        if use_web_search:
            web_inputs.append(messages[-1]["content"])
        if "фильма колобок" in user_text:
            return LLMResult(
                first_answer, LLMUsage(), "test", web_search_used=True, evidence=evidence
            )
        if use_web_search and title in messages[-1]["content"]:
            return LLMResult(
                f"Для «{title}» валовые сборы сами по себе не доказывают прибыль.",
                LLMUsage(),
                "test",
                web_search_used=True,
                evidence=evidence if new_evidence else EvidenceBundle(),
            )
        if question in user_text and title in str(messages):
            return LLMResult(
                "Сборы больше бюджета, но сами по себе не доказывают прибыль фильма.",
                LLMUsage(),
                "test",
            )
        return LLMResult("Какого именно фильма?", LLMUsage(), "test")

    async def telegram(current_bot, method, **kwargs):
        if not isinstance(method, SendMessage):
            return True
        message = Message(
            message_id=100 + len(sent),
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
            from_user=User(id=bot.id, first_name="Pakko", is_bot=True),
            text=method.text,
        ).as_(current_bot)
        sent.append(message)
        return message

    llm.structured_response.side_effect = interpret
    llm.create_response.side_effect = generate
    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update(1, first, 11))
        target = sent[-1]
        assert title in target.text
        if reply == "earlier":
            await dispatcher.feed_update(
                bot, message_update(2, "Без интернета напиши хайку о море", 12)
            )
        update = message_update(3, question, 13)
        if reply:
            update = update.model_copy(
                update={"message": update.message.model_copy(update={"reply_to_message": target})}
            )
        await dispatcher.feed_update(bot, update)

    assert len(web_inputs) == 2, [message.text for message in sent]
    assert json.loads(web_inputs[-1])["parameters"]["topic"] == [title]
    assert "не доказывают прибыль" in sent[-1].text
    assert "Какого" not in sent[-1].text
    assert ("Поиск не дал источников" in sent[-1].text) == (not new_evidence)
    records = await repo.list_messages(1)
    assert records[-2].content == question


@pytest.fixture
async def runtime(tmp_path: Path, request):
    profile = getattr(request, "param", None)
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "test.sqlite3",
        telegram_delivery_retries=1,
        enable_answer_verification=False,
        telegram_rich_messages=profile in {"rich", "rich-draft"},
        enable_voice_messages=profile == "voice",
        enable_deep_research=profile == "research",
        enable_code_interpreter=profile == "data",
        max_attachments=4 if profile == "album" else 1,
    )
    if profile not in {"default", "rich-draft"}:
        settings.telegram_streaming_mode = "off"
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.structured_response.return_value = ControlInterpretation(
        actions=[], answer="", intent="answer", requests=[], answer_requires_actions=False
    )
    summary = SummarizationService(settings, repository, llm)
    assistant = AssistantService(settings, MemoryService(settings, repository), llm, summary)
    dispatcher = Dispatcher()
    dispatcher.include_router(build_router(settings, assistant, repository, RequestSlots(settings)))
    async with Bot(settings.telegram_bot_token.get_secret_value()) as bot:
        yield bot, dispatcher, llm, repository


def message_update(update_id: int = 1, text: str = "question", message_id: int = 10) -> Update:
    return Update(
        update_id=update_id,
        message=Message(
            message_id=message_id,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
            text=text,
            from_user=User(id=1, is_bot=False, first_name="Test"),
        ),
    )


async def store_ratable_answer(repository, *, group=False, expired=False):
    chat_id = -100 if group else 1
    route = await repository.conversation(
        chat_id,
        7,
        1 if group else None,
    )
    link = AnswerLink(
        "aa" * 16,
        chat_id,
        7,
        1,
        (20,),
        ("sources", "more", "helpful", "error"),
        (("Source", "https://example.test/"),),
        (),
        -1 if expired else 600,
        "model",
        "v3",
        "factual",
        True,
        False,
    )
    context = await repository.get_context(route.context_id, 10)
    assert await repository.append_exchange(
        route.context_id, "question", "answer", context.generation, link=link
    )
    return route, link


def rating_update(link, rating, *, update_id=1, user=1, link_id=None):
    return Update(
        update_id=update_id,
        callback_query=CallbackQuery(
            id=str(update_id),
            chat_instance="test",
            data=f"a:{rating}:{link_id or link.link_id}",
            from_user=User(id=user, is_bot=False, first_name="Test", language_code="en"),
            message=Message(
                message_id=link.telegram_ids[-1],
                date=datetime.now(UTC),
                chat=Chat(
                    id=link.telegram_chat_id,
                    type=("private" if link.telegram_chat_id > 0 else "supergroup"),
                ),
                message_thread_id=link.thread_id,
                is_topic_message=True,
                text="answer",
            ),
        ),
    )


async def test_private_feedback_serializes_concurrent_edits_and_reuses_one_vote(runtime):
    bot, dispatcher, llm, repository = runtime
    route, link = await store_ratable_answer(repository)
    first_edit, release_edit = asyncio.Event(), asyncio.Event()
    edits, toasts = [], []

    async def telegram(bot, method, **kwargs):
        if isinstance(method, EditMessageReplyMarkup):
            edits.append(method)
            if len(edits) == 1:
                first_edit.set()
                await release_edit.wait()
        else:
            assert isinstance(method, AnswerCallbackQuery)
            toasts.append(method.text)
        return True

    async def persisted():
        return await repository.answer_link(route.context_id, 1, link_id=link.link_id)

    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(4), asyncio.TaskGroup() as tasks:
            tasks.create_task(dispatcher.feed_update(bot, rating_update(link, "helpful")))
            await first_edit.wait()
            tasks.create_task(
                dispatcher.feed_update(bot, rating_update(link, "error", update_id=2))
            )
            assert (await persisted()).rating == "helpful"
            release_edit.set()
        await dispatcher.feed_update(bot, rating_update(link, "error", update_id=3))
    assert (await persisted()).rating == "error"
    assert toasts == ["Feedback saved."] * 3
    assert [edit.message_id for edit in edits] == [20, 20, 20]
    for edit, selected in zip(edits, ("success", "danger", "danger"), strict=True):
        keyboard = edit.reply_markup.inline_keyboard
        assert [button.text for row in keyboard[:2] for button in row] == [
            "📚 Sources (1)",
            "More detail",
        ]
        assert [button.style for button in keyboard[-1] if button.style] == [selected]
    async with aiosqlite.connect(repository._database_path) as db:
        assert list(
            await db.execute_fetchall(
                "SELECT user_id, rating FROM answer_feedback WHERE link_id = ?", (link.link_id,)
            )
        ) == [(1, "error")]
    llm.create_response.assert_not_awaited()


@pytest.mark.parametrize("failure", ["write", "edit", "expired", "missing", "clear"])
async def test_feedback_handles_storage_telegram_and_stale_answers(runtime, failure):
    bot, dispatcher, llm, repository = runtime
    route, link = await store_ratable_answer(repository, expired=failure == "expired")
    if failure == "clear":
        await repository.clear_chat(route.context_id)
    methods = []

    async def telegram(bot, method, **kwargs):
        methods.append(method)
        if isinstance(method, EditMessageReplyMarkup):
            raise TelegramBadRequest(method, "message can't be edited")
        return True

    update = rating_update(link, "helpful", link_id="ff" * 16 if failure == "missing" else None)
    rate = (
        AsyncMock(side_effect=OperationalError("locked"))
        if failure == "write"
        else repository.rate_answer
    )
    with (
        patch.object(bot.session, "make_request", telegram),
        patch.object(repository, "rate_answer", rate),
    ):
        await dispatcher.feed_update(bot, update)
    assert isinstance(methods[-1], AnswerCallbackQuery)
    assert sum(isinstance(method, EditMessageReplyMarkup) for method in methods) == (
        failure == "edit"
    )
    if failure == "edit":
        assert methods[-1].text == "Feedback saved."
        assert (await repository.answer_link(route.context_id, 1)).rating == "helpful"
    elif failure == "write":
        assert methods[-1].text == "Could not save feedback."
        assert (await repository.answer_link(route.context_id, 1)).rating is None
    else:
        assert methods[-1].text == "This action is no longer available."
    llm.create_response.assert_not_awaited()


async def test_group_feedback_is_independent_and_only_acknowledges_the_voter(runtime):
    bot, dispatcher, llm, repository = runtime
    _, link = await store_ratable_answer(repository, group=True)
    telegram = AsyncMock(return_value=True)
    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, rating_update(link, "helpful"))
        await dispatcher.feed_update(bot, rating_update(link, "error", update_id=2, user=2))
    assert telegram.await_count == 2
    assert all(
        isinstance(call.args[1], AnswerCallbackQuery) and call.args[1].text == "Feedback saved."
        for call in telegram.await_args_list
    )
    async with aiosqlite.connect(repository._database_path) as db:
        assert list(
            await db.execute_fetchall(
                "SELECT user_id, rating FROM answer_feedback WHERE link_id = ? ORDER BY user_id",
                (link.link_id,),
            )
        ) == [(1, "helpful"), (2, "error")]
    llm.create_response.assert_not_awaited()


@pytest.mark.parametrize(
    ("failure", "attempts"),
    [("forbidden", 1), ("already_deleted", 1), ("network", 2), ("retry_after", 2), ("decode", 2)],
)
async def test_repeated_update_only_generates_once_even_if_status_delete_fails(
    runtime, failure, attempts
) -> None:
    bot, dispatcher, llm, repository = runtime
    status_sent = asyncio.Event()
    deletions = 0
    sent = []

    async def generate(*args, budget, **kwargs):
        budget.report(Stage.SEARCH)
        async with asyncio.timeout(3):
            await status_sent.wait()
        return LLMResult("visible answer", LLMUsage(), "model")

    async def telegram(bot, method, **kwargs):
        nonlocal deletions
        if isinstance(method, DeleteMessage):
            deletions += 1
            if deletions == 2:
                return True
            match failure:
                case "forbidden":
                    raise TelegramForbiddenError(method, "cannot delete status")
                case "already_deleted":
                    raise TelegramBadRequest(method, "message to delete not found")
                case "network":
                    raise TelegramNetworkError(method, "temporary connection failure")
                case "retry_after":
                    raise TelegramRetryAfter(method, "slow down", retry_after=0)
                case "decode":
                    raise ClientDecodeError("could not decode", ValueError(), "")
        if isinstance(method, EditMessageReplyMarkup):
            return True
        sent.append(method.text)
        status_sent.set()
        return Message(
            message_id=11,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    llm.create_response.side_effect = generate
    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
        await dispatcher.feed_update(bot, message_update(update_id=2))
    assert llm.create_response.await_count == 1
    assert deletions == attempts
    assert sent[-1] == "visible answer"
    assert [row.content for row in await repository.list_messages(1)] == [
        "question",
        "visible answer",
    ]


async def test_partial_delivery_retries_only_the_unsent_chunk(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    first = ("a" * 100 + "\n") * 40
    status_sent = asyncio.Event()
    deleted = []
    attempts: list[str] = []

    async def generate(*args, budget, **kwargs):
        budget.report(Stage.GENERATION)
        await status_sent.wait()
        return LLMResult(first + "\n" + "LAST " * 500, LLMUsage(), "model")

    async def telegram(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            deleted.append(method.message_id)
            return True
        assert isinstance(method, SendMessage)
        if method.reply_markup:
            status_sent.set()
            return Message(
                message_id=20,
                date=datetime.now(UTC),
                chat=Chat(id=1, type="private"),
            ).as_(bot)
        attempts.append(method.text)
        if len(attempts) == 2:
            raise TelegramRetryAfter(method, "slow down", retry_after=0)
        if len(attempts) == 3:
            raise TelegramForbiddenError(method, "cannot send remaining chunk")
        return Message(
            message_id=11,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    llm.create_response.side_effect = generate
    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(4):
            await dispatcher.feed_update(bot, message_update())
    assert deleted == [20]
    assert len(attempts) == 4
    assert attempts[1] == attempts[2]
    assert attempts[0] != attempts[1]
    stored = (await repository.list_messages(1))[-1].content
    assert stored.endswith("[Ответ доставлен частично.]")
    assert "LAST" not in stored


async def test_clear_during_generation_discards_the_old_answer(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    status_sent = asyncio.Event()
    resume = asyncio.Event()
    sent = []
    deleted = []

    async def create(*args, budget, **kwargs):
        budget.report(Stage.GENERATION)
        await resume.wait()
        return LLMResult("obsolete answer", LLMUsage(), "model")

    llm.create_response.side_effect = create

    async def telegram(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            deleted.append(method.message_id)
            return True
        sent.append(method.text)
        if method.reply_markup:
            status_sent.set()
        return Message(
            message_id=20 + len(sent),
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(4):
            request = asyncio.create_task(dispatcher.feed_update(bot, message_update()))
            await status_sent.wait()
            await dispatcher.feed_update(bot, message_update(2, "очисти память", message_id=12))
            resume.set()
            await request
    assert "obsolete answer" not in sent
    assert deleted == [21]
    assert any("Контекст очищен" in text for text in sent)
    assert (await repository.status(1)).message_count == 0


async def test_history_contains_the_actual_plain_fallback(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    llm.create_response.return_value = LLMResult(
        "**Read** [source](https://example.test/guide)", LLMUsage(), "model"
    )
    fallback = []

    async def telegram(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            return True
        if method.text.startswith("<b>"):
            raise TelegramBadRequest(method, "can't parse entities")
        if method.parse_mode is None:
            fallback.append(method.text)
        return Message(
            message_id=11,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
    assert fallback == ["Read source\n\nhttps://example.test/guide"]
    assert (await repository.list_messages(1))[-1].content == fallback[0]


@pytest.mark.parametrize("runtime", ["default"], indirect=True)
async def test_native_stop_cancels_the_matching_topic_without_saving_history(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    draft = asyncio.Event()
    seen = []
    topic = message_update()
    assert topic.message
    topic = topic.model_copy(
        update={
            "message": topic.message.model_copy(
                update={"is_topic_message": True, "message_thread_id": 7}
            )
        }
    )

    async def generate(*args, budget, **kwargs):
        budget.report(Stage.GENERATION)
        await asyncio.Future()

    async def telegram(bot, method, **kwargs):
        seen.append(method)
        if isinstance(method, SendMessageDraft):
            draft.set()
            return True
        assert isinstance(method, SendMessage)
        return Message(
            message_id=21,
            date=datetime.now(UTC),
            chat=topic.message.chat,
            message_thread_id=7,
            is_topic_message=True,
        ).as_(bot)

    llm.create_response.side_effect = generate
    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(4):
            pending = asyncio.create_task(dispatcher.feed_update(bot, topic))
            await draft.wait()
            assert seen[0].can_stop and seen[0].message_thread_id == 7
            stopped = Update(
                update_id=2,
                stopped_message_generation=MessageGenerationStopped(
                    chat=topic.message.chat,
                    draft_id=seen[0].draft_id,
                    message_thread_id=7,
                ),
            )
            await dispatcher.feed_update(bot, stopped)
            await pending
    assert len(seen) == 2
    assert seen[-1].message_thread_id == 7
    assert "остановлена" in seen[-1].text
    route = await repository.conversation(1, 7, None)
    assert not await repository.list_messages(route.context_id)


@pytest.mark.parametrize(
    ("runtime", "draft_method", "answer_method"),
    [
        ("default", SendMessageDraft, SendMessage),
        ("rich-draft", SendRichMessageDraft, SendRichMessage),
    ],
    indirect=["runtime"],
)
async def test_native_progress_is_joined_before_same_topic_delivery(
    runtime, draft_method, answer_method
):
    bot, dispatcher, llm, _ = runtime
    sending, release, generated = asyncio.Event(), asyncio.Event(), asyncio.Event()
    methods = []
    topic = message_update()
    assert topic.message
    topic = topic.model_copy(
        update={
            "message": topic.message.model_copy(
                update={
                    "message_thread_id": 7,
                    "is_topic_message": True,
                }
            )
        }
    )

    async def generate(*args, budget, **kwargs):
        budget.report(Stage.GENERATION)
        await sending.wait()
        generated.set()
        return LLMResult("visible answer", LLMUsage(), "model")

    async def telegram(bot, method, **kwargs):
        assert method.chat_id == 1 and method.message_thread_id == 7
        if isinstance(method, draft_method):
            sending.set()
            await release.wait()
            methods.append(method)
            return True
        assert isinstance(method, answer_method)
        methods.append(method)
        return topic.message.model_copy(update={"message_id": 21}).as_(bot)

    llm.create_response.side_effect = generate
    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(4), asyncio.TaskGroup() as tasks:
            tasks.create_task(dispatcher.feed_update(bot, topic))
            await generated.wait()
            release.set()
    assert [type(method) for method in methods] == [draft_method, answer_method]
    if isinstance(methods[0], SendRichMessageDraft):
        assert methods[0].rich_message.html == "<tg-thinking>Готовлю ответ</tg-thinking>"
    else:
        assert methods[0].text == "Готовлю ответ"


@pytest.mark.parametrize("outcome", ["answered", "error", "timeout", "shutdown", "stop"])
async def test_ordinary_status_finalizes_after_request_ends(runtime, outcome):
    bot, dispatcher, llm, _ = runtime
    status_sent = asyncio.Event()
    methods = []

    async def generate(*args, budget, **kwargs):
        budget.report(Stage.GENERATION)
        await status_sent.wait()
        if outcome in {"shutdown", "stop"}:
            await asyncio.Future()
        if outcome == "error":
            raise RuntimeError("generation failed")
        if outcome == "timeout":
            raise TimeoutError
        return LLMResult("visible answer", LLMUsage(), "model")

    async def telegram(bot, method, **kwargs):
        methods.append(method)
        if isinstance(method, DeleteMessage):
            assert method.message_id == 20
            return True
        assert isinstance(method, SendMessage)
        if len(methods) == 1:
            assert method.reply_markup.inline_keyboard[0][0].style == "danger"
            status_sent.set()
        return Message(
            message_id=19 + len(methods),
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    llm.create_response.side_effect = generate
    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(4):
            request = asyncio.create_task(dispatcher.feed_update(bot, message_update()))
            await status_sent.wait()
            if outcome == "shutdown":
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
            else:
                if outcome == "stop":
                    await dispatcher.feed_update(bot, message_update(2, "/stop", message_id=12))
                await request
    expected = [SendMessage, DeleteMessage]
    if outcome != "shutdown":
        expected.insert(1, SendMessage)
    assert [type(method) for method in methods] == expected


@pytest.mark.parametrize("runtime", ["rich-draft"], indirect=True)
async def test_native_draft_rejection_cleans_up_ordinary_fallback(runtime):
    bot, dispatcher, llm, _ = runtime
    status_sent = asyncio.Event()
    methods = []

    async def generate(*args, budget, **kwargs):
        budget.report(Stage.GENERATION)
        await status_sent.wait()
        return LLMResult("visible answer", LLMUsage(), "model")

    async def telegram(bot, method, **kwargs):
        methods.append(method)
        if isinstance(method, (SendRichMessageDraft, SendMessageDraft)):
            raise TelegramBadRequest(method, "draft not supported")
        if isinstance(method, DeleteMessage):
            assert method.message_id == 20
            return True
        if isinstance(method, SendMessage):
            assert method.reply_markup.inline_keyboard[0][0].style == "danger"
            status_sent.set()
        else:
            assert isinstance(method, SendRichMessage)
        return Message(
            message_id=20 if isinstance(method, SendMessage) else 21,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    llm.create_response.side_effect = generate
    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(6):
            await dispatcher.feed_update(bot, message_update())
    assert [type(method) for method in methods] == [
        SendRichMessageDraft,
        SendMessageDraft,
        SendMessage,
        SendRichMessage,
        DeleteMessage,
    ]


async def test_private_mode_answers_without_saving_the_exchange(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    llm.create_response.return_value = LLMResult("visible answer", LLMUsage(), "model")
    previous = await repository.conversation(1, None, None, legacy_private=True)
    assert await repository.set_conversation_preference(previous, "ttl_seconds", 0)
    sent = []

    async def telegram(bot, method, **kwargs):
        assert isinstance(method, SendMessage)
        sent.append(method.text)
        return Message(message_id=11, date=datetime.now(UTC), chat=Chat(id=1, type="private")).as_(
            bot
        )

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
    assert sent == ["visible answer"]
    route = await repository.conversation(1, None, None, legacy_private=True)
    assert route.private
    assert not await repository.list_messages(route.context_id)


@pytest.mark.parametrize("runtime", ["rich"], indirect=True)
async def test_rich_rejection_falls_back_without_second_generation(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    llm.create_response.return_value = LLMResult("## Heading\n\n**answer**", LLMUsage(), "model")
    seen = []

    async def telegram(bot, method, **kwargs):
        seen.append(method)
        if isinstance(method, SendRichMessage):
            assert "<h2>Heading</h2>" in method.rich_message.html
            raise TelegramBadRequest(method, "unsupported rich message")
        return Message(message_id=11, date=datetime.now(UTC), chat=Chat(id=1, type="private")).as_(
            bot
        )

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
    assert [type(method) for method in seen] == [SendRichMessage, SendMessage]
    assert "<b>answer</b>" in seen[1].text
    assert llm.create_response.await_count == 1
    assert (await repository.list_messages(1))[-1].content == "## Heading\n\n**answer**"


@pytest.mark.parametrize("runtime", ["rich"], indirect=True)
async def test_long_answer_over_rich_limit_preserves_every_part_and_citation(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    url = "https://example.test/guide"
    paragraphs = [f"Section {i:02} " + "🔍" * 1000 for i in range(35)]
    text = "\n\n".join(paragraphs + [f"Last paragraph [guide]({url})"])
    llm.create_response.return_value = LLMResult(text, LLMUsage(), "model")
    sent = []

    async def telegram(bot, method, **kwargs):
        if isinstance(method, EditMessageReplyMarkup):
            assert method.message_id == 100 + len(sent)
            return True
        assert isinstance(method, SendMessage)
        sent.append(method.text)
        return Message(
            message_id=100 + len(sent), date=datetime.now(UTC), chat=Chat(id=1, type="private")
        ).as_(bot)

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
    assert len(sent) > 1
    expected = "\n\n".join(paragraphs + [f'Last paragraph <a href="{url}">guide</a>'])
    assert "".join(sent) == expected
    assert (await repository.list_messages(1))[-1].content == text


async def test_reply_does_not_restore_bot_text_from_expired_context(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    route = await repository.conversation(1, None, None, legacy_private=True)
    assert await repository.set_conversation_preference(route, "ttl_seconds", 600)
    with patch.object(repository, "_now", return_value=datetime.now(UTC) - timedelta(hours=2)):
        await repository.append_exchange(
            1,
            "old user input",
            "expired bot text",
            receipt=DeliveryReceipt(1, (11,)),
        )
    update = message_update(2, "fresh question", message_id=12)
    assert update.message
    old_reply = update.message.model_copy(
        update={
            "message_id": 11,
            "text": "expired bot text",
            "from_user": User(id=bot.id, first_name="Pakko", is_bot=True),
        }
    )
    update = update.model_copy(
        update={"message": update.message.model_copy(update={"reply_to_message": old_reply})}
    )
    llm.create_response.return_value = LLMResult("fresh answer", LLMUsage(), "model")
    sent = update.message.model_copy(update={"message_id": 13, "text": "fresh answer"})

    with patch.object(bot.session, "make_request", AsyncMock(return_value=sent.as_(bot))):
        await dispatcher.feed_update(bot, update)
    assert llm.create_response.await_count == 1
    assert "expired bot text" not in repr(llm.create_response.await_args)


@pytest.mark.parametrize("runtime", ["voice"], indirect=True)
async def test_voice_transcript_reaches_the_normal_answer_pipeline(runtime) -> None:
    bot, dispatcher, llm, repository = runtime

    def page(number: int, flags: int, granule: int, packet: bytes) -> bytes:
        return (
            b"OggS\x00"
            + bytes([flags])
            + pack("<QIII", granule, 1, number, 0)
            + bytes([1, len(packet)])
            + packet
        )

    audio = (
        page(0, 2, 0, b"OpusHead\x01\x01" + bytes(9))
        + page(1, 0, 0, b"OpusTags" + bytes(8))
        + page(2, 4, 960, b"\xf8\xff\xfe")
    )
    update = message_update()
    assert update.message
    voice = update.message.model_copy(
        update={
            "text": None,
            "voice": Voice(
                file_id="audio", file_unique_id="voice-1", duration=1, file_size=len(audio)
            ),
        }
    )
    update = update.model_copy(update={"message": voice})
    llm.transcribe_voice.return_value = "Расскажи о фотосинтезе"
    llm.create_response.return_value = LLMResult("visible answer", LLMUsage(), "model")
    delivered = voice.model_copy(update={"message_id": 11, "text": "visible answer"})
    with (
        patch("pakko.telegram.handlers._download_file_bytes", AsyncMock(return_value=audio)),
        patch.object(bot.session, "make_request", AsyncMock(return_value=delivered.as_(bot))),
    ):
        await dispatcher.feed_update(bot, update)
    assert llm.transcribe_voice.await_count == 1
    assert llm.transcribe_voice.await_args.args[:2] == (audio, 1)
    assert llm.create_response.await_count == 1
    assert [row.content for row in await repository.list_messages(1)] == [
        "Расскажи о фотосинтезе",
        "visible answer",
    ]


@pytest.mark.parametrize("runtime", ["album"], indirect=True)
async def test_album_reaches_the_model_once_with_both_images_in_order(runtime) -> None:
    bot, dispatcher, llm, _ = runtime
    updates = []
    for msg_id, caption in ((31, None), (30, "Compare these photos")):
        update = message_update(update_id=msg_id, message_id=msg_id)
        assert update.message
        item = update.message.model_copy(
            update={
                "text": None,
                "caption": caption,
                "media_group_id": "album-1",
                "photo": [
                    PhotoSize(file_id=str(msg_id), file_unique_id=str(msg_id), width=20, height=20)
                ],
            }
        )
        updates.append(update.model_copy(update={"message": item}))
    llm.create_response.return_value = LLMResult("visible answer", LLMUsage(), "model")
    answer = Message(message_id=32, date=datetime.now(UTC), chat=Chat(id=1, type="private")).as_(
        bot
    )
    download = AsyncMock(side_effect=[b"\xff\xd8\xffone", b"\xff\xd8\xfftwo"])
    with (
        patch("pakko.telegram.attachments._download_file_bytes", download),
        patch.object(bot.session, "make_request", AsyncMock(return_value=answer)),
    ):
        await asyncio.gather(*(dispatcher.feed_update(bot, update) for update in updates))
    assert [call.args[1] for call in download.await_args_list] == ["30", "31"]
    assert llm.create_response.await_count == 1
    content = llm.create_response.await_args.args[0][-1]["content"]
    assert content[0]["type"] == "input_text"
    assert "Compare these photos" in content[0]["text"]
    assert [item["type"] for item in content[1:]] == ["input_image", "input_image"]


@pytest.mark.parametrize("runtime", ["research"], indirect=True)
async def test_research_command_reports_real_progress_and_stop_cancels_workers(runtime):
    bot, dispatcher, llm, repository = runtime
    status_sent = asyncio.Event()
    methods = []
    started = 0
    stopped = 0

    async def plan(messages, response_model, *, budget, **kwargs):
        assert budget.research
        budget.begin_call()
        return response_model.model_validate(
            {
                "tasks": [
                    {"id": "coverage", "question": "Broadband coverage"},
                    {"id": "prices", "question": "Broadband prices"},
                ]
            }
        )

    async def search(*args, budget, **kwargs):
        nonlocal started, stopped
        assert kwargs["use_web_search"]
        started += 1
        try:
            await asyncio.Future()
        finally:
            stopped += 1

    async def telegram(bot, method, **kwargs):
        methods.append(method)
        if isinstance(method, DeleteMessage):
            return True
        assert isinstance(method, SendMessage)
        if "направлений 0/2" in method.text:
            status_sent.set()
        return Message(
            message_id=19 + len(methods),
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    llm.structured_response.side_effect = plan
    llm.create_response.side_effect = search
    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(4), asyncio.TaskGroup() as tasks:
            tasks.create_task(
                dispatcher.feed_update(
                    bot,
                    message_update(
                        text="/research Compare broadband",
                    ),
                )
            )
            await status_sent.wait()
            await dispatcher.feed_update(bot, message_update(2, "/stop", message_id=12))
    assert started == stopped == 2
    assert any(
        "Генерация остановлена" in method.text
        for method in methods
        if isinstance(method, SendMessage)
    )
    cleanup = methods[-1]
    assert isinstance(cleanup, DeleteMessage)
    assert (cleanup.chat_id, cleanup.message_id) == (1, 20)
    assert await repository.list_messages(1) == []


async def test_successful_delivery_removes_stop_keyboard_if_status_deletion_fails(runtime):
    bot, dispatcher, llm, _ = runtime
    status_sent = asyncio.Event()
    methods = []

    async def generate(*args, budget, **kwargs):
        budget.report(Stage.GENERATION)
        await status_sent.wait()
        return LLMResult("Ответ готов.", LLMUsage(), "test")

    async def telegram(current_bot, method, **kwargs):
        methods.append(method)
        if isinstance(method, DeleteMessage):
            raise TelegramBadRequest(method=method, message="message can't be deleted")
        if isinstance(method, SendMessage):
            if method.reply_markup:
                status_sent.set()
            return Message(
                message_id=20 if method.reply_markup else 21,
                date=datetime.now(UTC),
                chat=Chat(id=1, type="private"),
                text=method.text,
            ).as_(current_bot)
        return True

    llm.create_response.side_effect = generate
    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(4):
            await dispatcher.feed_update(bot, message_update(text="Расскажи о море"))

    assert any(isinstance(method, DeleteMessage) and method.message_id == 20 for method in methods)
    assert any(
        isinstance(method, SendMessage) and method.text == "Ответ готов." for method in methods
    )
    assert any(
        isinstance(method, EditMessageReplyMarkup)
        and method.message_id == 20
        and method.reply_markup is None
        for method in methods
    )


@pytest.mark.parametrize("runtime", ["data"], indirect=True)
@pytest.mark.parametrize("upload_fails", [False, True])
async def test_data_analysis_delivers_confirmed_file_without_risking_answer(runtime, upload_fails):
    bot, dispatcher, llm, repository = runtime
    source = b"month,sales\nMay,7\nJune,14\nJuly,21\n"
    artifact = validated_artifact("summary.csv", b"total\n42\n")
    update = message_update()
    assert update.message
    message = update.message.model_copy(
        update={
            "text": None,
            "caption": "Export a summary of the sales.",
            "document": Document(
                file_id="csv-input",
                file_unique_id="csv-1",
                file_name="sales.csv",
                mime_type="text/csv",
                file_size=len(source),
            ),
        }
    )
    update = update.model_copy(update={"message": message})
    llm.analyze_data.return_value = LLMResult(
        "Total sales are 42.", LLMUsage(), "model", artifacts=(artifact,)
    )
    documents = []
    notices = []

    async def telegram(bot, method, **kwargs):
        if isinstance(method, SendDocument):
            payload = b"".join([part async for part in method.document.read(bot)])
            documents.append((method.chat_id, method.document.filename, payload))
            if upload_fails:
                raise TelegramForbiddenError(method, "cannot send document")
        elif isinstance(method, SendMessage):
            notices.append(method.text)
        else:
            assert isinstance(method, EditMessageReplyMarkup)
            return True
        return Message(
            message_id=20,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    with (
        patch("pakko.telegram.attachments._download_file_bytes", AsyncMock(return_value=source)),
        patch.object(bot.session, "make_request", telegram),
    ):
        await dispatcher.feed_update(bot, update)
    assert documents == [(1, artifact.filename, artifact.data)]
    assert notices[0] == "Total sales are 42."
    assert any("Не удалось отправить файл анализа" in text for text in notices) == upload_fails
    llm.analyze_data.assert_awaited_once()
    llm.create_response.assert_not_awaited()
    assert (await repository.list_messages(1))[-1].content == "Total sales are 42."
