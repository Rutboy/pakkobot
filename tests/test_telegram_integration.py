import asyncio
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError, TelegramRetryAfter
from aiogram.methods import DeleteMessage, SendMessage
from aiogram.types import Chat, Message, Update, User

from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.llm.client import LLMResult, LLMUsage, OpenAIResponsesClient
from pakko.memory import MemoryService, SQLiteMemoryRepository
from pakko.request import RequestSlots
from pakko.summarization import SummarizationService
from pakko.telegram.handlers import build_router


@pytest.fixture
async def runtime(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "test.sqlite3",
        telegram_delivery_retries=1,
        search_strategy="always",
        citation_strategy="legacy",
        answer_verification="off",
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    llm = AsyncMock(spec=OpenAIResponsesClient)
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


async def test_repeated_update_only_generates_once_even_if_status_delete_fails(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    llm.create_response.return_value = LLMResult("visible answer", LLMUsage(), "model", [], True)
    sent = []

    async def telegram(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            raise TelegramForbiddenError(method, "cannot delete status")
        sent.append(method.text)
        return Message(
            message_id=11,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
        await dispatcher.feed_update(bot, message_update(update_id=2))
    assert llm.create_response.await_count == 1
    assert sent[-1] == "visible answer"
    assert [row.content for row in await repository.list_messages(1)] == [
        "question",
        "visible answer",
    ]


async def test_partial_delivery_retries_only_the_unsent_chunk(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    first = ("a" * 100 + "\n") * 40
    llm.create_response.return_value = LLMResult(
        first + "\n" + "LAST " * 500,
        LLMUsage(),
        "model",
        [],
        True,
    )
    attempts: list[str] = []

    async def telegram(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            return True
        assert isinstance(method, SendMessage)
        attempts.append(method.text)
        if len(attempts) == 3:
            raise TelegramRetryAfter(method, "slow down", retry_after=0)
        if len(attempts) == 4:
            raise TelegramForbiddenError(method, "cannot send remaining chunk")
        return Message(
            message_id=11,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
    assert len(attempts) == 5
    assert attempts[2] == attempts[3]
    assert attempts[1] != attempts[2]
    stored = (await repository.list_messages(1))[-1].content
    assert stored.endswith("[Ответ доставлен частично.]")
    assert "LAST" not in stored


async def test_clear_during_generation_discards_the_old_answer(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    generating = asyncio.Event()
    resume = asyncio.Event()
    sent = []

    async def create(*args, **kwargs):
        generating.set()
        await resume.wait()
        return LLMResult("obsolete answer", LLMUsage(), "model", [], True)

    llm.create_response.side_effect = create

    async def telegram(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            return True
        sent.append(method.text)
        return Message(
            message_id=11,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(2):
            request = asyncio.create_task(dispatcher.feed_update(bot, message_update()))
            await generating.wait()
            await dispatcher.feed_update(bot, message_update(2, "очисти память", message_id=12))
            resume.set()
            await request
    assert "obsolete answer" not in sent
    assert any("Контекст очищен" in text for text in sent)
    assert (await repository.status(1)).message_count == 0


async def test_history_contains_the_actual_plain_fallback(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    llm.create_response.return_value = LLMResult(
        "**Read** [source](https://example.test/guide)", LLMUsage(), "model", [], True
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
