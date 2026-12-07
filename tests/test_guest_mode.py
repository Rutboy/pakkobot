from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from aiogram import Bot, Dispatcher
from aiogram.methods import AnswerGuestQuery
from aiogram.types import Chat, Message, Update, User

from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.llm.client import LLMResult, LLMUsage, OpenAIResponsesClient
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.memory.service import MemoryService
from pakko.request import RequestSlots
from pakko.summarization.service import SummarizationService
from pakko.telegram.handlers import build_router


@pytest.mark.parametrize(
    ("enabled", "bot_sender", "allow", "expected"),
    [
        (True, False, True, 1),
        (False, False, True, 0),
        (True, True, True, 0),
        (True, False, False, 0),
    ],
)
async def test_guest_uses_one_special_reply_and_empty_personal_context(
    tmp_path, enabled, bot_sender, allow, expected
):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "guest.sqlite3",
        enable_guest_mode=enabled,
        enable_long_term_memory=True,
        enable_web_search=False,
        enable_answer_verification=False,
        access_mode="users",
        allowed_user_ids={5} if allow else {6},
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    await repository.append_exchange(5, "PREVIOUS_PRIVATE", "PRIVATE_REPLY")
    memory = MemoryService(settings, repository)
    await memory.long_term.set_mode(5, "explicit")
    await memory.long_term.remember(5, "мой проект называется PRIVATEPROFILE")
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.create_response.return_value = LLMResult("A public answer", LLMUsage(), "model")
    assistant = AssistantService(
        settings, memory, llm, SummarizationService(settings, repository, llm)
    )
    dp = Dispatcher()
    dp.include_router(build_router(settings, assistant, repository, RequestSlots(settings)))
    message = Message(
        message_id=1,
        date=datetime.now(UTC),
        chat=Chat(id=5, type="private"),
        from_user=User(id=5, is_bot=bot_sender, first_name="Guest"),
        guest_query_id="test-guest",
        text="@pakkkobot Explain friction",
    )
    async with Bot("123456:placeholder") as bot:
        with patch.object(Bot, "__call__", new_callable=AsyncMock) as send:
            await dp.feed_update(bot, Update(update_id=1, guest_message=message))
            await dp.feed_update(bot, Update(update_id=2, guest_message=message))
    assert send.await_count == expected
    assert llm.create_response.await_count == expected
    if expected:
        assert isinstance(send.await_args.args[0], AnswerGuestQuery)
        assert "PREVIOUS_PRIVATE" not in repr(llm.create_response.await_args.args[0])
        assert "PRIVATEPROFILE" not in repr(llm.create_response.await_args.args[0])
        assert "friction" in repr(llm.create_response.await_args.args[0])
    assert len(await repository.list_messages(5)) == 2


async def test_guest_global_ledger_prevents_provider_call(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "guest.sqlite3",
        enable_guest_mode=True,
        global_daily_budget_usd=0.005,
        enable_web_search=False,
        enable_answer_verification=False,
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    await repository.reserve_cost(7, 0.004, settings)
    llm = OpenAIResponsesClient(settings, repository)
    memory = MemoryService(settings, repository)
    assistant = AssistantService(
        settings, memory, llm, SummarizationService(settings, repository, llm)
    )
    dp = Dispatcher()
    dp.include_router(build_router(settings, assistant, repository, RequestSlots(settings)))
    message = Message(
        message_id=1,
        date=datetime.now(UTC),
        chat=Chat(id=8, type="private"),
        from_user=User(id=8, is_bot=False, first_name="Guest"),
        guest_query_id="test-budget",
        text="@pakkkobot Explain friction",
    )
    try:
        async with Bot("123456:placeholder") as bot:
            with (
                patch.object(Bot, "__call__", new_callable=AsyncMock) as send,
                patch.object(llm._client.responses, "create", new_callable=AsyncMock) as provider,
            ):
                await dp.feed_update(bot, Update(update_id=1, guest_message=message))
        provider.assert_not_awaited()
        assert isinstance(send.await_args.args[0], AnswerGuestQuery)
    finally:
        await llm.close()
