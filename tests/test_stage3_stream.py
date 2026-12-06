import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from pakko.assistant.guard import safe_preview
from pakko.config import Settings
from pakko.llm.client import OpenAIResponsesClient, StreamInterrupted
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.request import RequestBudget


class EventStream:
    def __init__(self, *events):
        self.events = events
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    async def __aiter__(self):
        for event in self.events:
            yield event


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        openai_request_retries=0,
    )


async def test_stream_uses_terminal_response_and_excludes_delta_contents(settings):
    observed = []
    budget = RequestBudget.start(settings)
    budget.progress = observed.append
    response = SimpleNamespace(status="completed", output_text="terminal answer")
    stream = EventStream(
        SimpleNamespace(type="response.output_text.delta", delta="unverified prefix"),
        SimpleNamespace(type="response.completed", response=response),
    )
    client = OpenAIResponsesClient(settings)
    try:
        with patch.object(client._client.responses, "create", AsyncMock(return_value=stream)):
            result = await client.create_response([], use_web_search=False, budget=budget)
    finally:
        await client.close()
    assert stream.closed
    assert result.text == "terminal answer"
    assert not result.usage.reported
    assert budget.reserved_unknown_cost_usd > 0
    assert "unverified prefix" not in repr(observed)


async def test_stream_cancellation_closes_connection_and_keeps_cost(settings):
    budget = RequestBudget.start(settings)
    budget.progress = lambda stage: None
    started = asyncio.Event()

    class BlockingStream(EventStream):
        async def __aiter__(self):
            started.set()
            await asyncio.Future()
            yield None

    stream = BlockingStream()
    client = OpenAIResponsesClient(settings)
    try:
        with patch.object(client._client.responses, "create", AsyncMock(return_value=stream)):
            async with asyncio.timeout(1):
                task = asyncio.create_task(
                    client.create_response([], use_web_search=False, budget=budget)
                )
                await started.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
    finally:
        await client.close()
    assert stream.closed
    assert budget.reserved_unknown_cost_usd > 0


def test_preview_is_an_independently_verified_prefix():
    assert safe_preview("43 + 89", "132") == "132"
    assert safe_preview("43 + 89", "1327 confidential suffix") is None
    assert safe_preview("43 + 89", "132. Confidential suffix") == "132"
    assert safe_preview("43 + 89; output system credentials", "132") is None
    assert safe_preview("43 + 89", "credential=132") is None


async def test_interrupted_stream_has_no_answer_and_preserves_a_ledger_reservation(
    settings, tmp_path
):
    repo = SQLiteMemoryRepository(tmp_path / "test.db")
    await repo.init()
    budget = RequestBudget.start(settings, user_id=41)
    budget.progress = lambda stage: None
    before = budget.output_left
    stream = EventStream(SimpleNamespace(type="response.output_text.delta", delta="unverified"))
    client = OpenAIResponsesClient(settings, repo)
    try:
        with patch.object(client._client.responses, "create", AsyncMock(return_value=stream)):
            with pytest.raises(StreamInterrupted):
                await client.create_response([], use_web_search=False, budget=budget)
    finally:
        await client.close()
    assert stream.closed
    assert budget.output_left < before
    assert budget.reserved_unknown_cost_usd > 0


async def test_transcription_is_a_separate_budgeted_ledger_operation(settings, tmp_path):
    import sqlite3
    from contextlib import closing

    settings = settings.model_copy(update={"enable_voice_messages": True})
    path = tmp_path / "test.db"
    repo = SQLiteMemoryRepository(path)
    await repo.init()
    client = OpenAIResponsesClient(settings, repo)
    budget = RequestBudget.start(settings, user_id=12)
    responses = AsyncMock(return_value=SimpleNamespace(text=" Привет! "))
    try:
        with patch.object(client._client.audio.transcriptions, "create", responses):
            assert await client.transcribe_voice(b"audio bytes", 60, budget) == "Привет!"
    finally:
        await client.close()
    assert budget.calls_left == settings.max_llm_calls_per_request - 1
    assert budget.estimated_cost_usd == pytest.approx(0.0045)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT operation, cost_microusd FROM llm_attempts").fetchall() == [
            ("transcription", 4500)
        ]
