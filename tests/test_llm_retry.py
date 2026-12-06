import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from openai import APIStatusError

from pakko.config import Settings
from pakko.llm.client import OpenAIResponsesClient
from pakko.request import RequestBudget, RequestLimitError


@pytest.fixture
async def client():
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
    )
    instance = OpenAIResponsesClient(settings)
    yield instance
    await instance.close()


def status_error(status: int, retry_after: str | None = None) -> APIStatusError:
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    response = httpx2.Response(
        status,
        headers=headers,
        request=httpx2.Request("POST", "https://example.test/"),
    )
    return APIStatusError("provider error", response=response, body={"code": "test"})


async def test_temporary_rate_limit_then_success_respects_retry_after(client) -> None:
    create = AsyncMock(
        side_effect=[
            status_error(429, "2"),
            SimpleNamespace(status="completed", output_text="ready"),
        ]
    )
    with (
        patch.object(client._client.responses, "create", create),
        patch("pakko.llm.client.asyncio.sleep", new_callable=AsyncMock) as sleep,
    ):
        result = await client.create_response([], use_web_search=False)
    assert result.text == "ready"
    assert create.await_count == 2
    sleep.assert_awaited_once_with(2.0)


@pytest.mark.parametrize(("status", "count"), [(400, 1), (401, 1), (500, 3)])
async def test_provider_retry_attempt_count(client, status: int, count: int) -> None:
    create = AsyncMock(side_effect=status_error(status))
    with (
        patch.object(client._client.responses, "create", create),
        patch("pakko.llm.client.asyncio.sleep", new_callable=AsyncMock),
        pytest.raises(APIStatusError),
    ):
        await client.create_response([], use_web_search=False)
    assert create.await_count == count


async def test_retry_after_beyond_deadline_skips_retry(client) -> None:
    create = AsyncMock(side_effect=status_error(429, "3600"))
    with patch.object(client._client.responses, "create", create), pytest.raises(APIStatusError):
        await client.create_response([], use_web_search=False)
    assert create.await_count == 1


@pytest.mark.parametrize("during_retry", [False, True])
async def test_cancellation_stops_http_attempts(client, during_retry: bool) -> None:
    reached = asyncio.Event()

    async def hold(*args, **kwargs) -> None:
        reached.set()
        await asyncio.Event().wait()

    create = AsyncMock(side_effect=status_error(429) if during_retry else hold)
    with (
        patch.object(client._client.responses, "create", create),
        patch("pakko.llm.client.asyncio.sleep", hold),
    ):
        async with asyncio.timeout(2):
            task = asyncio.create_task(client.create_response([], use_web_search=False))
            await reached.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert create.await_count == 1


async def test_attachment_token_preflight_stops_generation(client) -> None:
    messages = [{"role": "user", "content": [{"type": "input_file", "file_data": "example"}]}]
    with (
        patch.object(client._client.responses, "create", new_callable=AsyncMock) as create,
        patch.object(
            client._client.responses.input_tokens,
            "count",
            AsyncMock(return_value=SimpleNamespace(input_tokens=99000)),
        ),
        pytest.raises(RequestLimitError),
    ):
        await client.create_response(messages, use_web_search=False)
    create.assert_not_awaited()


async def test_hosted_tool_budget_is_shared_across_calls(client) -> None:
    usage = SimpleNamespace(input_tokens=10, output_tokens=10)
    web_call = SimpleNamespace(type="web_search_call", status="completed")
    response = SimpleNamespace(
        status="completed", output_text="ready", usage=usage, output=[web_call]
    )
    budget = RequestBudget.start(client._settings)
    budget.tools_left = 1
    with patch.object(
        client._client.responses, "create", AsyncMock(return_value=response)
    ) as create:
        first = await client.create_response([], use_web_search=True, budget=budget)
        with pytest.raises(RequestLimitError):
            await client.create_response([], use_web_search=True, budget=budget)
    assert first.web_search_used
    assert create.await_count == 1
    assert create.await_args.kwargs["max_tool_calls"] == 1


def test_usage_includes_cache_and_tools_without_double_counting_reasoning(client) -> None:
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=300,
            total_tokens=1300,
            input_tokens_details=SimpleNamespace(cached_tokens=200, cache_write_tokens=100),
            output_tokens_details=SimpleNamespace(reasoning_tokens=200),
        ),
        output=[SimpleNamespace(type="web_search_call")] * 2,
        tool_usage=SimpleNamespace(web_search=SimpleNamespace(num_requests=1)),
    )
    usage = client._extract_usage(response)
    assert usage.reasoning_tokens == 200
    assert usage.web_search_calls == 2
    assert usage.estimated_cost_usd == pytest.approx(
        (700 * 0.10 + 200 * 0.01 + 100 * 0.125 + 300 * 0.50) / 1_000_000 + 0.01
    )
