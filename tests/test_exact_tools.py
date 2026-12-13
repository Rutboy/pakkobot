import json
from types import SimpleNamespace
from typing import Any

import pytest

from pakko.config import Settings
from pakko.llm.client import OpenAIResponsesClient
from pakko.request import RequestBudget
from pakko.tools.calculator import calculate, direct_calculation
from pakko.tools.exact import calendar_time, convert_units
from pakko.tools.registry import EXACT_TOOLS, ToolSession, tools_for_question


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("43 + 89", "132"),
        ("17.5% * 345000", "60375"),
        ("1200 * (1 + 8%)^3", "1511.6544"),
        ("round((1490 - 1200) / 1200 * 100, 2)", "24.17"),
        ("median(10, 4, 5, 200)", "7.5"),
        ("0.1 + 0.2", "0.3"),
    ],
)
def test_decimal_calculations(expression: str, expected: str) -> None:
    assert calculate(expression).value == expected


@pytest.mark.parametrize("expression", ["1/0", "2**10000", "1<<3", "__import__('os')", "1 .real"])
def test_calculator_rejects_invalid_expressions(expression: str) -> None:
    with pytest.raises(ValueError):
        calculate(expression)


def test_fast_path_does_not_guess_prose_or_dates() -> None:
    assert direct_calculation("43 + 89") == "132"
    assert direct_calculation("2026-07-14") is None
    assert direct_calculation("Посчитай 43 + 89") is None


def test_calendar_handles_leap_year_and_ambiguous_wall_time() -> None:
    assert calendar_time("add", "2024-01-31", None, None, 1, 0, False, None) == "2024-02-29"
    with pytest.raises(ValueError):
        calendar_time("convert", "2024-11-03T01:30", None, "America/New_York", 0, 0, False, "UTC")


def test_conversion_respects_dimension_and_temperature_offsets() -> None:
    assert convert_units("32", "°F", "°C").value == "0"
    with pytest.raises(ValueError):
        convert_units("1", "m", "kg")


def test_session_denies_unlisted_invalid_and_duplicate_calls() -> None:
    session = ToolSession(EXACT_TOOLS.select(("calculate",)), max_calls=5)
    assert session.execute("convert_units", "{}").error == "unavailable_tool"
    assert session.execute("calculate", '{"expression":1}').error == "invalid_arguments"
    assert session.execute("calculate", '{"expression":"1+2"}').ok
    assert session.execute("calculate", '{ "expression": "1+2" }').error == "duplicate_call"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What time is it in Tokyo?", ("calendar_time",)),
        ("What is 17.5% of 345000?", ("calculate",)),
        ("What is the average of 6, 8 and 13?", ("calculate",)),
        ("Переведи 5 км в метры", ("convert_units",)),
        ("Summarize this paragraph", ()),
    ],
)
def test_routes_only_tools_indicated_by_the_request(
    question: str, expected: tuple[str, ...]
) -> None:
    assert tuple(tool.name for tool in tools_for_question(question, private=True)) == expected


@pytest.mark.asyncio
async def test_responses_replays_reasoning_and_function_output_with_no_hosted_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        TELEGRAM_BOT_TOKEN="123456:fake-token",
        OPENAI_API_KEY="test",
        _env_file=None,
    )
    budget = RequestBudget.start(settings)
    budget.output_left = 1000
    budget.calls_left = 2
    client = OpenAIResponsesClient(settings)
    requests: list[dict[str, Any]] = []

    async def create(**params: Any) -> Any:
        requests.append(params)
        if len(requests) == 1:
            output = [
                SimpleNamespace(
                    type="reasoning",
                    id="rs_1",
                    encrypted_content="encrypted",
                    summary=[],
                ),
                SimpleNamespace(
                    type="function_call",
                    id="fc_1",
                    call_id="call_1",
                    name="calculate",
                    arguments='{"expression":"43 + 89"}',
                    status="completed",
                ),
            ]
        else:
            output = [
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text="132", annotations=[])],
                )
            ]
        return SimpleNamespace(
            output=output,
            output_text="" if len(requests) == 1 else "132",
            status="completed",
            model=settings.openai_model,
            usage=None,
        )

    monkeypatch.setattr(client._client.responses, "create", create)
    try:
        result = await client.create_response(
            [{"role": "user", "content": "Calculate 43 + 89"}],
            use_web_search=False,
            budget=budget,
            local_tools=EXACT_TOOLS.select(("calculate",)),
        )
    finally:
        await client.close()
    assert "132" in result.text
    assert len(requests) == 2
    assert [r["max_output_tokens"] for r in requests] == [500, 500]
    assert all(
        request["store"] is False and "max_tool_calls" not in request for request in requests
    )
    reasoning = next(item for item in requests[1]["input"] if item.get("type") == "reasoning")
    assert reasoning["encrypted_content"] == "encrypted"
    output = requests[1]["input"][-1]
    assert output["call_id"] == "call_1"
    assert json.loads(output["output"])["content"]["value"] == "132"
    assert budget.tools_left == settings.max_tool_calls
