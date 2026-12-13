import json
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from enum import StrEnum
from time import monotonic
from typing import Any
from zoneinfo import ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pakko.tools.calculator import MAX_EXPRESSION, calculate
from pakko.tools.exact import UNITS, DateOperation, calendar_time, convert_units

logger = logging.getLogger(__name__)


class ToolCategory(StrEnum):
    LOCAL = "local"
    HOSTED = "hosted"
    EXTERNAL = "external"
    MCP = "mcp"
    INTERNAL = "internal"


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CalculationArguments(Arguments):
    expression: str = Field(min_length=1, max_length=MAX_EXPRESSION)


class CalendarArguments(Arguments):
    operation: DateOperation
    start: str | None
    end: str | None
    timezone: str | None
    months: int = Field(ge=-12000, le=12000)
    days: int = Field(ge=-366000, le=366000)
    include_start: bool
    target_timezone: str | None
    fold: int | None = Field(ge=0, le=1)


class ConversionArguments(Arguments):
    value: str = Field(max_length=40)
    source: str = Field(max_length=16)
    target: str = Field(max_length=16)


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    arguments: type[Arguments]
    invoke: Callable[..., Any]
    category: ToolCategory = ToolCategory.LOCAL
    requires_network: bool = False
    read_only: bool = True
    supports_private_context: bool = True
    timeout_seconds: float = 0.1
    max_result_size: int = 1024

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.arguments.model_json_schema(),
            "strict": True,
        }


@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    content: Any = None
    error: str | None = None
    duration_ms: float = 0

    def payload(self) -> str:
        return json.dumps(
            {"ok": self.ok, "content": self.content, "error": self.error},
            ensure_ascii=False,
            default=asdict,
        )


class ToolRegistry:
    def __init__(
        self, definitions: Iterable[ToolDefinition], *, actions: dict[str, str] | None = None
    ) -> None:
        self._definitions: dict[str, ToolDefinition] = {}
        self._actions = dict(actions or {})
        for definition in definitions:
            if definition.name in self._definitions:
                raise ValueError(f"Duplicate tool: {definition.name}")
            self._definitions[definition.name] = definition

    def describe_actions(self) -> str:
        """Describe actions whose arguments are handled by the application transport."""
        return "\n".join(f"{name}: {description}" for name, description in self._actions.items())

    def select(self, names: Iterable[str], *, private: bool = False) -> tuple[ToolDefinition, ...]:
        return tuple(
            tool
            for name in dict.fromkeys(names)
            if (tool := self._definitions.get(name)) is not None
            and tool.category == ToolCategory.LOCAL
            and not tool.requires_network
            and tool.read_only
            and (not private or tool.supports_private_context)
        )


class ToolSession:
    def __init__(self, tools: tuple[ToolDefinition, ...], *, max_calls: int) -> None:
        self._tools = {tool.name: tool for tool in tools}
        self._seen: set[tuple[str, str]] = set()
        self.calls_left = max_calls
        self.successes: list[ToolResult] = []

    def execute(self, name: str, raw_arguments: str) -> ToolResult:
        if self.calls_left <= 0:
            return ToolResult(False, error="call_limit")
        self.calls_left -= 1
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, error="unavailable_tool")
        started = monotonic()
        try:
            if len(raw_arguments) > 2048:
                return ToolResult(False, error="invalid_arguments")
            arguments = tool.arguments.model_validate_json(raw_arguments, strict=True)
            fingerprint = (name, arguments.model_dump_json())
            if fingerprint in self._seen:
                return ToolResult(False, error="duplicate_call")
            self._seen.add(fingerprint)
            result = ToolResult(True, tool.invoke(**arguments.model_dump()))
            if len(result.payload().encode("utf-8")) > tool.max_result_size:
                result = ToolResult(False, error="result_too_large")
        except ValidationError:
            result = ToolResult(False, error="invalid_arguments")
        except (ValueError, ArithmeticError, ZoneInfoNotFoundError):
            result = ToolResult(False, error="invalid_operation")
        except Exception:
            result = ToolResult(False, error="tool_error")
        duration = monotonic() - started
        if duration > tool.timeout_seconds:
            result = ToolResult(False, error="tool_timeout")
        result = ToolResult(result.ok, result.content, result.error, duration * 1000)
        logger.info(
            "local_tool name=%s status=%s duration_ms=%.2f",
            name,
            result.error or "completed",
            result.duration_ms,
        )
        if result.ok:
            self.successes.append(result)
        return result


EXACT_TOOLS = ToolRegistry(
    (
        ToolDefinition(
            "calculate",
            "Evaluate decimal arithmetic using +, -, *, /, ^, numeric percentages, parentheses, "
            "sqrt, ln, log10, sin, cos, tan, abs, round, mean and median. Use explicit formulas.",
            CalculationArguments,
            calculate,
        ),
        ToolDefinition(
            "calendar_time",
            "Calculate dates or convert IANA timezones. now uses UTC if timezone is null; "
            "difference returns calendar days and weeks from ISO start/end dates; business_days "
            "counts weekdays only, excludes holidays from consideration, and add first "
            "applies calendar months then days; convert needs an ISO datetime and both zones. "
            "Use 0 for unused numbers and null for unused strings and fold.",
            CalendarArguments,
            calendar_time,
        ),
        ToolDefinition(
            "convert_units",
            "Convert a decimal quantity between units of the same dimension. "
            "For unit conversions use this instead of calculating with a remembered factor. "
            f"Units: {', '.join(UNITS)}.",
            ConversionArguments,
            convert_units,
        ),
    )
)

CALCULATION_INTENT = re.compile(
    r"посчитай|рассчитай|вычисли|сколько\s+(?:составля(?:ет|ют)|будет)|"
    r"на сколько процентов|средн(?:ее|его)\s+(?:и|значение)|медиан[ауые]|"
    r"\b(?:calculate|compute|percent change|compound interest|median|average of|"
    r"what is\s+\d+(?:\.\d+)?%\s+of)\b",
    re.I,
)
DATE_INTENT = re.compile(
    r"часов\w* пояс|какое время|который час|сколько (?:рабочих )?(?:дней|недель)|"
    r"(?:прибавь|вычти|через) \d+ (?:дней|дн[яеё]|месяц\w*|недел\w*)|"
    r"\b(?:time ?zone|how many (?:days|weeks)|days between|current time|what time is it)\b",
    re.I,
)
UNIT_INTENT = re.compile(
    r"единиц\w* измерения|(?:переведи|конвертируй|сколько) \d[\d., ]*\s*"
    r"(?:км|см|мм|миль|фут\w*|кг|литр\w*|унци\w*|фунт\w*|градус\w*)\b|"
    r"\bconvert\s+[+-]?\d[\d., ]*\s*[a-z°]+\s+(?:to|into)\b",
    re.I,
)
CAPABILITY_QUESTION = re.compile(
    r"(?:что ты умеешь|твои возможности|умеешь ли ты|можешь ли ты|"
    r"what can you do|what are your capabilities|can you|do you support)\b",
    re.I,
)


def describe_capabilities(**status: bool) -> str:
    return (
        "You are Pakko in Telegram. These are the capabilities in the current request context. "
        "Use Pakko's available operations or briefly explain the applicable limitation. "
        "Keep guidance within Pakko and Telegram. Mention other services when asked about them. "
        "Never claim a task or change succeeded unless the application confirmed it. "
        + "; ".join(
            f"{name.replace('_', ' ')}: {'available' if flag else 'unavailable'}"
            for name, flag in status.items()
        )
        + ". Pakko accepts natural requests for settings and task management."
    )


def tools_for_question(question: str, *, private: bool) -> tuple[ToolDefinition, ...]:
    candidates = (
        (CALCULATION_INTENT, "calculate"),
        (DATE_INTENT, "calendar_time"),
        (UNIT_INTENT, "convert_units"),
    )
    return EXACT_TOOLS.select(
        (name for pattern, name in candidates if pattern.search(question)), private=private
    )
