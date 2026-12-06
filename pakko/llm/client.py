import asyncio
import logging
import math
import random
import re
from base64 import b64encode
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from sqlite3 import Error as SQLiteError
from typing import Any, Protocol, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from openai import APIConnectionError, APIError, APIStatusError, AsyncOpenAI
from pydantic import BaseModel

from pakko.config import ReasoningEffort, Settings
from pakko.llm.context import estimate_messages
from pakko.llm.evidence import EvidenceBundle, extract_evidence
from pakko.request import RequestBudget, RequestLimitError, Stage
from pakko.search.decision import SearchPolicy, supported_effort

logger = logging.getLogger(__name__)

TRACKING_QUERY_PREFIXES = ("utm_",)
TRACKING_QUERY_KEYS = {"fbclid", "gclid", "yclid", "mc_cid", "mc_eid", "igshid", "ref"}
MAX_INLINE_CITATIONS = 5
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)]\((https?://[^\s)]+)\)")
RETRYABLE_STATUS_CODES = {408, 409, 429}
QUOTA_ERROR_CODES = {"insufficient_quota", "billing_hard_limit_reached", "billing_not_active"}
SEARCH_ERROR_CODES = {"web_search_error", "web_search_failed", "web_search_unavailable"}
RETRY_MINIMUM_SECONDS = 1.0
StructuredResult = TypeVar("StructuredResult", bound=BaseModel)


class WebSearchUnavailable(Exception):
    """The provider reported a failure specific to the hosted search tool."""


class ModelResponseError(Exception):
    """The provider returned an unusable response status."""


class StreamInterrupted(ModelResponseError):
    """The connection ended without a terminal Responses API event."""


class CostLedger(Protocol):
    async def reserve_cost(
        self,
        user_id: int | None,
        estimate_usd: float,
        settings: Settings,
        *,
        operation: str = "responses",
    ) -> int: ...

    async def settle_cost(self, reservation: int, usage: "LLMUsage") -> None: ...


@dataclass(slots=True)
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    web_search_calls: int = 0
    billable_web_searches: int | None = None
    reported: bool = True


@dataclass(slots=True)
class LLMResult:
    text: str
    usage: LLMUsage
    model: str
    sources: list[str]
    web_search_used: bool = False
    status: str = "completed"
    incomplete_reason: str | None = None
    evidence: EvidenceBundle = field(default_factory=EvidenceBundle)
    search_failed: bool = False


@dataclass(frozen=True, slots=True)
class LLMInputAttachment:
    filename: str
    mime_type: str
    data: bytes
    width: int | None = None
    height: int | None = None

    @property
    def is_image(self) -> bool:
        return self.mime_type.startswith("image/")

    def detail_for(self, request: str, *, tight_budget: bool = False) -> str:
        if tight_budget or not self.is_image:
            return "low"
        reading = re.search(
            r"мелк|прочитай|распознай|скриншот|таблиц|диаграмм|график|интерфейс|"
            r"transcrib|read|small text|table|chart|screenshot|interface|axis",
            request,
            re.I,
        )
        if not reading:
            return "low"
        return "high" if max(self.width or 0, self.height or 0) >= 900 else "auto"

    def to_content_item(self, *, detail: str = "low") -> dict[str, str]:
        encoded = b64encode(self.data).decode("ascii")
        data_url = f"data:{self.mime_type};base64,{encoded}"
        if self.is_image:
            return {"type": "input_image", "image_url": data_url, "detail": detail}
        return {
            "type": "input_file",
            "filename": self.filename,
            "file_data": data_url,
        }


class OpenAIResponsesClient:
    def __init__(self, settings: Settings, ledger: CostLedger | None = None) -> None:
        self._settings = settings
        self._ledger = ledger
        self._client = AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout=settings.openai_timeout_seconds,
            max_retries=0,
        )

    async def close(self) -> None:
        await self._client.close()

    async def transcribe_voice(
        self,
        audio: bytes,
        duration_seconds: float,
        budget: RequestBudget,
    ) -> str:
        settings = self._settings
        if (
            not settings.enable_voice_messages
            or not 0 < duration_seconds <= (settings.max_voice_duration_seconds)
            or len(audio) > settings.max_voice_file_bytes
        ):
            raise RequestLimitError("Voice exceeds configured limits")
        # A transcription and its subsequent answer share the request's paid calls.
        if budget.calls_left < 2:
            raise RequestLimitError("No call budget left to answer after transcription")
        budget.begin_call()
        timeout = min(
            settings.transcription_timeout_seconds,
            budget.require_time(reserve=settings.telegram_delivery_reserve_seconds),
        )
        cost = math.ceil(duration_seconds) * settings.transcription_price_usd_per_minute / 60
        if self._ledger is None:
            raise RuntimeError("Transcription requires a cost ledger")
        reservation = await self._ledger.reserve_cost(
            budget.user_id, cost, settings, operation="transcription"
        )
        budget.reserved_unknown_cost_usd += cost
        budget.provider_attempts += 1
        budget.report(Stage.TRANSCRIPTION)
        async with budget.timeout(reserve=settings.telegram_delivery_reserve_seconds, cap=timeout):
            transcript = await self._client.audio.transcriptions.create(
                model=settings.transcription_model,
                file=("voice.ogg", audio, "audio/ogg"),
                response_format="json",
                timeout=timeout,
            )
        budget.estimated_cost_usd += cost
        budget.reserved_unknown_cost_usd -= cost
        try:
            async with budget.timeout(cap=0.5):
                await self._ledger.settle_cost(reservation, LLMUsage(estimated_cost_usd=cost))
        except (SQLiteError, TimeoutError) as exc:
            logger.warning("transcription_settlement_failed error=%s", type(exc).__name__)
        logger.info("transcription_complete duration_s=%.1f cost_usd=%.6f", duration_seconds, cost)
        return transcript.text.strip()

    async def create_response(
        self,
        messages: list[dict[str, Any]],
        *,
        use_web_search: bool,
        budget: RequestBudget | None = None,
        search_policy: SearchPolicy | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        user_text: str = "",
        output_limit: int | None = None,
    ) -> LLMResult:
        policy = search_policy or (
            SearchPolicy.REQUIRED if use_web_search else SearchPolicy.DISABLED
        )
        params: dict[str, Any] = {
            "model": self._settings.openai_model,
            "input": messages,
            "store": False,
            "truncation": "disabled",
        }
        effort = supported_effort(
            self._settings.openai_model, reasoning_effort or self._settings.openai_reasoning_effort
        )
        if effort is not None:
            params["reasoning"] = {"effort": effort}
        if self._settings.enable_web_search and policy != SearchPolicy.DISABLED:
            params["tools"] = [
                {
                    "type": "web_search",
                    "search_context_size": self._settings.web_search_context_size,
                }
            ]
            params["tool_choice"] = policy.value
            if self._settings.citation_strategy == "structured":
                params["include"] = ["web_search_call.action.sources"]

        return await self._request(
            params,
            budget or RequestBudget.start(self._settings),
            min(output_limit or self._settings.max_output_tokens, self._settings.max_output_tokens),
            user_text=user_text,
            input_limit=self._settings.context_token_budget
            if self._settings.context_strategy != "legacy"
            else None,
        )

    async def structured_response(
        self,
        messages: list[dict[str, Any]],
        response_model: type[StructuredResult],
        *,
        budget: RequestBudget,
        output_limit: int = 1024,
        require_web_search: bool = False,
    ) -> StructuredResult:
        params: dict[str, Any] = {
            "model": self._settings.openai_model,
            "input": messages,
            "store": False,
            "truncation": "disabled",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": response_model.__name__,
                    "strict": True,
                    "schema": response_model.model_json_schema(),
                }
            },
        }
        effort = supported_effort(
            self._settings.openai_model,
            "none" if self._settings.max_reasoning_effort == "none" else "low",
        )
        if effort is not None:
            params["reasoning"] = {"effort": effort}
        if require_web_search and self._settings.enable_web_search:
            params["tools"] = [
                {
                    "type": "web_search",
                    "search_context_size": self._settings.web_search_context_size,
                }
            ]
            params["tool_choice"] = "required"
        result = await self._request(
            params, budget, min(output_limit, self._settings.max_output_tokens)
        )
        if result.status != "completed" or not result.text:
            raise ModelResponseError("Structured response did not complete")
        return response_model.model_validate_json(result.text, strict=True)

    async def summarize(
        self, messages: list[dict[str, str]], *, budget: RequestBudget | None = None
    ) -> LLMResult:
        params: dict[str, Any] = {
            "model": self._settings.openai_model,
            "input": messages,
            "store": False,
            "truncation": "disabled",
        }
        effort = supported_effort(
            self._settings.openai_model,
            "none" if self._settings.openai_reasoning_effort == "none" else "low",
        )
        if effort is not None:
            params["reasoning"] = {"effort": effort}

        return await self._request(
            params,
            budget or RequestBudget.start(self._settings, maintenance=True),
            self._settings.summary_max_output_tokens,
        )

    async def _request(
        self,
        params: dict[str, Any],
        budget: RequestBudget,
        output_limit: int,
        *,
        user_text: str = "",
        input_limit: int | None = None,
    ) -> LLMResult:
        budget.begin_call()
        limit = min(input_limit or self._settings.max_input_tokens, budget.input_left)
        input_size = estimate_messages(params["input"])
        attachments = any(isinstance(message["content"], list) for message in params["input"])
        count_large = self._settings.context_strategy == "relevant" and input_size >= limit * 0.8
        if attachments or count_large:
            try:
                counted = await self._check_attachment_tokens(params, budget, limit)
            except (APIConnectionError, APIStatusError, TimeoutError):
                if attachments or input_size > limit:
                    raise
                logger.info("input_count_fallback local_bound=%s", input_size)
            else:
                logger.info("input_count local_bound=%s provider_input=%s", input_size, counted)
                input_size = counted if count_large else max(input_size, counted)
        if input_size > limit:
            raise RequestLimitError("Input context exceeds the configured token budget")
        response, usage = await self._create_with_retries(params, budget, output_limit, input_size)
        search_requested = "tools" in params
        search_completed = self._has_web_search_call(response)
        status = getattr(response, "status", None)
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        code = getattr(getattr(response, "error", None), "code", None)
        search_failed = any(
            getattr(item, "type", None) == "web_search_call"
            and getattr(item, "status", None) == "failed"
            for item in getattr(response, "output", []) or []
        )
        if search_requested and (
            code in SEARCH_ERROR_CODES or (search_failed and status == "failed")
        ):
            raise WebSearchUnavailable()
        if status not in {"completed", "incomplete"}:
            raise ModelResponseError(f"Unexpected response status: {status}")
        if self._has_refusal(response):
            status = "refused"
        structured_citations = (
            self._settings.citation_strategy == "structured" and "text" not in params
        )
        text, evidence = (
            extract_evidence(
                response,
                user_text,
                search_available=search_requested,
                label_unverified=self._settings.prompt_version != "v3",
            )
            if structured_citations
            else (
                self._extract_text(response, render_citations="text" not in params),
                EvidenceBundle(),
            )
        )
        search_missing = params.get("tool_choice") == "required" and not search_completed
        if search_requested and (search_failed or search_missing) and status == "completed":
            if not text:
                raise WebSearchUnavailable()
            status = "search_unavailable"
        return LLMResult(
            text=text,
            usage=usage,
            model=str(getattr(response, "model", self._settings.openai_model)),
            sources=(
                [f"{source.title or source.url}: {source.url}" for source in evidence.sources]
                if structured_citations
                else self._extract_sources(response)
            ),
            web_search_used=search_completed,
            status=status,
            incomplete_reason=reason,
            evidence=evidence,
            search_failed=search_failed or code in SEARCH_ERROR_CODES,
        )

    async def _check_attachment_tokens(
        self,
        params: dict[str, Any],
        budget: RequestBudget,
        limit: int,
    ) -> int:
        count_params = {
            key: value
            for key, value in params.items()
            if key in {"model", "input", "tools", "tool_choice", "reasoning", "truncation"}
        }
        document = any(isinstance(message["content"], list) for message in params["input"])
        duration = min(
            budget.require_time(), self._settings.openai_timeout_seconds if document else 2
        )
        budget.token_count_attempts += 1
        async with asyncio.timeout(duration):
            counted = await self._client.responses.input_tokens.count(
                **count_params, timeout=duration
            )
        if counted.input_tokens > limit:
            raise RequestLimitError("Attachment exceeds the input token budget")
        return int(counted.input_tokens)

    async def _create_with_retries(
        self, params: dict[str, Any], budget: RequestBudget, output_limit: int, input_size: int
    ) -> tuple[Any, LLMUsage]:
        for attempt in range(self._settings.openai_request_retries + 1):
            max_output = min(output_limit, budget.output_left)
            max_tools = min(budget.tools_left, self._settings.max_tool_calls_per_attempt)
            search_requested = "tools" in params
            if input_size > budget.input_left:
                raise RequestLimitError("Provider input budget exhausted")
            if max_output < 16 or (search_requested and max_tools == 0):
                raise RequestLimitError("Provider output or tool budget exhausted")
            options = {**params, "max_output_tokens": max_output}
            if search_requested:
                options["max_tool_calls"] = max_tools
            else:
                max_tools = 0
            estimate = self._estimate_attempt_cost(max_output, max_tools)
            reservation = (
                await self._ledger.reserve_cost(budget.user_id, estimate, self._settings)
                if self._ledger is not None
                else None
            )
            try:
                duration = min(budget.require_time(), self._settings.openai_timeout_seconds)
                budget.input_left -= input_size
                budget.provider_attempts += 1
                budget.reserved_unknown_cost_usd += estimate
                async with asyncio.timeout(duration):
                    if budget.progress is None or not budget.stream_responses or "text" in options:
                        if "text" not in options:
                            budget.report(Stage.GENERATION)
                        response = await self._client.responses.create(**options, timeout=duration)
                    else:
                        response = await self._stream_response(options, duration, budget)
            except asyncio.CancelledError:
                budget.output_left -= max_output
                budget.tools_left -= max_tools
                logger.info("openai_attempt attempt=%s status=cancelled usage=unknown", attempt + 1)
                raise
            except (
                TimeoutError,
                APIError,
                StreamInterrupted,
                WebSearchUnavailable,
            ) as exc:
                if self._may_have_run(exc):
                    budget.output_left -= max_output
                    budget.tools_left -= max_tools
                reason = (
                    f"http_{exc.status_code}"
                    if isinstance(exc, APIStatusError)
                    else type(exc).__name__
                )
                if search_requested and getattr(exc, "code", None) in SEARCH_ERROR_CODES:
                    logger.warning("openai_attempt attempt=%s status=search_failed", attempt + 1)
                    raise WebSearchUnavailable() from None
                if not self._is_retryable_error(exc) or budget.retries_left <= 0:
                    logger.warning(
                        "openai_attempt attempt=%s status=failed reason=%s usage=unknown",
                        attempt + 1,
                        reason,
                    )
                    raise
                delay = max(self._retry_after(exc), random.uniform(0, min(4.0, 0.5 * 2**attempt)))
                if (
                    budget.remaining() <= delay + RETRY_MINIMUM_SECONDS
                    or input_size > budget.input_left
                    or budget.output_left < 16
                    or (search_requested and budget.tools_left <= 0)
                ):
                    logger.warning(
                        "openai_attempt attempt=%s status=retry_skipped reason=%s",
                        attempt + 1,
                        reason,
                    )
                    raise
                budget.retries_left -= 1
                logger.warning(
                    "openai_attempt attempt=%s status=retry reason=%s delay=%.2f usage=unknown",
                    attempt + 1,
                    reason,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            usage = self._extract_usage(response)
            if usage.reported:
                budget.input_left -= max(0, usage.input_tokens - input_size)
                budget.estimated_cost_usd += usage.estimated_cost_usd
                budget.reserved_unknown_cost_usd = max(
                    0, budget.reserved_unknown_cost_usd - estimate
                )
            budget.output_left -= usage.output_tokens if usage.reported else max_output
            budget.tools_left -= usage.web_search_calls if usage.reported else max_tools
            if usage.reported and self._ledger is not None and reservation is not None:
                try:
                    async with budget.timeout(cap=min(0.5, budget.remaining() / 4)):
                        await self._ledger.settle_cost(reservation, usage)
                except (SQLiteError, TimeoutError) as exc:
                    logger.warning("openai_spend_settlement_failed error=%s", type(exc).__name__)
            logger.info(
                "openai_attempt attempt=%s status=received usage=%s input_estimate=%s "
                "input=%s output=%s reasoning=%s tool_calls=%s cost_usd=%.6f",
                attempt + 1,
                usage.reported,
                input_size,
                usage.input_tokens,
                usage.output_tokens,
                usage.reasoning_tokens,
                usage.web_search_calls,
                usage.estimated_cost_usd,
            )
            return response, usage
        raise RuntimeError("OpenAI response retry loop exhausted")

    async def _stream_response(
        self, options: dict[str, Any], duration: float, budget: RequestBudget
    ) -> Any:
        budget.report(Stage.GENERATION)
        budget.report_preview(None)
        first_delta = True
        prefix = ""
        preview_block: tuple[int, int] | None = None
        preview_sent = False
        stream = await self._client.responses.create(**options, timeout=duration, stream=True)
        async with stream:
            async for event in stream:
                match event.type:
                    case "response.output_text.delta":
                        if first_delta:
                            budget.report(Stage.FIRST_DELTA)
                            first_delta = False
                        validate = budget.preview_validator
                        if validate is not None and not preview_sent and len(prefix) < 64:
                            block = (event.output_index, event.content_index)
                            if preview_block is None:
                                preview_block = block
                            if block != preview_block:
                                continue
                            prefix += event.delta[: 64 - len(prefix)]
                            approved = validate(prefix)
                            if approved is not None:
                                budget.report_preview(approved)
                                preview_sent = True
                    case (
                        "response.web_search_call.in_progress"
                        | "response.web_search_call.searching"
                    ):
                        budget.report(Stage.SEARCH)
                    case "response.web_search_call.completed":
                        budget.report(Stage.GENERATION)
                    case "response.completed" | "response.incomplete" | "response.failed":
                        return event.response
                    case "error":
                        if event.code in SEARCH_ERROR_CODES:
                            raise WebSearchUnavailable()
                        break
        # A partial output can never substitute for the terminal response and usage.
        raise StreamInterrupted("Responses stream ended before its terminal event")

    def _estimate_attempt_cost(self, max_output: int, max_tools: int) -> float:
        settings = self._settings
        estimated_input = (
            settings.max_input_tokens + max_tools * settings.search_tokens_per_call_reserve
        )
        return (
            estimated_input
            * max(
                settings.openai_input_price_usd_per_million,
                settings.openai_cache_write_price_usd_per_million,
            )
            + max_output * settings.openai_output_price_usd_per_million
        ) / 1_000_000 + max_tools * settings.openai_web_search_price_usd_per_call

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if isinstance(exc, (APIConnectionError, TimeoutError, StreamInterrupted)):
            return True
        if isinstance(exc, APIStatusError):
            if (
                exc.code in QUOTA_ERROR_CODES
                or exc.response.headers.get("x-should-retry") == "false"
            ):
                return False
            return exc.status_code in RETRYABLE_STATUS_CODES or 500 <= exc.status_code < 600
        return False

    @staticmethod
    def _may_have_run(exc: Exception) -> bool:
        return not isinstance(exc, APIStatusError) or (
            exc.status_code == 408 or exc.status_code >= 500
        )

    @staticmethod
    def _retry_after(exc: Exception) -> float:
        if not isinstance(exc, APIStatusError):
            return 0
        headers = exc.response.headers
        for header, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
            try:
                delay = float(headers.get(header, "")) / divisor
                if math.isfinite(delay):
                    return max(0, delay)
            except ValueError:
                continue
        try:
            stamp = parsedate_to_datetime(headers.get("retry-after", ""))
            return max(0, (stamp.astimezone(UTC) - datetime.now(UTC)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0

    def _extract_usage(self, response: Any) -> LLMUsage:
        raw_usage = getattr(response, "usage", None)
        input_tokens = int(getattr(raw_usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(raw_usage, "output_tokens", 0) or 0)
        total_tokens = int(getattr(raw_usage, "total_tokens", input_tokens + output_tokens) or 0)
        input_details = getattr(raw_usage, "input_tokens_details", None)
        output_details = getattr(raw_usage, "output_tokens_details", None)
        cached = min(input_tokens, int(getattr(input_details, "cached_tokens", 0) or 0))
        cache_writes = min(
            input_tokens - cached, int(getattr(input_details, "cache_write_tokens", 0) or 0)
        )
        reasoning = int(getattr(output_details, "reasoning_tokens", 0) or 0)
        search_calls = sum(
            getattr(item, "type", None) == "web_search_call"
            for item in getattr(response, "output", []) or []
        )
        tools = getattr(response, "tool_usage", None)
        billable = getattr(getattr(tools, "web_search", None), "num_requests", None)
        priced_searches = search_calls if billable is None else int(billable)
        cost = (
            (input_tokens - cached - cache_writes)
            * self._settings.openai_input_price_usd_per_million
            + cached * self._settings.openai_cached_input_price_usd_per_million
            + cache_writes * self._settings.openai_cache_write_price_usd_per_million
            + output_tokens * self._settings.openai_output_price_usd_per_million
        ) / 1_000_000 + priced_searches * self._settings.openai_web_search_price_usd_per_call
        return LLMUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost,
            cached_input_tokens=cached,
            cache_write_tokens=cache_writes,
            reasoning_tokens=reasoning,
            web_search_calls=search_calls,
            billable_web_searches=billable,
            reported=raw_usage is not None,
        )

    @staticmethod
    def _extract_text(response: Any, *, render_citations: bool = True) -> str:
        chunks: list[str] = []
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                text = getattr(content, "text", None)
                if not text:
                    continue
                chunks.append(
                    OpenAIResponsesClient._apply_inline_citations(
                        str(text),
                        list(getattr(content, "annotations", []) or []),
                    )
                    if render_citations
                    else str(text)
                )
        if chunks:
            return "\n".join(chunks).strip()

        output_text = getattr(response, "output_text", None)
        if output_text:
            return str(output_text).strip()
        return ""

    @staticmethod
    def _apply_inline_citations(text: str, annotations: list[Any]) -> str:
        citations = [annotation for annotation in annotations if getattr(annotation, "url", None)]
        if not citations:
            return text

        selected = citations[:MAX_INLINE_CITATIONS]
        selected_ids = {id(annotation) for annotation in selected}
        parts: list[str] = []
        cursor = 0
        for annotation in citations:
            start = int(getattr(annotation, "start_index", -1))
            end = int(getattr(annotation, "end_index", -1))
            url = normalize_source_url(str(getattr(annotation, "url", "")))
            if not url or start < cursor or end <= start or end > len(text):
                continue
            parts.append(text[cursor:start])
            label = text[start:end]
            if id(annotation) in selected_ids:
                parts.append(f"[{citation_label(label)}]({url})")
            else:
                parts.append(label)
            cursor = end
        parts.append(text[cursor:])
        return "".join(parts)

    @staticmethod
    def _extract_sources(response: Any) -> list[str]:
        sources: list[str] = []
        seen: set[str] = set()
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                for annotation in getattr(content, "annotations", []) or []:
                    OpenAIResponsesClient._append_source(sources, seen, annotation)
        return sources[:MAX_INLINE_CITATIONS]

    @staticmethod
    def _append_source(sources: list[str], seen: set[str], source: Any) -> None:
        url = normalize_source_url(str(getattr(source, "url", "") or ""))
        title = str(getattr(source, "title", "") or url)
        if not url or url in seen:
            return
        seen.add(url)
        sources.append(f"{title}: {url}")

    @staticmethod
    def _has_web_search_call(response: Any) -> bool:
        return any(
            getattr(item, "type", None) == "web_search_call"
            and getattr(item, "status", "completed") == "completed"
            for item in getattr(response, "output", []) or []
        )

    @staticmethod
    def _has_refusal(response: Any) -> bool:
        return any(
            getattr(part, "type", None) == "refusal"
            for item in getattr(response, "output", []) or []
            for part in getattr(item, "content", []) or []
        )


def normalize_source_url(url: str) -> str:
    if not url:
        return ""
    try:
        split = urlsplit(url)
    except ValueError:
        return ""
    if split.scheme not in {"http", "https"} or not split.hostname or split.username:
        return ""
    query = urlencode(
        [
            (key, value)
            for key, value in parse_qsl(split.query, keep_blank_values=True)
            if key not in TRACKING_QUERY_KEYS
            and not any(key.startswith(prefix) for prefix in TRACKING_QUERY_PREFIXES)
        ],
        doseq=True,
    )
    return urlunsplit((split.scheme, split.netloc, split.path, query, ""))


def citation_label(label: str) -> str:
    markdown_link = MARKDOWN_LINK_RE.search(label)
    if markdown_link:
        return markdown_link.group(1).strip()
    return label.strip(" ()[]") or "Источник"
