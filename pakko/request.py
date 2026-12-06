import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from time import monotonic

from pakko.config import Settings

request_id: ContextVar[str] = ContextVar("request_id", default="-")
operation_deadline: ContextVar[float | None] = ContextVar("operation_deadline", default=None)
logger = logging.getLogger(__name__)


class Stage(StrEnum):
    ACCEPTED = "accepted"
    QUEUED = "queued"
    IMAGE = "image"
    DOCUMENT = "document"
    TRANSCRIPTION = "transcription"
    SEARCH = "search"
    GENERATION = "generation"
    FIRST_DELTA = "first_delta"
    VERIFICATION = "verification"
    REVISION = "revision"
    RESEARCH_PLAN = "research_plan"
    RESEARCH_GATHER = "research_gather"
    RESEARCH_CHECK = "research_check"
    RESEARCH_REPORT = "research_report"
    DATA_ANALYSIS = "data_analysis"
    READY = "ready"


class RequestLimitError(Exception):
    """The request has exhausted a configured application limit."""


class SpendLimitError(RequestLimitError):
    """The ledger could not reserve funds for a new attempt."""


class BusyError(RequestLimitError):
    """The queue is full or the request waited too long."""


class RateLimitError(RequestLimitError):
    """The caller exceeded an application request quota."""


@dataclass(slots=True)
class RequestBudget:
    deadline: float
    calls_left: int
    retries_left: int
    input_left: int
    output_left: int
    tools_left: int
    user_id: int | None = None
    estimated_cost_usd: float = 0.0
    reserved_unknown_cost_usd: float = 0.0
    provider_attempts: int = 0
    token_count_attempts: int = 0
    progress: Callable[[Stage], None] | None = None
    stream_responses: bool = True
    preview: Callable[[str | None], None] | None = None
    preview_validator: Callable[[str], str | None] | None = None
    spend_limit_usd: float | None = None
    research_progress: tuple[int, int, int] | None = None
    research: bool = False
    code_interpreter_started: bool = False
    operation: str = "responses"
    started_at: float = field(default_factory=monotonic)

    def report(self, stage: Stage) -> None:
        if self.progress is not None:
            try:
                self.progress(stage)
            except Exception:
                logger.debug("request_progress_failed", exc_info=False)

    def report_preview(self, text: str | None) -> None:
        if self.preview is not None:
            try:
                self.preview(text)
            except Exception:
                logger.debug("request_preview_failed", exc_info=False)

    @classmethod
    def start(
        cls,
        settings: Settings,
        *,
        user_id: int | None = None,
        maintenance: bool = False,
        research: bool = False,
    ) -> "RequestBudget":
        if research:
            return cls(
                deadline=monotonic() + settings.research_timeout_seconds,
                calls_left=settings.research_max_topics + 4,
                retries_left=0,
                input_left=settings.max_input_tokens * (settings.research_max_topics + 4),
                output_left=24_000,
                tools_left=settings.research_max_search_calls,
                user_id=user_id,
                spend_limit_usd=settings.research_budget_usd,
                research=True,
            )
        return cls(
            deadline=monotonic()
            + (settings.summary_timeout_seconds if maintenance else settings.max_answer_seconds),
            calls_left=1 if maintenance else settings.max_llm_calls_per_request,
            retries_left=min(1, settings.openai_request_retries)
            if maintenance
            else settings.openai_request_retries,
            input_left=settings.max_input_tokens * 2
            if maintenance
            else settings.max_total_input_tokens,
            output_left=settings.summary_max_output_tokens * 2
            if maintenance
            else settings.max_total_output_tokens,
            tools_left=0 if maintenance else settings.max_tool_calls,
            user_id=user_id,
        )

    def check_attempt_cost(self, estimate: float) -> None:
        if (
            self.spend_limit_usd is not None
            and self.estimated_cost_usd + self.reserved_unknown_cost_usd + estimate
            > self.spend_limit_usd + 1e-9
        ):
            raise SpendLimitError("Request spend cap exhausted")

    def remaining(self) -> float:
        return max(0.0, self.deadline - monotonic())

    @asynccontextmanager
    async def timeout(self, *, reserve: float = 0, cap: float | None = None) -> AsyncIterator[None]:
        now = monotonic()
        deadline = self.deadline - reserve
        enclosing = operation_deadline.get()
        if enclosing is not None:
            deadline = min(deadline, enclosing)
        if cap is not None:
            deadline = min(deadline, now + cap)
        if deadline <= now:
            raise TimeoutError("Request deadline exceeded")

        token = operation_deadline.set(deadline)
        try:
            async with asyncio.timeout(deadline - now):
                yield
        finally:
            operation_deadline.reset(token)

    def require_time(self, *, reserve: float = 0) -> float:
        duration = self.remaining() - reserve
        if duration <= 0:
            raise TimeoutError("Request deadline exceeded")
        return duration

    def begin_call(self) -> None:
        self.require_time()
        if self.calls_left <= 0:
            raise RequestLimitError("LLM call limit reached")
        self.calls_left -= 1


@dataclass(eq=False, slots=True)
class _Ticket:
    chat_id: int
    user_id: int


class RequestSlots:
    """One event loop owns the bounded queue and the currently running requests."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._active: dict[int, int] = {}
        self._queue: list[_Ticket] = []
        self._changed = asyncio.Event()
        self._stopping = False
        self._maintenance = False

    @property
    def active_chats(self) -> tuple[int, ...]:
        return tuple(self._active)

    def stop(self) -> None:
        self._stopping = True
        self._notify()

    @contextmanager
    def pause_admission(self) -> Iterator[tuple[int, ...]]:
        self._maintenance = True
        try:
            yield self.active_chats
        finally:
            self._maintenance = False
            self._notify()

    def _notify(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def _can_enter(self, ticket: _Ticket) -> bool:
        if (
            self._stopping
            or self._maintenance
            or len(self._active) >= self._settings.max_concurrent_requests
        ):
            return False
        if (
            ticket.chat_id in self._active
            or list(self._active.values()).count(ticket.user_id)
            >= self._settings.max_concurrent_requests_per_user
        ):
            return False
        for earlier in self._queue:
            if earlier is ticket:
                break
            if earlier.chat_id == ticket.chat_id:
                return False
        return True

    @asynccontextmanager
    async def acquire(
        self, chat_id: int, user_id: int, budget: RequestBudget
    ) -> AsyncIterator[None]:
        budget.require_time()
        ticket = _Ticket(chat_id, user_id)
        if not self._can_enter(ticket):
            user_pending = sum(item.user_id == user_id for item in self._queue)
            if (
                self._stopping
                or len(self._queue) >= self._settings.max_pending_requests
                or user_pending >= self._settings.max_pending_requests_per_user
            ):
                raise BusyError()
            self._queue.append(ticket)
            budget.report(Stage.QUEUED)
            try:
                async with budget.timeout(cap=self._settings.max_queue_wait_seconds):
                    while not self._can_enter(ticket):
                        if self._stopping:
                            raise BusyError()
                        await self._changed.wait()
            except TimeoutError:
                raise BusyError() from None
            finally:
                self._queue.remove(ticket)
                self._notify()
        self._active[chat_id] = user_id
        try:
            yield
        finally:
            del self._active[chat_id]
            self._notify()
