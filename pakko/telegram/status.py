import asyncio
import logging
from dataclasses import dataclass
from secrets import randbelow
from time import monotonic

from aiogram.exceptions import (
    ClientDecodeError,
    TelegramAPIError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.types import InlineKeyboardMarkup, InputRichMessage, Message

from pakko.config import Settings
from pakko.request import BusyError, RequestBudget, Stage
from pakko.telegram.actions import inline_button
from pakko.telegram.localization import STAGES, ui

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ActiveRequest:
    chat_id: int
    thread_id: int | None
    conversation_id: int
    user_id: int
    message_id: int
    task: asyncio.Task
    draft_id: int
    cancelled_at: float | None = None
    quiet: bool = False
    accepts_stop: bool = True


class ActiveRequests:
    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._requests: dict[int, ActiveRequest] = {}

    def add(
        self,
        chat_id: int,
        thread_id: int | None,
        conversation_id: int,
        user_id: int,
        message_id: int,
        task: asyncio.Task,
    ) -> ActiveRequest | None:
        if message_id > 0 and any(
            item.chat_id == chat_id and item.message_id == message_id
            for item in self._requests.values()
        ):
            return None
        if len(self._requests) >= self._limit:
            raise BusyError()
        draft = randbelow(2**31 - 1) + 1
        while draft in self._requests:
            draft = randbelow(2**31 - 1) + 1
        request = ActiveRequest(
            chat_id, thread_id, conversation_id, user_id, message_id, task, draft
        )
        self._requests[draft] = request
        return request

    def remove(self, request: ActiveRequest) -> None:
        self._requests.pop(request.draft_id, None)

    def invalidate(
        self, conversation_id: int, *, except_request: ActiveRequest | None = None
    ) -> None:
        for item in self._requests.values():
            if (
                item.conversation_id == conversation_id
                and item.cancelled_at is None
                and item is not except_request
            ):
                item.quiet = True
                if item.task.cancel():
                    item.cancelled_at = monotonic()

    def stop(
        self,
        *,
        chat_id: int,
        thread_id: int | None,
        user_id: int | None = None,
        draft_id: int | None = None,
        conversation_id: int | None = None,
    ) -> bool:
        if user_id is None and (draft_id is None or chat_id < 0):
            return False
        for item in self._requests.values():
            if (
                item.chat_id == chat_id
                and item.thread_id == thread_id
                and (conversation_id is None or item.conversation_id == conversation_id)
                and (draft_id is None or item.draft_id == draft_id)
                and (user_id is None or item.user_id == user_id)
                and item.cancelled_at is None
                and not item.task.done()
                and item.accepts_stop
            ):
                if item.task.cancel():
                    item.cancelled_at = monotonic()
                    return True
        return False


class StatusThrottle:
    def __init__(self) -> None:
        self.global_next = 0.0
        self.chat_next: dict[int, float] = {}

    def allow(self, chat: int) -> bool:
        now = monotonic()
        self.chat_next = {key: at for key, at in self.chat_next.items() if at > now}
        if self.global_next > now or chat in self.chat_next:
            return False
        self.global_next = now + 0.05
        self.chat_next[chat] = now + 1
        return True

    def backoff(self, seconds: float) -> None:
        self.global_next = max(self.global_next, monotonic() + seconds)


class RequestStatus:
    """Keep only the latest stage. Telegram I/O runs in a separate, joined task."""

    def __init__(
        self,
        message: Message,
        request: ActiveRequest,
        budget: RequestBudget,
        settings: Settings,
        throttle: StatusThrottle,
        language: str,
        *,
        rich: bool = True,
        drafts: bool = True,
        statuses: bool = True,
        started_at: float | None = None,
    ) -> None:
        self.message = message
        self.request = request
        self.budget = budget
        self.settings = settings
        self.throttle = throttle
        self.language = language
        self.started = monotonic() if started_at is None else started_at
        self.first_status = True
        self.stage: Stage | None = None
        self.sent: str | None = None
        self.status_message: Message | None = None
        self.use_draft = drafts and message.chat.type == "private"
        self.show_statuses = statuses
        self.use_rich_draft = settings.telegram_rich_messages and rich
        self.sent_text_draft = False
        self.worker: asyncio.Task[None] | None = None
        self._closed = asyncio.Event()
        self._cleanup: asyncio.Task[None] | None = None
        self.first_delta = True
        self.preview: str | None = None
        self.visible = False

    def offer_preview(self, text: str | None) -> None:
        if not self._closed.is_set():
            self.preview = text

    def record_visible(self) -> None:
        if not self.visible:
            logger.info("request_first_visible_text_ms=%.0f", (monotonic() - self.started) * 1000)
            self.visible = True

    def report(self, stage: Stage) -> None:
        if self._closed.is_set():
            return
        if stage == Stage.FIRST_DELTA and self.first_delta:
            logger.info("request_first_delta_ms=%.0f", (monotonic() - self.started) * 1000)
            self.first_delta = False
        if stage not in STAGES or self.stage == stage:
            return
        if self.stage == Stage.REVISION and stage == Stage.GENERATION:
            return
        if self.budget.research and stage in {Stage.SEARCH, Stage.GENERATION}:
            return
        self.stage = stage
        if self.worker is None:
            self.worker = asyncio.create_task(self._run())

    async def _run(self) -> None:
        interval = self.settings.telegram_draft_update_interval_ms / 1000
        reserve = self.settings.telegram_delivery_reserve_seconds
        while not self._closed.is_set() and self.budget.remaining() > reserve:
            try:
                async with asyncio.timeout(interval):
                    await self._closed.wait()
                return
            except TimeoutError:
                pass
            if self._closed.is_set():
                return
            if self.stage is None:
                continue
            preview = self.preview if self.use_draft and self.stage == Stage.GENERATION else None
            if not self.show_statuses and preview is None:
                continue
            text = preview or ui(self.language, *STAGES[self.stage])
            if self.stage == Stage.RESEARCH_GATHER and self.budget.research_progress is not None:
                done, planned, sources = self.budget.research_progress
                text += ui(
                    self.language,
                    f" · направлений {done}/{planned} · источников {sources}",
                    f" · topics {done}/{planned} · sources {sources}",
                )
            if text == self.sent or not self.throttle.allow(self.message.chat.id):
                continue
            mode = (
                ("rich_draft" if self.use_rich_draft else "text_draft")
                if self.use_draft
                else "message"
            )
            try:
                async with self.budget.timeout(reserve=reserve, cap=0.7):
                    await self._send(text, preview is not None)
            except TelegramRetryAfter as exc:
                self.throttle.backoff(exc.retry_after)
                interval = min(5, interval * 2)
            except (TimeoutError, TelegramAPIError, ClientDecodeError) as exc:
                logger.info("telegram_progress_failed mode=%s error=%s", mode, type(exc).__name__)
                if not self.use_draft:
                    return
                if self.use_rich_draft:
                    self.use_rich_draft = False
                else:
                    self.use_draft = False
            else:
                logger.info("telegram_progress_updated mode=%s", mode)
                if preview is None and self.first_status:
                    logger.info("request_first_status_ms=%.0f", (monotonic() - self.started) * 1000)
                    self.first_status = False
                self.sent = text
                if preview is not None:
                    self.record_visible()

    async def _send(self, text: str, preview: bool) -> None:
        bot = self.message.bot
        if self.use_draft and bot is not None:
            if self.use_rich_draft:
                await bot.send_rich_message_draft(
                    self.request.chat_id,
                    self.request.draft_id,
                    InputRichMessage(
                        html=f"<p>{text}</p>" if preview else f"<tg-thinking>{text}</tg-thinking>"
                    ),
                    message_thread_id=self.request.thread_id,
                    can_stop=True,
                    keep_on_stop=False,
                )
                return
            await bot.send_message_draft(
                self.request.chat_id,
                self.request.draft_id,
                text=text,
                message_thread_id=self.request.thread_id,
                can_stop=True,
                keep_on_stop=False,
                parse_mode=None,
            )
            self.sent_text_draft = True
        elif self.status_message is None:
            stop = inline_button(
                ui(self.language, "Остановить", "Stop"),
                f"stop:{self.request.draft_id}",
                style="danger",
            )
            self.status_message = await self.message.answer(
                text,
                parse_mode=None,
                reply_markup=InlineKeyboardMarkup(inline_keyboard=[[stop]]),
            )
        else:
            await self.status_message.edit_text(text, parse_mode=None)

    async def quiesce(self) -> None:
        """Close input and let the bounded in-flight send return its message ID."""
        self._closed.set()
        self.budget.progress = None
        self.budget.preview = None
        self.preview = None
        if self.worker is not None:
            await asyncio.shield(self.worker)
            self.worker = None

    async def finish(self) -> None:
        self._closed.set()
        if self._cleanup is None:
            self._cleanup = asyncio.create_task(self._finish())
        await asyncio.shield(self._cleanup)

    async def _finish(self) -> None:
        self.request.accepts_stop = False
        await self.quiesce()
        message, self.status_message = self.status_message, None
        if message is None:
            return
        # A draft has no deletable message ID. Telegram clears it on a permanent
        # send or when the preview expires.
        deadline = monotonic() + 1
        for attempt in range(2):
            try:
                async with asyncio.timeout(min(0.5, deadline - monotonic())):
                    await message.delete()
                return
            except (
                TimeoutError,
                ClientDecodeError,
                TelegramNetworkError,
                TelegramRetryAfter,
                TelegramServerError,
            ) as exc:
                delay = exc.retry_after if isinstance(exc, TelegramRetryAfter) else 0
                if attempt == 0 and delay < deadline - monotonic():
                    await asyncio.sleep(delay)
                    continue
                logger.info("telegram_progress_delete_failed error=%s", type(exc).__name__)
            except TelegramAPIError as exc:
                logger.info("telegram_progress_delete_failed error=%s", type(exc).__name__)
                break
        try:
            async with asyncio.timeout(0.5):
                await message.edit_reply_markup(reply_markup=None)
        except (TimeoutError, TelegramAPIError, ClientDecodeError) as exc:
            logger.info("telegram_progress_disable_stop_failed error=%s", type(exc).__name__)
