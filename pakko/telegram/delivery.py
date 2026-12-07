import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from sqlite3 import Error as SQLiteError
from time import monotonic
from typing import Any

from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest, TelegramRetryAfter
from aiogram.types import BufferedInputFile, InputRichMessage, Message, ReplyParameters

from pakko.analytics import ProductEvent
from pakko.assistant.service import AssistantService, PreparedAnswer
from pakko.config import Settings
from pakko.files import Artifact
from pakko.memory.repository import Conversation, DeliveryReceipt, SQLiteMemoryRepository
from pakko.request import RequestBudget
from pakko.telegram.actions import action_keyboard, build_link
from pakko.telegram.formatting import TelegramChunk, plain_text_fallback, telegram_chunks
from pakko.telegram.localization import ui
from pakko.telegram.rich import rich_html
from pakko.telegram.status import RequestStatus

logger = logging.getLogger(__name__)

control_delivery: ContextVar[
    Callable[[Message, str, dict[str, Any], tuple[str, str] | None], Awaitable[Message]] | None
] = ContextVar("control_delivery", default=None)


async def control_reply(
    message: Message, text: str, *, history: tuple[str, str] | None = None, **options: Any
) -> Message:
    if deliver := control_delivery.get():
        return await deliver(message, text, options, history)
    return await message.answer(text, **options)


async def send_artifact(
    message: Message,
    artifact: Artifact,
    reply: ReplyParameters | None = None,
) -> Message:
    sent = await message.answer_document(
        BufferedInputFile(artifact.data, filename=artifact.filename),
        reply_parameters=reply,
        disable_content_type_detection=True,
    )
    logger.info(
        "artifact_delivered format=%s bytes=%d",
        artifact.filename.rsplit(".", 1)[-1],
        len(artifact.data),
    )
    return sent


async def _answer_chunk_safely(
    message: Message,
    chunk: TelegramChunk,
    reply_parameters: ReplyParameters | None,
    budget: RequestBudget,
    retries: int,
    reserve: float = 0,
    delivered_ids: list[int] | None = None,
) -> AsyncIterator[tuple[str, bool]]:
    try:
        await _send_text(
            message,
            chunk.html,
            ParseMode.HTML,
            reply_parameters,
            budget,
            retries,
            reserve,
            delivered_ids,
        )
    except TelegramBadRequest as exc:
        if "parse entities" not in exc.message.lower():
            raise
        logger.warning("telegram_html_fallback")
        for text in plain_text_fallback(chunk):
            await _send_text(
                message,
                text,
                None,
                reply_parameters,
                budget,
                retries,
                reserve,
                delivered_ids,
            )
            yield text, True
    else:
        yield chunk.plain, False


async def _send_text(
    message: Message,
    text: str,
    parse_mode: ParseMode | None,
    reply_parameters: ReplyParameters | None,
    budget: RequestBudget,
    retries: int,
    reserve: float,
    delivered_ids: list[int] | None,
) -> None:
    for attempt in range(retries + 1):
        try:
            async with budget.timeout(reserve=reserve):
                sent = await message.answer(
                    text,
                    parse_mode=parse_mode,
                    reply_parameters=reply_parameters,
                )
        except TelegramRetryAfter as exc:
            delay = exc.retry_after
            if attempt >= retries or delay >= budget.remaining() - reserve:
                raise
            await asyncio.sleep(delay)
        else:
            if delivered_ids is not None:
                delivered_ids.append(sent.message_id)
            return


async def _notify(
    message: Message, text: str, budget: RequestBudget, reply: ReplyParameters | None
) -> None:
    try:
        async with budget.timeout(cap=2):
            await message.answer(
                text,
                parse_mode=None,
                reply_parameters=reply,
            )
    except (TimeoutError, TelegramAPIError) as exc:
        logger.info("telegram_notice_failed error=%s", type(exc).__name__)


async def _deliver(
    message: Message,
    reply: ReplyParameters | None,
    settings: Settings,
    assistant: AssistantService,
    answer: PreparedAnswer,
    budget: RequestBudget,
    notice_reserve: float,
    *,
    conversation: Conversation | None = None,
    language: str = "ru",
    repository: SQLiteMemoryRepository | None = None,
    progress: RequestStatus | None = None,
) -> None:
    delivered: list[str] = []
    delivered_ids: list[int] = []
    completed = False
    failed = False
    used_plain_fallback = False
    chat_id = conversation.context_id if conversation else message.chat.id
    history_reserve = min(1.0, budget.remaining() / 4)
    try:
        rich_sent = False
        if (
            settings.telegram_rich_messages
            and (conversation is None or conversation.rich)
            and (progress is None or not progress.sent_text_draft)
        ):
            rich_sent = await _try_rich_delivery(
                message,
                reply,
                assistant,
                answer,
                chat_id,
                budget,
                notice_reserve + history_reserve,
                delivered_ids,
            )
            if rich_sent:
                delivered.append(answer.text)
                if progress is not None:
                    progress.record_visible()
        for chunk in () if rich_sent else telegram_chunks(answer.text):
            async with budget.timeout(reserve=notice_reserve + history_reserve):
                if not await assistant.is_current(chat_id, answer):
                    return
                async for text, is_plain in _answer_chunk_safely(
                    message,
                    chunk,
                    reply,
                    budget,
                    settings.telegram_delivery_retries,
                    notice_reserve + history_reserve,
                    delivered_ids,
                ):
                    used_plain_fallback |= is_plain
                    delivered.append(text)
                    if progress is not None:
                        progress.record_visible()
        completed = bool(delivered)
        if completed and progress is not None:
            progress.request.accepts_stop = False
    except (TelegramAPIError, TimeoutError) as exc:
        if not delivered:
            raise
        failed = True
        logger.warning(
            "telegram_partial_delivery chunks=%s error=%s", len(delivered), type(exc).__name__
        )
    finally:
        if delivered:
            if completed and not used_plain_fallback:
                text = answer.text
            else:
                text = "\n".join(delivered) if used_plain_fallback else "".join(delivered)
            try:
                link = (
                    build_link(answer, conversation, settings, budget.user_id, tuple(delivered_ids))
                    if completed
                    and conversation is not None
                    and delivered_ids
                    and budget.user_id is not None
                    else None
                )
                receipt = (
                    DeliveryReceipt(budget.user_id, tuple(delivered_ids))
                    if delivered_ids and budget.user_id is not None
                    else None
                )
                async with budget.timeout(reserve=notice_reserve):
                    saved = await assistant.record_delivery(
                        chat_id,
                        answer,
                        text,
                        partial=not completed,
                        link=link,
                        receipt=receipt,
                    )
                if saved and link and message.bot and repository and conversation:
                    async with budget.timeout(reserve=notice_reserve, cap=0.5):
                        keyboard = action_keyboard(link, language)
                        if keyboard.inline_keyboard and await repository.conversation_is_current(
                            conversation
                        ):
                            await message.bot.edit_message_reply_markup(
                                chat_id=message.chat.id,
                                message_id=delivered_ids[-1],
                                reply_markup=keyboard,
                            )
            except (TimeoutError, SQLiteError) as exc:
                logger.warning("answer_history_write_failed error=%s", type(exc).__name__)
            except TelegramAPIError as exc:
                logger.info("answer_keyboard_failed error=%s", type(exc).__name__)
    if completed and answer.artifacts:
        for artifact in answer.artifacts:
            try:
                async with budget.timeout(reserve=notice_reserve, cap=6):
                    if not await assistant.is_current(chat_id, answer):
                        break
                    sent = await send_artifact(message, artifact, reply)
                if (
                    repository
                    and conversation
                    and not conversation.private
                    and budget.user_id
                    and answer.generation
                    and isinstance(sent, Message)
                    and sent.document
                ):
                    try:
                        ttl = min(
                            conversation.effective_ttl(settings), settings.answer_action_ttl_seconds
                        )
                        await repository.save_file_reference(
                            conversation,
                            budget.user_id,
                            answer.generation,
                            sent.document.file_id,
                            sent.message_id,
                            ttl,
                        )
                    except (TimeoutError, SQLiteError) as exc:
                        logger.info("artifact_reference_save_failed error=%s", type(exc).__name__)
                if repository:
                    await repository.product_event(settings, ProductEvent.EXPORT)
            except (TimeoutError, TelegramAPIError) as exc:
                logger.info("artifact_delivery_failed error=%s", type(exc).__name__)
                await _notify(
                    message,
                    ui(
                        language,
                        "Не удалось отправить файл анализа.",
                        "Could not send an analysis file.",
                    ),
                    budget,
                    reply,
                )
                break
    if failed:
        await _notify(
            message,
            ui(
                language,
                "Доставлена только часть ответа.",
                "Only part of the answer was delivered.",
            ),
            budget,
            reply,
        )
    if repository and completed:
        events = [ProductEvent.DELIVERED]
        if answer.used_personal_memory:
            events.append(ProductEvent.MEMORY_USED)
        if answer.used_tools:
            events.append(ProductEvent.TOOL)
        if answer.assessment and answer.assessment.search_executed:
            events.append(ProductEvent.SEARCH)
        await repository.product_event(
            settings,
            *events,
            user_id=budget.user_id,
            elapsed_ms=max(0, round((monotonic() - budget.started_at) * 1000)),
        )


async def _try_rich_delivery(
    message: Message,
    reply: ReplyParameters | None,
    assistant: AssistantService,
    answer: PreparedAnswer,
    context_id: int,
    budget: RequestBudget,
    reserve: float,
    delivered_ids: list[int],
) -> bool:
    bot = message.bot
    if bot is None:
        return False
    try:
        html = rich_html(answer.text)
    except ValueError:
        logger.info("telegram_rich_fallback cause=limits")
        return False
    try:
        async with budget.timeout(reserve=reserve):
            if not await assistant.is_current(context_id, answer):
                return False
            sent = await bot.send_rich_message(
                chat_id=message.chat.id,
                message_thread_id=message.message_thread_id,
                reply_parameters=reply,
                rich_message=InputRichMessage(
                    html=html,
                    skip_entity_detection=True,
                ),
            )
    except (TelegramBadRequest, TelegramRetryAfter) as exc:
        if isinstance(exc, TelegramRetryAfter):
            if exc.retry_after >= budget.remaining() - reserve:
                raise
            await asyncio.sleep(exc.retry_after)
        logger.info("telegram_rich_fallback cause=%s", type(exc).__name__)
        return False
    delivered_ids.append(sent.message_id)
    return True
