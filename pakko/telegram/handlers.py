import asyncio
import logging
import random
from collections.abc import Buffer
from datetime import UTC, datetime
from io import BytesIO
from pathlib import PurePath
from sqlite3 import Error as SQLiteError
from time import monotonic
from typing import cast
from uuid import uuid4

from aiogram import Bot, Router
from aiogram.enums import ChatMemberStatus, ParseMode
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)
from aiogram.filters import Command
from aiogram.types import Message, MessageEntity, ReplyParameters
from openai import APIConnectionError, APIError, APIStatusError

from pakko.assistant import AssistantService
from pakko.assistant.service import CLEARED_NOTICE, PreparedAnswer
from pakko.config import Settings
from pakko.llm.client import (
    QUOTA_ERROR_CODES,
    LLMInputAttachment,
    ModelResponseError,
    WebSearchUnavailable,
)
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.memory.service import MemoryService
from pakko.request import (
    BusyError,
    RateLimitError,
    RequestBudget,
    RequestLimitError,
    RequestSlots,
    SpendLimitError,
    request_id,
)
from pakko.telegram.formatting import TelegramChunk, plain_text_fallback, telegram_chunks
from pakko.telegram.triggers import (
    is_addressed_to_bot,
    normalize_bot_username,
    strip_bot_addressing,
)

logger = logging.getLogger(__name__)

START_TEXT = """Пакко помогает искать информацию, проверять факты и собирать краткие исследования.

Что можно спросить:
- проверь факт и покажи, где могут быть сомнения;
- найди свежие данные с источниками;
- сравни варианты и выдели главное;
- объясни сложную тему простыми словами.

В личном чате просто отправьте вопрос. В группе обратитесь ко мне через @username, Pakko или Пакко.
"""

HELP_TEXT = """Команды:
/start - описание возможностей
/help - справка
/clear - очистить контекст текущего чата
/status - состояние памяти текущего чата

Примеры:
Пакко, проверь этот факт
@pakkkobot найди свежую статистику рынка игр
Пакко, сравни эти два подхода
Пакко, объясни проще

Поддерживаются текст, фото, PDF и простые текстовые файлы.
В группе очистить общий контекст могут администраторы.
"""

UNSUPPORTED_MESSAGE_TEXT = (
    "Этот тип сообщения не поддерживается. "
    "Пришлите вопрос текстом, а если вложение важно, кратко опишите его."
)

SEARCH_STATUS_TEXT = "Ищу и проверяю источники..."
DEFAULT_ATTACHMENT_PROMPT = "Проанализируй вложение и ответь на основе его содержимого."
ATTACHMENT_TYPES = {
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".json": "application/json",
}


def _is_allowed(message: Message, settings: Settings) -> bool:
    user = message.from_user
    if user and (user.is_bot or user.id in settings.blocked_user_ids):
        return False
    if settings.access_mode == "users":
        return user is not None and user.id in settings.allowed_user_ids
    if settings.access_mode == "chats":
        return message.chat.id in settings.allowed_chat_ids
    return True


async def _can_clear(message: Message) -> bool:
    if message.chat.type == "private":
        return True
    if message.from_user is None or message.bot is None:
        return False
    try:
        member = await message.bot.get_chat_member(message.chat.id, message.from_user.id)
    except TelegramAPIError as exc:
        logger.warning("clear_permission_failed error=%s", type(exc).__name__)
        return False
    return member.status in {ChatMemberStatus.ADMINISTRATOR, ChatMemberStatus.CREATOR}


def _is_reply_to_bot(message: Message, username: str) -> bool:
    reply = message.reply_to_message
    if not reply or not reply.from_user:
        return False

    bot_id = getattr(message.bot, "id", None)
    if bot_id is not None and reply.from_user.id == bot_id:
        return True

    reply_username = reply.from_user.username
    if not reply_username:
        return False

    return (
        normalize_bot_username(reply_username).casefold()
        == normalize_bot_username(username).casefold()
    )


def _reply_parameters_for_group(message: Message) -> ReplyParameters | None:
    if message.chat.type == "private":
        return None

    return ReplyParameters(message_id=message.message_id)


def _reply_context_text(message: Message) -> str | None:
    reply = message.reply_to_message
    if not reply:
        return None

    text = getattr(reply, "text", None) or getattr(reply, "caption", None)
    if not text:
        return None

    return text.strip() or None


def _message_text(message: Message) -> str:
    return (message.text or message.caption or "").strip()


def _message_entities(message: Message) -> list[MessageEntity] | None:
    if message.text is not None:
        return message.entities
    return message.caption_entities


def _has_supported_input(message: Message) -> bool:
    return bool(message.text or message.caption or message.photo or message.document)


def _attachment_too_large(file_size: int | None, settings: Settings) -> bool:
    return file_size is not None and file_size > settings.max_input_file_bytes


class AttachmentTooLarge(ValueError):
    pass


class _LimitedBuffer(BytesIO):
    def __init__(self, limit: int) -> None:
        super().__init__()
        self._limit = limit

    def write(self, data: Buffer, /) -> int:
        if self.tell() + memoryview(data).nbytes > self._limit:
            raise AttachmentTooLarge()
        return super().write(data)


async def _download_file_bytes(bot: Bot, file_id: str, limit: int) -> bytes:
    telegram_file = await bot.get_file(file_id)
    if not telegram_file.file_path:
        raise ValueError("Telegram file_path is empty")
    if telegram_file.file_size is not None and telegram_file.file_size > limit:
        raise AttachmentTooLarge()

    with _LimitedBuffer(limit) as buffer:
        await bot.download_file(telegram_file.file_path, destination=buffer)
        if buffer.getbuffer().nbytes > limit:
            raise AttachmentTooLarge()
        return buffer.getvalue()


def _matches_attachment_type(data: bytes, mime: str) -> bool:
    if mime == "application/pdf":
        return data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]
    if mime == "image/jpeg":
        return data.startswith(b"\xff\xd8\xff")
    if mime == "image/png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if mime == "image/webp":
        return data.startswith(b"RIFF") and data[8:12] == b"WEBP"
    try:
        return bool(data) and "\x00" not in data.decode("utf-8-sig")
    except UnicodeError:
        return False


async def _collect_input_attachments(
    message: Message,
    settings: Settings,
) -> tuple[list[LLMInputAttachment], list[str]]:
    attachments: list[LLMInputAttachment] = []
    rejected: list[str] = []
    bot = cast(Bot, message.bot)
    remaining = settings.max_attachment_bytes

    photos = message.photo or []
    document = message.document
    if int(bool(photos)) + int(bool(document)) > settings.max_attachments:
        return [], ["Слишком много вложений в одном сообщении."]

    async def add(
        file_id: str,
        filename: str,
        mime: str,
        size: int | None,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        nonlocal remaining
        limit = min(settings.max_input_file_bytes, remaining)
        if (
            limit <= 0
            or _attachment_too_large(size, settings)
            or (size is not None and size > limit)
        ):
            rejected.append(f"{filename} — превышен лимит размера")
            return
        try:
            data = await _download_file_bytes(bot, file_id, limit)
        except AttachmentTooLarge:
            rejected.append(f"{filename} — превышен лимит размера")
            return
        if not _matches_attachment_type(data, mime):
            rejected.append(f"{filename} — содержимое не соответствует формату")
            return
        attachments.append(LLMInputAttachment(filename, mime, data, width, height))
        remaining -= len(data)

    if photos:
        photo = max(photos, key=lambda item: ((item.file_size or 0), item.width * item.height))
        await add(
            photo.file_id,
            "telegram-photo.jpg",
            "image/jpeg",
            photo.file_size,
            photo.width,
            photo.height,
        )

    if document:
        filename = PurePath(document.file_name or "document").name
        mime_type = ATTACHMENT_TYPES.get(PurePath(filename).suffix.lower())
        declared = (document.mime_type or "").split(";", 1)[0].strip().lower()
        accepted = {"", "application/octet-stream", mime_type}
        if mime_type in {"application/json", "text/csv", "text/markdown"}:
            accepted.add("text/plain")
        if mime_type is None or declared not in accepted:
            rejected.append(f"{filename} — формат не поддерживается")
        else:
            if len(filename) > 220:
                filename = f"document{PurePath(filename).suffix}"
            await add(document.file_id, filename, mime_type, document.file_size)

    return attachments, rejected


def _format_last_activity(value: datetime | None) -> str:
    if value is None:
        return "нет"
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)

    seconds = int((datetime.now(UTC) - value).total_seconds())
    if seconds < 0:
        seconds = 0
    if seconds < 60:
        return "только что"

    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} {_plural_ru(minutes, 'минуту', 'минуты', 'минут')} назад"

    hours = minutes // 60
    if hours < 24:
        return f"{hours} {_plural_ru(hours, 'час', 'часа', 'часов')} назад"

    days = hours // 24
    return f"{days} {_plural_ru(days, 'день', 'дня', 'дней')} назад"


def _plural_ru(value: int, one: str, few: str, many: str) -> str:
    if 11 <= value % 100 <= 14:
        return many
    if value % 10 == 1:
        return one
    if 2 <= value % 10 <= 4:
        return few
    return many


async def _delete_message_safely(message: Message | None, budget: RequestBudget) -> None:
    if message is None or budget.remaining() <= 0:
        return
    try:
        async with budget.timeout(cap=0.5):
            await message.delete()
    except (TimeoutError, TelegramAPIError) as exc:
        logger.debug("status_delete_failed error=%s", type(exc).__name__)


async def _answer_chunk_safely(
    message: Message,
    chunk: TelegramChunk,
    reply_parameters: ReplyParameters | None,
    budget: RequestBudget,
    retries: int,
    reserve: float = 0,
) -> str | None:
    text = chunk.html
    parse_mode: ParseMode | None = ParseMode.HTML
    for attempt in range(retries + 1):
        while True:
            try:
                async with budget.timeout(reserve=reserve):
                    await message.answer(
                        text, parse_mode=parse_mode, reply_parameters=reply_parameters
                    )
                return text if parse_mode is None else None
            except TelegramBadRequest as exc:
                if parse_mode is None or "parse entities" not in exc.message.lower():
                    raise
                logger.warning("telegram_html_fallback")
                text, parse_mode = plain_text_fallback(chunk), None
            except (TelegramRetryAfter, TelegramNetworkError, TelegramServerError) as exc:
                delay = (
                    exc.retry_after
                    if isinstance(exc, TelegramRetryAfter)
                    else (random.uniform(0, min(2, 0.5 * 2**attempt)))
                )
                if attempt >= retries or delay >= budget.remaining() - reserve:
                    raise
                await asyncio.sleep(delay)
                break
    raise RuntimeError("Telegram retry loop exhausted")


def build_router(
    settings: Settings,
    assistant: AssistantService,
    repository: SQLiteMemoryRepository,
    slots: RequestSlots,
) -> Router:
    router = Router()
    router.message.filter(lambda message: _is_allowed(message, settings))

    @router.message(Command("start"))
    async def start(message: Message) -> None:
        await message.answer(START_TEXT)

    @router.message(Command("help"))
    async def help_command(message: Message) -> None:
        await message.answer(HELP_TEXT)

    @router.message(Command("clear"))
    async def clear(message: Message) -> None:
        budget = RequestBudget.start(settings)
        try:
            async with budget.timeout():
                if await _can_clear(message):
                    if await repository.clear_chat(
                        message.chat.id,
                        message_id=message.message_id,
                        dedup_seconds=settings.dedup_retention_seconds,
                    ):
                        await message.answer(CLEARED_NOTICE, parse_mode=None)
                else:
                    await message.answer(
                        "Очистить общий контекст могут администраторы чата.", parse_mode=None
                    )
        except (SQLiteError, TimeoutError, TelegramAPIError) as exc:
            await _notify(message, _error_text(exc), budget, _reply_parameters_for_group(message))

    @router.message(Command("status"))
    async def status(message: Message) -> None:
        chat_status = await repository.status(message.chat.id)
        last_activity = _format_last_activity(chat_status.last_activity_at)
        await message.answer(
            "\n".join(
                [
                    "Статус контекста:",
                    f"- сообщений в памяти: {chat_status.message_count}",
                    f"- размер summary: {chat_status.summary_chars} символов",
                    f"- последняя активность: {last_activity}",
                    "\nЧтобы начать с чистого листа, отправьте /clear.",
                ]
            )
        )

    @router.message(_has_supported_input)
    async def supported_message(message: Message) -> None:
        text = _message_text(message)
        if message.chat.type != "private" and not (
            is_addressed_to_bot(
                text,
                settings.telegram_bot_username,
                _message_entities(message),
            )
            or _is_reply_to_bot(message, settings.telegram_bot_username)
        ):
            return

        user_text = strip_bot_addressing(text, settings.telegram_bot_username).strip()
        reply_parameters = _reply_parameters_for_group(message)
        if MemoryService.is_clear_intent(user_text):
            await clear(message)
            return
        token = request_id.set(uuid4().hex)
        user_id = message.from_user.id if message.from_user else message.chat.id
        budget = RequestBudget.start(settings, user_id=user_id)
        notice_reserve = min(1.0, budget.remaining() / 10)
        try:
            async with (
                budget.timeout(reserve=notice_reserve),
                slots.acquire(message.chat.id, user_id, budget),
            ):
                if len(user_text) > settings.max_user_message_chars:
                    raise RequestLimitError("Message is too long")
                if not user_text and not (message.photo or message.document):
                    await _notify(message, "Слушаю. Задайте вопрос.", budget, reply_parameters)
                    return
                if not await repository.admit_message(
                    message.chat.id, message.message_id, user_id, settings
                ):
                    logger.info("duplicate_message")
                    return
                await _process_message(
                    message,
                    user_text,
                    reply_parameters,
                    settings,
                    assistant,
                    budget,
                    notice_reserve,
                )
        except Exception as exc:
            logger.warning("request_failed error=%s", type(exc).__name__)
            await _notify(message, _error_text(exc), budget, reply_parameters)
        finally:
            request_id.reset(token)

    @router.message()
    async def unsupported_message(message: Message) -> None:
        caption = (message.caption or "").strip()
        if message.chat.type != "private" and not (
            is_addressed_to_bot(
                caption,
                settings.telegram_bot_username,
                message.caption_entities,
            )
            or _is_reply_to_bot(message, settings.telegram_bot_username)
        ):
            return

        await message.answer(
            UNSUPPORTED_MESSAGE_TEXT,
            reply_parameters=_reply_parameters_for_group(message),
        )

    return router


async def _notify(
    message: Message, text: str, budget: RequestBudget, reply: ReplyParameters | None
) -> None:
    try:
        async with budget.timeout(cap=2):
            await message.answer(text, parse_mode=None, reply_parameters=reply)
    except (TimeoutError, TelegramAPIError) as exc:
        logger.info("telegram_notice_failed error=%s", type(exc).__name__)


async def _process_message(
    message: Message,
    user_text: str,
    reply: ReplyParameters | None,
    settings: Settings,
    assistant: AssistantService,
    budget: RequestBudget,
    notice_reserve: float,
) -> None:
    try:
        attachments, rejected = await _collect_input_attachments(message, settings)
    except (TelegramAPIError, ValueError) as exc:
        logger.warning("attachment_download_failed error=%s", type(exc).__name__)
        await _notify(
            message, "Не удалось скачать вложение. Попробуйте отправить его ещё раз.", budget, reply
        )
        return
    if rejected:
        await _notify(message, "Вложения пропущены.\n" + "\n".join(rejected), budget, reply)
        if not attachments:
            return
    user_text = user_text or DEFAULT_ATTACHMENT_PROMPT
    reply_context = _reply_context_text(message)
    status_message: Message | None = None

    async def show_search_status() -> None:
        nonlocal status_message
        try:
            async with budget.timeout(cap=1):
                status_message = await message.answer(SEARCH_STATUS_TEXT, reply_parameters=reply)
        except (TelegramAPIError, TimeoutError) as exc:
            logger.debug("search_status_failed error=%s", type(exc).__name__)

    try:
        prepared = await assistant.prepare_answer(
            message.chat.id,
            user_text,
            reply_context=reply_context,
            attachments=attachments,
            budget=budget,
            on_search_required=show_search_status,
        )
        delivery_start = monotonic()
        try:
            await _deliver(message, reply, settings, assistant, prepared, budget, notice_reserve)
        finally:
            logger.info("answer_delivery_ms=%.0f", (monotonic() - delivery_start) * 1_000)
    finally:
        await _delete_message_safely(status_message, budget)


async def _deliver(
    message: Message,
    reply: ReplyParameters | None,
    settings: Settings,
    assistant: AssistantService,
    answer: PreparedAnswer,
    budget: RequestBudget,
    notice_reserve: float,
) -> None:
    delivered: list[str] = []
    completed = False
    failed = False
    used_plain_fallback = False
    chat_id = message.chat.id
    history_reserve = min(1.0, budget.remaining() / 4)
    try:
        for chunk in telegram_chunks(answer.text):
            async with budget.timeout(reserve=notice_reserve + history_reserve):
                if not await assistant.is_current(chat_id, answer):
                    return
                fallback_text = await _answer_chunk_safely(
                    message,
                    chunk,
                    reply,
                    budget,
                    settings.telegram_delivery_retries,
                    notice_reserve + history_reserve,
                )
            used_plain_fallback |= fallback_text is not None
            delivered.append(fallback_text if fallback_text is not None else chunk.plain)
        completed = bool(delivered)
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
                async with budget.timeout(reserve=notice_reserve):
                    await assistant.record_delivery(chat_id, answer, text, partial=not completed)
            except (TimeoutError, SQLiteError) as exc:
                logger.warning("answer_history_write_failed error=%s", type(exc).__name__)
    if failed:
        await _notify(
            message,
            "Доставлена только часть ответа. Остальные части отправить не удалось.",
            budget,
            reply,
        )


def _error_text(exc: Exception) -> str:
    if isinstance(exc, BusyError):
        return "Сейчас слишком много запросов. Попробуйте чуть позже."
    if isinstance(exc, RateLimitError):
        return "Достигнут лимит запросов. Попробуйте позже."
    if isinstance(exc, SpendLimitError):
        return "Достигнут бюджет обработки запросов. Попробуйте в следующем расчётном периоде."
    if isinstance(exc, RequestLimitError):
        return "Запрос превышает лимит контекста или обработки. Сократите его и попробуйте снова."
    if isinstance(exc, TimeoutError):
        return "Время ожидания истекло. Попробуйте сократить запрос или отправить его позже."
    if isinstance(exc, APIStatusError):
        if exc.code in QUOTA_ERROR_CODES:
            return "Провайдер исчерпал квоту обработки запросов. Попробуйте позже."
        if exc.status_code in {401, 403, 404}:
            return "Сервису не удалось получить доступ к модели. Сообщите администратору бота."
        if exc.status_code in {400, 422}:
            return "Модель отклонила параметры запроса или формат вложения."
    if isinstance(exc, WebSearchUnavailable):
        return "Интернет-проверка сейчас недоступна. Попробуйте позже."
    if isinstance(exc, (APIConnectionError, APIError, ModelResponseError)):
        return "Сервис модели временно недоступен. Попробуйте позже."
    if isinstance(exc, SQLiteError):
        return "Не удалось обратиться к памяти чата. Попробуйте позже."
    if isinstance(exc, TelegramAPIError):
        return "Не удалось доставить ответ через Telegram. Попробуйте позже."
    return "Не удалось обработать запрос. Попробуйте ещё раз позже."
