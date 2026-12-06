from collections.abc import Buffer
from io import BytesIO
from pathlib import PurePath
from typing import cast

from aiogram import Bot
from aiogram.types import Message

from pakko.config import Settings
from pakko.documents import DOCX_MIME, MAX_OFFICE_BYTES, OFFICE_TYPES, XLSX_MIME
from pakko.llm.client import LLMInputAttachment
from pakko.telegram.localization import ui

ATTACHMENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": DOCX_MIME,
    ".xlsx": XLSX_MIME,
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".json": "application/json",
}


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
    if mime in OFFICE_TYPES:
        return data.startswith(b"PK\x03\x04")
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
    *,
    byte_limit: int | None = None,
    language: str = "ru",
) -> tuple[list[LLMInputAttachment], list[str]]:
    attachments: list[LLMInputAttachment] = []
    rejected: list[str] = []
    bot = cast(Bot, message.bot)
    remaining = settings.max_attachment_bytes if byte_limit is None else byte_limit

    photos = message.photo or []
    document = message.document
    if int(bool(photos)) + int(bool(document)) > settings.max_attachments:
        return [], [ui(language, "Слишком много вложений.", "Too many attachments.")]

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
        if mime in OFFICE_TYPES:
            limit = min(limit, MAX_OFFICE_BYTES)
        size_error = ui(language, "превышен лимит размера", "file size limit exceeded")
        if (
            limit <= 0
            or _attachment_too_large(size, settings)
            or (size is not None and size > limit)
        ):
            rejected.append(f"{filename} — {size_error}")
            return
        try:
            data = await _download_file_bytes(bot, file_id, limit)
        except AttachmentTooLarge:
            rejected.append(f"{filename} — {size_error}")
            return
        if not _matches_attachment_type(data, mime):
            reason = ui(
                language,
                "содержимое не соответствует формату",
                "file contents do not match its format",
            )
            rejected.append(f"{filename} — {reason}")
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
        if (
            mime_type is None
            or declared not in accepted
            or (mime_type in OFFICE_TYPES and not settings.enable_structured_documents)
        ):
            reason = ui(language, "формат не поддерживается", "unsupported format")
            rejected.append(f"{filename} — {reason}")
        else:
            if len(filename) > 220:
                filename = f"document{PurePath(filename).suffix}"
            await add(document.file_id, filename, mime_type, document.file_size)

    return attachments, rejected
