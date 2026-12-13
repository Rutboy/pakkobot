import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from aiogram.types import Message

NAME_PATTERN = re.compile(r"^\s*(pakko|пакко)(?!\w)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class IncomingMessage:
    kind: Literal["plain", "topic", "topic_root", "bot", "other", "external", "quote"]
    reply: Message | None
    quote: str | None
    forwarded: bool

    @property
    def reply_id(self) -> int | None:
        if self.kind in {"external", "quote"}:
            return -1  # Cannot identify a local pending prompt.
        return self.reply.message_id if self.reply else None

    @property
    def context_text(self) -> str | None:
        text = self.quote
        if not text and self.reply:
            text = self.reply.text or self.reply.caption
        return (text or "").strip() or None


def normalize_message(message: Message, username: str = "") -> IncomingMessage:
    forwarded = message.forward_origin is not None
    quote = message.quote.text if message.quote else None
    reply = message.reply_to_message
    thread = message.message_thread_id
    if message.external_reply is not None or (
        reply
        and (
            reply.chat.id != message.chat.id
            or (reply.message_thread_id is not None and reply.message_thread_id != thread)
        )
    ):
        return IncomingMessage("external", None, quote, forwarded)
    if not reply:
        if message.quote:
            return IncomingMessage("quote", None, quote, forwarded)
        return IncomingMessage("topic" if thread else "plain", None, None, forwarded)
    # Private topics can have different thread and creation message IDs.
    if (
        thread is not None
        and reply.forum_topic_created is not None
        and (reply.is_topic_message or message.is_topic_message or reply.message_id == thread)
        and not (message.quote and message.quote.is_manual)
    ):
        return IncomingMessage("topic_root", None, None, forwarded)
    sender = reply.from_user
    bot_id = getattr(message.bot, "id", None)
    if sender and (
        sender.id == bot_id
        if bot_id is not None
        else username
        and sender.username
        and normalize_bot_username(sender.username).casefold()
        == normalize_bot_username(username).casefold()
    ):
        return IncomingMessage("bot", reply, quote, forwarded)
    return IncomingMessage("other", reply, quote, forwarded)


def has_direct_text(message: Message) -> bool:
    return bool(
        message.text
        and not normalize_message(message).forwarded
        and not message.via_bot
        and not any(
            entity.type in {"blockquote", "expandable_blockquote", "code", "pre"}
            for entity in message.entities or ()
        )
    )


def explicit_reply_id(message: Message) -> int | None:
    return normalize_message(message).reply_id


def normalize_bot_username(username: str) -> str:
    return username.strip().lstrip("@")


def _entity_type(entity: Any) -> str:
    entity_type = getattr(entity, "type", "")
    return getattr(entity_type, "value", entity_type)


def _extract_entity_text(text: str, entity: Any) -> str:
    extract_from = getattr(entity, "extract_from", None)
    if callable(extract_from):
        return extract_from(text)
    offset = getattr(entity, "offset", 0)
    return text[offset : offset + getattr(entity, "length", 0)]


def _is_mentioned_by_entity(text: str, username: str, entities: Iterable[Any] | None) -> bool:
    if not entities:
        return False

    mention = f"@{username}".casefold()
    for entity in entities:
        entity_type = _entity_type(entity)
        if entity_type == "mention" and _extract_entity_text(text, entity).casefold() == mention:
            return True

        if entity_type == "text_mention":
            user = getattr(entity, "user", None)
            entity_username = normalize_bot_username(getattr(user, "username", "") or "")
            if entity_username.casefold() == username.casefold():
                return True

    return False


def is_addressed_to_bot(
    text: str,
    username: str,
    entities: Iterable[Any] | None = None,
) -> bool:
    if not text:
        return False
    username = normalize_bot_username(username)
    username_pattern = re.compile(rf"(?<![\w@])@{re.escape(username)}\b", re.IGNORECASE)
    return bool(
        username_pattern.search(text)
        or NAME_PATTERN.search(text)
        or _is_mentioned_by_entity(text, username, entities)
    )


def strip_bot_addressing(text: str, username: str, *, leading_only: bool = False) -> str:
    username = normalize_bot_username(username)
    cleaned = NAME_PATTERN.sub("", text, count=1)
    if cleaned == text:
        cleaned = re.sub(
            rf"{r'^\s*' if leading_only else r'(?<![\w@])'}@{re.escape(username)}\b",
            "",
            text,
            count=1,
            flags=re.IGNORECASE,
        )
    if cleaned == text:
        return text.strip()
    return cleaned.lstrip(" \t\r\n,.:;!?-").strip()
