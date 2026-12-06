import re
from collections.abc import Iterable
from typing import Any

from aiogram.types import Message

NAME_PATTERN = re.compile(r"^\s*(pakko|пакко)(?!\w)", re.IGNORECASE)


def has_direct_text(message: Message) -> bool:
    return bool(
        message.text
        and not message.forward_origin
        and not message.via_bot
        and not any(
            entity.type in {"blockquote", "expandable_blockquote", "code", "pre"}
            for entity in message.entities or ()
        )
    )


def explicit_reply_id(message: Message) -> int | None:
    if message.external_reply is not None:
        return -1  # An external reply cannot refer to this dialog's pending prompt.
    reply = message.reply_to_message
    if reply is None or (
        message.message_thread_id is not None
        and reply.is_topic_message
        and reply.forum_topic_created is not None
        and not (message.quote and message.quote.is_manual)
    ):
        return None
    return reply.message_id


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
