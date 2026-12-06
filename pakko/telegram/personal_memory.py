import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from sqlite3 import Error as SQLiteError
from typing import cast

from aiogram import Router
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from pakko.analytics import ProductEvent
from pakko.memory.long_term import LongTermMemory, MemoryMode, MemoryRecord, parse_claim, topics
from pakko.memory.repository import Conversation
from pakko.telegram.triggers import has_direct_text

logger = logging.getLogger(__name__)
MODES = {"off": "Выключена", "explicit": "Только вручную", "automatic": "С предложениями"}
LABELS = {"semantic": "Факты", "episodic": "События", "preference": "Настройки"}
REMEMBER = re.compile(r"(?:запомни(?:,?\s+что)?|учитывай,?\s+что|remember(?: that)?)\s+(.+)", re.I)
FORGET = re.compile(r"(?:забудь(?:,?\s+что)?|forget(?: that)?)\s+(.+)", re.I)
SHOW = re.compile(
    r"что ты (?:обо мне помнишь|помнишь о мо[её]м проекте)\??|what do you remember about me\??",
    re.I,
)
EXCLUDE = re.compile(
    r"не запоминай этот разговор[.!]?|do not remember this conversation[.!]?", re.I
)
DISREGARD = re.compile(r"больше не учитывай эту информацию[.!]?", re.I)
PAGE_SIZE = 5


def private_owner(message: Message, user_id: int | None = None) -> int | None:
    sender = message.from_user
    owner = (
        user_id if user_id is not None else (sender.id if sender and not sender.is_bot else None)
    )
    if message.chat.type == "private" and owner == message.chat.id and owner and owner > 0:
        return owner
    return None


def keyboard(*rows: list[tuple[str, str]]) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=label, callback_data=data) for label, data in row]
            for row in rows
        ]
    )


def _action(record: MemoryRecord, action: str) -> str:
    return f"pm:{action}:{record.id}:{record.revision}"


def register_personal_memory(
    router: Router,
    store: LongTermMemory,
    conversation_for: Callable[[Message, int | None], Awaitable[Conversation]],
    callback_allowed: Callable[[CallbackQuery], bool],
) -> None:
    async def require_private(message: Message) -> int | None:
        owner = private_owner(message)
        if owner is None:
            await message.answer("Откройте личный чат с Пакко, чтобы управлять памятью.")
        elif not store.settings.enable_long_term_memory:
            await message.answer("Долговременная память отключена на этой установке.")
            return None
        return owner

    async def panel(message: Message, owner: int, page: int = 0, category: str = "all") -> None:
        state = await store.state(owner)
        all_records = await store.list_records(owner)
        records = [record for record in all_records if category in {"all", record.category}]
        last_page = max(0, (len(records) - 1) // PAGE_SIZE)
        page = min(page, last_page)
        rows = [
            [(label, f"pm:mode:{mode}") for mode, label in MODES.items()],
            [
                ("Все", "pm:page:all:0"),
                *[(label, f"pm:page:{key}:0") for key, label in LABELS.items()],
            ],
        ]
        lines = [
            f"Долговременная память — {MODES[state.mode].lower()}. Записей: {len(all_records)}.",
            "Режим с предложениями проверяет допустимые новые утверждения. "
            "Записи ждут подтверждения.",
        ]
        for record in records[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]:
            label = "На подтверждение · " if record.status == "pending" else ""
            rows.append([(label + record.content[:45], _action(record, "view"))])
        nav = []
        if page > 0:
            nav.append(("‹", f"pm:page:{category}:{page - 1}"))
        if page < last_page:
            nav.append(("›", f"pm:page:{category}:{page + 1}"))
        if nav:
            rows.append(nav)
            lines.append(f"Страница {page + 1} из {last_page + 1}.")
        rows.append([("Экспорт JSON", "pm:export"), ("Очистить память", "pm:clear")])
        await message.answer("\n".join(lines), parse_mode=None, reply_markup=keyboard(*rows))

    async def save(message: Message, owner: int, content: str, *, key: str | None = None) -> None:
        try:
            route = await conversation_for(message, owner)
            if route.private:
                await message.answer("В приватном диалоге сохранение памяти отключено.")
                return
            if key is not None:
                record_id, sep, revision = key.partition(":")
                if (
                    not sep
                    or not re.fullmatch(r"[a-f0-9]{32}", record_id)
                    or not re.fullmatch(r"\d{1,9}", revision)
                ):
                    raise ValueError("Откройте запись в /memory и нажмите «Исправить».")
                record = await store.remember(
                    owner,
                    content,
                    record_id=record_id,
                    revision=int(revision),
                    context_id=route.context_id,
                    message_id=message.message_id,
                )
            else:
                record = await store.remember(
                    owner, content, context_id=route.context_id, message_id=message.message_id
                )
            await message.answer(f"Сохранено — {record.content}", parse_mode=None)
        except ValueError as exc:
            await message.answer(str(exc), parse_mode=None)
        except SQLiteError as exc:
            logger.warning("memory_write_failed error=%s", type(exc).__name__)
            await message.answer("Не удалось сохранить запись. Попробуйте ещё раз.")

    @router.message(Command("memory"))
    async def menu(message: Message, command: CommandObject) -> None:
        owner = await require_private(message)
        if owner is None:
            return
        args = (command.args or "").split(maxsplit=2)
        if len(args) == 3 and args[0] == "edit" and has_direct_text(message):
            await save(message, owner, args[2], key=args[1])
        else:
            await panel(message, owner)

    @router.message(Command("remember"))
    async def remember(message: Message, command: CommandObject) -> None:
        owner = await require_private(message)
        if owner is not None and has_direct_text(message):
            await save(message, owner, command.args or "")

    @router.message(
        lambda message: bool(
            store.settings.enable_long_term_memory
            and message.chat.type == "private"
            and has_direct_text(message)
            and message.text
            and any(
                pattern.fullmatch(message.text.strip())
                for pattern in (REMEMBER, FORGET, SHOW, EXCLUDE, DISREGARD)
            )
        )
    )
    async def natural(message: Message) -> None:
        owner = await require_private(message)
        if owner is None:
            return
        content = (message.text or "").strip()
        if match := REMEMBER.fullmatch(content):
            await save(message, owner, match[1])
        elif match := FORGET.fullmatch(content):
            records = await store.list_records(owner)
            try:
                claim = parse_claim(match[1], store.settings.max_memory_record_chars)
            except ValueError:
                words = topics(match[1])
                matches = [
                    record for record in records if words and words <= topics(record.content)
                ]
            else:
                matches = [
                    record
                    for record in records
                    if record.subject == claim.subject
                    and topics(claim.content) <= topics(record.content)
                ]
            if len(matches) == 1:
                record = matches[0]
                await message.answer(
                    f"Удалить запись?\n{record.content}",
                    parse_mode=None,
                    reply_markup=keyboard(
                        [
                            ("Удалить", _action(record, "delete")),
                            ("Открыть память", "pm:page:all:0"),
                        ]
                    ),
                )
            elif matches:
                await message.answer("Найдено несколько совпадений. Выберите запись в /memory.")
            else:
                await message.answer("Подходящая запись не найдена. Проверьте /memory.")
        elif DISREGARD.fullmatch(content):
            reply = message.reply_to_message
            records = await store.list_records(owner)
            matched_record = next(
                (
                    item
                    for item in records
                    if reply
                    and reply.from_user
                    and reply.from_user.is_bot
                    and reply.text == item.content
                ),
                None,
            )
            if matched_record is None:
                await message.answer("Откройте /memory и выберите нужную запись.")
            else:
                await message.answer(
                    f"Удалить запись?\n{matched_record.content}",
                    parse_mode=None,
                    reply_markup=keyboard([("Удалить", _action(matched_record, "delete"))]),
                )
        elif EXCLUDE.fullmatch(content):
            route = await conversation_for(message, owner)
            if not route.private:
                await store.exclude_conversation(owner, route.context_id)
            await message.answer("Автоматическое извлечение из текущего диалога отключено.")
        else:
            await panel(
                message, owner, category="semantic" if "проекте" in content.casefold() else "all"
            )

    @router.callback_query(lambda query: bool(query.data and query.data.startswith("pm:")))
    async def callback(query: CallbackQuery) -> None:
        message = query.message
        if (
            not callback_allowed(query)
            or not isinstance(message, Message)
            or query.from_user.is_bot
            or private_owner(message, query.from_user.id) is None
            or not store.settings.enable_long_term_memory
        ):
            await query.answer()
            return
        owner = query.from_user.id
        parts = (query.data or "").split(":")
        action, *args = parts[1:]
        await query.answer()
        try:
            if action == "mode" and len(args) == 1 and args[0] in MODES:
                await store.set_mode(owner, cast(MemoryMode, args[0]))
                if args[0] != "off":
                    await store.repository.product_event(
                        store.settings, ProductEvent.MEMORY_ENABLED
                    )
                await panel(message, owner)
            elif (
                action == "page"
                and len(args) == 2
                and args[0] in {"all", *LABELS}
                and re.fullmatch(r"\d{1,3}", args[1])
            ):
                await panel(message, owner, int(args[1]), args[0])
            elif action == "export" and not args:
                records = await store.list_records(owner)
                state = await store.state(owner)
                payload = {"mode": state.mode, "records": [asdict(record) for record in records]}
                data = json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode()
                await message.answer_document(BufferedInputFile(data, filename="pakko-memory.json"))
                await store.repository.product_event(store.settings, ProductEvent.EXPORT)
            elif action == "clear" and not args:
                state = await store.state(owner)
                await message.answer(
                    "Удалить все записи долговременной памяти?",
                    reply_markup=keyboard(
                        [
                            ("Да, удалить всё", f"pm:purge:{state.version}"),
                            ("Назад", "pm:page:all:0"),
                        ]
                    ),
                )
            elif action == "purge" and len(args) == 1 and re.fullmatch(r"\d{1,16}", args[0]):
                deleted = await store.delete(owner, version=int(args[0]))
                await message.answer(
                    "Память очищена." if deleted else "Память изменилась. Откройте /memory."
                )
            elif (
                len(args) == 2
                and re.fullmatch(r"[a-f0-9]{32}", args[0])
                and re.fullmatch(r"\d{1,9}", args[1])
            ):
                record_id, revision = args[0], int(args[1])
                if action == "delete":
                    deleted = await store.delete(owner, record_id, revision=revision)
                    await message.answer(
                        "Запись удалена." if deleted else "Запись изменилась или недоступна."
                    )
                elif action == "confirm":
                    route = await conversation_for(message, owner)
                    confirmed = not route.private and await store.confirm(
                        owner, record_id, revision, context_id=route.context_id
                    )
                    await message.answer(
                        "Запись подтверждена." if confirmed else "Запись нельзя подтвердить."
                    )
                elif action in {"view", "edit"}:
                    records = await store.list_records(owner)
                    record = next(
                        (
                            item
                            for item in records
                            if item.id == record_id and item.revision == revision
                        ),
                        None,
                    )
                    if record is None:
                        await message.answer("Запись изменилась или недоступна.")
                    elif action == "edit":
                        await message.answer(
                            f"Отправьте исправленное утверждение той же категории.\n"
                            f"/memory edit {record.id}:{record.revision} {record.content}",
                            parse_mode=None,
                        )
                    else:
                        buttons = [
                            ("Исправить", _action(record, "edit")),
                            ("Удалить", _action(record, "delete")),
                        ]
                        if record.status == "pending":
                            buttons.insert(0, ("Подтвердить", _action(record, "confirm")))
                        await message.answer(
                            record.content, parse_mode=None, reply_markup=keyboard(buttons)
                        )
        except SQLiteError as exc:
            logger.warning("memory_callback_failed error=%s", type(exc).__name__)
            await message.answer("Не удалось выполнить действие. Попробуйте открыть /memory.")
