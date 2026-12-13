import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from sqlite3 import Error as SQLiteError
from time import monotonic
from typing import Any, cast
from uuid import uuid4

from aiogram import Router
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardMarkup,
    Message,
)

from pakko.analytics import ProductEvent
from pakko.control import (
    PENDING_OPERATION_SECONDS,
    SELECTIONS,
    PendingOperationManager,
    ResolveTarget,
    pending_decision,
)
from pakko.memory.long_term import LongTermMemory, MemoryMode, MemoryRecord, parse_claim, topics
from pakko.memory.repository import Conversation
from pakko.telegram.actions import inline_button
from pakko.telegram.delivery import control_reply
from pakko.telegram.localization import memory_ui, profile_language, settings_ui, task_ui, ui
from pakko.telegram.triggers import explicit_reply_id, has_direct_text, normalize_message
from pakko.tools.control import MemoryIntent


async def memory_reply(
    message: Message, text: str, *, context_text: str | None = None, **options: Any
) -> Message:
    # A working-memory receipt must not keep another copy of a deletable profile record.
    return await control_reply(
        message,
        text,
        history=("Управление долговременной памятью.", context_text or text),
        **options,
    )


logger = logging.getLogger(__name__)
MODES = {"off": "off", "explicit": "explicit", "automatic": "automatic_memory"}
LABELS = ("semantic", "episodic", "preference")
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

_MODE_TEXT: dict[str, MemoryMode] = {
    "off": "off",
    "выключена": "off",
    "выключить": "off",
    "только по просьбе": "explicit",
    "по моей просьбе": "explicit",
    "по запросу": "explicit",
    "on request": "explicit",
    "only on request": "explicit",
    "explicit": "explicit",
    "автоматически": "automatic",
    "автоматическое запоминание": "automatic",
    "automatic": "automatic",
    "automatically": "automatic",
}


@dataclass(frozen=True, slots=True)
class MemoryPending:
    owner: int
    expires: float
    intent: MemoryIntent
    version: int
    choices: tuple[MemoryRecord, ...] = ()
    generation: str | None = None
    prompt_id: int | None = None
    token: str = ""
    record: MemoryRecord | None = None


class MemoryControls:
    def __init__(self, store: LongTermMemory, pending: PendingOperationManager) -> None:
        self.store = store
        self.pending = pending

    @staticmethod
    def direct(text: str) -> MemoryIntent | None:
        if (match := REMEMBER.fullmatch(text)) and not re.search(
            r"[,;]\s*(?:и\s+)?(?:помоги|объясни|подскажи|and (?:help|explain))\b",
            text,
            re.I,
        ):
            return MemoryIntent(operation="memory_save", target="", value=match[1])
        if SHOW.fullmatch(text):
            return MemoryIntent(operation="memory_list", target="", value="")
        if EXCLUDE.fullmatch(text):
            return MemoryIntent(operation="memory_exclude", target="", value="")
        return None

    async def _wait(self, route: Conversation, pending: MemoryPending) -> MemoryPending:
        if pending.generation is None:
            pending = replace(
                pending, generation=await self.store.repository.pending_generation(route.context_id)
            )
        self.pending.put(route.context_id, pending)
        return pending

    def _attach_prompt(self, route: Conversation, state: MemoryPending, sent: Message) -> None:
        if self.pending.get(route.context_id, MemoryPending) is state and isinstance(sent, Message):
            self.pending.put(route.context_id, replace(state, prompt_id=sent.message_id))

    async def request_purge(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        owner: int,
        version: int,
    ) -> None:
        if route.private:
            await memory_reply(message, memory_ui(lang, "save_disabled"))
            return
        token = uuid4().hex[:16]
        intent = MemoryIntent(operation="memory_clear", target="", value="")
        state = await self._wait(
            route,
            MemoryPending(
                owner,
                monotonic() + PENDING_OPERATION_SECONDS,
                intent,
                version,
                token=token,
            ),
        )
        sent = await memory_reply(
            message,
            memory_ui(lang, "clear_question"),
            reply_markup=keyboard(
                [
                    (settings_ui(lang, "confirm_clear"), f"pm:purge:{token}"),
                    (task_ui(lang, "discard"), f"pm:discard:{token}"),
                ]
            ),
        )
        self._attach_prompt(route, state, sent)

    async def purge_button(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        owner: int,
        token: str,
        *,
        discard: bool,
    ) -> None:
        state = self.pending.get(route.context_id, MemoryPending)
        if (
            not state
            or state.owner != owner
            or state.token != token
            or state.prompt_id != message.message_id
            or state.expires <= monotonic()
            or not await self.store.repository.pending_is_current(route, state.generation)
            or self.pending.get(route.context_id, MemoryPending) is not state
        ):
            await memory_reply(message, task_ui(lang, "expired_action"), parse_mode=None)
            return
        if discard:
            self.pending.discard(route.context_id, MemoryPending)
            await memory_reply(message, task_ui(lang, "draft_discarded"), parse_mode=None)
        else:
            await self._purge(message, route, lang, state)

    async def _purge(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        state: MemoryPending,
    ) -> None:
        self.pending.discard(route.context_id, MemoryPending)
        try:
            deleted = await self.store.delete(
                state.owner,
                version=state.version,
                context_id=route.context_id,
                generation=state.generation,
            )
        except SQLiteError:
            if self.pending.get(route.context_id) is None:
                await self._wait(route, state)
            raise
        await memory_reply(message, memory_ui(lang, "cleared" if deleted else "changed"))

    async def continue_text(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        text: str,
    ) -> bool:
        owner = private_owner(message)
        state = self.pending.get(route.context_id, MemoryPending)
        if not state or owner is None or owner != state.owner or route.private:
            return False
        if state.expires <= monotonic() or not await self.store.repository.pending_is_current(
            route,
            state.generation,
        ):
            if self.pending.get(route.context_id, MemoryPending) is state:
                self.pending.discard(route.context_id, MemoryPending)
            return False
        if self.pending.get(route.context_id, MemoryPending) is not state:
            return False
        key = text.casefold().strip().rstrip(".!")
        decision = pending_decision(
            text,
            action="memory"
            if state.intent.operation == "memory_mode"
            else "delete"
            if state.record is not None
            else None,
        )
        reply_id = explicit_reply_id(message)
        stale_reply = reply_id is not None and reply_id != state.prompt_id
        if decision == "cancel":
            if stale_reply:
                await memory_reply(message, task_ui(lang, "expired_action"), parse_mode=None)
                return True
            self.pending.discard(route.context_id, MemoryPending)
            await memory_reply(message, task_ui(lang, "draft_discarded"), parse_mode=None)
            return True
        if state.choices:
            index = SELECTIONS.get(key, -1)
            if re.fullmatch(r"[1-9]", key):
                index = int(key) - 1
            if not 0 <= index < len(state.choices):
                return False
            if stale_reply:
                await memory_reply(message, task_ui(lang, "expired_action"), parse_mode=None)
                return True
            self.pending.discard(route.context_id, MemoryPending)
            await self._select_record(message, route, lang, state, state.choices[index])
            return True
        if state.intent.operation == "memory_mode" and not state.intent.value:
            mode = _MODE_TEXT.get(key)
            if mode is None:
                return False
            if stale_reply:
                await memory_reply(message, task_ui(lang, "expired_action"), parse_mode=None)
                return True
            self.pending.discard(route.context_id, MemoryPending)
            await self.apply(message, route, lang, state.intent.model_copy(update={"value": mode}))
            return True
        if decision != "confirm":
            return False
        if stale_reply:
            await memory_reply(message, task_ui(lang, "expired_action"), parse_mode=None)
            return True
        if state.record is not None:
            self.pending.discard(route.context_id, MemoryPending)
            await self._change_record(
                message, route, lang, state.intent, state.record, generation=state.generation
            )
            return True
        if state.intent.operation == "memory_clear":
            await self._purge(message, route, lang, state)
            return True
        self.pending.discard(route.context_id, MemoryPending)
        try:
            mode = cast(
                MemoryMode,
                state.intent.value if state.intent.operation == "memory_mode" else "explicit",
            )
            saved = await self.store.set_mode(
                owner,
                mode,
                version=state.version,
                context_id=route.context_id,
                generation=state.generation,
            )
        except SQLiteError:
            if self.pending.get(route.context_id) is None:
                await self._wait(route, state)
            raise
        if not saved:
            await memory_reply(message, memory_ui(lang, "changed"))
            return True
        await memory_reply(message, self._mode_label(lang, mode), parse_mode=None)
        await self.store.repository.product_event(self.store.settings, ProductEvent.MEMORY_ENABLED)
        if state.intent.operation == "memory_save":
            await self.apply(message, route, lang, state.intent)
        return True

    async def apply(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        intent: MemoryIntent,
        *,
        resolve_target: ResolveTarget | None = None,
    ) -> None:
        owner = private_owner(message)
        if owner is None or route.private:
            await memory_reply(
                message,
                memory_ui(lang, "save_disabled") if route.private else task_ui(lang, "private"),
            )
            return
        if not self.store.settings.enable_long_term_memory:
            await memory_reply(message, settings_ui(lang, "unavailable"))
            return
        state = await self.store.state(owner)
        pending = MemoryPending(
            owner, monotonic() + PENDING_OPERATION_SECONDS, intent, state.version
        )
        if intent.operation == "memory_status":
            await memory_reply(message, self._mode_label(lang, state.mode), parse_mode=None)
        elif intent.operation == "memory_mode":
            mode = _MODE_TEXT.get(intent.value.strip().casefold())
            if mode == "off" or mode == state.mode:
                changed = await self.store.set_mode(owner, mode, context_id=route.context_id)
                await memory_reply(
                    message, self._mode_label(lang, mode) if changed else memory_ui(lang, "changed")
                )
            else:
                active = await self._wait(
                    route, replace(pending, intent=intent.model_copy(update={"value": mode or ""}))
                )
                if mode:
                    self._attach_prompt(route, active, await self._consent(message, lang, mode))
                else:
                    sent = await memory_reply(
                        message,
                        ui(
                            lang,
                            "Как включить память — только по просьбе или автоматически?",
                            "Which mode should I use, only on request or automatic?",
                        ),
                    )
                    self._attach_prompt(route, active, sent)
        elif intent.operation == "memory_save":
            try:
                parse_claim(intent.value, self.store.settings.max_memory_record_chars)
                if state.mode == "off":
                    active = await self._wait(route, pending)
                    self._attach_prompt(
                        route, active, await self._consent(message, lang, "explicit")
                    )
                    return
                record = await self.store.remember(owner, intent.value, context_id=route.context_id)
            except ValueError:
                await memory_reply(message, memory_ui(lang, "invalid"), parse_mode=None)
            else:
                await memory_reply(
                    message,
                    memory_ui(lang, "saved", content=record.content),
                    context_text=ui(
                        lang, "Запись сохранена в памяти.", "A memory record was saved."
                    ),
                    parse_mode=None,
                )
        elif intent.operation == "memory_clear":
            await self.request_purge(message, route, lang, owner, state.version)
        elif intent.operation == "memory_export":
            await message.answer_document(
                BufferedInputFile(await self.store.export(owner), filename="pakko-memory.json")
            )
            await self.store.repository.product_event(self.store.settings, ProductEvent.EXPORT)
        elif intent.operation == "memory_exclude":
            await self.store.exclude_conversation(owner, route.context_id)
            await memory_reply(message, memory_ui(lang, "excluded"))
        else:
            records = await self.store.list_records(owner)
            matches = self._find(records, intent.target) if intent.target else records
            if not matches and intent.target and resolve_target is not None:
                pool = records[:9]
                resolved = await resolve_target(
                    intent.target,
                    [
                        {"id": row.id, "subject": row.subject, "label": row.content[:100]}
                        for row in pool
                    ],
                )
                matches = [row for row in pool if row.id == resolved]
            if intent.operation == "memory_list":
                selected = matches[:10]
                text = "\n".join(f"• {item.content}" for item in selected)
                await memory_reply(
                    message,
                    text or memory_ui(lang, "none"),
                    context_text=ui(lang, "Показаны записи памяти.", "Memory records were shown.")
                    if text
                    else None,
                    parse_mode=None,
                )
            elif not records:
                await memory_reply(message, memory_ui(lang, "none"))
            elif not intent.target or len(matches) != 1:
                choices = tuple((matches or records)[:9])
                active = await self._wait(route, replace(pending, choices=choices))
                lines = [ui(lang, "Какую запись выбрать?", "Which record should I use?")]
                lines.extend(f"{i}. {item.content}" for i, item in enumerate(choices, 1))
                sent = await memory_reply(
                    message, "\n".join(lines)[:3900], context_text=lines[0], parse_mode=None
                )
                self._attach_prompt(route, active, sent)
            else:
                await self._select_record(message, route, lang, pending, matches[0])

    @staticmethod
    def _mode_label(lang: str, mode: MemoryMode) -> str:
        return f"{settings_ui(lang, 'long_term')} — {settings_ui(lang, MODES[mode])}."

    async def _consent(self, message: Message, lang: str, mode: MemoryMode) -> Message:
        question = ui(lang, "Подтверждаете включение?", "Confirm enabling this mode?")
        return await memory_reply(
            message,
            f"{self._mode_label(lang, mode)}\n{settings_ui(lang, 'long_term_info')}\n{question}",
            parse_mode=None,
        )

    @staticmethod
    def _find(records: list[MemoryRecord], target: str) -> list[MemoryRecord]:
        key = target.strip().casefold()
        words = topics(key)
        subject = "profession" if words & {"професси", "profession"} else key
        return [
            r
            for r in records
            if r.subject == subject
            or key in r.content.casefold()
            or (words and words <= topics(r.content))
        ]

    async def _select_record(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        state: MemoryPending,
        record: MemoryRecord,
    ) -> None:
        if state.intent.operation == "memory_delete":
            active = await self._wait(route, replace(state, choices=(), record=record))
            question = ui(lang, "Удалить эту запись из памяти?", "Delete this memory record?")
            sent = await memory_reply(
                message, f"{question}\n{record.content}", context_text=question, parse_mode=None
            )
            self._attach_prompt(route, active, sent)
        else:
            await self._change_record(
                message, route, lang, state.intent, record, generation=state.generation
            )

    async def _change_record(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        intent: MemoryIntent,
        record: MemoryRecord,
        *,
        generation: str | None = None,
    ) -> None:
        owner = private_owner(message)
        if owner is None or record.user_id != owner:
            return
        if intent.operation == "memory_delete":
            deleted = await self.store.delete(
                owner,
                record.id,
                revision=record.revision,
                context_id=route.context_id,
                generation=generation,
            )
            await memory_reply(
                message, memory_ui(lang, "record_deleted" if deleted else "record_changed")
            )
        elif intent.operation == "memory_edit":
            try:
                updated = await self.store.remember(
                    owner,
                    intent.value,
                    record_id=record.id,
                    revision=record.revision,
                    context_id=route.context_id,
                    generation=generation,
                )
            except ValueError:
                await memory_reply(message, memory_ui(lang, "record_changed"))
            else:
                await memory_reply(
                    message,
                    memory_ui(lang, "saved", content=updated.content),
                    context_text=ui(lang, "Запись обновлена.", "The memory record was updated."),
                    parse_mode=None,
                )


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
            [
                inline_button(
                    label,
                    data,
                    style="success"
                    if label.startswith("✓ ")
                    else (
                        "danger"
                        if data.startswith(("pm:clear", "pm:purge:", "pm:delete:"))
                        else None
                    ),
                )
                for label, data in row
            ]
            for row in rows
        ]
    )


def _action(record: MemoryRecord, action: str) -> str:
    return f"pm:{action}:{record.id}:{record.revision}"


def register_personal_memory(
    router: Router,
    controls: MemoryControls,
    conversation_for: Callable[[Message, int | None], Awaitable[Conversation]],
    callback_allowed: Callable[[CallbackQuery], bool],
) -> None:
    store = controls.store

    async def language(message: Message, owner: int | None, profile: str | None = None) -> str:
        route = await conversation_for(message, owner)
        if profile is None and message.from_user:
            profile = message.from_user.language_code
        return route.ui_language or profile_language(profile, store.settings.default_ui_language)

    async def require_private(message: Message) -> int | None:
        owner = private_owner(message)
        if owner is None:
            await memory_reply(message, task_ui(await language(message, owner), "private"))
        elif not store.settings.enable_long_term_memory:
            await memory_reply(message, settings_ui(await language(message, owner), "unavailable"))
            return None
        return owner

    async def panel(
        message: Message,
        owner: int,
        page: int = 0,
        category: str = "all",
        *,
        lang: str | None = None,
    ) -> None:
        lang = lang or await language(message, owner)
        state = await store.state(owner)
        all_records = await store.list_records(owner)
        records = [record for record in all_records if category in {"all", record.category}]
        last_page = max(0, (len(records) - 1) // PAGE_SIZE)
        page = min(page, last_page)
        rows = [
            [
                (("✓ " if mode == state.mode else "") + settings_ui(lang, label), f"pm:mode:{mode}")
                for mode, label in MODES.items()
            ],
            [
                (memory_ui(lang, "all"), "pm:page:all:0"),
                *[(memory_ui(lang, key), f"pm:page:{key}:0") for key in LABELS],
            ],
        ]
        lines = [
            f"{settings_ui(lang, 'long_term')} — {settings_ui(lang, MODES[state.mode])}.",
            memory_ui(lang, "records", n=len(all_records)),
            settings_ui(lang, "long_term_info"),
        ]
        for record in records[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]:
            label = f"{memory_ui(lang, 'pending')} · " if record.status == "pending" else ""
            rows.append([(label + record.content[:45], _action(record, "view"))])
        nav = []
        if page > 0:
            nav.append(("‹", f"pm:page:{category}:{page - 1}"))
        if page < last_page:
            nav.append(("›", f"pm:page:{category}:{page + 1}"))
        if nav:
            rows.append(nav)
            lines.append(memory_ui(lang, "page", current=page + 1, total=last_page + 1))
        rows.append(
            [
                (settings_ui(lang, "export_memory"), "pm:export"),
                (settings_ui(lang, "clear_memory"), "pm:clear"),
            ]
        )
        await memory_reply(message, "\n".join(lines), parse_mode=None, reply_markup=keyboard(*rows))

    async def save(message: Message, owner: int, content: str, *, key: str | None = None) -> None:
        lang = await language(message, owner)
        try:
            route = await conversation_for(message, owner)
            if route.private:
                await memory_reply(message, memory_ui(lang, "save_disabled"))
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
            await memory_reply(
                message,
                memory_ui(lang, "saved", content=record.content),
                context_text=ui(lang, "Запись сохранена в памяти.", "A memory record was saved."),
                parse_mode=None,
            )
        except ValueError as exc:
            await message.answer(
                memory_ui(lang, "invalid") if lang == "en" else str(exc),
                parse_mode=None,
            )
        except SQLiteError as exc:
            logger.warning("memory_write_failed error=%s", type(exc).__name__)
            await memory_reply(message, memory_ui(lang, "save_failed"))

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
            and DISREGARD.fullmatch(message.text.strip())
        )
    )
    async def disregard(message: Message) -> None:
        owner = await require_private(message)
        if owner is None:
            return
        lang = await language(message, owner)
        reply = normalize_message(message).reply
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
            await memory_reply(message, memory_ui(lang, "none"))
        else:
            await memory_reply(
                message,
                f"{memory_ui(lang, 'record_delete')}\n{matched_record.content}",
                context_text=memory_ui(lang, "record_delete"),
                parse_mode=None,
                reply_markup=keyboard(
                    [(task_ui(lang, "delete"), _action(matched_record, "delete"))]
                ),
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
        lang = await language(message, owner, query.from_user.language_code)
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
                await panel(message, owner, lang=lang)
            elif (
                action == "page"
                and len(args) == 2
                and args[0] in {"all", *LABELS}
                and re.fullmatch(r"\d{1,3}", args[1])
            ):
                await panel(message, owner, int(args[1]), args[0], lang=lang)
            elif action == "export" and not args:
                data = await store.export(owner)
                await message.answer_document(BufferedInputFile(data, filename="pakko-memory.json"))
                await store.repository.product_event(store.settings, ProductEvent.EXPORT)
            elif action == "clear" and not args:
                state = await store.state(owner)
                await controls.request_purge(
                    message,
                    await conversation_for(message, owner),
                    lang,
                    owner,
                    state.version,
                )
            elif action in {"purge", "discard"} and len(args) == 1:
                await controls.purge_button(
                    message,
                    await conversation_for(message, owner),
                    lang,
                    owner,
                    args[0],
                    discard=action == "discard",
                )
            elif (
                len(args) == 2
                and re.fullmatch(r"[a-f0-9]{32}", args[0])
                and re.fullmatch(r"\d{1,9}", args[1])
            ):
                record_id, revision = args[0], int(args[1])
                if action == "delete":
                    deleted = await store.delete(owner, record_id, revision=revision)
                    await memory_reply(
                        message, memory_ui(lang, "record_deleted" if deleted else "record_changed")
                    )
                elif action == "confirm":
                    route = await conversation_for(message, owner)
                    confirmed = not route.private and await store.confirm(
                        owner, record_id, revision, context_id=route.context_id
                    )
                    await memory_reply(
                        message,
                        memory_ui(lang, "record_confirmed" if confirmed else "record_unconfirmed"),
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
                        await memory_reply(message, memory_ui(lang, "record_changed"))
                    elif action == "edit":
                        await memory_reply(
                            message,
                            f"{memory_ui(lang, 'record_fix')}\n"
                            f"/memory edit {record.id}:{record.revision} {record.content}",
                            parse_mode=None,
                        )
                    else:
                        buttons = [
                            (memory_ui(lang, "record_edit"), _action(record, "edit")),
                            (task_ui(lang, "delete"), _action(record, "delete")),
                        ]
                        if record.status == "pending":
                            buttons.insert(
                                0, (memory_ui(lang, "confirm"), _action(record, "confirm"))
                            )
                        await message.answer(
                            record.content, parse_mode=None, reply_markup=keyboard(buttons)
                        )
        except SQLiteError as exc:
            logger.warning("memory_callback_failed error=%s", type(exc).__name__)
            await memory_reply(message, memory_ui(lang, "failure"))
