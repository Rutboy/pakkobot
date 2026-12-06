import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from html import escape
from sqlite3 import Error as SQLiteError
from time import monotonic
from typing import cast
from uuid import uuid4

from aiogram import Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputRichMessage,
    Message,
)

from pakko.capabilities import visible_capabilities
from pakko.control import setting_available
from pakko.memory.long_term import LongTermMemory, MemoryMode
from pakko.memory.repository import Conversation
from pakko.telegram.actions import inline_button
from pakko.telegram.localization import settings_ui, task_ui, ui
from pakko.telegram.personal_memory import private_owner
from pakko.telegram.tasks import MENU_SECONDS, PendingTask, TaskControls, task_date

logger = logging.getLogger(__name__)
SECTIONS = ("answers", "search", "memory", "tasks", "appearance", "personal", "privacy")
DETAILS = {"auto": "autoselect", "brief": "brief", "detailed": "detailed"}
SEARCH = {"auto": "autoselect", "always": "always", "off": "off"}
MODES = {"off": "off", "explicit": "explicit", "automatic": "automatic_memory"}
LOCAL_OPTIONS = {
    "detail": ("answers", DETAILS),
    "search": ("search", SEARCH),
    "show_progress": ("appearance", {"0": "statuses_off", "1": "statuses_on"}),
    "streaming": ("appearance", {"0": "preview_off", "1": "preview_on"}),
    "rich": ("appearance", {"0": "rich_off", "1": "rich_on"}),
}


@dataclass(frozen=True, slots=True)
class SettingsPanel:
    user_id: int
    context_id: int
    expires: float
    section: str = "home"


def duration(seconds: int, lang: str) -> str:
    if seconds == 0:
        return settings_ui(lang, "no_history")
    if seconds % 3600 == 0:
        return settings_ui(lang, "hours", n=seconds // 3600)
    if seconds % 60 == 0:
        return settings_ui(lang, "minutes", n=seconds // 60)
    return settings_ui(lang, "seconds", n=seconds)


def register_settings(
    router: Router,
    tasks: TaskControls,
    can_manage: Callable[[Message, int | None], Awaitable[bool]],
    invalidate: Callable[[int], None],
) -> None:
    settings = tasks.settings
    repository = tasks.repository
    memory = LongTermMemory(settings, repository)
    panels: dict[str, SettingsPanel] = {}

    def enabled(name: str) -> bool:
        return setting_available(settings, name)

    async def render(
        message: Message,
        route: Conversation,
        owner: int | None,
        lang: str,
        token: str,
        section: str,
        *,
        edit: bool,
    ) -> None:
        def label(key: str) -> str:
            return settings_ui(lang, key)

        def button(
            title: str,
            action: str,
            *,
            selected: bool = False,
            style: str | None = None,
        ) -> InlineKeyboardButton:
            return inline_button(
                ("✓ " if selected else "") + title,
                f"prefs:{token}:{action}",
                style="success" if selected else style,
            )

        def options(field: str, current: str) -> list[InlineKeyboardButton]:
            return [
                button(label(key), f"set:{field}:{value}", selected=current == value)
                for value, key in LOCAL_OPTIONS[field][1].items()
            ]

        rows: list[list[InlineKeyboardButton]] = []
        ttl = route.effective_ttl(settings)
        available = visible_capabilities(settings, tasks.service, route, owner)
        search = label(SEARCH[route.search]) if enabled("search") else label("off")
        title = task_ui(lang, "heading") if section == "tasks" else label(section)
        lines: list[str] = []
        if section == "home":
            lines.extend(
                [
                    label("intro"),
                    label("current"),
                    f"{label('answers')} — {label(DETAILS[route.effective_detail])}",
                    f"{label('search')} — {search}",
                    f"{label('context')} — {duration(ttl, lang)}",
                ]
            )
            rows.extend(
                [
                    [
                        button(
                            task_ui(lang, "heading") if key == "tasks" else label(key),
                            f"nav:{key}",
                        )
                    ]
                    for key in SECTIONS
                ]
            )
        elif section == "answers":
            lines.append(label("answers_info"))
            choices = options("detail", route.detail)
            rows.extend([choices[:1], choices[1:]])
        elif section == "search":
            lines.extend([label("search_info"), f"{label('current')} — {search}"])
            if enabled("search"):
                rows.append(options("search", route.search))
            else:
                lines.append(label("unavailable"))
        elif section == "memory":
            lines.extend(
                [
                    f"{label('context')} — {duration(ttl, lang)}",
                    label("context_info"),
                ]
            )
            preset = [
                value for value in (600, 3600, 86400) if value <= settings.max_context_ttl_seconds
            ]
            default = settings.context_ttl_seconds
            if default not in preset:
                rows.append(
                    [
                        button(
                            settings_ui(lang, "default_ttl", duration=duration(default, lang)),
                            "set:ttl_seconds:default",
                            selected=route.ttl_seconds is None,
                        )
                    ]
                )
            rows.extend(
                [
                    [
                        button(
                            duration(value, lang), f"set:ttl_seconds:{value}", selected=ttl == value
                        )
                        for value in preset
                    ],
                    [button(label("no_history"), "set:ttl_seconds:0", selected=route.private)],
                ]
            )
            lines.extend([label("long_term"), label("long_term_info")])
            if owner and settings.enable_long_term_memory:
                state = await memory.state(owner)
                lines.append(f"{label('long_term')} — {label(MODES[state.mode])}")
                rows.extend(
                    [
                        [button(label(key), f"set:memory:{mode}", selected=mode == state.mode)]
                        for mode, key in MODES.items()
                    ]
                )
                rows.extend(
                    [
                        [inline_button(label("manage_memory"), "pm:page:all:0")],
                        [
                            inline_button(label("export_memory"), "pm:export"),
                            inline_button(label("clear_memory"), "pm:clear", style="danger"),
                        ],
                    ]
                )
            else:
                lines.append(label("unavailable" if owner else "personal_only"))
        elif section == "tasks":
            lines.append(label("task_info"))
            if owner is None:
                lines.append(label("personal_only"))
            elif not available["reminders"]:
                lines.append(task_ui(lang, "private_or_search" if route.private else "disabled"))
            else:
                jobs = await tasks.service.list_reminders(owner)
                active = [job for job in jobs if job.status in {"pending", "leased"}]
                for kind in ("reminder", "query", "monitor"):
                    count = sum(job.spec.kind == kind for job in active)
                    lines.append(f"{task_ui(lang, kind)} — {count}")
                if active:
                    job = min(active, key=lambda item: item.due)
                    lines.append(
                        f"{task_ui(lang, 'next')} — " + task_date(job.due, job.spec.timezone, lang)
                    )
                zone = route.effective_timezone or task_ui(lang, "no_timezone")
                lines.append(f"{task_ui(lang, 'timezone')} — {zone}")
                rows.extend(
                    [
                        [
                            inline_button(
                                ui(lang, "Создать задачу", "Create task"),
                                "task:new",
                                style="primary",
                            )
                        ],
                        [inline_button(task_ui(lang, "list"), "task:list:0")],
                    ]
                )
        elif section == "appearance":
            lines.append(label("appearance_info"))
            for name, key in (
                ("show_progress", "progress"),
                ("streaming", "preview"),
                ("rich", "rich"),
            ):
                on = bool(getattr(route, name)) and enabled(name)
                lines.append(f"{label(key)} — {label('on' if on else 'off')}")
                if enabled(name):
                    rows.append(options(name, str(int(on))))
                else:
                    lines.append(label("unavailable"))
        elif section == "personal":
            lines.append(label("personal_info"))
            if owner:
                lines.append(f"{label('language')} — {lang}")
                zone = route.user_timezone or task_ui(lang, "no_timezone")
                lines.append(f"{task_ui(lang, 'timezone')} — {zone}")
                rows.extend(
                    [
                        [
                            button(
                                "Русский",
                                "set:language:ru",
                                selected=(route.user_language or lang) == "ru",
                            ),
                            button(
                                "English",
                                "set:language:en",
                                selected=(route.user_language or lang) == "en",
                            ),
                        ],
                        [button(label("timezone_set"), "zone", style="primary")],
                        [
                            button(
                                label("local_ru"),
                                "set:local_language:ru",
                                selected=route.language == "ru",
                            ),
                            button(
                                label("local_en"),
                                "set:local_language:en",
                                selected=route.language == "en",
                            ),
                        ],
                    ]
                )
                if route.language or route.timezone:
                    override = ", ".join(filter(None, (route.language, route.timezone)))
                    lines.append(f"{label('override')} — {override}")
                if route.language:
                    rows.append([button(label("language_reset"), "reset:language")])
                if route.timezone:
                    rows.append([button(label("timezone_reset"), "reset:timezone")])
            else:
                lines.append(label("personal_only"))
        elif section == "privacy":
            lines.extend(
                [
                    settings_ui(
                        lang,
                        "privacy_info",
                        history=duration(settings.message_retention_seconds, lang),
                        summary=duration(settings.summary_retention_seconds, lang),
                    ),
                    f"{label('context')} — {duration(ttl, lang)}",
                ]
            )
            rows.append([button(label("clear"), "clear", style="danger")])
            if owner:
                rows.append([button(label("export"), "export")])
                if settings.enable_long_term_memory:
                    rows.extend(
                        [
                            [inline_button(label("manage_memory"), "pm:page:all:0")],
                            [
                                inline_button(label("export_memory"), "pm:export"),
                                inline_button(label("clear_memory"), "pm:clear", style="danger"),
                            ],
                        ]
                    )
        if section != "home":
            rows.append([button(label("back"), "nav:home")])
        keyboard = InlineKeyboardMarkup(inline_keyboard=[row for row in rows if row])
        body = "\n\n".join(lines)
        html = f"<b>{escape(title)}</b>\n\n{escape(body)}"
        if route.rich and settings.telegram_rich_messages and message.bot:
            rich = InputRichMessage(
                html=f"<h2>{escape(title)}</h2>"
                + "".join(f"<p>{escape(line)}</p>" for line in lines),
                skip_entity_detection=True,
            )
            try:
                if edit:
                    await message.bot.edit_message_text(
                        chat_id=message.chat.id,
                        message_id=message.message_id,
                        rich_message=rich,
                        reply_markup=keyboard,
                    )
                else:
                    await message.bot.send_rich_message(
                        chat_id=message.chat.id,
                        message_thread_id=message.message_thread_id,
                        rich_message=rich,
                        reply_markup=keyboard,
                    )
                return
            except TelegramBadRequest as exc:
                if "message is not modified" in exc.message.lower():
                    return
        if edit:
            try:
                await message.edit_text(html, parse_mode="HTML", reply_markup=keyboard)
            except TelegramBadRequest as exc:
                if "message is not modified" not in exc.message.lower():
                    raise
        else:
            await message.answer(html, parse_mode="HTML", reply_markup=keyboard)

    def new_panel(user_id: int, route: Conversation) -> str:
        now = monotonic()
        for token in [key for key, panel in panels.items() if panel.expires <= now]:
            panels.pop(token)
        if len(panels) >= 1024:
            panels.pop(next(iter(panels)))
        token = uuid4().hex[:16]
        panels[token] = SettingsPanel(user_id, route.context_id, now + MENU_SECONDS)
        return token

    @router.message(Command("settings"))
    async def open_menu(message: Message) -> None:
        user = message.from_user
        if not user or user.is_bot:
            return
        route = await tasks.conversation_for(message, user.id)
        lang = await tasks.language(route, user.language_code)
        if not await can_manage(message, user.id):
            await message.answer(settings_ui(lang, "admin"), parse_mode=None)
            return
        token = new_panel(user.id, route)
        await render(message, route, private_owner(message), lang, token, "home", edit=False)

    @router.callback_query(lambda query: bool(query.data and query.data.startswith("prefs:")))
    async def navigate(query: CallbackQuery) -> None:
        message = query.message
        if not isinstance(message, Message) or not tasks.callback_allowed(query):
            await query.answer()
            return
        user = query.from_user
        route = await tasks.conversation_for(message, user.id)
        lang = await tasks.language(route, user.language_code)
        _, _, data = (query.data or "").partition(":")
        if data == "open" and not user.is_bot and private_owner(message, user.id):
            token = new_panel(user.id, route)
            await query.answer()
            await render(message, route, user.id, lang, token, "home", edit=True)
            return
        token, _, action = data.partition(":")
        panel = panels.get(token)
        if not panel or panel.expires <= monotonic() or panel.context_id != route.context_id:
            await query.answer(task_ui(lang, "expired_action"), show_alert=True)
            return
        if panel.user_id != user.id or user.is_bot or not await can_manage(message, user.id):
            await query.answer(settings_ui(lang, "unavailable_action"), show_alert=True)
            return
        owner = private_owner(message, user.id)
        section = panel.section
        reply = None
        try:
            verb, _, args = action.partition(":")
            if verb == "nav" and args in ("home", *SECTIONS):
                section = args
            elif verb == "set":
                name, _, raw = args.partition(":")
                value: str | int | None = raw
                if (
                    name in LOCAL_OPTIONS
                    and enabled(name)
                    and raw in LOCAL_OPTIONS[name][1]
                    and section == LOCAL_OPTIONS[name][0]
                ):
                    if name in {"show_progress", "streaming", "rich"}:
                        value = int(raw)
                elif (
                    name == "ttl_seconds"
                    and section == "memory"
                    and raw in {"0", "600", "3600", "86400", "default"}
                ):
                    value = None if raw == "default" else int(raw)
                    if isinstance(value, int) and value > settings.max_context_ttl_seconds:
                        await query.answer(settings_ui(lang, "unavailable_action"), show_alert=True)
                        return
                elif name == "language" and section == "personal" and owner and raw in {"ru", "en"}:
                    await repository.set_user_preference(owner, name, raw)
                    name = ""
                elif (
                    name == "local_language"
                    and section == "personal"
                    and owner
                    and raw in {"ru", "en"}
                ):
                    name = "language"
                elif (
                    name == "memory"
                    and section == "memory"
                    and owner
                    and settings.enable_long_term_memory
                    and raw in MODES
                ):
                    await memory.set_mode(owner, cast(MemoryMode, raw))
                    name = ""
                else:
                    await query.answer(settings_ui(lang, "unavailable_action"), show_alert=True)
                    return
                if name and not await repository.set_conversation_preference(route, name, value):
                    await query.answer(task_ui(lang, "expired_action"), show_alert=True)
                    return
                reply = settings_ui(lang, "saved")
            elif (
                verb == "reset"
                and section == "personal"
                and owner
                and args in {"language", "timezone"}
            ):
                if not await repository.set_conversation_preference(route, args, None):
                    await query.answer(task_ui(lang, "expired_action"), show_alert=True)
                    return
                reply = settings_ui(lang, "saved")
            elif action == "zone" and owner and section == "personal":

                async def refresh() -> None:
                    current_panel = panels.get(token)
                    if not current_panel or current_panel != panel:
                        return
                    try:
                        current = await tasks.conversation_for(message, user.id)
                        await render(message, current, owner, lang, token, "personal", edit=True)
                    except (SQLiteError, TelegramAPIError) as exc:
                        logger.info("settings_display_failed error=%s", type(exc).__name__)

                await query.answer()
                await tasks.prompt(
                    message,
                    PendingTask.open(route, "personal_zone", on_saved=refresh),
                    lang,
                    "timezone_prompt",
                )
                return
            elif action == "clear" and section == "privacy":
                panels[token] = SettingsPanel(user.id, route.context_id, panel.expires, "clear")
                await query.answer()
                await tasks.screen(
                    message,
                    settings_ui(lang, "clear_confirm"),
                    [
                        [
                            inline_button(
                                settings_ui(lang, "confirm_clear"),
                                f"prefs:{token}:purge",
                                style="danger",
                            ),
                            inline_button(task_ui(lang, "discard"), f"prefs:{token}:nav:privacy"),
                        ]
                    ],
                    True,
                )
                return
            elif action == "purge" and section == "clear":
                panels.pop(token, None)
                cleared = await repository.clear_conversation(
                    route,
                    message_id=message.message_id,
                    dedup_seconds=settings.dedup_retention_seconds,
                )
                if not cleared:
                    await query.answer(task_ui(lang, "expired_action"), show_alert=True)
                    return
                invalidate(route.context_id)
                reply = settings_ui(lang, "cleared")
                section = "privacy"
            elif action == "export" and owner and section == "privacy":
                jobs = await tasks.service.list_reminders(owner, include_disabled=True)
                payload = {
                    "language": route.user_language,
                    "timezone": route.user_timezone,
                    "conversation": {
                        "language": route.language,
                        "timezone": route.timezone,
                        "detail": route.detail,
                        "search": route.search,
                        "ttl_seconds": route.ttl_seconds,
                        "show_progress": route.show_progress,
                        "previews": route.streaming,
                        "extended_formatting": route.rich,
                    },
                    "tasks": [
                        {
                            "type": job.spec.kind,
                            "title": job.spec.title,
                            "text": job.spec.content,
                            "timezone": job.spec.timezone,
                            "rule": job.spec.rule,
                            "local_start": job.spec.local_start.isoformat(),
                            "status": job.status,
                            "condition": job.spec.condition,
                        }
                        for job in jobs
                    ],
                }
                data_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode()
                await query.answer()
                await message.answer_document(BufferedInputFile(data_bytes, "pakko-settings.json"))
                return
            else:
                await query.answer(settings_ui(lang, "unavailable_action"), show_alert=True)
                return
            current = await tasks.conversation_for(message, user.id)
            if route.context_id != current.context_id:
                invalidate(route.context_id)
        except SQLiteError as exc:
            logger.warning("settings_write_failed error=%s", type(exc).__name__)
            await query.answer(settings_ui(lang, "write_error"), show_alert=True)
            return
        lang = await tasks.language(current, user.language_code)
        if reply is not None and verb != "purge":
            reply = settings_ui(lang, "saved")
        panels[token] = SettingsPanel(user.id, current.context_id, panel.expires, section)
        try:
            await query.answer(reply)
            await render(message, current, owner, lang, token, section, edit=True)
        except TelegramAPIError as exc:
            logger.info("settings_display_failed error=%s", type(exc).__name__)
