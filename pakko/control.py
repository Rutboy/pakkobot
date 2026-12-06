import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import monotonic
from typing import Literal, Protocol, overload
from zoneinfo import ZoneInfoNotFoundError

from pakko.config import Settings
from pakko.memory.repository import Conversation, SQLiteMemoryRepository
from pakko.timezones import parse_timezone
from pakko.tools.control import PreferenceIntent, SettingsIntent

DEFAULTS: dict[str, str | int | None] = {
    "timezone": None,
    "language": None,
    "detail": "auto",
    "search": "auto",
    "ttl_seconds": None,
    "show_progress": 1,
    "streaming": 1,
    "rich": 0,
}
USER_PREFERENCES = ("timezone", "language", "detail", "address")
type ResolveTarget = Callable[[str, list[dict[str, str]]], Awaitable[str | None]]
PENDING_OPERATION_SECONDS = 1800
CONFIRM_TEXT = {"да", "подтверждаю", "давай", "yes", "confirm", "go ahead"}
CANCEL_TEXT = {"отмена", "отмени", "нет", "нет, не надо", "не надо", "cancel", "no", "don't"}
SELECTIONS = {
    "первое": 0,
    "первая": 0,
    "first": 0,
    "второе": 1,
    "вторая": 1,
    "second": 1,
    "третье": 2,
    "третья": 2,
    "third": 2,
}


class PendingState(Protocol):
    @property
    def owner(self) -> int: ...

    @property
    def expires(self) -> float: ...

    @property
    def generation(self) -> str | None: ...


class PendingOperationManager:
    """Keep one current operation per logical conversation."""

    def __init__(self) -> None:
        self._states: dict[int, PendingState] = {}

    @overload
    def get(self, context_id: int) -> PendingState | None: ...

    @overload
    def get[T: PendingState](self, context_id: int, kind: type[T]) -> T | None: ...

    def get(self, context_id: int, kind: type[PendingState] | None = None) -> PendingState | None:
        state = self._states.get(context_id)
        if state is not None and state.expires <= monotonic():
            del self._states[context_id]
            return None
        return state if kind is None or isinstance(state, kind) else None

    def put(self, context_id: int, state: PendingState) -> None:
        if len(self._states) >= 1024 and context_id not in self._states:
            now = monotonic()
            self._states = {key: item for key, item in self._states.items() if item.expires > now}
            if len(self._states) >= 1024:
                del self._states[next(iter(self._states))]
        self._states[context_id] = state

    def discard(self, context_id: int, kind: type[PendingState] | None = None) -> None:
        state = self.get(context_id)
        if state is not None and (kind is None or isinstance(state, kind)):
            del self._states[context_id]


def pending_decision(
    text: str, *, action: Literal["create", "update", "delete", "memory"] | None = None
) -> Literal["confirm", "cancel"] | None:
    normalized = text.casefold().strip().rstrip(".!")
    if normalized in CONFIRM_TEXT or (action == "create" and normalized == "создавай"):
        return "confirm"
    if action == "update" and normalized in {"подтверждаю перенос", "confirm the reschedule"}:
        return "confirm"
    if normalized in CANCEL_TEXT:
        return "cancel"
    parts = re.split(r"\s*[,!.]\s*", normalized)
    cancel = CANCEL_TEXT | {"передумал", "передумала", "вообще не надо", "forget it"}
    if len(parts) > 1 and all(part in cancel for part in parts):
        return "cancel"
    action_words = {
        "create": {"запускай", "создай", "создавай", "create it"},
        "update": {"сохрани изменения", "save changes"},
        "delete": {"отменяй", "удаляй", "cancel it", "delete it"},
        "memory": {"включи", "enable it"},
    }.get(action or "", set())
    if (
        len(parts) == 2
        and parts[0] in CONFIRM_TEXT
        and parts[1] in (CONFIRM_TEXT | action_words | {"confirm it", "do it"})
    ):
        return "confirm"
    return None


@dataclass(frozen=True, slots=True)
class ActionResult:
    status: Literal[
        "success",
        "needs_input",
        "needs_confirmation",
        "not_found",
        "ambiguous",
        "disabled",
        "forbidden",
        "conflict",
        "limit_exceeded",
        "temporary_error",
        "unsupported",
    ]
    fields: tuple[tuple[str, str | int | None], ...] = ()


def setting_available(settings: Settings, field: str) -> bool:
    return {
        "search": settings.enable_web_search,
        "streaming": settings.telegram_streaming_mode == "safe",
        "rich": settings.telegram_rich_messages,
    }.get(field, True)


class PreferenceService:
    def __init__(self, settings: Settings, repository: SQLiteMemoryRepository) -> None:
        self.settings = settings
        self.repository = repository

    async def apply(
        self,
        route: Conversation,
        owner: int | None,
        intent: PreferenceIntent | SettingsIntent,
        *,
        permitted: bool,
        confirmed: bool = False,
        generation: str | None = None,
    ) -> ActionResult:
        personal = intent.scope == "user"
        if not permitted or (personal and owner is None):
            return ActionResult("forbidden")
        if isinstance(intent, SettingsIntent):
            names = USER_PREFERENCES if personal else tuple(DEFAULTS)
            if intent.preference != "all":
                names = tuple(name for name in names if name == intent.preference)
            if not names:
                return ActionResult("unsupported")
            if intent.operation == "reset_settings":
                if intent.preference == "all" and not confirmed:
                    return ActionResult("needs_confirmation")
                if personal and owner is not None:
                    saved = await self.repository.set_user_preferences(
                        owner,
                        dict.fromkeys(names),
                        context_id=route.context_id,
                        generation=generation,
                    )
                else:
                    saved = await self.repository.set_conversation_preferences(
                        route,
                        {name: DEFAULTS[name] for name in names},
                        generation=generation,
                    )
                return ActionResult("success" if saved else "conflict")
            return ActionResult(
                "success", tuple((name, self._get(route, name, personal)) for name in names)
            )
        name = intent.operation.removeprefix("set_")
        raw = intent.value.strip()
        if not raw:
            return ActionResult("needs_input", ((name, None),))
        if personal and name not in USER_PREFERENCES:
            return ActionResult("unsupported")
        if not personal and name == "address":
            return ActionResult("unsupported")
        if not setting_available(self.settings, name) and raw != "off":
            return ActionResult("disabled")
        try:
            name, value = self._normalize(name, raw)
        except (ValueError, ZoneInfoNotFoundError):
            return ActionResult("needs_input", ((name, None),))
        if personal and owner is not None:
            assert isinstance(value, str)
            if not await self.repository.set_user_preference(
                owner,
                name,
                value,
                context_id=route.context_id,
                generation=generation,
            ):
                return ActionResult("conflict")
        elif not await self.repository.set_conversation_preference(
            route,
            name,
            value,
            generation=generation,
        ):
            return ActionResult("conflict")
        return ActionResult("success", ((name, value),))

    def _get(self, route: Conversation, name: str, personal: bool) -> str | int | None:
        if personal:
            value: str | None = getattr(route, f"user_{name}")
            return value
        if name == "ttl_seconds":
            return route.effective_ttl(self.settings)
        if not setting_available(self.settings, name):
            return "off"
        if name == "timezone":
            return route.effective_timezone
        if name == "language":
            return route.ui_language or self.settings.default_ui_language
        if name == "detail":
            return route.effective_detail
        local_value: str | int | None = getattr(route, name)
        return local_value

    def _normalize(self, name: str, raw: str) -> tuple[str, str | int | None]:
        if name == "timezone":
            return name, parse_timezone(raw)
        if name == "ttl_seconds":
            if raw == "default":
                return name, None
            if (
                raw.isascii()
                and raw.isdecimal()
                and int(raw) <= self.settings.max_context_ttl_seconds
            ):
                return name, int(raw)
        if name in {"private", "show_progress", "streaming", "rich"} and raw in {"on", "off"}:
            if name == "private":
                return "ttl_seconds", 0 if raw == "on" else None
            return name, int(raw == "on")
        values = {
            "language": {"ru", "en"},
            "detail": {"auto", "brief", "detailed"},
            "address": {"formal", "informal"},
            "search": {"auto", "always", "off"},
        }
        if raw in values.get(name, ()):
            return name, raw
        raise ValueError("Invalid setting value")
