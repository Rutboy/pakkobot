import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from sqlite3 import Error as SQLiteError
from time import monotonic
from typing import Literal, Self
from uuid import uuid4
from zoneinfo import ZoneInfoNotFoundError

from aiogram import Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    CallbackQuery,
    ForceReply,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from pakko.control import (
    PENDING_OPERATION_SECONDS,
    SELECTIONS,
    PendingOperationManager,
    ResolveTarget,
    pending_decision,
)
from pakko.llm.client import ModelResponseError
from pakko.memory.long_term import topics
from pakko.memory.repository import Conversation, SQLiteMemoryRepository
from pakko.request import RequestLimitError, SpendLimitError
from pakko.scheduling import OPEN_STATUSES, Reminder, ReminderService, ReminderSpec, TaskError
from pakko.search.decision import (
    TRANSFORM,
    SearchPolicy,
    contains_private_data,
    plan_request,
    unquoted_request,
)
from pakko.telegram.actions import inline_button
from pakko.telegram.delivery import control_reply
from pakko.telegram.localization import profile_language, settings_ui, task_ui, ui
from pakko.telegram.personal_memory import private_owner
from pakko.telegram.reminders import KEY, RELATIVE, parse_local_time, parse_natural, parse_spec
from pakko.telegram.triggers import explicit_reply_id, has_direct_text
from pakko.timezones import parse_timezone as normalize_timezone
from pakko.timezones import resolve_timezone
from pakko.tools.control import PendingInput, ScheduleInput
from pakko.tools.exact import localize_wall_time
from pakko.tools.scheduling import TaskIntent

logger = logging.getLogger(__name__)
_LIST_TASKS = re.compile(
    r"(?:покажи (?:все )?мои (?:задачи|напоминания)|какие у меня (?:задачи|напоминания)|"
    r"(?:show(?: me)?|list) (?:all )?my (?:tasks|reminders))[?.!]?",
    re.I,
)
MENU_SECONDS = 900
PAGE_SIZE = 4
REVISE_TEXT = re.compile(
    r"^(?:давай по |лучше |вместо |нет,\s*(?:лучше|давай)|добавь ещё |"
    r"make it |instead |actually |add .*too)",
    re.I,
)
ONE_OFF = re.compile(r"один раз|разов\w*|однократно|\bone[- ]time\b|\bonce only\b", re.I)
_DRAFT_DATES = {"сегодня": "today", "today": "today", "завтра": "tomorrow", "tomorrow": "tomorrow"}
_DRAFT_RULES = {
    "по будням": "weekdays",
    "будни": "weekdays",
    "weekdays": "weekdays",
    "каждый день": "daily",
    "ежедневно": "daily",
    "daily": "daily",
    "every day": "daily",
}
_STATED_SCHEDULE = re.compile(
    r"\b(" + "|".join(map(re.escape, _DRAFT_RULES)) + r")\s+(?:в|at)\s+"
    r"(\d{1,2}:\d{2}(?:\s+(?:утра|вечера|am|pm))?|\d{1,2}\s+(?:утра|вечера|am|pm))"
    r"[.!]?$",
    re.I,
)


def draft_parameter(text: str, intent: TaskIntent | None) -> str | None:
    if intent is None:
        return None
    value = text.strip().rstrip(".!")
    if intent.missing == "time":
        return parse_local_time(value)
    if intent.missing == "date":
        return _DRAFT_DATES.get(value.casefold())
    if intent.missing == "schedule":
        return _DRAFT_RULES.get(value.casefold())
    parts = {
        "content": r"(?:про|об?|напомни про|about|to)\s+(.+)",
        "condition": r"(?:когда|если|when|if)\s+(.+)",
    }
    if pattern := parts.get(intent.missing):
        matched = re.fullmatch(pattern, value, re.I)
        if matched and len(matched[1]) <= 600:
            return matched[1]
    return None


def parse_timezone(value: str) -> str:
    try:
        return normalize_timezone(value)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise TaskError("timezone_invalid") from exc


def local_date(value: str, today: date) -> date:
    if value in {"today", "tomorrow"}:
        return today + timedelta(days=value == "tomorrow")
    if re.fullmatch(r"\d{2}-\d{2}", value):
        month, day = map(int, value.split("-"))
        for year in range(today.year, today.year + 2):
            try:
                candidate = date(year, month, day)
            except ValueError:
                continue
            if candidate >= today:
                return candidate
        raise TaskError("future_date")
    return date.fromisoformat(value)


def build_spec(
    intent: TaskIntent,
    zone: str,
    now: datetime,
    language: str,
    previous: ReminderSpec | None,
) -> ReminderSpec:
    local_now = now.astimezone(resolve_timezone(zone))
    rule = (previous.rule if previous else "once") if intent.rule == "keep" else intent.rule
    content = intent.content.strip() or (previous.content if previous else "")
    kind = previous.kind if previous else intent.kind
    title = intent.title.strip() or (previous.title if previous else content[:100])
    condition = intent.condition.strip() or (previous.condition if previous else "")
    use_web = (previous.use_web if previous else False) or intent.web_required
    interval = intent.interval_minutes
    if interval is None and previous and rule == previous.rule == "interval":
        interval = previous.interval_minutes
    if not content:
        raise TaskError("missing_content")
    if kind == "monitor" and not condition:
        raise TaskError("missing_condition")
    if kind != "reminder" and rule == "once":
        raise TaskError("missing_schedule")
    weekdays = previous.weekdays if previous and previous.rule == rule else (0, 1, 2, 3, 4)
    delay = intent.relative_minutes or (
        interval if rule == "interval" and not intent.time else None
    )
    if delay is not None:
        local = (now + timedelta(minutes=delay)).astimezone(resolve_timezone(zone))
        return ReminderSpec(
            content,
            local.replace(tzinfo=None, microsecond=0),
            zone,
            rule,
            weekdays if rule == "weekdays" else (),
            1 if local.fold else 0,
            kind,
            title,
            condition,
            language,
            use_web,
            interval,
        )
    if not intent.time and not previous:
        raise TaskError("missing_time")
    if not intent.date and not previous and rule in {"once", "monthly"}:
        raise TaskError("missing_date")
    try:
        clock = (
            time.fromisoformat(intent.time)
            if intent.time
            else (previous.local_start.time() if previous else time())
        )
        if clock.tzinfo is not None:
            raise ValueError
        day = (
            local_date(intent.date, local_now.date())
            if intent.date
            else (
                previous.local_start.date()
                if previous and previous.rule == rule == "once"
                else local_now.date()
            )
        )
        if rule == "weekly" and not intent.date:
            weekday = intent.weekday
            if weekday is None:
                if previous is None:
                    raise TaskError("missing_date")
                weekday = previous.local_start.weekday()
            day += timedelta(days=(weekday - day.weekday()) % 7)
        if rule == "monthly" and not intent.date and previous:
            anchor = previous.local_start.day
            for offset in range(63):
                candidate = day + timedelta(days=offset)
                if candidate.day == anchor and datetime.combine(candidate, clock) > (
                    local_now.replace(tzinfo=None)
                ):
                    day = candidate
                    break
        start = datetime.combine(day, clock)
        if not intent.date and start <= local_now.replace(tzinfo=None):
            start += timedelta(days=7 if rule == "weekly" else 1)
        if rule == "weekdays":
            while start.weekday() not in weekdays:
                start += timedelta(days=1)
    except TaskError:
        raise
    except (OverflowError, ValueError) as exc:
        raise TaskError("invalid_spec") from exc
    return ReminderSpec(
        content,
        start,
        zone,
        rule,
        weekdays if rule == "weekdays" else (),
        kind=kind,
        title=title,
        condition=condition,
        language=language,
        use_web=use_web,
        interval_minutes=interval,
    )


def revision_intent(spec: ReminderSpec) -> TaskIntent:
    return TaskIntent(
        operation="update_reminder",
        kind=spec.kind,
        title="",
        content="",
        condition="",
        target="",
        timezone="",
        rule="keep",
        date="",
        time="",
        weekday=None,
        relative_minutes=None,
        interval_minutes=None,
        missing="",
        web_required=spec.use_web,
    )


def task_date(value: datetime, zone: str, language: str) -> str:
    local = value.astimezone(resolve_timezone(zone))
    return local.strftime("%Y-%m-%d, %H:%M" if language == "en" else "%d.%m.%Y, %H:%M")


def pause_until(intent: TaskIntent, job: Reminder, now: datetime) -> datetime | None:
    if not intent.date and intent.weekday is None and not intent.time:
        return None
    zone = resolve_timezone(job.spec.timezone)
    local_now = now.astimezone(zone)
    try:
        day = local_date(intent.date, local_now.date()) if intent.date else local_now.date()
        if intent.weekday is not None and not intent.date:
            day += timedelta(days=(intent.weekday - day.weekday()) % 7 or 7)
        clock = time.fromisoformat(intent.time) if intent.time else time()
        if clock.tzinfo is not None:
            raise ValueError
        return localize_wall_time(datetime.combine(day, clock), zone).astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise TaskError("invalid_spec") from exc


def schedule_label(spec: ReminderSpec, language: str) -> str:
    if spec.rule == "interval":
        return (
            f"{task_ui(language, 'interval_rule', minutes=spec.interval_minutes)} · {spec.timezone}"
        )
    rule = task_ui(language, spec.rule)
    if spec.rule == "weekdays" and spec.weekdays == (0, 1, 2, 3, 4):
        rule = ui(language, "по будням", "Monday to Friday")
    elif spec.rule in {"weekly", "weekdays"}:
        days = ui(language, "пн вт ср чт пт сб вс", "Mon Tue Wed Thu Fri Sat Sun").split()
        selected = (spec.local_start.weekday(),) if spec.rule == "weekly" else spec.weekdays
        rule += f" ({', '.join(days[day] for day in selected)})"
    if spec.rule == "monthly":
        rule += f" ({spec.local_start.day})"
    return f"{rule} · {spec.local_start:%H:%M} · {spec.timezone}"


@dataclass(frozen=True, slots=True)
class PendingTask:
    context: int
    expires: float
    mode: str
    owner: int
    intent: TaskIntent | None = None
    spec: ReminderSpec | None = None
    job: Reminder | None = None
    original: str = ""
    token: str = ""
    prompt_id: int | None = None
    on_saved: Callable[[], Awaitable[None]] | None = None
    choices: tuple[Reminder, ...] = ()
    generation: str | None = None

    @classmethod
    def open(
        cls,
        route: Conversation,
        mode: str,
        *,
        intent: TaskIntent | None = None,
        spec: ReminderSpec | None = None,
        job: Reminder | None = None,
        original: str = "",
        token: str = "",
        on_saved: Callable[[], Awaitable[None]] | None = None,
        choices: tuple[Reminder, ...] = (),
    ) -> Self:
        return cls(
            route.context_id,
            monotonic() + PENDING_OPERATION_SECONDS,
            mode,
            route.telegram_chat_id,
            intent,
            spec,
            job,
            original,
            token or uuid4().hex[:16],
            on_saved=on_saved,
            choices=choices,
        )


class TaskControls:
    def __init__(
        self,
        repository: SQLiteMemoryRepository,
        service: ReminderService,
        pending: PendingOperationManager,
        conversation_for: Callable[[Message, int | None], Awaitable[Conversation]],
        callback_allowed: Callable[[CallbackQuery], bool],
    ) -> None:
        self.repository = repository
        self.service = service
        self.settings = service.settings
        self.pending = pending
        self.conversation_for = conversation_for
        self.callback_allowed = callback_allowed

    async def remember(
        self,
        state: PendingTask,
        *,
        expected: PendingTask | None = None,
    ) -> PendingTask:
        if expected is not None:
            self.require_pending(expected)
            state = replace(state, generation=expected.generation)
        elif state.generation is None:
            state = replace(
                state, generation=await self.repository.pending_generation(state.context)
            )
        self.pending.put(state.context, state)
        return state

    def require_pending(self, expected: PendingTask) -> None:
        current = self.pending.get(expected.context, PendingTask)
        if current is None or current.expires <= monotonic() or current.token != expected.token:
            raise TaskError("expired_action")

    def claim_pending(self, expected: PendingTask) -> None:
        self.require_pending(expected)
        self.pending.discard(expected.context, PendingTask)

    def current(self, route: Conversation) -> PendingTask | None:
        pending = self.pending.get(route.context_id, PendingTask)
        return pending if pending and pending.expires > monotonic() else None

    async def prompt(
        self,
        message: Message,
        state: PendingTask,
        lang: str,
        label: str,
        *,
        expected: PendingTask | None = None,
    ) -> None:
        state = await self.remember(state, expected=expected)
        sent = await control_reply(
            message,
            task_ui(lang, label),
            parse_mode=None,
            reply_markup=ForceReply() if message.chat.type != "private" else None,
        )
        if self.pending.get(state.context, PendingTask) is state and isinstance(sent, Message):
            self.pending.put(state.context, replace(state, prompt_id=sent.message_id))

    async def language(self, route: Conversation, profile: str | None) -> str:
        return route.ui_language or profile_language(profile, self.settings.default_ui_language)

    async def timezone_for(self, route: Conversation) -> str | None:
        return route.effective_timezone

    def register(self, router: Router) -> None:
        router.message.register(self.command, Command("tasks", "reminders"))
        router.callback_query.register(
            self.callback,
            lambda query: bool(query.data and query.data.startswith(("task:", "rem:"))),
        )

    async def command(self, message: Message, command: CommandObject) -> None:
        owner = private_owner(message)
        route = await self.conversation_for(message, owner)
        lang = await self.language(
            route, message.from_user.language_code if message.from_user else None
        )
        if not has_direct_text(message) or owner is None:
            await control_reply(message, task_ui(lang, "private"), parse_mode=None)
            return
        try:
            self.require(route, owner)
            self.pending.discard(route.context_id, PendingTask)
            action, _, args = (command.args or "").partition(" ")
            if command.command == "reminders" and action in {"add", "edit"}:
                zone = await self.timezone_for(route)
                if zone is None:
                    if action == "add":
                        await self.prompt(
                            message,
                            PendingTask.open(route, "exact_zone", original=args),
                            lang,
                            "timezone_prompt",
                        )
                        return
                    raise TaskError("timezone_invalid")
                now = datetime.now(UTC)
                if action == "edit":
                    key, _, content = args.partition(" ")
                    if not (match := KEY.fullmatch(key)):
                        raise TaskError("changed")
                    job = await self.service.update_reminder(
                        owner,
                        match[1],
                        int(match[2]),
                        parse_spec(content, zone),
                        now,
                        context_id=route.context_id,
                    )
                else:
                    spec = replace(parse_spec(args, zone), language=lang)
                    job = await self.service.create_reminder(
                        owner,
                        spec,
                        now,
                        context_id=route.context_id,
                        message_id=message.message_id,
                    )
                if job is None:
                    raise TaskError("changed")
                await self.saved(message, job, lang)
                return
            page = int(args) if action == "page" and re.fullmatch(r"\d{1,2}", args) else 0
            await self.panel(message, owner, lang, page=page, edit=False)
        except (ValueError, SQLiteError) as exc:
            await self.error(message, lang, exc)

    def require(self, route: Conversation, owner: int) -> None:
        if not self.service.allowed(owner):
            raise TaskError("disabled")
        if route.private:
            raise TaskError("private_or_search")

    async def error(self, message: Message, lang: str, exc: Exception) -> None:
        if isinstance(exc, TaskError):
            code = str(exc)
        elif isinstance(exc, SpendLimitError):
            code = "budget"
        elif isinstance(exc, ValueError):
            code = "invalid_spec"
        else:
            code = "failure"
            logger.warning("task_operation_failed error=%s", type(exc).__name__)
        await control_reply(message, task_ui(lang, code), parse_mode=None)

    async def saved(self, message: Message, job: Reminder, lang: str) -> None:
        label = "reminder_saved" if job.spec.kind == "reminder" else "saved"
        when = task_date(job.due, job.spec.timezone, lang)
        receipt = task_ui(lang, label)
        subject = job.spec.title or job.spec.content
        if (
            private_owner(message) == job.user_id
            and (message.message_thread_id or 0) == job.thread_id
            and not contains_private_data([subject])
        ):
            receipt += "\n" + (subject if len(subject) <= 320 else subject[:319] + "…")
        await control_reply(
            message,
            f"{receipt}\n{task_ui(lang, 'next')} — {when} · {job.spec.timezone}",
            parse_mode=None,
        )

    async def create_reminder(
        self,
        message: Message,
        route: Conversation,
        owner: int,
        spec: ReminderSpec,
        now: datetime,
        lang: str,
        *,
        expected: PendingTask | None = None,
    ) -> None:
        if expected is not None:
            self.claim_pending(expected)
        try:
            saved = await self.service.create_reminder(
                owner,
                spec,
                now,
                context_id=route.context_id,
                context_generation=expected.generation if expected else None,
                creation_key=expected.token if expected else None,
            )
        except SQLiteError:
            if expected and self.pending.get(route.context_id) is None:
                await self.remember(expected)
            raise
        await self.saved(message, saved, lang)

    async def handle_text(
        self,
        message: Message,
        text: str,
        route: Conversation,
        lang: str,
    ) -> bool:
        owner = private_owner(message)
        state = self.current(route) if owner else None
        if state and not await self.repository.pending_is_current(route, state.generation):
            if self.pending.get(route.context_id, PendingTask) is state:
                self.pending.discard(route.context_id, PendingTask)
            state = None
        if state and self.current(route) is not state:
            state = None
        decision = text.strip().casefold().rstrip(".! ")
        reply_id = explicit_reply_id(message)
        pending_reply = None
        if state:
            action: Literal["update", "create"] = "update" if state.job else "create"
            pending_reply = pending_decision(
                text, action="delete" if state.mode == "delete" else action
            )
        stale_reply = state is not None and reply_id is not None and reply_id != state.prompt_id
        if state and pending_reply == "cancel":
            if stale_reply:
                await control_reply(message, task_ui(lang, "expired_action"), parse_mode=None)
                return True
            self.pending.discard(route.context_id, PendingTask)
            await control_reply(message, task_ui(lang, "draft_discarded"), parse_mode=None)
            return True
        if state and state.mode in {"confirm", "delete"} and owner is not None:
            if pending_reply == "confirm":
                try:
                    if stale_reply:
                        raise TaskError("expired_action")
                    self.require(route, owner)
                    await self.confirm(message, route, state, owner, lang, datetime.now(UTC))
                except (ValueError, SQLiteError) as exc:
                    await self.error(message, lang, exc)
                return True
            if not (state.spec and (parse_local_time(text) or REVISE_TEXT.match(text))):
                state = None
        if state and state.mode == "choose" and state.intent and owner is not None:
            ordinal = SELECTIONS.get(decision, -1)
            if re.fullmatch(r"[1-9]", decision):
                ordinal = int(decision) - 1
            selected: Reminder | None
            if 0 <= ordinal < len(state.choices):
                selected = state.choices[ordinal]
            else:
                named = [
                    job
                    for job in state.choices
                    if decision and decision in (job.spec.title or job.spec.content).casefold()
                ]
                selected = named[0] if len(named) == 1 else None
            if selected is not None:
                if stale_reply:
                    await control_reply(message, task_ui(lang, "expired_action"), parse_mode=None)
                    return True
                try:
                    await self.apply_intent(
                        message,
                        route,
                        lang,
                        state.intent,
                        datetime.now(UTC),
                        state.original,
                        state=replace(state, job=selected),
                    )
                except (ValueError, SQLiteError) as exc:
                    await self.error(message, lang, exc)
                return True
            state = None
        instruction = unquoted_request(text)
        if state and state.mode in {"zone", "exact_zone", "natural_zone", "personal_zone"}:
            # A Reply selects a prompt, not the meaning of the user's message.
            try:
                parse_timezone(instruction)
            except TaskError:
                # The text may start another exact task. Otherwise it falls
                # through to the shared interpreter with the draft still live.
                state = None
        if state and state.mode in {"edit", "draft_edit", "clarify"}:
            if (
                not parse_local_time(text)
                and not draft_parameter(text, state.intent)
                and not REVISE_TEXT.match(text)
            ):
                state = None
        if TRANSFORM.match(instruction) or re.match(
            r"^(?:перескажи|проанализируй (?:эту фразу|текст)|analy[sz]e this (?:text|sentence))\b",
            instruction,
            re.I,
        ):
            return False
        if text.lstrip().startswith(('"', "«", "“", "'", "‘", ">", "`")):
            return False
        now = datetime.now(UTC)
        zone = await self.timezone_for(route)
        try:
            if _LIST_TASKS.fullmatch(instruction):
                if owner is None:
                    raise TaskError("private")
                self.require(route, owner)
                await self.panel(message, owner, lang, page=0, edit=False)
                return True
            if state is not None and stale_reply:
                await control_reply(message, task_ui(lang, "expired_action"), parse_mode=None)
                return True
            if state and state.mode == "personal_zone" and owner is not None:
                value = parse_timezone(text)
                self.claim_pending(state)
                try:
                    changed = await self.repository.set_user_preference(
                        owner,
                        "timezone",
                        value,
                        context_id=route.context_id,
                        generation=state.generation,
                    )
                except SQLiteError:
                    if self.pending.get(route.context_id) is None:
                        await self.remember(state)
                    raise
                if not changed:
                    raise TaskError("expired_action")
                await control_reply(
                    message, task_ui(lang, "timezone_set", zone=value), parse_mode=None
                )
                if state.on_saved is not None:
                    await state.on_saved()
                return True
            if state and state.mode in {"zone", "exact_zone"} and owner is not None:
                self.require(route, owner)
                value = parse_timezone(text)
                if state.intent:
                    await self.propose(
                        message,
                        route,
                        owner,
                        lang,
                        state.intent,
                        now,
                        value,
                        job=state.job,
                        original=state.original,
                        draft=state.spec,
                        expected=state,
                    )
                else:
                    spec = replace(parse_spec(state.original, value), language=lang)
                    await self.create_reminder(
                        message, route, owner, spec, now, lang, expected=state
                    )
                return True
            if owner is not None and not state:
                # The exact fast path has no provider cost and still passes the same write checks.
                try:
                    spec = parse_natural(text, now, zone or "UTC")
                except ValueError:
                    pass
                else:
                    self.require(route, owner)
                    if zone is None and not RELATIVE.fullmatch(text):
                        await self.prompt(
                            message,
                            PendingTask.open(route, "natural_zone", original=text),
                            lang,
                            "timezone_prompt",
                        )
                    else:
                        await self.create_reminder(
                            message,
                            route,
                            owner,
                            replace(spec, language=lang),
                            now,
                            lang,
                        )
                    return True
            if state and state.mode == "natural_zone" and owner is not None:
                self.require(route, owner)
                value = parse_timezone(text)
                spec = replace(parse_natural(state.original, now, value), language=lang)
                await self.create_reminder(message, route, owner, spec, now, lang, expected=state)
                return True

            if state and owner is not None and (clock := parse_local_time(text)):
                if state.intent is not None:
                    intent = state.intent.model_copy(update={"time": clock, "missing": ""})
                elif state.spec is not None or state.job is not None:
                    previous = state.spec or (state.job.spec if state.job else None)
                    assert previous is not None
                    intent = revision_intent(previous).model_copy(update={"time": clock})
                else:
                    intent = None
                if intent is not None:
                    await self.apply_intent(message, route, lang, intent, now, text, state=state)
                    return True

            if state and state.intent and (parameter_value := draft_parameter(text, state.intent)):
                field = "rule" if state.intent.missing == "schedule" else state.intent.missing
                intent = state.intent.model_copy(update={field: parameter_value, "missing": ""})
                await self.apply_intent(message, route, lang, intent, now, text, state=state)
                return True
            return False
        except (ValueError, SQLiteError, RequestLimitError, ModelResponseError) as exc:
            await self.error(message, lang, exc)
            return True

    async def continue_intent(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        state: PendingTask,
        detail: PendingInput,
    ) -> bool:
        self.require_pending(state)
        value = detail.value
        field = detail.field
        if (
            isinstance(value, str)
            and field == "timezone"
            and state.mode
            in {
                "zone",
                "exact_zone",
                "natural_zone",
                "personal_zone",
            }
        ):
            return await self.handle_text(message, parse_timezone(value), route, lang)
        if isinstance(value, str) and field == "choice" and state.mode == "choose":
            selected = next(
                (str(i) for i, job in enumerate(state.choices, 1) if value == job.id), value
            )
            if selected in {str(i) for i in range(1, len(state.choices) + 1)}:
                return await self.handle_text(message, selected, route, lang)
            return False

        previous = state.spec or (state.job.spec if state.job else None)
        intent = state.intent or (revision_intent(previous) if previous else None)
        if intent is None:
            return False
        editable = state.mode in {"confirm", "edit", "draft_edit"} and previous is not None
        if not (
            (
                editable
                and field
                in {"time", "timezone", "date", "schedule", "weekday", "content", "condition"}
            )
            or (state.mode == "clarify" and field == intent.missing)
            or (state.mode == "zone" and field == "time" and isinstance(value, ScheduleInput))
        ):
            return False

        changes: dict[str, object] = {"missing": ""}
        if field == "time":
            clock = parse_local_time(value.time if isinstance(value, ScheduleInput) else value)
            if clock is None:
                changes.update(time="", missing="time")
            else:
                changes.update(time=clock, relative_minutes=None)
                if isinstance(value, ScheduleInput):
                    # propose() validates the zone and re-prompts with the new clock
                    # still in the draft when only the timezone is invalid.
                    changes["timezone"] = value.timezone
        elif not isinstance(value, str) or not value:
            return False
        elif field == "schedule":
            changes.update(rule=value, date="", relative_minutes=None)
        elif field == "weekday":
            if value not in {"0", "1", "2", "3", "4", "5", "6"}:
                return False
            changes.update(rule="weekly", weekday=int(value), date="", relative_minutes=None)
        else:
            changes[field] = value
            if field == "date":
                changes["relative_minutes"] = None
        revised = TaskIntent.model_validate({**intent.model_dump(), **changes}, strict=True)
        await self.apply_intent(
            message, route, lang, revised, datetime.now(UTC), state.original, state=state
        )
        return True

    async def apply_intent(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        intent: TaskIntent,
        now: datetime,
        source: str,
        *,
        state: PendingTask | None = None,
        resolve_target: ResolveTarget | None = None,
    ) -> None:
        owner = private_owner(message)
        if owner is None:
            raise TaskError("private")
        self.require(route, owner)
        if intent.operation == "list_reminders":
            await self.panel(message, owner, lang, page=0, edit=False)
            return
        job = state.job if state else None
        if (
            intent.operation
            in {
                "update_reminder",
                "cancel_reminder",
                "pause_reminder",
                "resume_reminder",
            }
            and not job
            and not (state and state.spec)
        ):
            target = intent.target.strip().casefold()
            words = topics(target)
            jobs = [
                item
                for item in await self.service.list_reminders(owner)
                if item.status in OPEN_STATUSES
            ]
            matches = [
                item
                for item in jobs
                if target
                and (
                    target in f"{item.spec.title}\n{item.spec.content}".casefold()
                    or (words and words <= topics(f"{item.spec.title} {item.spec.content}"))
                )
            ]
            if not jobs:
                await self.panel(message, owner, lang, page=0, edit=False)
                return
            if not matches and target and resolve_target is not None:
                # Show only a bounded set of owned records to the selector.
                pool = jobs[:9]
                resolved = await resolve_target(
                    target,
                    [
                        {
                            "id": item.id,
                            "label": item.spec.title or item.spec.content[:100],
                            "topic": item.spec.content[:120],
                            "kind": item.spec.kind,
                            "rule": item.spec.rule,
                            "time": item.spec.local_start.strftime("%H:%M"),
                        }
                        for item in pool
                    ],
                )
                matches = [item for item in pool if item.id == resolved]
            if len(matches) != 1:
                options = tuple((matches or jobs)[:9])
                active = await self.remember(
                    PendingTask.open(
                        route,
                        "choose",
                        intent=intent,
                        original=source,
                        choices=options,
                    )
                )
                lines = [ui(lang, "Какую задачу выбрать?", "Which task should I use?")]
                for index, option in enumerate(options, 1):
                    name = option.spec.title or option.spec.content[:100]
                    due = task_date(option.due, option.spec.timezone, lang)
                    lines.append(f"{index}. {name} · {due}")
                sent = await control_reply(message, "\n".join(lines), parse_mode=None)
                if self.current(route) is active and isinstance(sent, Message):
                    self.pending.put(route.context_id, replace(active, prompt_id=sent.message_id))
                return
            job = matches[0]
        if intent.operation == "cancel_reminder" and job:
            await self.delete_prompt(message, route, job, lang, edit=False, expected=state)
        elif intent.operation in {"pause_reminder", "resume_reminder"} and job:
            paused = intent.operation == "pause_reminder"
            until = pause_until(intent, job, now) if paused else None
            if state is not None:
                self.claim_pending(state)
            if not await self.service.set_paused(
                job,
                paused,
                now,
                until=until,
                context_id=route.context_id,
                context_generation=state.generation if state else None,
            ):
                raise TaskError("changed")
            text = (
                ui(lang, "Задача приостановлена до", "Task paused until")
                + f" {task_date(until, job.spec.timezone, lang)} · {job.spec.timezone}"
                if until
                else ui(
                    lang,
                    "Задача приостановлена." if paused else "Задача возобновлена.",
                    "Task paused." if paused else "Task resumed.",
                )
            )
            await control_reply(message, text, parse_mode=None)
        elif intent.operation != "none":
            if (
                (job or (state and state.spec))
                and intent.rule == "once"
                and not ONE_OFF.search(source)
            ):
                intent = intent.model_copy(update={"rule": "keep"})
            await self.propose(
                message,
                route,
                owner,
                lang,
                intent,
                now,
                route.effective_timezone,
                job=job,
                original=source,
                draft=state.spec if state else None,
                expected=state,
            )

    async def propose(
        self,
        message: Message,
        route: Conversation,
        owner: int,
        lang: str,
        intent: TaskIntent,
        now: datetime,
        zone: str | None,
        *,
        job: Reminder | None,
        original: str,
        draft: ReminderSpec | None = None,
        expected: PendingTask | None = None,
    ) -> None:
        if error := self.service.kind_error(job.spec.kind if job else intent.kind):
            raise TaskError(error)
        if intent.missing == "schedule" and (stated := _STATED_SCHEDULE.search(original.strip())):
            cadence, clock = stated.groups()
            local_time = parse_local_time(clock)
            if local_time and _DRAFT_RULES[cadence.casefold()] == intent.rule:
                intent = intent.model_copy(update={"missing": "", "time": local_time})
        if intent.missing and intent.missing != "target":
            await self.prompt(
                message,
                PendingTask.open(
                    route,
                    "clarify",
                    intent=intent,
                    job=job,
                    spec=draft,
                    original=original[-2400:],
                ),
                lang,
                f"missing_{intent.missing}",
                expected=expected,
            )
            return
        try:
            zone = (
                parse_timezone(intent.timezone)
                if intent.timezone
                else (job.spec.timezone if job else (draft.timezone if draft else zone))
            )
        except TaskError:
            zone = None
            intent = intent.model_copy(update={"timezone": ""})
        if not zone and (
            intent.relative_minutes is not None
            or (
                intent.rule == "interval"
                and intent.interval_minutes is not None
                and not intent.time
            )
        ):
            zone = "UTC"
        if not zone:
            await self.prompt(
                message,
                PendingTask.open(
                    route,
                    "zone",
                    intent=intent,
                    job=job,
                    spec=draft,
                    original=original,
                ),
                lang,
                "timezone_prompt",
                expected=expected,
            )
            return
        try:
            spec = build_spec(intent, zone, now, lang, job.spec if job else draft)
        except TaskError as exc:
            if str(exc).startswith("missing_"):
                intent = intent.model_copy(update={"missing": str(exc).removeprefix("missing_")})
                await self.prompt(
                    message,
                    PendingTask.open(
                        route,
                        "clarify",
                        intent=intent,
                        job=job,
                        spec=draft,
                        original=original[-2400:],
                    ),
                    lang,
                    str(exc),
                    expected=expected,
                )
                return
            raise
        if spec.kind == "query":
            query_plan = plan_request(
                self.settings.model_copy(update={"enable_web_search": True}),
                spec.content,
            )
            web_required = query_plan.search_policy == SearchPolicy.REQUIRED or (
                spec.use_web and query_plan.decision_reason != "explicit_no_web"
            )
            spec = replace(spec, use_web=web_required)
        await self.service.preflight(owner, spec, now)
        if spec.needs_web and (
            route.search == "off" or contains_private_data([spec.content, spec.condition])
        ):
            raise TaskError("private_or_search")
        if job is None and spec.kind == "reminder":
            await self.create_reminder(message, route, owner, spec, now, lang, expected=expected)
            return
        await self.preview(
            message,
            route,
            spec,
            now,
            lang,
            job,
            expected=expected,
            intent=intent,
            original=original,
        )

    async def preview(
        self,
        message: Message,
        route: Conversation,
        spec: ReminderSpec,
        now: datetime,
        lang: str,
        job: Reminder | None,
        *,
        expected: PendingTask | None = None,
        intent: TaskIntent | None = None,
        original: str = "",
    ) -> None:
        due = spec.local_start.replace(tzinfo=resolve_timezone(spec.timezone), fold=spec.fold or 0)
        lines = [
            f"{task_ui(lang, spec.kind)} · {spec.title or spec.content[:100]}",
            spec.content,
            schedule_label(spec, lang),
            f"{task_ui(lang, 'next')} — {task_date(due, spec.timezone, lang)}",
        ]
        if spec.condition:
            lines.append(f"{task_ui(lang, 'condition')} — {spec.condition}")
        if spec.kind != "reminder":
            end = (
                job.expires_at
                if job
                else (
                    now + timedelta(days=self.settings.monitor_max_days)
                    if spec.kind == "monitor"
                    else None
                )
            )
            lines.append(
                f"{task_ui(lang, 'period')} — "
                + (task_date(end, spec.timezone, lang) if end else task_ui(lang, "ongoing"))
            )
            limits = task_ui(
                lang,
                "budget_values",
                run=self.settings.scheduled_run_budget_usd,
                day=self.settings.scheduled_daily_budget_usd,
            )
            lines.append(f"{task_ui(lang, 'limits')} — {limits}")
        token = uuid4().hex[:16]
        state = await self.remember(
            PendingTask.open(
                route, "confirm", spec=spec, job=job, token=token, intent=intent, original=original
            ),
            expected=expected,
        )
        sent = await control_reply(
            message,
            "\n\n".join(lines),
            parse_mode=None,
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        inline_button(
                            task_ui(lang, "save" if job else "create"),
                            f"task:confirm:{token}",
                            style="success",
                        )
                    ],
                    [
                        inline_button(task_ui(lang, "edit"), f"task:revise:{token}"),
                        inline_button(task_ui(lang, "discard"), f"task:discard:{token}"),
                    ],
                ]
            ),
        )
        if self.pending.get(route.context_id, PendingTask) is state and isinstance(sent, Message):
            self.pending.put(route.context_id, replace(state, prompt_id=sent.message_id))

    async def panel(
        self,
        message: Message,
        owner: int,
        lang: str,
        *,
        page: int,
        edit: bool,
    ) -> None:
        jobs = await self.service.list_reminders(owner)
        active = sum(job.status in {"pending", "leased"} for job in jobs)
        lines = [task_ui(lang, "heading"), f"{task_ui(lang, 'active')} — {active}"]
        rows: list[list[InlineKeyboardButton]] = [
            [inline_button(ui(lang, "Создать задачу", "Create task"), "task:new", style="primary")]
        ]
        if not jobs:
            lines.append(task_ui(lang, "empty"))
        page = min(page, max(0, (len(jobs) - 1) // PAGE_SIZE))
        for job in jobs[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]:
            title = job.spec.title or job.spec.content[:100]
            state = task_ui(
                lang,
                "recurring_active"
                if job.status == "pending" and job.spec.rule != "once"
                else job.status,
            )
            lines.extend(
                [
                    f"{title} · {task_ui(lang, job.spec.kind)}",
                    schedule_label(job.spec, lang),
                    f"{task_ui(lang, 'status')} — {state}",
                ]
            )
            if job.status in {"pending", "leased"}:
                lines.append(
                    f"{task_ui(lang, 'next')} — {task_date(job.due, job.spec.timezone, lang)}"
                )
            if job.paused_until:
                until = task_date(job.paused_until, job.spec.timezone, lang)
                lines.append(ui(lang, f"Пауза до {until}", f"Paused until {until}"))
            if job.spec.kind == "monitor":
                lines.append(f"{task_ui(lang, 'condition')} — {job.spec.condition[:200]}")
                if job.last_run:
                    last = task_date(job.last_run, job.spec.timezone, lang)
                    lines.append(f"{task_ui(lang, 'last')} — {last}")
            if job.last_outcome in {"failed", "budget", "missed"}:
                status = task_ui(
                    lang,
                    "budget_exhausted" if job.last_outcome == "budget" else job.last_outcome,
                )
                lines.append(f"{task_ui(lang, 'last_outcome')} — {status}")
            if job.status not in OPEN_STATUSES:
                continue
            key = f"{job.id}:{job.revision}"
            action = "resume" if job.status == "paused" else "pause"
            row = [inline_button(task_ui(lang, action), f"task:{action}:{key}")]
            if job.status != "leased":
                row.insert(0, inline_button(task_ui(lang, "edit"), f"task:edit:{key}"))
            row.append(inline_button(task_ui(lang, "delete"), f"task:delete:{key}", style="danger"))
            rows.append(row)
        nav = []
        if page:
            nav.append(inline_button("‹", f"task:list:{page - 1}"))
        if len(jobs) > (page + 1) * PAGE_SIZE:
            nav.append(inline_button("›", f"task:list:{page + 1}"))
        if nav:
            rows.append(nav)
        rows.append([inline_button(settings_ui(lang, "back"), "prefs:open")])
        await self.screen(message, "\n\n".join(lines), rows, edit)

    @staticmethod
    async def screen(
        message: Message,
        text: str,
        rows: list[list[InlineKeyboardButton]],
        edit: bool,
    ) -> Message | None:
        keyboard = InlineKeyboardMarkup(inline_keyboard=rows) if rows else None
        if not edit:
            return await control_reply(message, text, reply_markup=keyboard, parse_mode=None)
        try:
            await message.edit_text(text, reply_markup=keyboard, parse_mode=None)
        except TelegramBadRequest as exc:
            if "message is not modified" not in exc.message.lower():
                raise
        return None

    async def delete_prompt(
        self,
        message: Message,
        route: Conversation,
        job: Reminder,
        lang: str,
        *,
        edit: bool,
        expected: PendingTask | None = None,
    ) -> None:
        token = uuid4().hex[:16]
        state = await self.remember(
            PendingTask.open(route, "delete", job=job, token=token), expected=expected
        )
        sent = await self.screen(
            message,
            task_ui(lang, "delete_prompt", title=job.spec.title or job.spec.content[:100]),
            [
                [
                    inline_button(task_ui(lang, "delete"), f"task:remove:{token}", style="danger"),
                    inline_button(task_ui(lang, "discard"), f"task:discard:{token}"),
                ]
            ],
            edit,
        )
        prompt_id = (
            message.message_id if edit else (sent.message_id if isinstance(sent, Message) else None)
        )
        if self.pending.get(route.context_id, PendingTask) is state:
            self.pending.put(route.context_id, replace(state, prompt_id=prompt_id))

    async def confirm(
        self,
        message: Message,
        route: Conversation,
        state: PendingTask,
        owner: int,
        lang: str,
        now: datetime,
    ) -> None:
        if self.current(route) is not state:
            raise TaskError("expired_action")
        self.pending.discard(route.context_id, PendingTask)
        try:
            if not await self.repository.pending_is_current(route, state.generation):
                raise TaskError("expired_action")
            if state.mode == "delete" and state.job:
                if not await self.service.cancel_reminder(
                    owner,
                    state.job.id,
                    state.job.revision,
                    context_id=route.context_id,
                    context_generation=state.generation,
                ):
                    raise TaskError("changed")
                await control_reply(message, task_ui(lang, "cancelled"), parse_mode=None)
                return
            if state.mode != "confirm" or state.spec is None:
                raise TaskError("expired_action")
            if state.job:
                job = await self.service.update_reminder(
                    owner,
                    state.job.id,
                    state.job.revision,
                    state.spec,
                    now,
                    context_id=route.context_id,
                    context_generation=state.generation,
                    confirmed=True,
                )
            else:
                job = await self.service.create_reminder(
                    owner,
                    state.spec,
                    now,
                    context_id=route.context_id,
                    context_generation=state.generation,
                    confirmed=True,
                    creation_key=state.token,
                )
        except SQLiteError:
            if self.pending.get(route.context_id) is None and state.expires > monotonic():
                await self.remember(state)
            raise
        if job is None:
            raise TaskError("changed")
        await self.saved(message, job, lang)

    async def callback(self, query: CallbackQuery) -> None:
        message = query.message
        owner = query.from_user.id
        if not (
            isinstance(message, Message)
            and self.callback_allowed(query)
            and not query.from_user.is_bot
            and private_owner(message, owner)
        ):
            await query.answer()
            return
        route = await self.conversation_for(message, owner)
        lang = await self.language(route, query.from_user.language_code)
        command = (query.data or "").split(":", 2)
        action, key = command[1], command[2] if len(command) == 3 else ""
        now = datetime.now(UTC)
        try:
            self.require(route, owner)
            max_age = (
                PENDING_OPERATION_SECONDS
                if action in {"confirm", "revise", "discard", "remove"}
                else MENU_SECONDS
            )
            if (now - message.date).total_seconds() > max_age:
                raise TaskError("expired_action")
            if action in {"confirm", "revise", "discard", "remove"}:
                state = self.current(route)
                if (
                    not state
                    or not key
                    or state.token != key
                    or not await self.repository.pending_is_current(route, state.generation)
                ):
                    raise TaskError("expired_action")
                if self.current(route) is not state:
                    raise TaskError("expired_action")
                if (action == "confirm" and state.mode == "confirm") or (
                    action == "remove" and state.mode == "delete"
                ):
                    await self.confirm(message, route, state, owner, lang, now)
                    await query.answer()
                    await self.panel(message, owner, lang, page=0, edit=True)
                    return
                self.pending.discard(route.context_id, PendingTask)
                await query.answer()
                if action == "revise":
                    await self.prompt(
                        message,
                        PendingTask.open(
                            route,
                            "edit" if state.job else "draft_edit",
                            job=state.job,
                            spec=state.spec,
                            intent=state.intent,
                            original=state.original,
                        ),
                        lang,
                        "edit_prompt",
                    )
                else:
                    await self.panel(message, owner, lang, page=0, edit=True)
                return
            if action == "list" and re.fullmatch(r"\d{1,2}", key):
                self.pending.discard(route.context_id, PendingTask)
                await query.answer()
                await self.panel(message, owner, lang, page=int(key), edit=True)
                return
            if action == "new":
                await self.remember(PendingTask.open(route, "new"))
                await query.answer()
                await self.screen(
                    message,
                    task_ui(lang, "create_prompt"),
                    [[inline_button(task_ui(lang, "back"), "task:list:0")]],
                    True,
                )
                return
            match = KEY.fullmatch(key)
            job = next(
                (
                    item
                    for item in await self.service.list_reminders(owner)
                    if match and item.id == match[1] and item.revision == int(match[2])
                ),
                None,
            )
            if job is None or job.status not in OPEN_STATUSES:
                raise TaskError("changed")
            await query.answer()
            if action == "edit":
                await self.prompt(
                    message,
                    PendingTask.open(route, "edit", job=job),
                    lang,
                    "edit_prompt",
                )
            elif action in {"delete", "cancel"}:
                await self.delete_prompt(message, route, job, lang, edit=True)
            elif action in {"pause", "resume"}:
                if not await self.service.set_paused(
                    job, action == "pause", now, context_id=route.context_id
                ):
                    raise TaskError("changed")
                await self.panel(message, owner, lang, page=0, edit=True)
        except (ValueError, SQLiteError) as exc:
            await self.error(message, lang, exc)
            try:
                await query.answer()
            except TelegramBadRequest:
                pass
