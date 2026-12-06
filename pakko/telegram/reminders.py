import asyncio
import json
import logging
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from sqlite3 import Error as SQLiteError
from typing import cast

from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramRetryAfter,
)
from aiogram.types import LinkPreviewOptions
from openai import APIError

from pakko.assistant.service import AssistantService, PreparedAnswer
from pakko.llm.client import ModelResponseError, WebSearchUnavailable
from pakko.llm.evidence import source_url
from pakko.request import RequestBudget, RequestLimitError, SpendLimitError
from pakko.scheduling import RULES, Lease, Outcome, Reminder, ReminderService, ReminderSpec, Rule
from pakko.telegram.formatting import TelegramChunk, telegram_chunks
from pakko.telegram.localization import task_ui
from pakko.timezones import resolve_timezone
from pakko.tools.scheduling import MonitorObservation

logger = logging.getLogger(__name__)
KEY = re.compile(r"([a-f0-9]{32}):(\d{1,9})")
RELATIVE = re.compile(
    r"напомни через (\d{1,4}|один|два|две|три|четыре|пять) "
    r"(минут[уы]?|час[а-я]*|день|дня|дней)\s+(.+)",
    re.I,
)
TOMORROW = re.compile(
    r"напомни завтра в (\d{1,2})(?::(\d{2}))?"
    r"(?:\s+(утра|вечера))?\s+(.+)",
    re.I,
)
RECURRING = re.compile(
    r"кажд(?:ый|ую|ое) (день|понедельник|вторник|среду|четверг|"
    r"пятницу|субботу|воскресенье) в (\d{1,2})(?::(\d{2}))?"
    r"(?:\s+(утра|вечера))?\s+напоминай\s+(.+)",
    re.I,
)
WEEKDAYS = ("понедельник", "вторник", "среду", "четверг", "пятницу", "субботу", "воскресенье")
NUMBERS = {"один": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5}


def _clock(hour: str, minute: str | None, period: str | None) -> time:
    value = int(hour)
    if period is not None:
        if not 1 <= value <= 12:
            raise ValueError("Укажите часы от 1 до 12 или время в 24-часовом формате.")
        value = value % 12 + (12 if period.casefold() == "вечера" else 0)
    return time(value, int(minute or 0))


def parse_local_time(text: str) -> str | None:
    match = re.fullmatch(
        r"(?:(?:нет,?\s*)?лучше\s+|(?:actually|make it)\s+)?(?:в\s+|at\s+)?"
        r"(\d{1,2})(?::(\d{2}))?(?:\s+(утра|вечера|am|pm))?[.!]?",
        text.strip(),
        re.I,
    )
    if not match:
        return None
    hour, minute, period = match.groups()
    if period:
        period = {"am": "утра", "pm": "вечера"}.get(period.casefold(), period)
    try:
        return _clock(hour, minute, period).strftime("%H:%M")
    except ValueError:
        return None


def parse_natural(text: str, now: datetime, timezone: str) -> ReminderSpec:
    zone = resolve_timezone(timezone)
    local_now = now.astimezone(zone)
    if match := RELATIVE.fullmatch(text):
        raw_count, word, content = match.groups()
        count = int(raw_count) if raw_count.isdecimal() else NUMBERS[raw_count.casefold()]
        unit = (
            60
            if word.lower().startswith("минут")
            else (3600 if word.lower().startswith("час") else 86400)
        )
        if not 1 <= count * unit <= 366 * 86400:
            raise ValueError("Укажите интервал в пределах одного года.")
        local = (now + timedelta(seconds=count * unit)).astimezone(zone)
        return ReminderSpec(
            content,
            local.replace(tzinfo=None, microsecond=0),
            timezone,
            fold=1 if local.fold else 0,
        )
    if match := TOMORROW.fullmatch(text):
        hour, minute, period, content = match.groups()
        date = local_now.date() + timedelta(days=1)
        return ReminderSpec(content, datetime.combine(date, _clock(hour, minute, period)), timezone)
    if match := RECURRING.fullmatch(text):
        word, hour, minute, period, content = match.groups()
        rule: Rule = "daily" if word.casefold() == "день" else "weekly"
        offset = (
            0 if rule == "daily" else (WEEKDAYS.index(word.casefold()) - local_now.weekday()) % 7
        )
        start = datetime.combine(
            local_now.date() + timedelta(days=offset), _clock(hour, minute, period)
        )
        if start <= local_now.replace(tzinfo=None):
            start += timedelta(days=1 if rule == "daily" else 7)
        return ReminderSpec(content, start, timezone, rule)
    raise ValueError("Уточните точное время и текст напоминания. Примеры есть в /reminders.")


def parse_spec(args: str, timezone: str) -> ReminderSpec:
    parts = args.split(maxsplit=2)
    if len(parts) != 3:
        raise ValueError("Укажите дату, периодичность и текст. Примеры есть в /reminders.")
    date, raw_rule, content = parts
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", date):
        raise ValueError("Укажите местное время в формате ГГГГ-ММ-ДДTЧЧ:ММ.")
    weekdays: tuple[int, ...] = ()
    if re.fullmatch(r"weekdays=[1-7](?:,[1-7]){0,6}", raw_rule):
        weekdays = tuple(int(day) - 1 for day in raw_rule.removeprefix("weekdays=").split(","))
        raw_rule = "weekdays"
    if raw_rule not in RULES:
        raise ValueError("Выберите правило из /reminders.")
    return ReminderSpec(
        content, datetime.fromisoformat(date), timezone, cast(Rule, raw_rule), weekdays
    )


def monitor_state(
    observation: MonitorObservation,
    answer: PreparedAnswer,
    job: Reminder,
    now: datetime,
) -> tuple[str | None, bool]:
    url = source_url(observation.source)
    raw = observation.value.strip()
    kind = observation.kind
    if kind == "unknown" or not raw or not url or url not in answer.citation_urls:
        return None, False
    if kind != "url" and raw.casefold() not in answer.text.casefold():
        return None, False
    value = raw.casefold()
    try:
        if kind == "number":
            number = Decimal(value.replace(",", "."))
            if not number.is_finite() or abs(number.adjusted()) > 60:
                return None, False
            value = str(number.normalize())
        elif kind == "version":
            value = value.removeprefix("v")
            if not re.fullmatch(r"\d+(?:\.\d+)+(?:[-+][\w.-]+)?", value):
                return None, False
        elif kind == "date":
            value = date.fromisoformat(value).isoformat()
        elif kind == "url":
            value = source_url(raw)
            if not value or value not in answer.citation_urls:
                return None, False
        published = (
            date.fromisoformat(observation.published_on) if observation.published_on else None
        )
    except (ValueError, InvalidOperation):
        return None, False
    previous = json.loads(job.last_state) if job.last_state else {}
    same = previous.get("kind") == kind and previous.get("value") == value
    observed = {
        "kind": kind,
        "value": value,
        "date": published.isoformat() if published else "",
        "notified": bool(same and previous.get("notified")),
    }
    if published and (
        published > now.astimezone(resolve_timezone(job.spec.timezone)).date()
        or (previous.get("date") and observed["date"] < previous["date"])
    ):
        return None, False
    if not observation.change_only and job.created_at and kind in {"version", "id", "date", "url"}:
        start = job.created_at.astimezone(resolve_timezone(job.spec.timezone)).date()
        if published is None or published < start:
            return None, False
    notify = observation.condition_met and not observed["notified"]
    if observation.change_only:
        notify = notify and previous.get("kind") == kind and not same
    observed["notified"] = observed["notified"] or notify
    return json.dumps(observed, ensure_ascii=False), notify


async def generate_task(
    assistant: AssistantService,
    service: ReminderService,
    job: Reminder,
    now: datetime,
    language: str,
) -> tuple[str, str | None]:
    settings = service.settings
    maximum = settings.scheduled_run_budget_usd
    if maximum is None or job.run_budget_usd is None:
        raise SpendLimitError()
    budget = RequestBudget.start(settings, user_id=job.user_id)
    budget.deadline -= max(0, settings.max_answer_seconds - 95)
    budget.spend_limit_usd = min(maximum, job.run_budget_usd)
    budget.operation = "scheduled"
    budget.stream_responses = False
    budget.calls_left = min(budget.calls_left, 4)
    budget.tools_left = min(budget.tools_left, 3) if job.spec.needs_web else 0
    # Optional verification keeps the same budget and request policies as the primary answer.
    local_now = now.astimezone(resolve_timezone(job.spec.timezone)).isoformat()
    instruction = (
        f"Run this scheduled task once now ({local_now}). "
        f"Default answer language: {language}. Keep this delivery under 2400 characters, "
        "preserve requested formatting and cite current sources where available. "
        "Produce the requested result immediately. For current news, use the most recent "
        "reporting and identify the dates. You cannot change settings, memory or scheduled tasks."
    )
    question = job.spec.content
    if job.spec.kind == "monitor":
        question += f"\nCondition being checked: {job.spec.condition}"
        instruction += " Describe only the current objective evidence and publication date."
    async with budget.timeout():
        answer = await assistant.prepare_answer(
            0,
            question,
            budget=budget,
            stateless=True,
            scheduled_web=job.spec.needs_web,
            request_instructions=instruction,
        )
        assessment = answer.assessment
        if (
            not answer.text.strip()
            or answer.text.strip() == job.spec.content.strip()
            or (assessment and not assessment.technically_complete)
            or (
                job.spec.needs_web
                and not (assessment and assessment.search_succeeded and answer.citation_urls)
            )
        ):
            raise ModelResponseError("Scheduled answer lacks a complete result")
        if job.spec.kind == "monitor":
            observation = await assistant.interpret_observation(answer, job.spec.condition, budget)
            state, notify = monitor_state(observation, answer, job, now)
            return answer.text if notify else "", state
        return answer.text, None


def _utcnow() -> datetime:
    return datetime.now(UTC)


async def deliver_reminder(
    bot: Bot,
    service: ReminderService,
    lease: Lease,
    *,
    assistant: AssistantService | None = None,
    clock: Callable[[], datetime] = _utcnow,
) -> None:
    try:
        if not await service.is_leased(lease, clock()):
            return
        job = lease.reminder
        outcome: Outcome = "cancelled"
        delay = 0
        attempted = service.allowed(job.user_id)
        if attempted and not await service.permitted_at_runtime(job):
            outcome = "paused"
        elif attempted:
            text_ready = False
            try:
                lang = job.spec.language or service.settings.default_ui_language
                title = task_ui(lang, job.spec.kind)
                if job.spec.kind == "reminder":
                    content = f"{title}\n\n{job.spec.content}"
                    chunks = [TelegramChunk("", content)]
                else:
                    if job.generated_text is not None:
                        result = job.generated_text
                    elif assistant is None:
                        raise ModelResponseError("Scheduled assistant is unavailable")
                    elif await service.begin_generation(lease, clock()):
                        result, state = await generate_task(assistant, service, job, clock(), lang)
                        if not await service.stage_result(lease, clock(), result, state):
                            return
                    else:
                        await service.finish(lease, clock(), "failed")
                        return
                    chunks = (
                        list(telegram_chunks(f"{job.spec.title}\n\n{result}")) if result else []
                    )
                if not await service.is_leased(lease, clock()):
                    return
                if not await service.permitted_at_runtime(job):
                    outcome = "paused" if service.allowed(job.user_id) else "cancelled"
                elif not chunks:
                    outcome = "quiet"
                else:
                    text_ready = True
                    async with asyncio.timeout(10):
                        outcome = await deliver_chunks(bot, service, lease, clock, chunks)
            except TelegramRetryAfter as exc:
                outcome, delay = "retry", exc.retry_after
            except (TelegramForbiddenError, TelegramBadRequest):
                outcome = "cancelled"
            except SpendLimitError:
                outcome = "budget"
            except RequestLimitError:
                outcome = "failed"
            except TelegramAPIError:
                outcome = "retry"
            except (TimeoutError, APIError, ModelResponseError, WebSearchUnavailable):
                # The provider client retries inside the same RequestBudget. A subsequent
                # scheduler attempt may re-send a staged result but never re-generate one.
                outcome = "retry" if job.spec.kind == "reminder" or text_ready else "failed"
            except ValueError as exc:
                logger.warning("scheduled_invalid_result error=%s", type(exc).__name__)
                outcome = "failed"
        await service.finish(lease, clock(), outcome, retry_after=delay)
        if attempted:
            await service.record_delivery_metrics(outcome)
        logger.info("reminder_delivery outcome=%s", outcome)
    except SQLiteError as exc:
        logger.warning("reminder_result_failed error=%s", type(exc).__name__)


async def deliver_chunks(
    bot: Bot,
    service: ReminderService,
    lease: Lease,
    clock: Callable[[], datetime],
    chunks: list[TelegramChunk],
) -> Outcome:
    job = lease.reminder
    for chunk in chunks[job.delivered_chunks :]:
        if not await service.is_leased(lease, clock()):
            return "cancelled"
        if not await service.permitted_at_runtime(job):
            return "paused" if service.allowed(job.user_id) else "cancelled"
        previews = LinkPreviewOptions(is_disabled=True)
        if chunk.html:
            try:
                await bot.send_message(
                    job.user_id,
                    chunk.html,
                    parse_mode="HTML",
                    message_thread_id=job.thread_id or None,
                    link_preview_options=previews,
                )
            except TelegramBadRequest as exc:
                if "parse entities" not in exc.message.lower():
                    raise
                await bot.send_message(
                    job.user_id,
                    chunk.plain,
                    parse_mode=None,
                    message_thread_id=job.thread_id or None,
                    link_preview_options=previews,
                )
        else:
            await bot.send_message(
                job.user_id,
                chunk.plain,
                parse_mode=None,
                message_thread_id=job.thread_id or None,
                link_preview_options=previews,
            )
        if not await service.record_chunk_delivery(lease, clock()):
            return "cancelled"
    return "sent"
