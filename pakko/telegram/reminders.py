import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, time, timedelta
from sqlite3 import Error as SQLiteError
from typing import cast
from zoneinfo import ZoneInfo

from aiogram import Bot, Router
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramRetryAfter,
)
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, LinkPreviewOptions, Message

from pakko.memory.repository import Conversation
from pakko.scheduling import RULES, Lease, Outcome, Reminder, ReminderService, ReminderSpec, Rule
from pakko.telegram.personal_memory import keyboard, private_owner
from pakko.telegram.triggers import has_direct_text

logger = logging.getLogger(__name__)
KEY = re.compile(r"([a-f0-9]{32}):(\d{1,9})")
NATURAL = re.compile(r"^(?:напомни\b|кажд(?:ый|ую|ое)\s+.+?\bнапоминай\b)", re.I)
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
STATUS = {
    "pending": "ожидает",
    "leased": "отправляется",
    "sent": "доставлено",
    "failed": "ошибка доставки",
    "cancelled": "отменено",
    "missed": "пропущено",
}
PERIODS = {
    "once": "однократно",
    "daily": "ежедневно",
    "weekly": "еженедельно",
    "monthly": "ежемесячно",
    "weekdays": "по дням недели",
}
HELP = (
    "Укажите часовой пояс командой /timezone Europe/Moscow. Затем отправьте, например:\n"
    "Напомни завтра в 10 утра отправить письмо\n"
    "Напомни через три часа проверить документ\n"
    "/reminders add 2027-01-15T10:00 monthly Проверить счёт\n"
    "Правила: once, daily, weekly, monthly и weekdays=1,3,5 (понедельник — 1)."
)


def _clock(hour: str, minute: str | None, period: str | None) -> time:
    value = int(hour)
    if period is not None:
        if not 1 <= value <= 12:
            raise ValueError("Укажите часы от 1 до 12 или время в 24-часовом формате.")
        value = value % 12 + (12 if period.casefold() == "вечера" else 0)
    return time(value, int(minute or 0))


def parse_natural(text: str, now: datetime, timezone: str) -> ReminderSpec:
    zone = ZoneInfo(timezone)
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


def _description(reminder: Reminder) -> str:
    local = reminder.due.astimezone(ZoneInfo(reminder.spec.timezone))
    period = PERIODS[reminder.spec.rule]
    if reminder.spec.weekdays:
        period += " " + ", ".join(str(day + 1) for day in reminder.spec.weekdays)
    return f"{local:%d.%m.%Y %H:%M} ({reminder.spec.timezone}, UTC{local:%z}) · {period}"


def register_reminders(
    router: Router,
    service: ReminderService,
    conversation_for: Callable[[Message, int | None], Awaitable[Conversation]],
    callback_allowed: Callable[[CallbackQuery], bool],
) -> None:
    async def timezone_for(message: Message, owner: int) -> tuple[str, int]:
        route = await conversation_for(message, owner)
        if route.private:
            raise ValueError("В приватном диалоге сохранение напоминаний отключено.")
        if route.timezone is None:
            raise ValueError("Укажите часовой пояс командой /timezone, например Europe/Moscow.")
        return route.timezone, route.context_id

    @router.message(Command("reminders"))
    async def reminders(message: Message, command: CommandObject) -> None:
        owner = private_owner(message)
        if owner is None:
            await message.answer("Откройте личный чат с Пакко, чтобы управлять напоминаниями.")
            return
        if not service.allowed(owner):
            await message.answer("Напоминания отключены на этой установке.")
            return
        if not has_direct_text(message):
            return
        action, _, args = (command.args or "").partition(" ")
        try:
            if action in {"add", "edit"}:
                timezone, context_id = await timezone_for(message, owner)
                now = datetime.now(UTC)
                job: Reminder | None
                if action == "add":
                    job = await service.create_reminder(
                        owner,
                        parse_spec(args, timezone),
                        now,
                        context_id=context_id,
                        message_id=message.message_id,
                    )
                else:
                    key, _, content = args.partition(" ")
                    if not (match := KEY.fullmatch(key)):
                        raise ValueError("Откройте /reminders и нажмите «Изменить».")
                    job = await service.update_reminder(
                        owner,
                        match[1],
                        int(match[2]),
                        parse_spec(content, timezone),
                        now,
                        context_id=context_id,
                    )
                await message.answer(
                    f"Напоминание сохранено. {_description(job)}"
                    if job
                    else "Напоминание изменилось или уже отправляется.",
                    parse_mode=None,
                )
                return
            page = int(args) if action == "page" and re.fullmatch(r"\d{1,2}", args) else 0
            jobs = await service.list_reminders(owner)
            if not jobs:
                await message.answer("Напоминаний пока нет.\n\n" + HELP, parse_mode=None)
                return
            page = min(page, (len(jobs) - 1) // 5)
            rows = []
            lines = []
            for index, job in enumerate(jobs[page * 5 : (page + 1) * 5], 1):
                lines.append(
                    f"{index}. {job.spec.content[:200]}\n{_description(job)} · {STATUS[job.status]}"
                )
                if job.status in {"pending", "leased"}:
                    suffix = f"{job.id}:{job.revision}"
                    buttons = [(f"{index}. Отменить", f"rem:cancel:{suffix}")]
                    if job.status == "pending":
                        buttons.insert(0, (f"{index}. Изменить", f"rem:edit:{suffix}"))
                    rows.append(buttons)
            if page:
                lines.append(f"/reminders page {page - 1} — предыдущая страница")
            if len(jobs) > (page + 1) * 5:
                lines.append(f"/reminders page {page + 1} — следующая страница")
            await message.answer(
                "\n\n".join(lines),
                parse_mode=None,
                reply_markup=keyboard(*rows) if rows else None,
            )
        except ValueError as exc:
            await message.answer(str(exc), parse_mode=None)
        except SQLiteError as exc:
            logger.warning("reminder_command_failed error=%s", type(exc).__name__)
            await message.answer("Напоминание не удалось обработать. Попробуйте ещё раз.")

    @router.message(
        lambda message: bool(
            service.settings.enable_reminders
            and message.chat.type == "private"
            and message.text
            and has_direct_text(message)
            and NATURAL.match(message.text.strip())
        )
    )
    async def natural(message: Message) -> None:
        owner = private_owner(message)
        if owner is None:
            return
        try:
            zone, context_id = await timezone_for(message, owner)
            now = datetime.now(UTC)
            spec = parse_natural((message.text or "").strip(), now, zone)
            job = await service.create_reminder(
                owner, spec, now, context_id=context_id, message_id=message.message_id
            )
            await message.answer(f"Напоминание сохранено. {_description(job)}", parse_mode=None)
        except ValueError as exc:
            await message.answer(str(exc), parse_mode=None)
        except SQLiteError as exc:
            logger.warning("reminder_creation_failed error=%s", type(exc).__name__)
            await message.answer("Не удалось создать напоминание. Попробуйте ещё раз.")

    @router.callback_query(lambda query: bool(query.data and query.data.startswith("rem:")))
    async def callback(query: CallbackQuery) -> None:
        message = query.message
        await query.answer()
        if (
            not callback_allowed(query)
            or not isinstance(message, Message)
            or query.from_user.is_bot
            or private_owner(message, query.from_user.id) is None
            or not service.allowed(query.from_user.id)
        ):
            return
        owner = query.from_user.id
        _, _, data = (query.data or "").partition(":")
        action, _, key = data.partition(":")
        if not (match := KEY.fullmatch(key)):
            return
        try:
            if action == "cancel":
                deleted = await service.cancel_reminder(owner, match[1], int(match[2]))
                await message.answer(
                    "Напоминание отменено." if deleted else "Напоминание изменилось."
                )
            elif action == "edit":
                jobs = await service.list_reminders(owner)
                if any(job.id == match[1] and job.revision == int(match[2]) for job in jobs):
                    await message.answer(
                        f"/reminders edit {key} ГГГГ-ММ-ДДTЧЧ:ММ once Новый текст\n"
                        "Замените дату, правило и текст. Часовой пояс берётся из настроек диалога.",
                        parse_mode=None,
                    )
        except SQLiteError as exc:
            logger.warning("reminder_callback_failed error=%s", type(exc).__name__)
            await message.answer("Не удалось выполнить действие. Откройте /reminders.")


async def deliver_reminder(bot: Bot, service: ReminderService, lease: Lease) -> None:
    try:
        if not await service.is_leased(lease, datetime.now(UTC)):
            return
        job = lease.reminder
        outcome: Outcome = "cancelled"
        delay = 0
        attempted = service.allowed(job.user_id)
        if attempted:
            try:
                async with asyncio.timeout(8):
                    await bot.send_message(
                        job.user_id,
                        f"Напоминание\n\n{job.spec.content}",
                        parse_mode=None,
                        link_preview_options=LinkPreviewOptions(is_disabled=True),
                    )
                outcome = "sent"
            except TelegramRetryAfter as exc:
                outcome, delay = "retry", exc.retry_after
            except (TelegramForbiddenError, TelegramBadRequest):
                outcome = "cancelled"
            except (TelegramAPIError, TimeoutError):
                outcome = "retry"
        await service.finish(lease, datetime.now(UTC), outcome, retry_after=delay)
        if attempted:
            await service.record_delivery_metrics(outcome)
        logger.info("reminder_delivery outcome=%s", outcome)
    except SQLiteError as exc:
        logger.warning("reminder_result_failed error=%s", type(exc).__name__)
