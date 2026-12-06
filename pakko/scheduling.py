import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from sqlite3 import Error as SQLiteError
from typing import Any, Literal, cast
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aiosqlite

from pakko.analytics import ProductEvent
from pakko.config import Settings
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.tools.exact import localize_wall_time

logger = logging.getLogger(__name__)
Rule = Literal["once", "daily", "weekly", "monthly", "weekdays"]
Outcome = Literal["sent", "retry", "failed", "cancelled", "missed"]
MAX_ATTEMPTS = 3
LEASE_SECONDS = 60
RULES = {"once", "daily", "weekly", "monthly", "weekdays"}


@dataclass(frozen=True, slots=True)
class ReminderSpec:
    content: str
    local_start: datetime
    timezone: str
    rule: Rule = "once"
    weekdays: tuple[int, ...] = ()
    fold: Literal[0, 1] | None = None


@dataclass(frozen=True, slots=True)
class Reminder:
    id: str
    user_id: int
    spec: ReminderSpec
    due: datetime
    status: str
    revision: int


@dataclass(frozen=True, slots=True)
class Lease:
    reminder: Reminder
    token: str
    attempts: int


def _read(row: aiosqlite.Row) -> Reminder:
    spec = ReminderSpec(
        row["content"],
        datetime.fromisoformat(row["local_start"]),
        row["timezone"],
        row["rule"],
        tuple(int(day) for day in row["weekdays"]),
    )
    return Reminder(
        row["id"],
        row["user_id"],
        spec,
        datetime.fromtimestamp(row["due_at"], UTC),
        row["status"],
        row["revision"],
    )


def next_occurrence(spec: ReminderSpec, now: datetime) -> datetime | None:
    if spec.rule == "once":
        return None
    zone = ZoneInfo(spec.timezone)
    date = max(now.astimezone(zone).date(), spec.local_start.date())
    target = spec.local_start
    for offset in range(370):
        day = date + timedelta(days=offset)
        if (
            (spec.rule == "weekly" and day.weekday() != target.weekday())
            or (spec.rule == "monthly" and day.day != target.day)
            or (spec.rule == "weekdays" and day.weekday() not in spec.weekdays)
        ):
            continue
        try:
            candidate = localize_wall_time(datetime.combine(day, target.time()), zone, fold=0)
        except ValueError:
            continue
        if candidate > now:
            return candidate.astimezone(UTC)
    raise ValueError("Не удалось вычислить следующее время напоминания.")


class ReminderService:
    def __init__(self, settings: Settings, repository: SQLiteMemoryRepository) -> None:
        self.settings = settings
        self._repository = repository

    def allowed(self, user_id: int) -> bool:
        return (
            self.settings.enable_reminders
            and user_id > 0
            and user_id not in self.settings.blocked_user_ids
            and (self.settings.access_mode != "users" or user_id in self.settings.allowed_user_ids)
            and (self.settings.access_mode != "chats" or user_id in self.settings.allowed_chat_ids)
        )

    @staticmethod
    def _values(spec: ReminderSpec, now: datetime) -> tuple[str, str, str, str, str, int, int]:
        content = spec.content.strip()
        if (
            not 1 <= len(content) <= 600
            or spec.local_start.tzinfo is not None
            or any(ord(char) < 32 and char not in "\n\t" for char in content)
            or spec.rule not in RULES
            or not set(spec.weekdays) <= set(range(7))
            or bool(spec.weekdays) != (spec.rule == "weekdays")
            or (spec.rule == "weekdays" and spec.local_start.weekday() not in spec.weekdays)
        ):
            raise ValueError("Проверьте текст, местное время и правило повторения.")
        if not now.year - 1 <= spec.local_start.year <= now.year + 2:
            raise ValueError("Укажите будущую дату в пределах одного года.")
        try:
            zone = ZoneInfo(spec.timezone)
            due = localize_wall_time(spec.local_start, zone, spec.fold).astimezone(UTC)
        except (ValueError, ZoneInfoNotFoundError) as exc:
            raise ValueError(
                "Проверьте часовой пояс и выберите однозначное местное время."
            ) from exc
        if not now < due <= now + timedelta(days=366):
            raise ValueError("Укажите будущую дату в пределах одного года.")
        at = int(due.timestamp())
        return (
            content,
            spec.local_start.isoformat(),
            spec.timezone,
            spec.rule,
            "".join(map(str, sorted(set(spec.weekdays)))),
            at,
            at,
        )

    async def create_reminder(
        self,
        user_id: int,
        spec: ReminderSpec,
        now: datetime,
        *,
        context_id: int | None = None,
        message_id: int | None = None,
    ) -> Reminder:
        if not self.allowed(user_id):
            raise ValueError("Напоминания недоступны.")
        values = self._values(spec, now)
        async with self._repository._transaction() as db:
            await self._validate_route(db, user_id, context_id)
            if message_id is not None and not await self._repository._claim_message(
                db, user_id, message_id, now, self.settings.dedup_retention_seconds
            ):
                raise ValueError("Это сообщение уже обработано.")
            total, own = next(
                iter(
                    await db.execute_fetchall(
                        """SELECT COUNT(*), COALESCE(SUM(user_id = ?), 0) FROM reminders
                   WHERE status IN ('pending', 'leased')""",
                        (user_id,),
                    )
                )
            )
            if (
                total >= self.settings.max_active_reminders
                or own >= self.settings.max_active_reminders_per_user
            ):
                raise ValueError("Достигнут лимит активных напоминаний.")
            (row,) = await db.execute_fetchall(
                """INSERT INTO reminders
                   (id, user_id, content, local_start, timezone, rule, weekdays, due_at,
                    available_at, status, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?) RETURNING *""",
                (uuid4().hex, user_id, *values, int(now.timestamp())),
            )
        await self._repository.product_event(self.settings, ProductEvent.REMINDER_CREATED)
        return _read(row)

    async def record_delivery_metrics(self, outcome: Outcome) -> None:
        events = (
            (ProductEvent.REMINDER_ATTEMPT, ProductEvent.REMINDER_SENT)
            if outcome == "sent"
            else (ProductEvent.REMINDER_ATTEMPT,)
        )
        await self._repository.product_event(self.settings, *events)

    async def list_reminders(self, user_id: int) -> list[Reminder]:
        if not self.allowed(user_id):
            return []
        async with self._repository._connection() as db:
            rows = await db.execute_fetchall(
                """SELECT * FROM reminders WHERE user_id = ?
                   ORDER BY status IN ('pending', 'leased') DESC, updated_at DESC, id LIMIT 40""",
                (user_id,),
            )
        return [_read(row) for row in rows]

    async def update_reminder(
        self,
        user_id: int,
        reminder_id: str,
        revision: int,
        spec: ReminderSpec,
        now: datetime,
        *,
        context_id: int | None = None,
    ) -> Reminder | None:
        if not self.allowed(user_id):
            return None
        values = self._values(spec, now)
        async with self._repository._transaction() as db:
            await self._validate_route(db, user_id, context_id)
            rows = await db.execute_fetchall(
                """UPDATE reminders SET content=?, local_start=?, timezone=?, rule=?, weekdays=?,
                   due_at=?, available_at=?, attempts=0, revision=revision+1, updated_at=?
                   WHERE user_id=? AND id=? AND revision=? AND status='pending' RETURNING *""",
                (*values, int(now.timestamp()), user_id, reminder_id, revision),
            )
        row = next(iter(rows), None)
        return _read(row) if row is not None else None

    @staticmethod
    async def _validate_route(
        db: aiosqlite.Connection, user_id: int, context_id: int | None
    ) -> None:
        if context_id is not None and not await db.execute_fetchall(
            """SELECT 1 FROM conversation_routes WHERE context_id = ?
               AND telegram_chat_id = ? AND owner_id = 0 AND ttl_seconds IS NOT 0""",
            (context_id, user_id),
        ):
            raise ValueError("Этот диалог больше не разрешает сохранение напоминаний.")

    async def cancel_reminder(self, user_id: int, reminder_id: str, revision: int) -> bool:
        if not self.allowed(user_id):
            return False
        async with self._repository._transaction() as db:
            cursor = await db.execute(
                """DELETE FROM reminders WHERE user_id=? AND id=? AND revision=?
                   AND status IN ('pending', 'leased')""",
                (user_id, reminder_id, revision),
            )
            return bool(cursor.rowcount)

    async def claim(self, now: datetime) -> list[Lease]:
        if not self.settings.enable_reminders:
            return []
        epoch = int(now.timestamp())
        leases = []
        async with self._repository._transaction() as db:
            (in_flight,) = next(
                iter(
                    await db.execute_fetchall(
                        "SELECT COUNT(*) FROM reminders WHERE status='leased' AND lease_until > ?",
                        (epoch,),
                    )
                )
            )
            capacity = self.settings.scheduler_max_concurrent_jobs - in_flight
            if capacity <= 0:
                return []
            rows = await db.execute_fetchall(
                """SELECT * FROM reminders WHERE (status='pending' AND available_at <= ?)
                   OR (status='leased' AND lease_until <= ?)
                   ORDER BY due_at < ?, attempts >= ?, due_at LIMIT ?""",
                (
                    epoch,
                    epoch,
                    epoch - self.settings.reminder_lateness_seconds,
                    MAX_ATTEMPTS,
                    capacity,
                ),
            )
            for row in rows:
                reminder = _read(row)
                if not self.allowed(reminder.user_id):
                    await self._resolve(db, reminder, now, "cancelled")
                elif epoch - row["due_at"] > self.settings.reminder_lateness_seconds:
                    await self._resolve(db, reminder, now, "missed")
                elif row["attempts"] >= MAX_ATTEMPTS:
                    await self._resolve(db, reminder, now, "failed")
                else:
                    token = uuid4().hex
                    await db.execute(
                        """UPDATE reminders SET status='leased', attempts=attempts+1, lease_token=?,
                           lease_until=? WHERE id=?""",
                        (token, epoch + LEASE_SECONDS, reminder.id),
                    )
                    leases.append(Lease(reminder, token, row["attempts"] + 1))
        return leases

    async def is_leased(self, lease: Lease, now: datetime) -> bool:
        async with self._repository._connection() as db:
            return bool(
                await db.execute_fetchall(
                    "SELECT 1 FROM reminders WHERE id=? AND lease_token=? AND lease_until>?",
                    (lease.reminder.id, lease.token, int(now.timestamp())),
                )
            )

    async def finish(
        self, lease: Lease, now: datetime, outcome: Outcome, *, retry_after: int = 0
    ) -> bool:
        async with self._repository._transaction() as db:
            rows = await db.execute_fetchall(
                "SELECT 1 FROM reminders WHERE id=? AND lease_token=? AND lease_until>?",
                (lease.reminder.id, lease.token, int(now.timestamp())),
            )
            if not rows:
                return False
            if outcome == "retry" and lease.attempts < MAX_ATTEMPTS:
                due = int(now.timestamp()) + max(30 * lease.attempts, min(3600, retry_after))
                await db.execute(
                    """UPDATE reminders SET status='pending', available_at=?, lease_token=NULL,
                       lease_until=NULL, updated_at=? WHERE id=?""",
                    (due, int(now.timestamp()), lease.reminder.id),
                )
            else:
                await self._resolve(
                    db,
                    lease.reminder,
                    now,
                    cast(Outcome, "failed" if outcome == "retry" else outcome),
                )
            return True

    @staticmethod
    async def _resolve(
        db: aiosqlite.Connection, reminder: Reminder, now: datetime, outcome: Outcome
    ) -> None:
        due = (
            None
            if outcome == "cancelled"
            else next_occurrence(reminder.spec, max(now, reminder.due))
        )
        epoch = int(now.timestamp())
        next_due = int(due.timestamp()) if due else int(reminder.due.timestamp())
        await db.execute(
            """UPDATE reminders SET status=?, due_at=?, available_at=?, attempts=0,
               lease_token=NULL, lease_until=NULL, updated_at=?, revision=revision+1 WHERE id=?""",
            ("pending" if due else outcome, next_due, next_due, epoch, reminder.id),
        )

    async def run(self, deliver: Callable[[Lease], Coroutine[Any, Any, None]]) -> None:
        while True:
            try:
                leases = await self.claim(datetime.now(UTC))
                async with asyncio.TaskGroup() as deliveries:
                    for lease in leases:
                        deliveries.create_task(deliver(lease))
            except SQLiteError as exc:
                logger.warning("scheduler_failed error=%s", type(exc).__name__)
            await asyncio.sleep(self.settings.scheduler_poll_interval_seconds)
