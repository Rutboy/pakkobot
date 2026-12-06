import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from sqlite3 import Error as SQLiteError
from typing import Any, Literal, cast
from uuid import uuid4
from zoneinfo import ZoneInfoNotFoundError

import aiosqlite

from pakko.analytics import ProductEvent
from pakko.config import Settings
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.request import SpendLimitError
from pakko.timezones import resolve_timezone
from pakko.tools.exact import localize_wall_time

logger = logging.getLogger(__name__)
Rule = Literal["once", "daily", "weekly", "monthly", "weekdays", "interval"]
Outcome = Literal[
    "sent",
    "quiet",
    "retry",
    "failed",
    "cancelled",
    "missed",
    "expired",
    "paused",
    "budget",
]
TaskKind = Literal["reminder", "query", "monitor"]
MAX_ATTEMPTS = 3
LEASE_SECONDS = 60
PAID_LEASE_SECONDS = 120
RULES = {"once", "daily", "weekly", "monthly", "weekdays", "interval"}
OPEN_STATUSES = {"pending", "leased", "paused"}


class TaskError(ValueError):
    """A validation error that the transport can localize."""


@dataclass(frozen=True, slots=True)
class ReminderSpec:
    content: str
    local_start: datetime
    timezone: str
    rule: Rule = "once"
    weekdays: tuple[int, ...] = ()
    fold: Literal[0, 1] | None = None
    kind: TaskKind = "reminder"
    title: str = ""
    condition: str = ""
    language: str | None = None
    use_web: bool = False
    interval_minutes: int | None = None

    @property
    def needs_web(self) -> bool:
        return self.kind == "monitor" or (self.kind == "query" and self.use_web)


@dataclass(frozen=True, slots=True)
class Reminder:
    id: str
    user_id: int
    spec: ReminderSpec
    due: datetime
    status: str
    revision: int
    thread_id: int | None = None
    expires_at: datetime | None = None
    last_run: datetime | None = None
    last_outcome: str | None = None
    last_state: str | None = None
    generated_text: str | None = None
    generated_state: str | None = None
    error_count: int = 0
    run_budget_usd: float | None = None
    created_at: datetime | None = None
    delivered_chunks: int = 0
    paused_until: datetime | None = None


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
        row["fold"],
        row["kind"],
        row["title"],
        row["condition"],
        row["language"],
        bool(row["use_web"]),
        row["interval_minutes"],
    )
    return Reminder(
        row["id"],
        row["user_id"],
        spec,
        datetime.fromtimestamp(row["due_at"], UTC),
        row["status"],
        row["revision"],
        row["thread_id"],
        datetime.fromtimestamp(row["expires_at"], UTC) if row["expires_at"] else None,
        datetime.fromtimestamp(row["last_run_at"], UTC) if row["last_run_at"] else None,
        row["last_outcome"],
        row["last_state"],
        row["generated_text"],
        row["generated_state"],
        row["error_count"],
        row["run_budget_usd"],
        datetime.fromtimestamp(row["created_at"], UTC) if row["created_at"] else None,
        row["delivered_chunks"],
        datetime.fromtimestamp(row["paused_until"], UTC)
        if row["paused_until"] is not None
        else None,
    )


def next_occurrence(spec: ReminderSpec, now: datetime) -> datetime | None:
    if spec.rule == "once":
        return None
    zone = resolve_timezone(spec.timezone)
    if spec.rule == "interval":
        assert spec.interval_minutes is not None
        start = localize_wall_time(spec.local_start, zone, spec.fold).astimezone(UTC)
        if start > now:
            return start
        interval = timedelta(minutes=spec.interval_minutes)
        return start + (1 + (now - start) // interval) * interval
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
            candidate = localize_wall_time(
                datetime.combine(day, target.time()), zone, fold=spec.fold or 0
            )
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

    def kind_allowed(self, kind: TaskKind, *, needs_web: bool = False) -> bool:
        return self.kind_error(kind, needs_web=needs_web) is None

    def kind_error(self, kind: TaskKind, *, needs_web: bool = False) -> str | None:
        if not self.settings.enable_reminders:
            return "disabled"
        if kind == "reminder":
            return None
        enabled = (
            self.settings.enable_scheduled_queries
            if kind == "query"
            else self.settings.enable_monitoring
        )
        if not enabled:
            return "kind_disabled"
        if (needs_web or kind == "monitor") and not self.settings.enable_web_search:
            return "web_disabled"
        if (
            not self.settings.scheduled_run_budget_usd
            or not self.settings.scheduled_daily_budget_usd
        ):
            return "budget_not_configured"
        return None

    async def preflight(self, user_id: int, spec: ReminderSpec, now: datetime) -> None:
        if not self.allowed(user_id):
            raise TaskError("disabled")
        self._values(spec, now)
        if spec.kind == "reminder":
            return
        if error := self.kind_error(spec.kind, needs_web=spec.needs_web):
            raise TaskError(error)
        cap = self.settings.scheduled_run_budget_usd
        assert cap is not None
        try:
            await self._repository.check_scheduled_cost(user_id, cap, self.settings)
        except SpendLimitError as exc:
            raise TaskError("budget") from exc

    def _values(
        self, spec: ReminderSpec, now: datetime
    ) -> tuple[str, str, str, str, str, int, int]:
        content = spec.content.strip()
        if (
            not 1 <= len(content) <= 600
            or spec.local_start.tzinfo is not None
            or any(ord(char) < 32 and char not in "\n\t" for char in content)
            or spec.rule not in RULES
            or not set(spec.weekdays) <= set(range(7))
            or bool(spec.weekdays) != (spec.rule == "weekdays")
            or (spec.rule == "weekdays" and spec.local_start.weekday() not in spec.weekdays)
            or ((spec.interval_minutes is not None) != (spec.rule == "interval"))
            or (spec.interval_minutes is not None and not 60 <= spec.interval_minutes <= 10080)
        ):
            raise TaskError("invalid_spec")
        if spec.kind != "reminder" and (
            spec.rule == "once"
            or not spec.title.strip()
            or len(spec.title) > 100
            or len(spec.condition) > 600
            or (spec.kind == "monitor" and not spec.condition.strip())
        ):
            raise TaskError("invalid_spec")
        if not now.year - 1 <= spec.local_start.year <= now.year + 2:
            raise TaskError("future_date")
        try:
            zone = resolve_timezone(spec.timezone)
            due = localize_wall_time(spec.local_start, zone, spec.fold).astimezone(UTC)
        except (ValueError, ZoneInfoNotFoundError) as exc:
            raise TaskError("ambiguous_time") from exc
        if not now < due <= now + timedelta(days=366):
            raise TaskError("future_date")
        if spec.kind != "reminder":
            following = next_occurrence(spec, due)
            if following and following - due < timedelta(
                minutes=self.settings.scheduled_min_interval_minutes
            ):
                raise TaskError("interval")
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
        confirmed: bool = False,
        creation_key: str | None = None,
        context_generation: str | None = None,
    ) -> Reminder:
        if spec.kind != "reminder" and not confirmed:
            raise TaskError("confirmation")
        await self.preflight(user_id, spec, now)
        values = self._values(spec, now)
        expiry = (
            int((now + timedelta(days=self.settings.monitor_max_days)).timestamp())
            if spec.kind == "monitor"
            else None
        )
        if expiry is not None and values[-1] >= expiry:
            raise TaskError("expiry")
        async with self._repository._transaction() as db:
            thread_id = await self._validate_route(
                db,
                user_id,
                context_id,
                uses_web=spec.needs_web,
                generation=context_generation,
            )
            if creation_key is not None:
                previous = await db.execute_fetchall(
                    "SELECT * FROM reminders WHERE user_id=? AND creation_key=?",
                    (user_id, creation_key),
                )
                if saved := next(iter(previous), None):
                    return _read(saved)
            if message_id is not None and not await self._repository._claim_message(
                db, user_id, message_id, now, self.settings.dedup_retention_seconds
            ):
                raise TaskError("duplicate")
            total, own = next(
                iter(
                    await db.execute_fetchall(
                        """SELECT COUNT(*), COALESCE(SUM(user_id = ? AND kind = ?), 0)
                           FROM reminders WHERE status IN ('pending', 'leased', 'paused')""",
                        (user_id, spec.kind),
                    )
                )
            )
            limits = {
                "reminder": self.settings.max_active_reminders_per_user,
                "query": self.settings.max_scheduled_queries_per_user,
                "monitor": self.settings.max_monitors_per_user,
            }
            if total >= self.settings.max_active_reminders or own >= limits[spec.kind]:
                raise TaskError("limit")
            (row,) = await db.execute_fetchall(
                """INSERT INTO reminders
                   (id, user_id, content, local_start, timezone, rule, weekdays, due_at,
                    available_at, status, updated_at, kind, title, condition, fold, thread_id,
                    expires_at, run_budget_usd, language, use_web, created_at, interval_minutes,
                    creation_key)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending',
                           ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   RETURNING *""",
                (
                    uuid4().hex,
                    user_id,
                    *values,
                    int(now.timestamp()),
                    spec.kind,
                    spec.title,
                    spec.condition,
                    spec.fold,
                    thread_id,
                    expiry,
                    self.settings.scheduled_run_budget_usd if spec.kind != "reminder" else None,
                    spec.language,
                    spec.needs_web,
                    int(now.timestamp()),
                    spec.interval_minutes,
                    creation_key,
                ),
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

    async def list_reminders(
        self,
        user_id: int,
        *,
        include_disabled: bool = False,
    ) -> list[Reminder]:
        if not self.allowed(user_id) and not include_disabled:
            return []
        async with self._repository._connection() as db:
            rows = await db.execute_fetchall(
                """SELECT * FROM reminders WHERE user_id = ?
                   ORDER BY CASE status WHEN 'pending' THEN 0 WHEN 'leased' THEN 0
                       WHEN 'paused' THEN 1 ELSE 2 END, updated_at DESC, id LIMIT 60""",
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
        confirmed: bool = False,
        context_generation: str | None = None,
    ) -> Reminder | None:
        if not self.allowed(user_id):
            return None
        if spec.kind != "reminder" and not confirmed:
            raise TaskError("confirmation")
        await self.preflight(user_id, spec, now)
        values = self._values(spec, now)
        async with self._repository._transaction() as db:
            await self._validate_route(
                db,
                user_id,
                context_id,
                uses_web=spec.needs_web,
                generation=context_generation,
            )
            current = await db.execute_fetchall(
                "SELECT paused_until FROM reminders WHERE user_id=? AND id=? AND revision=?",
                (user_id, reminder_id, revision),
            )
            row = next(iter(current), None)
            if (
                row is not None
                and row["paused_until"] is not None
                and values[-1] < row["paused_until"]
            ):
                following = next_occurrence(
                    spec,
                    datetime.fromtimestamp(row["paused_until"] - 1, UTC),
                )
                if following is None:
                    raise TaskError("future_date")
                due = int(following.timestamp())
                content, start, zone, rule, weekdays, _, _ = values
                values = (content, start, zone, rule, weekdays, due, due)
            rows = await db.execute_fetchall(
                """UPDATE reminders SET content=?, local_start=?, timezone=?, rule=?, weekdays=?,
                   due_at=?, available_at=?, attempts=0, revision=revision+1, updated_at=?,
                   title=?, condition=?, fold=?, use_web=?, interval_minutes=?,
                   generated_text=NULL, generated_state=NULL,
                   generation_started=0, delivered_chunks=0,
                   last_state=CASE WHEN content=? AND condition=? THEN last_state END
                   WHERE user_id=? AND id=? AND revision=? AND kind=?
                   AND status IN ('pending', 'paused') AND (expires_at IS NULL OR expires_at > ?)
                   RETURNING *""",
                (
                    *values,
                    int(now.timestamp()),
                    spec.title,
                    spec.condition,
                    spec.fold,
                    spec.needs_web,
                    spec.interval_minutes,
                    values[0],
                    spec.condition,
                    user_id,
                    reminder_id,
                    revision,
                    spec.kind,
                    values[-1],
                ),
            )
        row = next(iter(rows), None)
        return _read(row) if row is not None else None

    @staticmethod
    async def _validate_route(
        db: aiosqlite.Connection,
        user_id: int,
        context_id: int | None,
        *,
        uses_web: bool = False,
        generation: str | None = None,
    ) -> int | None:
        if context_id is None:
            return None
        rows = await db.execute_fetchall(
            """SELECT thread_id, search FROM conversation_routes WHERE context_id = ?
               AND telegram_chat_id = ? AND owner_id = 0 AND ttl_seconds IS NOT 0
               AND (? IS NULL OR EXISTS (SELECT 1 FROM chats WHERE chat_id=? AND generation=?))""",
            (context_id, user_id, generation, context_id, generation),
        )
        row = next(iter(rows), None)
        if row is None or (uses_web and row["search"] == "off"):
            raise TaskError("private_or_search")
        return int(row["thread_id"])

    async def cancel_reminder(
        self,
        user_id: int,
        reminder_id: str,
        revision: int,
        *,
        context_id: int | None = None,
        context_generation: str | None = None,
    ) -> bool:
        if not self.allowed(user_id):
            return False
        async with self._repository._transaction() as db:
            await self._validate_route(db, user_id, context_id, generation=context_generation)
            cursor = await db.execute(
                """DELETE FROM reminders WHERE user_id=? AND id=? AND revision=?
                   AND status IN ('pending', 'leased', 'paused')""",
                (user_id, reminder_id, revision),
            )
            return bool(cursor.rowcount)

    async def set_paused(
        self,
        job: Reminder,
        paused: bool,
        now: datetime,
        *,
        until: datetime | None = None,
        context_id: int | None = None,
        context_generation: str | None = None,
    ) -> bool:
        if not self.allowed(job.user_id):
            return False
        due = job.due
        if until is not None and (not paused or not now < until <= now + timedelta(days=366)):
            raise TaskError("future_date")
        if not paused:
            if error := self.kind_error(job.spec.kind, needs_web=job.spec.needs_web):
                raise TaskError(error)
        moving_past_due = (not paused and due <= now) or (until is not None and due < until)
        restarting_rule = not paused and job.paused_until is not None and job.spec.rule != "once"
        if moving_past_due or restarting_rule:
            earliest = until - timedelta(seconds=1) if until else now
            following = next_occurrence(job.spec, earliest)
            if following is None:
                raise TaskError("future_date")
            due = following
        if (not paused or until is not None) and job.expires_at and due >= job.expires_at:
            raise TaskError("expiry")
        async with self._repository._transaction() as db:
            await self._validate_route(
                db,
                job.user_id,
                context_id,
                generation=context_generation,
                uses_web=not paused and job.spec.needs_web,
            )
            cursor = await db.execute(
                """UPDATE reminders SET status=?, due_at=?, available_at=?, paused_until=?,
                   revision=revision+1,
                   attempts=0, lease_token=NULL, updated_at=?, generated_text=NULL,
                   generated_state=NULL, delivered_chunks=0,
                   generation_started=CASE WHEN due_at=? THEN generation_started ELSE 0 END
                   WHERE user_id=? AND id=? AND revision=? AND
                     ((? AND status IN ('pending', 'leased')) OR (NOT ? AND status='paused'))""",
                (
                    "paused" if paused else "pending",
                    int(due.timestamp()),
                    int(due.timestamp()),
                    int(until.timestamp()) if until is not None else None,
                    int(now.timestamp()),
                    int(due.timestamp()),
                    job.user_id,
                    job.id,
                    job.revision,
                    paused,
                    paused,
                ),
            )
            return bool(cursor.rowcount)

    async def permitted_at_runtime(self, job: Reminder) -> bool:
        if not (
            self.allowed(job.user_id)
            and self.kind_allowed(job.spec.kind, needs_web=job.spec.needs_web)
        ):
            return False
        if job.thread_id is None:
            return True
        async with self._repository._connection() as db:
            rows = await db.execute_fetchall(
                """SELECT ttl_seconds, search FROM conversation_routes
                   WHERE telegram_chat_id=? AND thread_id=? AND owner_id=0""",
                (job.user_id, job.thread_id),
            )
        row = next(iter(rows), None)
        return bool(
            row and row["ttl_seconds"] != 0 and (not job.spec.needs_web or row["search"] != "off")
        )

    async def stage_result(
        self,
        lease: Lease,
        now: datetime,
        text: str,
        state: str | None,
    ) -> bool:
        async with self._repository._transaction() as db:
            cursor = await db.execute(
                """UPDATE reminders SET generated_text=?, generated_state=?
                   WHERE id=? AND lease_token=? AND lease_until>?""",
                (text, state, lease.reminder.id, lease.token, int(now.timestamp())),
            )
            return bool(cursor.rowcount)

    async def begin_generation(self, lease: Lease, now: datetime) -> bool:
        """Only one budgeted generation request may run per scheduled occurrence."""
        async with self._repository._transaction() as db:
            cursor = await db.execute(
                """UPDATE reminders SET generation_started=1
                   WHERE id=? AND lease_token=? AND lease_until>?
                   AND generation_started=0 AND generated_text IS NULL""",
                (lease.reminder.id, lease.token, int(now.timestamp())),
            )
            return bool(cursor.rowcount)

    async def record_chunk_delivery(self, lease: Lease, now: datetime) -> bool:
        async with self._repository._transaction() as db:
            cursor = await db.execute(
                """UPDATE reminders SET delivered_chunks=delivered_chunks+1
                   WHERE id=? AND lease_token=? AND lease_until>?""",
                (lease.reminder.id, lease.token, int(now.timestamp())),
            )
            return bool(cursor.rowcount)

    async def claim(self, now: datetime) -> list[Lease]:
        if not self.settings.enable_reminders:
            return []
        epoch = int(now.timestamp())
        leases = []
        async with self._repository._transaction() as db:
            await db.execute(
                """UPDATE reminders SET status='expired', revision=revision+1, updated_at=?,
                   lease_token=NULL, generated_text=NULL, generated_state=NULL
                   WHERE expires_at <= ? AND status IN ('pending', 'paused', 'leased')""",
                (epoch, epoch),
            )
            await db.execute(
                """UPDATE reminders SET status='pending', paused_until=NULL, revision=revision+1,
                   updated_at=? WHERE status='paused' AND paused_until<=?""",
                (epoch, epoch),
            )
            (in_flight,) = next(
                iter(
                    await db.execute_fetchall(
                        "SELECT COUNT(*) FROM reminders WHERE lease_until > ?",
                        (epoch,),
                    )
                )
            )
            capacity = self.settings.scheduler_max_concurrent_jobs - in_flight
            if capacity <= 0:
                return []
            rows = await db.execute_fetchall(
                """SELECT * FROM reminders WHERE (status='pending' AND available_at <= ?
                       AND COALESCE(lease_until, 0) <= ?)
                   OR (status='leased' AND lease_until <= ?)
                   ORDER BY due_at < ?, attempts >= ?, due_at LIMIT ?""",
                (
                    epoch,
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
                        (
                            token,
                            epoch
                            + (
                                LEASE_SECONDS
                                if reminder.spec.kind == "reminder"
                                else PAID_LEASE_SECONDS
                            ),
                            reminder.id,
                        ),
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
            if outcome in {"cancelled", "paused"}
            else next_occurrence(reminder.spec, max(now, reminder.due))
        )
        status = "pending" if due else outcome
        if due is not None and reminder.expires_at is not None and due >= reminder.expires_at:
            due, status = None, "expired"
        epoch = int(now.timestamp())
        next_due = int(due.timestamp()) if due else int(reminder.due.timestamp())
        await db.execute(
            """UPDATE reminders SET status=?, due_at=?, available_at=?, attempts=0,
               lease_token=NULL, lease_until=NULL, updated_at=?, revision=revision+1,
               last_run_at=CASE WHEN ? NOT IN ('missed', 'expired') THEN ? ELSE last_run_at END,
               last_outcome=?, error_count=error_count+?,
               last_state=CASE WHEN ? IN ('sent', 'quiet')
                  THEN COALESCE(generated_state, last_state) ELSE last_state END,
               generated_text=NULL, generated_state=NULL, generation_started=0,
               delivered_chunks=0 WHERE id=?""",
            (
                status,
                next_due,
                next_due,
                epoch,
                outcome,
                epoch,
                outcome,
                int(outcome in {"failed", "budget"}),
                outcome,
                reminder.id,
            ),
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
