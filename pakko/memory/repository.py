import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

import aiosqlite

from pakko.config import Settings
from pakko.request import RateLimitError, SpendLimitError, operation_deadline

if TYPE_CHECKING:
    from pakko.llm.client import LLMUsage


MIGRATIONS = (
    (
        """CREATE TABLE IF NOT EXISTS chats (
            chat_id INTEGER PRIMARY KEY, summary TEXT,
            created_at TEXT NOT NULL, last_activity_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content TEXT NOT NULL, created_at TEXT NOT NULL,
            FOREIGN KEY(chat_id) REFERENCES chats(chat_id) ON DELETE CASCADE
        )""",
        "CREATE INDEX IF NOT EXISTS idx_messages_chat_id_id ON messages(chat_id, id)",
        "ALTER TABLE chats ADD COLUMN generation TEXT NOT NULL DEFAULT 'legacy'",
        "ALTER TABLE chats ADD COLUMN summary_revision INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE chats ADD COLUMN summary_updated_at TEXT",
        "UPDATE chats SET summary_updated_at = last_activity_at WHERE summary IS NOT NULL",
        "CREATE INDEX idx_chats_activity ON chats(last_activity_at)",
        "CREATE INDEX idx_chats_summary_age ON chats(summary_updated_at)",
        "CREATE INDEX idx_messages_age ON messages(created_at)",
    ),
    (
        """CREATE TABLE processed_messages (
            chat_id INTEGER NOT NULL, message_id INTEGER NOT NULL, expires_at TEXT NOT NULL,
            PRIMARY KEY (chat_id, message_id)
        ) WITHOUT ROWID""",
        "CREATE INDEX idx_processed_expiry ON processed_messages(expires_at)",
        """CREATE TABLE request_events (
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, chat_id INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )""",
        "CREATE INDEX idx_rate_user ON request_events(user_id, created_at)",
        "CREATE INDEX idx_rate_chat ON request_events(chat_id, created_at)",
        "CREATE INDEX idx_rate_expiry ON request_events(created_at)",
        """CREATE TABLE llm_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, created_at TEXT NOT NULL,
            cost_microusd INTEGER NOT NULL CHECK(cost_microusd >= 0),
            input_tokens INTEGER, output_tokens INTEGER, cached_tokens INTEGER,
            cache_write_tokens INTEGER,
            reasoning_tokens INTEGER, search_calls INTEGER, billable_searches INTEGER
        )""",
        "CREATE INDEX idx_cost_period ON llm_attempts(created_at)",
        "CREATE INDEX idx_cost_user ON llm_attempts(user_id, created_at)",
    ),
)


@dataclass(slots=True)
class MessageRecord:
    role: str
    content: str
    created_at: datetime
    id: int = 0


@dataclass(slots=True)
class ChatContext:
    chat_id: int
    summary: str | None
    last_activity_at: datetime
    messages: list[MessageRecord]
    generation: str = ""


@dataclass(slots=True)
class ChatStatus:
    chat_id: int
    summary_chars: int
    message_count: int
    last_activity_at: datetime | None


@dataclass(slots=True)
class SummarySnapshot:
    chat_id: int
    generation: str
    revision: int
    summary: str | None
    messages: list[MessageRecord]


class SQLiteMemoryRepository:
    def __init__(self, database_path: Path, busy_timeout_seconds: float = 2) -> None:
        self._database_path = database_path
        self._busy_timeout = busy_timeout_seconds

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[aiosqlite.Connection]:
        timeout = self._busy_timeout
        deadline = operation_deadline.get()
        if deadline is not None:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Request deadline exceeded before SQLite access")
            # Cancelling the coroutine does not stop SQLite's busy handler on its worker thread.
            timeout = min(timeout, remaining)
        async with aiosqlite.connect(
            self._database_path, timeout=timeout, isolation_level=None
        ) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("PRAGMA foreign_keys=ON")
            await db.execute("PRAGMA secure_delete=ON")
            yield db

    @asynccontextmanager
    async def _transaction(self, *, write: bool = True) -> AsyncIterator[aiosqlite.Connection]:
        async with self._connection() as db:
            await db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield db
                await db.commit()
            except BaseException:
                await db.rollback()
                raise

    async def init(self) -> None:
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        async with self._connection() as db:
            await db.execute_fetchall("PRAGMA journal_mode=WAL")
        async with self._transaction() as db:
            version = int(next(iter(await db.execute_fetchall("PRAGMA user_version")))[0])
            if version > len(MIGRATIONS):
                raise RuntimeError("SQLite schema is newer than this application")
            for index in range(version, len(MIGRATIONS)):
                for sql in MIGRATIONS[index]:
                    await db.execute(sql)
                await db.execute(f"PRAGMA user_version={index + 1}")

    @staticmethod
    async def _ensure_chat(db: aiosqlite.Connection, chat_id: int, now: str) -> None:
        await db.execute(
            """INSERT INTO chats(chat_id, generation, created_at, last_activity_at)
               VALUES (?, ?, ?, ?) ON CONFLICT(chat_id) DO NOTHING""",
            (chat_id, uuid4().hex, now, now),
        )

    async def get_context(self, chat_id: int, recent_limit: int) -> ChatContext:
        async with self._transaction(write=False) as db:
            context = await self._read_context(db, chat_id, recent_limit)
            if context is not None:
                return context
        async with self._transaction() as db:
            await self._ensure_chat(db, chat_id, self._now().isoformat())
            context = await self._read_context(db, chat_id, recent_limit)
            if context is None:
                raise RuntimeError("SQLite context missing after insert")
            return context

    async def _read_context(
        self, db: aiosqlite.Connection, chat_id: int, limit: int
    ) -> ChatContext | None:
        rows = await db.execute_fetchall(
            "SELECT summary, last_activity_at, generation FROM chats WHERE chat_id = ?", (chat_id,)
        )
        chat = next(iter(rows), None)
        if chat is None:
            return None
        messages = list(
            await db.execute_fetchall(
                """SELECT id, role, content, created_at FROM messages
               WHERE chat_id = ? ORDER BY id DESC LIMIT ?""",
                (chat_id, limit),
            )
        )
        return ChatContext(
            chat_id,
            chat["summary"],
            self._parse_dt(chat["last_activity_at"]),
            [self._message(row) for row in reversed(messages)],
            chat["generation"],
        )

    async def list_messages(self, chat_id: int) -> list[MessageRecord]:
        return (await self.get_context(chat_id, -1)).messages

    async def append_exchange(
        self, chat_id: int, user_text: str, assistant_text: str, generation: str | None = None
    ) -> bool:
        now = self._now().isoformat()
        async with self._transaction() as db:
            if generation is None:
                await self._ensure_chat(db, chat_id, now)
            cursor = await db.execute(
                """UPDATE chats SET last_activity_at = ?
                   WHERE chat_id = ? AND (? IS NULL OR generation = ?)""",
                (now, chat_id, generation, generation),
            )
            if cursor.rowcount != 1:
                return False
            await db.executemany(
                "INSERT INTO messages(chat_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                ((chat_id, "user", user_text, now), (chat_id, "assistant", assistant_text, now)),
            )
            return True

    async def is_current(self, chat_id: int, generation: str) -> bool:
        async with self._connection() as db:
            return bool(
                await db.execute_fetchall(
                    "SELECT 1 FROM chats WHERE chat_id = ? AND generation = ?",
                    (chat_id, generation),
                )
            )

    async def clear_chat(
        self,
        chat_id: int,
        generation: str | None = None,
        *,
        message_id: int = 0,
        dedup_seconds: int = 0,
    ) -> bool:
        async with self._transaction() as db:
            if not await self._claim_message(db, chat_id, message_id, self._now(), dedup_seconds):
                return False
            await db.execute(
                "DELETE FROM chats WHERE chat_id = ? AND (? IS NULL OR generation = ?)",
                (chat_id, generation, generation),
            )
            return True

    async def summary_snapshot(
        self,
        chat_id: int,
        minimum: int,
        keep: int,
        *,
        max_message_bytes: int = 272_000,
        token_threshold: int | None = None,
        keep_pairs: bool = False,
    ) -> SummarySnapshot | None:
        async with self._transaction(write=False) as db:
            chats = await db.execute_fetchall(
                "SELECT generation, summary_revision, summary FROM chats WHERE chat_id = ?",
                (chat_id,),
            )
            chat = next(iter(chats), None)
            if chat is None:
                return None
            enough = await db.execute_fetchall(
                "SELECT 1 FROM messages WHERE chat_id = ? LIMIT 1 OFFSET ?", (chat_id, minimum - 1)
            )
            if not enough:
                if token_threshold is None:
                    return None
                size = await db.execute_fetchall(
                    """SELECT COALESCE(SUM(LENGTH(CAST(content AS BLOB)) + 32), 0)
                       FROM messages WHERE chat_id = ?""",
                    (chat_id,),
                )
                if next(iter(size))[0] < token_threshold:
                    return None
                keep = 2
            if keep_pairs:
                # Rank all eligible rows before discarding oversized pairs, so a dropped row
                # cannot pair a user message with the answer to another turn.
                messages = await db.execute_fetchall(
                    """WITH earlier AS (
                         SELECT id, role, content, created_at,
                           LEAD(id) OVER turns AS next_id, LEAD(role) OVER turns AS next_role,
                           LEAD(LENGTH(CAST(content AS BLOB))) OVER turns AS next_bytes
                         FROM messages
                         WHERE chat_id = ? AND id < (
                           SELECT id FROM messages WHERE chat_id = ? ORDER BY id DESC
                           LIMIT 1 OFFSET ?
                         )
                         WINDOW turns AS (ORDER BY id)
                       ), pairs AS (
                         SELECT id, next_id FROM earlier
                         WHERE role = 'user' AND next_role = 'assistant'
                           AND LENGTH(CAST(content AS BLOB)) + next_bytes <= ?
                         ORDER BY id LIMIT ?
                       )
                       SELECT id, role, content, created_at FROM earlier
                       WHERE id IN (SELECT id FROM pairs UNION ALL SELECT next_id FROM pairs)
                       ORDER BY id""",
                    (chat_id, chat_id, keep + keep % 2 - 1, max_message_bytes, minimum // 2),
                )
            else:
                messages = await db.execute_fetchall(
                    """SELECT id, role, content, created_at FROM messages
                       WHERE chat_id = ? AND id < (
                         SELECT id FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT 1 OFFSET ?
                       ) AND LENGTH(CAST(content AS BLOB)) <= ? ORDER BY id LIMIT ?""",
                    (chat_id, chat_id, keep - 1, max_message_bytes, minimum),
                )
        return SummarySnapshot(
            chat_id,
            chat["generation"],
            chat["summary_revision"],
            chat["summary"],
            [self._message(message) for message in messages],
        )

    async def commit_summary(self, snapshot: SummarySnapshot, summary: str) -> bool:
        if not snapshot.messages or not summary.strip():
            return False
        ids = tuple(message.id for message in snapshot.messages)
        placeholders = ",".join("?" for _ in ids)
        async with self._transaction() as db:
            rows = await db.execute_fetchall(
                f"SELECT id FROM messages WHERE chat_id = ? AND id IN ({placeholders}) ORDER BY id",
                (snapshot.chat_id, *ids),
            )
            if tuple(row[0] for row in rows) != ids:
                return False
            cursor = await db.execute(
                """UPDATE chats SET summary = ?, summary_updated_at = ?,
                          summary_revision = summary_revision + 1
                   WHERE chat_id = ? AND generation = ? AND summary_revision = ?""",
                (
                    summary,
                    self._now().isoformat(),
                    snapshot.chat_id,
                    snapshot.generation,
                    snapshot.revision,
                ),
            )
            if cursor.rowcount != 1:
                return False
            await db.execute(
                f"DELETE FROM messages WHERE chat_id = ? AND id IN ({placeholders})",
                (snapshot.chat_id, *ids),
            )
            return True

    async def status(self, chat_id: int) -> ChatStatus:
        async with self._connection() as db:
            rows = await db.execute_fetchall(
                """SELECT LENGTH(COALESCE(summary, '')) AS summary_chars, last_activity_at,
                   (SELECT COUNT(*) FROM messages WHERE chat_id = ?) AS message_count
                   FROM chats WHERE chat_id = ?""",
                (chat_id, chat_id),
            )
        row = next(iter(rows), None)
        if row is None:
            return ChatStatus(chat_id, 0, 0, None)
        return ChatStatus(
            chat_id,
            row["summary_chars"],
            row["message_count"],
            self._parse_dt(row["last_activity_at"]),
        )

    async def admit_message(
        self, chat_id: int, message_id: int, user_id: int, settings: Settings
    ) -> bool:
        async with self._transaction() as db:
            now = self._now()
            now_iso = now.isoformat()
            minute = (now - timedelta(minutes=1)).isoformat()
            day = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
            if not await self._claim_message(
                db, chat_id, message_id, now, settings.dedup_retention_seconds
            ):
                return False
            counts = await db.execute_fetchall(
                """SELECT
                       (SELECT COUNT(*) FROM request_events WHERE user_id = ? AND created_at > ?),
                       (SELECT COUNT(*) FROM request_events WHERE user_id = ? AND created_at >= ?),
                       (SELECT COUNT(*) FROM request_events WHERE chat_id = ? AND created_at > ?)
                """,
                (user_id, minute, user_id, day, chat_id, minute),
            )
            user_minute, user_day, chat_minute = next(iter(counts))
            if (
                user_minute >= settings.user_requests_per_minute
                or user_day >= settings.user_requests_per_day
                or chat_minute >= settings.chat_requests_per_minute
            ):
                raise RateLimitError()
            await db.execute(
                "INSERT INTO request_events(user_id, chat_id, created_at) VALUES (?, ?, ?)",
                (user_id, chat_id, now_iso),
            )
            return True

    @staticmethod
    async def _claim_message(
        db: aiosqlite.Connection, chat_id: int, message_id: int, now: datetime, dedup_seconds: int
    ) -> bool:
        if message_id <= 0:
            return True
        expires = (now + timedelta(seconds=dedup_seconds)).isoformat()
        cursor = await db.execute(
            """INSERT INTO processed_messages(chat_id, message_id, expires_at) VALUES (?, ?, ?)
               ON CONFLICT(chat_id, message_id) DO UPDATE SET expires_at = excluded.expires_at
               WHERE processed_messages.expires_at <= ?""",
            (chat_id, message_id, expires, now.isoformat()),
        )
        return cursor.rowcount == 1

    async def reserve_cost(
        self, user_id: int | None, estimate_usd: float, settings: Settings
    ) -> int:
        units = math.ceil(estimate_usd * 1_000_000)
        async with self._transaction() as db:
            now = self._now()
            day = now.replace(hour=0, minute=0, second=0, microsecond=0)
            month = day.replace(day=1)
            checks = (
                (settings.global_monthly_budget_usd, month, None),
                (settings.global_daily_budget_usd, day, None),
                (settings.user_daily_budget_usd if user_id is not None else None, day, user_id),
            )
            for limit, period, owner in checks:
                if limit is None:
                    continue
                sql = (
                    "SELECT COALESCE(SUM(cost_microusd), 0) FROM llm_attempts WHERE created_at >= ?"
                )
                params: tuple[str | int, ...] = (period.isoformat(),)
                if owner is not None:
                    sql += " AND user_id = ?"
                    params += (owner,)
                used = next(iter(await db.execute_fetchall(sql, params)))[0]
                if used + units > math.floor(limit * 1_000_000):
                    raise SpendLimitError()
            cursor = await db.execute(
                "INSERT INTO llm_attempts(user_id, created_at, cost_microusd) VALUES (?, ?, ?)",
                (user_id, now.isoformat(), units),
            )
            assert cursor.lastrowid is not None
            return cursor.lastrowid

    async def settle_cost(self, reservation: int, usage: "LLMUsage") -> None:
        async with self._connection() as db:
            await db.execute(
                """UPDATE llm_attempts SET cost_microusd = ?, input_tokens = ?, output_tokens = ?,
                       cached_tokens = ?, cache_write_tokens = ?, reasoning_tokens = ?,
                       search_calls = ?, billable_searches = ? WHERE id = ?""",
                (
                    math.ceil(usage.estimated_cost_usd * 1_000_000),
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.cached_input_tokens,
                    usage.cache_write_tokens,
                    usage.reasoning_tokens,
                    usage.web_search_calls,
                    usage.billable_web_searches,
                    reservation,
                ),
            )

    async def cleanup(self, settings: Settings, active_chats: tuple[int, ...] = ()) -> None:
        now = self._now()

        def cutoff(seconds: int) -> str:
            return (now - timedelta(seconds=seconds)).isoformat()

        inactive = (
            f" AND chat_id NOT IN ({','.join('?' for _ in active_chats)})" if active_chats else ""
        )
        async with self._transaction() as db:
            await db.execute(
                "DELETE FROM chats WHERE last_activity_at <= ?" + inactive,
                (cutoff(settings.context_ttl_seconds), *active_chats),
            )
            await db.execute(
                "DELETE FROM messages WHERE created_at <= ?" + inactive,
                (cutoff(settings.message_retention_seconds), *active_chats),
            )
            await db.execute(
                """UPDATE chats SET summary = NULL, summary_updated_at = NULL,
                       summary_revision = summary_revision + 1 WHERE summary_updated_at <= ?"""
                + inactive,
                (cutoff(settings.summary_retention_seconds), *active_chats),
            )
            await db.execute(
                "DELETE FROM processed_messages WHERE expires_at <= ?", (now.isoformat(),)
            )
            await db.execute(
                "DELETE FROM request_events WHERE created_at <= ?",
                (cutoff(settings.technical_retention_seconds),),
            )
            await db.execute(
                "DELETE FROM llm_attempts WHERE created_at <= ?",
                (cutoff(settings.financial_retention_seconds),),
            )

    @classmethod
    def _message(cls, row: aiosqlite.Row) -> MessageRecord:
        return MessageRecord(
            row["role"], row["content"], cls._parse_dt(row["created_at"]), row["id"]
        )

    @staticmethod
    def _parse_dt(value: str) -> datetime:
        parsed = datetime.fromisoformat(value)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)
