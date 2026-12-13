import asyncio
import json
import logging
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from sqlite3 import Error as SQLiteError
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

import aiosqlite

from pakko.analytics import ProductEvent
from pakko.config import Settings
from pakko.documents import MAX_RETAINED_DOCUMENT_BYTES, DocumentSnapshot
from pakko.request import RateLimitError, SpendLimitError, operation_deadline, request_id

if TYPE_CHECKING:
    from pakko.llm.client import LLMUsage

logger = logging.getLogger(__name__)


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
    (
        """CREATE TABLE conversation_routes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            telegram_chat_id INTEGER NOT NULL,
            thread_id INTEGER NOT NULL,
            owner_id INTEGER NOT NULL,
            legacy_private INTEGER NOT NULL DEFAULT 0,
            context_id INTEGER GENERATED ALWAYS AS (
                CASE WHEN legacy_private = 1 THEN telegram_chat_id
                     ELSE -4503599627370496 - id END
            ) STORED UNIQUE,
            ttl_seconds INTEGER,
            search TEXT NOT NULL DEFAULT 'auto',
            detail TEXT NOT NULL DEFAULT 'auto',
            language TEXT,
            streaming INTEGER NOT NULL DEFAULT 1,
            rich INTEGER NOT NULL DEFAULT 1,
            UNIQUE(telegram_chat_id, thread_id, owner_id)
        )""",
        "ALTER TABLE llm_attempts ADD COLUMN operation TEXT NOT NULL DEFAULT 'responses'",
        """CREATE TABLE processed_albums (
            chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL, user_id INTEGER NOT NULL,
            album_id TEXT NOT NULL, expires_at TEXT NOT NULL,
            PRIMARY KEY (chat_id, thread_id, user_id, album_id)
        ) WITHOUT ROWID""",
        "CREATE INDEX idx_album_expiry ON processed_albums(expires_at)",
        """CREATE TABLE answer_links (
            link_id TEXT PRIMARY KEY, context_id INTEGER NOT NULL, generation TEXT NOT NULL,
            telegram_chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL, telegram_ids TEXT NOT NULL,
            keyboard_message_id INTEGER NOT NULL,
            user_message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
            assistant_message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL, expires_at TEXT NOT NULL, actions TEXT NOT NULL,
            sources TEXT NOT NULL, consulted TEXT NOT NULL, model TEXT NOT NULL,
            prompt TEXT NOT NULL, profile TEXT NOT NULL, searched INTEGER NOT NULL,
            verified INTEGER NOT NULL
        )""",
        "CREATE INDEX idx_links_lookup ON answer_links(context_id, user_id, created_at)",
        "CREATE INDEX idx_links_expiry ON answer_links(expires_at)",
        "CREATE INDEX idx_links_user_message ON answer_links(user_message_id)",
        "CREATE INDEX idx_links_assistant_message ON answer_links(assistant_message_id)",
        """CREATE TABLE answer_receipts (
            context_id INTEGER NOT NULL REFERENCES chats(chat_id) ON DELETE CASCADE,
            assistant_message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL, telegram_message_id INTEGER NOT NULL,
            PRIMARY KEY (context_id, telegram_message_id)
        ) WITHOUT ROWID""",
        "CREATE INDEX idx_receipt_message ON answer_receipts(assistant_message_id)",
        """CREATE TABLE answer_action_claims (
            link_id TEXT NOT NULL REFERENCES answer_links(link_id) ON DELETE CASCADE,
            action TEXT NOT NULL, PRIMARY KEY (link_id, action)
        ) WITHOUT ROWID""",
        """CREATE TABLE answer_feedback (
            link_id TEXT NOT NULL REFERENCES answer_links(link_id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL, rating TEXT NOT NULL, rated_at TEXT NOT NULL,
            PRIMARY KEY (link_id, user_id)
        ) WITHOUT ROWID""",
    ),
    (
        "ALTER TABLE conversation_routes ADD COLUMN timezone TEXT",
        "ALTER TABLE request_events ADD COLUMN research INTEGER NOT NULL DEFAULT 0",
        """CREATE INDEX idx_research_events_user_created ON request_events(user_id, created_at)
           WHERE research = 1""",
        """CREATE TABLE recent_documents (
            context_id INTEGER NOT NULL REFERENCES chats(chat_id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL, generation TEXT NOT NULL, filename TEXT NOT NULL,
            mime TEXT NOT NULL, data BLOB NOT NULL, received_at TEXT NOT NULL,
            expires_at TEXT NOT NULL, PRIMARY KEY (context_id, user_id)
        ) WITHOUT ROWID""",
        "CREATE INDEX idx_document_expiry ON recent_documents(expires_at)",
    ),
    (
        "ALTER TABLE messages ADD COLUMN memory_source_id INTEGER",
        "ALTER TABLE messages ADD COLUMN memory_source_version INTEGER",
        """CREATE TABLE personal_memory_state (
            user_id INTEGER PRIMARY KEY,
            mode TEXT NOT NULL CHECK(mode IN ('off', 'explicit', 'automatic')),
            version INTEGER NOT NULL DEFAULT 0,
            last_extraction_at TEXT
        )""",
        """CREATE TABLE personal_memory (
            id TEXT PRIMARY KEY, user_id INTEGER NOT NULL
                REFERENCES personal_memory_state(user_id) ON DELETE CASCADE,
            category TEXT NOT NULL, subject TEXT NOT NULL, content TEXT NOT NULL,
            origin TEXT NOT NULL, project TEXT, status TEXT NOT NULL,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, confirmed_at TEXT,
            expires_at TEXT, revision INTEGER NOT NULL, change_reason TEXT NOT NULL,
            UNIQUE(user_id, subject)
        )""",
        "CREATE INDEX idx_personal_memory_expiry ON personal_memory(expires_at)",
        """CREATE TABLE memory_exclusions (
            context_id INTEGER PRIMARY KEY REFERENCES chats(chat_id) ON DELETE CASCADE,
            generation TEXT NOT NULL
        )""",
        """CREATE TABLE guest_queries (
            query_digest TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created_at TEXT NOT NULL
        ) WITHOUT ROWID""",
        "CREATE INDEX idx_guest_queries_age ON guest_queries(created_at, user_id)",
        """CREATE TABLE reminders (
            id TEXT PRIMARY KEY, user_id INTEGER NOT NULL, content TEXT NOT NULL,
            local_start TEXT NOT NULL, timezone TEXT NOT NULL, rule TEXT NOT NULL,
            weekdays TEXT NOT NULL, due_at INTEGER NOT NULL, available_at INTEGER NOT NULL,
            status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
            lease_token TEXT, lease_until INTEGER, updated_at INTEGER NOT NULL,
            revision INTEGER NOT NULL DEFAULT 1
        )""",
        "CREATE INDEX idx_reminder_owner ON reminders(user_id, status)",
        "CREATE INDEX idx_reminder_due ON reminders(status, available_at, lease_until)",
        """CREATE TABLE product_events (
            id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, kind TEXT NOT NULL,
            user_id INTEGER, elapsed_ms INTEGER, request_key TEXT
        )""",
        "CREATE INDEX idx_product_events_time ON product_events(created_at)",
        "CREATE INDEX idx_product_events_request ON product_events(kind, request_key, created_at)",
    ),
    (
        "ALTER TABLE reminders ADD COLUMN kind TEXT NOT NULL DEFAULT 'reminder'",
        "ALTER TABLE reminders ADD COLUMN title TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE reminders ADD COLUMN condition TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE reminders ADD COLUMN fold INTEGER",
        "ALTER TABLE reminders ADD COLUMN thread_id INTEGER",
        "ALTER TABLE reminders ADD COLUMN expires_at INTEGER",
        "ALTER TABLE reminders ADD COLUMN last_run_at INTEGER",
        "ALTER TABLE reminders ADD COLUMN last_outcome TEXT",
        "ALTER TABLE reminders ADD COLUMN last_state TEXT",
        "ALTER TABLE reminders ADD COLUMN generated_text TEXT",
        "ALTER TABLE reminders ADD COLUMN generated_state TEXT",
        "ALTER TABLE reminders ADD COLUMN generation_started INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE reminders ADD COLUMN delivered_chunks INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE reminders ADD COLUMN error_count INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE reminders ADD COLUMN run_budget_usd REAL",
        "ALTER TABLE reminders ADD COLUMN language TEXT",
        "ALTER TABLE reminders ADD COLUMN use_web INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE reminders ADD COLUMN interval_minutes INTEGER",
        "ALTER TABLE reminders ADD COLUMN created_at INTEGER",
        "ALTER TABLE conversation_routes ADD COLUMN show_progress INTEGER NOT NULL DEFAULT 1",
        """CREATE TABLE user_preferences (
            user_id INTEGER PRIMARY KEY, language TEXT, timezone TEXT
        )""",
        """INSERT INTO user_preferences(user_id, language, timezone)
           SELECT telegram_chat_id,
                  CASE WHEN COUNT(DISTINCT language) = 1 THEN MAX(language) END,
                  CASE WHEN COUNT(DISTINCT timezone) = 1 THEN MAX(timezone) END
           FROM conversation_routes WHERE telegram_chat_id > 0 AND owner_id = 0
           GROUP BY telegram_chat_id
           HAVING COUNT(DISTINCT language) = 1 OR COUNT(DISTINCT timezone) = 1""",
        """UPDATE conversation_routes SET language = NULL WHERE owner_id = 0 AND EXISTS (
           SELECT 1 FROM user_preferences p WHERE p.user_id = telegram_chat_id
           AND p.language = conversation_routes.language)""",
        """UPDATE conversation_routes SET timezone = NULL WHERE owner_id = 0 AND EXISTS (
           SELECT 1 FROM user_preferences p WHERE p.user_id = telegram_chat_id
           AND p.timezone = conversation_routes.timezone)""",
    ),
    (
        "ALTER TABLE user_preferences ADD COLUMN detail TEXT",
        "ALTER TABLE user_preferences ADD COLUMN address TEXT",
        "ALTER TABLE reminders ADD COLUMN paused_until INTEGER",
        "ALTER TABLE reminders ADD COLUMN creation_key TEXT",
        "CREATE UNIQUE INDEX reminder_creation_key ON reminders(user_id, creation_key)",
        "CREATE INDEX reminder_timed_pause ON reminders(paused_until) WHERE status = 'paused'",
        """CREATE TABLE delivered_files (
            context_id INTEGER NOT NULL
                REFERENCES conversation_routes(context_id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL, generation TEXT NOT NULL, file_id TEXT NOT NULL,
            message_id INTEGER NOT NULL, expires_at TEXT NOT NULL,
            PRIMARY KEY (context_id, user_id)
        )""",
        "CREATE INDEX delivered_files_expiry ON delivered_files(expires_at)",
    ),
    (
        "ALTER TABLE messages ADD COLUMN public_search_owner INTEGER",
        "ALTER TABLE messages ADD COLUMN continues_public_search INTEGER NOT NULL DEFAULT 0",
    ),
    (
        "ALTER TABLE messages ADD COLUMN public_search_titles TEXT NOT NULL DEFAULT '[]'",
        "ALTER TABLE messages ADD COLUMN public_search_parent INTEGER",
        "ALTER TABLE messages ADD COLUMN public_search_spans TEXT",
    ),
    (
        "ALTER TABLE messages ADD COLUMN compacted INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE messages ADD COLUMN author_id INTEGER",
        "ALTER TABLE messages ADD COLUMN parent_answer INTEGER "
        "REFERENCES messages(id) ON DELETE SET NULL",
        "ALTER TABLE messages ADD COLUMN task TEXT NOT NULL DEFAULT ''",
        "ALTER TABLE messages ADD COLUMN outcome TEXT NOT NULL DEFAULT ''",
        "CREATE INDEX messages_active ON messages(chat_id, compacted, id)",
        "CREATE INDEX messages_parent ON messages(parent_answer)",
    ),
)


@dataclass(frozen=True, slots=True)
class TurnState:
    author_id: int | None = None
    parent_answer: int | None = None
    task: str = ""
    outcome: str = ""


@dataclass(frozen=True, slots=True)
class Episode:
    answer_id: int
    request: str
    answer: str
    state: TurnState
    at: str
    public: str


@dataclass(slots=True)
class MessageRecord:
    role: str
    content: str
    created_at: datetime
    id: int = 0
    public_search_owner: int | None = None
    continues_public_search: bool = False
    public_search_titles: tuple[str, ...] = ()
    public_search_spans: tuple[str, ...] | None = None
    state: TurnState = TurnState()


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


@dataclass(frozen=True, slots=True)
class Conversation:
    context_id: int
    telegram_chat_id: int
    thread_id: int
    owner_id: int
    ttl_seconds: int | None
    search: str
    detail: str
    language: str | None
    streaming: bool
    rich: bool
    timezone: str | None = None
    user_language: str | None = None
    user_timezone: str | None = None
    show_progress: bool = True
    user_detail: str | None = None
    user_address: str | None = None

    @property
    def ui_language(self) -> str | None:
        return self.language or self.user_language

    @property
    def effective_timezone(self) -> str | None:
        return self.timezone or self.user_timezone

    @property
    def effective_detail(self) -> str:
        return (self.user_detail or "auto") if self.detail == "auto" else self.detail

    @property
    def private(self) -> bool:
        return self.ttl_seconds == 0

    def effective_ttl(self, settings: Settings) -> int:
        if self.ttl_seconds is None:
            return settings.context_ttl_seconds
        return min(self.ttl_seconds, settings.max_context_ttl_seconds)


@dataclass(frozen=True, slots=True)
class AnswerLink:
    link_id: str
    telegram_chat_id: int
    thread_id: int
    user_id: int
    telegram_ids: tuple[int, ...]
    actions: tuple[str, ...]
    sources: tuple[tuple[str, str], ...]
    consulted: tuple[tuple[str, str], ...]
    ttl_seconds: int
    model: str
    prompt: str
    profile: str
    searched: bool
    verified: bool


@dataclass(frozen=True, slots=True)
class DeliveryReceipt:
    user_id: int
    telegram_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class LinkedAnswer:
    link_id: str
    user_text: str
    assistant_text: str
    actions: tuple[str, ...]
    sources: tuple[tuple[str, str], ...]
    consulted: tuple[tuple[str, str], ...]
    rating: str | None = None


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

    async def conversation(
        self,
        chat_id: int,
        thread_id: int | None,
        owner_id: int | None,
        *,
        legacy_private: bool = False,
    ) -> Conversation:
        address = (chat_id, thread_id or 0, owner_id or 0)
        query = """SELECT r.*, p.language AS user_language, p.timezone AS user_timezone,
                          p.detail AS user_detail, p.address AS user_address
                   FROM conversation_routes r
                   LEFT JOIN user_preferences p ON r.telegram_chat_id=p.user_id AND r.owner_id=0
                   WHERE telegram_chat_id = ? AND thread_id = ? AND owner_id = ?"""
        async with self._connection() as db:
            rows = await db.execute_fetchall(query, address)
        if not rows:
            async with self._transaction() as db:
                await db.execute(
                    """INSERT INTO conversation_routes
                       (telegram_chat_id, thread_id, owner_id, legacy_private)
                       VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING""",
                    (*address, int(legacy_private)),
                )
                rows = await db.execute_fetchall(query, address)
        return self._conversation(next(iter(rows)))

    @staticmethod
    def _conversation(row: aiosqlite.Row) -> Conversation:
        inherited = "user_language" in row.keys()
        return Conversation(
            row["context_id"],
            row["telegram_chat_id"],
            row["thread_id"],
            row["owner_id"],
            row["ttl_seconds"],
            row["search"],
            row["detail"],
            row["language"],
            bool(row["streaming"]),
            bool(row["rich"]),
            row["timezone"],
            row["user_language"] if inherited else None,
            row["user_timezone"] if inherited else None,
            bool(row["show_progress"]),
            row["user_detail"] if inherited else None,
            row["user_address"] if inherited else None,
        )

    async def new_conversation(
        self, conversation: Conversation, *, message_id: int | None, dedup_seconds: int
    ) -> bool:
        async with self._transaction() as db:
            current = await db.execute_fetchall(
                "SELECT * FROM conversation_routes WHERE context_id = ?", (conversation.context_id,)
            )
            if not current or (
                message_id is not None
                and not await self._claim_message(
                    db,
                    conversation.telegram_chat_id,
                    message_id,
                    self._now(),
                    dedup_seconds,
                )
            ):
                return False
            await self._rotate_conversation(db, self._conversation(next(iter(current))))
            return True

    async def open_topic(self, conversation: Conversation, thread_id: int) -> None:
        async with self._transaction() as db:
            await db.execute(
                """INSERT INTO conversation_routes
                   (telegram_chat_id, thread_id, owner_id, ttl_seconds, search, detail,
                    streaming, rich, show_progress) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(telegram_chat_id, thread_id, owner_id) DO NOTHING""",
                (
                    conversation.telegram_chat_id,
                    thread_id,
                    conversation.owner_id,
                    conversation.ttl_seconds,
                    conversation.search,
                    conversation.detail,
                    conversation.streaming,
                    conversation.rich,
                    conversation.show_progress,
                ),
            )

    async def clear_conversation(
        self,
        conversation: Conversation,
        *,
        message_id: int | None,
        dedup_seconds: int,
    ) -> bool:
        async with self._transaction() as db:
            rows = await db.execute_fetchall(
                "SELECT * FROM conversation_routes WHERE context_id = ?", (conversation.context_id,)
            )
            current = next(iter(rows), None)
            if not current or (
                message_id is not None
                and not await self._claim_message(
                    db,
                    conversation.telegram_chat_id,
                    message_id,
                    self._now(),
                    dedup_seconds,
                )
            ):
                return False
            await db.execute("DELETE FROM chats WHERE chat_id = ?", (conversation.context_id,))
            await self._rotate_conversation(db, self._conversation(current))
            return True

    @staticmethod
    async def _rotate_conversation(db: aiosqlite.Connection, current: Conversation) -> None:
        await db.execute("DELETE FROM recent_documents WHERE context_id = ?", (current.context_id,))
        await db.execute(
            "UPDATE chats SET generation = ? WHERE chat_id = ?", (uuid4().hex, current.context_id)
        )
        await db.execute(
            "DELETE FROM conversation_routes WHERE context_id = ?", (current.context_id,)
        )
        await db.execute(
            """INSERT INTO conversation_routes
               (telegram_chat_id, thread_id, owner_id, ttl_seconds, search, detail,
                language, streaming, rich, timezone, show_progress)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                current.telegram_chat_id,
                current.thread_id,
                current.owner_id,
                current.ttl_seconds,
                current.search,
                current.detail,
                current.language,
                current.streaming,
                current.rich,
                current.timezone,
                current.show_progress,
            ),
        )

    async def set_conversation_preference(
        self,
        conversation: Conversation,
        name: str,
        value: str | int | None,
        *,
        generation: str | None = None,
    ) -> bool:
        return await self.set_conversation_preferences(
            conversation, {name: value}, generation=generation
        )

    async def set_conversation_preferences(
        self,
        conversation: Conversation,
        values: dict[str, str | int | None],
        *,
        generation: str | None = None,
    ) -> bool:
        if not values or values.keys() - {
            "ttl_seconds",
            "search",
            "detail",
            "language",
            "streaming",
            "rich",
            "timezone",
            "show_progress",
        }:
            raise ValueError("Invalid preference name")
        assignments = ", ".join(f"{name} = ?" for name in values)
        async with self._transaction() as db:
            rows = await db.execute_fetchall(
                f"""UPDATE conversation_routes SET {assignments} WHERE context_id = ?
                    AND (? IS NULL OR EXISTS (SELECT 1 FROM chats WHERE chat_id=? AND generation=?))
                    RETURNING *""",
                (
                    *values.values(),
                    conversation.context_id,
                    generation,
                    conversation.context_id,
                    generation,
                ),
            )
            if (
                rows
                and "ttl_seconds" in values
                and ((values["ttl_seconds"] == 0) != conversation.private)
            ):
                await self._rotate_conversation(db, self._conversation(next(iter(rows))))
            return bool(rows)

    async def user_preferences(self, user_id: int) -> tuple[str | None, str | None]:
        async with self._connection() as db:
            rows = await db.execute_fetchall(
                "SELECT language, timezone FROM user_preferences WHERE user_id = ?", (user_id,)
            )
        row = next(iter(rows), None)
        return (row["language"], row["timezone"]) if row else (None, None)

    async def set_user_preference(
        self,
        user_id: int,
        name: str,
        value: str | None,
        *,
        context_id: int | None = None,
        generation: str | None = None,
    ) -> bool:
        return await self.set_user_preferences(
            user_id,
            {name: value},
            context_id=context_id,
            generation=generation,
        )

    async def set_user_preferences(
        self,
        user_id: int,
        values: dict[str, str | None],
        *,
        context_id: int | None = None,
        generation: str | None = None,
    ) -> bool:
        if (
            user_id <= 0
            or not values
            or values.keys() - {"language", "timezone", "detail", "address"}
        ):
            raise ValueError("Invalid user preference")
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        updates = ", ".join(f"{name}=excluded.{name}" for name in values)
        async with self._transaction() as db:
            if context_id is not None and not await db.execute_fetchall(
                """SELECT 1 FROM conversation_routes WHERE context_id=? AND telegram_chat_id=?
                   AND owner_id=0 AND (? IS NULL OR EXISTS (
                     SELECT 1 FROM chats WHERE chat_id=? AND generation=?))""",
                (context_id, user_id, generation, context_id, generation),
            ):
                return False
            await db.execute(
                f"""INSERT INTO user_preferences(user_id, {columns}) VALUES (?, {placeholders})
                    ON CONFLICT(user_id) DO UPDATE SET {updates}""",
                (user_id, *values.values()),
            )
            return True

    @staticmethod
    async def _ensure_chat(db: aiosqlite.Connection, chat_id: int, now: str) -> None:
        await db.execute(
            """INSERT INTO chats(chat_id, generation, created_at, last_activity_at)
               VALUES (?, ?, ?, ?) ON CONFLICT(chat_id) DO NOTHING""",
            (chat_id, uuid4().hex, now, now),
        )

    async def get_context(
        self, chat_id: int, recent_limit: int, *, settings: Settings | None = None
    ) -> ChatContext:
        async with self._transaction(write=False) as db:
            context = await self._read_context(db, chat_id, recent_limit, settings)
            if context is not None:
                return context
        async with self._transaction() as db:
            await self._ensure_chat(db, chat_id, self._now().isoformat())
            context = await self._read_context(db, chat_id, recent_limit, settings)
            if context is None:
                raise RuntimeError("SQLite context missing after insert")
            return context

    async def _read_context(
        self, db: aiosqlite.Connection, chat_id: int, limit: int, settings: Settings | None
    ) -> ChatContext | None:
        now = self._now()
        cutoff = (
            (now - timedelta(seconds=settings.message_retention_seconds)).isoformat()
            if settings
            else ""
        )

        rows = await db.execute_fetchall(
            "SELECT summary, summary_updated_at, last_activity_at, generation "
            "FROM chats WHERE chat_id = ?",
            (chat_id,),
        )
        chat = next(iter(rows), None)
        if chat is None:
            return None
        messages = list(
            await db.execute_fetchall(
                """SELECT id, role, content, created_at, public_search_owner,
                          continues_public_search, public_search_titles, public_search_spans,
                          author_id,parent_answer,task,outcome
                   FROM messages
               WHERE chat_id = ? AND compacted=0 AND created_at > ? ORDER BY id DESC LIMIT ?""",
                (chat_id, cutoff, limit),
            )
        )
        summary = chat["summary"]
        if (
            settings
            and summary
            and chat["summary_updated_at"]
            and self._parse_dt(chat["summary_updated_at"])
            <= now - timedelta(seconds=settings.summary_retention_seconds)
        ):
            summary = None
        return ChatContext(
            chat_id,
            summary,
            self._parse_dt(chat["last_activity_at"]),
            [self._message(row) for row in reversed(messages)],
            chat["generation"],
        )

    async def list_messages(self, chat_id: int) -> list[MessageRecord]:
        return (await self.get_context(chat_id, -1)).messages

    async def episodes(self, history: ChatContext, user_id: int, cutoff: str) -> list[Episode]:
        """Read bounded excerpts, including compacted exchanges, under the same generation."""
        async with self._connection() as db:
            rows = await db.execute_fetchall(
                """SELECT a.id, substr(u.content,1,240), substr(a.content,1,160),
                          u.author_id, u.parent_answer, u.task, u.outcome, u.created_at,
                          CASE WHEN u.public_search_owner = ? THEN
                            COALESCE(u.public_search_spans,substr(u.content,1,1200)) ELSE '' END
                   FROM messages u JOIN messages a ON a.id=u.id+1 AND a.chat_id=u.chat_id
                   JOIN chats c ON c.chat_id=u.chat_id
                   WHERE u.chat_id=? AND c.generation=? AND u.role='user' AND a.role='assistant'
                     AND u.created_at>? AND a.created_at>? AND a.id<=?
                     AND (u.author_id IS NULL OR u.author_id=?)
                   ORDER BY a.id""",
                (
                    user_id,
                    history.chat_id,
                    history.generation,
                    cutoff,
                    cutoff,
                    history.messages[-1].id if history.messages else 0,
                    user_id,
                ),
            )
        return [
            Episode(row[0], row[1], row[2], TurnState(*row[3:7]), row[7], row[8]) for row in rows
        ]

    async def answer_history(
        self,
        chat_id: int,
        generation: str,
        answer_id: int,
        user_id: int,
        limit: int,
        *,
        cutoff: str = "",
    ) -> list[MessageRecord]:
        # append_exchange inserts consecutive user and assistant rows in one transaction.
        # Stop the public lineage at an unmarked turn or another initiator.
        async with self._connection() as db:
            rows = await db.execute_fetchall(
                """WITH RECURSIVE answers(id, depth) AS (
                       SELECT m.id, 1 FROM messages m JOIN chats c ON c.chat_id = m.chat_id
                       WHERE m.chat_id = :chat AND c.generation = :generation
                         AND m.id = :answer AND m.role = 'assistant' AND m.created_at>:cutoff
                         AND EXISTS (SELECT 1 FROM messages q WHERE q.id=m.id-1
                           AND q.role='user' AND q.chat_id=:chat AND q.created_at>:cutoff
                           AND (q.author_id IS NULL OR q.author_id=:owner))
                       UNION ALL
                       SELECT prior.id, a.depth + 1 FROM answers a
                       JOIN messages u ON u.id = a.id - 1 AND u.chat_id = :chat AND u.role = 'user'
                       JOIN messages prior ON prior.id = COALESCE(
                           u.parent_answer, u.public_search_parent, (
                           SELECT id FROM messages WHERE chat_id = :chat AND id < u.id
                           ORDER BY id DESC LIMIT 1
                         ))
                         AND prior.chat_id = :chat AND prior.role = 'assistant' AND prior.id < u.id
                       JOIN messages original ON original.id = prior.id - 1
                         AND original.chat_id = :chat AND original.role = 'user'
                       WHERE (original.author_id IS NULL OR original.author_id=:owner)
                         AND original.created_at>:cutoff AND prior.created_at>:cutoff
                         AND a.depth < :limit AND (
                            (u.public_search_owner=:owner AND u.continues_public_search
                             AND original.public_search_owner=:owner)
                            OR (u.parent_answer IS NOT NULL AND u.author_id=:owner
                                AND u.public_search_owner IS NULL)
                         )
                   )
                   SELECT m.id, m.role, m.content, m.created_at, m.public_search_owner,
                          m.continues_public_search, m.public_search_titles, m.public_search_spans,
                          m.author_id,m.parent_answer,m.task,m.outcome
                   FROM answers a JOIN messages m ON m.chat_id = :chat
                     AND (m.id = a.id OR (m.id = a.id - 1 AND m.role = 'user'))
                   ORDER BY m.id""",
                dict(
                    chat=chat_id,
                    generation=generation,
                    answer=answer_id,
                    cutoff=cutoff,
                    owner=user_id,
                    limit=limit,
                ),
            )
        return [self._message(row) for row in rows]

    async def append_exchange(
        self,
        chat_id: int,
        user_text: str,
        assistant_text: str,
        generation: str | None = None,
        *,
        link: AnswerLink | None = None,
        receipt: DeliveryReceipt | None = None,
        document: DocumentSnapshot | None = None,
        memory_source: tuple[int, int] | None = None,
        public_search_owner: int | None = None,
        continues_public_search: bool = False,
        user_created_at: datetime | None = None,
        public_search_titles: tuple[str, ...] = (),
        public_search_parent: int | None = None,
        public_search_spans: tuple[str, ...] | None = None,
        state: TurnState | None = None,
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
            state = state or TurnState()
            author = receipt.user_id if receipt else link.user_id if link else state.author_id
            parent = state.parent_answer
            if parent is not None and not await db.execute_fetchall(
                """SELECT 1 FROM messages a JOIN messages u ON u.id=a.id-1 AND u.chat_id=a.chat_id
                   WHERE a.id=? AND a.chat_id=? AND a.role='assistant' AND u.role='user'
                   AND (u.author_id IS NULL OR u.author_id=?)""",
                (parent, chat_id, author),
            ):
                parent = None
            user = await db.execute(
                """INSERT INTO messages(chat_id, role, content, created_at,
                                        public_search_owner, continues_public_search,
                                        public_search_parent, public_search_spans,
                                        author_id, parent_answer, task, outcome)
                   VALUES (?, 'user', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    chat_id,
                    user_text,
                    user_created_at.astimezone(UTC).isoformat() if user_created_at else now,
                    public_search_owner,
                    int(continues_public_search),
                    public_search_parent,
                    json.dumps(public_search_spans, ensure_ascii=False)
                    if public_search_spans is not None
                    else None,
                    author,
                    parent,
                    state.task,
                    state.outcome,
                ),
            )
            if memory_source is not None:
                await db.execute(
                    """UPDATE messages SET memory_source_id=?, memory_source_version=?
                       WHERE id=?""",
                    (*memory_source, user.lastrowid),
                )
            answer = await db.execute(
                """INSERT INTO messages(chat_id, role, content, created_at, public_search_titles)
                   VALUES (?, 'assistant', ?, ?, ?)""",
                (
                    chat_id,
                    assistant_text,
                    now,
                    json.dumps(public_search_titles, ensure_ascii=False),
                ),
            )
            if receipt is not None:
                await db.executemany(
                    """INSERT INTO answer_receipts
                       (context_id, assistant_message_id, user_id, telegram_message_id)
                       VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING""",
                    (
                        (chat_id, answer.lastrowid, receipt.user_id, mid)
                        for mid in receipt.telegram_ids
                    ),
                )
            if link is not None and generation is not None:
                await db.execute(
                    """INSERT INTO answer_links VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                       ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        link.link_id,
                        chat_id,
                        generation,
                        link.telegram_chat_id,
                        link.thread_id,
                        link.user_id,
                        json.dumps(link.telegram_ids),
                        link.telegram_ids[-1],
                        user.lastrowid,
                        answer.lastrowid,
                        now,
                        (self._parse_dt(now) + timedelta(seconds=link.ttl_seconds)).isoformat(),
                        json.dumps(link.actions),
                        json.dumps(link.sources),
                        json.dumps(link.consulted),
                        link.model,
                        link.prompt,
                        link.profile,
                        int(link.searched),
                        int(link.verified),
                    ),
                )
            if (
                document is not None
                and generation is not None
                and document.ttl_seconds > 0
                and len(document.data) <= MAX_RETAINED_DOCUMENT_BYTES
            ):
                expires = self._parse_dt(now) + timedelta(seconds=document.ttl_seconds)
                await db.execute(
                    """INSERT INTO recent_documents VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(context_id, user_id) DO UPDATE SET
                       generation = excluded.generation, filename = excluded.filename,
                       mime = excluded.mime, data = excluded.data,
                       received_at = excluded.received_at, expires_at = excluded.expires_at""",
                    (
                        chat_id,
                        document.user_id,
                        generation,
                        document.filename,
                        document.mime,
                        document.data,
                        now,
                        expires.isoformat(),
                    ),
                )
                await db.execute(
                    """DELETE FROM recent_documents WHERE expires_at <= ? OR (context_id, user_id)
                       IN (SELECT context_id, user_id FROM recent_documents
                           ORDER BY received_at DESC LIMIT -1 OFFSET 24)""",
                    (now,),
                )
            return True

    async def latest_document(
        self,
        context_id: int,
        user_id: int,
        generation: str,
    ) -> DocumentSnapshot | None:
        async with self._connection() as db:
            rows = await db.execute_fetchall(
                """SELECT d.filename, d.mime, d.data FROM recent_documents d
                   JOIN chats c ON c.chat_id = d.context_id AND c.generation = d.generation
                   WHERE d.context_id = ? AND d.user_id = ? AND d.generation = ?
                     AND d.expires_at > ?""",
                (context_id, user_id, generation, self._now().isoformat()),
            )
        row = next(iter(rows), None)
        if row is None:
            return None
        return DocumentSnapshot(user_id, row["filename"], row["mime"], row["data"], 0)

    async def receipt_answer_id(
        self, conversation: Conversation, user_id: int, message_id: int, settings: Settings
    ) -> int | None:
        ttl = conversation.effective_ttl(settings)
        if ttl <= 0:
            return None
        now = self._now()
        context_cutoff = (now - timedelta(seconds=ttl)).isoformat()
        message_cutoff = (now - timedelta(seconds=settings.message_retention_seconds)).isoformat()
        async with self._connection() as db:
            rows = await db.execute_fetchall(
                """SELECT message.id FROM answer_receipts AS receipt
                       JOIN chats AS chat ON chat.chat_id = receipt.context_id
                       JOIN messages AS message ON message.id = receipt.assistant_message_id
                       WHERE receipt.context_id = ? AND receipt.telegram_message_id = ?
                       AND receipt.user_id = ? AND julianday(chat.last_activity_at) > julianday(?)
                       AND message.chat_id = receipt.context_id AND message.role = 'assistant'
                       AND julianday(message.created_at) > julianday(?)""",
                (
                    conversation.context_id,
                    message_id,
                    user_id,
                    context_cutoff,
                    message_cutoff,
                ),
            )
        row = next(iter(rows), None)
        return row["id"] if row is not None else None

    async def answer_link(
        self,
        context_id: int,
        user_id: int,
        *,
        link_id: str | None = None,
        message_id: int | None = None,
        profile: str | None = None,
    ) -> LinkedAnswer | None:
        async with self._connection() as db:
            rows = await db.execute_fetchall(
                """SELECT a.*, u.content AS user_text, m.content AS assistant_text, f.rating
                   FROM answer_links a
                   JOIN conversation_routes r ON r.context_id = a.context_id
                   JOIN chats c ON c.chat_id = a.context_id AND c.generation = a.generation
                   JOIN messages u ON u.id = a.user_message_id
                   JOIN messages m ON m.id = a.assistant_message_id
                   LEFT JOIN answer_feedback f ON f.link_id = a.link_id AND f.user_id = a.user_id
                   WHERE a.context_id = ? AND a.user_id = ? AND a.expires_at > ?
                   AND (? IS NULL OR a.link_id = ?)
                   AND (? IS NULL OR a.keyboard_message_id = ?)
                   AND (? IS NULL OR a.profile = ?)
                   ORDER BY a.created_at DESC LIMIT 1""",
                (
                    context_id,
                    user_id,
                    self._now().isoformat(),
                    link_id,
                    link_id,
                    message_id,
                    message_id,
                    profile,
                    profile,
                ),
            )
        row = next(iter(rows), None)
        if row is None:
            return None
        return LinkedAnswer(
            row["link_id"],
            row["user_text"],
            row["assistant_text"],
            tuple(json.loads(row["actions"])),
            tuple(tuple(source) for source in json.loads(row["sources"])),
            tuple(tuple(source) for source in json.loads(row["consulted"])),
            row["rating"],
        )

    async def save_file_reference(
        self,
        route: Conversation,
        user_id: int,
        generation: str,
        file_id: str,
        message_id: int,
        ttl_seconds: int,
    ) -> None:
        expires = (self._now() + timedelta(seconds=ttl_seconds)).isoformat()
        async with self._transaction() as db:
            await db.execute(
                """INSERT INTO delivered_files(context_id, user_id, generation, file_id,
                                                message_id, expires_at)
                   SELECT r.context_id, ?, c.generation, ?, ?, ? FROM conversation_routes r
                   JOIN chats c ON c.chat_id=r.context_id
                   WHERE r.context_id=? AND r.ttl_seconds IS NOT 0 AND c.generation=?
                   AND (r.telegram_chat_id<0 OR r.telegram_chat_id=?)
                   AND (r.owner_id=0 OR r.owner_id=?)
                   ON CONFLICT(context_id, user_id) DO UPDATE SET
                       generation=excluded.generation, file_id=excluded.file_id,
                       message_id=excluded.message_id, expires_at=excluded.expires_at
                   WHERE excluded.message_id >= delivered_files.message_id""",
                (
                    user_id,
                    file_id,
                    message_id,
                    expires,
                    route.context_id,
                    generation,
                    user_id,
                    user_id,
                ),
            )

    async def latest_file_reference(self, route: Conversation, user_id: int) -> str | None:
        if route.private:
            return None
        async with self._connection() as db:
            rows = await db.execute_fetchall(
                """SELECT f.file_id FROM delivered_files f
                   JOIN chats c ON c.chat_id=f.context_id AND c.generation=f.generation
                   WHERE f.context_id=? AND f.user_id=? AND f.expires_at>?""",
                (route.context_id, user_id, self._now().isoformat()),
            )
        row = next(iter(rows), None)
        return str(row[0]) if row is not None else None

    async def rate_answer(
        self,
        link_id: str,
        user_id: int,
        rating: str,
        *,
        address: tuple[int, int, int] | None = None,
    ) -> bool:
        if rating not in {"helpful", "error"}:
            return False
        now = self._now().isoformat()
        chat, thread, message = address or (None, None, None)
        async with self._transaction() as db:
            updated = await db.execute(
                """INSERT INTO answer_feedback
                   SELECT a.link_id, ?, ?, ? FROM answer_links a
                   JOIN conversation_routes r ON r.context_id = a.context_id
                   JOIN chats c ON c.chat_id = a.context_id AND c.generation = a.generation
                   WHERE a.link_id = ? AND a.expires_at > ?
                   AND (? IS NULL OR (a.telegram_chat_id = ? AND a.thread_id = ?
                        AND a.keyboard_message_id = ?))
                   AND EXISTS (SELECT 1 FROM json_each(a.actions) WHERE value = ?)
                   ON CONFLICT(link_id, user_id)
                   DO UPDATE SET rating = excluded.rating,
                       rated_at = CASE WHEN answer_feedback.rating = excluded.rating
                                       THEN answer_feedback.rated_at ELSE excluded.rated_at END""",
                (user_id, rating, now, link_id, now, chat, chat, thread, message, rating),
            )
            return updated.rowcount == 1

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
        idle_before: datetime | None = None,
    ) -> bool:
        async with self._transaction() as db:
            if not await self._claim_message(db, chat_id, message_id, self._now(), dedup_seconds):
                return False
            cutoff = idle_before.isoformat() if idle_before is not None else None
            cursor = await db.execute(
                """DELETE FROM chats WHERE chat_id = ? AND (? IS NULL OR generation = ?)
                   AND (? IS NULL OR last_activity_at <= ?)""",
                (chat_id, generation, generation, cutoff, cutoff),
            )
            return idle_before is None or cursor.rowcount == 1

    async def summary_snapshot(
        self,
        chat_id: int,
        minimum: int,
        keep: int,
        *,
        max_message_bytes: int = 272_000,
        token_threshold: int | None = None,
        cutoff: str = "",
        summary_cutoff: str = "",
    ) -> SummarySnapshot | None:
        async with self._transaction(write=False) as db:
            chats = await db.execute_fetchall(
                "SELECT generation, summary_revision, CASE WHEN summary_updated_at > ? "
                "THEN summary END AS summary FROM chats WHERE chat_id = ?",
                (summary_cutoff, chat_id),
            )
            chat = next(iter(chats), None)
            if chat is None:
                return None
            enough = await db.execute_fetchall(
                "SELECT 1 FROM messages WHERE chat_id = ? AND compacted=0 AND created_at>? "
                "LIMIT 1 OFFSET ?",
                (chat_id, cutoff, minimum - 1),
            )
            if not enough:
                if token_threshold is None:
                    return None
                size = await db.execute_fetchall(
                    """SELECT COALESCE(SUM(LENGTH(CAST(content AS BLOB)) + 32), 0)
                       FROM messages WHERE chat_id = ? AND compacted=0 AND created_at>?""",
                    (chat_id, cutoff),
                )
                if next(iter(size))[0] < token_threshold:
                    return None
                keep = 2
            # Rank all eligible rows before discarding oversized pairs, so a dropped row
            # cannot pair a user message with the answer to another turn.
            messages = await db.execute_fetchall(
                """WITH earlier AS (
                     SELECT id, role, content, created_at, public_search_owner,
                       continues_public_search, public_search_titles, public_search_spans,
                       author_id,parent_answer,task,outcome,
                       LEAD(id) OVER turns AS next_id, LEAD(role) OVER turns AS next_role,
                       LEAD(LENGTH(CAST(content AS BLOB))) OVER turns AS next_bytes
                     FROM messages
                     WHERE chat_id = ? AND compacted=0 AND created_at>? AND id < (
                       SELECT id FROM messages WHERE chat_id = ? AND compacted=0 ORDER BY id DESC
                       LIMIT 1 OFFSET ?
                     )
                     WINDOW turns AS (ORDER BY id)
                   ), pairs AS (
                     SELECT id, next_id FROM earlier
                     WHERE role = 'user' AND next_role = 'assistant' AND next_id=id+1
                       AND LENGTH(CAST(content AS BLOB)) + next_bytes <= ?
                     ORDER BY id LIMIT ?
                   )
                   SELECT id, role, content, created_at, public_search_owner,
                          continues_public_search, public_search_titles, public_search_spans,
                          author_id,parent_answer,task,outcome
                   FROM earlier
                   WHERE id IN (SELECT id FROM pairs UNION ALL SELECT next_id FROM pairs)
                   ORDER BY id""",
                (chat_id, cutoff, chat_id, keep + keep % 2 - 1, max_message_bytes, minimum // 2),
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
                f"UPDATE messages SET compacted=1 WHERE chat_id = ? AND id IN ({placeholders})",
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
        self,
        chat_id: int,
        message_id: int,
        user_id: int,
        settings: Settings,
        *,
        album: tuple[int, str] | None = None,
        action: tuple[str, str, int] | None = None,
        research: bool = False,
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
            if album is not None:
                thread, album_id = album
                expires = (now + timedelta(seconds=settings.dedup_retention_seconds)).isoformat()
                claimed = await db.execute(
                    """INSERT INTO processed_albums
                       (chat_id, thread_id, user_id, album_id, expires_at) VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(chat_id, thread_id, user_id, album_id)
                       DO UPDATE SET expires_at = excluded.expires_at
                       WHERE processed_albums.expires_at <= ?""",
                    (chat_id, thread, user_id, album_id, expires, now_iso),
                )
                if claimed.rowcount != 1:
                    return False
            if action is not None:
                link_id, name, context_id = action
                claimed = await db.execute(
                    """INSERT INTO answer_action_claims
                       SELECT a.link_id, ? FROM answer_links a
                       JOIN conversation_routes r ON r.context_id = a.context_id
                       JOIN chats c ON c.chat_id = a.context_id AND c.generation = a.generation
                       WHERE a.link_id = ? AND a.expires_at > ? AND a.context_id = ?
                       AND a.user_id = ?
                       AND EXISTS (SELECT 1 FROM json_each(a.actions) WHERE value = ?)
                       ON CONFLICT DO NOTHING""",
                    (name, link_id, now_iso, context_id, user_id, name),
                )
                if claimed.rowcount != 1:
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
            if research:
                used = next(
                    iter(
                        await db.execute_fetchall(
                            """SELECT COUNT(*) FROM request_events
                       WHERE user_id = ? AND created_at >= ? AND research = 1""",
                            (user_id, day),
                        )
                    )
                )[0]
                if used >= settings.research_requests_per_user_per_day:
                    raise RateLimitError()
            await db.execute(
                """INSERT INTO request_events(user_id, chat_id, created_at, research)
                   VALUES (?, ?, ?, ?)""",
                (user_id, chat_id, now_iso, int(research)),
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

    async def claim_message(self, chat_id: int, message_id: int, retention: int) -> bool:
        async with self._transaction() as db:
            return await self._claim_message(db, chat_id, message_id, self._now(), retention)

    async def conversation_is_current(self, conversation: Conversation) -> bool:
        async with self._connection() as db:
            return bool(
                await db.execute_fetchall(
                    "SELECT 1 FROM conversation_routes WHERE context_id = ?",
                    (conversation.context_id,),
                )
            )

    async def pending_generation(self, context_id: int) -> str | None:
        async with self._transaction() as db:
            routes = await db.execute_fetchall(
                "SELECT 1 FROM conversation_routes WHERE context_id=? AND ttl_seconds IS NOT 0",
                (context_id,),
            )
            if not routes:
                return None
            await self._ensure_chat(db, context_id, self._now().isoformat())
            (row,) = await db.execute_fetchall(
                "SELECT generation FROM chats WHERE chat_id=?",
                (context_id,),
            )
            return str(row[0])

    async def pending_is_current(self, route: Conversation, generation: str | None) -> bool:
        if generation is None:
            return route.private and await self.conversation_is_current(route)
        async with self._connection() as db:
            return bool(
                await db.execute_fetchall(
                    """SELECT 1 FROM conversation_routes r JOIN chats c ON c.chat_id=r.context_id
                   WHERE r.context_id=? AND c.generation=? AND r.ttl_seconds IS NOT 0""",
                    (route.context_id, generation),
                )
            )

    async def reserve_cost(
        self,
        user_id: int | None,
        estimate_usd: float,
        settings: Settings,
        *,
        operation: str = "responses",
    ) -> int:
        units = math.ceil(estimate_usd * 1_000_000)
        async with self._transaction() as db:
            now = self._now()
            await self._check_cost(db, user_id, units, settings, operation, now)
            cursor = await db.execute(
                """INSERT INTO llm_attempts(user_id, created_at, cost_microusd, operation)
                   VALUES (?, ?, ?, ?)""",
                (user_id, now.isoformat(), units, operation),
            )
            assert cursor.lastrowid is not None
            return cursor.lastrowid

    async def check_scheduled_cost(
        self, user_id: int, maximum_usd: float, settings: Settings
    ) -> None:
        async with self._connection() as db:
            await self._check_cost(
                db, user_id, math.ceil(maximum_usd * 1_000_000), settings, "scheduled", self._now()
            )

    @staticmethod
    async def _check_cost(
        db: aiosqlite.Connection,
        user_id: int | None,
        units: int,
        settings: Settings,
        operation: str,
        now: datetime,
    ) -> None:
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
            sql = "SELECT COALESCE(SUM(cost_microusd), 0) FROM llm_attempts WHERE created_at >= ?"
            params: tuple[str | int, ...] = (period.isoformat(),)
            if owner is not None:
                sql += " AND user_id = ?"
                params += (owner,)
            used = next(iter(await db.execute_fetchall(sql, params)))[0]
            if used + units > math.floor(limit * 1_000_000):
                raise SpendLimitError()
        operation_limit = {
            "memory_extraction": settings.memory_extraction_daily_cost_usd,
            "scheduled": settings.scheduled_daily_budget_usd,
        }.get(operation)
        if operation == "scheduled" and operation_limit is None:
            raise SpendLimitError()
        if operation_limit is not None:
            (used,) = next(
                iter(
                    await db.execute_fetchall(
                        """SELECT COALESCE(SUM(cost_microusd), 0) FROM llm_attempts
                   WHERE created_at >= ? AND operation = ?""",
                        (day.isoformat(), operation),
                    )
                )
            )
            if used + units > math.floor(operation_limit * 1_000_000):
                raise SpendLimitError()

    async def admit_guest(self, digest: str, user_id: int, settings: Settings) -> bool:
        if not settings.enable_guest_mode or user_id <= 0:
            return False
        async with self._transaction() as db:
            now = self._now()
            day = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
            total, personal = next(
                iter(
                    await db.execute_fetchall(
                        """SELECT COUNT(*), COALESCE(SUM(user_id = ?), 0)
                           FROM guest_queries WHERE created_at >= ?""",
                        (user_id, day),
                    )
                )
            )
            if (
                total >= settings.guest_requests_per_day
                or personal >= settings.guest_requests_per_user_per_day
            ):
                return False
            cursor = await db.execute(
                "INSERT INTO guest_queries VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                (digest, user_id, now.isoformat()),
            )
            return bool(cursor.rowcount)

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

    async def product_event(
        self,
        settings: Settings,
        *kinds: ProductEvent,
        user_id: int | None = None,
        elapsed_ms: int | None = None,
    ) -> None:
        if not settings.enable_product_metrics or not kinds:
            return
        if not all(isinstance(kind, ProductEvent) for kind in kinds):
            raise TypeError("Product events require a known kind")
        try:
            async with asyncio.timeout(0.15), self._transaction() as db:
                stamp = self._now().isoformat()
                key = None if request_id.get() == "-" else request_id.get()
                await db.executemany(
                    """INSERT INTO product_events
                       (created_at, kind, user_id, elapsed_ms, request_key)
                       VALUES (?, ?, ?, ?, ?)""",
                    [
                        (
                            stamp,
                            kind,
                            user_id,
                            elapsed_ms if kind == ProductEvent.DELIVERED else None,
                            key,
                        )
                        for kind in kinds
                    ],
                )
        except (SQLiteError, TimeoutError) as exc:
            logger.info("product_event_dropped error=%s", type(exc).__name__)

    async def cleanup(self, settings: Settings, active_chats: tuple[int, ...] = ()) -> None:
        now = self._now()

        def cutoff(seconds: int) -> str:
            return (now - timedelta(seconds=seconds)).isoformat()

        inactive = (
            f" AND chat_id NOT IN ({','.join('?' for _ in active_chats)})" if active_chats else ""
        )
        async with self._transaction() as db:
            await db.execute(
                """DELETE FROM chats WHERE
                   (julianday(?) - julianday(last_activity_at)) * 86400 >=
                   COALESCE((SELECT min(ttl_seconds, ?) FROM conversation_routes
                             WHERE context_id = chat_id), ?)"""
                + inactive,
                (
                    now.isoformat(),
                    settings.max_context_ttl_seconds,
                    settings.context_ttl_seconds,
                    *active_chats,
                ),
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
                "DELETE FROM processed_albums WHERE expires_at <= ?", (now.isoformat(),)
            )
            await db.execute("DELETE FROM answer_links WHERE expires_at <= ?", (now.isoformat(),))
            await db.execute(
                "DELETE FROM personal_memory WHERE expires_at <= ?", (now.isoformat(),)
            )
            await db.execute("DELETE FROM guest_queries WHERE created_at <= ?", (cutoff(172800),))
            await db.execute(
                "DELETE FROM product_events WHERE created_at <= ?",
                (cutoff(settings.product_metrics_retention_seconds),),
            )
            await db.execute(
                """DELETE FROM reminders WHERE status NOT IN ('pending', 'leased', 'paused')
                   AND updated_at <= ?""",
                (int(now.timestamp()) - 7 * 86400,),
            )
            await db.execute(
                "DELETE FROM recent_documents WHERE expires_at <= ?", (now.isoformat(),)
            )
            await db.execute(
                "DELETE FROM delivered_files WHERE expires_at <= ?", (now.isoformat(),)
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
            row["role"],
            row["content"],
            cls._parse_dt(row["created_at"]),
            row["id"],
            row["public_search_owner"],
            bool(row["continues_public_search"]),
            tuple(json.loads(row["public_search_titles"])),
            tuple(json.loads(row["public_search_spans"]))
            if row["public_search_spans"] is not None
            else None,
            TurnState(row["author_id"], row["parent_answer"], row["task"], row["outcome"]),
        )

    @staticmethod
    def _parse_dt(value: str) -> datetime:
        parsed = datetime.fromisoformat(value)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC)
