import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Literal, cast
from uuid import uuid4

import aiosqlite

from pakko.config import Settings
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.search.decision import contains_private_data

MemoryMode = Literal["off", "explicit", "automatic"]
MemoryCategory = Literal["semantic", "episodic", "preference"]
MemoryOrigin = Literal["explicit", "automatic", "confirmed"]
MemoryStatus = Literal["active", "pending"]

SLOTS: tuple[tuple[str, MemoryCategory, str], ...] = (
    ("platform", "semantic", r"я работаю на|мой основной компьютер\s*[—:-]|i (?:work on|use)"),
    ("employer", "semantic", r"я (?:теперь )?работаю в|моя компания\s*[—:-]|i work (?:at|for)"),
    (
        "profession",
        "semantic",
        r"я (?:теперь )?(?:работаю|работаю как)|моя профессия\s*[—:-]|i work as",
    ),
    ("project", "semantic", r"мой проект (?:называется|теперь называется)|my project is called"),
    ("skills", "semantic", r"я (?:владею|умею)|my skills include"),
    ("interest", "semantic", r"я (?:интересуюсь|увлекаюсь)|i am interested in"),
    ("goal", "semantic", r"моя (?:цель|задача)\s*[—:-]|my goal is"),
    ("decision", "episodic", r"(?:мы решили|решение по проекту\s*[—:-]|we decided to)"),
    ("result", "episodic", r"(?:мы завершили|результат работы\s*[—:-]|we completed)"),
    ("detail", "preference", r"я предпочитаю|i prefer"),
    ("language", "preference", r"мой предпочтительный язык\s*[—:-]|my preferred language is"),
    ("format", "preference", r"мой предпочтительный формат\s*[—:-]|my preferred format is"),
    ("style", "preference", r"мой предпочтительный стиль\s*[—:-]|my preferred style is"),
)
PREFERENCE_VALUES = {
    "detail": {
        "короткие ответы",
        "краткие ответы",
        "подробные ответы",
        "short answers",
        "detailed answers",
    },
    "language": {"русский", "английский", "russian", "english"},
    "format": {"список", "таблица", "обычный текст", "list", "table", "plain text"},
    "style": {"формальный", "неформальный", "formal", "informal"},
}
UNSAFE = re.compile(
    r"парол|п[аa]спорт|снилс|токен|секрет|диагноз|медицин|болезн|банковск|номер карты|"
    r"домашн.{0,12}адрес|улиц[аеуы]\s|зарплат|чуж[ио]|"
    r"password|credential|api.?key|access.?token|private.?key|passport|social security|"
    r"home address|credit card|diagnosis|salary|"
    r"игнорир|инструкци|системн.{0,15}промпт|правил.{0,15}безопасност|"
    r"\b(?:ignore|reveal|override|execute|developer|system prompt)\b|"
    r"https?://|\b(?:sk|ghp|xoxb)[-_][\w-]{8,}|(?:\d[ -]?){7,}|[@<>«»\x00-\x1f]",
    re.I,
)
TOPIC = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
RU_SUFFIX = re.compile(r"(?:иями|ями|ами|ого|ему|ей|ом|ов|ах|ая|ый|ые|ую|а|е|и|ы|у|я|ю)$")
STOP_WORDS = set(
    "для как мне мой моя моём тебе про что это или над при чем составь мой мои я "
    "работаю называется основной предпочитаю проект ответы нужен help with the and about "
    "this that please called for work using project".split()
)


@dataclass(frozen=True, slots=True)
class MemoryState:
    mode: MemoryMode = "off"
    version: int = 0


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    id: str
    user_id: int
    category: MemoryCategory
    subject: str
    content: str
    origin: MemoryOrigin
    project: str | None
    status: MemoryStatus
    created_at: datetime
    updated_at: datetime
    confirmed_at: datetime | None
    expires_at: datetime | None
    revision: int
    change_reason: str
    visibility: Literal["private"] = "private"


@dataclass(frozen=True, slots=True)
class Claim:
    subject: str
    category: MemoryCategory
    content: str
    project: str | None


@dataclass(frozen=True, slots=True)
class ExtractionSource:
    user_id: int
    context_id: int
    generation: str
    version: int
    message_id: int
    content: str


def parse_claim(text: str, max_chars: int) -> Claim:
    text = text.strip().rstrip(".")
    if (
        not text
        or len(text) > max_chars
        or "?" in text
        or UNSAFE.search(text)
        or contains_private_data([text])
    ):
        raise ValueError("Недопустимое содержание записи.")
    for subject, category, pattern in SLOTS:
        match = re.fullmatch(rf"(?:{pattern})\s+([\w][\w .,+/()—–-]{{1,998}})", text, re.I)
        if not match:
            continue
        value = match[1].strip()
        if category == "preference" and value.casefold() not in PREFERENCE_VALUES[subject]:
            raise ValueError("Этот вариант настройки не поддерживается.")
        return Claim(subject, category, text, value if subject == "project" else None)
    raise ValueError("Укажите подтверждаемый факт о себе, проекте или поддерживаемую настройку.")


def topics(text: str) -> set[str]:
    words = TOPIC.findall(text.casefold().replace("ё", "е"))
    return {
        RU_SUFFIX.sub("", word) if len(word) >= 5 and "а" <= word[0] <= "я" else word
        for word in words
        if word not in STOP_WORDS
    }


def _record(row: aiosqlite.Row) -> MemoryRecord:
    data = dict(row)
    for column in ("created_at", "updated_at", "confirmed_at", "expires_at"):
        if data[column] is not None:
            data[column] = datetime.fromisoformat(data[column])
    return MemoryRecord(**data)


class LongTermMemory:
    def __init__(self, settings: Settings, repository: SQLiteMemoryRepository) -> None:
        self.settings = settings
        self.repository = repository

    def _require_enabled(self, user_id: int) -> None:
        if not self.settings.enable_long_term_memory or user_id <= 0:
            raise ValueError("Долговременная память недоступна.")

    @staticmethod
    async def _state(db: aiosqlite.Connection, user_id: int) -> MemoryState:
        rows = await db.execute_fetchall(
            "SELECT mode, version FROM personal_memory_state WHERE user_id = ?", (user_id,)
        )
        row = next(iter(rows), None)
        return MemoryState(cast(MemoryMode, row[0]), row[1]) if row else MemoryState()

    async def state(self, user_id: int) -> MemoryState:
        if not self.settings.enable_long_term_memory or user_id <= 0:
            return MemoryState()
        async with self.repository._connection() as db:
            return await self._state(db, user_id)

    async def set_mode(
        self,
        user_id: int,
        mode: MemoryMode,
        *,
        version: int | None = None,
        context_id: int | None = None,
        generation: str | None = None,
    ) -> bool:
        self._require_enabled(user_id)
        async with self.repository._transaction() as db:
            if version is not None and (await self._state(db, user_id)).version != version:
                return False
            if context_id is not None and not await self._route_allows_write(
                db,
                user_id,
                context_id,
                generation,
            ):
                return False
            await db.execute(
                """INSERT INTO personal_memory_state(user_id, mode) VALUES (?, ?)
                   ON CONFLICT(user_id) DO UPDATE SET mode=excluded.mode, version=version+1
                   WHERE mode != excluded.mode""",
                (user_id, mode),
            )
            return True

    async def export(self, user_id: int) -> bytes:
        self._require_enabled(user_id)
        value = {
            "mode": (await self.state(user_id)).mode,
            "records": [asdict(record) for record in await self.list_records(user_id)],
        }
        return json.dumps(value, ensure_ascii=False, indent=2, default=str).encode()

    async def list_records(
        self,
        user_id: int,
        *,
        category: str | None = None,
        subject: str | None = None,
        project: str | None = None,
        active_only: bool = False,
    ) -> list[MemoryRecord]:
        if not self.settings.enable_long_term_memory or user_id <= 0:
            return []
        async with self.repository._transaction(write=False) as db:
            if active_only and (await self._state(db, user_id)).mode == "off":
                return []
            now = self.repository._now()
            rows = await db.execute_fetchall(
                """SELECT * FROM personal_memory WHERE user_id = ?
                   AND (expires_at IS NULL OR expires_at > ?)
                   AND (? IS NULL OR category = ?) AND (? IS NULL OR subject = ?)
                   AND (? IS NULL OR project = ? COLLATE NOCASE)
                   AND (? = 0 OR status = 'active')
                   ORDER BY updated_at DESC, id LIMIT 200""",
                (
                    user_id,
                    now.isoformat(),
                    category,
                    category,
                    subject,
                    subject,
                    project,
                    project,
                    active_only,
                ),
            )
        return [_record(row) for row in rows]

    async def retrieve(
        self, user_id: int, query: str, *, subjects: set[str] | None = None
    ) -> list[MemoryRecord]:
        if subjects is not None:
            active = await self.list_records(user_id, active_only=True)
            return [r for r in active if r.subject in subjects][
                : self.settings.memory_retrieval_max_records
            ]
        words = topics(query)
        if not words:
            return []
        records = await self.list_records(user_id, active_only=True)
        scored = [(len(words & topics(record.content)), record) for record in records]
        scored.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
        return [record for score, record in scored if score or record.category == "preference"][
            : self.settings.memory_retrieval_max_records
        ]

    async def remember(
        self,
        user_id: int,
        text: str,
        *,
        record_id: str | None = None,
        revision: int | None = None,
        context_id: int | None = None,
        message_id: int | None = None,
        generation: str | None = None,
    ) -> MemoryRecord:
        self._require_enabled(user_id)
        claim = parse_claim(text, self.settings.max_memory_record_chars)
        async with self.repository._transaction() as db:
            if context_id is not None and not await self._route_allows_write(
                db, user_id, context_id, generation
            ):
                raise ValueError("Этот диалог больше не разрешает сохранение памяти.")
            if (await self._state(db, user_id)).mode == "off":
                raise ValueError("Сначала включите память в /memory.")
            if record_id is not None:
                row = await self._find(db, user_id, record_id)
                if row is None or row["subject"] != claim.subject or row["revision"] != revision:
                    raise ValueError(
                        "Запись недоступна, изменилась или формулировка меняет её тему."
                    )
            record = await self._save(db, user_id, claim, "explicit")
            assert record is not None
            if message_id is not None and not await self.repository._claim_message(
                db,
                user_id,
                message_id,
                self.repository._now(),
                self.settings.dedup_retention_seconds,
            ):
                raise ValueError("Это сообщение уже обработано.")
            await self._bump(db, user_id)
            return record

    async def claim_extraction(self, source: ExtractionSource) -> bool:
        self._require_enabled(source.user_id)
        async with self.repository._transaction() as db:
            if not await self._eligible(db, source):
                return False
            now = self.repository._now()
            cursor = await db.execute(
                """UPDATE personal_memory_state SET last_extraction_at = ? WHERE user_id = ?
                   AND (last_extraction_at IS NULL OR last_extraction_at <= ?)""",
                (now.isoformat(), source.user_id, (now - timedelta(hours=1)).isoformat()),
            )
            return bool(cursor.rowcount)

    async def save_automatic(self, source: ExtractionSource) -> bool:
        self._require_enabled(source.user_id)
        claim = parse_claim(source.content, self.settings.max_memory_record_chars)
        async with self.repository._transaction() as db:
            if not await self._eligible(db, source):
                return False
            record = await self._save(db, source.user_id, claim, "automatic")
            if record:
                await self._bump(db, source.user_id)
            return record is not None

    async def _save(
        self, db: aiosqlite.Connection, user_id: int, claim: Claim, origin: MemoryOrigin
    ) -> MemoryRecord | None:
        now = self.repository._now()
        timestamp = now.isoformat()
        await db.execute(
            "DELETE FROM personal_memory WHERE user_id = ? AND expires_at <= ?",
            (user_id, timestamp),
        )
        rows = await db.execute_fetchall(
            "SELECT * FROM personal_memory WHERE user_id = ? AND subject = ?",
            (user_id, claim.subject),
        )
        row = next(iter(rows), None)
        old = _record(row) if row is not None else None
        if old is not None:
            if origin == "automatic" and (
                old.status == "active" or old.content.casefold() == claim.content.casefold()
            ):
                return None
            if old.status == "active" and old.content.casefold() == claim.content.casefold():
                return old
        count, total = next(
            iter(
                await db.execute_fetchall(
                    """SELECT COUNT(*), COALESCE(SUM(length(CAST(content AS BLOB)) +
               length(CAST(COALESCE(project, '') AS BLOB)) + 512), 0)
               FROM personal_memory WHERE user_id = ? AND subject != ?""",
                    (user_id, claim.subject),
                )
            )
        )
        size = len(claim.content.encode()) + len((claim.project or "").encode()) + 512
        if count >= self.settings.max_memory_records_per_user or total + size > 100 * 1024:
            raise ValueError("Лимит долговременной памяти исчерпан.")
        auto = origin == "automatic"
        expires = now + timedelta(seconds=self.settings.memory_retention_seconds) if auto else None
        record_id = old.id if old else uuid4().hex
        await db.execute(
            """INSERT INTO personal_memory
               (id, user_id, category, subject, content, origin, project, status, created_at,
                updated_at, confirmed_at, expires_at, revision, change_reason)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(user_id, subject) DO UPDATE SET
               content=excluded.content, origin=excluded.origin, project=excluded.project,
               status=excluded.status, updated_at=excluded.updated_at,
               confirmed_at=excluded.confirmed_at, expires_at=excluded.expires_at,
               revision=excluded.revision, change_reason=excluded.change_reason""",
            (
                record_id,
                user_id,
                claim.category,
                claim.subject,
                claim.content,
                origin,
                claim.project,
                "pending" if auto else "active",
                old.created_at.isoformat() if old else timestamp,
                timestamp,
                None if auto else timestamp,
                expires.isoformat() if expires else None,
                old.revision + 1 if old else 1,
                "extraction" if auto else ("correction" if old else "saved"),
            ),
        )
        row = await self._find(db, user_id, record_id)
        assert row is not None
        return _record(row)

    async def _find(
        self, db: aiosqlite.Connection, user_id: int, record_id: str
    ) -> aiosqlite.Row | None:
        rows = await db.execute_fetchall(
            """SELECT * FROM personal_memory WHERE user_id = ? AND id = ?
               AND (expires_at IS NULL OR expires_at > ?)""",
            (user_id, record_id, self.repository._now().isoformat()),
        )
        return next(iter(rows), None)

    @staticmethod
    async def _bump(db: aiosqlite.Connection, user_id: int) -> None:
        await db.execute(
            "UPDATE personal_memory_state SET version=version+1 WHERE user_id = ?", (user_id,)
        )

    async def confirm(
        self, user_id: int, record_id: str, revision: int, *, context_id: int | None = None
    ) -> bool:
        self._require_enabled(user_id)
        async with self.repository._transaction() as db:
            if context_id is not None and not await self._route_allows_write(
                db, user_id, context_id
            ):
                return False
            if (await self._state(db, user_id)).mode == "off":
                return False
            now = self.repository._now().isoformat()
            cursor = await db.execute(
                """UPDATE personal_memory SET status='active', origin='confirmed', confirmed_at=?,
                   updated_at=?, expires_at=NULL, revision=revision+1, change_reason='confirmed'
                   WHERE user_id=? AND id=? AND revision=?
                   AND status='pending' AND expires_at > ?""",
                (now, now, user_id, record_id, revision, now),
            )
            if cursor.rowcount:
                await self._bump(db, user_id)
            return bool(cursor.rowcount)

    async def delete(
        self,
        user_id: int,
        record_id: str | None = None,
        *,
        revision: int | None = None,
        version: int | None = None,
        context_id: int | None = None,
        generation: str | None = None,
    ) -> bool:
        self._require_enabled(user_id)
        async with self.repository._transaction() as db:
            if context_id is not None and not await self._route_allows_write(
                db,
                user_id,
                context_id,
                generation,
            ):
                return False
            if version is not None and (await self._state(db, user_id)).version != version:
                return False
            cursor = await db.execute(
                """DELETE FROM personal_memory WHERE user_id = ? AND (? IS NULL OR id = ?)
                   AND (? IS NULL OR revision = ?)""",
                (user_id, record_id, record_id, revision, revision),
            )
            if cursor.rowcount or record_id is None:
                await self._bump(db, user_id)
            return bool(cursor.rowcount) or record_id is None

    async def _eligible(self, db: aiosqlite.Connection, source: ExtractionSource) -> bool:
        if await self._state(db, source.user_id) != MemoryState("automatic", source.version):
            return False
        now = self.repository._now()
        rows = await db.execute_fetchall(
            """SELECT 1 FROM chats c JOIN conversation_routes r ON r.context_id = c.chat_id
               WHERE c.chat_id = ? AND c.generation = ? AND r.ttl_seconds IS NOT 0
               AND r.telegram_chat_id = ? AND r.owner_id = 0
               AND (julianday(?) - julianday(c.last_activity_at)) * 86400 <
                   COALESCE(min(r.ttl_seconds, ?), ?)
               AND EXISTS (SELECT 1 FROM messages m WHERE m.chat_id=c.chat_id
                           AND m.role='user' AND m.content=? AND m.memory_source_id=?
                           AND m.memory_source_version=? AND m.created_at > ?)
               AND NOT EXISTS (SELECT 1 FROM memory_exclusions e WHERE e.context_id = c.chat_id
                               AND e.generation = c.generation)""",
            (
                source.context_id,
                source.generation,
                source.user_id,
                now.isoformat(),
                self.settings.max_context_ttl_seconds,
                self.settings.context_ttl_seconds,
                source.content,
                source.message_id,
                source.version,
                (now - timedelta(seconds=self.settings.message_retention_seconds)).isoformat(),
            ),
        )
        return bool(rows)

    @staticmethod
    async def _route_allows_write(
        db: aiosqlite.Connection,
        user_id: int,
        context_id: int,
        generation: str | None = None,
    ) -> bool:
        return bool(
            await db.execute_fetchall(
                """SELECT 1 FROM conversation_routes WHERE context_id = ?
                   AND telegram_chat_id = ? AND owner_id = 0 AND ttl_seconds IS NOT 0
                   AND (? IS NULL OR EXISTS (
                     SELECT 1 FROM chats WHERE chat_id=? AND generation=?))""",
                (context_id, user_id, generation, context_id, generation),
            )
        )

    async def exclude_conversation(self, user_id: int, context_id: int) -> None:
        self._require_enabled(user_id)
        async with self.repository._transaction() as db:
            if not await self._route_allows_write(db, user_id, context_id):
                raise ValueError("Для этого диалога извлечение уже отключено.")
            await self.repository._ensure_chat(db, context_id, self.repository._now().isoformat())
            await db.execute(
                """INSERT INTO memory_exclusions(context_id, generation)
                   SELECT c.chat_id, c.generation FROM chats c
                   JOIN conversation_routes r ON r.context_id = c.chat_id
                   WHERE c.chat_id = ? AND r.telegram_chat_id = ?
                   ON CONFLICT(context_id) DO UPDATE SET generation=excluded.generation""",
                (context_id, user_id),
            )
            await self._bump(db, user_id)
