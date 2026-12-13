import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic

import pytest

from pakko.config import Settings
from pakko.llm.client import LLMUsage
from pakko.memory.repository import MIGRATIONS, SQLiteMemoryRepository
from pakko.request import RateLimitError, RequestBudget, SpendLimitError


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "test.sqlite3",
        user_requests_per_minute=1,
        user_requests_per_day=2,
    )


async def test_migrates_unversioned_database_and_reopens(settings: Settings) -> None:
    stamp = "2026-01-02T03:04:05+00:00"
    with sqlite3.connect(settings.database_path) as db:
        db.executescript(
            """CREATE TABLE chats (
                chat_id INTEGER PRIMARY KEY, summary TEXT,
                created_at TEXT NOT NULL, last_activity_at TEXT NOT NULL);
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL, created_at TEXT NOT NULL,
                FOREIGN KEY(chat_id) REFERENCES chats(chat_id) ON DELETE CASCADE);
            """
        )
        db.execute("INSERT INTO chats VALUES (1, 'legacy summary', ?, ?)", (stamp, stamp))
        db.execute("INSERT INTO messages VALUES (3, 1, 'user', 'legacy message', ?)", (stamp,))
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    await repository.init()
    context = await repository.get_context(1, 10)
    assert context.summary == "legacy summary"
    assert [(row.id, row.content) for row in context.messages] == [(3, "legacy message")]
    await repository.clear_chat(1)
    with sqlite3.connect(settings.database_path) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (len(MIGRATIONS),)
        assert db.execute("SELECT COUNT(*) FROM messages").fetchone() == (0,)


async def test_failed_migration_rolls_back_schema_and_data(settings: Settings) -> None:
    with sqlite3.connect(settings.database_path) as db:
        # A conflicting table causes migration 2 to fail after migration 1 has run.
        db.execute("CREATE TABLE processed_messages (old_field TEXT)")
        db.execute("INSERT INTO processed_messages VALUES ('preserve me')")
    repository = SQLiteMemoryRepository(settings.database_path)
    with pytest.raises(sqlite3.OperationalError, match="already exists"):
        await repository.init()
    with sqlite3.connect(settings.database_path) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (0,)
        assert db.execute("SELECT old_field FROM processed_messages").fetchone() == ("preserve me",)
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='chats'").fetchone()


async def test_migration_keeps_v4_history_routes_and_ledger(settings: Settings) -> None:
    stamp = "2026-01-02T03:04:05+00:00"
    with closing(sqlite3.connect(settings.database_path)) as db, db:
        for migration in MIGRATIONS[:4]:
            for sql in migration:
                db.execute(sql)
        db.execute("PRAGMA user_version=4")
        db.execute(
            """INSERT INTO chats(chat_id, generation, created_at, last_activity_at)
               VALUES (20, 'existing', ?, ?)""",
            (stamp, stamp),
        )
        db.execute(
            """INSERT INTO messages(chat_id, role, content, created_at)
               VALUES (20, 'user', 'existing message', ?)""",
            (stamp,),
        )
        db.execute(
            """INSERT INTO conversation_routes(telegram_chat_id, thread_id, owner_id,
               legacy_private, timezone) VALUES (20, 0, 0, 1, 'Europe/Moscow')""",
        )
        db.execute(
            "INSERT INTO llm_attempts(user_id, created_at, cost_microusd) VALUES (20, ?, 4500)",
            (stamp,),
        )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    assert (await repository.list_messages(20))[0].content == "existing message"
    route = await repository.conversation(20, None, None)
    assert route.effective_timezone == "Europe/Moscow"
    assert route.user_timezone == "Europe/Moscow"
    with closing(sqlite3.connect(settings.database_path)) as db:
        assert db.execute("SELECT user_id, cost_microusd FROM llm_attempts").fetchall() == [
            (20, 4500)
        ]
        assert db.execute("SELECT COUNT(*) FROM personal_memory_state").fetchone() == (0,)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)


async def test_public_answer_history_follows_legacy_and_explicit_links_inside_dialog(settings):
    repo = SQLiteMemoryRepository(settings.database_path)
    await repo.init()
    context = await repo.get_context(31, 0)
    assert await repo.append_exchange(
        31, "Первый публичный вопрос", "Первый ответ", public_search_owner=31
    )
    assert await repo.append_exchange(64, "Чужой вопрос", "Чужой ответ", public_search_owner=31)
    assert await repo.append_exchange(
        31, "Уточнение", "Уточнённый ответ", public_search_owner=31, continues_public_search=True
    )
    records = await repo.list_messages(31)
    reply_to = records[-1].id
    assert await repo.append_exchange(31, "Новая тема", "Новый ответ")
    assert await repo.append_exchange(
        31,
        "Возвращение к уточнению",
        "Ответ на продолжение",
        public_search_owner=31,
        continues_public_search=True,
        public_search_parent=reply_to,
    )
    answer_id = (await repo.list_messages(31))[-1].id
    history = await repo.answer_history(31, context.generation, answer_id, 31, 10)
    assert [row.content for row in history if row.role == "user"] == [
        "Первый публичный вопрос",
        "Уточнение",
        "Возвращение к уточнению",
    ]
    other_owner = await repo.answer_history(31, context.generation, answer_id, 64, 10)
    assert [row.content for row in other_owner] == [
        "Возвращение к уточнению",
        "Ответ на продолжение",
    ]


async def test_admission_survives_restart_and_uses_utc_windows(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 1, 1, 23, 55, tzinfo=UTC)
    monkeypatch.setattr(SQLiteMemoryRepository, "_now", staticmethod(lambda: now))
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    assert await repository.admit_message(1, 50, 1, settings)
    restarted = SQLiteMemoryRepository(settings.database_path)
    await restarted.init()
    assert not await restarted.admit_message(1, 50, 1, settings)
    with pytest.raises(RateLimitError):
        await restarted.admit_message(2, 51, 1, settings)
    now += timedelta(minutes=2)
    assert await restarted.admit_message(2, 51, 1, settings)
    now += timedelta(minutes=2)
    with pytest.raises(RateLimitError):
        await restarted.admit_message(2, 52, 1, settings)
    now += timedelta(minutes=2)
    assert await restarted.admit_message(2, 52, 1, settings)


async def test_finance_settles_usage_and_resets_the_month(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 1, 31, 23, 55, tzinfo=UTC)
    monkeypatch.setattr(SQLiteMemoryRepository, "_now", staticmethod(lambda: now))
    settings = settings.model_copy(update={"global_monthly_budget_usd": 0.1})
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    first = await repository.reserve_cost(1, 0.10, settings)
    await repository.settle_cost(first, LLMUsage(estimated_cost_usd=0.02))
    await repository.reserve_cost(2, 0.08, settings)
    restarted = SQLiteMemoryRepository(settings.database_path)
    await restarted.init()
    with pytest.raises(SpendLimitError):
        await restarted.reserve_cost(None, 0.01, settings)
    now += timedelta(minutes=5)
    await restarted.reserve_cost(None, 0.10, settings)


async def test_expired_history_is_removed_without_visiting_the_chat(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(SQLiteMemoryRepository, "_now", staticmethod(lambda: now))
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    await repository.append_exchange(1, "question", "answer")
    await repository.append_exchange(2, "active question", "active answer")
    now += timedelta(seconds=settings.context_ttl_seconds + 1)
    await repository.cleanup(settings, active_chats=(2,))
    assert (await repository.status(1)).last_activity_at is None
    assert (await repository.status(2)).message_count == 2
    await repository.cleanup(settings)
    assert (await repository.status(2)).last_activity_at is None


@pytest.mark.parametrize("scope", ["user_daily_budget_usd", "global_daily_budget_usd"])
async def test_daily_spend_limits_prevent_a_second_attempt(settings: Settings, scope: str) -> None:
    settings = settings.model_copy(update={scope: 0.1})
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    await repository.reserve_cost(1, 0.06, settings)
    with pytest.raises(SpendLimitError):
        await repository.reserve_cost(1, 0.06, settings)
    if scope == "user_daily_budget_usd":
        await repository.reserve_cost(2, 0.06, settings)


async def test_clear_redelivery_cannot_erase_newer_history(settings: Settings) -> None:
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    assert await repository.clear_chat(1, message_id=10, dedup_seconds=3600)
    await repository.append_exchange(1, "new question", "new answer")
    assert not await repository.clear_chat(1, message_id=10, dedup_seconds=3600)
    assert (await repository.status(1)).message_count == 2


async def test_sqlite_write_lock_cannot_outlast_request_budget(settings: Settings) -> None:
    settings = settings.model_copy(update={"max_answer_seconds": 0.1})
    repository = SQLiteMemoryRepository(settings.database_path, busy_timeout_seconds=2)
    await repository.init()
    with closing(sqlite3.connect(settings.database_path, isolation_level=None)) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        started = monotonic()
        with pytest.raises((TimeoutError, sqlite3.OperationalError)):
            async with RequestBudget.start(settings).timeout():
                await repository.admit_message(1, 10, 1, settings)
        assert monotonic() - started < 0.6

    assert await repository.admit_message(1, 10, 1, settings)


async def test_migrate_delivered_v9_exchange_and_compact_without_losing_receipt(settings):
    stamp = datetime.now(UTC).isoformat()
    with closing(sqlite3.connect(settings.database_path)) as db:
        for version in MIGRATIONS[:9]:
            for sql in version:
                db.execute(sql)
        db.execute("PRAGMA user_version=9")
        db.execute(
            "INSERT INTO chats(chat_id,created_at,last_activity_at,generation) "
            "VALUES (7,?,?,'old')",
            (stamp, stamp),
        )
        for role, content in [
            ("user", "first"),
            ("assistant", "original"),
            ("user", "next"),
            ("assistant", "last"),
        ]:
            db.execute(
                "INSERT INTO messages(chat_id,role,content,created_at) VALUES (7,?,?,?)",
                (role, content, stamp),
            )
        db.execute(
            "INSERT INTO answer_receipts(context_id,assistant_message_id,"
            "user_id,telegram_message_id) VALUES(7,2,7,18)"
        )
        db.commit()
    repo = SQLiteMemoryRepository(settings.database_path)
    await repo.init()
    route = await repo.conversation(7, None, None, legacy_private=True)
    snapshot = await repo.summary_snapshot(7, 4, 2)
    assert snapshot and await repo.commit_summary(snapshot, "state")
    assert not await repo.commit_summary(snapshot, "outdated")
    await repo.init()
    assert await repo.receipt_answer_id(route, 7, 18, settings) == 2
    assert (await repo.answer_history(7, "old", 2, 7, 2))[-1].content == "original"
    assert not await repo.summary_snapshot(7, 4, 2)
    with closing(sqlite3.connect(settings.database_path)) as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
