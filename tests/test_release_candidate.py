import asyncio
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from statistics import median, quantiles
from time import perf_counter
from unittest.mock import AsyncMock

from aiogram import Bot, Dispatcher
from aiogram.types import Chat, Message, Update, User

from evals.conversational import TelegramTransport
from evals.run import BenchmarkSettings
from pakko.assistant import AssistantService
from pakko.llm.client import LLMResult, LLMUsage, OpenAIResponsesClient
from pakko.memory.repository import MIGRATIONS, SQLiteMemoryRepository
from pakko.memory.service import MemoryService
from pakko.request import RequestSlots
from pakko.scheduling import ReminderService, ReminderSpec
from pakko.summarization.service import SummarizationService
from pakko.telegram.handlers import build_router
from pakko.telegram.reminders import deliver_reminder
from pakko.tools.control import ControlInterpretation


async def test_burst_drains_while_scheduled_generation_is_running(tmp_path):
    settings = BenchmarkSettings(
        TELEGRAM_BOT_TOKEN="123456:placeholder",
        OPENAI_API_KEY="unused",
        DATABASE_PATH=tmp_path / "burst.sqlite3",
        enable_reminders=True,
        enable_scheduled_queries=True,
        enable_web_search=False,
        scheduled_run_budget_usd=0.1,
        scheduled_daily_budget_usd=0.2,
        max_concurrent_requests=3,
        max_pending_requests=5,
        telegram_streaming_mode="off",
    )
    repo = SQLiteMemoryRepository(settings.database_path)
    await repo.init()
    scheduler = ReminderService(settings, repo)
    now = datetime(2026, 12, 6, 8, tzinfo=UTC)
    job = await scheduler.create_reminder(
        92,
        ReminderSpec(
            "Generate a prompt",
            datetime(2026, 12, 6, 9),
            "UTC",
            "daily",
            kind="query",
            title="Daily prompt",
        ),
        now,
        confirmed=True,
    )
    (lease,) = await scheduler.claim(job.due)
    background_started, background_release = asyncio.Event(), asyncio.Event()
    interactive_release, queue_saturated = asyncio.Event(), asyncio.Event()
    active = peak = 0
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.structured_response.return_value = ControlInterpretation(
        actions=[], answer="", intent="answer", requests=[], answer_requires_actions=False
    )

    async def generate(messages, *, budget, **kwargs):
        nonlocal active, peak
        if budget.operation == "scheduled":
            background_started.set()
            await background_release.wait()
            text = "Scheduled answer"
        else:
            active += 1
            peak = max(active, peak)
            try:
                await interactive_release.wait()
            finally:
                active -= 1
            text = "Interactive answer"
        return LLMResult(text, LLMUsage(), settings.openai_model)

    llm.create_response.side_effect = generate
    summary = SummarizationService(settings, repo, llm)
    assistant = AssistantService(settings, MemoryService(settings, repo), llm, summary)
    slots = RequestSlots(settings)
    dp = Dispatcher()
    dp.include_router(build_router(settings, assistant, repo, slots))
    transport = TelegramTransport()
    duration_ms = []

    async def send(bot, user_id):
        start = perf_counter()
        message = Message(
            message_id=1,
            date=datetime.now(UTC),
            chat=Chat(id=user_id, type="private"),
            from_user=User(id=user_id, first_name="Evaluation", is_bot=False),
            text="Explain how a sailboat moves upwind.",
        )
        await dp.feed_update(bot, Update(update_id=user_id, message=message))
        duration_ms.append((perf_counter() - start) * 1000)
        if len(duration_ms) == 16:
            queue_saturated.set()

    async with Bot("123456:placeholder", session=transport) as bot:
        async with asyncio.timeout(12), asyncio.TaskGroup() as work:
            work.create_task(
                deliver_reminder(bot, scheduler, lease, assistant=assistant, clock=lambda: job.due)
            )
            await background_started.wait()
            burst = [work.create_task(send(bot, user_id)) for user_id in range(1000, 1024)]
            await queue_saturated.wait()
            interactive_release.set()
            await asyncio.gather(*burst)
            assert not any("Scheduled answer" in text for text in transport.messages.values())
            background_release.set()
        await send(bot, 1100)
    messages = list(transport.messages.values())
    accepted = sum("Interactive answer" in text for text in messages)
    saturated = sum("Сейчас слишком много запросов" in text for text in messages)
    assert accepted + saturated == 25
    assert accepted > 1 and saturated > 0
    assert peak == 3 and not slots.active_chats
    assert "Interactive answer" in messages[-1]
    assert sum("Scheduled answer" in text for text in messages) == 1
    (scheduled,) = await scheduler.list_reminders(92)
    assert scheduled.last_outcome == "sent" and scheduled.due == job.due + timedelta(days=1)
    print(
        f"accepted={accepted} saturated={saturated} peak={peak} "
        f"p50_ms={median(duration_ms):.1f} p95_ms={quantiles(duration_ms, n=20)[-1]:.1f}"
    )


async def test_migration_and_backup_preserve_v6_data(tmp_path):
    database = tmp_path / "v6.sqlite3"
    backup = tmp_path / "backup.sqlite3"
    restored = tmp_path / "restored.sqlite3"
    stamp = "2026-12-06T09:00:00+00:00"
    projections = {
        "user_preferences": "user_id, language, timezone",
        "chats": "chat_id, generation, summary",
        "messages": "id, chat_id, role, content",
        "personal_memory": "id, user_id, content, status, revision",
        "reminders": "id, user_id, kind, rule, due_at, status, run_budget_usd",
        "llm_attempts": "user_id, operation, cost_microusd",
        "answer_links": "link_id, user_id, user_message_id, assistant_message_id, sources",
        "answer_feedback": "link_id, user_id, rating",
    }

    def contents(db):
        return {
            table: db.execute(f"SELECT {columns} FROM {table}").fetchall()
            for table, columns in projections.items()
        }

    with closing(sqlite3.connect(database)) as db, db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        for migration in MIGRATIONS[:6]:
            for sql in migration:
                db.execute(sql)
        db.execute("PRAGMA user_version=6")
        db.execute("INSERT INTO user_preferences VALUES (7, 'en', 'Europe/Moscow')")
        db.execute(
            "INSERT INTO chats VALUES (7, 'summary', ?, ?, 'generation', 1, ?)",
            (stamp, stamp, stamp),
        )
        db.executemany(
            "INSERT INTO messages(id, chat_id, role, content, created_at) VALUES (?, 7, ?, ?, ?)",
            [(1, "user", "question", stamp), (2, "assistant", "answer", stamp)],
        )
        db.execute("INSERT INTO personal_memory_state(user_id, mode) VALUES (7, 'explicit')")
        db.execute(
            "INSERT INTO personal_memory VALUES ('fact', 7, 'profile', 'hobby', "
            "'sailing', 'explicit', NULL, 'active', ?, ?, ?, NULL, 1, 'saved')",
            (stamp, stamp, stamp),
        )
        db.execute(
            "INSERT INTO reminders(id, user_id, content, local_start, timezone, rule, "
            "weekdays, due_at, available_at, status, updated_at, kind, run_budget_usd) "
            "VALUES ('job', 7, 'Digest', '2026-12-07T09:00:00', 'Europe/Moscow', "
            "'daily', '[]', 1796623200, 1796623200, 'pending', 1796547600, 'query', .15)"
        )
        db.execute(
            "INSERT INTO llm_attempts(user_id, created_at, cost_microusd, operation) "
            "VALUES (7, ?, 4500, 'scheduled')",
            (stamp,),
        )
        db.execute(
            "INSERT INTO answer_links VALUES ('link', 7, 'generation', 7, 0, 7, '[23]', "
            "23, 1, 2, ?, ?, '[]', '[\"https://example.org\"]', '[]', 'model', 'v2', "
            "'standard', 1, 0)",
            (stamp, stamp),
        )
        db.execute("INSERT INTO answer_feedback VALUES ('link', 7, 'positive', ?)", (stamp,))
        db.commit()
        expected = contents(db)
        with closing(sqlite3.connect(backup)) as target:
            db.backup(target)

    with closing(sqlite3.connect(backup)) as source, closing(sqlite3.connect(restored)) as target:
        source.backup(target)
        assert target.execute("PRAGMA user_version").fetchone() == (6,)
        assert contents(target) == expected

    for path in (database, restored):
        for _ in range(2):
            await SQLiteMemoryRepository(path).init()
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("PRAGMA user_version").fetchone() == (len(MIGRATIONS),)
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert not db.execute("PRAGMA foreign_key_check").fetchall()
            assert contents(db) == expected
