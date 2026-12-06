import asyncio
from datetime import UTC, datetime, timedelta
from sqlite3 import connect
from unittest.mock import AsyncMock

import pytest

from pakko.config import Settings
from pakko.memory.repository import MIGRATIONS, SQLiteMemoryRepository


@pytest.fixture
async def scheduler(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "reminders.sqlite3",
        enable_reminders=True,
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    return settings, repository


async def test_reminder_delivery_uses_the_source_private_topic(scheduler):
    from pakko.scheduling import ReminderService, ReminderSpec
    from pakko.telegram.reminders import deliver_reminder

    settings, repository = scheduler
    service = ReminderService(settings, repository)
    route = await repository.conversation(12, 27, None)
    now = datetime(2026, 12, 8, 8, tzinfo=UTC)
    job = await service.create_reminder(
        12,
        ReminderSpec("Topic reminder", datetime(2026, 12, 8, 9), "UTC"),
        now,
        context_id=route.context_id,
    )
    (lease,) = await service.claim(job.due)
    bot = AsyncMock()
    await deliver_reminder(bot, service, lease, clock=lambda: job.due)
    assert bot.send_message.await_args.kwargs["message_thread_id"] == 27
    assert (await service.list_reminders(12))[0].last_outcome == "sent"


async def test_due_job_has_one_lease_after_restart(scheduler):
    from pakko.scheduling import ReminderService, ReminderSpec

    settings, repository = scheduler
    before = datetime(2026, 12, 9, 8, 00, tzinfo=UTC)
    due = before + timedelta(minutes=5)
    original = ReminderService(settings, repository)
    reminder = await original.create_reminder(
        12, ReminderSpec("Проверить отчёт", due.replace(tzinfo=None), "UTC"), before
    )
    restarted_repo = SQLiteMemoryRepository(settings.database_path)
    await restarted_repo.init()
    restarted = ReminderService(settings, restarted_repo)
    jobs = await asyncio.gather(original.claim(due), restarted.claim(due))
    leases = [lease for batch in jobs for lease in batch]
    assert len(leases) == 1
    assert leases[0].reminder.id == reminder.id
    assert await restarted.finish(leases[0], due, "sent")
    assert not await original.claim(due)
    assert (await original.list_reminders(12))[0].status == "sent"


async def test_expired_lease_is_reclaimed_and_old_worker_cannot_finish(scheduler):
    from pakko.scheduling import ReminderService, ReminderSpec

    settings, repository = scheduler
    reminders = ReminderService(settings, repository)
    before = datetime(2026, 12, 9, 8, 0, tzinfo=UTC)
    due = before + timedelta(minutes=5)
    await reminders.create_reminder(
        12, ReminderSpec("Отчёт", due.replace(tzinfo=None), "UTC"), before
    )
    (lease,) = await reminders.claim(due)
    now = due + timedelta(minutes=2)
    (retry,) = await reminders.claim(now)
    assert retry.token != lease.token
    assert not await reminders.finish(lease, now, "sent")
    assert await reminders.finish(retry, now, "sent")


async def test_daily_wall_clock_survives_dst_and_revocation(scheduler):
    from pakko.scheduling import ReminderService, ReminderSpec

    settings, repository = scheduler
    reminders = ReminderService(settings, repository)
    before = datetime(2026, 3, 27, 8, 0, tzinfo=UTC)
    spec = ReminderSpec("Проверить отчёт", datetime(2026, 3, 28, 9, 0), "Europe/Berlin", "daily")
    reminder = await reminders.create_reminder(12, spec, before)
    assert not await reminders.cancel_reminder(13, reminder.id, reminder.revision)
    assert reminder.due == datetime(2026, 3, 28, 8, 0, tzinfo=UTC)
    (lease,) = await reminders.claim(reminder.due)
    assert await reminders.finish(lease, reminder.due, "sent")
    (updated,) = await reminders.list_reminders(12)
    assert updated.due == datetime(2026, 3, 29, 7, 0, tzinfo=UTC)
    assert await reminders.cancel_reminder(12, updated.id, updated.revision)
    assert not await reminders.claim(updated.due)


async def test_late_jobs_are_skipped_without_a_burst(scheduler):
    from pakko.scheduling import ReminderService, ReminderSpec

    settings, repository = scheduler
    reminders = ReminderService(settings, repository)
    before = datetime(2026, 12, 8, 8, 0, tzinfo=UTC)
    await reminders.create_reminder(
        12, ReminderSpec("Разово", datetime(2026, 12, 8, 9, 0), "UTC"), before
    )
    recurring = await reminders.create_reminder(
        12, ReminderSpec("Регулярно", datetime(2026, 12, 8, 9, 0), "UTC", "daily"), before
    )
    now = datetime(2026, 12, 10, 12, tzinfo=UTC)
    assert not await reminders.claim(now)
    statuses = {job.id: job for job in await reminders.list_reminders(12)}
    assert statuses[recurring.id].due == datetime(2026, 12, 11, 9, tzinfo=UTC)
    assert statuses[recurring.id].status == "pending"
    assert any(job.status == "missed" for job in statuses.values())


async def test_relative_reminder_preserves_dst_fold(scheduler):
    from pakko.scheduling import ReminderService
    from pakko.telegram.reminders import parse_natural

    settings, repository = scheduler
    reminders = ReminderService(settings, repository)
    before = datetime(2026, 10, 25, 0, 30, tzinfo=UTC)
    spec = parse_natural("Напомни через один час проверить отчёт", before, "Europe/Berlin")
    job = await reminders.create_reminder(12, spec, before)
    assert job.due == datetime(2026, 10, 25, 1, 30, tzinfo=UTC)


async def test_expired_backlog_does_not_block_fresh_reminder(scheduler):
    from pakko.scheduling import ReminderService, ReminderSpec

    settings, repository = scheduler
    settings = settings.model_copy(update={"scheduler_max_concurrent_jobs": 1})
    reminders = ReminderService(settings, repository)
    before = datetime(2026, 12, 8, 8, tzinfo=UTC)
    now = datetime(2026, 12, 10, 12, tzinfo=UTC)
    await reminders.create_reminder(
        12, ReminderSpec("Устаревшее", datetime(2026, 12, 8, 9), "UTC"), before
    )
    fresh = await reminders.create_reminder(
        12, ReminderSpec("Текущее", now.replace(tzinfo=None), "UTC"), before
    )
    (job,) = await reminders.claim(now)
    assert job.reminder.id == fresh.id


async def test_daily_news_searches_and_delivers_digest_then_advances(scheduler):
    from pakko.assistant.service import AssistantService
    from pakko.llm.client import LLMResult, LLMUsage, OpenAIResponsesClient
    from pakko.llm.evidence import Citation, EvidenceBundle, Source
    from pakko.memory.service import MemoryService
    from pakko.scheduling import ReminderService, ReminderSpec
    from pakko.search.decision import SearchPolicy
    from pakko.summarization.service import SummarizationService
    from pakko.telegram.reminders import deliver_reminder

    settings, repository = scheduler
    settings = settings.model_copy(
        update={
            "enable_scheduled_queries": True,
            "enable_web_search": True,
            "scheduled_run_budget_usd": 0.15,
            "scheduled_daily_budget_usd": 0.50,
            "answer_quality_mode": "off",
        }
    )
    service = ReminderService(settings, repository)
    before = datetime(2026, 12, 8, 8, 0, tzinfo=UTC)
    spec = ReminderSpec(
        "Подготовь дайджест главных новостей об ИИ со ссылками",
        datetime(2026, 12, 9, 9),
        "Europe/Moscow",
        "daily",
        kind="query",
        title="Главные новости ИИ",
        use_web=True,
    )
    job = await service.create_reminder(12, spec, before, confirmed=True)
    (lease,) = await service.claim(job.due)
    llm = AsyncMock(spec=OpenAIResponsesClient)
    source = "https://example.org/release"

    async def search(messages, **kwargs):
        assert kwargs["search_policy"] == SearchPolicy.REQUIRED
        assert kwargs["budget"].operation == "scheduled"
        assert kwargs["budget"].spend_limit_usd == 0.15
        assert "дайджест" in repr(messages)
        assert "local_tools" not in kwargs
        return LLMResult(
            f"Вышла новая версия модели. [Источник]({source})",
            LLMUsage(web_search_calls=1),
            settings.openai_model,
            web_search_used=True,
            evidence=EvidenceBundle(
                (Source("s1", source, None, "example.org", datetime.now(UTC)),),
                (Citation("s1", 0, 0, 7, "Release"),),
            ),
        )

    llm.create_response.side_effect = search
    assistant = AssistantService(
        settings,
        MemoryService(settings, repository),
        llm,
        SummarizationService(settings, repository, llm),
    )
    bot = AsyncMock()
    await deliver_reminder(bot, service, lease, assistant=assistant, clock=lambda: job.due)
    sent = bot.send_message.await_args
    assert sent.args[0] == 12
    assert "Вышла новая версия модели" in sent.args[1] and source in sent.args[1]
    assert "Подготовь дайджест" not in sent.args[1]
    (next_run,) = await service.list_reminders(12)
    assert next_run.last_outcome == "sent"
    assert next_run.due == datetime(2026, 12, 10, 6, 0, tzinfo=UTC)


async def test_monitor_silent_until_cited_release_meets_condition(scheduler):
    from pakko.assistant.service import AssistantService
    from pakko.llm.client import LLMResult, LLMUsage, OpenAIResponsesClient
    from pakko.llm.evidence import Citation, EvidenceBundle, Source
    from pakko.memory.service import MemoryService
    from pakko.scheduling import ReminderService, ReminderSpec
    from pakko.summarization.service import SummarizationService
    from pakko.telegram.reminders import deliver_reminder
    from pakko.tools.scheduling import MonitorObservation

    settings, repository = scheduler
    settings = settings.model_copy(
        update={
            "enable_monitoring": True,
            "enable_web_search": True,
            "scheduled_run_budget_usd": 0.15,
            "scheduled_daily_budget_usd": 0.50,
        }
    )
    service = ReminderService(settings, repository)
    now = datetime(2026, 12, 8, 8, tzinfo=UTC)
    await service.create_reminder(
        12,
        ReminderSpec(
            "Check the latest release",
            datetime(2026, 12, 8, 9),
            "UTC",
            "daily",
            kind="monitor",
            title="Release watch",
            condition="Version 2.0 becomes stable",
        ),
        now,
        confirmed=True,
    )
    source = "https://example.org/stable"
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.create_response.side_effect = [
        LLMResult(
            f"Version 2.0, published 2026-12-08. [Release]({source})",
            LLMUsage(),
            settings.openai_model,
            web_search_used=True,
            evidence=EvidenceBundle(
                (Source("s1", source, None, "example.org", datetime.now(UTC)),),
                (Citation("s1", 0, 0, 7, "Release"),),
            ),
        )
        for _ in range(3)
    ]
    llm.structured_response.side_effect = [
        MonitorObservation(
            kind="version",
            value="2.0",
            published_on="2026-12-08",
            source=source,
            condition_met=met,
            change_only=False,
        )
        for met in (False, True, True)
    ]
    assistant = AssistantService(
        settings,
        MemoryService(settings, repository),
        llm,
        SummarizationService(settings, repository, llm),
    )
    bot = AsyncMock()
    for day, delivered in ((8, 0), (9, 1), (10, 1)):
        due = datetime(2026, 12, day, 9, tzinfo=UTC)
        (lease,) = await service.claim(due)
        await deliver_reminder(bot, service, lease, assistant=assistant, clock=lambda due=due: due)
        assert bot.send_message.await_count == delivered
    assert "Version 2.0" in bot.send_message.await_args.args[1]


async def test_background_budget_and_generation_are_reserved_once(scheduler):
    from pakko.request import SpendLimitError
    from pakko.scheduling import ReminderService, ReminderSpec

    settings, repository = scheduler
    settings = settings.model_copy(
        update={
            "enable_scheduled_queries": True,
            "scheduled_run_budget_usd": 0.10,
            "scheduled_daily_budget_usd": 0.20,
            "global_daily_budget_usd": 0.15,
        }
    )
    await repository.reserve_cost(12, 0.06, settings, operation="scheduled")
    with pytest.raises(SpendLimitError):
        await repository.check_scheduled_cost(12, 0.10, settings)
    with pytest.raises(SpendLimitError):
        await repository.reserve_cost(13, 0.10, settings, operation="scheduled")
    settings = settings.model_copy(update={"global_daily_budget_usd": 0.50})
    await repository.reserve_cost(13, 0.10, settings, operation="scheduled")
    with pytest.raises(SpendLimitError):
        await repository.reserve_cost(14, 0.05, settings, operation="scheduled")
    settings = settings.model_copy(update={"scheduled_daily_budget_usd": 0.50})
    service = ReminderService(settings, repository)
    now = datetime(2026, 12, 8, 8, tzinfo=UTC)
    job = await service.create_reminder(
        12,
        ReminderSpec(
            "Generate a writing prompt",
            datetime(2026, 12, 8, 9),
            "UTC",
            "daily",
            kind="query",
            title="Writing prompt",
        ),
        now,
        confirmed=True,
    )
    (first,) = await service.claim(job.due)
    assert await service.begin_generation(first, job.due)
    later = job.due + timedelta(minutes=3)
    (recovered,) = await service.claim(later)
    assert not await service.begin_generation(recovered, later)
    assert not await service.stage_result(first, later, "stale text", None)
    assert await service.finish(recovered, later, "failed")
    (updated,) = await service.list_reminders(12)
    assert updated.error_count == 1
    assert updated.due == job.due + timedelta(days=1)


async def test_legacy_reminders_and_conflicting_preferences_migrate(tmp_path):
    from pakko.scheduling import ReminderService

    path = tmp_path / "stage5.db"
    with connect(path) as db:
        for statements in MIGRATIONS[:5]:
            for statement in statements:
                db.execute(statement)
        db.execute("PRAGMA user_version=5")
        db.execute(
            """INSERT INTO reminders
               (id,user_id,content,local_start,timezone,rule,weekdays,due_at,available_at,
                status,updated_at,revision)
               VALUES ('original',12,'Legacy','2026-12-08T09:00:00','UTC','weekly','',
                 1796720400,1796720400,'pending',0,4)"""
        )
        db.executemany(
            """INSERT INTO conversation_routes
               (telegram_chat_id,thread_id,owner_id,language,timezone)
               VALUES (12,?,0,?,?)""",
            [(0, "en", "Europe/London"), (1, "en", "Europe/Moscow")],
        )
    db.close()
    repository = SQLiteMemoryRepository(path)
    await repository.init()
    await repository.init()
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        enable_reminders=True,
    )
    (job,) = await ReminderService(settings, repository).list_reminders(12)
    assert (job.id, job.revision, job.spec.kind, job.spec.rule) == (
        "original",
        4,
        "reminder",
        "weekly",
    )
    assert job.due == datetime(2026, 12, 8, 9, tzinfo=UTC)
    assert await repository.user_preferences(12) == ("en", None)
    assert (await repository.conversation(12, 0, None)).effective_timezone == "Europe/London"
    assert (await repository.conversation(12, 1, None)).effective_timezone == "Europe/Moscow"
    assert (await repository.conversation(12, 2, None)).ui_language == "en"
    assert (await repository.conversation(13, 0, None)).ui_language is None


async def test_pause_resume_and_revocation_while_leased(scheduler):
    from pakko.scheduling import ReminderService, ReminderSpec

    settings, repository = scheduler
    service = ReminderService(settings, repository)
    route = await repository.conversation(12, 4, None)
    now = datetime(2026, 12, 8, 8, tzinfo=UTC)
    job = await service.create_reminder(
        12,
        ReminderSpec("Reminder", datetime(2026, 12, 8, 9), "UTC", "daily"),
        now,
        context_id=route.context_id,
    )
    (lease,) = await service.claim(job.due)
    assert await service.set_paused(job, True, job.due)
    assert not await service.is_leased(lease, job.due)
    assert not await service.finish(lease, job.due, "sent")
    (paused,) = await service.list_reminders(12)
    assert paused.status == "paused"
    assert await service.set_paused(paused, False, job.due + timedelta(hours=1))
    (resumed,) = await service.list_reminders(12)
    assert resumed.due == job.due + timedelta(days=1)
    await repository.set_conversation_preference(route, "ttl_seconds", 0)
    assert not await service.permitted_at_runtime(resumed)


async def test_delivery_retry_resumes_at_first_unconfirmed_chunk(scheduler):
    from aiogram.exceptions import TelegramRetryAfter
    from aiogram.methods import SendMessage

    from pakko.scheduling import ReminderService, ReminderSpec
    from pakko.telegram.reminders import deliver_reminder

    settings, repository = scheduler
    settings = settings.model_copy(
        update={
            "enable_scheduled_queries": True,
            "scheduled_run_budget_usd": 0.1,
            "scheduled_daily_budget_usd": 0.5,
        }
    )
    service = ReminderService(settings, repository)
    now = datetime(2026, 12, 8, 8, tzinfo=UTC)
    job = await service.create_reminder(
        12,
        ReminderSpec(
            "Write today's digest",
            datetime(2026, 12, 8, 9),
            "UTC",
            "daily",
            kind="query",
            title="Digest",
        ),
        now,
        confirmed=True,
    )
    (generation,) = await service.claim(job.due)
    assert await service.begin_generation(generation, job.due)
    digest = ("first section " * 280) + "\n\n[last source](https://example.org/end)"
    assert await service.stage_result(generation, job.due, digest, None)
    assert await service.finish(generation, job.due, "retry")
    first_delivery = job.due + timedelta(seconds=30)
    (lease,) = await service.claim(first_delivery)
    bot = AsyncMock()
    bot.send_message.side_effect = [
        None,
        TelegramRetryAfter(SendMessage(chat_id=12, text="chunk"), "limit", 1),
        None,
    ]
    await deliver_reminder(bot, service, lease, clock=lambda: first_delivery)
    retry = first_delivery + timedelta(seconds=60)
    (lease,) = await service.claim(retry)
    assert lease.reminder.delivered_chunks == 1
    await deliver_reminder(bot, service, lease, clock=lambda: retry)
    messages = [call.args[1] for call in bot.send_message.await_args_list]
    assert len(messages) == 3
    assert messages[0] != messages[1] == messages[2]
    assert "https://example.org/end" in messages[2]
    (updated,) = await service.list_reminders(12)
    assert updated.last_outcome == "sent"


async def test_elapsed_intervals_keep_utc_spacing_across_dst(scheduler):
    from pakko.scheduling import ReminderService, ReminderSpec

    settings, repository = scheduler
    service = ReminderService(settings, repository)
    before = datetime(2026, 3, 29, 0, tzinfo=UTC)
    job = await service.create_reminder(
        12,
        ReminderSpec(
            "Check the clock",
            datetime(2026, 3, 29, 1, 30),
            "Europe/Berlin",
            "interval",
            interval_minutes=60,
        ),
        before,
    )
    (lease,) = await service.claim(job.due)
    assert await service.finish(lease, job.due, "sent")
    (updated,) = await service.list_reminders(12)
    assert updated.due == datetime(2026, 3, 29, 1, 30, tzinfo=UTC)
