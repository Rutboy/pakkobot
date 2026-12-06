import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from pakko.config import Settings
from pakko.memory.repository import SQLiteMemoryRepository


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
