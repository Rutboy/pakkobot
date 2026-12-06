import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pakko.config import Settings
from pakko.request import RequestBudget, Stage
from pakko.telegram.localization import STAGES
from pakko.telegram.status import ActiveRequests, RequestStatus, StatusThrottle
from pakko.telegram.triggers import is_addressed_to_bot, strip_bot_addressing


async def test_stop_requires_current_draft_scope_and_initiator():
    active = ActiveRequests(2)
    forever = asyncio.Event()
    async with asyncio.TaskGroup() as group:
        task = group.create_task(forever.wait())
        first = active.add(10, 5, 100, 8, 1, task)
        assert first
        assert not active.stop(chat_id=10, thread_id=6, draft_id=first.draft_id)
        assert not active.stop(chat_id=10, thread_id=5, user_id=9)
        assert active.stop(chat_id=10, thread_id=5, user_id=8)
        assert not active.stop(chat_id=10, thread_id=5, draft_id=first.draft_id)
    assert task.cancelled()
    active.remove(first)
    async with asyncio.TaskGroup() as group:
        task = group.create_task(forever.wait())
        second = active.add(10, 5, 100, 8, 2, task)
        assert second
        assert not active.stop(chat_id=10, thread_id=5, draft_id=first.draft_id)
        assert active.stop(chat_id=10, thread_id=5, draft_id=second.draft_id)


def test_addressing_keeps_names_inside_request():
    assert not is_addressed_to_bot("Новости про Пакко вышли вчера", "pakkkobot")
    assert strip_bot_addressing("Пакко, расскажи про Pakko", "pakkkobot") == "расскажи про Pakko"


@pytest.mark.parametrize("stage", STAGES)
def test_status_labels_leave_the_ellipsis_to_telegram(stage):
    assert all(not label.endswith(("…", "...")) for label in STAGES[stage])


async def test_finish_joins_in_flight_status_and_deletes_it_after_budget_expires():
    settings = Settings(
        _env_file=None, telegram_bot_token="123456:placeholder", openai_api_key="placeholder"
    )
    budget = RequestBudget.start(settings)
    sending, release = asyncio.Event(), asyncio.Event()
    temporary = SimpleNamespace(delete=AsyncMock(), edit_text=AsyncMock())

    async def send(*args, **kwargs):
        sending.set()
        await release.wait()
        return temporary

    message = SimpleNamespace(
        chat=SimpleNamespace(id=1, type="group"), answer=AsyncMock(side_effect=send), bot=None
    )
    active = ActiveRequests(1)
    request = active.add(1, 2, 3, 4, 5, asyncio.current_task())
    progress = RequestStatus(message, request, budget, settings, StatusThrottle(), "en")
    progress.report(Stage.SEARCH)
    async with asyncio.timeout(3):
        await sending.wait()
        budget.deadline = 0
        closing = asyncio.create_task(progress.finish())
        await asyncio.sleep(0)
        assert not closing.done()
        release.set()
        await closing
        progress.report(Stage.REVISION)
        await progress.finish()
    temporary.delete.assert_awaited_once()
    temporary.edit_text.assert_not_awaited()
    message.answer.assert_awaited_once()
    assert progress.worker is None


async def test_finishing_a_status_leaves_the_other_topic_worker_running():
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        telegram_draft_update_interval_ms=500,
    )
    active, throttle = ActiveRequests(2), StatusThrottle()
    progresses = []
    messages = []
    sent = []
    for topic in (2, 3):
        request = active.add(1, topic, topic, 4, topic, asyncio.current_task())
        temporary = SimpleNamespace(delete=AsyncMock(), edit_text=AsyncMock())
        ready = asyncio.Event()

        async def send(*args, event=ready, status=temporary, **kwargs):
            event.set()
            return status

        message = SimpleNamespace(
            chat=SimpleNamespace(id=1, type="group"),
            answer=AsyncMock(side_effect=send),
            bot=None,
        )
        progress = RequestStatus(
            message,
            request,
            RequestBudget.start(settings),
            settings,
            throttle,
            "en",
        )
        progresses.append(progress)
        messages.append(temporary)
        sent.append(ready)
        progress.report(Stage.SEARCH)
    first, second = progresses
    try:
        async with asyncio.timeout(4):
            for ready in sent:
                await ready.wait()
        await first.finish()
        assert second.worker and not second.worker.done()
        messages[1].delete.assert_not_awaited()
    finally:
        await first.finish()
        await second.finish()
    for temporary in messages:
        temporary.delete.assert_awaited_once()
