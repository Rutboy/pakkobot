import asyncio

from pakko.telegram.status import ActiveRequests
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
