from pakko.memory.repository import SQLiteMemoryRepository


async def test_private_main_adopts_legacy_context_and_new_preserves_it(tmp_path):
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    await repo.init()
    await repo.append_exchange(101, "old question", "old answer")
    initial = await repo.conversation(101, None, None, legacy_private=True)
    assert initial.context_id == 101
    assert await repo.new_conversation(initial, message_id=15, dedup_seconds=600)
    current = await repo.conversation(101, None, None, legacy_private=True)
    assert current.context_id != 101
    assert await repo.list_messages(current.context_id) == []
    assert [row.content for row in await repo.list_messages(101)] == ["old question", "old answer"]
    assert not await repo.new_conversation(initial, message_id=15, dedup_seconds=600)


async def test_topic_and_group_scope_never_inherit_unrelated_context(tmp_path):
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    await repo.init()
    await repo.append_exchange(-101, "shared before migration", "old answer")
    personal = await repo.conversation(-101, 2, 101)
    other_user = await repo.conversation(-101, 2, 102)
    other_topic = await repo.conversation(-101, 3, 101)
    shared = await repo.conversation(-101, 2, None)
    assert len({-101, *(c.context_id for c in (personal, other_user, other_topic, shared))}) == 5
    assert await repo.list_messages(personal.context_id) == []
    await repo.append_exchange(personal.context_id, "my question", "my answer")
    await repo.clear_chat(other_topic.context_id)
    assert await repo.list_messages(shared.context_id) == []
    assert len(await repo.list_messages(personal.context_id)) == 2


async def test_clear_invalidates_admission_and_preserves_route_preferences(tmp_path):
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    await repo.init()
    initial = await repo.conversation(101, 2, None)
    assert await repo.set_conversation_preference(initial, "search", "off")
    assert await repo.clear_conversation(initial, message_id=15, dedup_seconds=600)
    assert not await repo.conversation_is_current(initial)
    assert (await repo.conversation(101, 2, None)).search == "off"


async def test_topic_created_from_private_conversation_inherits_preferences(tmp_path):
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    await repo.init()
    initial = await repo.conversation(101, None, None, legacy_private=True)
    assert await repo.set_conversation_preference(initial, "ttl_seconds", 0)
    private = await repo.conversation(101, None, None, legacy_private=True)
    assert await repo.set_conversation_preference(private, "search", "off")
    await repo.set_user_preference(101, "language", "en")
    await repo.set_user_preference(101, "timezone", "Europe/London")
    assert await repo.set_conversation_preference(private, "language", "ru")
    assert await repo.set_conversation_preference(private, "timezone", "Europe/Moscow")
    private = await repo.conversation(101, None, None, legacy_private=True)
    await repo.open_topic(private, 3)
    topic = await repo.conversation(101, 3, None)
    assert topic.private
    assert topic.search == "off"
    assert topic.context_id != private.context_id
    assert (private.ui_language, private.effective_timezone) == ("ru", "Europe/Moscow")
    assert (topic.ui_language, topic.effective_timezone) == ("en", "Europe/London")
