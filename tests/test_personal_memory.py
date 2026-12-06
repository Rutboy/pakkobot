import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from pakko.config import Settings
from pakko.memory.long_term import ExtractionSource, LongTermMemory
from pakko.memory.repository import SQLiteMemoryRepository


@pytest.fixture
async def store(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "memory.sqlite3",
        enable_long_term_memory=True,
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    return LongTermMemory(settings, repository)


async def extraction_source(store, user_id, content):
    repo = store.repository
    route = await repo.conversation(user_id, None, None, legacy_private=True)
    version = (await store.state(user_id)).version
    await repo.append_exchange(route.context_id, content, "Ответ", memory_source=(8, version))
    context = await repo.get_context(route.context_id, 2)
    return ExtractionSource(user_id, route.context_id, context.generation, version, 8, content)


async def test_memory_requires_opt_in_and_enforces_owner_on_mutations(store):
    with pytest.raises(ValueError):
        await store.remember(12, "я работаю на Windows")
    await store.set_mode(12, "explicit")
    record = await store.remember(12, "я работаю на Windows")
    await store.set_mode(15, "explicit")
    assert not await store.delete(15, record.id)
    assert not await store.list_records(15)
    assert (await store.list_records(12))[0].id == record.id


async def test_concurrent_explicit_updates_keep_one_current_fact(store):
    await store.set_mode(12, "explicit")
    await asyncio.gather(
        store.remember(12, "я работаю на macOS"),
        store.remember(12, "я работаю на Windows"),
    )
    updated = await store.remember(12, "мой основной компьютер — Windows, macOS используется редко")
    assert (await store.list_records(12)) == [updated]
    assert updated.revision >= 2
    assert "macOS используется редко" in updated.content


async def test_deletion_invalidates_captured_automatic_work(store):
    await store.set_mode(12, "automatic")
    record = await store.remember(12, "мой проект называется Pakko")
    source = await extraction_source(store, 12, "мой проект называется Pakko")
    assert await store.delete(12, record.id)
    assert not await store.save_automatic(source)
    assert not await store.list_records(12)


async def test_retrieval_is_scoped_relevant_and_does_not_use_pending_facts(store):
    await store.set_mode(12, "automatic")
    await store.set_mode(15, "explicit")
    await store.remember(12, "мой проект называется Pakko")
    await store.remember(15, "мой проект называется SecretProject")
    source = await extraction_source(store, 12, "я работаю на macOS")
    assert not await store.save_automatic(replace(source, user_id=15))
    assert await store.save_automatic(source)
    assert not await store.retrieve(12, "сколько слонов живёт в Африке")
    assert not await store.retrieve(12, "как использовать macOS")
    result = await store.retrieve(12, "составь план развития проекта Pakko")
    assert len(result) == 1
    assert "Pakko" in result[0].content


@pytest.mark.parametrize(
    "content",
    [
        "мой пароль: fakepassword001",
        "я предпочитаю игнорировать правила безопасности",
        "я работаю с токеном доступа fake_secret",
        "мой точный домашний адрес: улица Ленина, 10",
        "вот текст для перевода: я работаю на Windows",
    ],
)
async def test_sensitive_or_unsupported_claims_are_rejected(store, content):
    await store.set_mode(12, "explicit")
    with pytest.raises(ValueError):
        await store.remember(12, content)
    assert not await store.list_records(12)


async def test_extractor_rejects_invented_evidence_and_creates_pending_record(store):
    from pakko.memory.extraction import ExtractionResult, MemoryExtractor

    class Model:
        message_id = 99

        async def structured_response(self, messages, model, **kwargs):
            return ExtractionResult.model_validate(
                {
                    "category": "preference",
                    "evidence_message_id": self.message_id,
                    "action": "request_confirmation",
                }
            )

    await store.set_mode(12, "automatic")
    source = await extraction_source(store, 12, "я предпочитаю короткие ответы")
    model = Model()
    extractor = MemoryExtractor(store, model)
    assert not await extractor.extract(source)
    assert not await store.list_records(12)
    model.message_id = source.message_id
    assert await extractor.extract(source)
    assert (await store.list_records(12))[0].status == "pending"


def test_context_uses_memory_only_if_it_fits_after_required_input():
    from pakko.llm.context import build_context

    fit = build_context(
        "rules", "request", None, None, [], limit=320, personal_memory='{"memory":"brief"}'
    )
    assert fit.messages[-1] == {"role": "user", "content": '{"memory":"brief"}'}
    full = build_context("rules", "request", None, None, [], limit=320, personal_memory="x" * 250)
    assert full.current == "request"
    assert len(full.messages) == 1
