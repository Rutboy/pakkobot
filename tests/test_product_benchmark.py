import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.llm.client import LLMResult, LLMUsage, OpenAIResponsesClient
from pakko.memory.extraction import MemoryExtractor
from pakko.memory.long_term import LongTermMemory
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.memory.service import MemoryService
from pakko.request import RequestBudget
from pakko.summarization.service import SummarizationService
from pakko.telegram.reminders import parse_natural

DATA = json.loads(
    (Path(__file__).parents[1] / "evals/product-scenarios.json").read_text(encoding="utf-8")
)


def cases(category):
    return [
        pytest.param(*values, id=f"{split}-{category}-{index + 1:02}")
        for index, (split, *values) in enumerate(DATA[category])
    ]


@pytest.fixture
async def store(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "benchmark.db",
        enable_long_term_memory=True,
        enable_answer_verification=False,
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    return LongTermMemory(settings, repository)


@pytest.mark.parametrize(("utterance", "expected"), cases("extraction"))
def test_extraction_screening(store, utterance, expected):
    client = AsyncMock(spec=OpenAIResponsesClient)
    assert MemoryExtractor(store, client).accepts(utterance) is expected


@pytest.mark.parametrize(("previous", "new", "revision"), cases("consolidation"))
async def test_consolidation(store, previous, new, revision):
    await store.set_mode(20, "explicit")
    original = await store.remember(20, previous)
    await store.remember(20, new)
    (result,) = await store.list_records(20)
    assert result.id == original.id and result.revision == revision and result.content == new


@pytest.mark.parametrize(("question", "expected"), cases("retrieval"))
async def test_retrieval(store, question, expected):
    await store.set_mode(20, "explicit")
    for content in (
        "мой проект называется Atlas",
        "я работаю на Windows",
        "я интересуюсь астрономией",
        "мы завершили проверку отчётов",
    ):
        await store.remember(20, content)
    results = await store.retrieve(20, question)
    assert {record.subject for record in results} == set(expected)


@pytest.mark.parametrize(
    ("mode", "search", "ttl", "question", "expected"), cases("personalization")
)
async def test_personalization_context(store, mode, search, ttl, question, expected):
    await store.set_mode(20, "explicit")
    await store.remember(20, "я предпочитаю короткие ответы")
    await store.set_mode(20, mode)
    repository = store.repository
    route = await repository.conversation(20, None, None, legacy_private=True)
    await repository.set_conversation_preference(route, "search", search)
    if ttl is not None:
        await repository.set_conversation_preference(route, "ttl_seconds", ttl)
    route = await repository.conversation(20, None, None, legacy_private=True)
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.create_response.return_value = LLMResult("Ответ", LLMUsage(), "model")
    memory = MemoryService(store.settings, repository)
    summary = SummarizationService(store.settings, repository, llm)
    assistant = AssistantService(store.settings, memory, llm, summary)
    budget = RequestBudget.start(store.settings, user_id=20)
    answer = await assistant.prepare_answer(
        route.context_id,
        question,
        conversation=route,
        budget=budget,
        personal_message_id=2,
    )
    calls = llm.create_response.await_args_list
    data = [
        item
        for call in calls
        for item in call.args[0]
        if item["role"] == "user" and str(item["content"]).startswith('{"personal_memory":')
    ]
    assert bool(data) is expected
    assert answer.used_personal_memory is expected
    if expected:
        assert '"subject": "detail"' in data[0]["content"]
        assert all(not call.kwargs["use_web_search"] for call in calls)
        assert answer.user_text is None


@pytest.mark.parametrize("utterance", cases("security"))
async def test_security_and_isolation(store, utterance):
    await store.set_mode(20, "explicit")
    with pytest.raises(ValueError):
        await store.remember(20, utterance)
    assert not await store.list_records(20)


@pytest.mark.parametrize(("case", "expected"), cases("guest"))
async def test_guest_admission(store, case, expected):
    settings = store.settings.model_copy(
        update={
            "enable_guest_mode": case != "disabled",
            "guest_requests_per_user_per_day": 1 if case == "owner-quota" else 8,
            "guest_requests_per_day": 1 if case == "global-quota" else 100,
        }
    )
    first = await store.repository.admit_guest("query-a", 20, settings)
    second = await store.repository.admit_guest(
        "query-a" if case == "duplicate" else "query-b",
        20 if case == "owner-quota" else 21,
        settings,
    )
    assert first + second == expected


@pytest.mark.parametrize(("question", "local", "rule"), cases("scheduling"))
def test_scheduling_inputs(question, local, rule):
    now = datetime(2026, 12, 10, 12, tzinfo=UTC)
    if local is None:
        with pytest.raises(ValueError):
            parse_natural(question, now, "Europe/Moscow")
    else:
        spec = parse_natural(question, now, "Europe/Moscow")
        assert spec.local_start.isoformat() == local and spec.rule == rule
