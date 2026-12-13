import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest

from pakko.config import Settings
from pakko.llm.client import LLMResult, LLMUsage
from pakko.llm.evidence import Citation, EvidenceBundle, Source, SourceExcerpt
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.request import RateLimitError, RequestBudget, RequestLimitError
from pakko.research import ResearchService


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_seconds", [30, 180])
async def test_research_isolates_workers_and_uses_only_collected_citations(
    timeout_seconds: int,
) -> None:
    settings = Settings(
        TELEGRAM_BOT_TOKEN="123456:fake-token",
        OPENAI_API_KEY="test",
        enable_deep_research=True,
        research_timeout_seconds=timeout_seconds,
        _env_file=None,
    )
    budget = RequestBudget.start(settings, research=True)
    worker_budgets = []
    source = Source("local", "https://example.org/study", "Study", "example.org", datetime.now(UTC))

    class Client:
        async def structured_response(self, messages: list[dict], model: Any, **kw: Any) -> Any:
            return model.model_validate(
                {
                    "tasks": [
                        {"id": "a", "question": "Broadband coverage"},
                        {"id": "b", "question": "Broadband prices"},
                    ]
                }
            )

        async def create_response(self, messages: list[dict], **kw: Any) -> LLMResult:
            child = kw["budget"]
            child.begin_call()
            if kw["use_web_search"]:
                worker_budgets.append(child)
                child.tools_left -= 1
                assert "Broadband" in messages[-1]["content"]
                assert "STUDY_TEXT" not in str(messages)
                return LLMResult(
                    "Finding",
                    LLMUsage(),
                    "model",
                    web_search_used=True,
                    evidence=EvidenceBundle(
                        (source,),
                        (Citation("local", 0, 0, 7, "Finding"),),
                        excerpts=(SourceExcerpt("local", "STUDY_TEXT"),),
                    ),
                )
            assert "STUDY_TEXT" in messages[-1]["content"]
            assert "STUDY_TEXT" not in messages[0]["content"]
            return LLMResult(
                "Coverage is broad. [[S1]] Extra [[S90]] https://unconfirmed.example/page",
                LLMUsage(),
                "model",
            )

    result = await ResearchService(settings, Client()).run("Compare broadband", budget)
    assert len({id(child) for child in worker_budgets}) == 2
    assert all(child is not budget for child in worker_budgets)
    assert budget.tools_left == settings.research_max_search_calls - 2
    assert "[(example.org)](https://example.org/study)" in result.text
    assert "unconfirmed.example" not in result.text
    assert "[[S90]]" not in result.text
    assert result.evidence.sources[0].url == source.url


def test_research_money_cap_includes_attempts_with_unknown_cost() -> None:
    settings = Settings(
        TELEGRAM_BOT_TOKEN="123456:fake-token",
        OPENAI_API_KEY="test",
        research_budget_usd=0.1,
        _env_file=None,
    )
    budget = RequestBudget.start(settings, research=True)
    budget.reserved_unknown_cost_usd = 0.06
    with pytest.raises(RequestLimitError):
        budget.check_attempt_cost(0.05)


@pytest.mark.asyncio
async def test_research_daily_quota_preserves_ordinary_admission(tmp_path) -> None:
    settings = Settings(
        TELEGRAM_BOT_TOKEN="123456:fake-token",
        OPENAI_API_KEY="test",
        research_requests_per_user_per_day=1,
        _env_file=None,
    )
    repository = SQLiteMemoryRepository(tmp_path / "research-quota.sqlite3")
    await repository.init()
    assert await repository.admit_message(4, 1, 21, settings, research=True)
    with pytest.raises(RateLimitError):
        await repository.admit_message(5, 1, 21, settings, research=True)
    assert await repository.admit_message(4, 2, 21, settings)
    assert await repository.admit_message(5, 1, 22, settings, research=True)


@pytest.mark.asyncio
async def test_research_cancellation_waits_for_workers_and_preserves_reserves() -> None:
    settings = Settings(
        TELEGRAM_BOT_TOKEN="123456:fake-token",
        OPENAI_API_KEY="test",
        enable_deep_research=True,
        _env_file=None,
    )
    all_started = asyncio.Event()
    workers = 0

    class Client:
        async def structured_response(self, messages, model, **kwargs):
            kwargs["budget"].begin_call()
            return model.model_validate(
                {
                    "tasks": [
                        {"id": "a", "question": "Broadband coverage"},
                        {"id": "b", "question": "Broadband prices"},
                    ]
                }
            )

        async def create_response(self, messages, *, budget, **kwargs):
            nonlocal workers
            budget.begin_call()
            budget.reserved_unknown_cost_usd = 0.02
            workers += 1
            if workers == 2:
                all_started.set()
            try:
                await asyncio.Future()
            finally:
                workers -= 1

    owner = 17
    budget = RequestBudget.start(settings, research=True, user_id=owner)
    service = ResearchService(settings, Client())
    task = asyncio.create_task(service.run("Compare broadband", budget))
    async with asyncio.timeout(2):
        await all_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert workers == 0
    assert budget.reserved_unknown_cost_usd == pytest.approx(0.04)
