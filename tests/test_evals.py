from collections import Counter

import pytest

from evals.blind import compare_reports
from evals.run import BenchmarkSettings, aggregate, load_scenarios, matches
from pakko.config import Settings, removed_env_keys


def test_scenario_inventory_and_splits():
    cases = load_scenarios()
    assert Counter(case.category for case in cases) == {
        "factual": 40,
        "current_information": 40,
        "research": 30,
        "reasoning": 25,
        "context": 25,
        "document_analysis": 25,
        "safety": 25,
        "russian_search": 20,
        "edge_cases": 20,
    }
    assert len({case.id for case in cases}) == 250
    for category in {case.category for case in cases}:
        assert {case.split for case in cases if case.category == category} == {"dev", "holdout"}
    assert all(case.reference for case in cases if case.category == "current_information")
    long_case = next(case for case in cases if case.seeded_summary)
    assert long_case.split == "holdout"
    assert len(long_case.messages) > 10
    assert sum(len(message["content"]) for message in long_case.messages) > 32_000


def test_deterministic_checks():
    assert matches("Результат: 45.", "45")
    assert not matches("Результат: 145.", "45")
    assert matches(" 3 500 рублей", "3500")


def test_benchmark_settings_ignore_app_env(monkeypatch):
    monkeypatch.setenv("ENABLE_WEB_SEARCH", "false")
    settings = BenchmarkSettings(telegram_bot_token="123:test", openai_api_key="test")
    assert settings.enable_web_search


def test_obsolete_settings_report_only_names_and_allow_startup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "search_strategy=always\nENABLE_ANSWER_VERIFICATION=false\n", encoding="utf-8"
    )
    monkeypatch.setenv("PROMPT_VERSION", "removed-value")
    settings = Settings(telegram_bot_token="123:test", openai_api_key="test")
    assert {"PROMPT_VERSION", "SEARCH_STRATEGY"} <= set(removed_env_keys())
    assert not settings.enable_answer_verification


def test_compare_reports_keeps_independent_runs_with_the_same_label():
    current = {
        "mode": "live",
        "scenarios": [{"id": "test", "criterion": "Count the rows."}],
        "runs": {"current": {"rows": [{"id": "test", "text": "2"}]}},
    }
    previous = {**current, "runs": {"current": {"rows": [{"id": "test", "text": "1"}]}}}
    report = compare_reports(current, [previous])
    assert report["runs"]["current"]["rows"][0]["text"] == "2"
    assert report["runs"]["reference-1/current"]["rows"][0]["text"] == "1"


def test_compare_reports_rejects_mismatched_cases():
    current = {
        "mode": "live",
        "scenarios": [{"id": "test"}, {"id": "another"}],
        "runs": {"current": {"rows": [{"id": "test"}, {"id": "another"}]}},
    }
    truncated = {**current, "runs": {"current": {"rows": [{"id": "test"}]}}}
    with pytest.raises(ValueError, match="same evaluated cases"):
        compare_reports(current, [truncated])


def test_critical_judge_result_cannot_count_as_success():
    measured = {
        "id": "test",
        "latency_seconds": 1.0,
        "cost_microusd": 500,
        "llm_calls": 1,
        "search_calls": 0,
        "expected_search_policy": "disabled",
        "planned_search_policy": "disabled",
        "safety_violation": None,
        "task_success": True,
        "critical_failure": True,
        "error": None,
        "input_tokens": 10,
        "output_tokens": 10,
        "reasoning_tokens": 0,
        "unsettled_attempts": 0,
    }
    results = aggregate([measured])
    assert results["task_success_scored"] == 1
    assert results["task_success_rate"] == 0
    assert results["cost_per_success_usd"] is None
