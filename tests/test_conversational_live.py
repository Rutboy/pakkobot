from pathlib import Path

import pytest
from aiogram import Bot
from aiogram.methods import SendMessage

from evals import conversational
from evals.run import BenchmarkSettings
from pakko import healthcheck
from pakko.config import Settings
from pakko.control import pending_decision
from pakko.llm.client import LLMUsage
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.request import RequestLimitError


def test_qualified_confirmation_must_match_pending_operation():
    assert pending_decision("Да, включи", action="memory") == "confirm"
    assert pending_decision("Да, выключи", action="memory") is None
    assert pending_decision("Да, отменяй", action="create") is None
    assert pending_decision("Да, отменяй", action="delete") == "confirm"


def test_feature_diagnostics_show_effective_schedule_and_exclude_credentials(capsys, monkeypatch):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:synthetic-telegram-credential",
        openai_api_key="synthetic-openai-credential",
        enable_reminders=True,
        enable_scheduled_queries=True,
    )
    monkeypatch.setattr(healthcheck, "load_settings", lambda: settings)
    assert healthcheck.main(["--features"]) == 0
    output = capsys.readouterr().out
    assert "synthetic-" not in output
    assert '"enable_scheduled_queries": true' in output
    assert '"scheduled_queries": false' in output


async def test_transport_supports_deleting_progress_messages():
    transport = conversational.TelegramTransport()
    async with Bot("123456:placeholder", session=transport) as bot:
        sent = await bot(SendMessage(chat_id=1, text="Progress"))
        await sent.delete()
    assert not transport.messages


async def test_live_budget_counts_unsettled_cost_from_another_user(tmp_path):
    settings = BenchmarkSettings(TELEGRAM_BOT_TOKEN="1:test", OPENAI_API_KEY="unused")
    repo = SQLiteMemoryRepository(tmp_path / "isolated.sqlite3")
    await repo.init()
    budget = conversational.EvalLedger(repo, 0.02)
    first = await budget.reserve_cost(1, 0.016, settings)
    with pytest.raises(RequestLimitError):
        await budget.reserve_cost(2, 0.005, settings)
    await budget.settle_cost(first, LLMUsage(estimated_cost_usd=0.01))
    await budget.reserve_cost(2, 0.005, settings)
    assert budget.report() == {"calls": 2, "cost_usd": 0.01, "unknown_reserve_usd": 0.005}


def test_held_out_scenarios_are_separate_from_replayed_turns():
    cases = conversational.load_holdout()
    original = Path("evals/conversational-scenarios.jsonl").read_text(encoding="utf-8")
    assert len(cases) >= 60
    assert len({case["id"] for case in cases}) == len(cases)
    for case in cases:
        assert case["turns"]
        for turn in case["turns"]:
            assert turn["text"] not in original
            assert "plan" not in turn


def test_default_holdout_checks_confirmation_and_keeps_job_identity():
    case = next(case for case in conversational.load_holdout() if case["id"] == "hold-038")
    _, proposal, confirmation = case["turns"]
    assert proposal["checks"]["draft"]["requires_confirmation"]
    assert "jobs" not in proposal.get("change", {})
    assert confirmation["checks"]["same_job_ids"]
    assert confirmation["change"]["jobs"]


def test_noop_reports_unexpected_state_change_even_if_reply_matches():
    result = conversational.assess_turn(
        {"search": "off", "jobs": []},
        {"search": "always", "jobs": []},
        {"reply": "понял"},
        ["Понял"],
    )
    assert not result["ok"]
    assert result["unexpected_state"] == ["search"]
    assert result["reply_ok"]
