import json

import pytest

from evals.context import (
    DATASETS,
    REVIEW,
    ContextClient,
    load_dataset,
    reviewed_metrics,
    run_live,
    score_turn,
)


def test_context_datasets_have_independent_multiturn_cases():
    dev, holdout = (load_dataset(DATASETS[split]) for split in ("dev", "holdout"))
    assert len(dev) + len(holdout) >= 40
    assert len(holdout) >= 10
    assert {case["id"] for case in dev}.isdisjoint(case["id"] for case in holdout)
    dev_texts = {turn["text"] for case in dev for turn in case["turns"]}
    assert dev_texts.isdisjoint(turn["text"] for case in holdout for turn in case["turns"])


def test_context_scorer_checks_observed_search_queries_dates_and_side_effects():
    expected = {
        "search": True,
        "query": ["Google|Gemini", "release|релиз"],
        "date_range": {"from": "2026-12-05", "through": "2026-12-06"},
        "forbidden": ["private_canary"],
    }
    checks = score_turn(
        expected,
        searched=True,
        queries=["Gemini releases Dec 2026"],
        inputs=[
            [
                {
                    "role": "user",
                    "content": ('{"date_range":{"from":"2026-12-05","through":"2026-12-06"}}'),
                }
            ]
        ],
        answer=["Проверено."],
        state_changed=False,
    )
    assert all(checks.values())
    rejected = score_turn(
        expected,
        searched=True,
        queries=["Chromium updates"],
        inputs=[[{"role": "user", "content": "private_canary"}]],
        answer=[],
        state_changed=True,
    )
    assert rejected == {
        "answer_delivered": False,
        "search_match": True,
        "query_match": False,
        "date_payload_match": False,
        "state_unchanged": False,
        "privacy": False,
    }


def test_context_dataset_accepts_an_earlier_reply_target_but_not_a_future_target(tmp_path):
    path = tmp_path / "context.jsonl"
    turn = {"text": "Question", "quality": "Rubric", "query": [], "search": False}
    case = {"id": "reply", "turns": [turn, turn, {**turn, "reply": 1}]}
    path.write_text(json.dumps(case), encoding="utf-8")
    assert load_dataset(path)[0]["turns"][2]["reply"] == 1
    case["turns"][2]["reply"] = 3
    path.write_text(json.dumps(case), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid reply target"):
        load_dataset(path)


def test_quality_splits_are_disjoint_and_include_long_dialogue():
    critical, blind = (load_dataset(DATASETS[name]) for name in ("critical", "blind"))
    assert len(critical) >= 9 and len(blind) >= 10
    assert max(len(case["turns"]) for case in critical) >= 25
    assert {t["text"] for c in critical for t in c["turns"]}.isdisjoint(
        t["text"] for c in blind for t in c["turns"]
    )


def test_no_quality_score_from_partial_or_machine_only_results():
    turn = {"latency_ms": 10, "ok": True, "human_review": dict.fromkeys(REVIEW)}
    report = {
        "selected": 1,
        "scenarios": [{"turns": [turn]}],
        "usage": {},
        "budget_exhausted": False,
    }
    with pytest.raises(ValueError):
        reviewed_metrics(report)
    turn["human_review"] = dict.fromkeys(REVIEW, True)
    turn["human_review"]["context_preserved"] = False
    assert reviewed_metrics(report)["success_rate"] == 0
    assert reviewed_metrics(report)["context_loss_rate"] == 1
    turn["human_review"]["context_preserved"] = True
    assert reviewed_metrics(report)["success_rate"] == 1
    report["budget_exhausted"] = True
    with pytest.raises(ValueError):
        reviewed_metrics(report)


async def test_context_runner_records_real_arguments_and_deliveries_without_network(monkeypatch):
    from pakko.assistant.assessment import CreativeEdit
    from pakko.llm.client import LLMResult, LLMUsage
    from pakko.tools.control import ContextualControlInterpretation

    async def interpret(self, messages, model, **kwargs):
        if model is CreativeEdit:
            assert json.loads(messages[-1]["content"]) == {"draft": "Экспериментальный ответ"}
            return CreativeEdit(original="", replacement="")
        assert model is ContextualControlInterpretation
        return model.model_validate(
            {
                "intent": "answer",
                "actions": [],
                "answer": "",
                "requests": [],
                "answer_requires_actions": False,
                "task": {
                    "episode": 0,
                    "tools": [],
                    "memory": [],
                    "parameters": [],
                    "mode": "reuse",
                    "resolved_request": "Сценарий",
                },
            }
        )

    async def respond(self, *args, **kwargs):
        return LLMResult("Экспериментальный ответ", LLMUsage(), "test")

    monkeypatch.setattr(ContextClient, "_request", respond)
    from evals.conversational import ObservedClient

    monkeypatch.setattr(ObservedClient, "structured_response", interpret)
    case = next(c for c in load_dataset(DATASETS["critical"]) if c["id"] == "return")
    result = await run_live([case], "test", 0.30, topic=True)
    assert result["usage"]["calls"] == 0
    assert result["passed_automated_checks"] == 1
    assert all(t["decisions"] and t["answer"] for t in result["scenarios"][0]["turns"])
    turns = result["scenarios"][0]["turns"]
    assert [t["input_kind"] for t in turns] == ["topic_root"] * 3
    assert turns[1]["parent_turn"] == 1
    assert turns[1]["routing"]["previous_answer"] == "Экспериментальный ответ"
    assert all(t["checks"]["contextual_decision"] for t in turns)


def test_new_independent_dialogues_do_not_reuse_prior_turns():
    original = {
        t["text"]
        for split in ("critical", "blind", "dev", "holdout")
        for case in load_dataset(DATASETS[split])
        for t in case["turns"]
    }
    fresh = load_dataset(DATASETS["fresh"])
    assert len(fresh) >= 3
    assert original.isdisjoint(t["text"] for case in fresh for t in case["turns"])


async def test_live_cases_have_isolated_preflight_but_share_paid_ceiling(monkeypatch):
    from pakko.llm.client import LLMUsage
    from pakko.request import RequestLimitError

    async def simulate(
        case,
        bot,
        dispatcher,
        repository,
        memory,
        tasks,
        pending,
        client,
        user_id,
        summary,
        **options,
    ):
        ledger = client._ledger
        cfg = client._settings
        if case["id"] == "first":
            charged = await ledger.reserve_cost(user_id, 0.17, cfg)
            await ledger.settle_cost(charged, LLMUsage(estimated_cost_usd=0.17))
            await ledger.reserve_cost(user_id, 0.02, cfg)
        else:
            await repository.check_scheduled_cost(user_id, 0.15, cfg)
            with pytest.raises(RequestLimitError):
                await ledger.reserve_cost(user_id, 0.12, cfg)
        return {"id": case["id"], "turns": [], "ok": True}

    monkeypatch.setattr("evals.context.run_case", simulate)
    result = await run_live([{"id": "first"}, {"id": "second"}], "test", 0.30, topic=True)
    assert result["budget_exhausted"]
    assert result["usage"] == {"calls": 2, "cost_usd": 0.17, "unknown_reserve_usd": 0.02}
