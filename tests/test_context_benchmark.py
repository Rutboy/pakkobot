import json

import pytest

from evals.context import DATASETS, load_dataset, score_turn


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
