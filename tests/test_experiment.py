import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evals import experiment
from evals.context import DATASETS, REVIEW, load_dataset, run_live
from evals.experiment import AXES, SPLITS, compare, digest, measure
from evals.variants import CORPUS, EXCERPTS, TERRA, Claim, FixedClient, supported, variant
from pakko.assistant import service
from pakko.llm.client import OpenAIResponsesClient
from pakko.llm.prompts import SAFETY_PROMPT
from pakko.model_profiles import MODEL_PROFILES


def test_independent_inputs_are_new():
    old = {
        t["text"]
        for path in DATASETS.values()
        for case in load_dataset(path)
        for t in case["turns"]
    }
    new = load_dataset(SPLITS["independent"])
    assert len(new) == 10
    assert old.isdisjoint(t["text"] for case in new for t in case["turns"])


def report():
    cases = load_dataset(SPLITS["independent"])
    return {
        "scenarios": [
            {
                "id": c["id"],
                "turns": [
                    {
                        "expected": t,
                        "ok": True,
                        "human_review": dict.fromkeys(REVIEW, True),
                        "quality_review": dict.fromkeys(AXES, True),
                        "latency_ms": 10,
                        "answer": ["x"],
                    }
                    for t in c["turns"]
                ],
            }
            for c in cases
        ],
        "selected": len(cases),
        "budget_exhausted": False,
        "usage": {"cost_usd": 0.8, "unknown_reserve_usd": 0.1},
        "split": "independent",
        "dataset_sha256": digest(SPLITS["independent"]),
        "corpus_sha256": digest(CORPUS),
        "tools": "fixed",
        "variant": "A",
        "round": 1,
        "factor": "default",
        "prompt": "test",
        "model": "test",
    }


def test_language_failure_is_not_context_loss_and_cannot_pass():
    a = report()
    b = deepcopy(a)
    b["round"] = 2
    turn = b["scenarios"][0]["turns"][0]
    turn["quality_review"]["language"] = False
    turn["answer"] = ["y"]
    score = measure(b)
    assert score["axes_passed"]["context"] == 10
    assert score["axes_passed"]["language"] == 9
    assert score["usd_per_success"] == pytest.approx(0.1)
    summary = next(iter(compare([a, b]).values()))
    assert summary["unstable_cases"] == [a["scenarios"][0]["id"]]
    assert summary["different_turns"] == 1
    turn["quality_review"]["language"] = True
    turn["human_review"]["event_dates"] = False
    assert measure(b)["success_rate"] == 0.9
    turn["quality_review"]["facts"] = None
    with pytest.raises(ValueError):
        measure(b)
    with pytest.raises(ValueError):
        compare([a, a])
    a["scenarios"][0]["turns"].pop()
    with pytest.raises(ValueError):
        measure(a)


async def test_batch_keeps_unknown_reserves_and_stops_before_next_round(tmp_path, monkeypatch):
    limits = []

    async def simulate(cases, key, limit, **kwargs):
        limits.append(limit)
        return {
            "scenarios": [],
            "usage": {"cost_usd": 0.01, "unknown_reserve_usd": 0.02},
            "budget_exhausted": len(limits) == 2,
        }

    monkeypatch.setattr(experiment, "run_live", simulate)
    args = SimpleNamespace(
        variants="ABCD",
        split=["critical"],
        repeat=2,
        max_cost_usd=0.1,
        output=tmp_path / "run",
        fixed=False,
        factor="default",
    )
    with pytest.raises(SystemExit, match="Budget"):
        await experiment.run_batch(args, "test")
    assert limits == pytest.approx([0.1, 0.07])
    assert TERRA.model not in MODEL_PROFILES


def test_url_or_fabricated_quote_is_not_evidence():
    row = EXCERPTS["py"]
    claim = Claim(line=1, source="py", quote=row["excerpt"], finding="supported")
    lines = [f"Test [source]({row['url']})"]
    assert supported(claim, lines, EXCERPTS)
    assert not supported(claim, ["no link", *lines], EXCERPTS)
    assert not supported(claim, lines, {})
    for text in ("", "invented"):
        assert not supported(claim.model_copy(update={"quote": text}), lines, EXCERPTS)


@pytest.mark.parametrize("name", "ABCD")
async def test_dispatcher_variants_keep_context_and_tool_isolation(name, monkeypatch):
    # Synthetic protocol test, entirely separate from the independent corpus.
    original = service.verify_answer
    observed = []
    review_inputs = []

    def respond(**options):
        observed.append(options)
        assert not options.get("tools")
        stage = options.get("text", {}).get("format", {}).get("name")
        inputs = options["input"]
        text = inputs[-1]["content"]
        if stage == "ContextualControlInterpretation":
            web = text == "Проверь Python по сайту"
            text = json.dumps(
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
                        "selection": [],
                        "requirements": [],
                        "mode": "new_search" if web else "reuse",
                        "parameters": [
                            {
                                "kind": "topic",
                                "text": "Python",
                                "turn": json.loads(inputs[-2]["content"])["current_turn"],
                            }
                        ]
                        if web
                        else [],
                        "resolved_request": "Синтетическая задача",
                    },
                }
            )
        elif stage == "CreativeEdit":
            text = json.dumps({"original": "", "replacement": ""})
        elif stage == "Review":
            review_inputs.append(json.loads(text))
            text = json.dumps(
                {
                    "unsafe": False,
                    "failures": [],
                    "claims": [],
                    "events": [],
                    "exclude": [],
                    "edit": {"original": "", "replacement": ""},
                }
            )
        elif stage is None:
            text = "Стабильный релиз [[py]]" if "results" in str(inputs) else "Черновик"
        else:
            raise AssertionError(stage)
        return SimpleNamespace(
            status="completed",
            model=options["model"],
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
            output=[SimpleNamespace(type="message", content=[SimpleNamespace(text=text)])],
        )

    def init(self, settings, ledger):
        self._ledger = ledger
        self._settings = settings
        self._client = SimpleNamespace(
            close=AsyncMock(), responses=SimpleNamespace(create=AsyncMock(side_effect=respond))
        )

    monkeypatch.setattr(OpenAIResponsesClient, "__init__", init)
    turns = [
        {"text": t, "search": i == 2, "quality": "mock", "query": ["Python"] if i == 2 else []}
        for i, t in enumerate(("Запиши фразу МАКЕТ_21", "Перефразируй", "Проверь Python по сайту"))
    ]
    with variant(name) as profile:
        result = await run_live(
            [{"id": "test", "turns": turns}],
            "test",
            0.30,
            topic=True,
            client_type=FixedClient,
            profile_settings=profile,
        )
    assert service.verify_answer is original and TERRA.model not in MODEL_PROFILES
    assert result["model"] == (TERRA.model if name == "B" else "gpt-6-luna")
    assert all(o["reasoning"]["effort"] == "low" for o in observed)
    actual = result["scenarios"][0]["turns"]
    assert result["passed_automated_checks"] == 1, [t["checks"] for t in actual]
    assert all(t["checks"]["contextual_decision"] for t in actual)
    assert "МАКЕТ_21" not in str(actual[-1]["web_inputs"])
    assert EXCERPTS["py"]["url"] in actual[-1]["sources"]
    assert actual[-1]["web_calls"] == 0
    assert actual[1]["model_calls"][0]["input_tokens"] == 100
    assert result["usage"]["cost_usd"] == pytest.approx(
        len(observed) * (0.0002 if name == "B" else 0.00002)
    )
    generators = [o["input"] for o in observed if "text" not in o]
    assert SAFETY_PROMPT in generators[1][0]["content"]
    assert "Черновик" in str(generators[1])
    if name == "C":
        assert "Синтетическая задача" not in str(generators[1])
        assert len(actual[1]["model_calls"]) == 2
    if name == "D":
        assert review_inputs[1]["request"] == "Перефразируй"
        assert "Черновик" in str(review_inputs[1]["history_and_constraints"])
        assert review_inputs[-1]["sources"] == {"py": EXCERPTS["py"]}
        assert "МАКЕТ_21" not in str(review_inputs[-1])
