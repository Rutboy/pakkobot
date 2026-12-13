"""Run paired P0 experiments. Default action is an offline inventory."""

import argparse
import asyncio
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from dotenv import dotenv_values

from evals.context import DATASETS, REVIEW, ContextClient, load_dataset, reviewed_metrics, run_live
from evals.conversational import MICROUSD
from evals.variants import CORPUS, FixedClient, variant

SPLITS = {name: DATASETS[name] for name in ("critical", "blind")}
SPLITS["independent"] = Path(__file__).with_name("context-independent.jsonl")
SPLITS["unseen"] = Path(__file__).with_name("context-unseen.jsonl")
AXES = ("context", "execution", "facts", "tools", "language")
FACTORS = {
    "default": {},
    "calls": {"max_llm_calls_per_request": 2},
    "effort": {"max_reasoning_effort": "low"},
    "time": {"max_answer_seconds": 30},
    "context": {"context_token_budget": 16_000},
    "tools": {"max_tool_calls_per_attempt": 1},
    "structure": {},
}


class ShortPlanClient(ContextClient):
    async def structured_response(self, messages, response_model, **kwargs):
        from pakko.tools.control import ContextualControlInterpretation

        if response_model is ContextualControlInterpretation:
            kwargs["output_limit"] = min(768, kwargs["output_limit"])
        return await super().structured_response(messages, response_model, **kwargs)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(report):
    split = report["split"]
    path = SPLITS[split]
    cases = report["scenarios"]
    if (
        report["dataset_sha256"] != digest(path)
        or report["corpus_sha256"] != digest(CORPUS)
        or [(c["id"], [t["expected"] for t in c["turns"]]) for c in cases]
        != [(c["id"], c["turns"]) for c in load_dataset(path)]
    ):
        raise ValueError("Incomplete, reordered or changed dataset")
    reviewed_metrics(report)  # Keep the original rubric and reject partial runs.
    turns = [t for c in cases for t in c["turns"]]
    if any(type(t["quality_review"].get(axis)) is not bool for t in turns for axis in AXES):
        raise ValueError("Review every quality dimension")
    passed = []
    axes = Counter()
    for case in cases:
        for axis in AXES:
            axes[axis] += int(all(t["quality_review"][axis] for t in case["turns"]))
        if all(
            t["ok"]
            and all(t["human_review"][key] for key in REVIEW)
            and all(t["quality_review"][axis] for axis in AXES)
            for t in case["turns"]
        ):
            passed.append(case["id"])
    durations = sorted(t["latency_ms"] for t in turns)
    calls = [call for t in turns for call in t.get("model_calls", [])]
    usage = report["usage"]
    total = usage["cost_usd"] + usage["unknown_reserve_usd"]
    return {
        "passed": passed,
        "total": len(cases),
        "axes_passed": axes,
        "success_rate": len(passed) / len(cases),
        "usd_per_success": total / len(passed) if passed else None,
        "usage": usage,
        "median_ms": median(durations),
        "p95_ms": durations[math.ceil(0.95 * len(durations)) - 1],
        "failed_checks": Counter(
            k for t in turns for k, v in t.get("checks", {}).items() if v is False
        ),
        "errors": Counter(
            c.get("reason") or c["status"] for c in calls if c["status"] != "completed"
        ),
        "stages": Counter(c["stage"] for c in calls),
        "effort": Counter(c["effort"] for c in calls),
        "tokens": {
            k: sum(c.get(k, 0) for c in calls)
            for k in ("input_tokens", "output_tokens", "reasoning_tokens")
        },
        "maintenance_calls": sum(len(t.get("maintenance_calls", [])) for t in turns),
    }


def compare(reports):
    groups = defaultdict(list)
    for r in reports:
        key = (r["split"], r["tools"], r["factor"], r["variant"], r["model"], r["prompt"])
        groups[key].append(r)
    output = {}
    for key, group in groups.items():
        if len({r["round"] for r in group}) != len(group):
            raise ValueError("Duplicate round")
        scores = [measure(r) for r in group]
        sets = [set(s["passed"]) for s in scores]
        answers = [[t.get("answer") for c in r["scenarios"] for t in c["turns"]] for r in group]
        total_passed = sum(map(len, sets))
        cost = sum(s["usage"]["cost_usd"] + s["usage"]["unknown_reserve_usd"] for s in scores)
        output["/".join(key)] = {
            "rounds": scores,
            "usd_per_success": cost / total_passed if total_passed else None,
            "unstable_cases": sorted(set.union(*sets) - set.intersection(*sets))
            if len(group) > 1
            else None,
            "different_turns": sum(
                any(a != row[0] for a in row[1:]) for row in zip(*answers, strict=True)
            )
            if len(group) > 1
            else None,
        }
    return output


async def run_batch(args, key):
    remaining = math.floor(args.max_cost_usd * MICROUSD)
    client_type = (
        FixedClient
        if args.fixed
        else (ShortPlanClient if args.factor == "structure" else ContextClient)
    )
    args.output.mkdir(parents=True, exist_ok=False)
    for index in range(args.repeat):
        order = (
            args.variants[index % len(args.variants) :]
            + args.variants[: index % len(args.variants)]
        )
        for split in args.split:
            path = SPLITS[split]
            cases = load_dataset(path)
            for name in order:
                if remaining <= 0:
                    raise SystemExit("Batch ceiling reached")
                target = args.output / f"{index + 1}-{split}-{name}.json"
                with target.open("x", encoding="utf-8") as stream, variant(name) as profile:
                    report = await run_live(
                        cases,
                        key,
                        remaining / MICROUSD,
                        topic=True,
                        client_type=client_type,
                        profile_settings={**profile, **FACTORS[args.factor]},
                    )
                    report.update(
                        split=split,
                        dataset_sha256=digest(path),
                        corpus_sha256=digest(CORPUS),
                        variant=name,
                        round=index + 1,
                        tools="fixed" if args.fixed else "live",
                        factor=args.factor,
                    )
                    for case in report["scenarios"]:
                        for turn in case["turns"]:
                            turn["quality_review"] = dict.fromkeys(AXES)
                    json.dump(report, stream, indent=2, ensure_ascii=False)
                usage = report["usage"]
                remaining -= sum(
                    round(usage[k] * MICROUSD) for k in ("cost_usd", "unknown_reserve_usd")
                )
                print(target.name, usage, "remaining microUSD", remaining, flush=True)
                if report["budget_exhausted"] or remaining < 0:
                    raise SystemExit("Budget exhausted. No further calls.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", action="append", choices=SPLITS)
    parser.add_argument("--variants", default="ABCD")
    parser.add_argument("--factor", choices=FACTORS, default="default")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.review:
        if args.live:
            parser.error("Review is offline only")
        reports = [json.loads(p.read_bytes()) for p in sorted(args.review.glob("*.json"))]
        if not reports:
            parser.error("No reports")
        print(json.dumps(compare(reports), ensure_ascii=False, indent=2))
        return
    args.split = args.split or (
        ["independent"] if args.fixed else ["critical", "blind", "independent"]
    )
    if (
        not args.variants
        or set(args.variants) - set("ABCD")
        or len(set(args.variants)) != len(args.variants)
        or args.repeat < 1
        or len(set(args.split)) != len(args.split)
    ):
        parser.error("Select distinct variants and splits and positive repeats")
    if args.fixed and args.split != ["independent"]:
        parser.error("Only independent has matching fixed sources")
    if args.factor != "default" and (args.variants != "A" or args.fixed):
        parser.error("Sensitivity runs change one factor in A with live tools")
    for split in args.split:
        cases = load_dataset(SPLITS[split])
        print(
            split,
            len(cases),
            "cases",
            sum(len(c["turns"]) for c in cases),
            "turns",
            args.variants,
            args.repeat,
            "rounds",
            args.factor,
            "fixed" if args.fixed else "live tools",
        )
    if not args.live:
        return
    if (
        not args.max_cost_usd
        or not math.isfinite(args.max_cost_usd)
        or args.max_cost_usd <= 0
        or not args.output
        or args.output.exists()
    ):
        parser.error("Live requires a positive finite --max-cost-usd and a new --output directory")
    env = dotenv_values(".env", interpolate=False)
    key = os.getenv("OPENAI_API_KEY") or env.get("OPENAI_API_KEY")
    base = os.getenv("OPENAI_BASE_URL") or env.get("OPENAI_BASE_URL")
    if not key or (base and base.rstrip("/") != "https://api.openai.com/v1"):
        parser.error("Standard endpoint and OPENAI_API_KEY required")
    asyncio.run(run_batch(args, key))


if __name__ == "__main__":
    main()
