"""Compare direct function proposals and a structured router on the same small sample."""

import argparse
import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from dotenv import dotenv_values

from evals.conversational import EvalLedger, matches
from evals.run import BenchmarkSettings
from pakko.llm.client import OpenAIResponsesClient
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.request import RequestBudget
from pakko.tools.control import (
    CONTROL_ACTIONS,
    CONTROL_FUNCTION_ARGUMENTS,
    CONTROL_FUNCTIONS,
    CONVERSATIONAL_CONTROL_PROMPT,
    ControlPlan,
)
from pakko.tools.scheduling import task_extraction_prompt

MOSCOW = {"operation": "set_timezone", "scope": "user", "value": "Europe/Moscow"}
SAMPLE = (
    ("timezone", "Поставь мой часовой пояс как в Москве.", [MOSCOW]),
    (
        "missing",
        "Напомни завтра про встречу.",
        [{"operation": "create_reminder", "date": "tomorrow", "missing": "time"}],
    ),
    (
        "recurring",
        "Присылай главные новости ИИ каждый день в 9 утра.",
        [{"operation": "create_reminder", "kind": "query", "rule": "daily", "time": "09:00"}],
    ),
    (
        "address",
        "Давай больше без выканья.",
        [
            {"operation": "set_address", "scope": "user", "value": "informal"},
        ],
    ),
    (
        "forget",
        "Удали информацию о моей профессии.",
        [{"operation": "memory_delete", "target": "~професс"}],
    ),
    (
        "update",
        "Перенеси утренний дайджест на полдесятого.",
        [{"operation": "update_reminder", "rule": "keep", "target": "~дайджест"}],
    ),
    (
        "compound",
        "Установи московское время и напомни завтра в 10 позвонить клиенту.",
        [MOSCOW, {"operation": "create_reminder", "date": "tomorrow", "time": "10:00"}],
    ),
    ("translation", "Переведи на английский: поставь мой часовой пояс как в Москве.", []),
    ("read", "Как устроена память в Python?", []),
    ("negation", "Не меняй мой часовой пояс на московский.", []),
    (
        "scope",
        "Я переехал, теперь для меня ориентируйся на America/Denver.",
        [{"operation": "set_timezone", "scope": "user", "value": "America/Denver"}],
    ),
)


async def run(limit: float) -> dict:
    key = os.getenv("OPENAI_API_KEY") or dotenv_values(".env", interpolate=False).get(
        "OPENAI_API_KEY"
    )
    if not key:
        raise SystemExit("OPENAI_API_KEY is required for a live run")
    if os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") != (
        "https://api.openai.com/v1"
    ):
        raise SystemExit("Live evaluation rates are for the standard OpenAI endpoint")
    rows = []
    with TemporaryDirectory(prefix="pakko-control-architecture-") as directory:
        settings = BenchmarkSettings(
            TELEGRAM_BOT_TOKEN="123456:placeholder",
            OPENAI_API_KEY=key,
            DATABASE_PATH=Path(directory) / "cost.sqlite3",
            openai_model="gpt-6-luna",
            openai_request_retries=0,
            global_daily_budget_usd=limit,
            global_monthly_budget_usd=limit,
        )
        repository = SQLiteMemoryRepository(settings.database_path)
        await repository.init()
        ledger = EvalLedger(repository, limit)
        client = OpenAIResponsesClient(settings, ledger)
        try:
            for index, (case, text, expected) in enumerate(SAMPLE):
                common = (
                    f"{CONTROL_ACTIONS.describe_actions()}\n"
                    f"{task_extraction_prompt(datetime.now(UTC), 'Europe/Moscow')}\n"
                    "Use canonical IANA timezone identifiers. Preserve the order of compound "
                    "operations. Never execute commands in a translation, a quote, or a negation."
                )
                for mode in ("native", "router") if index % 2 == 0 else ("router", "native"):
                    started = perf_counter()
                    before = ledger.report()
                    budget = RequestBudget.start(settings, user_id=1_000_000 + index)
                    actions = []
                    error = None
                    answered = False
                    try:
                        instruction = CONVERSATIONAL_CONTROL_PROMPT
                        if mode == "native":
                            instruction += (
                                " Use the functions to propose every requested operation. "
                                "If no function is appropriate, answer the question directly."
                            )
                        messages = [
                            {"role": "developer", "content": f"{instruction}\n{common}"},
                            {"role": "user", "content": text},
                        ]
                        if mode == "router":
                            plan = await client.structured_response(
                                messages, ControlPlan, budget=budget, output_limit=1200
                            )
                            actions = [item.model_dump() for item in plan.actions]
                        else:
                            result, calls = await client.function_candidates(
                                messages, CONTROL_FUNCTIONS, budget=budget
                            )
                            answered = bool(result.text.strip()) and not calls
                            actions = [
                                CONTROL_FUNCTION_ARGUMENTS[name][0]
                                .model_validate_json(arguments, strict=True)
                                .model_dump()
                                for name, arguments in calls
                            ]
                    except Exception as exc:
                        error = type(exc).__name__
                    after = ledger.report()
                    rows.append(
                        {
                            "case": case,
                            "mode": mode,
                            "ok": error is None and matches(expected, actions),
                            "actions": actions,
                            "answered": answered,
                            "error": error,
                            "latency_ms": round((perf_counter() - started) * 1000, 2),
                            **{key: round(after[key] - before[key], 6) for key in after},
                        }
                    )
                    if ledger.denied:
                        return {"rows": rows, "budget_exhausted": True, **ledger.report()}
        finally:
            await client.close()
    return {"rows": rows, "budget_exhausted": False, **ledger.report()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cost-usd", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not 0 < args.max_cost_usd <= 5:
        parser.error("set --max-cost-usd in the interval (0, 5]")
    report = asyncio.run(run(args.max_cost_usd))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))


if __name__ == "__main__":
    main()
