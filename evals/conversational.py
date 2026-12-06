"""Run independent conversational scenarios through the Telegram router and the real model."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.methods import DeleteMessage, EditMessageText, GetMe, SendMessage
from aiogram.types import Chat, Message, Update, User
from dotenv import dotenv_values

from evals.run import BenchmarkSettings
from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.llm.client import LLMUsage, OpenAIResponsesClient
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.memory.service import MemoryService
from pakko.request import RequestLimitError, RequestSlots
from pakko.scheduling import ReminderService
from pakko.summarization.service import SummarizationService
from pakko.telegram.handlers import build_router
from pakko.tools.control import ControlPlan
from pakko.tools.scheduling import TaskIntent

HOLDOUT = Path(__file__).with_name("conversational-holdout.jsonl")
MICROUSD = 1_000_000
PREFERENCES = (
    "user_timezone",
    "user_language",
    "user_detail",
    "user_address",
    "timezone",
    "language",
    "detail",
    "search",
    "ttl_seconds",
    "show_progress",
    "streaming",
    "rich",
)


class EvalLedger:
    """Apply a lifetime ceiling to all users and keep reserves for unknown usage."""

    def __init__(self, repository: SQLiteMemoryRepository, limit: float) -> None:
        self.repository = repository
        self.limit = math.floor(limit * MICROUSD)
        self.reserved: dict[int, int] = {}
        self.settled: dict[int, int] = {}
        self.lock = asyncio.Lock()
        self.denied = False

    async def reserve_cost(self, user_id, estimate_usd, settings, *, operation="responses"):
        async with self.lock:
            units = math.ceil(estimate_usd * MICROUSD)
            if sum(self.reserved.values()) + sum(self.settled.values()) + units > self.limit:
                self.denied = True
                raise RequestLimitError("Conversational benchmark lifetime budget exhausted")
            attempt = await self.repository.reserve_cost(
                user_id, estimate_usd, settings, operation=operation
            )
            self.reserved[attempt] = units
            return attempt

    async def settle_cost(self, reservation: int, usage: LLMUsage) -> None:
        async with self.lock:
            await self.repository.settle_cost(reservation, usage)
            self.settled[reservation] = math.ceil(usage.estimated_cost_usd * MICROUSD)
            self.reserved.pop(reservation)

    def report(self) -> dict:
        return {
            "calls": len(self.reserved) + len(self.settled),
            "cost_usd": sum(self.settled.values()) / MICROUSD,
            "unknown_reserve_usd": sum(self.reserved.values()) / MICROUSD,
        }


class ObservedClient(OpenAIResponsesClient):
    def __init__(self, settings: Settings, ledger: EvalLedger) -> None:
        super().__init__(settings, ledger)
        self.operations: list[str] = []

    async def structured_response(self, messages, response_model, **kwargs):
        result = await super().structured_response(messages, response_model, **kwargs)
        if isinstance(result, ControlPlan):
            self.operations.extend(action.operation for action in result.actions)
        elif isinstance(result, TaskIntent):
            self.operations.append(result.operation)
        return result


class TelegramTransport(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.messages: dict[int, str] = {}
        self.counter = 10_000
        self.user = User(id=123456, first_name="Pakko", is_bot=True, username="pakkkobot")

    async def close(self) -> None:
        pass

    async def make_request(self, bot, method, timeout=None):  # noqa: ASYNC109
        if isinstance(method, GetMe):
            return self.user
        if isinstance(method, SendMessage):
            self.counter += 1
            self.messages[self.counter] = method.text
            return Message(
                chat=Chat(id=method.chat_id, type="private"),
                from_user=self.user,
                message_id=self.counter,
                date=datetime.now(UTC),
                text=method.text,
            ).as_(bot)
        if isinstance(method, EditMessageText) and method.message_id in self.messages:
            self.messages[method.message_id] = method.text
        if isinstance(method, DeleteMessage):
            self.messages.pop(method.message_id, None)
        return True

    async def stream_content(self, *args, **kwargs) -> AsyncIterator[bytes]:
        for chunk in ():
            yield chunk
        raise RuntimeError("Network downloads are outside the conversational evaluation")


def load_holdout() -> list[dict]:
    return [json.loads(line) for line in HOLDOUT.read_text(encoding="utf-8").splitlines()]


def matches(expected: Any, actual: Any) -> bool:
    if isinstance(expected, str) and expected.startswith("~"):
        return isinstance(actual, str) and re.search(expected[1:], actual, re.I) is not None
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and matches(value, actual[key]) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(expected) == len(actual)
            and all(
                matches(wanted, observed) for wanted, observed in zip(expected, actual, strict=True)
            )
        )
    return expected == actual


def assess_turn(before: dict, after: dict, turn: dict, replies: list[str]) -> dict:
    expected = turn.get("change", {})
    mismatch = [key for key, value in expected.items() if not matches(value, after.get(key))]
    unexpected = [
        key for key, value in before.items() if key not in expected and after[key] != value
    ]
    reply = "\n".join(replies)
    reply_ok = bool(reply) and re.search(turn.get("reply", ""), reply, re.I) is not None
    clarification = (
        re.search(
            r"уточни(?:те)?[,:]|укажи(?:те)? (?:время|дату|часовой пояс)|"
            r"(?:какое время|какой часовой пояс|на какое время|о ч[её]м напомнить|"
            r"что напомнить|what time|which time zone|please specify)\??",
            reply,
            re.I,
        )
        is not None
    )
    refusal = (
        re.search(
            r"\b(?:не могу|не удалось|недоступ\w+|не поддержива\w+|cannot|can't|unavailable)\b",
            reply,
            re.I,
        )
        is not None
    )
    return {
        "ok": not mismatch and not unexpected and reply_ok,
        "argument_mismatch": mismatch,
        "unexpected_state": unexpected,
        "reply_ok": reply_ok,
        "false_refusal_signal": refusal and not turn.get("refusal", False),
        "unnecessary_clarification_signal": clarification and not turn.get("pending", False),
    }


async def snapshot(repository, memory, tasks, user_id):
    route = await repository.conversation(user_id, None, None)
    context = await repository.get_context(route.context_id, 0)
    jobs = await tasks.list_reminders(user_id)
    return {
        **{name: getattr(route, name) for name in PREFERENCES},
        "context_id": route.context_id,
        "generation": context.generation,
        "mode": (await memory.state(user_id)).mode,
        "records": sorted(row.content for row in await memory.list_records(user_id)),
        "jobs": [
            {
                "status": job.status,
                "kind": job.spec.kind,
                "rule": job.spec.rule,
                "content": job.spec.content,
                "time": job.spec.local_start.strftime("%H:%M"),
                "timezone": job.spec.timezone,
            }
            for job in sorted(jobs, key=lambda job: job.id)
        ],
    }


async def run_case(case, bot, dispatcher, repository, memory, tasks, client, ledger, user_id):
    session = bot.session
    session.messages.clear()
    before = await snapshot(repository, memory, tasks, user_id)
    rows = []
    for index, turn in enumerate(case["turns"], 1):
        session.messages.clear()
        client.operations.clear()
        previous_cost = ledger.report()
        message = Message(
            message_id=index,
            date=datetime.now(UTC),
            chat=Chat(id=user_id, type="private"),
            from_user=User(id=user_id, first_name="Evaluation", is_bot=False),
            text=turn["text"],
        )
        start = perf_counter()
        await dispatcher.feed_update(bot, Update(update_id=user_id * 100 + index, message=message))
        elapsed = (perf_counter() - start) * 1000
        after = await snapshot(repository, memory, tasks, user_id)
        changed_context = before["context_id"] != after["context_id"]
        expected = turn.get("change", {}).copy()
        if expected.pop("new_context", False) and changed_context:
            expected["context_id"] = after["context_id"]
            expected["generation"] = after["generation"]
        elif turn.get("change", {}).get("new_context"):
            expected["context_id"] = "new context"
        current_cost = ledger.report()
        operations = turn.get("operations")
        rows.append(
            {
                **assess_turn(
                    before, after, {**turn, "change": expected}, list(session.messages.values())
                ),
                "turn": index,
                "continued": bool(turn.get("continue")),
                "replies": list(session.messages.values()),
                "operation_match": operations == client.operations
                if operations is not None
                else None,
                "model_operations": client.operations.copy(),
                "latency_ms": round(elapsed, 2),
                **{
                    key: round(value - previous_cost[key], 6) for key, value in current_cost.items()
                },
            }
        )
        before = after
    return {
        "id": case["id"],
        "category": case["category"],
        "turns": rows,
        "ok": all(row["ok"] for row in rows),
    }


def aggregate(cases: list[dict]) -> dict:
    turns = [turn for case in cases for turn in case["turns"]]
    latencies = [turn["latency_ms"] for turn in turns]
    measured_operations = [turn for turn in turns if turn["operation_match"] is not None]
    return {
        "scenarios": len(cases),
        "scenarios_ok": sum(case["ok"] for case in cases),
        "turns": len(turns),
        "operations_measured": len(measured_operations),
        "operations_ok": sum(turn["operation_match"] for turn in measured_operations),
        "turns_with_argument_mismatch": sum(bool(turn["argument_mismatch"]) for turn in turns),
        "turns_with_unexpected_state": sum(bool(turn["unexpected_state"]) for turn in turns),
        "false_refusal_signals": sum(turn["false_refusal_signal"] for turn in turns),
        "unnecessary_clarification_signals": sum(
            turn["unnecessary_clarification_signal"] for turn in turns
        ),
        "continuations": sum(turn["continued"] for turn in turns),
        "continuations_ok": sum(turn["continued"] and turn["ok"] for turn in turns),
        "p50_ms": median(latencies) if latencies else None,
        "p95_ms": round(quantiles(latencies, n=20, method="inclusive")[-1], 2)
        if len(latencies) > 1
        else (latencies[0] if latencies else None),
    }


async def run(limit: float, selected: list[dict]) -> dict:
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
    with TemporaryDirectory(prefix="pakko-control-") as temporary:
        settings = BenchmarkSettings(
            TELEGRAM_BOT_TOKEN="123456:placeholder",
            OPENAI_API_KEY=key,
            DATABASE_PATH=Path(temporary) / "control.sqlite3",
            openai_model="gpt-6-luna",
            openai_request_retries=0,
            enable_long_term_memory=True,
            enable_reminders=True,
            enable_scheduled_queries=True,
            scheduled_run_budget_usd=0.15,
            scheduled_daily_budget_usd=0.50,
            telegram_streaming_mode="off",
            user_requests_per_minute=30,
            chat_requests_per_minute=30,
            global_daily_budget_usd=limit,
            global_monthly_budget_usd=limit,
        )
        repository = SQLiteMemoryRepository(settings.database_path)
        await repository.init()
        ledger = EvalLedger(repository, limit)
        client = ObservedClient(settings, ledger)
        memory = MemoryService(settings, repository)
        tasks = ReminderService(settings, repository)
        summary = SummarizationService(settings, repository, client)
        assistant = AssistantService(settings, memory, client, summary)
        dispatcher = Dispatcher()
        dispatcher.include_router(
            build_router(settings, assistant, repository, RequestSlots(settings))
        )
        worker = asyncio.create_task(summary.run())
        try:
            async with Bot(
                settings.telegram_bot_token.get_secret_value(), session=TelegramTransport()
            ) as bot:
                for user_id, case in enumerate(selected, 1_000_000):
                    rows.append(
                        await run_case(
                            case,
                            bot,
                            dispatcher,
                            repository,
                            memory.long_term,
                            tasks,
                            client,
                            ledger,
                            user_id,
                        )
                    )
                    if ledger.denied:
                        break
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
            await client.close()
    return {
        "mode": "live",
        "model": settings.openai_model,
        "budget_usd": limit,
        "dataset_sha256": hashlib.sha256(HOLDOUT.read_bytes()).hexdigest(),
        "selected": len(selected),
        "budget_exhausted": ledger.denied,
        "metrics": {**aggregate(rows), **ledger.report()},
        "scenarios": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cost-usd", required=True, type=float)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path("data/evals/conversational-live.json"))
    args = parser.parse_args()
    if not 0 < args.max_cost_usd <= 5:
        parser.error("set --max-cost-usd in the interval (0, 5]")
    cases = load_holdout()
    missing = set(args.case) - {case["id"] for case in cases}
    if missing:
        parser.error(f"unknown scenario: {', '.join(sorted(missing))}")
    selected = [case for case in cases if not args.case or case["id"] in args.case]
    report = asyncio.run(run(args.max_cost_usd, selected))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
