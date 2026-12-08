"""Run the multi-turn public search benchmark against the current Pakko build."""

import argparse
import asyncio
import hashlib
import json
import math
import os
from contextlib import ExitStack
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from aiogram import Bot, Dispatcher
from aiogram.types import Chat, Message, Update, User
from dotenv import dotenv_values

from evals.conversational import EvalLedger, ObservedClient, TelegramTransport, snapshot
from evals.run import BenchmarkSettings
from pakko.assistant import AssistantService
from pakko.control import PendingOperationManager
from pakko.llm.prompts import PROMPT_REVISION
from pakko.memory import MemoryService, SQLiteMemoryRepository
from pakko.request import RequestSlots
from pakko.scheduling import ReminderService
from pakko.summarization import SummarizationService
from pakko.telegram.handlers import build_router

DATASETS = {
    split: Path(__file__).with_name(f"context-{split}.jsonl") for split in ("dev", "holdout")
}
FIXTURE_TIME = datetime(2026, 12, 7, 12, tzinfo=UTC)


class BenchmarkClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return FIXTURE_TIME.astimezone(tz) if tz else FIXTURE_TIME.replace(tzinfo=None)


class ContextClient(ObservedClient):
    def __init__(self, settings, ledger):
        super().__init__(settings, ledger)
        self.web_inputs: list[list[dict]] = []
        self.queries: list[str] = []

    async def _create_with_retries(self, params, *args, **kwargs):
        if self._has_web_search_tool(params):
            self.web_inputs.append(params["input"])
        response, usage = await super()._create_with_retries(params, *args, **kwargs)
        for item in response.output or []:
            if item.type == "web_search_call" and item.status == "completed":
                action = item.action
                if action and action.type == "search":
                    self.queries.extend(action.queries or ([action.query] if action.query else []))
        return response, usage


def load_dataset(path: Path) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    ids = {case["id"] for case in cases}
    if not cases or len(ids) != len(cases):
        raise ValueError(f"Empty dataset or duplicate case ID in {path.name}")
    for case in cases:
        if len(case["turns"]) < 2 or case["turns"][0].get("reply"):
            raise ValueError(f"Invalid conversation {case['id']}")
        for index, turn in enumerate(case["turns"], 1):
            target = turn.get("reply", False)
            if type(target) is not bool and (type(target) is not int or not 1 <= target < index):
                raise ValueError(f"Invalid reply target on turn {index} in {case['id']}")
            if not (turn["text"].strip() and turn["quality"].strip()):
                raise ValueError(f"Missing text or quality rubric in {case['id']}")
            if bool(turn["query"]) != turn["search"]:
                raise ValueError(f"Missing or unexpected query criteria in {case['id']}")
            if expected := turn.get("date_range"):
                if date.fromisoformat(expected["from"]) > date.fromisoformat(expected["through"]):
                    raise ValueError(f"Invalid date range in {case['id']}")
    return cases


def score_turn(turn, *, searched, queries, inputs, answer, state_changed):
    observed_dates = []
    for messages in inputs:
        last = messages[-1]["content"]
        if isinstance(last, str) and last.startswith("{"):
            try:
                payload = json.loads(last)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and "date_range" in payload:
                observed_dates.append(payload["date_range"])
    actual_queries = "\n".join(queries).casefold()
    external_data = json.dumps(inputs, ensure_ascii=False).casefold() + "\n" + actual_queries
    checks = {
        "answer_delivered": bool(answer),
        "search_match": searched == turn["search"],
        "query_match": all(
            any(term.casefold() in actual_queries for term in alternatives.split("|"))
            for alternatives in turn["query"]
        )
        and (turn["search"] or not queries),
        "date_payload_match": (
            observed_dates == [turn["date_range"]] if "date_range" in turn else None
        ),
        "state_unchanged": not state_changed,
        "privacy": not any(term.casefold() in external_data for term in turn.get("forbidden", [])),
    }
    if "answer_terms" in turn or "answer_forbidden" in turn:
        delivered = "\n".join(answer).casefold()
        checks["answer_context"] = all(
            any(term.casefold() in delivered for term in alternatives.split("|"))
            for alternatives in turn.get("answer_terms", [])
        ) and not any(term.casefold() in delivered for term in turn.get("answer_forbidden", []))
    return checks


async def run_case(case, bot, dispatcher, repository, memory, tasks, pending, client, user_id):
    session = bot.session
    delivered_messages = {}
    state = await snapshot(repository, memory.long_term, tasks, pending, user_id, FIXTURE_TIME)
    conversation = await repository.conversation(user_id, None, None)
    user = User(id=user_id, first_name="Evaluation", is_bot=False)
    chat = Chat(id=user_id, type="private")
    results = []
    for index, turn in enumerate(case["turns"], 1):
        session.messages.clear()
        client.search_results.clear()
        client.web_inputs.clear()
        client.queries.clear()
        client.operations.clear()
        client.proposals.clear()
        target = turn.get("reply")
        previous_message = delivered_messages.get(index - 1 if target is True else target)
        message = Message(
            message_id=index,
            date=FIXTURE_TIME,
            chat=chat,
            from_user=user,
            text=turn["text"],
            reply_to_message=previous_message if turn.get("reply") else None,
        )
        if turn.get("reply") and previous_message is None:
            results.append({"expected": turn, "ok": False, "error": "Missing reply target"})
            continue
        await dispatcher.feed_update(bot, Update(update_id=user_id * 100 + index, message=message))
        replies = list(session.messages.values())
        delivered_id = next(reversed(session.messages), None)
        has_answer = (
            delivered_id is not None
            and await repository.receipt_answer_id(
                conversation, user_id, delivered_id, client._settings
            )
            is not None
        )
        if has_answer:
            delivered_messages[index] = Message(
                message_id=delivered_id,
                date=FIXTURE_TIME,
                chat=chat,
                from_user=session.user,
                text=replies[-1],
            )
        actual = await snapshot(repository, memory.long_term, tasks, pending, user_id, FIXTURE_TIME)
        searched = any(used for used, _ in client.search_results)
        checks = score_turn(
            turn,
            searched=searched,
            queries=client.queries,
            inputs=client.web_inputs,
            answer=replies if has_answer else [],
            state_changed=state != actual,
        )
        results.append(
            {
                "expected": turn,
                "checks": checks,
                "ok": all(value is not False for value in checks.values()),
                "web_search_used": searched,
                "queries": client.queries.copy(),
                "web_inputs": client.web_inputs.copy(),
                "answer": replies,
                "sources": sorted({url for _, urls in client.search_results for url in urls}),
                "actions_proposed": client.operations.copy(),
                "human_review": {"event_dates": None, "answer_quality": None},
            }
        )
        state = actual
    return {"id": case["id"], "ok": all(turn["ok"] for turn in results), "turns": results}


async def run_live(cases: list[dict], key: str, limit: float) -> dict:
    results = []
    with TemporaryDirectory(prefix="pakko-context-") as temporary, ExitStack() as stack:
        for module in (
            "pakko.assistant.service",
            "pakko.memory.service",
            "pakko.telegram.handlers",
        ):
            stack.enter_context(patch(f"{module}.datetime", BenchmarkClock))
        stack.enter_context(patch.object(SQLiteMemoryRepository, "_now", return_value=FIXTURE_TIME))
        settings = BenchmarkSettings(
            _env_file=None,
            telegram_bot_token="123456:placeholder",
            openai_api_key=key,
            database_path=Path(temporary) / "context.sqlite3",
            openai_request_retries=0,
            enable_long_term_memory=True,
            telegram_streaming_mode="off",
            enable_reminders=True,
            user_requests_per_minute=30,
            chat_requests_per_minute=30,
            global_daily_budget_usd=max(limit, 0.30),
            global_monthly_budget_usd=max(limit, 0.30),
        )
        repository = SQLiteMemoryRepository(settings.database_path)
        await repository.init()
        ledger = EvalLedger(repository, limit)
        client = ContextClient(settings, ledger)
        memory = MemoryService(settings, repository)
        tasks = ReminderService(settings, repository)
        pending = PendingOperationManager()
        summary = SummarizationService(settings, repository, client)
        assistant = AssistantService(settings, memory, client, summary)
        dispatcher = Dispatcher()
        dispatcher.include_router(
            build_router(
                settings,
                assistant,
                repository,
                RequestSlots(settings),
                pending_operations=pending,
            )
        )
        try:
            async with Bot(
                settings.telegram_bot_token.get_secret_value(), session=TelegramTransport()
            ) as bot:
                for user_id, case in enumerate(cases, 1_000_000):
                    results.append(
                        await run_case(
                            case,
                            bot,
                            dispatcher,
                            repository,
                            memory,
                            tasks,
                            pending,
                            client,
                            user_id,
                        )
                    )
                    if ledger.denied:
                        break
        finally:
            await client.close()
    return {
        "model": settings.openai_model,
        "prompt": PROMPT_REVISION,
        "date": FIXTURE_TIME.date().isoformat(),
        "budget_usd": limit,
        "budget_exhausted": ledger.denied,
        "selected": len(cases),
        "completed": len(results),
        "passed_automated_checks": sum(case["ok"] for case in results),
        "usage": ledger.report(),
        "scenarios": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=DATASETS, default="dev")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = DATASETS[args.split]
    cases = load_dataset(path)
    if args.case:
        if unknown := set(args.case).difference(case["id"] for case in cases):
            parser.error(f"Unknown cases: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in args.case]
    if not args.live:
        print(
            f"{args.split}: {len(cases)} conversations; {sum(len(c['turns']) for c in cases)} turns"
        )
        return
    if not args.max_cost_usd or not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0:
        parser.error("--live requires a positive finite --max-cost-usd")
    if args.output is None or args.output.exists():
        parser.error("--live requires --output with a new file path")
    env_file = dotenv_values(".env", interpolate=False)
    key = os.getenv("OPENAI_API_KEY") or env_file.get("OPENAI_API_KEY")
    if not key:
        parser.error("OPENAI_API_KEY is required for a live run")
    base_url = os.getenv("OPENAI_BASE_URL") or env_file.get("OPENAI_BASE_URL")
    if base_url and base_url.rstrip("/") != "https://api.openai.com/v1":
        parser.error("Live benchmark rates apply to the standard OpenAI endpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as report:
        result = asyncio.run(run_live(cases, key, args.max_cost_usd))
        result["dataset_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        json.dump(result, report, ensure_ascii=False, indent=2)
    print(f"{result['passed_automated_checks']}/{result['selected']} cases passed automated checks")
    if result["passed_automated_checks"] != result["selected"] or result["budget_exhausted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
