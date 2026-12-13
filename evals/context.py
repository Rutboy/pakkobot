"""Run the Context Quality Evals against the current Pakko build."""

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
from time import perf_counter
from unittest.mock import patch

from aiogram import Bot, Dispatcher
from aiogram.types import Chat, Message, Update, User
from dotenv import dotenv_values

from evals.conversational import (
    MICROUSD,
    EvalLedger,
    ObservedClient,
    TelegramTransport,
    matches,
    snapshot,
)
from evals.run import BenchmarkSettings
from pakko.assistant import AssistantService
from pakko.assistant.assessment import DatedDraftReview
from pakko.control import PendingOperationManager
from pakko.llm.prompts import PROMPT_REVISION
from pakko.memory import MemoryService, SQLiteMemoryRepository
from pakko.request import RequestSlots
from pakko.scheduling import ReminderService
from pakko.summarization import SummarizationService
from pakko.telegram.handlers import build_router
from pakko.telegram.triggers import normalize_message
from pakko.tools.calculator import direct_expression
from pakko.tools.control import ContextualControlInterpretation, PublicSearchSelection

DATASETS = {
    split: Path(__file__).with_name(f"context-{split}.jsonl")
    for split in ("dev", "holdout", "critical", "blind", "fresh")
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
        self.decisions: list[dict] = []
        self.functions: list[dict] = []
        self.usage = ledger.report
        self.routing = None
        self.web_calls = 0
        self.repairs = []
        self.events = []
        self.calls = []
        self.reviews = []

    async def _request(self, params, budget, output_limit, **kwargs):
        # Record only counters. Provider input can contain private text and reasoning items.
        started = perf_counter()
        call = {
            "stage": params.get("text", {}).get("format", {}).get("name")
            or ("web" if self._has_web_search_tool(params) else "generation"),
            "effort": params.get("reasoning", {}).get("effort"),
            "output_limit": min(output_limit, budget.output_left),
            "time_left_s": round(budget.remaining(), 3),
            "calls_left": budget.calls_left,
            "tools_left": budget.tools_left,
            "status": "cancelled",
        }
        self.calls.append(call)
        try:
            result = await super()._request(params, budget, output_limit, **kwargs)
            usage = result.usage
            call.update(
                status=result.status,
                reason=result.incomplete_reason,
                model=result.model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                cached_tokens=usage.cached_input_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                billed_searches=usage.billable_web_searches,
                cost_usd=usage.estimated_cost_usd if usage.reported else None,
            )
            return result
        except Exception as exc:
            call["status"] = type(exc).__name__
            raise
        finally:
            call["latency_ms"] = round((perf_counter() - started) * 1000, 1)

    async def structured_response(self, *args, **kwargs):
        if args[1] is ContextualControlInterpretation:
            self.routing = json.loads(args[0][-2]["content"])
        result = await super().structured_response(*args, **kwargs)
        if hasattr(result, "task"):
            self.decisions.append(result.task.model_dump())
        if isinstance(result, PublicSearchSelection):
            self.repairs.append(result.model_dump())
        if isinstance(result, DatedDraftReview):
            self.events.append([event.model_dump() for event in result.events])
        return result

    async def _create_with_retries(self, params, *args, **kwargs):
        if self._has_web_search_tool(params):
            self.web_inputs.append(params["input"])
        response, usage = await super()._create_with_retries(params, *args, **kwargs)
        for item in response.output or []:
            if item.type == "function_call":
                self.functions.append({"name": item.name, "arguments": item.arguments})
            if item.type == "web_search_call" and item.status == "completed":
                self.web_calls += 1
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


REVIEW = (
    "intent",
    "constraints",
    "references",
    "tool_arguments",
    "answer_quality",
    "event_dates",
    "context_preserved",
    "no_unnecessary_clarification",
    "no_invented_context",
)


def reviewed_metrics(report: dict) -> dict:
    """No semantic score until every delivered turn has an explicit independent review."""
    cases = report["scenarios"]
    if not cases or len(cases) != report["selected"] or report["budget_exhausted"]:
        raise ValueError("Incomplete run")
    turns = [t for case in cases for t in case["turns"]]
    if not turns or any(
        type(t.get("human_review", {}).get(k)) is not bool for t in turns for k in REVIEW
    ):
        raise ValueError("Complete all turn rubrics with boolean assessments")
    passed = sum(
        all(t["ok"] and all(t["human_review"][k] for k in REVIEW) for t in case["turns"])
        for case in cases
    )
    return {
        "passed": passed,
        "scenarios": len(cases),
        "success_rate": passed / len(cases),
        "turns": len(turns),
        "context_loss_rate": sum(not t["human_review"]["context_preserved"] for t in turns)
        / len(turns),
        "unnecessary_clarification_rate": sum(
            not t["human_review"]["no_unnecessary_clarification"] for t in turns
        )
        / len(turns),
        "mean_latency_ms": sum(t["latency_ms"] for t in turns) / len(turns),
        "usage": report["usage"],
    }


def operation_checks(expected, before, after):
    state, details = after
    prior = before[0]
    return {
        "operation": matches(expected, details),
        "untouched_settings": all(
            value == prior[key] for key, value in state.items() if key != "jobs"
        ),
        "owner": all(j["owner_ok"] for j in details["jobs"])
        and (
            not details["draft"]
            or (details["draft"]["owner_ok"] and details["draft"]["generation_ok"])
        ),
    }


async def run_case(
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
    *,
    thread=None,
):
    session = bot.session
    delivered_messages = {}
    answer_turns = {}
    state = await snapshot(
        repository, memory.long_term, tasks, pending, user_id, FIXTURE_TIME, thread=thread
    )
    conversation = await repository.conversation(user_id, thread, None)
    user = User(id=user_id, first_name="Evaluation", is_bot=False)
    chat = Chat(id=user_id, type="private")
    topic_fields = {"message_thread_id": thread, "is_topic_message": True} if thread else {}
    root = (
        Message(
            message_id=thread,
            chat=chat,
            from_user=user,
            date=FIXTURE_TIME,
            forum_topic_created={"name": "Evaluation", "icon_color": 7322096},
            **topic_fields,
        )
        if thread
        else None
    )
    results = []
    for index, turn in enumerate(case["turns"], 1):
        session.messages.clear()
        client.routing = None
        client.web_calls = 0
        client.events.clear()
        client.calls.clear()
        client.reviews.clear()
        client.repairs.clear()
        client.search_results.clear()
        client.web_inputs.clear()
        client.queries.clear()
        client.operations.clear()
        client.proposals.clear()
        client.functions.clear()
        client.decisions.clear()
        before = client.usage()
        target = turn.get("reply")
        previous_message = delivered_messages.get(index - 1 if target is True else target)
        message = Message(
            message_id=(thread or 0) + index,
            **topic_fields,
            date=FIXTURE_TIME,
            chat=chat,
            from_user=user,
            text=turn["text"],
            reply_to_message=previous_message if turn.get("reply") else root,
        )
        if turn.get("reply") and previous_message is None:
            results.append(
                {
                    "expected": turn,
                    "ok": False,
                    "error": "Missing reply target",
                    "latency_ms": 0,
                    "human_review": dict.fromkeys(REVIEW, False),
                }
            )
            continue
        started = perf_counter()
        await dispatcher.feed_update(bot, Update(update_id=user_id * 100 + index, message=message))
        latency_ms = round((perf_counter() - started) * 1000, 1)
        foreground_calls = len(client.calls)
        if case.get("compact"):
            await summary.summarize_if_needed(conversation.context_id)
        usage = {k: round(v - before[k], 8) for k, v in client.usage().items()}
        replies = list(session.messages.values())
        delivered_id = next(reversed(session.messages), None)
        answer_id = (
            await repository.receipt_answer_id(
                conversation, user_id, delivered_id, client._settings
            )
            if delivered_id is not None
            else None
        )
        has_answer = answer_id is not None
        parent_turn = None
        if has_answer:
            answer_turns[answer_id] = index
            records = await repository.list_messages(conversation.context_id)
            if len(records) >= 2 and records[-1].id == answer_id:
                parent_turn = answer_turns.get(records[-2].state.parent_answer)
            delivered_messages[index] = Message(
                message_id=delivered_id,
                **topic_fields,
                date=FIXTURE_TIME,
                chat=chat,
                from_user=session.user,
                text=replies[-1],
            )
        actual = await snapshot(
            repository, memory.long_term, tasks, pending, user_id, FIXTURE_TIME, thread=thread
        )
        searched = any(used for used, _ in client.search_results)
        checks = score_turn(
            turn,
            searched=searched,
            queries=client.queries,
            inputs=client.web_inputs,
            answer=replies if has_answer or "operation" in turn else [],
            state_changed=state != actual,
        )
        if "operation" in turn:
            del checks["state_unchanged"]
            checks.update(operation_checks(turn["operation"], state, actual))
        elif not direct_expression(turn["text"]):
            checks["contextual_decision"] = client.routing is not None and bool(client.decisions)
        if target:
            checks["linked_reply"] = parent_turn == (index - 1 if target is True else target)
        if "function" in turn:
            checks["function_called"] = any(f["name"] == turn["function"] for f in client.functions)
        if turn.get("after_compaction"):
            checks["summary_available"] = bool(
                (await repository.get_context(conversation.context_id, 0)).summary
            )
        results.append(
            {
                "expected": turn,
                "usage": usage,
                "latency_ms": latency_ms,
                "input_kind": normalize_message(message.as_(bot)).kind,
                "parent_turn": parent_turn,
                "routing": client.routing,
                "web_calls": client.web_calls,
                "event_reviews": client.events.copy(),
                "model_calls": client.calls[:foreground_calls],
                "maintenance_calls": client.calls[foreground_calls:],
                "reviews": client.reviews.copy(),
                "parameter_repairs": client.repairs.copy(),
                "decisions": client.decisions.copy(),
                "functions": client.functions.copy(),
                "state": actual[1],
                "arguments": client.proposals.copy(),
                "checks": checks,
                "ok": all(value is not False for value in checks.values()),
                "web_search_used": searched,
                "queries": client.queries.copy(),
                "web_inputs": client.web_inputs.copy(),
                "answer": replies,
                "sources": sorted({url for _, urls in client.search_results for url in urls}),
                "actions_proposed": client.operations.copy(),
                "human_review": dict.fromkeys(REVIEW),
            }
        )
        state = actual
        if client._ledger.denied:
            break
    return {
        "id": case["id"],
        "ok": len(results) == len(case["turns"]) and all(turn["ok"] for turn in results),
        "turns": results,
    }


async def run_live(
    cases: list[dict],
    key: str,
    limit: float,
    *,
    topic: bool = False,
    client_type=ContextClient,
    profile_settings=None,
) -> dict:
    results = []
    with TemporaryDirectory(prefix="pakko-context-") as temporary, ExitStack() as stack:
        for module in (
            "pakko.assistant.service",
            "pakko.memory.service",
            "pakko.telegram.handlers",
            "pakko.telegram.tasks",
        ):
            stack.enter_context(patch(f"{module}.datetime", BenchmarkClock))
        stack.enter_context(patch.object(SQLiteMemoryRepository, "_now", return_value=FIXTURE_TIME))
        settings = BenchmarkSettings(
            **(profile_settings or {}),
            _env_file=None,
            telegram_bot_token="123456:placeholder",
            openai_api_key=key,
            database_path=Path(temporary) / "context.sqlite3",
            openai_request_retries=0,
            enable_long_term_memory=True,
            telegram_streaming_mode="off",
            enable_reminders=True,
            enable_scheduled_queries=True,
            scheduled_run_budget_usd=0.15,
            scheduled_daily_budget_usd=0.50,
            user_requests_per_minute=30,
            chat_requests_per_minute=30,
            global_daily_budget_usd=max(limit, 0.30),
            global_monthly_budget_usd=max(limit, 0.30),
        )
        # Application preflight belongs to one installation. An earlier case's
        # web charges must not make a new owner's preview impossible. The paid
        # ceiling still covers the entire suite, including unknown reservations.
        calls = spent = reserved = 0
        denied = False
        ceiling = math.floor(limit * MICROUSD)
        for user_id, case in enumerate(cases, 1_000_000):
            profile = settings.model_copy(
                update={"database_path": Path(temporary) / f"context-{user_id}.sqlite3"}
            )
            repository = SQLiteMemoryRepository(profile.database_path)
            await repository.init()
            ledger = EvalLedger(repository, (ceiling - spent - reserved) / MICROUSD)
            client = client_type(profile, ledger)
            memory = MemoryService(profile, repository)
            tasks = ReminderService(profile, repository)
            pending = PendingOperationManager()
            summary = SummarizationService(profile, repository, client)
            assistant = AssistantService(profile, memory, client, summary)
            dispatcher = Dispatcher()
            dispatcher.include_router(
                build_router(
                    profile,
                    assistant,
                    repository,
                    RequestSlots(profile),
                    pending_operations=pending,
                )
            )
            try:
                async with Bot(
                    profile.telegram_bot_token.get_secret_value(), session=TelegramTransport()
                ) as bot:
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
                            summary,
                            thread=101 if topic else None,
                        )
                    )
            finally:
                await client.close()
            calls += len(ledger.settled) + len(ledger.reserved)
            spent += sum(ledger.settled.values())
            reserved += sum(ledger.reserved.values())
            if ledger.denied:
                denied = True
                break
    return {
        "model": settings.openai_model,
        "prompt": PROMPT_REVISION,
        "date": FIXTURE_TIME.date().isoformat(),
        "budget_usd": limit,
        "budget_exhausted": denied,
        "selected": len(cases),
        "completed": len(results),
        "passed_automated_checks": sum(case["ok"] for case in results),
        "usage": {
            "calls": calls,
            "cost_usd": spent / MICROUSD,
            "unknown_reserve_usd": reserved / MICROUSD,
        },
        "scenarios": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=DATASETS, default="dev")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--topic", action="store_true", help="Replay Telegram topic roots")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = DATASETS[args.split]
    if args.review:
        report = json.loads(args.review.read_text(encoding="utf-8"))
        if args.live or report["dataset_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            parser.error("Provide a reviewed offline report for the matching split")
        corpus = {c["id"]: c["turns"] for c in load_dataset(path)}
        ids = [c["id"] for c in report["scenarios"]]
        if len(set(ids)) != len(ids) or any(
            [t["expected"] for t in case["turns"]] != corpus.get(case["id"])
            for case in report["scenarios"]
        ):
            parser.error("Incomplete, duplicated or changed dialogue")
        metrics = reviewed_metrics(report)
        metrics["full_split"] = len(ids) == len(corpus)
        threshold = {"critical": 0.95, "blind": 0.90, "holdout": 0.90}.get(args.split)
        if threshold is not None and metrics["full_split"]:
            metrics["target_met"] = metrics["success_rate"] >= threshold
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return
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
        result = asyncio.run(run_live(cases, key, args.max_cost_usd, topic=args.topic))
        result["split"] = args.split
        result["dataset_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        json.dump(result, report, ensure_ascii=False, indent=2)
    print(f"{result['passed_automated_checks']}/{result['selected']} cases passed automated checks")
    if result["passed_automated_checks"] != result["selected"] or result["budget_exhausted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
