import argparse
import json
import sys
from time import time

from pydantic import ValidationError
from pydantic_settings import SettingsError

from pakko.config import load_settings
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.scheduling import ReminderService

FEATURES = (
    "enable_web_search",
    "enable_exact_tools",
    "enable_structured_documents",
    "enable_answer_actions",
    "enable_feedback",
    "enable_media_groups",
    "enable_long_term_memory",
    "enable_reminders",
    "enable_scheduled_queries",
    "enable_monitoring",
    "enable_guest_mode",
    "enable_deep_research",
    "enable_auto_research",
    "enable_code_interpreter",
    "enable_voice_messages",
    "enable_private_topics",
    "enable_product_metrics",
)
BUDGETS = (
    "user_daily_budget_usd",
    "global_daily_budget_usd",
    "global_monthly_budget_usd",
    "scheduled_run_budget_usd",
    "scheduled_daily_budget_usd",
    "research_budget_usd",
)


def healthy() -> bool:
    settings = load_settings()
    heartbeat = settings.healthcheck_path
    if not heartbeat:
        return False
    try:
        return (
            time() - heartbeat.stat().st_mtime < settings.healthcheck_max_age_seconds
            and heartbeat.read_text(encoding="ascii") == "polling"
        )
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Pakko polling or report effective settings")
    parser.add_argument("--features", action="store_true", help="Print redacted settings as JSON")
    args = parser.parse_args(argv)
    try:
        if not args.features:
            return 0 if healthy() else 1
        settings = load_settings()
    except (ValidationError, SettingsError):
        print("Invalid Pakko configuration", file=sys.stderr)
        return 2
    tasks = ReminderService(settings, SQLiteMemoryRepository(settings.database_path))
    profile = {
        "model": settings.openai_model,
        "access_mode": settings.access_mode,
        "features": {name: getattr(settings, name) for name in FEATURES},
        "budgets_usd": {name: getattr(settings, name) for name in BUDGETS},
        "scheduler": {
            "reminders": tasks.kind_allowed("reminder"),
            "scheduled_queries": tasks.kind_allowed("query"),
            "news_digests": tasks.kind_allowed("query", needs_web=True),
            "monitoring": tasks.kind_allowed("monitor"),
        },
    }
    print(json.dumps(profile, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
