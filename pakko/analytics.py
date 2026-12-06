import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any


class ProductEvent(StrEnum):
    STARTUP = "startup"
    REQUEST = "request"
    DELIVERED = "delivered"
    ERROR = "error"
    CANCELLED = "cancelled"
    SEARCH = "search"
    TOOL = "tool"
    RESEARCH = "research"
    EXPORT = "export"
    RATING = "rating"
    MEMORY_ENABLED = "memory_enabled"
    MEMORY_USED = "memory_used"
    MEMORY_CANDIDATE = "memory_candidate"
    REMINDER_CREATED = "reminder_created"
    REMINDER_ATTEMPT = "reminder_attempt"
    REMINDER_SENT = "reminder_sent"
    GUEST_REQUEST = "guest_request"
    GUEST_SENT = "guest_sent"


def _ratio(count: int, total: int) -> dict[str, int | float | None]:
    return {"numerator": count, "denominator": total, "value": count / total if total else None}


def read_report(path: Path, since: datetime) -> dict[str, Any]:
    cutoff = since.astimezone(UTC).isoformat()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        counts = Counter(
            dict(
                db.execute(
                    "SELECT kind, COUNT(*) FROM product_events WHERE created_at >= ? GROUP BY kind",
                    (cutoff,),
                )
            )
        )
        users: dict[int, set[date]] = defaultdict(set)
        for owner, day in db.execute(
            """SELECT DISTINCT user_id, substr(created_at, 1, 10) FROM product_events
               WHERE created_at >= ? AND kind = 'request' AND user_id IS NOT NULL""",
            (cutoff,),
        ):
            users[owner].add(date.fromisoformat(day))
        delivered_from_window, successful_users = db.execute(
            """SELECT COUNT(DISTINCT d.request_key), COUNT(DISTINCT r.user_id)
               FROM product_events r JOIN product_events d ON d.request_key = r.request_key
               WHERE r.kind = 'request' AND r.created_at >= ? AND d.kind = 'delivered'""",
            (cutoff,),
        ).fetchone()
        guest_delivered_from_window = db.execute(
            """SELECT COUNT(DISTINCT d.request_key)
               FROM product_events r JOIN product_events d ON d.request_key = r.request_key
               WHERE r.kind = 'guest_request' AND r.created_at >= ? AND d.kind = 'guest_sent'""",
            (cutoff,),
        ).fetchone()[0]
        latencies = [
            row[0]
            for row in db.execute(
                """SELECT elapsed_ms FROM product_events WHERE created_at >= ?
                   AND kind = 'delivered' AND elapsed_ms IS NOT NULL ORDER BY elapsed_ms""",
                (cutoff,),
            )
        ]
        costs = dict(
            db.execute(
                """SELECT operation, SUM(cost_microusd) / 1000000.0 FROM llm_attempts
               WHERE created_at >= ? GROUP BY operation""",
                (cutoff,),
            )
        )
        positive, rated = db.execute(
            """SELECT COUNT(CASE WHEN rating = 'helpful' THEN 1 END), COUNT(*)
               FROM answer_feedback WHERE rated_at >= ?""",
            (cutoff,),
        ).fetchone()
        observed_since = db.execute("SELECT MIN(created_at) FROM product_events").fetchone()[0]
        pending = db.execute(
            "SELECT COUNT(*) FROM reminders WHERE status IN ('pending', 'leased')"
        ).fetchone()[0]

    def percentile(fraction: float) -> int | None:
        return latencies[math.ceil(fraction * len(latencies)) - 1] if latencies else None

    def retention(days: int) -> dict[str, int | float | None]:
        today = datetime.now(UTC).date()
        cohort = [
            days_seen
            for days_seen in users.values()
            if min(days_seen) + timedelta(days=days) < today
        ]
        retained = sum(min(days_seen) + timedelta(days=days) in days_seen for days_seen in cohort)
        return _ratio(retained, len(cohort))

    delivered = counts[ProductEvent.DELIVERED]
    return {
        "since_utc": cutoff,
        "observed_since_utc": observed_since,
        "event_counts": dict(counts),
        "active_users": len(users),
        "users_with_delivery": successful_users,
        "observed_activation_rate": _ratio(successful_users, len(users)),
        "repeat_active_days": _ratio(sum(len(days) > 1 for days in users.values()), len(users)),
        "observed_d1": retention(1),
        "observed_d7": retention(7),
        "delivery_rate": _ratio(delivered_from_window, counts[ProductEvent.REQUEST]),
        "memory_share": _ratio(counts[ProductEvent.MEMORY_USED], delivered),
        "guest_delivery_rate": _ratio(
            guest_delivered_from_window, counts[ProductEvent.GUEST_REQUEST]
        ),
        "reminder_attempt_success": _ratio(
            counts[ProductEvent.REMINDER_SENT], counts[ProductEvent.REMINDER_ATTEMPT]
        ),
        "p50_delivery_ms": percentile(0.5),
        "p95_delivery_ms": percentile(0.95),
        "positive_feedback_among_live_ratings": _ratio(positive, rated),
        "ledger_usd_by_operation": costs,
        "ledger_usd_per_active_user": sum(costs.values()) / len(users) if users else None,
        "ledger_usd_per_delivered_answer": sum(costs.values()) / delivered if delivered else None,
        "active_reminders": pending,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Read aggregate Pakko metrics from SQLite.")
    parser.add_argument("--database", type=Path, default=Path("data/pakko.sqlite3"))
    parser.add_argument("--days", type=int, default=7, choices=range(1, 91), metavar="1..90")
    args = parser.parse_args()
    try:
        report = read_report(args.database, datetime.now(UTC) - timedelta(days=args.days))
    except sqlite3.Error:
        parser.exit(2, "Unable to read the Pakko database. Check the path and apply migrations.\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
