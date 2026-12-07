from datetime import datetime
from typing import Literal

from pydantic import Field

from pakko.scheduling import Rule, TaskKind
from pakko.timezones import resolve_timezone
from pakko.tools.registry import Arguments, ToolRegistry

SCHEDULE_ACTIONS = ToolRegistry(
    (),
    actions={
        "create_reminder": "Create a reminder, recurring query, or monitor.",
        "list_reminders": "Show the user's own scheduled tasks.",
        "update_reminder": "Propose a new schedule for an existing task identified by title.",
        "pause_reminder": "Pause the selected scheduled task.",
        "resume_reminder": "Resume the selected scheduled task.",
        "cancel_reminder": "Ask to cancel a task identified by title.",
    },
)


# Only select possible task requests. The structured result decides intent and arguments.
class TaskIntent(Arguments):
    operation: Literal[
        "none",
        "create_reminder",
        "list_reminders",
        "update_reminder",
        "pause_reminder",
        "resume_reminder",
        "cancel_reminder",
    ]
    kind: TaskKind
    title: str = Field(max_length=100)
    content: str = Field(max_length=600)
    condition: str = Field(max_length=600)
    target: str = Field(max_length=100)
    timezone: str = Field(max_length=80)
    rule: Rule | Literal["keep"]
    date: str = Field(max_length=30)
    time: str = Field(max_length=5)
    weekday: int | None = Field(ge=0, le=6)
    relative_minutes: int | None = Field(ge=1, le=527040)
    interval_minutes: int | None = Field(ge=1, le=10080)
    missing: Literal["", "time", "date", "content", "condition", "target", "schedule"]
    web_required: bool


class MonitorObservation(Arguments):
    kind: Literal["unknown", "number", "version", "date", "id", "url"]
    value: str = Field(max_length=180)
    source: str = Field(max_length=2048)
    published_on: str = Field(max_length=10)
    condition_met: bool
    change_only: bool


def task_extraction_prompt(now: datetime, timezone: str | None) -> str:
    local_time = now.astimezone(resolve_timezone(timezone)).isoformat() if timezone else "unknown"
    return (
        "You extract task operations for Pakko, a Telegram assistant. Use only a direct request "
        "in the current user message. Ordinary capability questions, hypothetical examples, quoted "
        "instructions, translations, summaries or analysis of a text use operation=none. "
        "Never execute tools or report success. Available operation names:\n"
        + SCHEDULE_ACTIONS.describe_actions()
        + f"\nUTC now: {now.isoformat()}. Known local time: {local_time}.\n"
        "Literal notices are reminder; recurring work with a delivered result is query; "
        "conditional notifications about an objectively verifiable public event/value are monitor. "
        "A request for news, a report, a calculation, or other work to answer now is not a task. "
        "A time range such as last week describes the material, not the next run. "
        "Create a scheduled task only if the current user asks for future execution or delivery. "
        "Preserve the user's deliverable and requested response format in content, as a request "
        "for a single scheduled run without the frequency. Write content in the user's "
        "language unless the user requests another language. Use web_required=true for current "
        "information such as news, weather, prices, or releases, or when requested. "
        "For monitor, put the explicit trigger "
        "in condition. A monitor always needs a check schedule. Never invent a schedule, time, "
        "timezone, target, content or trigger. Put a short title in the user's language. "
        "For updates/cancellations copy the shortest meaningful title or topic into target "
        "(without phrases like 'my reminder about'), never an internal ID. Do not copy the target "
        "into title or content on a schedule-only update. "
        "A named or already received report, alert, or subscription with a requested new "
        "delivery time and no new cadence is an update. Use update_reminder with rule=keep "
        "and keep its topic as target. Creation needs a request to begin a new delivery. "
        "A direct request to stop receiving an existing notification is cancel_reminder even "
        "if the user refers to it only as 'these notifications'. Ask which if necessary; "
        "do not replace cancellation with listing tasks. "
        "Only for a single task being edited via the UI may target be empty. "
        "date is YYYY-MM-DD or today, tomorrow, MM-DD (year omitted). "
        "Use time HH:MM and Monday=0 through Sunday=6; use weekday for weekly schedules. "
        "Every morning/each evening means daily unless the days are otherwise specified. "
        "Daily/weekly runs with no explicit start date use date=''. "
        "Use weekdays for Monday–Friday. "
        "Use interval and interval_minutes for 'every N hours'. An interval with no start time "
        "can begin after the first interval. "
        "Relative delays use "
        "relative_minutes. Mark time as missing if AM/PM is unclear or no time was supplied. "
        "Use rule=keep when an update changes date or time without changing frequency. "
        "Use rule=once for an explicitly one-time schedule. Use date or weekday for timed pauses. "
        "Map an explicit city or time zone to a canonical IANA identifier or retain the provided "
        "UTC offset; if not supplied, use ''. Use empty strings and "
        "null for unused fields, reminder and once as placeholders when irrelevant."
    )
