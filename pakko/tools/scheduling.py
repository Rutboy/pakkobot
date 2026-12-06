import re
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
TASK_CANDIDATE = re.compile(
    r"напом(?:н|ин)|не дай.{0,30}забыть|запланир|отслежива|монитор|"
    r"(?:присыла|прислать|присылай|отправля|сообщ|проверя|собира|формиру).{0,180}"
    r"(?:кажд|регуляр|по утрам|ежеднев|еженедел|ежемесяч|когда|как только)|"
    r"(?:кажд|ежеднев|еженедел|ежемесяч|по утрам).{0,180}"
    r"(?:присыл|отправ|сообщ|проверя|собира|формиру|дайджест)|"
    r"(?:получат|сводк|рассыл).{0,140}(?:по будням|по выходным|утрен|кажд|регуляр)|"
    r"(?:по будням|по выходным|утренн).{0,140}(?:получат|сводк|рассыл|дайджест)|"
    r"(?:задач|дайджест).{0,50}(?:мо[ииё]|у меня|расписани)|"
    r"(?:мо[ииё]|у меня|расписани|отмени|перенеси|приостанов|возобнов|удали|отключи|"
    r"больше не присылай).{0,50}(?:задач|дайджест|новост)|"
    r"\b(?:remind\w*|schedule\w*|monitor\w*|track\w*)\b|"
    r"\b(?:don't let me forget|do not let me forget)\b|"
    r"\b(?:send|deliver|check|notify|tell|let me know|give me)\b.{0,180}"
    r"\b(?:every|daily|weekly|monthly|when|as soon as)\b|"
    r"\b(?:every|daily|weekly|monthly)\b.{0,180}\b(?:send|deliver|check|digest|update)\b|"
    r"\b(?:my|list|cancel|reschedule|pause|resume|delete|stop sending)\b.{0,60}"
    r"\b(?:tasks?|digest|news)\b",
    re.I | re.S,
)

_TASK_WORDS = {
    "create_reminder": (
        r"напом(?:ни|инай|нить)\b|не дай.{0,25}забыть|запланир\w*|"
        r"присылай|отправляй|проверяй|отслеживай|мониторь|сообщай|проверяй|"
        r"\b(?:remind|schedule|monitor|track|send|deliver|notify|check)\b|"
        r"\bdon't let me forget\b"
    ),
    "update_reminder": r"перенес|сдвин|передвинь|измени|поменяй|reschedule|move|update|change",
    "cancel_reminder": r"отмени|удали|выключи|больше не присылай|cancel|delete|stop sending",
    "pause_reminder": r"приостанов|паузу|заморозь|\b(?:pause|suspend)\b",
    "resume_reminder": r"возобнов|сними с паузы|\bresume\b",
}
_TASK_PREFIX = re.compile(
    r"^(?:как (?:мне|можно|бы)|почему|объясни|что (?:значит|будет)|"
    r"умеешь ли ты|можешь ли ты|how (?:do i|can i|to)|what (?:is|are|can)|"
    r"can you (?:tell|explain)|don't (?!let me forget)|do not (?!let me forget)|"
    r"не (?:меняй|отменяй|создавай|удаляй|присылай|приостанавливай))\b",
    re.I,
)


def allows_task_operation(text: str, operation: str) -> bool:
    if operation in {"none", "list_reminders"}:
        return True
    pattern = _TASK_WORDS.get(operation)
    return bool(
        pattern
        and not _TASK_PREFIX.match(text)
        and TASK_CANDIDATE.search(text)
        and re.search(pattern, text, re.I)
    )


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
        "Preserve the user's deliverable and requested response format in content, as a request "
        "for a single scheduled run without the frequency. Use web_required=true for current "
        "information such as news, weather, prices, or releases, or when requested. "
        "For monitor, put the explicit trigger "
        "in condition. A monitor always needs a check schedule. Never invent a schedule, time, "
        "timezone, target, content or trigger. Put a short title in the user's language. "
        "For updates/cancellations copy the human-readable target, never an internal ID. "
        "Only for a single task being edited via the UI may target be empty. "
        "date is YYYY-MM-DD or today, tomorrow, MM-DD (year omitted). "
        "Use time HH:MM and Monday=0 through Sunday=6; use weekday for weekly schedules. "
        "Daily/weekly runs with no explicit start date use date=''. "
        "Use weekdays for Monday–Friday. "
        "Use interval and interval_minutes for 'every N hours'. An interval with no start time "
        "can begin after the first interval. "
        "Relative delays use "
        "relative_minutes. Mark time as missing if AM/PM is unclear or no time was supplied. "
        "Use rule=keep when an update changes date or time without changing frequency. "
        "Use rule=once for an explicitly one-time schedule. Use date or weekday for timed pauses. "
        "Use the explicit timezone or city from this message, or ''. Use empty strings and "
        "null for unused fields, reminder and once as placeholders when irrelevant."
    )
