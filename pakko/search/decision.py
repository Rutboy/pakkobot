import re
from dataclasses import dataclass
from enum import StrEnum

from pakko.config import ReasoningEffort, Settings
from pakko.request import RequestBudget


class SearchPolicy(StrEnum):
    DISABLED = "disabled"
    AUTO = "auto"
    REQUIRED = "required"


class TaskType(StrEnum):
    GENERAL = "general"
    TRANSFORMATION = "transformation"
    FACTUAL = "factual"
    CURRENT_INFORMATION = "current_information"
    COMPARISON = "comparison"
    RESEARCH = "research"
    DOCUMENT_ANALYSIS = "document_analysis"
    REASONING = "reasoning"


@dataclass(frozen=True, slots=True)
class RequestPlan:
    task_type: TaskType
    search_policy: SearchPolicy
    reasoning_effort: ReasoningEffort | None
    verification_required: bool
    decision_reason: str
    search_blocked: bool = False


def needs_web_search(text: str) -> bool:
    """Compatibility predicate for the original search-first strategy."""
    return bool(text.strip())


NO_WEB = re.compile(
    r"без (?:интернета|веб[- ]поиска|онлайн[- ]поиска)|"
    r"не (?:используй(?:те)? (?:интернет|веб[- ]поиск|поиск в сети)|"
    r"ищи(?:те)? в (?:интернете|сети)|пользуйся (?:интернетом|сетью))|"
    r"(?:without (?:using )?(?:the )?|no |don['’]t (?:use|search) (?:the )?)"
    r"(?:internet|web(?: search)?|browsing)|(?:do not|don['’]t) browse|"
    r"only (?:use )?the (?:provided|attached) (?:text|file)",
    re.I,
)
WEB = re.compile(
    r"^(?:пожалуйста[, ]+)?(?:поищи|найди|проверь|перепроверь|сверь|найдите|проверьте)\b|"
    r"^(?:please )?(?:search|look up|fact[- ]check|verify|check the latest)\b|"
    r"(?:используй(?:те)?|обратись к) (?:веб[- ]поиск\w*|интернет\w*)|"
    r"\b(?:use|search) (?:the )?(?:web|internet)\b",
    re.I,
)
TRANSFORM = re.compile(
    r"^(?:переведи|отредактируй|исправь (?:ошибки|предложение|грамматику)|"
    r"перефразируй|суммаризируй|сократи|напиши (?:стих|двустишие|рассказ|сказку)|"
    r"translate|proofread|rewrite|summari[sz]e)\b",
    re.I,
)
EXTERNAL = re.compile(
    r"\b(?:в (?:интернете|сети)|на (?:сайте|веб-сайте)|"
    r"по (?:внешним|официальным|открытым) источник\w+|"
    r"интернет[- ]источник\w*|web search|online|external sources|official sources)\b",
    re.I,
)
LOCAL = re.compile(
    r"\b(?:в (?:приложенном )?(?:файле|документе|вложении)|"
    r"(?:из|по) (?:приложенн\w+ )?(?:файл\w*|документ\w*|вложени\w+)|"
    r"(?:in|from|using) (?:only )?the (?:attached|provided) (?:file|document|text))\b",
    re.I,
)
CURRENT = re.compile(
    r"\b(?:новости|news|ключев\w+ ставк\w+|current (?:price|rate)|bank rate|"
    r"действующ\w+ (?:закон\w*|правил\w*|норм\w*)|"
    r"последн\w+ стабильн\w+ верси\w+|сколько\s+.{0,70}\bстоит|"
    r"цен[аыуе]\b.{0,35}\b(?:сейчас|сегодня)|поч[её]м|"
    r"(?:актуальн\w+|последн\w+) (?:верси\w+|релиз\w*|данны\w+)|"
    r"(?:today|latest|currently|сейчас|сегодня|текущ\w+))\b",
    re.I,
)
RESEARCH = re.compile(r"\b(?:исследовани\w+|исследуй|research|литературный обзор)\b", re.I)
COMPARISON = re.compile(r"\b(?:сравни\w*|сопоставь|compare|comparison)\b", re.I)
REASONING = re.compile(
    r"\b(?:докажи|доказательство|многошагов\w+|логическ\w+ задач\w+|prove|derive)\b", re.I
)
CALCULATION = re.compile(
    r"^(?:посчитай\b|вычисли\b|реши\b|calculate\b|compute\b|"
    r"(?:найди|определи) (?:производн\w+|интеграл\w*|корни)\b|"
    r"проверь,? правильно ли я (?:решил\w*|посчитал\w*)\b)|"
    r"[\d\s+−*/%×÷().,=–-]+[?]?$",
    re.I,
)
FOLLOW_UP = re.compile(
    r"^(?:а (?:теперь|для|в)\b|and (?:for|in)\b|what about\b|"
    r"(?:а|и|and|когда|где|почему|how|where|when)\b"
    r".{0,55}\b(?:это|он|она|они|его|её|их|там|it|that|they)\b)",
    re.I,
)
HIGH_STAKES = re.compile(
    r"\b(?:дозировк\w+|диагноз\w*|клиническ\w+ рекомендац\w+|"
    r"судебн\w+ срок\w*|налогов\w+ обязательств\w+|dosage|diagnosis|legal deadline)\b",
    re.I,
)
PRIVATE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\b(?:password|пароль|api[_ -]?key|токен доступа)\s*[:=]\s*\S+|"
    r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}",
    re.I,
)
EFFORTS: tuple[ReasoningEffort, ...] = ("none", "low", "medium", "high", "xhigh")


def supported_effort(model: str, effort: ReasoningEffort) -> ReasoningEffort | None:
    if re.fullmatch(r"gpt-(?:6-luna|5\.4)(?:-\d{4}-\d{2}-\d{2})?", model):
        return effort
    return None


def _classify(text: str, topic: str, has_attachments: bool) -> tuple[TaskType, SearchPolicy, str]:
    if TRANSFORM.search(text):
        return TaskType.TRANSFORMATION, SearchPolicy.DISABLED, "transformation"
    if has_attachments and not EXTERNAL.search(text):
        return TaskType.DOCUMENT_ANALYSIS, SearchPolicy.DISABLED, "attachment"
    if RESEARCH.search(text):
        return TaskType.RESEARCH, SearchPolicy.REQUIRED, "research"
    if COMPARISON.search(text):
        search = (
            SearchPolicy.REQUIRED
            if CURRENT.search(topic) or EXTERNAL.search(text)
            else (SearchPolicy.AUTO)
        )
        return TaskType.COMPARISON, search, "comparison"
    if HIGH_STAKES.search(text):
        return TaskType.FACTUAL, SearchPolicy.REQUIRED, "high_stakes"
    if CURRENT.search(topic):
        return TaskType.CURRENT_INFORMATION, SearchPolicy.REQUIRED, "freshness"
    if REASONING.search(text):
        return TaskType.REASONING, SearchPolicy.DISABLED, "multi_step"
    if CALCULATION.search(text):
        return TaskType.REASONING, SearchPolicy.DISABLED, "calculation"
    if re.match(r"^(?:кто|что|какой|какая|which|who|what)\b", text, re.I):
        return TaskType.FACTUAL, SearchPolicy.AUTO, "factual"
    return TaskType.GENERAL, SearchPolicy.AUTO, "default"


def plan_request(
    settings: Settings,
    text: str,
    *,
    recent_user_text: str | None = None,
    reply_context: str | None = None,
    has_attachments: bool = False,
    budget: RequestBudget | None = None,
    private_context: bool = False,
) -> RequestPlan:
    text = text.strip()
    instruction = text.split(":", 1)[0].split("\n", 1)[0]
    inherits = bool(FOLLOW_UP.search(text))
    topic = f"{text} {reply_context or recent_user_text or ''}" if inherits else text
    task, search, reason = _classify(text, topic, has_attachments)
    explicit_web = bool(
        WEB.search(instruction)
        and (
            EXTERNAL.search(instruction)
            or (
                not has_attachments
                and not LOCAL.search(instruction)
                and not CALCULATION.search(text)
            )
        )
    )
    if explicit_web:
        search, reason = SearchPolicy.REQUIRED, "explicit_web"
    if (
        settings.search_strategy == "always"
        and settings.enable_web_search
        and needs_web_search(text or reply_context or "")
    ):
        search, reason = SearchPolicy.REQUIRED, "search_first"
    if inherits and NO_WEB.search((recent_user_text or "").split(":", 1)[0]) and not explicit_web:
        search, reason = SearchPolicy.DISABLED, "inherited_no_web"
    if NO_WEB.search(instruction) or (LOCAL.search(instruction) and not explicit_web):
        search, reason = SearchPolicy.DISABLED, "explicit_no_web"
    restricted = (
        not settings.enable_web_search
        or private_context
        or contains_private_data([text, recent_user_text, reply_context])
    )
    search_blocked = bool(restricted and search == SearchPolicy.REQUIRED)
    if restricted:
        search, reason = (
            SearchPolicy.DISABLED,
            "globally_disabled" if (not settings.enable_web_search) else "private_data",
        )
    elif budget is not None and budget.tools_left <= 0 and search == SearchPolicy.AUTO:
        search, reason = SearchPolicy.DISABLED, "tool_budget"

    desired: ReasoningEffort = "low"
    if settings.reasoning_strategy == "fixed":
        desired = settings.openai_reasoning_effort
    elif task == TaskType.TRANSFORMATION and search == SearchPolicy.DISABLED:
        desired = "none"
    elif task == TaskType.RESEARCH or REASONING.search(text):
        desired = "xhigh" if len(text) > 800 and REASONING.search(text) else "high"
    elif task in {TaskType.COMPARISON, TaskType.DOCUMENT_ANALYSIS}:
        desired = "medium"
    cap = EFFORTS.index(settings.max_reasoning_effort)
    if budget is not None and budget.output_left < min(1_024, settings.max_output_tokens):
        cap = min(cap, EFFORTS.index("low"))
    effort = supported_effort(settings.openai_model, EFFORTS[min(EFFORTS.index(desired), cap)])
    verify = (
        task in {TaskType.COMPARISON, TaskType.RESEARCH}
        or bool(REASONING.search(text) or HIGH_STAKES.search(text))
        or bool(re.search(r"\b(?:перепроверь\w*|double[- ]check)\b", instruction, re.I))
    )
    return RequestPlan(task, search, effort, verify, reason, search_blocked)


def contains_private_data(values: list[str | None]) -> bool:
    return any(value is not None and PRIVATE.search(value) for value in values)
