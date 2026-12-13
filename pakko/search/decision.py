import re
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING

from pakko.config import ReasoningEffort, Settings
from pakko.model_profiles import EFFORTS, model_profile
from pakko.request import RequestBudget

if TYPE_CHECKING:
    from pakko.tools.control import TaskDecision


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
    high_stakes: bool = False
    document: bool = False
    fresh: bool = False
    explicit_recheck: bool = False
    rigorous: bool = False


NO_WEB = re.compile(
    r"без (?:интернета|сети|веб[- ]поиска|онлайн[- ]поиска)\b|"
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
    r"\b(?:новости|news|ключев\w+ ставк\w+|"
    r"current (?:stable )?(?:price|rate|version|release|status)\w*|"
    r"current (?:[\w-]+ ){0,4}minimum wage|bank rate|"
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
    r"сколько составляет \d+(?:[,.]\d+)?% от \d[\d ,.]*[?]?$|"
    r"проверь,? правильно ли я (?:решил\w*|посчитал\w*)\b)|"
    r"[\d\s+−*/%×÷().,=–-]+[?]?$",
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


def supported_effort(model: str, effort: ReasoningEffort) -> ReasoningEffort | None:
    profile = model_profile(model)
    return effort if profile and effort in profile.efforts else None


QUOTED = re.compile(
    r'```[\s\S]*?(?:```|$)|`[^`]*`|«[^»]*»|“[^”]*”|"[^"]*"|^\s*>.*$'
    r"|(?<!\w)'[^'\n]+'(?!\w)|‘[^’\n]+’",
    re.M,
)
VERIFY_FACTS = re.compile(
    r"\b(?:провер\w+ (?:изложенн\w+ )?(?:факт\w*|актуальност\w*)|"
    r"официальн\w+ статистик\w*|fact[- ]check|verify (?:the )?facts|official statistics|"
    r"verify [^.!?\n]{3,90} (?:against|from|using) (?:the )?"
    r"(?:official sources?|primary sources?|(?-i:[A-Z]{2,8})))\b",
    re.I,
)
MORE_CURRENT = re.compile(r"\b(?:новост\w*|дешевле|текущ\w+|latest|cheaper)\b", re.I)
LOCAL_ACTION = re.compile(
    r"\b(?:найди ошибк\w*|решенн\w+ задач\w*|проверь (?:мо[ию] )?(?:решение|расч[её]т)|"
    r"find (?:the|an) (?:error|bug)|check my (?:math|work)|подведи итоги)\b",
    re.I,
)
RECENT_DAYS = re.compile(
    r"\bпоследн(?:ие|их) (\d{1,4}|два|три|четыре|пять|шесть|семь) (?:дня|дней)\b"
    r"|\b(?:last|past) (\d{1,4}|two|three|four|five|six|seven) days?\b",
    re.I,
)
RECENT_WEEKEND = re.compile(
    r"\b(?:(?:за (?:(прошлые|прошедшие|минувшие|эти) )?|"
    r"(прошлые|прошедшие|минувшие|эти) )выходные|(last|this|the) weekend)\b",
    re.I,
)
RECENT_WEEK = re.compile(r"\b(?:за (?:последнюю )?неделю|(?:past|last) (?:one )?week)\b", re.I)
PUBLIC_SEARCH_PRIVATE = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+\d[ \d().-]{8,}\d)|"
    r"\b(?:\d[ -]?){12,19}\b|\b(?:\d{1,3}\.){3}\d{1,3}\b|"
    r"\b(?:мо(?:й|я|ё|е|ю|его|ему|им|ей|ем|ём|их|ими)|наш\w*|my|our)\s+"
    r"(?:зарплат\w*|адрес\w*|телефон\w*|паспорт\w*|договор\w*|диагноз\w*|"
    r"сотрудник\w*|клиент\w*|документ\w*|файл\w*|медкарт\w*|"
    r"salary|address|phone|passport|contract|diagnosis|employee|client|document|"
    r"appointment|(?:file|case|account|patient|record) (?:number|id))\b|"
    r"\b(?:конфиденциальн\w*|внутренн\w+ документ\w*|личн\w+ заметк\w*|"
    r"private (?:file|document|note)|confidential|internal document)\b|"
    r"\b(?:снилс|инн|telegram handle)\s*[:=]",
    re.I,
)
OTHER_DATE_RANGE = re.compile(
    r"\b(?:сегодня|вчера|на этой неделе|за (?:последн\w+|прошл\w+|\d+)|"
    r"(?:с|до|после|между) \d{1,4}\b|this (?:week|month|year)|(?:past|last) \w+|"
    r"(?:from|since|through|between|before|after) \d{1,4}\b|today|yesterday)\b",
    re.I,
)
DAY_COUNTS = {
    "два": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
}
RECHECK = re.compile(r"\b(?:перепроверь\w*|double[- ]check|recheck)\b", re.I)
DIRECT_WEB = re.compile(
    r"\b(?:use|search|browse) (?:the )?(?:web|internet)\b|"
    r"\b(?:используй(?:те)?|обратись к) (?:веб[- ]поиск\w*|интернет\w*)",
    re.I,
)
LOOKUP = re.compile(
    r"^(?:пожалуйста[, ]+|please )?(?:поищи(?:те)?|look up|search for|"
    r"найди(?:те)? (?:официальн\w+|архив\w*|страниц\w*|сайт\w*))\b",
    re.I,
)
LEGAL_CITATION = re.compile(
    r"\b(?:directive|regulation) (?:EU |\(EU\) )?\d{4}/\d+\b.{0,160}\bcite\b",
    re.I,
)
LOCAL_ONLY = re.compile(r"\b(?:без поиска|no search|work offline|offline[, .])", re.I)

RIGOR = re.compile(
    r"\b(?:пошагов\w*|step[- ]by[- ]step|противореч\w*|conflict\w*|"
    r"ограничени\w*|constraints?|инвариант\w*|invariant\w*)\b",
    re.I,
)


def unquoted_request(text: str) -> str:
    return QUOTED.sub(" ", text).strip()


def private_search_source(text: str) -> bool:
    return bool(PRIVATE.search(text) or PUBLIC_SEARCH_PRIVATE.search(text))


def contains_public_search_span(source: str, phrase: str, *, public_title: bool = False) -> bool:
    # CJK terms may be adjacent to other words without a separator. Keep the
    # word boundary for other scripts and at joins with alphanumeric identifiers.
    cjk = r"\u3040-\u30ff\u31f0-\u31ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U000323af"
    outside_cjk = rf"[^\W{cjk}]"
    left = outside_cjk if re.fullmatch(rf"[{cjk}]", phrase[0]) else r"\w"
    right = outside_cjk if re.fullmatch(rf"[{cjk}]", phrase[-1]) else r"\w"
    content = source if public_title else unquoted_request(source)
    return bool(re.search(rf"(?<!{left}){re.escape(phrase)}(?!{right})", content))


def public_search_date_range(turns: list[tuple[str, date]]) -> tuple[date, date] | None:
    for request, local_date in reversed(turns):
        days_match = RECENT_DAYS.search(request)
        weekend_match = RECENT_WEEKEND.search(request)
        week_match = RECENT_WEEK.search(request)
        if days_match and re.search(
            r"\b(?:не(?: за)?|not)\s+$", request[: days_match.start()], re.I
        ):
            days_match = None
        if weekend_match and re.search(r"\b(?:не|not)\s+$", request[: weekend_match.start()], re.I):
            weekend_match = None
        if week_match and re.search(r"\b(?:не|not)\s+$", request[: week_match.start()], re.I):
            week_match = None
        if sum(match is not None for match in (days_match, weekend_match, week_match)) > 1:
            return None
        if days_match:
            value = (days_match[1] or days_match[2]).lower()
            days = DAY_COUNTS.get(value, int(value) if value.isascii() and value.isdigit() else 0)
            if days > 0:
                return local_date - timedelta(days=days - 1), local_date
        if weekend_match:
            offset = (local_date.weekday() + 1) % 7
            qualifier = next((value.lower() for value in weekend_match.groups() if value), "")
            if offset == 0 and qualifier in {"прошлые", "прошедшие", "минувшие", "last"}:
                offset = 7
            sunday = local_date - timedelta(days=offset)
            return sunday - timedelta(days=1), sunday
        if week_match:
            return local_date - timedelta(days=6), local_date
        if OTHER_DATE_RANGE.search(request):
            # The user replaced the period. Leave other date expressions to the model.
            return None
    return None


def _instruction(text: str) -> str:
    return unquoted_request(text).split(":", 1)[0].strip()


ABOUT_PREVIOUS_REPLY = re.compile(
    r"^(?:что это(?: вообще)?(?:,? (?:блять|блин),?)? (?:значит|означает)|"
    r"(?:а )?почему(?: (?:сейчас )?(?:нужно|требуется) (?:это )?уточнен\w*)?|"
    r"(?:а )?како\w* был[ао]? до этого|what does (?:that|this) mean|"
    r"why did you say (?:that|this)|what was it before)[?.! ]*$",
    re.I,
)


def _classify(
    command: str, topic: str, has_attachments: bool
) -> tuple[TaskType, SearchPolicy, str]:
    local = bool(LOCAL.search(command))
    external = bool(VERIFY_FACTS.search(command) or EXTERNAL.search(command))
    explicit = bool(
        DIRECT_WEB.search(command)
        or VERIFY_FACTS.search(command)
        or (external and (WEB.search(command) or COMPARISON.search(command)))
    )
    transform = bool(TRANSFORM.search(command))
    if explicit and (not transform or VERIFY_FACTS.search(command) or DIRECT_WEB.search(command)):
        return (
            TaskType.DOCUMENT_ANALYSIS if has_attachments else TaskType.FACTUAL,
            SearchPolicy.REQUIRED,
            "explicit_web",
        )
    if transform or ((local or has_attachments) and not external):
        task = TaskType.TRANSFORMATION if transform else TaskType.DOCUMENT_ANALYSIS
        return task, SearchPolicy.DISABLED, "local_scope"
    if HIGH_STAKES.search(command) or CURRENT.search(topic) or MORE_CURRENT.search(topic):
        return TaskType.CURRENT_INFORMATION, SearchPolicy.REQUIRED, "freshness"
    calculation = CALCULATION.match(command)
    if REASONING.search(command) or calculation or LOCAL_ACTION.search(command):
        return TaskType.REASONING, SearchPolicy.DISABLED, "local_reasoning"
    if LOOKUP.search(command) or (not has_attachments and LEGAL_CITATION.search(command)):
        return TaskType.FACTUAL, SearchPolicy.REQUIRED, "explicit_web"
    if RESEARCH.search(command):
        return TaskType.RESEARCH, SearchPolicy.REQUIRED, "research"
    if COMPARISON.search(command):
        return TaskType.COMPARISON, SearchPolicy.AUTO, "comparison"
    if has_attachments:
        return TaskType.DOCUMENT_ANALYSIS, SearchPolicy.AUTO, "document"
    return TaskType.GENERAL, SearchPolicy.AUTO, "ambiguous"


def plan_request(
    settings: Settings,
    text: str,
    *,
    recent_user_text: str | None = None,
    earlier_user_texts: list[str] | None = None,
    reply_context: str | None = None,
    summary: str | None = None,
    has_attachments: bool = False,
    budget: RequestBudget | None = None,
    private_context: bool = False,
    always_search: bool = False,
    require_search: bool = False,
    decision: "TaskDecision | None" = None,
) -> RequestPlan:
    text = text.strip()
    instruction = _instruction(text)
    topic = instruction
    explains_context = False
    if decision is not None:
        # Interpret once. A proposed task never grants permission to use a tool.
        topic = decision.resolved_request
        if decision.mode in {"search", "new_search"}:
            task, search, reason = (
                TaskType.CURRENT_INFORMATION,
                SearchPolicy.REQUIRED,
                "semantic_search",
            )
        else:
            task = (
                TaskType.DOCUMENT_ANALYSIS
                if has_attachments
                else TaskType.REASONING
                if decision.tools
                else TaskType.TRANSFORMATION
                if decision.mode == "reuse"
                else TaskType.GENERAL
            )
            search, reason = SearchPolicy.DISABLED, "semantic_answer"
        explicit_web = False
    else:
        # Single-call, attachment, scheduled or degraded execution. Never use a
        # quoted answer or a summary as permission for a web request.
        task, search, reason = _classify(instruction, topic, has_attachments)
        explicit_web = reason == "explicit_web"
        explains_context = bool(
            not (has_attachments or explicit_web)
            and (recent_user_text or reply_context or summary)
            and ABOUT_PREVIOUS_REPLY.fullmatch(instruction)
        )
        if explains_context:
            task, search, reason = (
                TaskType.TRANSFORMATION,
                SearchPolicy.DISABLED,
                "context_explanation",
            )
    if require_search:
        search, reason = SearchPolicy.REQUIRED, "scheduled_web"
    if (
        always_search
        and decision is None
        and settings.enable_web_search
        and task in {TaskType.GENERAL, TaskType.FACTUAL, TaskType.RESEARCH, TaskType.COMPARISON}
        and (text or reply_context)
    ):
        search, reason = SearchPolicy.REQUIRED, "search_first"
    requested_command = unquoted_request(text)
    prior_requests = [*(earlier_user_texts or []), recent_user_text or ""]
    if (decision is None or decision.mode not in {"new_search", "independent"}) and any(
        NO_WEB.search(unquoted_request(q)) or LOCAL_ONLY.search(unquoted_request(q))
        for q in prior_requests
    ):
        search, reason = SearchPolicy.DISABLED, "inherited_no_web"
    if (
        NO_WEB.search(requested_command)
        or LOCAL_ONLY.search(requested_command)
        or (decision is None and LOCAL.search(instruction) and not explicit_web)
    ):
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

    high_stakes = bool(HIGH_STAKES.search(instruction) or HIGH_STAKES.search(topic))
    rigorous = bool(REASONING.search(instruction) and RIGOR.search(instruction))
    explicit_recheck = bool(RECHECK.search(instruction))
    desired: ReasoningEffort = "low"
    if decision is None and task == TaskType.TRANSFORMATION and search == SearchPolicy.DISABLED:
        desired = "none"
    elif rigorous and (high_stakes or explicit_recheck):
        desired = "high"
    elif (
        rigorous
        or high_stakes
        or (decision is not None and decision.mode == "independent" and not decision.tools)
        or (task == TaskType.DOCUMENT_ANALYSIS and (COMPARISON.search(instruction) or explicit_web))
    ):
        desired = "medium"
    cap = EFFORTS.index(settings.max_reasoning_effort)
    if budget is not None and (
        budget.output_left < min(1_024, settings.max_output_tokens) or budget.remaining() <= 12
    ):
        cap = min(cap, EFFORTS.index("low"))
    effort = supported_effort(settings.openai_model, EFFORTS[min(EFFORTS.index(desired), cap)])
    verify = (
        task in {TaskType.COMPARISON, TaskType.RESEARCH}
        or bool(REASONING.search(text) or HIGH_STAKES.search(text))
        or bool(re.search(r"\b(?:перепроверь\w*|double[- ]check)\b", instruction, re.I))
    )
    return RequestPlan(
        task,
        search,
        effort,
        verify,
        reason,
        search_blocked,
        high_stakes,
        has_attachments,
        not explains_context and bool(CURRENT.search(topic) or MORE_CURRENT.search(topic)),
        explicit_recheck,
        rigorous,
    )


def contains_private_data(values: list[str | None]) -> bool:
    return any(value is not None and PRIVATE.search(value) for value in values)
