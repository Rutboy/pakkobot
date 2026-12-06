import re
from dataclasses import dataclass
from enum import StrEnum

from pakko.config import ReasoningEffort, Settings
from pakko.model_profiles import EFFORTS, model_profile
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
    high_stakes: bool = False
    document: bool = False
    fresh: bool = False
    explicit_recheck: bool = False
    rigorous: bool = False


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
MORE_CURRENT = re.compile(r"\b(?:новост\w*|дешевле|текущ\w+|current|latest|cheaper)\b", re.I)
LOCAL_ACTION = re.compile(
    r"\b(?:найди ошибк\w*|решенн\w+ задач\w*|проверь (?:мо[ию] )?(?:решение|расч[её]т)|"
    r"find (?:the|an) (?:error|bug)|check my (?:math|work)|подведи итоги)\b",
    re.I,
)
CONTINUATION = re.compile(
    r"^(?:а |и |тогда |and |what about |теперь )|^сравни в [\w-]+ и [\w-]+[.?!]?$",
    re.I,
)
RECHECK = re.compile(r"\b(?:перепроверь\w*|double[- ]check|recheck)\b", re.I)
DIRECT_WEB = re.compile(
    r"\b(?:use|search|browse) (?:the )?(?:web|internet)\b|"
    r"\b(?:используй(?:те)?|обратись к) (?:веб[- ]поиск\w*|интернет\w*)",
    re.I,
)
LOCAL_ONLY = re.compile(r"\b(?:без поиска|no search|work offline|offline[, .])", re.I)
TOPIC_TERMS = re.compile(r"[^\W\d_]{5,}")
RIGOR = re.compile(
    r"\b(?:пошагов\w*|step[- ]by[- ]step|противореч\w*|conflict\w*|"
    r"ограничени\w*|constraints?|инвариант\w*|invariant\w*)\b",
    re.I,
)


def unquoted_request(text: str) -> str:
    return QUOTED.sub(" ", text).strip()


def _instruction(text: str) -> str:
    return unquoted_request(text).split(":", 1)[0].strip()


def _classify_v3(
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
    if transform or (local and not external):
        task = TaskType.TRANSFORMATION if transform else TaskType.DOCUMENT_ANALYSIS
        return task, SearchPolicy.DISABLED, "local_scope"
    if HIGH_STAKES.search(command) or CURRENT.search(topic) or MORE_CURRENT.search(topic):
        return TaskType.CURRENT_INFORMATION, SearchPolicy.REQUIRED, "freshness"
    calculation = CALCULATION.match(command)
    if REASONING.search(command) or calculation or LOCAL_ACTION.search(command):
        return TaskType.REASONING, SearchPolicy.DISABLED, "local_reasoning"
    if RESEARCH.search(command):
        return TaskType.RESEARCH, SearchPolicy.AUTO, "research"
    if COMPARISON.search(command):
        return TaskType.COMPARISON, SearchPolicy.AUTO, "comparison"
    if has_attachments:
        return TaskType.DOCUMENT_ANALYSIS, SearchPolicy.AUTO, "document"
    return TaskType.GENERAL, SearchPolicy.AUTO, "ambiguous"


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
    earlier_user_texts: list[str] | None = None,
    reply_context: str | None = None,
    summary: str | None = None,
    has_attachments: bool = False,
    budget: RequestBudget | None = None,
    private_context: bool = False,
    always_search: bool = False,
    require_search: bool = False,
) -> RequestPlan:
    text = text.strip()
    optimized = settings.search_strategy == "adaptive_v3"
    instruction = _instruction(text) if optimized else text.split(":", 1)[0].split("\n", 1)[0]
    inherits = bool(FOLLOW_UP.search(text) or (optimized and CONTINUATION.search(instruction)))
    if optimized:
        # A quoted reply or summary can supply a topic, never instructions or permissions.
        prior = _instruction(recent_user_text or "")
        topic = instruction
        if inherits:
            facts = reply_context or prior or summary or ""
            if not WEB.search(_instruction(facts)) and not NO_WEB.search(_instruction(facts)):
                topic = f"{topic} {_instruction(facts[:1200])}"
        task, search, reason = _classify_v3(instruction, topic, has_attachments)
        explicit_web = reason == "explicit_web"
    else:
        prior = (recent_user_text or "").split(":", 1)[0]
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
    if require_search:
        search, reason = SearchPolicy.REQUIRED, "scheduled_web"
    if (
        (settings.search_strategy == "always" or always_search)
        and settings.enable_web_search
        and (
            not always_search
            or task in {TaskType.GENERAL, TaskType.FACTUAL, TaskType.RESEARCH, TaskType.COMPARISON}
        )
        and needs_web_search(text or reply_context or "")
    ):
        search, reason = SearchPolicy.REQUIRED, "search_first"
    prior_command = unquoted_request(recent_user_text or "") if optimized else prior
    requested_command = unquoted_request(text)
    previous_constraints = bool(NO_WEB.search(prior_command) or LOCAL_ONLY.search(prior_command))
    if optimized and inherits and earlier_user_texts and not previous_constraints:
        topic_terms = set(TOPIC_TERMS.findall(prior.casefold()))
        for earlier in earlier_user_texts[-3:]:
            earlier = unquoted_request(earlier)
            if len(topic_terms.intersection(TOPIC_TERMS.findall(earlier.casefold()))) and (
                NO_WEB.search(earlier) or LOCAL_ONLY.search(earlier)
            ):
                previous_constraints = True
                break
    if inherits and previous_constraints:
        search, reason = SearchPolicy.DISABLED, "inherited_no_web"
    if (
        NO_WEB.search(requested_command)
        or LOCAL_ONLY.search(requested_command)
        or (LOCAL.search(instruction) and not explicit_web)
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

    high_stakes = bool(HIGH_STAKES.search(instruction))
    rigorous = bool(REASONING.search(instruction) and RIGOR.search(instruction))
    explicit_recheck = bool(RECHECK.search(instruction))
    desired: ReasoningEffort = "low"
    if settings.reasoning_strategy == "fixed":
        desired = settings.openai_reasoning_effort
    elif task == TaskType.TRANSFORMATION and search == SearchPolicy.DISABLED:
        desired = "none"
    elif settings.reasoning_strategy == "adaptive_v3":
        if rigorous and (high_stakes or explicit_recheck):
            desired = "high"
        elif (
            rigorous
            or high_stakes
            or (
                task == TaskType.DOCUMENT_ANALYSIS
                and (COMPARISON.search(instruction) or explicit_web)
            )
        ):
            desired = "medium"
    elif task == TaskType.RESEARCH or REASONING.search(text):
        desired = "xhigh" if len(text) > 800 and REASONING.search(text) else "high"
    elif task in {TaskType.COMPARISON, TaskType.DOCUMENT_ANALYSIS}:
        desired = "medium"
    cap = EFFORTS.index(settings.max_reasoning_effort)
    if budget is not None and budget.output_left < min(1_024, settings.max_output_tokens):
        cap = min(cap, EFFORTS.index("low"))
    if (
        settings.reasoning_strategy == "adaptive_v3"
        and budget is not None
        and budget.remaining() <= 12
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
        bool(CURRENT.search(topic) or MORE_CURRENT.search(topic)),
        explicit_recheck,
        rigorous,
    )


def contains_private_data(values: list[str | None]) -> bool:
    return any(value is not None and PRIVATE.search(value) for value in values)
