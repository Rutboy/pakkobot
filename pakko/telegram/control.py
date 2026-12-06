import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from sqlite3 import Error as SQLiteError
from time import monotonic
from typing import Literal
from zoneinfo import ZoneInfoNotFoundError

from aiogram.types import Message

from pakko.control import (
    PENDING_OPERATION_SECONDS,
    ActionResult,
    PreferenceService,
    pending_decision,
)
from pakko.memory.repository import Conversation
from pakko.search.decision import TRANSFORM, unquoted_request
from pakko.telegram.localization import settings_ui, task_ui, ui
from pakko.telegram.personal_memory import private_owner
from pakko.telegram.settings_menu import duration
from pakko.timezones import parse_timezone
from pakko.tools.control import (
    AnswerIntent,
    ControlPlan,
    ConversationIntent,
    MemoryIntent,
    PreferenceIntent,
    SettingsIntent,
)
from pakko.tools.scheduling import TaskIntent, allows_task_operation

_INDIRECT = re.compile(
    r"^(?:перескажи|процитируй|представь|что если|если бы|как сказать|как написать|"
    r"как перевести|проанализируй (?:эту фразу|текст)|"
    r"в (?:документе|файле|статье|цитате) (?:сказано|написано|говорится)|"
    r"quote|imagine|what if|how (?:would|do) (?:you|i) say|analy[sz]e this (?:text|sentence)|"
    r"(?:the |this )?(?:document|article|message) says|example)\b",
    re.I,
)
_READ_ONLY = re.compile(
    r"^(?:како[йяеие]|как (?:мне|можно|включить|установить|изменить)|что ты умеешь|"
    r"умеешь ли ты|можешь ли ты|how (?:do i|can i|to)|what(?:'s| is| are| can)|"
    r"do you support|can you (?:tell|explain)|почему|объясни|что значит|"
    r"не (?:меняй|устанавливай|переключай|удаляй|сбрасывай)|"
    r"(?:don't|do not) (?:change|set|switch|delete|reset))\b",
    re.I,
)
_INFORMATION_QUESTION = re.compile(
    r"^(?:что такое|как (?:работа\w*|устроен\w*|реализова\w*)|зачем|"
    r"how (?:is|are|does)|why|what does|what is (?!my\b|our\b|your\b|the current\b))\b",
    re.I,
)
_NEGATED_WRITE = re.compile(
    r"\b(?:не\s+(?:(?:надо|нужно)\s+)?(?:включа\w*|выключа\w*|отключа\w*|"
    r"разреша\w*|запреща\w*|меня\w*|удаля\w*|очища\w*|сбрасыва\w*)|"
    r"(?:don't|do not)\s+(?:enable|disable|turn (?:on|off)|change|clear|delete|reset))\b",
    re.I,
)
_CLAUSE_BREAK = re.compile(
    r"[,;.!?]|\b(?:но|but)\b|\b(?:и|and)\s+(?=(?:не\s+)?"
    r"(?:включ|выключ|отключ|запрет|разреш|покажи|убери|enable|disable|turn |show|hide))",
    re.I,
)
_PERSONAL_SETTINGS_READ = re.compile(
    r"(?:покажи (?:мои )?личные настройки|show (?:me )?my personal settings)",
    re.I,
)
_CHAT_SETTINGS_READ = re.compile(
    r"(?:покажи (?:мои |текущие )?настройки(?: (?:этого |текущего )?(?:чата|диалога))?|"
    r"show (?:me )?(?:the )?(?:current |chat |conversation )?settings)",
    re.I,
)
_TIMEZONE_READ = re.compile(
    r"(?:какой (?:у меня |сейчас )*(?:часовой пояс)(?: у меня)?|"
    r"what(?: is|'s) my (?:current )?time ?zone)",
    re.I,
)
_MEMORY_WRITE = {
    "memory_mode": r"включ|выключ|отключ|перестань|разрешаю|enable|disable|turn (?:on|off)|stop",
    "memory_save": r"запомни|сохрани|учитывай|remember|save",
    "memory_edit": r"исправ|обнови|замени|отредакт|edit|update|correct|replace",
    "memory_delete": r"забудь|удали|перестань учитывать|forget|delete|remove",
    "memory_clear": r"очист|удал\w* (?:всю|все)|clear|purge|delete all",
    "memory_exclude": r"не запоминай|исключи|do not remember|don't remember|exclude",
}
_SETTING_WRITE = {
    "set_timezone": (
        r"установ|постав|выстав|выбери|измени|поменяй|смени|используй|мой .*пояс|"
        r"давай.{0,20}по (?:местно\w*|московск\w*) врем|"
        r"set|use|make|change|switch"
    ),
    "set_language": (
        r"установ|выбери|измени|поменяй|переключ|пусть будет|set|use|change|switch|select"
    ),
    "set_detail": r"отвечай|давай|хочу|предпочитаю|удобнее получать|keep|give|answer|make|prefer",
    "set_address": r"обраща|общай|без выканья|address|call me",
    "set_search": (
        r"отключ|выключ|включ|верни|используй|запрет|запрещ|разреш|"
        r"(?:теперь|давай).{0,25}без (?:интернет|поиск)|stay offline|"
        r"use|turn|enable|disable|allow|block"
    ),
    "set_ttl_seconds": r"храни|сохраняй|запоминай|установ|keep|use|set|retain",
    "set_private": r"включ|выключ|отключ|не сохраняй|turn|enable|disable|don't keep|do not keep",
    "set_show_progress": r"убери|покажи|включ|выключ|отключ|show|hide|turn|enable|disable",
    "set_streaming": r"убери|покажи|включ|выключ|отключ|show|hide|turn|enable|disable",
    "set_rich": r"убери|покажи|включ|выключ|отключ|show|hide|turn|enable|disable|format",
}
_DISABLE = re.compile(
    r"отключ|выключ|запрет|не используй|убери|без (?:интернет|поиск)|"
    r"disable|turn off|don't use|hide|stay offline",
    re.I,
)
_ENABLE = re.compile(r"(?:^|\W)включ|разреш|покажи|turn on|enable|show", re.I)
_LOCAL_SCOPE = re.compile(
    r"в (?:этом|текущем) (?:чате|диалоге)|(?:in|for) this (?:chat|conversation|thread)", re.I
)
_SINGLE_RESPONSE = re.compile(
    r"\b(?:на этот раз|один раз|(?:для|в) (?:этого|этом|текущего|текущем) "
    r"(?:ответ[ае]|сообщени[ия]|запрос[ае])|for (?:this|the current) (?:answer|reply|request|"
    r"response|question)|just this once|this time only)\b",
    re.I,
)
_TASK_SCOPE = re.compile(
    r"для (?:этого|этой|конкретного) (?:напоминания|задачи|дайджеста)|"
    r"for (?:this|that) (?:reminder|task|digest)",
    re.I,
)
_ANSWER_REFERENCE = re.compile(
    r"(?:предыдущ|прошл|последн)\w*.{0,26}(?:ответ|отч[её]т)|"
    r"\b(?:previous|earlier|last) (?:answer|reply|report)\b",
    re.I,
)
_ANSWER_CACHE = (
    ("sources", re.compile(r"^(?:покажи|пришли|дай|show|send)\b.*(?:источник\w*|sources)\b", re.I)),
    (
        "export",
        re.compile(r"^(?:сохрани|выгрузи|экспортируй|export|save)\b.*(?:markdown|\.md)\b", re.I),
    ),
    ("resend", re.compile(r"^(?:пришли|отправь|send|resend)\b.*(?:файл|file)\b.*", re.I)),
)
_RETRY = {"повтори", "попробуй снова", "повторить", "retry", "try again"}
_SETTING_VALUES = {
    "set_language": {
        "русский": "ru",
        "русском": "ru",
        "russian": "ru",
        "английский": "en",
        "english": "en",
    },
    "set_detail": {
        "подробно": "detailed",
        "кратко": "brief",
        "автоматически": "auto",
        "detailed": "detailed",
        "brief": "brief",
        "auto": "auto",
    },
    "set_search": {
        "авто": "auto",
        "выключить": "off",
        "включить": "always",
        "off": "off",
        "auto": "auto",
        "always": "always",
    },
    "set_address": {
        "на ты": "informal",
        "на вы": "formal",
        "formal": "formal",
        "informal": "informal",
    },
}
_ON_OFF = {"включить": "on", "выключить": "off", "on": "on", "off": "off"}


@dataclass(frozen=True, slots=True)
class PreferencePending:
    user_id: int
    intent: PreferenceIntent | SettingsIntent
    mode: Literal["input", "confirm", "retry"]
    expires: float
    confirmed: bool = False
    generation: str | None = None
    prompt_id: int | None = None
    following: ControlPlan | None = None
    source: str = ""


class PreferenceControls:
    def __init__(self, service: PreferenceService, on_pending: Callable[[int], None]) -> None:
        self.service = service
        self.on_pending = on_pending
        self.pending: dict[int, PreferencePending] = {}

    async def apply(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        intent: PreferenceIntent | SettingsIntent,
        *,
        permitted: bool,
        confirmed: bool = False,
        following: ControlPlan | None = None,
        source: str = "",
        generation: str | None = None,
    ) -> ActionResult:
        sender = message.from_user
        if sender is None or sender.is_bot:
            return ActionResult("forbidden")
        try:
            outcome = await self.service.apply(
                route,
                private_owner(message),
                intent,
                permitted=permitted,
                confirmed=confirmed,
                generation=generation,
            )
        except SQLiteError:
            outcome = ActionResult("temporary_error")
        mode: Literal["input", "confirm", "retry"] | None = None
        if outcome.status == "needs_input":
            mode = "input"
        elif outcome.status == "needs_confirmation":
            mode = "confirm"
        elif outcome.status == "temporary_error":
            mode = "retry"
        state = None
        if mode is not None:
            now = monotonic()
            if generation is None:
                generation = await self.service.repository.pending_generation(route.context_id)
            self.pending = {
                key: value for key, value in self.pending.items() if value.expires > now
            }
            if len(self.pending) >= 1024:
                self.pending.pop(next(iter(self.pending)))
            self.on_pending(route.context_id)
            state = PreferencePending(
                sender.id,
                intent,
                mode,
                now + PENDING_OPERATION_SECONDS,
                confirmed,
                generation=generation,
                following=following,
                source=source,
            )
            self.pending[route.context_id] = state
        if intent.operation == "set_language" and outcome.status == "success" and outcome.fields:
            value = outcome.fields[0][1]
            lang = value if value in {"ru", "en"} and isinstance(value, str) else lang
        sent = await message.answer(render_setting(outcome, intent, lang), parse_mode=None)
        if state and self.pending.get(route.context_id) is state and isinstance(sent, Message):
            self.pending[route.context_id] = replace(state, prompt_id=sent.message_id)
        return outcome

    async def continue_text(
        self,
        message: Message,
        route: Conversation,
        lang: str,
        text: str,
        *,
        permitted: bool,
    ) -> PreferencePending | None:
        state = self.pending.get(route.context_id)
        if not state or not message.from_user or state.user_id != message.from_user.id:
            return None
        if state.expires <= monotonic() or not await self.service.repository.pending_is_current(
            route,
            state.generation,
        ):
            if self.pending.get(route.context_id) is state:
                self.pending.pop(route.context_id, None)
            return None
        if self.pending.get(route.context_id) is not state:
            return None
        key = text.casefold().strip().rstrip(".!")
        decision = pending_decision(text)
        if decision == "cancel":
            self.pending.pop(route.context_id, None)
            await message.answer(task_ui(lang, "draft_discarded"), parse_mode=None)
            return replace(state, following=None)
        confirmed = state.confirmed
        intent = state.intent
        if state.mode == "input" and isinstance(intent, PreferenceIntent):
            value = self._input_value(intent, key, text)
            if value is None:
                return None
            intent = intent.model_copy(update={"value": value})
        elif state.mode == "confirm" and decision == "confirm":
            if message.reply_to_message and message.reply_to_message.message_id != state.prompt_id:
                await message.answer(task_ui(lang, "expired_action"), parse_mode=None)
                return replace(state, following=None)
            confirmed = True
        elif state.mode != "retry" or key not in _RETRY:
            return None
        self.pending.pop(route.context_id, None)
        outcome = await self.apply(
            message,
            route,
            lang,
            intent,
            permitted=permitted,
            confirmed=confirmed,
            following=state.following,
            source=state.source,
            generation=state.generation,
        )
        return state if outcome.status == "success" else replace(state, following=None)

    @staticmethod
    def _input_value(intent: PreferenceIntent, key: str, raw: str) -> str | None:
        if intent.operation == "set_timezone":
            try:
                return parse_timezone(raw)
            except (ValueError, ZoneInfoNotFoundError):
                return None
        if intent.operation == "set_ttl_seconds":
            duration_match = re.fullmatch(
                r"(?:на |for )?(\d{1,6})\s*(минут\w*|час\w*|minutes?|hours?)", key
            )
            if duration_match:
                count, unit = duration_match.groups()
                return str(int(count) * (3600 if unit.startswith(("час", "hour")) else 60))
            return "86400" if key in {"сутки", "день", "a day", "one day"} else None
        return _SETTING_VALUES.get(intent.operation, _ON_OFF).get(key)


def direct_instruction(text: str) -> str:
    if text.lstrip().startswith(('"', "«", "“", "'", "‘", ">", "`")):
        return ""
    instruction = unquoted_request(text)
    if _INDIRECT.match(instruction) or (
        TRANSFORM.match(instruction)
        and not (
            re.match(r"^(?:сократи|суммаризируй|summari[sz]e)\b", instruction, re.I)
            and _ANSWER_REFERENCE.search(instruction)
        )
    ):
        return ""
    return instruction


def direct_settings_read(text: str) -> SettingsIntent | None:
    text = text.rstrip("?.!").strip()
    if _TIMEZONE_READ.fullmatch(text):
        return SettingsIntent(operation="get_settings", scope="conversation", preference="timezone")
    if _PERSONAL_SETTINGS_READ.fullmatch(text):
        return SettingsIntent(operation="get_settings", scope="user", preference="all")
    if _CHAT_SETTINGS_READ.fullmatch(text):
        return SettingsIntent(operation="get_settings", scope="conversation", preference="all")
    return None


def informational_request(text: str) -> bool:
    return bool(_INFORMATION_QUESTION.match(text))


def obvious_control_request(text: str) -> bool:
    if _READ_ONLY.match(text):
        return False
    return bool(
        re.match(
            r"^(?:поставь|установи|выставь|измени|поменяй|отключи|включи|убери|сбрось|очисти|"
            r"приостанови|возобнови|покажи (?:мои|настройки)|отвечай|запомни|забудь|"
            r"set|update|change|enable|disable|reset|clear|turn (?:on|off)|show (?:my|settings))\b",
            text,
            re.I,
        )
    )


def cached_answer_intent(text: str) -> AnswerIntent | None:
    if re.search(
        r"[,;]\s*(?:и|and)\b|\b(?:и|and)\s+(?:покажи|сохрани|объясни|tell|show|explain)\b",
        text,
        re.I,
    ):
        return None
    for action, pattern in _ANSWER_CACHE:
        if not pattern.search(text):
            continue
        if action in {"sources", "export"} and not (
            _ANSWER_REFERENCE.search(text)
            or re.search(r"\b(?:этот ответ|отч[её]т|report)\b", text, re.I)
        ):
            continue
        if action == "resend" and not re.search(
            r"повторно|ещ[её] раз|снова|resend|again", text, re.I
        ):
            continue
        return AnswerIntent.model_validate({"operation": action, "query": ""})
    return None


def allows_intent(
    text: str,
    action: PreferenceIntent
    | SettingsIntent
    | ConversationIntent
    | MemoryIntent
    | AnswerIntent
    | TaskIntent,
) -> bool:
    if isinstance(action, AnswerIntent):
        return action.operation != "research" or bool(
            re.search(
                r"исследуй|исследован\w*|deep research|research (?:this|further|in depth)",
                text,
                re.I,
            )
        )
    if isinstance(action, SettingsIntent) and action.operation == "get_settings":
        return True
    if isinstance(action, ConversationIntent) and action.operation in {
        "conversation_status",
        "partial_clear",
    }:
        return True
    if isinstance(action, MemoryIntent) and action.operation in {
        "memory_status",
        "memory_list",
        "memory_export",
    }:
        return True
    if isinstance(action, TaskIntent) and action.operation in {"none", "list_reminders"}:
        return True
    if _READ_ONLY.match(text):
        return False
    if isinstance(action, TaskIntent):
        return allows_task_operation(text, action.operation)
    if (
        isinstance(action, ConversationIntent)
        and action.operation == "clear_context"
        and re.search(
            r"часть|только последн\w*|only the last|part of|last (?:few|\d+) messages",
            text,
            re.I,
        )
    ):
        return False
    if isinstance(action, PreferenceIntent):
        if action.operation in {"set_search", "set_detail"} and _SINGLE_RESPONSE.search(text):
            return False
        if (
            action.operation == "set_timezone"
            and _TASK_SCOPE.search(text)
            and not re.search(
                r"(?:мой|мо[её]|личный|основной).{0,30}часов\w* пояс|my (?:default )?time ?zone",
                text,
                re.I,
            )
        ):
            return False
        if action.scope == "user" and _LOCAL_SCOPE.search(text):
            return False
        if not re.search(_SETTING_WRITE[action.operation], text, re.I):
            return False
    if isinstance(action, MemoryIntent):
        evidence = _MEMORY_WRITE.get(action.operation)
        if not evidence or not re.search(evidence, text, re.I):
            return False
    patterns = {
        "set_timezone": r"часов\w* пояс|местно\w* врем|московск\w* врем|time ?zone|local time",
        "set_language": r"язык|интерфейс|русск|английск|language|english|russian",
        "set_address": r"обраща|общай|без выканья|на (?:ты|вы)\b|formal|address me",
        "set_detail": (
            r"отвечай|ответы|кратк|подробн|детализац|answers|replies|detail|brief|concise"
        ),
        "set_search": r"поиск|интернет|search|web|internet|offline",
        "set_ttl_seconds": r"контекст|истори|срок|context|retention|history",
        "set_private": r"приват|сохраняй|private|history",
        "set_show_progress": r"статус|ход выполнени|progress|status",
        "set_streaming": r"предварительн|черновик|preview|stream",
        "set_rich": r"форматирован|оформлени|таблиц|формул|formatting|rich|tables|formulas",
        "reset_settings": r"сброс|верни|переопределени|по умолчанию|reset|restore|default",
        "new_conversation": (
            r"нов\w* (?:диалог|разговор)|начн[её]м заново|(?:new|fresh) (?:chat|conversation)"
        ),
        "clear_context": (
            r"(?:сброс|очист|удал|забуд).*(?:диалог|контекст|разговор)|(?:clear|reset) .*context"
        ),
    }
    domain = patterns.get(action.operation)
    if domain is None and isinstance(action, MemoryIntent):
        domain = r"памят|запом|сохран|забуд|запис|remember|memory|record|forget"
    if domain is None:
        return False
    clauses = [clause for clause in _CLAUSE_BREAK.split(text) if re.search(domain, clause, re.I)]
    if not clauses or any(_NEGATED_WRITE.search(clause) for clause in clauses):
        return False
    if isinstance(action, PreferenceIntent) and action.operation in {
        "set_search",
        "set_show_progress",
        "set_streaming",
        "set_rich",
        "set_private",
    }:
        toggles = [
            clause
            for clause in clauses
            if re.search(_SETTING_WRITE[action.operation], clause, re.I)
        ]
        if not toggles:
            return False
        if action.value not in {"", "off"} and all(
            _DISABLE.search(clause) and not _ENABLE.search(clause) for clause in toggles
        ):
            return False
        if action.value == "off" and all(
            _ENABLE.search(clause) and not _DISABLE.search(clause) for clause in toggles
        ):
            return False
    return True


def render_setting(
    result: ActionResult, intent: PreferenceIntent | SettingsIntent, lang: str
) -> str:
    if result.status == "forbidden":
        return settings_ui(lang, "personal_only" if intent.scope == "user" else "admin")
    if result.status == "disabled":
        return settings_ui(lang, "unavailable")
    if result.status == "conflict":
        return task_ui(lang, "expired_action")
    if result.status == "needs_confirmation":
        if intent.scope == "user":
            return ui(lang, "Сбросить все личные настройки?", "Reset all personal settings?")
        return ui(
            lang,
            "Сбросить все настройки текущего диалога?",
            "Reset all settings for this conversation?",
        )
    if result.status == "temporary_error":
        return ui(
            lang,
            "Не удалось сохранить настройку. Напишите «Повтори».",
            "The setting could not be saved. Say “Retry.”",
        )
    if result.status == "needs_input":
        if result.fields[0][0] == "timezone":
            return task_ui(lang, "timezone_prompt")
        return ui(lang, "Какое значение установить?", "What value should I set?")
    if result.status != "success":
        return ui(lang, "Эта настройка недоступна.", "This setting is unavailable.")
    heading = (
        ui(lang, "Личные настройки", "Personal settings")
        if intent.scope == "user"
        else ui(lang, "Текущий диалог", "Current conversation")
    )
    setting_labels = {
        "language": "language",
        "detail": "answers",
        "search": "search",
        "ttl_seconds": "context",
        "show_progress": "progress",
        "streaming": "preview",
        "rich": "rich",
        "address": "address",
    }
    rows = []
    for field, raw in result.fields:
        labels = {
            "timezone": task_ui(lang, "timezone"),
            "address": ui(lang, "Форма обращения", "Form of address"),
        }
        label = labels.get(field) or settings_ui(lang, setting_labels[field])
        if field == "ttl_seconds" and isinstance(raw, int):
            value = duration(raw, lang)
        elif isinstance(raw, int):
            value = settings_ui(lang, "on" if raw else "off")
        elif raw in {"auto", "brief", "detailed", "always", "off"}:
            value = settings_ui(lang, "autoselect" if raw == "auto" else raw)
        elif raw in {"formal", "informal"}:
            value = (
                ui(lang, "На вы", "Formal") if raw == "formal" else ui(lang, "На ты", "Informal")
            )
        else:
            value = raw or task_ui(lang, "no_timezone")
        rows.append(f"{label} — {value}")
    if isinstance(intent, PreferenceIntent) or intent.operation == "reset_settings":
        rows.append(settings_ui(lang, "saved"))
    return "\n".join((heading, *rows))
