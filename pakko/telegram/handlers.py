import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from sqlite3 import Error as SQLiteError
from time import monotonic
from typing import Any, cast
from uuid import uuid4

from aiogram import Bot, Router
from aiogram.enums import ChatMemberStatus
from aiogram.exceptions import (
    TelegramAPIError,
)
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    MessageEntity,
    MessageGenerationStopped,
    MessageOriginChannel,
    ReplyParameters,
    TelegramObject,
    User,
)
from openai import APIConnectionError, APIError, APIStatusError
from pydantic import ValidationError

from pakko.analytics import ProductEvent
from pakko.assistant import AssistantService
from pakko.assistant.service import PreparedAnswer
from pakko.capabilities import CAPABILITY_LABELS, visible_capabilities
from pakko.config import Settings
from pakko.control import PendingOperationManager, PendingState, PreferenceService, pending_decision
from pakko.files import validated_artifact
from pakko.llm.client import (
    QUOTA_ERROR_CODES,
    LLMInputAttachment,
    ModelResponseError,
    WebSearchUnavailable,
)
from pakko.memory.context import WorkingContext
from pakko.memory.long_term import LongTermMemory
from pakko.memory.repository import (
    Conversation,
    DeliveryReceipt,
    LinkedAnswer,
    SQLiteMemoryRepository,
)
from pakko.request import (
    BusyError,
    RateLimitError,
    RequestBudget,
    RequestLimitError,
    RequestSlots,
    SpendLimitError,
    Stage,
    request_id,
)
from pakko.research import RESEARCH_INTENT
from pakko.scheduling import ReminderService, TaskError
from pakko.search.decision import ABOUT_PREVIOUS_REPLY, contains_private_data, unquoted_request
from pakko.telegram.actions import FOLLOW_UP, register_actions, send_sources
from pakko.telegram.albums import Albums
from pakko.telegram.attachments import (
    AttachmentTooLarge,
    _collect_input_attachments,
    _download_file_bytes,
)
from pakko.telegram.commands import register_commands, start_conversation
from pakko.telegram.control import (
    PreferenceControls,
    PreferencePending,
    cached_answer_intent,
    direct_instruction,
    direct_settings_read,
    grounded_control_request,
    operation_refusal,
    original_answer_request,
    supports_control_request,
)
from pakko.telegram.delivery import (
    _deliver,
    _notify,
    control_delivery,
    control_reply,
    send_artifact,
)
from pakko.telegram.guest import register_guest
from pakko.telegram.localization import profile_language, task_ui, ui
from pakko.telegram.personal_memory import (
    MemoryControls,
    MemoryPending,
    private_owner,
    register_personal_memory,
)
from pakko.telegram.settings_menu import register_settings
from pakko.telegram.status import ActiveRequests, RequestStatus, StatusThrottle
from pakko.telegram.tasks import PendingTask, TaskControls, parse_timezone
from pakko.telegram.triggers import (
    explicit_reply_id,
    has_direct_text,
    is_addressed_to_bot,
    normalize_message,
    strip_bot_addressing,
)
from pakko.telegram.voice import voice_duration
from pakko.tools.calculator import direct_expression
from pakko.tools.control import (
    SHOW_CAPABILITIES,
    AnswerIntent,
    ContextualControlInterpretation,
    ControlPlan,
    ConversationIntent,
    MemoryIntent,
    PendingInput,
    PreferenceIntent,
    SettingsIntent,
    TaskDecision,
)
from pakko.tools.registry import CAPABILITY_QUESTION, describe_capabilities
from pakko.tools.scheduling import TaskIntent

logger = logging.getLogger(__name__)


def operation_context(state: PendingState | None) -> dict[str, object] | None:
    if isinstance(state, PendingTask):
        requested = None
        if state.mode in {"zone", "exact_zone", "natural_zone", "personal_zone"}:
            requested = "timezone"
        elif state.mode == "clarify" and state.intent:
            requested = state.intent.missing
        return {
            "tool": "manage_task",
            "stage": state.mode,
            "requested_field": requested,
            "requires_confirmation": state.mode in {"confirm", "delete"},
            "original_request": state.original[:600],
            "parameters": state.intent.model_dump() if state.intent else {},
            "preview": {
                "rule": state.spec.rule,
                "weekdays": list(state.spec.weekdays),
                "time": state.spec.local_start.strftime("%H:%M"),
                "timezone": state.spec.timezone,
            }
            if state.spec
            else None,
            "choices": [
                {"choice": i, "id": job.id, "label": job.spec.title or job.spec.content[:100]}
                for i, job in enumerate(state.choices, 1)
            ],
        }
    if isinstance(state, MemoryPending):
        return {
            "tool": "manage_memory",
            "stage": "choice"
            if state.choices
            else "confirm"
            if state.intent.value or state.record
            else "input",
            "parameters": state.intent.model_dump(exclude={"value"}),
            "requires_confirmation": bool(
                state.record
                or state.intent.operation in {"memory_clear", "memory_save"}
                or (state.intent.operation == "memory_mode" and state.intent.value)
            ),
            "choices": [
                {"choice": i, "id": row.id, "subject": row.subject, "label": row.content[:100]}
                for i, row in enumerate(state.choices, 1)
            ],
        }
    if isinstance(state, PreferencePending):
        return {
            "tool": "set_preference",
            "stage": state.mode,
            "requires_confirmation": state.mode == "confirm",
            "parameters": state.intent.model_dump(),
        }
    return None


CLEARED_NOTICE = "Контекст очищен. Начинаем новый диалог."
_DIRECT_CONTEXT_CLEAR = {
    "сбрось контекст",
    "сбросить контекст",
    "очисти контекст",
    "очисти контекст этого диалога",
    "reset context",
    "clear context",
    "clear this conversation",
}
_LEGACY_CONTEXT_CLEAR = {"очисти память", "очистить память", "clear memory"}
_DIRECT_STOP = {
    "останови текущий запрос",
    "останови генерацию",
    "останови ответ",
    "stop the current request",
    "stop generating",
    "stop the response",
}


@dataclass(frozen=True, slots=True)
class AnswerFollowUp:
    name: str
    question: str
    context: str | None = None
    link: LinkedAnswer | None = None


def follow_up_input(name: str, link: LinkedAnswer) -> AnswerFollowUp:
    if name == "research":
        return AnswerFollowUp(name, link.user_text, link=link)
    instruction = FOLLOW_UP[name]
    if "no_search" in link.actions:
        instruction += " Без веб-поиска."
    public_target = unquoted_request(link.user_text).strip()
    if name == "recheck":
        if (
            "public_recheck" in link.actions
            and 0 < len(public_target) <= 900
            and "[Attachments:" not in link.user_text
            and not contains_private_data([public_target])
        ):
            instruction += f" Используй веб-поиск для проверки публичного вопроса. {public_target}"
        else:
            instruction += " Проверь по доступному контексту без веб-поиска."
    context = f"Original request\n{link.user_text[:1300]}\n\nSelected answer\n{link.assistant_text}"
    return AnswerFollowUp(name, instruction, context, link)


UNSUPPORTED_MESSAGE_TEXT = (
    "Этот тип сообщения не поддерживается. "
    "Пришлите вопрос текстом, а если вложение важно, кратко опишите его."
)

DEFAULT_ATTACHMENT_PROMPT = "Проанализируй вложение и ответь на основе его содержимого."
FORWARD_ACTIONS = {
    "check": (
        "Проверить факты",
        "Check facts",
        "Проверь существенные факты пересланного материала.",
    ),
    "explain": ("Объяснить", "Explain", "Объясни основные идеи пересланного материала."),
    "summary": ("Пересказать", "Summarize", "Перескажи пересланный материал кратко."),
    "translate": ("Перевести", "Translate", "Переведи пересланный материал на язык интерфейса."),
}


def _is_allowed(message: Message, settings: Settings) -> bool:
    chat_id = message.chat.id if settings.access_mode == "chats" else None
    return _is_allowed_user(chat_id, message.from_user, settings)


def _is_allowed_user(chat_id: int | None, user: User | None, settings: Settings) -> bool:
    if user and (user.is_bot or user.id in settings.blocked_user_ids):
        return False
    if settings.access_mode == "users":
        return user is not None and user.id in settings.allowed_user_ids
    if settings.access_mode == "chats":
        return chat_id in settings.allowed_chat_ids
    return True


async def _can_clear(message: Message, user_id: int | None = None) -> bool:
    if message.chat.type == "private":
        return True
    user_id = user_id or (message.from_user.id if message.from_user else None)
    if user_id is None or message.bot is None:
        return False
    try:
        member = await message.bot.get_chat_member(message.chat.id, user_id)
    except TelegramAPIError as exc:
        logger.warning("clear_permission_failed error=%s", type(exc).__name__)
        return False
    return member.status in {ChatMemberStatus.ADMINISTRATOR, ChatMemberStatus.CREATOR}


def _is_reply_to_bot(message: Message, username: str) -> bool:
    return normalize_message(message, username).kind == "bot"


def _reply_parameters_for_group(message: Message) -> ReplyParameters | None:
    if message.chat.type == "private":
        return None

    return ReplyParameters(message_id=message.message_id, allow_sending_without_reply=True)


def _message_text(message: Message) -> str:
    return (message.text or message.caption or "").strip()


def _forward_context(message: Message) -> str:
    origin = message.forward_origin
    if origin is None:
        return ""
    return f"{origin.type}, {origin.date.isoformat()}\n{_message_text(message)}"


def _message_entities(message: Message) -> list[MessageEntity] | None:
    if message.text is not None:
        return message.entities
    return message.caption_entities


def _has_supported_input(message: Message) -> bool:
    return bool(message.text or message.caption or message.photo or message.document)


def _format_last_activity(value: datetime | None) -> str:
    if value is None:
        return "нет"
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)

    seconds = int((datetime.now(UTC) - value).total_seconds())
    if seconds < 0:
        seconds = 0
    if seconds < 60:
        return "только что"

    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} {_plural_ru(minutes, 'минуту', 'минуты', 'минут')} назад"

    hours = minutes // 60
    if hours < 24:
        return f"{hours} {_plural_ru(hours, 'час', 'часа', 'часов')} назад"

    days = hours // 24
    return f"{days} {_plural_ru(days, 'день', 'дня', 'дней')} назад"


def _plural_ru(value: int, one: str, few: str, many: str) -> str:
    if 11 <= value % 100 <= 14:
        return many
    if value % 10 == 1:
        return one
    if 2 <= value % 10 <= 4:
        return few
    return many


def build_router(
    settings: Settings,
    assistant: AssistantService,
    repository: SQLiteMemoryRepository,
    slots: RequestSlots,
    *,
    pending_operations: PendingOperationManager | None = None,
) -> Router:
    router = Router()
    active = ActiveRequests(settings.max_concurrent_requests + settings.max_pending_requests)
    throttle = StatusThrottle()
    albums = Albums[Message](
        wait_seconds=settings.media_group_wait_ms / 1000,
        limit=max(128, settings.max_pending_requests * 4),
    )
    router.message.filter(lambda message: _is_allowed(message, settings))
    register_guest(router, settings, assistant, repository, slots, _is_allowed_user)

    async def conversation_for(message: Message, user_id: int | None = None) -> Conversation:
        personal = message.chat.type != "private" and settings.group_context_mode == "personal"
        owner = user_id or (message.from_user.id if message.from_user else None)
        return await repository.conversation(
            message.chat.id,
            message.message_thread_id,
            owner if personal else None,
            legacy_private=not message.message_thread_id and not personal,
        )

    def language_for(message: Message, conversation: Conversation | None = None) -> str:
        return (conversation.ui_language if conversation else None) or profile_language(
            message.from_user.language_code if message.from_user else None,
            settings.default_ui_language,
        )

    async def remember_control_replies(
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if not isinstance(event, Message):
            return await handler(event, data)
        sender, source = event.from_user, event.text
        if (
            sender is None
            or sender.is_bot
            or event.sender_chat is not None
            or not source
            or not has_direct_text(event)
            or contains_private_data([source])
            or (
                event.chat.type != "private"
                and not _is_reply_to_bot(event, settings.telegram_bot_username)
                and not is_addressed_to_bot(
                    source, settings.telegram_bot_username, _message_entities(event)
                )
            )
        ):
            return await handler(event, data)
        try:
            initial = await conversation_for(event, sender.id)
        except SQLiteError:
            return await handler(event, data)
        if initial.private:
            return await handler(event, data)
        try:
            initial_context = await repository.get_context(initial.context_id, 0)
            cutoff = datetime.now(UTC) - timedelta(seconds=initial.effective_ttl(settings))
            if (
                initial_context.last_activity_at <= cutoff
                and pending.get(initial.context_id) is None
                and await repository.clear_chat(
                    initial.context_id, initial_context.generation, idle_before=cutoff
                )
            ):
                initial_context = await repository.get_context(initial.context_id, 0)
        except SQLiteError:
            return await handler(event, data)

        async def deliver(
            message: Message, text: str, options: dict[str, Any], history: tuple[str, str] | None
        ) -> Message:
            prepared = None
            if (
                message.chat.id == event.chat.id
                and message.message_id == event.message_id
                and not contains_private_data([text])
            ):
                try:
                    route = await conversation_for(message, sender.id)
                    if route.context_id == initial.context_id and not route.private:
                        context = await repository.get_context(route.context_id, 0)
                        if context.generation == initial_context.generation and (
                            datetime.now(UTC) - context.last_activity_at
                        ).total_seconds() < route.effective_ttl(settings):
                            prepared = PreparedAnswer(
                                "", context.generation, user_text=history[0] if history else source
                            )
                except SQLiteError:
                    logger.warning("control_context_unavailable")
            sent = await message.answer(text, **options)
            if prepared is not None and isinstance(sent, Message) and sent.text:
                try:
                    if not contains_private_data([sent.text]):
                        await assistant.record_delivery(
                            initial.context_id,
                            prepared,
                            history[1] if history else sent.text,
                            receipt=DeliveryReceipt(sender.id, (sent.message_id,)),
                        )
                except SQLiteError:
                    logger.warning("control_delivery_not_recorded")
            return sent

        token = control_delivery.set(deliver)
        try:
            return await handler(event, data)
        finally:
            control_delivery.reset(token)

    router.message.middleware.register(remember_control_replies)

    def callback_allowed(query: CallbackQuery) -> bool:
        return isinstance(query.message, Message) and _is_allowed_user(
            query.message.chat.id, query.from_user, settings
        )

    async def can_manage(message: Message, user_id: int | None) -> bool:
        return (
            settings.group_context_mode == "personal"
            and message.chat.type != "private"
            and (user_id is not None or message.from_user is not None)
        ) or await _can_clear(message, user_id)

    pending = pending_operations if pending_operations is not None else PendingOperationManager()
    tasks = TaskControls(
        repository,
        ReminderService(settings, repository),
        pending,
        conversation_for,
        callback_allowed,
    )
    personal_memory = MemoryControls(LongTermMemory(settings, repository), pending)
    preferences = PreferenceControls(PreferenceService(settings, repository), pending)

    async def show_capabilities(message: Message, route: Conversation, lang: str) -> None:
        allowed = visible_capabilities(settings, tasks.service, route, private_owner(message))
        lines = [ui(lang, "Доступно в этом диалоге", "Available in this conversation")]
        lines.extend(
            f"• {ui(lang, *CAPABILITY_LABELS[name])}"
            for name, enabled in allowed.items()
            if enabled
        )
        await control_reply(message, "\n".join(lines), parse_mode=None)

    async def continue_operation(
        message: Message,
        route: Conversation,
        lang: str,
        state: PendingState | None,
        detail: PendingInput,
    ) -> PreferencePending | None:
        context_id = route.context_id
        if (
            state is None
            or message.from_user is None
            or message.from_user.id != state.owner
            or not await repository.pending_is_current(route, state.generation)
            or pending.get(context_id) is not state
            or (
                (reply_id := explicit_reply_id(message)) is not None
                and reply_id != getattr(state, "prompt_id", None)
            )
        ):
            await message.answer(task_ui(lang, "expired_action"), parse_mode=None)
            return None
        if detail.field == "cancel":
            pending.discard(context_id)
            await message.answer(task_ui(lang, "draft_discarded"), parse_mode=None)
            return None
        if isinstance(state, PendingTask):
            if await tasks.continue_intent(message, route, lang, state, detail):
                return None
        elif (
            isinstance(state, MemoryPending)
            and isinstance(detail.value, str)
            and detail.field == "choice"
            and state.choices
        ):
            selected = next(
                (str(i) for i, row in enumerate(state.choices, 1) if detail.value == row.id),
                detail.value,
            )
            if selected in {str(i) for i in range(1, len(state.choices) + 1)}:
                await personal_memory.continue_text(message, route, lang, selected)
                return None
        elif (
            isinstance(state, MemoryPending)
            and state.intent.operation == "memory_mode"
            and detail.field == "value"
            and not state.intent.value
            and isinstance(detail.value, str)
            and detail.value in {"off", "explicit", "automatic"}
        ):
            await personal_memory.continue_text(message, route, lang, detail.value)
            return None
        elif (
            isinstance(state, PreferencePending)
            and state.mode == "input"
            and isinstance(detail.value, str)
            and (
                detail.field == "value"
                or (detail.field == "timezone" and state.intent.operation == "set_timezone")
            )
        ):
            return await preferences.continue_text(
                message,
                route,
                lang,
                message.text or "",
                permitted=await can_manage(message, state.owner),
                resolved=detail.value,
            )
        await message.answer(
            ui(lang, "Уточните данные для текущей операции.", "Clarify the current operation."),
            parse_mode=None,
        )
        return None

    register_commands(router, settings, repository, conversation_for, can_manage, callback_allowed)
    register_settings(router, tasks, can_manage, active.invalidate)
    register_personal_memory(
        router,
        personal_memory,
        conversation_for,
        callback_allowed,
    )
    tasks.register(router)

    async def follow_up(message: Message, user_id: int, name: str, link: LinkedAnswer) -> None:
        if name == "export":
            conversation = await conversation_for(message, user_id)
            lang = language_for(message, conversation)
            try:
                async with asyncio.timeout(6):
                    if (
                        await repository.answer_link(
                            conversation.context_id,
                            user_id,
                            link_id=link.link_id,
                            message_id=message.message_id,
                            profile="deep_research",
                        )
                        is not None
                    ):
                        await send_artifact(
                            message,
                            validated_artifact("pakko-research.md", link.assistant_text.encode()),
                            ReplyParameters(
                                message_id=message.message_id, allow_sending_without_reply=True
                            ),
                        )
            except (TelegramAPIError, TimeoutError, ValueError) as exc:
                logger.info("research_export_failed error=%s", type(exc).__name__)
                await message.answer(
                    ui(lang, "Не удалось отправить отчёт.", "Could not send the report.")
                )
            return
        request = follow_up_input(name, link)
        await run_request(
            message,
            user_id,
            request.question,
            (),
            request.context,
            action=(name, link),
            research=name == "research",
        )

    async def answer_control(
        message: Message,
        user_id: int,
        route: Conversation,
        lang: str,
        intent: AnswerIntent,
        instruction: str,
    ) -> AnswerFollowUp | None:
        name = intent.operation
        if name == "document_info":
            context = (
                await repository.get_context(route.context_id, 0) if not route.private else None
            )
            document = (
                await repository.latest_document(route.context_id, user_id, context.generation)
                if context
                else None
            )
            result = (
                f"{document.filename} · {document.mime} · {len(document.data):,} B"
                if document
                else ui(lang, "Нет сохранённого документа.", "No retained document is available.")
            )
            await control_reply(message, result, parse_mode=None)
            return None
        if name == "research":
            if (
                not settings.enable_deep_research
                or not settings.enable_web_search
                or route.search == "off"
            ):
                await control_reply(
                    message,
                    ui(
                        lang,
                        "Глубокое исследование сейчас недоступно.",
                        "Deep Research is unavailable here.",
                    ),
                )
                return None
            question = intent.query.strip()
            if (
                question
                and question.casefold() in instruction.casefold()
                and not contains_private_data([question])
            ):
                return AnswerFollowUp(name, question)
        if not settings.enable_answer_actions or route.private:
            await message.answer(
                ui(
                    lang,
                    "Сохранённые ответы и файлы здесь недоступны.",
                    "Saved answers and files are unavailable here.",
                )
            )
            return None
        if name == "resend":
            file_id = await repository.latest_file_reference(route, user_id)
            if file_id:
                await message.answer_document(file_id)
            else:
                await message.answer(
                    ui(
                        lang,
                        "Нет доступного файла для повторной отправки.",
                        "No file is available to resend.",
                    )
                )
            return None
        incoming = normalize_message(message, settings.telegram_bot_username)
        link = None
        if incoming.reply_id is None or incoming.kind == "bot":
            link = await repository.answer_link(
                route.context_id, user_id, message_id=incoming.reply_id
            )
        if name == "sources":
            await send_sources(message, link, lang, user_id)
            return None
        if link is None:
            await message.answer(
                ui(
                    lang,
                    "Нет подходящего сохранённого ответа.",
                    "No matching saved answer is available.",
                )
            )
            return None
        if name == "export":
            sent = await send_artifact(
                message,
                validated_artifact("pakko-answer.md", link.assistant_text.encode()),
            )
            if isinstance(sent, Message) and sent.document:
                current = await repository.get_context(route.context_id, 0)
                await repository.save_file_reference(
                    route,
                    user_id,
                    current.generation,
                    sent.document.file_id,
                    sent.message_id,
                    min(route.effective_ttl(settings), settings.answer_action_ttl_seconds),
                )
            await repository.product_event(settings, ProductEvent.EXPORT)
            return None
        if name == "research" and "research" not in link.actions:
            await message.answer(
                ui(
                    lang,
                    "Какой публичный вопрос исследовать?",
                    "Which public question should I research?",
                )
            )
            return None
        return follow_up_input("more" if name == "longer" else name, link)

    register_actions(router, settings, repository, conversation_for, callback_allowed, follow_up)

    @router.message(Command("research"))
    async def research_command(message: Message, command: CommandObject) -> None:
        if not _is_allowed(message, settings):
            return
        lang = language_for(message)
        question = (command.args or "").strip()
        if not settings.enable_deep_research or not settings.enable_web_search:
            await message.answer(
                ui(lang, "Глубокое исследование отключено.", "Deep Research is disabled.")
            )
        elif not question:
            await message.answer(
                ui(
                    lang,
                    "Добавьте публичный вопрос после /research.",
                    "Add a question after /research.",
                )
            )
        else:
            user_id = message.from_user.id if message.from_user else message.chat.id
            await run_request(message, user_id, question, (message,), None, research=True)

    @router.message(Command("timezone"))
    async def timezone_command(message: Message, command: CommandObject) -> None:
        if not _is_allowed(message, settings):
            return
        conversation = await conversation_for(message)
        if not await can_manage(message, message.from_user.id if message.from_user else None):
            return
        lang = language_for(message, conversation)
        name = (command.args or "").strip()
        owner = private_owner(message)
        if not name:
            displayed_zone = await tasks.timezone_for(conversation) or task_ui(lang, "no_timezone")
            await message.answer(
                f"{task_ui(lang, 'timezone')} — {displayed_zone}.",
                parse_mode=None,
            )
            return
        try:
            local = name.casefold().startswith("here ")
            value = name[5:].strip() if local else name
            zone = None if local and value.casefold() == "reset" else parse_timezone(value)
            if owner is None or local:
                if not await repository.set_conversation_preference(conversation, "timezone", zone):
                    raise TaskError("expired_action")
            elif zone:
                await repository.set_user_preference(owner, "timezone", zone)
            await message.answer(
                task_ui(lang, "timezone_set", zone=zone or task_ui(lang, "no_timezone")),
                parse_mode=None,
            )
        except (TaskError, SQLiteError) as exc:
            await tasks.error(message, lang, exc)

    @router.stopped_message_generation()
    async def native_stop(event: MessageGenerationStopped) -> None:
        if event.chat.type == "private":
            active.stop(
                chat_id=event.chat.id, thread_id=event.message_thread_id, draft_id=event.draft_id
            )

    @router.callback_query(lambda query: bool(query.data and query.data.startswith("stop:")))
    async def stop_button(query: CallbackQuery) -> None:
        message = query.message
        key = (query.data or "").removeprefix("stop:")
        cancelled = (
            isinstance(message, Message)
            and _is_allowed_user(message.chat.id, query.from_user, settings)
            and key.isascii()
            and key.isdecimal()
            and len(key) <= 16
            and active.stop(
                chat_id=message.chat.id,
                thread_id=message.message_thread_id,
                user_id=query.from_user.id,
                draft_id=int(key),
            )
        )
        lang = profile_language(query.from_user.language_code, settings.default_ui_language)
        await query.answer(
            ui(lang, "Останавливаю…", "Stopping…")
            if cancelled
            else ui(lang, "Нет активного запроса.", "No active request.")
        )

    @router.message(Command("stop"))
    async def stop_command(message: Message) -> None:
        conversation = await conversation_for(message)
        user = message.from_user
        if user and active.stop(
            chat_id=message.chat.id,
            thread_id=message.message_thread_id,
            user_id=user.id,
            conversation_id=conversation.context_id,
        ):
            return
        lang = language_for(message, conversation)
        await message.answer(
            ui(lang, "Нет активного запроса.", "No active request."),
            parse_mode=None,
        )

    @router.message(Command("clear"))
    async def clear(message: Message) -> None:
        budget = RequestBudget.start(settings)
        try:
            async with budget.timeout():
                conversation = await conversation_for(message)
                lang = language_for(message, conversation)
                if conversation.owner_id or await _can_clear(message):
                    if await repository.clear_conversation(
                        conversation,
                        message_id=message.message_id,
                        dedup_seconds=settings.dedup_retention_seconds,
                    ):
                        active.invalidate(conversation.context_id)
                        pending.discard(conversation.context_id)
                        await message.answer(
                            ui(lang, CLEARED_NOTICE, "Context cleared."),
                            parse_mode=None,
                        )
                else:
                    await message.answer(
                        ui(
                            lang,
                            "Очистить общий контекст могут администраторы чата.",
                            "Only chat admins can clear shared context.",
                        ),
                        parse_mode=None,
                    )
        except (SQLiteError, TimeoutError, TelegramAPIError) as exc:
            await _notify(
                message,
                _error_text(exc, language_for(message)),
                budget,
                _reply_parameters_for_group(message),
            )

    @router.message(Command("status"))
    async def status(message: Message) -> None:
        conversation = await conversation_for(message)
        lang = language_for(message, conversation)
        await show_status(message, conversation, lang)

    async def show_status(message: Message, conversation: Conversation, lang: str) -> None:
        chat_status = await repository.status(conversation.context_id)
        ttl = conversation.effective_ttl(settings)
        stamp = chat_status.last_activity_at
        last_activity = (
            _format_last_activity(stamp)
            if lang == "ru"
            else (stamp.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC") if stamp else "none")
        )
        memory = (
            ui(lang, "приватный режим", "private mode")
            if not ttl
            else ui(
                lang,
                f"{ttl // 60} мин",
                f"{ttl // 60} min",
            )
        )
        search_mode = conversation.search if settings.enable_web_search else "off"
        search = {
            "auto": ui(lang, "автоматически", "automatic"),
            "always": ui(lang, "когда допустимо", "whenever allowed"),
            "off": ui(lang, "отключён", "off"),
        }[search_mode]
        detail = {
            "auto": ui(lang, "автоматически", "automatic"),
            "brief": ui(lang, "кратко", "brief"),
            "detailed": ui(lang, "подробно", "detailed"),
        }[conversation.effective_detail]
        await message.answer(
            ui(
                lang,
                f"Текущий диалог\nПамять — {memory}\nПоследняя активность — {last_activity}\n"
                f"Веб-поиск — {search}\nДетализация — {detail}",
                f"Current conversation\nMemory — {memory}\nLast active — {last_activity}\n"
                f"Web search — {search}\nDetail — {detail}",
            ),
            parse_mode=None,
        )

    @router.callback_query(lambda query: bool(query.data and query.data.startswith("forward:")))
    async def forward_action(query: CallbackQuery) -> None:
        key = (query.data or "").removeprefix("forward:")
        prompt = query.message
        origin = normalize_message(prompt).reply if isinstance(prompt, Message) else None
        if (
            key not in FORWARD_ACTIONS
            or not callback_allowed(query)
            or not isinstance(prompt, Message)
            or not origin
            or not origin.forward_origin
            or not origin.from_user
            or origin.from_user.id != query.from_user.id
            or origin.chat.id != prompt.chat.id
            or origin.message_thread_id != prompt.message_thread_id
        ):
            await query.answer()
            return
        await query.answer()
        conversation = await conversation_for(origin, query.from_user.id)
        lang = language_for(origin, conversation)
        instruction = FORWARD_ACTIONS[key][2]
        if key == "translate":
            instruction = ui(
                lang,
                "Переведи пересланный материал на русский.",
                "Translate the forwarded material into English.",
            )
        if key == "check" and isinstance(origin.forward_origin, MessageOriginChannel):
            source = origin.forward_origin
            username = source.chat.username
            if username and username.isascii() and username.replace("_", "").isalnum():
                instruction = (
                    "Проверь факты в публичной публикации. Используй веб-поиск. "
                    f"https://t.me/{username}/{source.message_id}"
                )
        await run_request(
            origin, query.from_user.id, instruction, (origin,), _forward_context(origin)
        )

    @router.message(
        lambda message: (
            _has_supported_input(message)
            or (settings.enable_voice_messages and bool(message.voice))
        )
    )
    async def supported_message(message: Message) -> None:
        received = monotonic()
        user_id = message.from_user.id if message.from_user else message.chat.id
        album_id = message.media_group_id if settings.enable_media_groups else None
        batch: tuple[Message, ...] = (message,)
        if album_id:
            collected = await albums.collect(
                (message.chat.id, message.message_thread_id or 0, album_id, user_id),
                message.message_id,
                message,
            )
            if not collected:
                return
            batch = collected
            message = next((part for part in batch if _message_text(part)), batch[0])
            logger.info("telegram_album_items=%d", len(batch))
        parts = [(part, normalize_message(part, settings.telegram_bot_username)) for part in batch]
        if message.chat.type != "private" and not any(
            event.kind == "bot"
            or (
                not event.forwarded
                and is_addressed_to_bot(
                    _message_text(part), settings.telegram_bot_username, _message_entities(part)
                )
            )
            for part, event in parts
        ):
            return

        text = "\n".join(
            filter(
                None,
                (_message_text(part) for part, event in parts if not event.forwarded),
            )
        )
        if any(
            entity.type == "bot_command" and entity.offset == 0
            for entity in (_message_entities(message) or ())
        ):
            return
        user_text = strip_bot_addressing(text, settings.telegram_bot_username).strip()
        forwarded = [_forward_context(part) for part, event in parts if event.forwarded]
        reply_context = "\n\n".join(forwarded) or None
        if forwarded and not user_text:
            lang = language_for(message, await conversation_for(message))
            if len(batch) == 1:
                options = [
                    InlineKeyboardButton(text=ui(lang, ru, en), callback_data=f"forward:{key}")
                    for key, (ru, en, _) in FORWARD_ACTIONS.items()
                ]
                await message.answer(
                    ui(
                        lang,
                        "Что сделать с этим сообщением?",
                        "What should I do with this message?",
                    ),
                    parse_mode=None,
                    reply_parameters=ReplyParameters(message_id=message.message_id),
                    reply_markup=InlineKeyboardMarkup(inline_keyboard=[options[:2], options[2:]]),
                )
                return
            user_text = ui(
                lang,
                "Кратко перескажи пересланное сообщение. Отметь, что требует проверки.",
                "Summarize the forwarded message and point out any claims that need checking.",
            )
        normalized = user_text.casefold().rstrip(".!")
        clear_requested = normalized in _DIRECT_CONTEXT_CLEAR or (
            not settings.enable_long_term_memory and normalized in _LEGACY_CONTEXT_CLEAR
        )
        unbound = len(batch) == 1 and parts[0][1].reply_id is None
        if unbound and has_direct_text(message) and clear_requested:
            await clear(message)
            return
        if unbound and has_direct_text(message) and normalized in _DIRECT_STOP:
            await stop_command(message)
            return
        intent = (
            RESEARCH_INTENT.fullmatch(user_text)
            if settings.enable_deep_research and settings.enable_auto_research and not forwarded
            else None
        )
        await run_request(
            message,
            user_id,
            intent[1].strip() if intent else user_text,
            batch,
            reply_context,
            album_id=album_id,
            received=received,
            research=bool(intent),
        )

    async def run_request(
        message: Message,
        user_id: int,
        user_text: str,
        batch: tuple[Message, ...],
        reply_context: str | None,
        *,
        album_id: str | None = None,
        action: tuple[str, LinkedAnswer] | None = None,
        received: float | None = None,
        research: bool = False,
        already_admitted: bool = False,
        control_cost: float = 0.0,
    ) -> None:
        started = monotonic() if received is None else received
        reply_parameters = (
            ReplyParameters(message_id=message.message_id, allow_sending_without_reply=True)
            if action
            else _reply_parameters_for_group(message)
        )
        token = request_id.set(uuid4().hex)
        budget = RequestBudget.start(settings, user_id=user_id, research=research)
        if budget.spend_limit_usd is not None:
            budget.estimated_cost_usd = control_cost
        budget.deadline -= monotonic() - started
        notice_reserve = min(1.0, budget.remaining() / 10)
        request = None
        progress = None
        admitted = False
        research_after: AnswerFollowUp | None = None
        lang = language_for(message)
        try:
            async with budget.timeout(reserve=notice_reserve):
                conversation = await conversation_for(message, user_id)
            lang = language_for(message, conversation)
            task = asyncio.current_task()
            assert task is not None
            request = active.add(
                message.chat.id,
                message.message_thread_id,
                conversation.context_id,
                user_id,
                0 if action or already_admitted else message.message_id,
                task,
            )
            if request is None:
                return
            streaming = settings.telegram_streaming_mode != "off" and conversation.streaming
            progress = RequestStatus(
                message,
                request,
                budget,
                settings,
                throttle,
                lang,
                rich=conversation.rich,
                drafts=streaming,
                statuses=conversation.show_progress,
                started_at=started,
            )
            budget.progress = progress.report
            budget.stream_responses = streaming
            if (
                streaming
                and settings.telegram_streaming_mode == "safe"
                and message.chat.type == "private"
            ):
                budget.preview = progress.offer_preview
            budget.report(Stage.ACCEPTED)
            logger.info("request_accepted_ms=%.0f", (monotonic() - started) * 1000)
            wait_started = monotonic()
            async with (
                budget.timeout(reserve=notice_reserve),
                slots.acquire(conversation.context_id, user_id, budget),
            ):
                logger.info("request_queue_ms=%.0f", (monotonic() - wait_started) * 1000)
                if not await repository.conversation_is_current(conversation):
                    return
                incoming = normalize_message(message, settings.telegram_bot_username)
                reply_answer_id = (
                    await repository.receipt_answer_id(
                        conversation, user_id, incoming.reply.message_id, settings
                    )
                    if not action and incoming.kind == "bot" and incoming.reply is not None
                    else None
                )
                # Never import Telegram's copy of an inaccessible exchange.
                # Receipt scope is independent of the current conversation.
                control_allowed = incoming.reply_id is None or reply_answer_id is not None
                if reply_answer_id is not None:
                    reply_context = (
                        "\n\n".join(filter(None, (reply_context, incoming.context_text))) or None
                    )
                if len(user_text) > settings.max_user_message_chars:
                    raise RequestLimitError("Message is too long")
                if not user_text and not any(
                    part.photo or part.document or part.voice for part in batch
                ):
                    await _notify(
                        message,
                        ui(lang, "Слушаю. Задайте вопрос.", "Send me a question."),
                        budget,
                        reply_parameters,
                    )
                    return
                if not await repository.admit_message(
                    message.chat.id,
                    0 if action or already_admitted else message.message_id,
                    user_id,
                    settings,
                    album=(message.message_thread_id or 0, album_id) if album_id else None,
                    action=(action[1].link_id, action[0], conversation.context_id)
                    if action
                    else None,
                    research=research,
                ):
                    logger.info("duplicate_message")
                    return
                admitted = True
                events = (
                    (ProductEvent.REQUEST, ProductEvent.RESEARCH)
                    if research
                    else (ProductEvent.REQUEST,)
                )
                await repository.product_event(settings, *events, user_id=user_id)
                direct_task_text = (
                    not (action or research)
                    and len(batch) == 1
                    and message.from_user is not None
                    and message.sender_chat is None
                    and has_direct_text(message)
                    and not (message.document or message.photo or message.voice)
                )
                control_unavailable = False
                working = None
                decision = None
                if direct_task_text:

                    async def resolve_target(
                        target: str, candidates: list[dict[str, str]]
                    ) -> str | None:
                        return await assistant.resolve_control_target(target, candidates, budget)

                    direct_text = strip_bot_addressing(
                        message.text or "",
                        settings.telegram_bot_username,
                        leading_only=True,
                    )
                    instruction = direct_instruction(direct_text)
                    if ABOUT_PREVIOUS_REPLY.fullmatch(instruction):
                        instruction = ""
                    active_operation = pending.get(conversation.context_id)
                    if active_operation and (
                        active_operation.owner != user_id
                        or not await repository.pending_is_current(
                            conversation, active_operation.generation
                        )
                        or pending.get(conversation.context_id) is not active_operation
                    ):
                        active_operation = None
                    if incoming.reply_id is not None and active_operation is not None:
                        control_allowed = (
                            incoming.reply_id == getattr(active_operation, "prompt_id", None)
                            and incoming.kind == "bot"
                        )
                        if control_allowed:
                            # The pending operation supplies its own target. Keep the
                            # current focus for an unrelated informational question.
                            reply_answer_id = None
                            reply_context = None
                    if not control_allowed:
                        if active_operation and pending_decision(instruction):
                            await control_reply(
                                message, task_ui(lang, "expired_action"), parse_mode=None
                            )
                            return
                        requested = cached_answer_intent(instruction)
                        if requested and requested.operation == "sources":
                            await send_sources(message, None, lang, user_id)
                            return
                        instruction = ""
                        active_operation = None
                    continued = None
                    if instruction and isinstance(active_operation, PreferencePending):
                        continued = await preferences.continue_text(
                            message,
                            conversation,
                            lang,
                            instruction,
                            permitted=await can_manage(message, user_id),
                        )
                        if continued:
                            if continued.following is None:
                                return
                            instruction = continued.source
                            conversation = await conversation_for(message, user_id)
                            lang = language_for(message, conversation)
                    elif instruction and isinstance(active_operation, MemoryPending):
                        if await personal_memory.continue_text(
                            message, conversation, lang, instruction
                        ):
                            return
                    if not continued and (
                        instruction
                        and await tasks.handle_text(message, direct_text, conversation, lang)
                    ):
                        return
                    if not continued and (memory_item := personal_memory.direct(instruction)):
                        await personal_memory.apply(message, conversation, lang, memory_item)
                        return
                    cached: AnswerIntent | SettingsIntent | ConversationIntent | None = (
                        cached_answer_intent(instruction) or direct_settings_read(instruction)
                    )
                    if SHOW_CAPABILITIES.fullmatch(instruction):
                        cached = ConversationIntent(operation="capabilities")
                    executed = False
                    blocked = False
                    accepted_sources: dict[str, str] = {}
                    continuation_answer = ""
                    operation = continued.following if continued else None
                    if operation is None:
                        if cached:
                            operation = ControlPlan(actions=[cached], answer="")
                        elif (
                            not (
                                settings.enable_exact_tools
                                and incoming.reply_id is None
                                and not active_operation
                                and direct_expression(user_text)
                            )
                            and budget.calls_left > 1
                            and budget.remaining() > 5
                        ):
                            working = await assistant.working_context(
                                conversation,
                                user_id,
                                reply_answer_id=reply_answer_id,
                                reply=incoming.quote if reply_answer_id is not None else None,
                            )
                            if working is None and reply_answer_id is not None:
                                # The receipt may have expired between the two reads.
                                reply_context = None
                                control_allowed = False
                                instruction = ""
                                active_operation = None
                                working = await assistant.working_context(conversation, user_id)
                            try:
                                async with budget.timeout(cap=12, reserve=5):
                                    proposed = (
                                        await assistant.interpret_control(
                                            user_text if working is not None else instruction,
                                            budget,
                                            timezone=conversation.effective_timezone,
                                            # An empty control span forbids state changes.
                                            # It must not suppress understanding the task.
                                            pending=operation_context(active_operation)
                                            if instruction
                                            else None,
                                            working=working,
                                            control_request=(
                                                instruction if instruction != user_text else None
                                            ),
                                        )
                                        if working is not None or instruction
                                        else None
                                    )
                                if isinstance(proposed, ContextualControlInterpretation) and (
                                    proposed.intent == "answer" and not proposed.actions
                                ):
                                    decision = proposed.task
                                if proposed is not None and proposed.intent != "answer":
                                    candidates = [
                                        (item, clause)
                                        for item, source in zip(
                                            proposed.actions, proposed.requests, strict=False
                                        )
                                        if (clause := grounded_control_request(instruction, source))
                                        and (
                                            active_operation is not None
                                            or not isinstance(item, PendingInput)
                                        )
                                        and supports_control_request(clause, item)
                                    ]
                                    if (
                                        not candidates
                                        and isinstance(proposed, ContextualControlInterpretation)
                                        and proposed.task.resolved_request.strip()
                                    ):
                                        decision = proposed.task
                                    if candidates:
                                        actions = [item for item, _ in candidates]
                                        accepted_sources = {
                                            item.model_dump_json(): clause
                                            for item, clause in candidates
                                        }
                                        if proposed.intent == "clarify":
                                            await control_reply(
                                                message,
                                                ui(
                                                    lang,
                                                    "Что нужно изменить и к какой задаче или "
                                                    "диалогу относится запрос?",
                                                    "What should I change, and which task or "
                                                    "conversation should it apply to?",
                                                ),
                                                parse_mode=None,
                                            )
                                            blocked = True
                                            executed = True
                                            selected = []
                                        else:
                                            selected = actions
                                            blocked = len(actions) < len(proposed.actions)
                                        operation = ControlPlan(
                                            actions=selected,
                                            answer=proposed.answer,
                                            answer_requires_actions=proposed.answer_requires_actions,
                                        )
                            except (
                                APIError,
                                ModelResponseError,
                                RequestLimitError,
                                ValidationError,
                                TimeoutError,
                            ) as exc:
                                logger.warning(
                                    "control_plan_unavailable error=%s", type(exc).__name__
                                )
                                control_unavailable = True
                    if (
                        operation
                        and len(operation.actions) == 1
                        and isinstance(detail := operation.actions[0], PendingInput)
                    ):
                        if operation_refusal(instruction, detail):
                            await control_reply(
                                message, task_ui(lang, "expired_action"), parse_mode=None
                            )
                            resumed = None
                        else:
                            try:
                                resumed = await continue_operation(
                                    message, conversation, lang, active_operation, detail
                                )
                            except (TaskError, ValueError, SQLiteError) as exc:
                                await tasks.error(message, lang, exc)
                                resumed = None
                        if resumed is not None and resumed.following is not None:
                            if operation.answer and not operation.answer_requires_actions:
                                current = " ".join(instruction.casefold().split())
                                remainder = operation.answer.strip()
                                if " ".join(remainder.casefold().split()) in current:
                                    continuation_answer = original_answer_request(
                                        user_text, remainder
                                    )
                            instruction, operation = resumed.source, resumed.following
                            accepted_sources.clear()
                        elif operation.answer and not operation.answer_requires_actions:
                            operation = ControlPlan(actions=[], answer=operation.answer)
                            executed = True
                        else:
                            return
                        conversation = await conversation_for(message, user_id)
                        lang = language_for(message, conversation)
                    if operation is not None:
                        seen: set[str] = set()
                        generated: AnswerFollowUp | None = None
                        for index, item in enumerate(operation.actions):
                            fingerprint = item.model_dump_json()
                            if fingerprint in seen:
                                continue
                            seen.add(fingerprint)
                            refusal = operation_refusal(
                                instruction, item, source=accepted_sources.get(fingerprint, "")
                            )
                            if refusal is not None:
                                if refusal == "incompatible":
                                    blocked = True
                                    executed = True
                                    await control_reply(
                                        message,
                                        ui(
                                            lang,
                                            "Запрос ограничивает это действие или его область. "
                                            "Изменение не применено.",
                                            "Your request restricts this action or its scope. "
                                            "The change was not applied.",
                                        ),
                                        parse_mode=None,
                                    )
                                continue
                            if isinstance(item, PendingInput):
                                await message.answer(
                                    task_ui(lang, "expired_action"), parse_mode=None
                                )
                                return
                            if isinstance(item, TaskIntent):
                                if item.operation == "none":
                                    continue
                                prior_draft = tasks.current(conversation)
                                try:
                                    await tasks.apply_intent(
                                        message,
                                        conversation,
                                        lang,
                                        item,
                                        datetime.now(UTC),
                                        instruction,
                                        resolve_target=resolve_target,
                                    )
                                except (TaskError, SQLiteError) as exc:
                                    blocked = True
                                    await tasks.error(message, lang, exc)
                                draft = tasks.current(conversation)
                                blocked |= draft is not None and draft is not prior_draft
                            elif isinstance(item, MemoryIntent):
                                await personal_memory.apply(
                                    message, conversation, lang, item, resolve_target=resolve_target
                                )
                                blocked |= operation.answer_requires_actions
                            elif isinstance(item, AnswerIntent):
                                follow = await answer_control(
                                    message,
                                    user_id,
                                    conversation,
                                    lang,
                                    item,
                                    instruction,
                                )
                                if follow:
                                    generated = follow
                                else:
                                    blocked = True
                            elif isinstance(item, ConversationIntent):
                                if item.operation == "conversation_status":
                                    await show_status(message, conversation, lang)
                                elif item.operation == "capabilities":
                                    await show_capabilities(message, conversation, lang)
                                elif item.operation == "partial_clear":
                                    blocked = True
                                    await control_reply(
                                        message,
                                        ui(
                                            lang,
                                            "Можно очистить только весь контекст текущего диалога.",
                                            "I can clear the entire current context. Clear it?",
                                        ),
                                    )
                                elif not await can_manage(message, user_id):
                                    blocked = True
                                    await control_reply(
                                        message,
                                        ui(
                                            lang,
                                            "Общим диалогом управляют администраторы чата.",
                                            "Chat admins manage the shared conversation.",
                                        ),
                                    )
                                else:
                                    previous = conversation.context_id
                                    if item.operation == "new_conversation":
                                        changed = await start_conversation(
                                            message,
                                            settings,
                                            repository,
                                            conversation,
                                            lang,
                                            admitted=True,
                                        )
                                    else:
                                        changed = await repository.clear_conversation(
                                            conversation,
                                            message_id=None,
                                            dedup_seconds=settings.dedup_retention_seconds,
                                        )
                                        if changed:
                                            await message.answer(
                                                ui(lang, CLEARED_NOTICE, "Context cleared.")
                                            )
                                    if changed:
                                        pending.discard(previous)
                                        active.invalidate(previous, except_request=request)
                                        conversation = await conversation_for(message, user_id)
                                        lang = language_for(message, conversation)
                                        reply_context = None
                                        executed = True
                                        break
                                    blocked = True
                            elif isinstance(item, (PreferenceIntent, SettingsIntent)):
                                before = conversation.context_id
                                outcome = await preferences.apply(
                                    message,
                                    conversation,
                                    lang,
                                    item,
                                    permitted=await can_manage(message, user_id),
                                    following=ControlPlan(
                                        actions=operation.actions[index + 1 :],
                                        answer=operation.answer
                                        if operation.answer_requires_actions
                                        else "",
                                        answer_requires_actions=operation.answer_requires_actions,
                                    )
                                    if index + 1 < len(operation.actions) or operation.answer
                                    else None,
                                    source=instruction,
                                )
                                conversation = await conversation_for(message, user_id)
                                lang = language_for(message, conversation)
                                if before != conversation.context_id:
                                    active.invalidate(before, except_request=request)
                                if outcome.status in {
                                    "needs_input",
                                    "needs_confirmation",
                                    "temporary_error",
                                }:
                                    blocked = True
                                    executed = True
                                    break
                                blocked |= outcome.status != "success"
                                if item.operation == "set_timezone":
                                    if outcome.status != "success":
                                        executed = True
                                        break
                                    task_draft = tasks.current(conversation)
                                    zone = outcome.fields[0][1] if outcome.fields else None
                                    if (
                                        task_draft
                                        and task_draft.mode
                                        in {"zone", "natural_zone", "exact_zone"}
                                        and isinstance(zone, str)
                                    ):
                                        await tasks.handle_text(message, zone, conversation, lang)
                            executed = True
                        if (
                            blocked
                            and operation.answer_requires_actions
                            and not continuation_answer
                        ):
                            return
                        if executed:
                            rest = (
                                ""
                                if blocked and operation.answer_requires_actions
                                else operation.answer.strip()
                            )
                            if generated and generated.name == "research":
                                research_after = generated
                            elif generated and generated.link:
                                action = (generated.name, generated.link)
                                user_text, reply_context = generated.question, generated.context
                            elif not rest or " ".join(rest.casefold().split()) not in " ".join(
                                instruction.casefold().split()
                            ):
                                if not continuation_answer:
                                    return
                                user_text = continuation_answer
                            else:
                                user_text = original_answer_request(user_text, rest)
                                if continuation_answer:
                                    user_text += f"\n\n{continuation_answer}"
                capabilities = ""
                if direct_task_text and CAPABILITY_QUESTION.search(user_text):
                    capabilities = describe_capabilities(
                        **visible_capabilities(
                            settings,
                            tasks.service,
                            conversation,
                            private_owner(message),
                            public_request=not contains_private_data([user_text, reply_context]),
                        )
                    )
                if not control_allowed:
                    capabilities += (
                        "\nThis message has an unavailable Reply target for control. "
                        "No state change was authorized. If a change was requested, explain "
                        "that this reply cannot authorize it, not that the feature is missing. "
                        "Answer informational questions normally using the available context."
                    )
                elif control_unavailable:
                    capabilities += (
                        "\nControl interpretation failed this turn. Answer informational questions "
                        "normally. If the user asked to change app state, explain that the change "
                        "could not be processed."
                    )
                if research_after is None:
                    if decision is not None:
                        reason = "resolved"
                    elif control_unavailable:
                        reason = "interpretation_failed"
                    elif not direct_task_text:
                        reason = "non_direct"
                    elif conversation.private:
                        reason = "private_mode"
                    elif budget.calls_left <= 1 or budget.remaining() <= 5:
                        reason = "budget"
                    elif settings.enable_exact_tools and direct_expression(user_text):
                        reason = "exact"
                    else:
                        reason = "no_task"
                    logger.info(
                        "context_route=%s reason=%s input=%s forwarded=%s",
                        "task" if decision is not None else "fallback",
                        reason,
                        incoming.kind,
                        incoming.forwarded,
                    )
                    await _process_message(
                        message,
                        user_text,
                        reply_parameters,
                        settings,
                        assistant,
                        budget,
                        notice_reserve,
                        conversation,
                        progress,
                        repository,
                        batch=batch,
                        allow_memory_write=control_allowed,
                        reply_context=reply_context,
                        language=lang,
                        action=action,
                        request_instructions=capabilities,
                        working=working,
                        decision=decision,
                    )
        except asyncio.CancelledError:
            if request is None or request.cancelled_at is None:
                raise
            logger.info("request_cancelled_ms=%.0f", (monotonic() - request.cancelled_at) * 1000)
            if admitted:
                await repository.product_event(settings, ProductEvent.CANCELLED, user_id=user_id)
            if progress is not None:
                await progress.quiesce()
            if not request.quiet:
                await _notify(
                    message,
                    ui(lang, "Генерация остановлена.", "Generation stopped."),
                    budget,
                    reply_parameters,
                )
        except Exception as exc:
            logger.warning("request_failed error=%s", type(exc).__name__)
            if admitted:
                await repository.product_event(settings, ProductEvent.ERROR, user_id=user_id)
            if progress is not None:
                await progress.quiesce()
            await _notify(message, _error_text(exc, lang), budget, reply_parameters)
        finally:
            try:
                if progress is not None:
                    await progress.finish()
            finally:
                if request is not None:
                    active.remove(request)
                logger.info("request_total_ms=%.0f", (monotonic() - started) * 1000)
                request_id.reset(token)
        if research_after is not None:
            await run_request(
                message,
                user_id,
                research_after.question,
                (),
                research_after.context,
                action=(research_after.name, research_after.link) if research_after.link else None,
                research=True,
                already_admitted=True,
                control_cost=budget.estimated_cost_usd + budget.reserved_unknown_cost_usd,
            )

    @router.message()
    async def unsupported_message(message: Message) -> None:
        if (
            message.forum_topic_created
            or message.forum_topic_closed
            or message.forum_topic_reopened
        ):
            return
        caption = (message.caption or "").strip()
        if message.chat.type != "private" and not (
            is_addressed_to_bot(
                caption,
                settings.telegram_bot_username,
                message.caption_entities,
            )
            or _is_reply_to_bot(message, settings.telegram_bot_username)
        ):
            return

        await message.answer(
            ui(
                language_for(message),
                UNSUPPORTED_MESSAGE_TEXT,
                "I can't read this message type. Send your question as text.",
            ),
            reply_parameters=_reply_parameters_for_group(message),
        )

    return router


async def _process_message(
    message: Message,
    user_text: str,
    reply: ReplyParameters | None,
    settings: Settings,
    assistant: AssistantService,
    budget: RequestBudget,
    notice_reserve: float,
    conversation: Conversation,
    progress: RequestStatus,
    repository: SQLiteMemoryRepository,
    *,
    batch: tuple[Message, ...],
    allow_memory_write: bool,
    reply_context: str | None = None,
    language: str,
    request_instructions: str = "",
    action: tuple[str, LinkedAnswer] | None = None,
    working: WorkingContext | None = None,
    decision: TaskDecision | None = None,
) -> None:
    if any(part.photo for part in batch):
        budget.report(Stage.IMAGE)
    elif any(part.document for part in batch):
        budget.report(Stage.DOCUMENT)
    attachments: list[LLMInputAttachment] = []
    rejected: list[str] = []
    remaining = settings.max_attachment_bytes
    try:
        for index, part in enumerate(batch, 1):
            if not (part.document or part.photo):
                continue
            if len(attachments) >= settings.max_attachments:
                rejected.append(
                    ui(
                        language,
                        f"Вложение {index} — превышен лимит количества",
                        f"Attachment {index} — attachment count limit reached",
                    )
                )
                continue
            collected, issues = await _collect_input_attachments(
                part,
                settings,
                byte_limit=remaining,
                language=language,
            )
            attachments.extend(collected)
            remaining -= sum(len(item.data) for item in collected)
            rejected.extend(issues)
    except (TelegramAPIError, ValueError) as exc:
        logger.warning("attachment_download_failed error=%s", type(exc).__name__)
        await _notify(
            message,
            ui(
                language,
                "Не удалось скачать вложение. Отправьте его ещё раз.",
                "Could not download the attachment. Send it again.",
            ),
            budget,
            reply,
        )
        return
    if rejected:
        heading = ui(language, "Вложения пропущены.", "Some attachments were skipped.")
        await _notify(message, heading + "\n" + "\n".join(rejected), budget, reply)
        if not attachments:
            return
    if message.voice and settings.enable_voice_messages:
        voice = message.voice
        try:
            if not 0 < voice.duration <= settings.max_voice_duration_seconds or (
                voice.file_size is not None and voice.file_size > settings.max_voice_file_bytes
            ):
                raise AttachmentTooLarge("Voice metadata exceeds configured limits")
            bot = cast(Bot, message.bot)
            data = await _download_file_bytes(bot, voice.file_id, settings.max_voice_file_bytes)
            duration = max(voice_duration(data), voice.duration)
            if duration > settings.max_voice_duration_seconds:
                raise AttachmentTooLarge("Voice exceeds configured duration")
        except ValueError:
            await _notify(
                message,
                ui(
                    language,
                    "Не удалось прочитать запись. Пришлите короткое голосовое сообщение.",
                    "Could not read the recording. Try sending a short voice message.",
                ),
                budget,
                reply,
            )
            return
        transcript = await assistant.transcribe_voice(data, duration, budget)
        del data
        if not transcript:
            await _notify(
                message,
                ui(language, "Речь не удалось распознать.", "No speech could be transcribed."),
                budget,
                reply,
            )
            return
        if normalize_message(message).forwarded or user_text:
            reply_context = "\n\n".join(filter(None, (reply_context, transcript)))
            user_text = user_text or ui(
                language,
                "Кратко перескажи пересланную запись.",
                "Summarize the forwarded recording.",
            )
        else:
            user_text = transcript
    user_text = user_text or ui(
        language,
        DEFAULT_ATTACHMENT_PROMPT,
        "Analyze the attachment and answer based on its contents.",
    )
    prompt_conversation = conversation
    if action and (action[0] == "shorter" or "no_search" in action[1].actions):
        prompt_conversation = replace(conversation, search="off")
    verified_private_text = (
        allow_memory_write
        and settings.enable_long_term_memory
        and message.chat.type == "private"
        and message.from_user is not None
        and not message.from_user.is_bot
        and message.from_user.id == message.chat.id == budget.user_id
        and not (action or attachments or message.voice)
        and len(batch) == 1
        and has_direct_text(message)
    )
    prepared = await assistant.prepare_answer(
        conversation.context_id,
        user_text,
        reply_context=reply_context,
        attachments=attachments,
        budget=budget,
        conversation=prompt_conversation,
        personal_message_id=message.message_id if verified_private_text else None,
        request_instructions=request_instructions,
        working=working,
        decision=decision,
        allow_working_context=(
            not action
            and len(batch) == 1
            and has_direct_text(message)
            and (message.from_user is not None and message.sender_chat is None)
            and strip_bot_addressing(message.text or "", settings.telegram_bot_username)
            == user_text
        ),
    )
    if action and action[0] == "shorter" and action[1].sources and prepared.user_text:
        label = ui(language, "Источники исходного ответа", "Sources from the original answer")
        source_lines = "\n".join(f"- {url}" for _, url in action[1].sources[:8])
        prepared = replace(prepared, text=f"{prepared.text}\n\n{label}\n{source_lines}")
    if not await repository.conversation_is_current(conversation):
        return
    budget.report(Stage.READY)
    await progress.quiesce()
    delivery_start = monotonic()
    try:
        await _deliver(
            message,
            reply,
            settings,
            assistant,
            prepared,
            budget,
            notice_reserve,
            conversation=conversation,
            language=language,
            repository=repository,
            progress=progress,
        )
    finally:
        logger.info("answer_delivery_ms=%.0f", (monotonic() - delivery_start) * 1_000)


def _error_text(exc: Exception, lang: str) -> str:
    if isinstance(exc, BusyError):
        return ui(
            lang,
            "Сейчас слишком много запросов. Попробуйте чуть позже.",
            "Too many requests right now. Try again shortly.",
        )
    if isinstance(exc, RateLimitError):
        return ui(
            lang,
            "Достигнут лимит запросов. Попробуйте позже.",
            "You reached the request limit. Try again later.",
        )
    if isinstance(exc, SpendLimitError):
        return ui(
            lang,
            "Достигнут бюджет запросов. Попробуйте в следующем расчётном периоде.",
            "The request budget has been reached. Try in the next billing period.",
        )
    if isinstance(exc, RequestLimitError):
        return ui(
            lang,
            "Запрос превышает лимит обработки. Сократите его и попробуйте снова.",
            "This request exceeds the processing limit. Shorten it and try again.",
        )
    if isinstance(exc, TimeoutError):
        return ui(
            lang,
            "Время ожидания истекло. Сократите запрос или попробуйте позже.",
            "The request timed out. Shorten it or try again later.",
        )
    if isinstance(exc, APIStatusError):
        if exc.code in QUOTA_ERROR_CODES:
            return ui(
                lang,
                "Провайдер исчерпал квоту. Попробуйте позже.",
                "The provider's quota is exhausted. Try again later.",
            )
        if exc.status_code in {401, 403, 404}:
            return ui(
                lang,
                "Модель недоступна. Сообщите администратору бота.",
                "The model is inaccessible. Contact the bot administrator.",
            )
        if exc.status_code in {400, 422}:
            return ui(
                lang,
                "Модель отклонила запрос или формат вложения.",
                "The model rejected the request or attachment format.",
            )
    if isinstance(exc, WebSearchUnavailable):
        return ui(
            lang,
            "Интернет-проверка сейчас недоступна. Попробуйте позже.",
            "Web verification is temporarily unavailable.",
        )
    if isinstance(exc, (APIConnectionError, APIError, ModelResponseError)):
        return ui(
            lang,
            "Сервис модели временно недоступен. Попробуйте позже.",
            "The model service is temporarily unavailable. Try again later.",
        )
    if isinstance(exc, SQLiteError):
        return ui(
            lang,
            "Память диалога временно недоступна. Попробуйте позже.",
            "Conversation memory is temporarily unavailable. Try again later.",
        )
    if isinstance(exc, TelegramAPIError):
        return ui(
            lang,
            "Не удалось доставить ответ через Telegram. Попробуйте позже.",
            "Telegram could not deliver the answer. Try again later.",
        )
    return ui(
        lang,
        "Не удалось обработать запрос. Попробуйте ещё раз позже.",
        "The request could not be completed. Try again later.",
    )
