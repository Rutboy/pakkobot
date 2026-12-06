import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from html import escape
from sqlite3 import Error as SQLiteError
from urllib.parse import urlsplit
from uuid import uuid4
from weakref import WeakValueDictionary

from aiogram import Router
from aiogram.exceptions import ClientDecodeError, TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command
from aiogram.types import (
    CallbackQuery,
    EphemeralMessageParameters,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from pakko.analytics import ProductEvent
from pakko.assistant.service import PreparedAnswer
from pakko.config import Settings
from pakko.llm.evidence import source_url
from pakko.llm.prompts import PROMPT_REVISION
from pakko.memory.repository import AnswerLink, Conversation, LinkedAnswer, SQLiteMemoryRepository
from pakko.search.decision import SearchPolicy, TaskType
from pakko.telegram.localization import profile_language, ui

_CALLBACK = re.compile(
    r"a:(sources|consulted|more|shorter|recheck|research|export|helpful|error):([a-f0-9]{32})"
)
logger = logging.getLogger(__name__)
LABELS = {
    "sources": ("Источники", "Sources"),
    "consulted": ("Просмотренные страницы", "Pages consulted"),
    "more": ("Подробнее", "More detail"),
    "shorter": ("Короче", "Shorter"),
    "recheck": ("Перепроверить", "Check again"),
    "research": ("Исследовать глубже", "Research further"),
    "export": ("Скачать отчёт", "Download report"),
    "helpful": ("Полезно", "Helpful"),
    "error": ("Есть ошибка", "There’s an error"),
}
ACTION_ROWS = (
    ("sources", "consulted"),
    ("more", "shorter"),
    ("recheck",),
    ("research", "export"),
    ("helpful", "error"),
)
ICONS = {"sources": "📚", "recheck": "🔄", "helpful": "👍", "error": "👎"}
FOLLOW_UP = {
    "more": "Дополни предыдущий ответ существенными деталями. Соблюдай исходные ограничения.",
    "shorter": "Сократи предыдущий ответ без веб-поиска. Сохрани ключевые выводы и оговорки.",
    "recheck": (
        "Перепроверь существенные утверждения предыдущего ответа. "
        "Укажи найденные расхождения и границы проведённой проверки."
    ),
}


def build_link(
    answer: PreparedAnswer,
    conversation: Conversation,
    settings: Settings,
    user_id: int,
    message_ids: tuple[int, ...],
) -> AnswerLink | None:
    assessment = answer.assessment
    if (
        conversation.private
        or not answer.user_text
        or not assessment
        or (
            not assessment.technically_complete
            and not (answer.research and answer.evidence.sources)
        )
    ):
        return None
    cited = {
        url: source.title or source.domain
        for source in answer.evidence.sources
        if (url := source_url(source.url)) and len(url) <= 2048
    }
    sources = tuple((title, url) for url, title in cited.items())
    consulted = tuple(
        (source.title or source.domain, source.url)
        for source in answer.evidence.consulted_sources
        if (url := source_url(source.url)) and url not in cited and len(url) <= 2048
    )[:20]
    actions = []
    if settings.enable_answer_actions:
        if sources:
            actions.append("sources")
        if consulted:
            actions.append("consulted")
        if len(answer.text) >= 180:
            actions.append("more")
        if len(answer.text) >= 700:
            actions.append("shorter")
        if answer.task in {TaskType.RESEARCH, TaskType.COMPARISON, TaskType.FACTUAL}:
            actions.append("recheck")
        if (
            settings.enable_deep_research
            and settings.enable_web_search
            and conversation.search != "off"
            and answer.search_policy != SearchPolicy.DISABLED
            and 180 <= len(answer.text)
            and answer.task in {TaskType.RESEARCH, TaskType.COMPARISON, TaskType.FACTUAL}
            and not answer.research
            and "[Attachments:" not in answer.user_text
        ):
            actions.append("research")
        if answer.research:
            actions.append("export")
    if settings.enable_feedback and len(answer.text) >= 100:
        actions.extend(("helpful", "error"))
    if not actions and not settings.enable_answer_actions:
        return None
    # Encode the original search decision as applicability, independently from user preferences.
    if answer.search_policy == SearchPolicy.DISABLED:
        actions.append("no_search")
    elif sources and assessment.search_executed and not answer.evidence.user_urls:
        actions.append("public_recheck")
    ttl = conversation.effective_ttl(settings)
    return AnswerLink(
        uuid4().hex,
        conversation.telegram_chat_id,
        conversation.thread_id,
        user_id,
        message_ids,
        tuple(actions),
        sources,
        consulted,
        min(ttl, settings.answer_action_ttl_seconds, settings.message_retention_seconds),
        answer.model,
        PROMPT_REVISION,
        "deep_research" if answer.research else str(answer.task or ""),
        assessment.search_executed,
        bool(assessment.review_calls),
    )


def inline_button(
    text: str, callback_data: str, *, style: str | None = None
) -> InlineKeyboardButton:
    if style and "style" in InlineKeyboardButton.model_fields:
        return InlineKeyboardButton(text=text, callback_data=callback_data, style=style)
    return InlineKeyboardButton(text=text, callback_data=callback_data)


def action_keyboard(
    link: AnswerLink | LinkedAnswer, language: str, *, rating: str | None = None
) -> InlineKeyboardMarkup:
    rows = []
    for group in ACTION_ROWS:
        row = []
        for name in group:
            if name not in link.actions:
                continue
            label = ui(language, *LABELS[name])
            icon = ICONS.get(name)
            style = None
            if name == "sources":
                label += f" ({len(link.sources)})"
                style = "primary"
            elif name == rating and name in {"helpful", "error"}:
                icon = "✓"
                style = "success" if name == "helpful" else "danger"
            if icon:
                label = f"{icon} {label}"
            row.append(inline_button(label, f"a:{name}:{link.link_id}", style=style))
        if row:
            rows.append(row)
    return InlineKeyboardMarkup(inline_keyboard=rows)


async def send_sources(
    message: Message,
    linked: LinkedAnswer | None,
    language: str,
    user_id: int,
    *,
    consulted: bool = False,
    callback_id: str | None = None,
) -> None:
    entries = (linked.consulted if consulted else linked.sources) if linked else ()
    heading = (
        ui(language, "Просмотренные страницы", "Pages consulted")
        if consulted
        else ui(language, "Процитированные источники", "Cited sources")
    )
    chunks = (
        [heading]
        if entries
        else [ui(language, "Нет доступных источников.", "No sources are available.")]
    )
    for index, (title, url) in enumerate(entries, 1):
        name = escape(" ".join(title.split())[:180])
        domain = escape(urlsplit(url).hostname or "")
        row = f'{index}. <a href="{escape(url, quote=True)}">{name}</a> · {domain}'
        if len(chunks[-1]) + len(row) > 3500:
            chunks.append(heading)
        chunks[-1] += "\n" + row
    private = message.chat.type == "private"
    parameters = (
        None
        if private
        else EphemeralMessageParameters(
            receiver_user_id=user_id,
            callback_query_id=callback_id,
        )
    )
    try:
        for chunk in chunks:
            await message.answer(chunk, parse_mode="HTML", ephemeral_message_parameters=parameters)
    except TelegramAPIError:
        if private:
            raise
        # A group delivery failure must never fall back to publishing sources.
        await message.answer(
            ui(
                language,
                "Не удалось показать источники лично.",
                "Could not show sources privately.",
            ),
            parse_mode=None,
        )


def register_actions(
    router: Router,
    settings: Settings,
    repository: SQLiteMemoryRepository,
    conversation_for: Callable[[Message, int | None], Awaitable[Conversation]],
    allowed_user: Callable[[CallbackQuery], bool],
    follow_up: Callable[[Message, int, str, LinkedAnswer], Awaitable[None]],
) -> None:
    # Keep the write, read and edit ordered for each private answer, including
    # when Telegram is slow to apply an earlier edit.
    feedback_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    @router.message(Command("sources"))
    async def sources(message: Message) -> None:
        route = await conversation_for(message, None)
        user = message.from_user
        lang = route.ui_language or profile_language(
            user.language_code if user else None, settings.default_ui_language
        )
        link = (
            await repository.answer_link(route.context_id, user.id)
            if user and settings.enable_answer_actions and not route.private
            else None
        )
        if user:
            await send_sources(message, link, lang, user.id)

    @router.callback_query(lambda query: bool(query.data and query.data.startswith("a:")))
    async def action(query: CallbackQuery) -> None:
        match = _CALLBACK.fullmatch(query.data or "")
        message = query.message
        if not match or not allowed_user(query) or not isinstance(message, Message):
            await query.answer()
            return
        name, link_id = match.groups()
        if message.chat.type == "private" and name in {"helpful", "error"}:
            async with feedback_locks.setdefault(link_id, asyncio.Lock()):
                await handle_action(query, message, name, link_id)
        else:
            await handle_action(query, message, name, link_id)

    async def handle_action(
        query: CallbackQuery, message: Message, name: str, link_id: str
    ) -> None:
        user_id = query.from_user.id
        try:
            route = await conversation_for(message, user_id)
        except SQLiteError as exc:
            logger.warning("answer_action_lookup_failed error=%s", type(exc).__name__)
            lang = profile_language(query.from_user.language_code, settings.default_ui_language)
            await query.answer(ui(lang, "Действие недоступно.", "This action is unavailable."))
            return
        lang = route.ui_language or profile_language(
            query.from_user.language_code,
            settings.default_ui_language,
        )
        unavailable = ui(lang, "Действие больше недоступно.", "This action is no longer available.")
        if name in {"helpful", "error"}:
            if not settings.enable_feedback:
                await query.answer(unavailable)
                return
            address = (message.chat.id, message.message_thread_id or 0, message.message_id)
            rated = False
            try:
                private = message.chat.type == "private"
                if not private or not route.private:
                    rated = await repository.rate_answer(link_id, user_id, name, address=address)
                if rated and private:
                    linked = await repository.answer_link(
                        route.context_id,
                        user_id,
                        link_id=link_id,
                        message_id=message.message_id,
                    )
                    if linked and linked.rating and await repository.conversation_is_current(route):
                        async with asyncio.timeout(1):
                            await message.edit_reply_markup(
                                reply_markup=action_keyboard(linked, lang, rating=linked.rating)
                            )
            except (SQLiteError, TimeoutError, TelegramAPIError, ClientDecodeError) as exc:
                if not (
                    isinstance(exc, TelegramBadRequest) and "message is not modified" in exc.message
                ):
                    logger.info("answer_feedback_update_failed error=%s", type(exc).__name__)
                if not rated:
                    unavailable = ui(
                        lang, "Не удалось сохранить оценку.", "Could not save feedback."
                    )
            if rated:
                logger.info("answer_feedback rating=%s", name)
                await repository.product_event(settings, ProductEvent.RATING)
            await query.answer(
                ui(lang, "Оценка сохранена.", "Feedback saved.") if rated else unavailable
            )
            return
        link = (
            await repository.answer_link(
                route.context_id, user_id, link_id=link_id, message_id=message.message_id
            )
            if settings.enable_answer_actions and not route.private
            else None
        )
        if link is None or name not in link.actions:
            await query.answer(unavailable)
            return
        await query.answer(
            ui(lang, "Действие запрошено.", "Action requested.") if name in FOLLOW_UP else None
        )
        logger.info("answer_action kind=%s", name)
        if name in {"sources", "consulted"}:
            await send_sources(
                message,
                link,
                lang,
                user_id,
                consulted=name == "consulted",
                callback_id=query.id,
            )
        else:
            await follow_up(message, user_id, name, link)
