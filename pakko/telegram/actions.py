import logging
import re
from collections.abc import Awaitable, Callable
from html import escape
from urllib.parse import urlsplit
from uuid import uuid4

from aiogram import Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command
from aiogram.types import (
    CallbackQuery,
    EphemeralMessageParameters,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from pakko.assistant.service import PreparedAnswer
from pakko.config import Settings
from pakko.llm.evidence import source_url
from pakko.memory.repository import AnswerLink, Conversation, LinkedAnswer, SQLiteMemoryRepository
from pakko.search.decision import SearchPolicy, TaskType
from pakko.telegram.localization import profile_language, ui

_CALLBACK = re.compile(r"a:(sources|consulted|more|shorter|recheck|helpful|error):([a-f0-9]{32})")
logger = logging.getLogger(__name__)
LABELS = {
    "sources": ("Источники", "Sources"),
    "consulted": ("Просмотренные страницы", "Pages consulted"),
    "more": ("Подробнее", "More detail"),
    "shorter": ("Короче", "Shorter"),
    "recheck": ("Перепроверить", "Check again"),
    "helpful": ("Полезно", "Helpful"),
    "error": ("Есть ошибка", "There’s an error"),
}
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
        or not assessment.technically_complete
    ):
        return None
    sources = tuple(
        (source.title or source.domain, source.url)
        for source in answer.evidence.sources
        if source_url(source.url) and len(source.url) <= 2048
    )[:20]
    cited_urls = {url for _, url in sources}
    consulted = tuple(
        (source.title or source.domain, source.url)
        for source in answer.evidence.consulted_sources
        if source.url not in cited_urls and source_url(source.url) and len(source.url) <= 2048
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
    if settings.enable_feedback and len(answer.text) >= 100:
        actions.extend(("helpful", "error"))
    if not actions:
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
        settings.prompt_version,
        str(answer.task or ""),
        assessment.search_executed,
        bool(assessment.review_calls),
    )


def action_keyboard(link: AnswerLink, language: str) -> InlineKeyboardMarkup:
    buttons = []
    for name in link.actions:
        if name not in LABELS:
            continue
        label = ui(language, *LABELS[name])
        if name == "sources":
            label += f" ({len(link.sources)})"
        buttons.append(InlineKeyboardButton(text=label, callback_data=f"a:{name}:{link.link_id}"))
    return InlineKeyboardMarkup(
        inline_keyboard=[buttons[i : i + 2] for i in range(0, len(buttons), 2)]
    )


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
    @router.message(Command("sources"))
    async def sources(message: Message) -> None:
        route = await conversation_for(message, None)
        user = message.from_user
        lang = route.language or profile_language(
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
        user_id = query.from_user.id
        route = await conversation_for(message, user_id)
        lang = route.language or profile_language(
            query.from_user.language_code,
            settings.default_ui_language,
        )
        unavailable = ui(lang, "Действие больше недоступно.", "This action is no longer available.")
        if name in {"helpful", "error"}:
            rated = settings.enable_feedback and await repository.rate_answer(
                link_id,
                user_id,
                name,
                address=(message.chat.id, message.message_thread_id or 0, message.message_id),
            )
            await query.answer(
                ui(lang, "Оценка сохранена.", "Feedback saved.") if rated else unavailable
            )
            if rated:
                logger.info("answer_feedback rating=%s", name)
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
        await query.answer()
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
