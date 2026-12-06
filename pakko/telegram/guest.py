import logging
import re
from collections.abc import Callable
from hashlib import sha256
from sqlite3 import Error as SQLiteError
from time import monotonic
from uuid import uuid4

from aiogram import Bot, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.types import (
    InlineQueryResultArticle,
    InputTextMessageContent,
    LinkPreviewOptions,
    Message,
    User,
)
from openai import APIError

from pakko.analytics import ProductEvent
from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.llm.client import ModelResponseError, WebSearchUnavailable
from pakko.logging import request_id
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.request import RequestBudget, RequestLimitError, RequestSlots
from pakko.search.decision import contains_private_data
from pakko.telegram.formatting import telegram_chunks
from pakko.telegram.triggers import strip_bot_addressing
from pakko.tools.registry import CAPABILITY_QUESTION, describe_capabilities

logger = logging.getLogger(__name__)
_GUEST_SCHEDULING_MENTION = re.compile(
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

UNSUPPORTED = re.compile(
    r"^(?:/|напомни\b|запомни\b|забудь\b|помнишь\b|глубокое исследование\b|"
    r"remind\b|remember\b|forget\b|deep research\b|run code\b|выполни код\b)",
    re.I,
)


def register_guest(
    router: Router,
    settings: Settings,
    assistant: AssistantService,
    repository: SQLiteMemoryRepository,
    slots: RequestSlots,
    allowed_user: Callable[[int | None, User | None, Settings], bool],
) -> None:
    if not settings.enable_guest_mode:
        return

    @router.guest_message()
    async def guest(message: Message, bot: Bot) -> None:
        sender = message.from_user
        query_id = message.guest_query_id
        if (
            not sender
            or sender.id <= 0
            or not query_id
            or len(query_id) > 1024
            or message.chat.type not in {"private", "group", "supergroup"}
            or message.guest_bot_caller_user
            or message.guest_bot_caller_chat
            or (message.via_bot and message.via_bot.is_bot)
            or message.sender_chat
            or message.forward_origin
            # A guest chat ID is in a separate Telegram namespace. Do not authorize
            # guest traffic using the regular chat allowlist.
            or not allowed_user(None, sender, settings)
        ):
            return
        text = strip_bot_addressing(message.text or "", settings.telegram_bot_username).strip()
        if not text or len(text) > min(settings.max_user_message_chars, 2000):
            return
        digest = sha256(query_id.encode()).hexdigest()
        token = request_id.set(uuid4().hex)
        budget = RequestBudget.start(settings, user_id=sender.id)
        budget.operation = "guest"
        budget.deadline = monotonic() + min(
            settings.max_answer_seconds, settings.guest_request_timeout_seconds
        )
        budget.spend_limit_usd = settings.guest_max_cost_usd
        budget.calls_left = min(budget.calls_left, 2)
        budget.retries_left = 0
        budget.tools_left = min(budget.tools_left, 1)
        budget.output_left = min(budget.output_left, 1000)
        budget.stream_responses = False
        namespace = -(1 << 62) + sender.id
        try:
            async with budget.timeout():
                if not await repository.admit_guest(digest, sender.id, settings):
                    return
                await repository.product_event(settings, ProductEvent.GUEST_REQUEST)
                if UNSUPPORTED.match(text):
                    answer = (
                        "Гостевой режим отвечает на текстовые вопросы. "
                        "Откройте личный чат для других действий."
                    )
                else:
                    try:
                        async with (
                            budget.timeout(reserve=1),
                            slots.acquire(namespace, sender.id, budget),
                        ):
                            capabilities = ""
                            if CAPABILITY_QUESTION.search(text) or _GUEST_SCHEDULING_MENTION.search(
                                text
                            ):
                                capabilities = describe_capabilities(
                                    web_search=settings.enable_web_search
                                    and not contains_private_data([text]),
                                    reminders=False,
                                    scheduled_queries=False,
                                    monitoring=False,
                                    long_term_memory=False,
                                    voice_input=False,
                                    documents=False,
                                    deep_research=False,
                                    exact_calculations=settings.enable_exact_tools,
                                )
                            result = await assistant.prepare_answer(
                                namespace,
                                text,
                                budget=budget,
                                stateless=True,
                                request_instructions=capabilities,
                            )
                        answer = result.text
                    except (
                        APIError,
                        RequestLimitError,
                        TimeoutError,
                        ModelResponseError,
                        WebSearchUnavailable,
                    ) as exc:
                        logger.info("guest_generation_failed error=%s", type(exc).__name__)
                        answer = "Сейчас не удалось подготовить гостевой ответ."
                chunks = list(telegram_chunks(answer))
                if not chunks:
                    return
                compact = chunks[0].html
                if len(chunks) > 1:
                    compact += "\n\nГостевой ответ сокращён."
                await bot.answer_guest_query(
                    guest_query_id=query_id,
                    result=InlineQueryResultArticle(
                        id=digest[:32],
                        title="Пакко",
                        input_message_content=InputTextMessageContent(
                            message_text=compact,
                            parse_mode="HTML",
                            link_preview_options=LinkPreviewOptions(is_disabled=True),
                        ),
                    ),
                )
                logger.info("guest_reply_delivered")
                await repository.product_event(settings, ProductEvent.GUEST_SENT)
        except (SQLiteError, TimeoutError, TelegramAPIError) as exc:
            logger.info("guest_failed error=%s", type(exc).__name__)
        finally:
            request_id.reset(token)
