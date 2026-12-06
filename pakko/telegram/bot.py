import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from sqlite3 import Error as SQLiteError
from typing import Any

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramAPIError
from aiogram.methods import GetUpdates, TelegramMethod

from pakko.analytics import ProductEvent
from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.llm import OpenAIResponsesClient
from pakko.memory import MemoryService, SQLiteMemoryRepository
from pakko.request import RequestSlots
from pakko.scheduling import Lease, ReminderService
from pakko.summarization import SummarizationService
from pakko.telegram.commands import set_commands
from pakko.telegram.handlers import build_router
from pakko.telegram.reminders import deliver_reminder

logger = logging.getLogger(__name__)


async def run_bot(settings: Settings) -> None:
    repository = SQLiteMemoryRepository(
        settings.database_path, settings.sqlite_busy_timeout_seconds
    )
    await repository.init()
    await repository.product_event(settings, ProductEvent.STARTUP)

    slots = RequestSlots(settings)
    llm = OpenAIResponsesClient(settings, repository)
    memory = MemoryService(settings, repository)
    summarization = SummarizationService(settings, repository, llm)
    assistant = AssistantService(settings, memory, llm, summarization)
    reminders = ReminderService(settings, repository)
    dispatcher = Dispatcher()
    dispatcher.include_router(build_router(settings, assistant, repository, slots))
    heartbeat = settings.healthcheck_path

    async def record_poll(
        make_request: Callable[[Bot, TelegramMethod[Any]], Awaitable[Any]],
        bot: Bot,
        method: TelegramMethod[Any],
    ) -> Any:
        response = await make_request(bot, method)
        if isinstance(method, GetUpdates) and heartbeat:
            try:
                await asyncio.to_thread(heartbeat.write_text, "polling", encoding="ascii")
            except OSError:
                logger.warning("healthcheck_write_failed")
        return response

    async def periodic_cleanup() -> None:
        while True:
            try:
                with slots.pause_admission() as active_chats:
                    await repository.cleanup(settings, active_chats)
            except SQLiteError as exc:
                logger.warning("cleanup_failed error=%s", type(exc).__name__)
            await asyncio.sleep(settings.cleanup_interval_seconds)

    async def poll() -> None:
        async with Bot(
            token=settings.telegram_bot_token.get_secret_value(),
            default=DefaultBotProperties(
                parse_mode=ParseMode.HTML,
                link_preview_is_disabled=True,
            ),
        ) as bot:
            if heartbeat:
                bot.session.middleware(record_poll)
            try:
                async with asyncio.timeout(5):
                    await set_commands(bot, settings)
                    if settings.enable_guest_mode:
                        logger.info(
                            "telegram_guest_capability supported=%s",
                            bool((await bot.me()).supports_guest_queries),
                        )
            except (TimeoutError, TelegramAPIError) as exc:
                logger.warning("telegram_command_registration_failed error=%s", type(exc).__name__)

            async def deliver(lease: Lease) -> None:
                await deliver_reminder(bot, reminders, lease, assistant=assistant)

            async with asyncio.TaskGroup() as services:
                worker = (
                    services.create_task(reminders.run(deliver), name="reminders")
                    if settings.enable_reminders
                    else None
                )
                try:
                    await dispatcher.start_polling(
                        bot,
                        allowed_updates=dispatcher.resolve_used_update_types(),
                        close_bot_session=False,
                        tasks_concurrency_limit=settings.max_concurrent_requests
                        + settings.max_pending_requests
                        + 4,
                        tasks_shutdown_timeout=settings.shutdown_timeout_seconds,
                    )
                finally:
                    if worker:
                        worker.cancel()

    try:
        if heartbeat:
            await asyncio.to_thread(heartbeat.write_text, "starting", encoding="ascii")
        async with asyncio.TaskGroup() as services:
            summary_worker = services.create_task(summarization.run(), name="summarization")
            cleanup_worker = services.create_task(periodic_cleanup(), name="retention")
            memory_worker = (
                services.create_task(assistant.memory_extractor.run(), name="memory-extraction")
                if assistant.memory_extractor
                else None
            )
            try:
                await poll()
            finally:
                slots.stop()
                summary_worker.cancel()
                cleanup_worker.cancel()
                if memory_worker:
                    memory_worker.cancel()
    finally:
        if heartbeat:
            with suppress(OSError):
                await asyncio.to_thread(heartbeat.write_text, "stopped", encoding="ascii")
        async with asyncio.timeout(settings.shutdown_timeout_seconds):
            await llm.close()
