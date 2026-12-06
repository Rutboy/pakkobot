import logging
from collections.abc import Awaitable, Callable

from aiogram import Bot, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BotCommand,
    BotCommandScopeAllGroupChats,
    BotCommandScopeAllPrivateChats,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from pakko.capabilities import visible_capabilities
from pakko.config import Settings
from pakko.memory.repository import Conversation, SQLiteMemoryRepository
from pakko.scheduling import ReminderService
from pakko.telegram.localization import profile_language, ui
from pakko.telegram.personal_memory import private_owner

logger = logging.getLogger(__name__)
COMMANDS = (
    ("start", "Возможности Пакко", "Meet Pakko"),
    ("help", "Помощь и примеры", "Help and examples"),
    ("new", "Начать новый диалог", "Start a new conversation"),
    ("clear", "Очистить текущий диалог", "Clear the current conversation"),
    ("stop", "Остановить свой запрос", "Stop your request"),
    ("settings", "Настройки Пакко", "Pakko settings"),
    ("status", "Состояние диалога", "Conversation status"),
    ("sources", "Источники последнего ответа", "Sources for the last answer"),
    ("research", "Глубокое исследование", "Deep Research"),
    ("timezone", "Часовой пояс", "Timezone"),
    ("privacy", "Как хранятся данные", "How data is stored"),
    ("memory", "Долговременная память", "Long-term memory"),
    ("remember", "Сохранить факт или настройку", "Save a fact or preference"),
    ("tasks", "Запланированные задачи", "Scheduled tasks"),
    ("reminders", "Напоминания", "Reminders"),
)
EXAMPLES = (
    ("Проверить факт", "Check a fact", "Пакко, проверь утверждение: …", "Pakko, fact-check: …"),
    (
        "Найти свежие данные",
        "Find recent data",
        "Пакко, найди свежие данные о …",
        "Pakko, find recent data on …",
    ),
    ("Сравнить варианты", "Compare options", "Пакко, сравни A и B", "Pakko, compare A and B"),
)


async def set_commands(bot: Bot, settings: Settings) -> None:
    for scope in (BotCommandScopeAllPrivateChats(), BotCommandScopeAllGroupChats()):
        for language in ("", "ru", "en"):
            commands = [
                BotCommand(
                    command=name, description=ui(language or settings.default_ui_language, ru, en)
                )
                for name, ru, en in COMMANDS
                if name != "sources" or settings.enable_answer_actions
                if name not in {"memory", "remember"}
                or (
                    settings.enable_long_term_memory
                    and isinstance(scope, BotCommandScopeAllPrivateChats)
                )
                if name not in {"tasks", "reminders"}
                or (settings.enable_reminders and isinstance(scope, BotCommandScopeAllPrivateChats))
                if name != "research"
                or (settings.enable_deep_research and settings.enable_web_search)
            ]
            await bot.set_my_commands(commands, scope=scope, language_code=language)


def register_commands(
    router: Router,
    settings: Settings,
    repository: SQLiteMemoryRepository,
    conversation_for: Callable[[Message, int | None], Awaitable[Conversation]],
    can_manage: Callable[[Message, int | None], Awaitable[bool]],
    allowed_user: Callable[[CallbackQuery], bool],
) -> None:
    tasks = ReminderService(settings, repository)

    @router.message(Command("start", "help"))
    async def guide(message: Message, command: CommandObject) -> None:
        conversation = await conversation_for(message, None)
        language = conversation.ui_language or profile_language(
            message.from_user.language_code if message.from_user else None,
            settings.default_ui_language,
        )
        available = visible_capabilities(settings, tasks, conversation, private_owner(message))
        text = ui(
            language,
            "Пакко помогает искать информацию, проверять факты и анализировать файлы. "
            "Пришлите вопрос, фото, PDF, текстовый файл или публикацию. "
            "Можно сказать «Начнём новый диалог» или «Отвечай подробнее».",
            "Pakko searches for information, checks facts, and analyzes files. "
            "Send a question, photo, PDF, text file or forwarded post. "
            "Try “Start a new conversation” or “Give me more detailed answers in this chat.”",
        )
        if available["voice_input"]:
            text += ui(
                language, " Можно отправить голосовое сообщение.", " You can send a voice message."
            )
        if settings.enable_media_groups:
            text += ui(language, " Можно отправить альбом.", " You can send an album.")
        if available["web_search"]:
            text += ui(
                language,
                " Пакко ищет в интернете, когда это нужно для ответа.",
                " Pakko searches the web when the answer calls for it.",
            )
        if available["personal_settings"]:
            text += ui(
                language,
                " Личные настройки можно менять фразой «Поставь мой часовой пояс как в Москве».",
                " Change personal settings by saying “Set my timezone to London.”",
            )
        if available["reminders"]:
            text += ui(
                language,
                " Можно попросить «Покажи мои задачи» или «Напомни завтра в 10 утра "
                "отправить письмо».",
                " Ask “Show my tasks” or “Remind me tomorrow at 10 AM to send the letter.”",
            )
            if available["news_digests"]:
                text += ui(
                    language,
                    " Можно попросить: «Присылай главные новости ИИ каждый день в 9 утра».",
                    " Try “Send me the main AI news every day at 9 AM.”",
                )
        if available["long_term_memory"]:
            text += ui(
                language,
                " Спросите «Что ты обо мне помнишь?» или попросите включить память.",
                " Ask “What do you remember about me?” or request to turn memory on.",
            )
        if command.command == "help":
            text += "\n\n" + "\n".join(
                f"/{name} — {ui(language, ru, en)}"
                for name, ru, en in COMMANDS
                if name != "sources" or settings.enable_answer_actions
                if name not in {"tasks", "reminders"}
                or (settings.enable_reminders and message.chat.type == "private")
                if name not in {"memory", "remember"}
                or (settings.enable_long_term_memory and message.chat.type == "private")
                if name != "research"
                or (settings.enable_deep_research and settings.enable_web_search)
            )
            text += ui(
                language,
                "\n\nВ группе упомяните бота или ответьте на его сообщение.",
                "\n\nIn a group, mention the bot or reply to one of its messages.",
            )
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text=ui(language, ru, en), callback_data=f"example:{index}")]
                for index, (ru, en, _, _) in enumerate(EXAMPLES)
            ]
        )
        await message.answer(text, parse_mode=None, reply_markup=keyboard)

    @router.callback_query(lambda query: bool(query.data and query.data.startswith("example:")))
    async def example(query: CallbackQuery) -> None:
        key = (query.data or "").removeprefix("example:")
        if allowed_user(query) and key in {"0", "1", "2"}:
            _, _, ru, en = EXAMPLES[int(key)]
            lang = profile_language(query.from_user.language_code, settings.default_ui_language)
            await query.answer(ui(lang, ru, en), show_alert=True)
        else:
            await query.answer()

    @router.message(Command("privacy"))
    async def privacy(message: Message) -> None:
        conversation = await conversation_for(message, None)
        lang = conversation.ui_language or profile_language(
            message.from_user.language_code if message.from_user else None,
            settings.default_ui_language,
        )
        await message.answer(
            ui(
                lang,
                "Пакко хранит историю и резюме для продолжения диалога. "
                f"Предел хранения сообщений — {settings.message_retention_seconds} с, "
                f"резюме — {settings.summary_retention_seconds} с. /clear очищает текущий диалог. "
                "Приватный режим в /settings отключает запись истории и кнопок для новых запросов. "
                "Долговременная память включается отдельно в /memory. В приватном режиме она "
                "не используется и не пополняется. /memory управляет удалением и экспортом. "
                "Задачи хранят текст и расписание, управляются через /tasks. "
                "OpenAI получает данные для обработки и разрешённые поисковые запросы. "
                "Сроки хранения зависят от политики провайдера. "
                "Пакко сохраняет технические сведения о квотах и стоимости.",
                "Pakko keeps messages and summaries so you can continue a conversation. "
                f"Messages can be kept for {settings.message_retention_seconds} seconds and "
                f"summaries for {settings.summary_retention_seconds} seconds. "
                "/clear clears this conversation. "
                "Private mode in /settings disables history and buttons for new requests. "
                "Long-term memory is opt-in in /memory, with export and deletion controls. "
                "Private conversations do not use or add to long-term memory. "
                "Tasks store their text and schedule and can be managed in /tasks. "
                "OpenAI receives request content and any allowed search queries. "
                "Provider retention follows its policies. Pakko keeps quota and cost metadata.",
            ),
            parse_mode=None,
        )

    @router.message(Command("new"))
    async def new(message: Message) -> None:
        conversation = await conversation_for(message, None)
        lang = conversation.ui_language or profile_language(
            message.from_user.language_code if message.from_user else None,
            settings.default_ui_language,
        )
        if not await can_manage(message, None):
            await message.answer(
                ui(
                    lang,
                    "Новый общий диалог создаёт администратор.",
                    "A chat admin can start a new shared conversation.",
                )
            )
            return
        await start_conversation(message, settings, repository, conversation, lang)


async def start_conversation(
    message: Message,
    settings: Settings,
    repository: SQLiteMemoryRepository,
    conversation: Conversation,
    lang: str,
    *,
    admitted: bool = False,
) -> bool:
    bot = message.bot
    title = ui(lang, "Новый диалог", "New conversation")
    if settings.enable_private_topics and message.chat.type == "private" and bot is not None:
        if not admitted and not await repository.claim_message(
            message.chat.id,
            message.message_id,
            settings.dedup_retention_seconds,
        ):
            return False
        admitted = True
        try:
            topic = await bot.create_forum_topic(message.chat.id, title)
        except TelegramBadRequest:
            logger.info("private_topic_unavailable")
        else:
            await repository.open_topic(conversation, topic.message_thread_id)
            await bot.send_message(
                message.chat.id,
                title,
                message_thread_id=topic.message_thread_id,
                parse_mode=None,
            )
            return True
    if not await repository.new_conversation(
        conversation,
        message_id=None if admitted else message.message_id,
        dedup_seconds=settings.dedup_retention_seconds,
    ):
        return False
    await message.answer(title, parse_mode=None)
    return True
