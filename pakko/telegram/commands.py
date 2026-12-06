import logging
from collections.abc import Awaitable, Callable

from aiogram import Bot, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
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

from pakko.config import Settings
from pakko.memory.repository import Conversation, SQLiteMemoryRepository
from pakko.telegram.localization import profile_language, ui

logger = logging.getLogger(__name__)
COMMANDS = (
    ("start", "Возможности Пакко", "Meet Pakko"),
    ("help", "Помощь и примеры", "Help and examples"),
    ("new", "Начать новый диалог", "Start a new conversation"),
    ("clear", "Очистить текущий диалог", "Clear the current conversation"),
    ("stop", "Остановить свой запрос", "Stop your request"),
    ("settings", "Настройки диалога", "Conversation settings"),
    ("status", "Состояние диалога", "Conversation status"),
    ("sources", "Источники последнего ответа", "Sources for the last answer"),
    ("research", "Глубокое исследование", "Deep Research"),
    ("timezone", "Часовой пояс диалога", "Conversation timezone"),
    ("privacy", "Как хранятся данные", "How data is stored"),
    ("memory", "Долговременная память", "Long-term memory"),
    ("remember", "Сохранить факт или настройку", "Save a fact or preference"),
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
PREFERENCES: dict[str, tuple[str, str | int | None, str, str]] = {
    "da": ("detail", "auto", "Авто", "Auto"),
    "db": ("detail", "brief", "Кратко", "Brief"),
    "dd": ("detail", "detailed", "Подробно", "Detailed"),
    "wa": ("search", "auto", "Поиск авто", "Search auto"),
    "wy": ("search", "always", "Поиск всегда", "Always search"),
    "wn": ("search", "off", "Без поиска", "No search"),
    "td": ("ttl_seconds", None, "По умолчанию", "Default"),
    "t0": ("ttl_seconds", 0, "Приватный", "Private"),
    "tm": ("ttl_seconds", 600, "10 минут", "10 minutes"),
    "th": ("ttl_seconds", 3600, "1 час", "1 hour"),
    "tt": ("ttl_seconds", 86400, "24 часа", "24 hours"),
    "lr": ("language", "ru", "Русский", "Русский"),
    "le": ("language", "en", "English", "English"),
    "sy": ("streaming", 1, "Статусы вкл.", "Progress on"),
    "sn": ("streaming", 0, "Статусы выкл.", "Progress off"),
    "ry": ("rich", 1, "Rich вкл.", "Rich on"),
    "rn": ("rich", 0, "Rich выкл.", "Rich off"),
}
PREFERENCE_ROWS = (
    ("da", "db", "dd"),
    ("wa", "wy", "wn"),
    ("td", "t0"),
    ("tm", "th", "tt"),
    ("sy", "sn"),
    ("ry", "rn"),
    ("lr", "le"),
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
                if name != "reminders"
                or (settings.enable_reminders and isinstance(scope, BotCommandScopeAllPrivateChats))
                if name != "research"
                or (settings.enable_deep_research and settings.enable_web_search)
            ]
            await bot.set_my_commands(commands, scope=scope, language_code=language)


def _enabled(key: str, settings: Settings) -> bool:
    if key in {"wa", "wy"}:
        return settings.enable_web_search
    if key in {"tm", "th", "tt"}:
        ttl = PREFERENCES[key][1]
        assert isinstance(ttl, int)
        return ttl <= settings.max_context_ttl_seconds
    if key in {"sy", "sn"}:
        return settings.telegram_streaming_mode != "off"
    if key in {"ry", "rn"}:
        return settings.telegram_rich_messages
    return True


def _keyboard(
    conversation: Conversation, language: str, settings: Settings
) -> InlineKeyboardMarkup:
    rows = []
    for keys in PREFERENCE_ROWS:
        row = []
        for key in keys:
            if not _enabled(key, settings):
                continue
            name, value, ru, en = PREFERENCES[key]
            mark = "✓ " if getattr(conversation, name) == value else ""
            row.append(
                InlineKeyboardButton(text=mark + ui(language, ru, en), callback_data=f"prefs:{key}")
            )
        if row:
            rows.append(row)
    return InlineKeyboardMarkup(inline_keyboard=rows)


def register_commands(
    router: Router,
    settings: Settings,
    repository: SQLiteMemoryRepository,
    conversation_for: Callable[[Message, int | None], Awaitable[Conversation]],
    can_manage: Callable[[Message, int | None], Awaitable[bool]],
    allowed_user: Callable[[CallbackQuery], bool],
) -> None:
    @router.message(Command("start", "help"))
    async def guide(message: Message, command: CommandObject) -> None:
        conversation = await conversation_for(message, None)
        language = conversation.language or profile_language(
            message.from_user.language_code if message.from_user else None,
            settings.default_ui_language,
        )
        text = ui(
            language,
            "Пакко помогает искать информацию, проверять факты и анализировать файлы. "
            "Пришлите вопрос, фото, PDF, текстовый файл или публикацию. "
            "Начните новый диалог с /new.",
            "Pakko searches for information, checks facts, and analyzes files. "
            "Send a question, photo, PDF, text file or forwarded post. "
            "Start a fresh conversation with /new.",
        )
        if settings.enable_voice_messages:
            text += ui(
                language, " Можно отправить голосовое сообщение.", " You can send a voice message."
            )
        if settings.enable_media_groups:
            text += ui(language, " Можно отправить альбом.", " You can send an album.")
        if settings.enable_web_search:
            text += ui(
                language,
                " Пакко ищет в интернете, когда это нужно для ответа.",
                " Pakko searches the web when the answer calls for it.",
            )
        if command.command == "help":
            text += "\n\n" + "\n".join(
                f"/{name} — {ui(language, ru, en)}"
                for name, ru, en in COMMANDS
                if name != "sources" or settings.enable_answer_actions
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
        lang = conversation.language or profile_language(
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
                "Напоминания хранят текст и расписание, управляются через /reminders. "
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
                "Reminders store their text and schedule and can be managed in /reminders. "
                "OpenAI receives request content and any allowed search queries. "
                "Provider retention follows its policies. Pakko keeps quota and cost metadata.",
            ),
            parse_mode=None,
        )

    @router.message(Command("settings"))
    async def preferences(message: Message) -> None:
        conversation = await conversation_for(message, None)
        lang = conversation.language or profile_language(
            message.from_user.language_code if message.from_user else None,
            settings.default_ui_language,
        )
        if not await can_manage(message, None):
            await message.answer(
                ui(
                    lang,
                    "Настройки темы меняет администратор.",
                    "A chat admin manages these settings.",
                )
            )
            return
        await message.answer(
            ui(lang, "Настройки текущего диалога", "Current conversation settings"),
            reply_markup=_keyboard(conversation, lang, settings),
            parse_mode=None,
        )

    @router.callback_query(lambda query: bool(query.data and query.data.startswith("prefs:")))
    async def preference(query: CallbackQuery) -> None:
        message = query.message
        key = (query.data or "").removeprefix("prefs:")
        if not isinstance(message, Message) or not allowed_user(query) or key not in PREFERENCES:
            await query.answer()
            return
        lang = profile_language(query.from_user.language_code, settings.default_ui_language)
        if not _enabled(key, settings) or not await can_manage(message, query.from_user.id):
            await query.answer(ui(lang, "Настройка недоступна.", "This setting is unavailable."))
            return
        await query.answer()
        conversation = await conversation_for(message, query.from_user.id)
        name, value, _, _ = PREFERENCES[key]
        if not await repository.set_conversation_preference(conversation, name, value):
            return
        current = await conversation_for(message, query.from_user.id)
        try:
            await message.edit_text(
                ui(
                    current.language or lang,
                    "Настройки текущего диалога",
                    "Current conversation settings",
                ),
                reply_markup=_keyboard(current, current.language or lang, settings),
                parse_mode=None,
            )
        except TelegramAPIError as exc:
            logger.debug("preferences_edit_failed error=%s", type(exc).__name__)

    @router.message(Command("new"))
    async def new(message: Message) -> None:
        conversation = await conversation_for(message, None)
        lang = conversation.language or profile_language(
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
        bot = message.bot
        title = ui(lang, "Новый диалог", "New conversation")
        if settings.enable_private_topics and message.chat.type == "private" and bot is not None:
            claimed = await repository.claim_message(
                message.chat.id, message.message_id, settings.dedup_retention_seconds
            )
            if not claimed:
                return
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
                return
        else:
            claimed = False
        if await repository.new_conversation(
            conversation,
            message_id=0 if claimed else message.message_id,
            dedup_seconds=settings.dedup_retention_seconds,
        ):
            await message.answer(title, parse_mode=None)
