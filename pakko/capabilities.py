from pakko.config import Settings
from pakko.memory.repository import Conversation
from pakko.scheduling import ReminderService

CAPABILITY_LABELS = {
    "documents": ("Анализ фото и файлов", "Photo and file analysis"),
    "web_search": ("Веб-поиск и проверка фактов", "Web search and fact-checking"),
    "conversation_settings": ("Настройки текущего диалога", "Conversation settings"),
    "personal_settings": ("Личные настройки", "Personal settings"),
    "reminders": ("Напоминания", "Reminders"),
    "scheduled_queries": (
        "Регулярные запросы с подтверждением",
        "Recurring requests with confirmation",
    ),
    "news_digests": (
        "Регулярные новостные дайджесты с подтверждением",
        "News digests with confirmation",
    ),
    "monitoring": (
        "Мониторинг публичных событий с подтверждением",
        "Public monitoring with confirmation",
    ),
    "long_term_memory": ("Долговременная память по согласию", "Opt-in long-term memory"),
    "answer_actions": (
        "Источники и экспорт сохранённых ответов",
        "Sources and saved answer export",
    ),
    "voice_input": ("Голосовые сообщения", "Voice messages"),
    "structured_document_analysis": ("Анализ таблиц Excel", "Excel analysis"),
    "deep_research": ("Глубокое исследование", "Deep Research"),
    "exact_calculations": ("Точные расчёты", "Exact calculations"),
}


def visible_capabilities(
    settings: Settings,
    tasks: ReminderService,
    route: Conversation,
    owner: int | None,
    *,
    public_request: bool = True,
) -> dict[str, bool]:
    web = public_request and settings.enable_web_search and route.search != "off"
    personal = owner is not None and not route.private
    scheduled = owner is not None and personal and tasks.allowed(owner)
    return {
        "documents": True,
        "web_search": web,
        "conversation_settings": True,
        "personal_settings": owner is not None,
        "reminders": scheduled,
        "scheduled_queries": scheduled and tasks.kind_allowed("query"),
        "news_digests": scheduled and web and tasks.kind_allowed("query", needs_web=True),
        "monitoring": scheduled and web and tasks.kind_allowed("monitor"),
        "long_term_memory": personal and settings.enable_long_term_memory,
        "answer_actions": not route.private and settings.enable_answer_actions,
        "voice_input": settings.enable_voice_messages,
        "structured_document_analysis": settings.enable_structured_documents,
        "deep_research": web and settings.enable_deep_research,
        "exact_calculations": settings.enable_exact_tools,
    }
