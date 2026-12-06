from pakko.request import Stage

STAGES = {
    Stage.QUEUED: ("Запрос в очереди", "Waiting in the queue"),
    Stage.IMAGE: ("Анализирую изображение", "Analyzing the image"),
    Stage.DOCUMENT: ("Изучаю документ", "Reading the document"),
    Stage.TRANSCRIPTION: ("Распознаю голосовое сообщение", "Transcribing the voice message"),
    Stage.SEARCH: ("Ищу информацию", "Searching the web"),
    Stage.GENERATION: ("Готовлю ответ", "Preparing the answer"),
    Stage.VERIFICATION: ("Проверяю существенные выводы", "Checking the main conclusions"),
    Stage.REVISION: ("Уточняю ответ", "Revising the answer"),
    Stage.RESEARCH_PLAN: ("Планирую исследование", "Planning the research"),
    Stage.RESEARCH_GATHER: ("Собираю доказательства", "Gathering evidence"),
    Stage.RESEARCH_CHECK: ("Проверяю полноту исследования", "Checking research coverage"),
    Stage.RESEARCH_REPORT: ("Готовлю отчёт", "Writing the report"),
    Stage.DATA_ANALYSIS: ("Анализирую данные", "Analyzing the data"),
}


def ui(language: str, ru: str, en: str) -> str:
    return en if language == "en" else ru


def profile_language(code: str | None, default: str) -> str:
    base = (code or "").lower().split("-")[0]
    return base if base in {"ru", "en"} else default


TASK_TEXT = {
    "heading": ("📅 Запланированные задачи", "📅 Scheduled tasks"),
    "reminder": ("Напоминание", "Reminder"),
    "query": ("Регулярный запрос", "Scheduled query"),
    "monitor": ("Мониторинг", "Monitor"),
    "disabled": ("Напоминания отключены на этой установке.", "Reminders are disabled."),
    "kind_disabled": (
        "Задачи этого типа отключены на этой установке.",
        "This task type is disabled on this installation.",
    ),
    "web_disabled": (
        "Задаче нужен веб-поиск, который отключён на этой установке.",
        "This task requires web search, which is disabled on this installation.",
    ),
    "budget_not_configured": (
        "Владелец установки ещё не задал лимиты расходов фоновых задач.",
        "The installation owner hasn't set spending limits for background tasks.",
    ),
    "budget": ("Недостаточно бюджета фоновых задач.", "The background task budget is exhausted."),
    "invalid_spec": (
        "Проверьте текст, местное время и правило повторения.",
        "Check the task text, local time, and recurrence.",
    ),
    "future_date": ("Укажите будущую дату в пределах года.", "Choose a future date within a year."),
    "ambiguous_time": (
        "Укажите однозначное местное время. При переводе часов выберите другое время.",
        "Choose an unambiguous local time. If clocks are changing, choose a different time.",
    ),
    "expiry": ("Дата выходит за срок мониторинга.", "The date is outside the monitoring period."),
    "interval": ("Интервал между проверками слишком короткий.", "The interval is too short."),
    "duplicate": ("Это сообщение уже обработано.", "This message has already been processed."),
    "limit": (
        "Достигнут лимит задач этого типа.",
        "The limit for this task type has been reached.",
    ),
    "private_or_search": (
        "Этот диалог не разрешает сохранение задачи или необходимый веб-поиск.",
        "This conversation disallows task storage or the web search this task needs.",
    ),
    "private": ("Откройте личный чат с Пакко.", "Open a private chat with Pakko."),
    "failure": (
        "Не удалось обработать задачу. Попробуйте ещё раз.",
        "Pakko couldn't process the task. Please try again.",
    ),
    "expired_action": (
        "Действие устарело. Откройте меню снова.",
        "This action has expired. Open the menu again.",
    ),
    "changed": ("Задача изменилась. Откройте /tasks.", "The task changed. Open /tasks."),
    "confirmation": ("Подтвердите задачу кнопкой.", "Use the button to confirm the task."),
    "timezone_prompt": (
        "В каком часовом поясе выполнять задачу? Напишите город или IANA-зону.",
        "Which timezone should the task use? Send a city or an IANA timezone.",
    ),
    "timezone_invalid": (
        "Уточните часовой пояс, например Москва или Europe/Moscow.",
        "Specify a timezone, for example London or Europe/London.",
    ),
    "timezone_set": ("Часовой пояс сохранён: {zone}.", "Timezone saved: {zone}."),
    "timezone": ("Часовой пояс", "Timezone"),
    "no_timezone": ("не указан", "unset"),
    "missing_time": ("В какое точное время выполнять задачу?", "What time should the task run?"),
    "missing_content": ("Что именно нужно сделать?", "What should the task do?"),
    "missing_condition": ("При каком условии уведомить вас?", "When should Pakko notify you?"),
    "missing_schedule": (
        "Как часто и в какое время выполнять задачу?",
        "How often and at what time should the task run?",
    ),
    "missing_target": ("Выберите задачу из списка.", "Select the task from the list."),
    "missing_date": ("В какой день выполнить задачу?", "On what day should the task run?"),
    "create": ("✓ Создать задачу", "✓ Create task"),
    "create_prompt": (
        "Напишите, что сделать и когда. Например: «Каждый день в 9 утра присылай новости ИИ».",
        "Describe what to do and when. For example, “Send me AI news every day at 9 AM.”",
    ),
    "edit": ("Изменить", "Edit"),
    "edit_prompt": (
        "Когда выполнять задачу? Например: «По понедельникам в 09:00».",
        "When should the task run? For example, “Mondays at 9 AM.”",
    ),
    "save": ("✓ Сохранить изменения", "✓ Save changes"),
    "discard": ("Отмена", "Cancel"),
    "draft_discarded": ("Черновик задачи закрыт.", "Task draft closed."),
    "delete": ("Удалить", "Delete"),
    "delete_prompt": ("Удалить задачу «{title}»?", "Delete “{title}”?"),
    "deleted": ("Задача удалена.", "Task deleted."),
    "pause": ("Приостановить", "Pause"),
    "resume": ("Возобновить", "Resume"),
    "back": ("← Мои задачи", "← My tasks"),
    "list": ("Мои задачи", "My tasks"),
    "active": ("Активные задачи", "Active tasks"),
    "next": ("Следующее выполнение", "Next run"),
    "last": ("Последняя проверка", "Last check"),
    "condition": ("Условие уведомления", "Notification condition"),
    "limits": ("Лимиты расходов", "Spending limits"),
    "budget_values": (
        "${run:g} за запуск, ${day:g} в сутки на установку",
        "${run:g} per run, ${day:g} per day across this installation",
    ),
    "period": ("Срок действия", "Runs through"),
    "ongoing": ("до приостановки или удаления", "until paused or deleted"),
    "saved": ("Задача сохранена.", "Task saved."),
    "reminder_saved": ("Напоминание сохранено.", "Reminder saved."),
    "empty": (
        "Задач пока нет. Попросите напомнить о встрече завтра в 15:00, присылать новости "
        "каждый день в 9:00 или проверять выход релиза раз в неделю.",
        "No tasks yet. Ask for a reminder tomorrow at 3 PM, daily news at 9 AM, "
        "or a weekly check for a new release.",
    ),
    "once": ("однократно", "once"),
    "daily": ("ежедневно", "daily"),
    "weekly": ("еженедельно", "weekly"),
    "monthly": ("ежемесячно", "monthly"),
    "weekdays": ("по выбранным дням недели", "on selected days"),
    "interval_rule": ("каждые {minutes} мин", "every {minutes} min"),
    "pending": ("ожидает выполнения", "waiting"),
    "recurring_active": ("активна", "active"),
    "leased": ("выполняется", "running"),
    "paused": ("приостановлена", "paused"),
    "sent": ("выполнена", "completed"),
    "failed": ("ошибка", "failed"),
    "cancelled": ("отменена", "cancelled"),
    "missed": ("пропущена", "missed"),
    "expired": ("истёк срок действия", "expired"),
    "status": ("Статус", "Status"),
    "last_outcome": ("Последний запуск", "Last run"),
    "budget_exhausted": ("исчерпан бюджет", "budget exhausted"),
}


def task_ui(language: str, key: str, **values: object) -> str:
    return ui(language, *TASK_TEXT[key]).format(**values)


SETTINGS_TEXT = {
    "home": ("⚙️ Настройки Pakko", "⚙️ Pakko settings"),
    "intro": (
        "Настройте ответы, поиск, память и другие возможности помощника.",
        "Adjust answers, search, memory, and other features.",
    ),
    "current": ("Текущий диалог", "Current conversation"),
    "answers": ("💬 Ответы", "💬 Answers"),
    "answers_info": (
        "Автоматически — объём зависит от сложности. Кратко — основные сведения. "
        "Подробно — объяснения и дополнительные детали.",
        "Automatic fits the question. Brief gives the essentials. Detailed includes "
        "explanations and more context.",
    ),
    "search": ("🌐 Веб-поиск", "🌐 Web search"),
    "search_info": (
        "Автоматически — по необходимости. Всегда — внешняя проверка, когда это допустимо. "
        "Выключен — ответы без интернета.",
        "Automatic searches when useful. Always checks external sources when allowed. "
        "Off answers without using the web.",
    ),
    "memory": ("🧠 Память", "🧠 Memory"),
    "context": ("Контекст диалога", "Conversation context"),
    "context_info": (
        "Сколько времени Pakko учитывает прошлые сообщения после последнего обращения.",
        "How long Pakko uses earlier messages after your last request.",
    ),
    "long_term": ("Долговременная память", "Long-term memory"),
    "long_term_info": (
        "Хранит сведения и предпочтения между личными диалогами. В автоматическом режиме "
        "Pakko может предложить сохранить сведения и попросит подтвердить их.",
        "Keeps facts and preferences across private chats. In automatic mode, "
        "Pakko may suggest facts to save and asks for confirmation.",
    ),
    "manage_memory": ("Посмотреть и управлять", "View and manage"),
    "export_memory": ("Экспортировать память", "Export memory"),
    "clear_memory": ("Очистить память", "Clear memory"),
    "appearance": ("🎨 Оформление", "🎨 Appearance"),
    "appearance_info": (
        "Статусы показывают ход работы. Предварительный текст показывает ответ по мере "
        "генерации. Расширенное оформление поддерживает таблицы, формулы и цитаты.",
        "Progress updates show what Pakko is doing. Answer previews show text while it is "
        "being written. Extended formatting supports tables, formulas, and quotes.",
    ),
    "progress": ("Статусы выполнения", "Progress updates"),
    "preview": ("Предварительный текст", "Answer previews"),
    "rich": ("Расширенное оформление", "Extended formatting"),
    "personal": ("👤 Личные настройки", "👤 Personal settings"),
    "personal_info": (
        "Язык и основной часовой пояс применяются во всех личных диалогах. "
        "Локальные значения имеют приоритет.",
        "Your language and primary timezone apply across private chats. "
        "Conversation overrides take priority.",
    ),
    "personal_only": (
        "Личные настройки доступны в личном чате с ботом.",
        "Personal settings are available in a private chat with the bot.",
    ),
    "language": ("Язык интерфейса", "Interface language"),
    "override": ("Переопределение в этом диалоге", "Override in this conversation"),
    "language_reset": ("Использовать личный язык здесь", "Use personal language here"),
    "timezone_reset": ("Использовать личный часовой пояс здесь", "Use personal timezone here"),
    "timezone_set": ("Изменить основной часовой пояс", "Change primary timezone"),
    "privacy": ("🔒 Конфиденциальность", "🔒 Privacy"),
    "privacy_info": (
        "Pakko использует историю и резюме для продолжения диалога. Срок хранения сообщений — "
        "до {history}, резюме — до {summary}. В режиме без истории Pakko не сохраняет новые "
        "сообщения и не использует долговременную память. OpenAI получает текущий запрос, "
        "доступный контекст, вложения и разрешённые поисковые запросы. Настройки, задачи и "
        "информация о лимитах хранятся отдельно.",
        "Pakko uses conversation history and summaries. Messages are retained for up to {history}; "
        "summaries for up to {summary}. No-history mode skips recording new messages and using "
        "long-term memory. OpenAI receives the current request, available context, attachments, "
        "and allowed search queries. Preferences, tasks, and quota information "
        "are stored separately.",
    ),
    "clear": ("Очистить текущий диалог", "Clear this conversation"),
    "clear_confirm": (
        "Удалить историю и резюме текущего диалога?",
        "Delete this conversation’s history and summary?",
    ),
    "cleared": ("История текущего диалога очищена.", "Conversation history cleared."),
    "export": ("Экспортировать настройки и задачи", "Export preferences and tasks"),
    "autoselect": ("Автоматически", "Automatic"),
    "brief": ("Кратко", "Brief"),
    "detailed": ("Подробно", "Detailed"),
    "always": ("Всегда", "Always"),
    "off": ("Выключен", "Off"),
    "on": ("Включено", "On"),
    "no_history": ("Без сохранения истории", "No history"),
    "explicit": ("Только по моей просьбе", "Only on request"),
    "automatic_memory": ("Автоматическое запоминание", "Automatic memory"),
    "default_ttl": ("По умолчанию ({duration})", "Default ({duration})"),
    "minutes": ("{n} мин", "{n} min"),
    "hours": ("{n} ч", "{n} h"),
    "seconds": ("{n} с", "{n} s"),
    "back": ("← Все настройки", "← All settings"),
    "unavailable": ("Отключено на этой установке.", "Disabled on this installation."),
    "unavailable_action": ("Настройка недоступна.", "This setting is unavailable."),
    "admin": ("Настройки темы меняет администратор.", "A chat admin manages these settings."),
    "saved": ("Настройка сохранена.", "Setting saved."),
    "write_error": ("Не удалось сохранить изменение.", "Pakko couldn't save the change."),
    "task_info": (
        "Напоминание отправляет сохранённый текст. Регулярный запрос готовит свежий ответ. "
        "Мониторинг уведомляет, когда наступает условие.",
        "A reminder sends saved text. A scheduled query produces a fresh answer. "
        "A monitor notifies you when its condition is met.",
    ),
    "confirm_clear": ("Да, очистить", "Yes, clear"),
    "statuses_off": ("Без статусов", "Hide progress"),
    "statuses_on": ("Со статусами", "Show progress"),
    "preview_off": ("Только готовый ответ", "Final answer only"),
    "preview_on": ("Показывать черновик", "Show answer preview"),
    "rich_off": ("Обычное оформление", "Standard formatting"),
    "rich_on": ("Расширенное оформление", "Extended formatting"),
    "local_ru": ("Русский здесь", "Russian here"),
    "local_en": ("Английский здесь", "English here"),
}


def settings_ui(language: str, key: str, **values: object) -> str:
    return ui(language, *SETTINGS_TEXT[key]).format(**values)


MEMORY_TEXT = {
    "all": ("Все", "All"),
    "semantic": ("Факты", "Facts"),
    "episodic": ("События", "Events"),
    "preference": ("Настройки", "Preferences"),
    "records": ("Записей: {n}.", "Records: {n}."),
    "page": ("Страница {current} из {total}.", "Page {current} of {total}."),
    "pending": ("На подтверждение", "Awaiting confirmation"),
    "clear_question": ("Удалить все записи долговременной памяти?", "Delete all long-term memory?"),
    "cleared": ("Память очищена.", "Memory cleared."),
    "changed": ("Память изменилась. Откройте /memory.", "Memory changed. Open /memory again."),
    "record_changed": (
        "Запись изменилась или недоступна.",
        "The record changed or is unavailable.",
    ),
    "record_deleted": ("Запись удалена.", "Record deleted."),
    "record_confirmed": ("Запись подтверждена.", "Record confirmed."),
    "record_unconfirmed": ("Запись нельзя подтвердить.", "The record can't be confirmed."),
    "record_edit": ("Исправить", "Edit"),
    "record_fix": (
        "Отправьте исправленное утверждение той же категории.",
        "Send the corrected statement in the same category.",
    ),
    "record_delete": ("Удалить запись?", "Delete this record?"),
    "confirm": ("Подтвердить", "Confirm"),
    "open": ("Открыть память", "Open memory"),
    "saved": ("Сохранено — {content}", "Saved — {content}"),
    "save_disabled": (
        "В диалоге без истории сохранение памяти отключено.",
        "Memory writes are disabled in no-history conversations.",
    ),
    "save_failed": ("Не удалось сохранить запись.", "Pakko couldn't save the record."),
    "invalid": (
        "Память принимает поддерживаемые сведения о вас, проектах и предпочтениях. "
        "Проверьте формулировку или откройте запись в /memory.",
        "Memory accepts supported facts about you, projects, and preferences. "
        "Check the wording or open the record in /memory.",
    ),
    "multiple": (
        "Найдено несколько совпадений. Выберите запись в /memory.",
        "Several records match. Choose a record in /memory.",
    ),
    "none": (
        "Подходящая запись не найдена. Проверьте /memory.",
        "No matching record. Check /memory.",
    ),
    "excluded": (
        "Автоматическое извлечение из текущего диалога отключено.",
        "Automatic memory extraction is off for this conversation.",
    ),
    "failure": (
        "Не удалось выполнить действие. Попробуйте открыть /memory.",
        "Pakko couldn't complete the action. Try opening /memory again.",
    ),
}


def memory_ui(language: str, key: str, **values: object) -> str:
    return ui(language, *MEMORY_TEXT[key]).format(**values)
