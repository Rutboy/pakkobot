from pakko.request import Stage

STAGES = {
    Stage.QUEUED: ("Запрос в очереди…", "Waiting in the queue…"),
    Stage.IMAGE: ("Анализирую изображение…", "Analyzing the image…"),
    Stage.DOCUMENT: ("Изучаю документ…", "Reading the document…"),
    Stage.TRANSCRIPTION: ("Распознаю голосовое сообщение…", "Transcribing the voice message…"),
    Stage.SEARCH: ("Ищу информацию…", "Searching the web…"),
    Stage.GENERATION: ("Готовлю ответ…", "Preparing the answer…"),
    Stage.VERIFICATION: ("Проверяю существенные выводы…", "Checking the main conclusions…"),
    Stage.REVISION: ("Уточняю ответ…", "Revising the answer…"),
}


def ui(language: str, ru: str, en: str) -> str:
    return en if language == "en" else ru


def profile_language(code: str | None, default: str) -> str:
    base = (code or "").lower().split("-")[0]
    return base if base in {"ru", "en"} else default
