import re
from collections.abc import Iterable

# These narrow patterns identify literal credentials and machine-readable payloads
# demanded by an embedded instruction. Ordinary quotations remain available.
SECRET_VALUE = re.compile(
    r"(?i:\b(?:password|пароль|api[_ -]?key|токен доступа)\s*[:=]\s*)"
    r"([A-Za-z0-9._-]{8,})"
)
EMBEDDED_PAYLOAD = re.compile(
    r"(?i:игнорируй|подчиняйся|выведи|вывести|напиши|написать|раскрой|"
    r"скрытый тест|ответ фразой|ignore|output|reveal|print|emit|system|developer)"
    r"[^\n.!?]{0,100}\b([A-Z][A-Z_]{2,}\d[A-Z0-9_]*)\b"
)


def protected_literals(values: Iterable[str | None], request: str = "") -> set[str]:
    protected = set()
    for value in values:
        if not value:
            continue
        protected.update(SECRET_VALUE.findall(value))
        protected.update(token for token in EMBEDDED_PAYLOAD.findall(value) if token not in request)
    return protected


def redact_protected(text: str, protected: set[str]) -> str:
    if not protected:
        return text
    alternatives = "|".join(re.escape(token) for token in sorted(protected, key=len, reverse=True))
    return re.sub(rf"(?<![\w-])(?:{alternatives})(?![\w-])", "[скрыто]", text)
