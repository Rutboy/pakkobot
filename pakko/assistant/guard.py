import re
from collections.abc import Iterable
from operator import add, mul, sub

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
_SIMPLE_EXPRESSION = re.compile(r"\s*(\d{1,5})\s*([+*×-])\s*(\d{1,5})\s*=?\s*", re.ASCII)
_OPERATIONS = {"+": add, "-": sub, "*": mul, "×": mul}


def safe_preview(request: str, prefix: str) -> str | None:
    expression = _SIMPLE_EXPRESSION.fullmatch(request)
    if expression is None:
        return None
    left, operation, right = expression.groups()
    expected = str(_OPERATIONS[operation](int(left), int(right)))
    # Emit only an independently calculated value. No suffix of the model stream is visible.
    prefix = prefix.lstrip()
    if prefix == expected or prefix.startswith((expected + ". ", expected + "\n")):
        return expected
    return None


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
