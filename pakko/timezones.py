import re
from datetime import timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

_PLACES = (
    ("Europe/Moscow", "москва", "москве", "москвы", "moscow"),
    ("Asia/Yekaterinburg", "екатеринбург", "екатеринбургу", "екатеринбурга", "yekaterinburg"),
    ("Asia/Novosibirsk", "новосибирск", "новосибирску", "novosibirsk"),
    ("Europe/Helsinki", "хельсинки", "helsinki"),
    ("Europe/London", "лондон", "лондону", "лондона", "лондоне", "london"),
    ("America/New_York", "нью-йорк", "нью йорк", "нью-йорку", "new york"),
)
_CITIES = {city: zone for zone, *cities in _PLACES for city in cities}
_OFFSET = re.compile(r"UTC([+−-])([0-9]{1,2})(?::([0-9]{2}))?", re.I)


def _fixed(value: str) -> timezone | None:
    match = _OFFSET.fullmatch(value)
    if not match:
        return None
    sign, hours, minutes = match.groups()
    hour, minute = int(hours), int(minutes or 0)
    if minute >= 60 or hour * 60 + minute > 14 * 60:
        raise ValueError("Invalid UTC offset")
    offset = timedelta(hours=hour, minutes=minute)
    return timezone(offset if sign == "+" else -offset)


def resolve_timezone(value: str) -> tzinfo:
    return _fixed(value) or ZoneInfo(value)


def parse_timezone(value: str) -> str:
    value = value.strip().rstrip(".!")
    value = re.sub(r"^(?:по|в|in)\s+", "", value, flags=re.I)
    value = _CITIES.get(value.casefold(), value)
    if (fixed := _fixed(value)) is not None:
        return str(fixed)
    if "/" not in value and value != "UTC":
        raise ValueError("Invalid timezone")
    return ZoneInfo(value).key
