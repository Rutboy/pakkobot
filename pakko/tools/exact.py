import re
from calendar import monthrange
from datetime import UTC, date, datetime, timedelta, tzinfo
from decimal import Decimal, Inexact, localcontext
from typing import Literal

from pakko.timezones import resolve_timezone
from pakko.tools.calculator import Computation, decimal_value

DateOperation = Literal["now", "difference", "business_days", "add", "convert"]


def _zone(name: str) -> tzinfo:
    return UTC if name == "UTC" else resolve_timezone(name)


def localize_wall_time(when: datetime, zone: tzinfo, fold: int | None = None) -> datetime:
    if when.tzinfo is not None:
        return when.astimezone(zone)
    valid = {}
    for candidate_fold in (0, 1):
        candidate = when.replace(tzinfo=zone, fold=candidate_fold)
        if candidate.astimezone(UTC).astimezone(zone).replace(tzinfo=None) == when:
            valid[candidate_fold] = candidate
    if not valid:
        raise ValueError("Local time does not exist in this timezone")
    if len({item.utcoffset() for item in valid.values()}) > 1 and fold is None:
        raise ValueError("Ambiguous wall time requires fold 0 or 1")
    return valid[fold or 0]


def calendar_time(
    operation: DateOperation,
    start: str | None,
    end: str | None,
    timezone: str | None,
    months: int,
    days: int,
    include_start: bool,
    target_timezone: str | None,
    fold: int | None = None,
) -> str | dict[str, int | str]:
    if operation == "now":
        return datetime.now(_zone(timezone or "UTC")).isoformat(timespec="seconds")
    if start is None:
        raise ValueError("A start date is required")
    if operation == "convert":
        if not (timezone and target_timezone and "T" in start):
            raise ValueError("An ISO datetime and both IANA timezones are required")
        when = localize_wall_time(datetime.fromisoformat(start), _zone(timezone), fold)
        return when.astimezone(_zone(target_timezone)).isoformat()
    first = date.fromisoformat(start)
    if operation == "add":
        year, month = divmod(first.year * 12 + first.month - 1 + months, 12)
        shifted = date(year, month + 1, min(first.day, monthrange(year, month + 1)[1]))
        return (shifted + timedelta(days=days)).isoformat()
    if end is None:
        raise ValueError("An end date is required")
    last = date.fromisoformat(end)
    elapsed = (last - first).days
    if operation == "business_days":
        sign = 1 if elapsed >= 0 else -1
        weeks, extra = divmod(abs(elapsed), 7)
        weekdays = weeks * 5 + sum(
            (first.weekday() + step * sign) % 7 < 5 for step in range(1, extra + 1)
        )
        return {
            "weekdays": sign * (weekdays + int(include_start and first.weekday() < 5)),
            "calendar": "Monday–Friday only; public holidays are not included",
        }
    if include_start:
        elapsed += 1 if elapsed >= 0 else -1
    return {
        "days": elapsed,
        "whole_weeks": (abs(elapsed) // 7) * (1 if elapsed >= 0 else -1),
        "weeks_exact": f"{elapsed}/7",
    }


# Multipliers are expressed in the base unit of each dimension.
UNITS = {
    "mm": ("length", ".001"),
    "cm": ("length", ".01"),
    "m": ("length", "1"),
    "km": ("length", "1000"),
    "in": ("length", ".0254"),
    "ft": ("length", ".3048"),
    "mi": ("length", "1609.344"),
    "g": ("mass", ".001"),
    "kg": ("mass", "1"),
    "lb": ("mass", ".45359237"),
    "oz": ("mass", ".028349523125"),
    "ml": ("volume", ".001"),
    "l": ("volume", "1"),
    "us_gal": ("volume", "3.785411784"),
    "imp_gal": ("volume", "4.54609"),
    "m²": ("area", "1"),
    "km²": ("area", "1000000"),
    "ha": ("area", "10000"),
    "s": ("time", "1"),
    "min": ("time", "60"),
    "h": ("time", "3600"),
    "day": ("time", "86400"),
    "m/s": ("speed", "1"),
    "km/h": ("speed", ""),
    "mph": ("speed", ".44704"),
    "pa": ("pressure", "1"),
    "bar": ("pressure", "100000"),
    "kpa": ("pressure", "1000"),
    "b": ("data", "1"),
    "kb": ("data", "1000"),
    "mb": ("data", "1000000"),
    "gb": ("data", "1000000000"),
    "kib": ("data", "1024"),
    "mib": ("data", "1048576"),
    "gib": ("data", "1073741824"),
    "°c": ("temperature", ""),
    "°f": ("temperature", ""),
    "k": ("temperature", ""),
}


def convert_units(value: str, source: str, target: str) -> Computation:
    if len(value) > 40 or not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", value):
        raise ValueError("Specify a bounded decimal quantity")
    origin, destination = source.lower(), target.lower()
    origin_unit, target_unit = UNITS.get(origin), UNITS.get(destination)
    if not origin_unit or not target_unit or origin_unit[0] != target_unit[0]:
        raise ValueError("Units must exist and share a dimension")
    number = Decimal(value)
    with localcontext(prec=50) as context:
        if origin_unit[0] == "temperature":
            kelvin = {
                "°c": lambda x: x + Decimal("273.15"),
                "°f": lambda x: (x - 32) * 5 / 9 + Decimal("273.15"),
                "k": lambda x: x,
            }[origin](number)
            if kelvin < 0:
                raise ValueError("Temperature below absolute zero")
            result = {
                "°c": lambda x: x - Decimal("273.15"),
                "°f": lambda x: (x - Decimal("273.15")) * 9 / 5 + 32,
                "k": lambda x: x,
            }[destination](kelvin)
        else:
            if origin == destination:
                return decimal_value(number, False)
            numerator = number * 5 if origin == "km/h" else number * Decimal(origin_unit[1])
            divisor = Decimal(18) if origin == "km/h" else Decimal(1)
            if destination == "km/h":
                numerator *= 18
                divisor *= 5
            else:
                divisor *= Decimal(target_unit[1])
            result = numerator / divisor
        return decimal_value(result, context.flags[Inexact])
