import csv
import json
import re
import struct
import zlib
from dataclasses import dataclass
from io import StringIO
from pathlib import PurePosixPath

from pakko.documents import parse_csv, validate_static_workbook

MAX_ARTIFACT_BYTES = 4_000_000
SAFE_SUFFIXES = {".md", ".txt", ".json", ".csv", ".xlsx", ".png"}
FORMULA_LEADER = re.compile(r"^[=+\-@＝＋－＠\t\r\n]")
DECIMAL = re.compile(r"[+-]?[0-9]+(?:[.,][0-9]+)?")


@dataclass(frozen=True, slots=True)
class Artifact:
    filename: str
    data: bytes


def _safe_csv(text: str) -> bytes:
    output = StringIO(newline="")
    writer = csv.writer(output)
    for _, row in parse_csv(text):
        writer.writerow(
            "'" + value
            if FORMULA_LEADER.match(value.lstrip(" ")) and not DECIMAL.fullmatch(value)
            else value
            for value in row
        )
    return output.getvalue().encode("utf-8-sig")


def _validate_png(data: bytes) -> None:
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) < 45:
        raise ValueError("Invalid PNG header")
    cursor = 8
    seen_data = False
    while cursor + 12 <= len(data):
        size = int.from_bytes(data[cursor : cursor + 4])
        end = cursor + size + 12
        kind = data[cursor + 4 : cursor + 8]
        if end > len(data) or zlib.crc32(data[cursor + 4 : end - 4]) != int.from_bytes(
            data[end - 4 : end]
        ):
            break
        if cursor == 8:
            if kind != b"IHDR" or size != 13:
                break
            width, height = struct.unpack_from(">II", data, cursor + 8)
            if not (0 < width <= 4096 and 0 < height <= 4096 and width * height <= 8_000_000):
                break
        seen_data |= kind == b"IDAT" and size > 0
        if kind == b"IEND" and size == 0 and end == len(data) and seen_data:
            return
        cursor = end
    raise ValueError("Invalid or oversized PNG")


def validated_artifact(filename: str, data: bytes) -> Artifact:
    filename = PurePosixPath(filename.replace("\\", "/")).name
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in SAFE_SUFFIXES or not 0 < len(data) <= MAX_ARTIFACT_BYTES:
        raise ValueError("Unsupported artifact type or size")
    stem = re.sub(r"[^\w.-]", "-", filename[: -len(suffix)]).strip(".-_")[:80]
    if suffix == ".xlsx":
        validate_static_workbook(data)
    elif suffix == ".png":
        _validate_png(data)
    else:
        text = data.decode("utf-8-sig")
        if "\x00" in text:
            raise ValueError("Invalid text artifact")
        if suffix == ".json":
            json.loads(text)
        if suffix == ".csv":
            try:
                data = _safe_csv(text)
            except csv.Error as exc:
                raise ValueError("Invalid CSV artifact") from exc
    if not 0 < len(data) <= MAX_ARTIFACT_BYTES:
        raise ValueError("Artifact exceeds size limit after validation")
    return Artifact(f"{stem or 'pakko'}{suffix}", data)
