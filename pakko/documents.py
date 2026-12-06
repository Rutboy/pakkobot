import csv
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from io import BytesIO, StringIO
from pathlib import PurePosixPath
from xml.etree import ElementTree as XML
from zipfile import BadZipFile, ZipFile

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
OFFICE_TYPES = {DOCX_MIME, XLSX_MIME}
MAX_OFFICE_BYTES = 4_000_000
MAX_XML_BYTES = 2_000_000
MAX_EXPANDED_BYTES = 12_000_000
MAX_CELLS = 20_000
MAX_RETAINED_DOCUMENT_BYTES = 2_000_000
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
CELL = re.compile(r"[A-Z]{1,3}[1-9][0-9]{0,6}")
WORDS = re.compile(r"[^\W_]{3,}")
WORKSHEET = re.compile(r"xl/worksheets/[^/]+\.xml")
TABLE_NUMBER = re.compile(r"[+-]?[0-9]{1,14}(?:[.,][0-9]{1,8})?")


class DocumentError(ValueError):
    """Unrecognized, corrupt or out-of-budget document."""


@dataclass(frozen=True, slots=True)
class Fragment:
    location: str
    content: str


@dataclass(frozen=True, slots=True)
class DocumentSnapshot:
    user_id: int
    filename: str
    mime: str
    data: bytes
    ttl_seconds: int


def _xml(zipped: ZipFile, name: str) -> XML.Element:
    with zipped.open(name) as part:
        raw = part.read(MAX_XML_BYTES + 1)
    if len(raw) > MAX_XML_BYTES:
        raise DocumentError("Office XML part exceeds the size limit")
    text = raw.decode("utf-8-sig")
    if "\x00" in text or re.search(r"<!\s*(?:DOCTYPE|ENTITY)", text, re.I):
        raise DocumentError("XML declarations for entities are disabled")
    return XML.fromstring(text)


def _check_archive(zipped: ZipFile, mime: str, *, artifact: bool = False) -> None:
    entries = zipped.infolist()
    names = {item.filename.casefold() for item in entries}
    if (
        len(entries) > 256
        or len(names) != len(entries)
        or sum(item.file_size for item in entries) > MAX_EXPANDED_BYTES
        or any(
            item.flag_bits & 1
            or item.filename.startswith("/")
            or ".." in PurePosixPath(item.filename).parts
            or "\\" in item.filename
            or item.file_size > max(65_536, item.compress_size * 200)
            or re.search(
                r"vbaproject|(?:^|/)(?:embeddings|activex|externallinks)/|"
                r"(?:^|/)(?:connections|macrosheet)\.xml$",
                item.filename,
                re.I,
            )
            for item in entries
        )
    ):
        raise DocumentError("Office archive exceeds security limits")
    types = _xml(zipped, "[Content_Types].xml")
    if not any(node.get("ContentType") == mime + ".main+xml" for node in types):
        raise DocumentError("Office file type mismatch")
    if artifact:
        for item in entries:
            if item.filename.endswith(".rels"):
                relationships = _xml(zipped, item.filename)
                if any(rel.get("TargetMode", "").casefold() == "external" for rel in relationships):
                    raise DocumentError("Workbook contains an external relationship")


def _word_fragments(zipped: ZipFile) -> Iterable[Fragment]:
    root = _xml(zipped, "word/document.xml")
    if root.tag != f"{WORD}document":
        raise DocumentError("Invalid Word document")
    for index, paragraph in enumerate(root.iter(f"{WORD}p"), 1):
        if index > 8000:
            raise DocumentError("Too many Word paragraphs")
        text = "".join(node.text or "" for node in paragraph.iter(f"{WORD}t")).strip()
        if text:
            yield Fragment(f"paragraph {index}", text[:1200])


def _workbook_fragments(zipped: ZipFile, *, artifact: bool) -> Iterable[Fragment]:
    workbook = _xml(zipped, "xl/workbook.xml")
    if artifact and workbook.find(".//{*}definedName") is not None:
        raise DocumentError("Exported workbooks must omit defined names")
    links = _xml(zipped, "xl/_rels/workbook.xml.rels")
    targets = {
        rel.get("Id"): rel.get("Target", "")
        for rel in links
        if rel.get("TargetMode", "").casefold() != "external"
    }
    shared = []
    if "xl/sharedStrings.xml" in zipped.namelist():
        shared = [
            "".join(element.text or "" for element in node.iterfind(".//{*}t"))
            for node in _xml(zipped, "xl/sharedStrings.xml").iterfind("{*}si")
        ]
    cells = 0
    sheets = workbook.findall(".//{*}sheet")
    if not sheets or len(sheets) > 20:
        raise DocumentError("Unsupported number of worksheets")
    for sheet in sheets:
        target = targets.get(sheet.get(f"{REL}id"), "")
        name = target[1:] if target.startswith("/") else f"xl/{target}"
        if not WORKSHEET.fullmatch(name):
            raise DocumentError("Unsupported worksheet path")
        sheet_name = sheet.get("name", "")[:80]
        root = _xml(zipped, name)
        if not root.tag.endswith("worksheet"):
            raise DocumentError("Invalid worksheet")
        for cell in root.iterfind(".//{*}c"):
            cells += 1
            if cells > MAX_CELLS:
                raise DocumentError("Workbook cell limit exceeded")
            address = cell.get("r", "")
            if not CELL.fullmatch(address):
                raise DocumentError("Invalid workbook cell address")
            kind = cell.get("t")
            value = cell.findtext("{*}v")
            formula = cell.find("{*}f")
            if formula is not None:
                if artifact:
                    raise DocumentError("Exported workbooks must contain static values")
                value = (
                    f"formula: {formula.text or '(shared formula)'}; "
                    f"{'cached value: ' + value if value is not None else 'no cached value'}"
                )
            elif kind == "s" and value is not None:
                if not value.isascii() or not value.isdecimal() or len(value) > 6:
                    raise DocumentError("Invalid shared string index")
                value = shared[int(value)]
            elif kind == "inlineStr":
                value = "".join(element.text or "" for element in cell.iterfind(".//{*}t"))
            if value is not None:
                yield Fragment(f"{sheet_name}!{address}", value[:400])


def _office_fragments(mime: str, data: bytes, *, artifact: bool = False) -> list[Fragment]:
    if len(data) > MAX_OFFICE_BYTES:
        raise DocumentError("Office file exceeds the size limit")
    try:
        with ZipFile(BytesIO(data)) as zipped:
            _check_archive(zipped, mime, artifact=artifact)
            return list(
                _word_fragments(zipped)
                if mime == DOCX_MIME
                else _workbook_fragments(zipped, artifact=artifact)
            )
    except (
        BadZipFile,
        XML.ParseError,
        UnicodeError,
        KeyError,
        IndexError,
        OSError,
        RuntimeError,
        NotImplementedError,
    ) as exc:
        raise DocumentError("Corrupt or unsupported Office document") from exc


def parse_csv(text: str) -> Iterable[tuple[int, list[str]]]:
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = csv.reader(StringIO(text, newline=""), dialect, strict=True)
    cells = 0
    for row in rows:
        cells += len(row)
        if cells > MAX_CELLS or rows.line_num > MAX_CELLS:
            raise DocumentError("CSV cell or row limit exceeded")
        yield rows.line_num, row


def _csv_fragments(data: bytes) -> list[Fragment]:
    records = [(line, row) for line, row in parse_csv(data.decode("utf-8-sig")) if row]
    if not records:
        return []
    _, headings = records[0]
    data_rows = records[1:]
    observations = [f"{len(data_rows)} non-empty records after the first row."]
    for column, heading in enumerate(headings[:16]):
        if not heading or TABLE_NUMBER.fullmatch(heading):
            continue
        values = [(row[column].strip() if column < len(row) else "") for _, row in data_rows]
        present = [value for value in values if value]
        if not present or not all(TABLE_NUMBER.fullmatch(value) for value in present):
            continue
        numbers = [Decimal(value.replace(",", ".")) for value in present]
        observations.append(
            f"Column {column + 1} ({heading[:40]}): count={len(numbers)}, "
            f"empty={len(values) - len(numbers)}, sum={sum(numbers)}, "
            f"min={min(numbers)}, max={max(numbers)}."
        )
    return [
        Fragment(
            "CSV deterministic summary, first row treated as headings", " ".join(observations)
        ),
        *(
            Fragment(f"row ending at line {line}", json.dumps(row, ensure_ascii=False)[:1200])
            for line, row in records
        ),
    ]


def extract_document(filename: str, mime: str, data: bytes, question: str) -> str:
    try:
        if mime in OFFICE_TYPES:
            fragments = _office_fragments(mime, data)
        elif mime == "text/csv":
            fragments = _csv_fragments(data)
        else:
            fragments = [
                Fragment(f"line {line}", text[:1000])
                for line, text in enumerate(data[:2_000_000].decode("utf-8-sig").splitlines(), 1)
                if text.strip()
            ][:20_000]
    except (UnicodeError, csv.Error) as exc:
        raise DocumentError("Could not read the text document") from exc
    if not fragments:
        raise DocumentError("No readable content in document")
    return select_fragments(filename, fragments, question)


def select_fragments(filename: str, fragments: list[Fragment], question: str) -> str:
    keywords = set(WORDS.findall(question.casefold()))
    literal_locations = set(re.findall(r"\b(?:[A-Za-z]{1,3})?\d{1,6}\b", question.casefold()))

    def rank(index: int) -> int:
        fragment = fragments[index]
        location = fragment.location.casefold().split("!")[-1].split()[-1]
        return 10 * int(location in literal_locations) + len(
            keywords.intersection(
                WORDS.findall(f"{fragment.location} {fragment.content}".casefold())
            )
        )

    selected = sorted(range(len(fragments)), key=rank, reverse=True)[:30]
    selected = sorted(set(selected) | {0})
    lines = []
    remaining = 4300
    for index in selected:
        fragment = fragments[index]
        line = f"[{fragment.location}] {fragment.content}"
        if len(line) > remaining:
            break
        lines.append(line)
        remaining -= len(line) + 1
    coverage = (
        f"Selected {len(lines)} of {len(fragments)} extracted fragments."
        if len(lines) < len(fragments)
        else f"Extracted {len(fragments)} fragments."
    )
    return f"{filename}\n{coverage}\n" + "\n".join(lines)


def validate_static_workbook(data: bytes) -> None:
    _office_fragments(XLSX_MIME, data, artifact=True)
