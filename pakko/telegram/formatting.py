import html
import re
from collections.abc import Iterable
from dataclasses import dataclass
from html.parser import HTMLParser

from markdown_it.common.utils import unescapeAll

from pakko.markdown import markdown_code_blocks

TELEGRAM_LIMIT = 4096
TELEGRAM_HTML_LIMIT = 3900

HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")
BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
CODE_SPAN_RE = re.compile(r"(?<![`\\])(`+)(?!`)(.+?)(?<!`)\1(?!`)")


@dataclass(frozen=True, slots=True)
class TelegramChunk:
    html: str
    plain: str


class _RenderedMarkdown(HTMLParser):
    """Keep generated tags separate from visible text while choosing chunk boundaries."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, str]] = []
        self.parts: list[tuple[str, tuple[tuple[str, str], ...]]] = []
        self.urls: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, self.get_starttag_text() or f"<{tag}>"))
        if tag == "a":
            href = dict(attrs).get("href")
            if href and href not in self.urls:
                self.urls.append(href)

    def handle_endtag(self, tag: str) -> None:
        if self.tags and self.tags[-1][0] == tag:
            self.tags.pop()

    def handle_data(self, data: str) -> None:
        self.parts.append((data, tuple(self.tags)))


def split_for_telegram(text: str, limit: int = TELEGRAM_LIMIT) -> Iterable[str]:
    start = 0
    while start < len(text):
        end = _utf16_end(text, start, limit)
        if end == start:
            raise ValueError("Text limit cannot fit the next character")
        if end < len(text):
            newline = text.rfind("\n", start, end)
            if newline > start:
                end = newline + 1
        part = text[start:end].strip()
        if part:
            yield part
        start = end


def markdown_to_telegram_html(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    code = {start: (end, content) for start, end, content in markdown_code_blocks(text)}
    code_end = 0
    for index, raw_line in enumerate(text.split("\n")):
        if index < code_end:
            continue
        if index in code:
            code_end, content = code[index]
            lines.append(f"<pre><code>{html.escape(content)}</code></pre>")
            continue
        heading = HEADING_RE.match(raw_line)
        if heading:
            title = BOLD_RE.sub(r"\1", heading.group(1))
            lines.append(f"<b>{_format_inline(title, code_tags=False)}</b>")
            continue
        lines.append(_format_inline(raw_line))
    return "\n".join(lines).strip()


def split_markdown_as_telegram_html(text: str) -> Iterable[str]:
    for chunk in telegram_chunks(text):
        yield chunk.html


def plain_text_fallback(chunk: TelegramChunk) -> Iterable[str]:
    parser = _RenderedMarkdown()
    parser.feed(chunk.html)
    parser.close()
    if not parser.urls:
        yield chunk.plain
        return
    urls = "\n".join(parser.urls)
    with_urls = chunk.plain + "\n\n" + urls
    if len(with_urls.encode("utf-16-le")) // 2 <= TELEGRAM_LIMIT:
        yield with_urls
    else:
        yield chunk.plain
        yield from split_for_telegram(urls)


def telegram_chunks(text: str) -> Iterable[TelegramChunk]:
    rendered = markdown_to_telegram_html(text)
    parser = _RenderedMarkdown()
    parser.feed(rendered)
    parser.close()
    plain = "".join(part for part, _ in parser.parts)
    if not plain.strip():
        return
    if len(plain.encode("utf-16-le")) // 2 <= TELEGRAM_HTML_LIMIT:
        yield TelegramChunk(rendered, plain)
        return

    locations = []
    links: list[tuple[int, int]] = []
    offset = 0
    previous_anchor = None
    for part, tags in parser.parts:
        end = offset + len(part)
        locations.append((offset, end, part, tags))
        anchor = next((value for name, value in tags if name == "a"), None)
        if anchor:
            if anchor == previous_anchor:
                links[-1] = (links[-1][0], end)
            else:
                links.append((offset, end))
        previous_anchor = anchor
        offset = end

    start = part_index = link_index = 0
    while start < len(plain):
        latest = _utf16_end(plain, start, TELEGRAM_HTML_LIMIT)
        end = latest
        if latest < len(plain):
            for boundary in ("\n\n", "\n", ". ", "! ", "? ", " "):
                position = plain.rfind(boundary, start + (latest - start) // 2, latest)
                if position != -1:
                    end = position + len(boundary)
                    break
        while link_index < len(links) and links[link_index][1] <= end:
            link_index += 1
        if link_index < len(links):
            left, right = links[link_index]
            if left < end < right:
                if right <= latest:
                    end = right
                elif left > start:
                    end = left
        output: list[str] = []
        active: tuple[tuple[str, str], ...] = ()
        while part_index < len(locations):
            left, right, part, tags = locations[part_index]
            if left >= end:
                break
            shared = 0
            for active_tag, tag in zip(active, tags, strict=False):
                if active_tag != tag:
                    break
                shared += 1
            output.extend(f"</{tag}>" for tag, _ in reversed(active[shared:]))
            output.extend(opening for _, opening in tags[shared:])
            output.append(html.escape(part[max(start - left, 0) : end - left], quote=False))
            active = tags
            if right > end:
                break
            part_index += 1
        output.extend(f"</{tag}>" for tag, _ in reversed(active))
        segment = plain[start:end]
        if segment.strip():
            yield TelegramChunk("".join(output), segment)
        start = end


def _utf16_end(value: str, start: int, limit: int) -> int:
    end = start
    for char in value[start : start + limit]:
        limit -= 2 if ord(char) > 0xFFFF else 1
        if limit < 0:
            break
        end += 1
    return end


def _format_inline(text: str, *, code_tags: bool = True) -> str:
    parts: list[str] = []
    cursor = 0
    while cursor < len(text):
        link = _find_next_markdown_link(text, cursor)
        bold = BOLD_RE.search(text, cursor)
        code = CODE_SPAN_RE.search(text, cursor)
        if (
            bold is not None
            and (link is None or (bold.start() < link[0] and bold.end() >= link[1]))
            and (code is None or (bold.start() < code.start() and bold.end() >= code.end()))
        ):
            parts.append(html.escape(text[cursor : bold.start()], quote=False))
            parts.append(f"<b>{_format_inline(bold.group(1), code_tags=False)}</b>")
            cursor = bold.end()
            continue
        if code is not None and (link is None or code.start() < link[0]):
            parts.append(_format_bold(text[cursor : code.start()]))
            literal = html.escape(code[2], quote=False)
            parts.append(f"<code>{literal}</code>" if code_tags else literal)
            cursor = code.end()
            continue
        if link is None:
            parts.append(_format_bold(text[cursor:]))
            break

        start, end, label, url = link
        parts.append(_format_bold(text[cursor:start]))
        formatted_label = _format_bold(label)
        escaped_url = html.escape(unescapeAll(url), quote=True)
        parts.append(f'<a href="{escaped_url}">{formatted_label}</a>')
        cursor = end

    return "".join(parts)


def _find_next_markdown_link(text: str, start_at: int) -> tuple[int, int, str, str] | None:
    search_from = start_at
    while True:
        label_start = text.find("[", search_from)
        if label_start == -1:
            return None

        label_end = text.find("](", label_start + 1)
        if label_end == -1:
            return None

        label = text[label_start + 1 : label_end]
        url_start = label_end + 2
        if not text.startswith(("http://", "https://"), url_start):
            search_from = label_start + 1
            continue

        parsed = _parse_markdown_url(text, url_start)
        if parsed is None:
            search_from = label_start + 1
            continue

        url_end, url = parsed
        return label_start, url_end + 1, label, url


def _parse_markdown_url(text: str, url_start: int) -> tuple[int, str] | None:
    depth = 0
    cursor = url_start
    while cursor < len(text):
        char = text[cursor]
        if char.isspace() or char in "<>":
            return None
        if char == "(":
            depth += 1
        elif char == ")":
            if depth == 0:
                url = text[url_start:cursor]
                return (cursor, url) if url else None
            depth -= 1
        cursor += 1
    return None


def _format_bold(text: str) -> str:
    escaped = html.escape(text, quote=False)
    return BOLD_RE.sub(r"<b>\1</b>", escaped)
