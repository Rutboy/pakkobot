import json
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote, unquote_plus, urlsplit, urlunsplit

from markdown_it import MarkdownIt
from markdown_it.rules_inline import StateInline, autolink, emphasis, image, link
from markdown_it.rules_inline.backticks import backtick

from pakko.markdown import markdown_code_blocks

TRACKING_KEYS = {"fbclid", "gclid", "yclid", "mc_cid", "mc_eid", "igshid"}
URL_PATTERN = re.compile(r'https?://[^\s<>\[\]"]+')
DOMAIN_MARKER = re.compile(r"\(([\w.-]+\.[\w-]+)\)")
ADJACENT = re.compile(r"[ \t.,;:!?()*_~]*")
SOURCE_LABEL = re.compile(r"(?:↗\s*\d+|\d+|source|источник)", re.IGNORECASE)
ENTITY_AMPERSAND = re.compile(r"&(?=(?:[a-zA-Z][a-zA-Z0-9]+|#[xX]?[0-9a-fA-F]+);)")


@dataclass(frozen=True, slots=True)
class _TextLink:
    start: int
    end: int
    label: str
    url: str
    markdown: bool = False


def _track_link(state: StateInline, silent: bool) -> bool:
    start = state.pos
    token_start = len(state.tokens)
    parse = autolink if state.src[start] == "<" else link
    if not parse(state, silent):
        return False
    if not silent:
        token = next(token for token in state.tokens[token_start:] if token.type == "link_open")
        href = str(token.attrGet("href") or "")
        markdown = parse is link and href.lower().startswith(("http://", "https://"))
        if markdown:
            label_end = state.md.helpers.parseLinkLabel(state, start, True)
            label = state.src[start + 1 : label_end]
        else:
            label = ""
        state.env["links"].append(_TextLink(start, state.pos, label, source_url(href), markdown))
    return True


def _track_code(state: StateInline, silent: bool) -> bool:
    start, count = state.pos, len(state.tokens)
    if not backtick(state, silent):
        return False
    if not silent and len(state.tokens) > count and state.tokens[-1].type == "code_inline":
        state.env["code"].append((start, state.pos))
    return True


def _track_image(state: StateInline, silent: bool) -> bool:
    start = state.pos
    if silent:
        return image(state, silent)
    # Image alt text is parsed separately, so its offsets are local to the label.
    env = state.env
    state.env = {**env, "links": [], "code": [], "images": []}
    try:
        if not image(state, silent):
            return False
    finally:
        state.env = env
    env["images"].append((start, state.pos))
    return True


def _track_emphasis(state: StateInline, silent: bool) -> bool:
    start = state.pos
    if not emphasis.tokenize(state, silent):
        return False
    count = state.pos - start
    if count:
        for offset, token in enumerate(state.tokens[-count:], start):
            token.meta["source_offset"] = offset
    return True


_MARKDOWN = MarkdownIt("commonmark", {"html": False})
_MARKDOWN.inline.ruler.at("link", _track_link)
_MARKDOWN.inline.ruler.at("autolink", _track_link)
_MARKDOWN.inline.ruler.at("backticks", _track_code)
_MARKDOWN.inline.ruler.at("image", _track_image)
_MARKDOWN.inline.ruler.at("emphasis", _track_emphasis)


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    url: str
    title: str | None
    domain: str
    accessed_at: datetime
    published_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class Citation:
    source_id: str
    block_index: int
    start_index: int
    end_index: int
    text: str
    context: str = ""


@dataclass(frozen=True, slots=True)
class SourceExcerpt:
    source_id: str
    text: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    sources: tuple[Source, ...] = ()
    citations: tuple[Citation, ...] = ()
    consulted_sources: tuple[Source, ...] = ()
    user_urls: tuple[str, ...] = ()
    generated_urls: tuple[str, ...] = ()
    invalid_annotations: int = 0
    text_block_count: int = 0
    excerpts: tuple[SourceExcerpt, ...] = ()

    def source_excerpts(self, byte_limit: int) -> list[dict[str, str]]:
        """Bound untrusted search snippets independently of generated citation spans."""
        selected = []
        links = {s.id: s.url for s in self.sources}
        for excerpt in self.excerpts:
            if url := links.get(excerpt.source_id):
                item = {"url": url, "text": excerpt.text}
                size = len(json.dumps(item, ensure_ascii=False).encode()) + 2
                if size <= byte_limit:
                    selected.append(item)
                    byte_limit -= size
        return selected

    def with_block_offset(self, preceding_blocks: int) -> "EvidenceBundle":
        return replace(
            self,
            text_block_count=self.text_block_count + preceding_blocks,
            citations=tuple(
                replace(citation, block_index=citation.block_index + preceding_blocks)
                for citation in self.citations
            ),
        )


def source_url(value: object) -> str:
    if not isinstance(value, str) or re.search(r'[\x00-\x20\x7f<>\\"]', value):
        return ""
    try:
        split = urlsplit(value)
        if (
            split.scheme not in {"http", "https"}
            or not split.hostname
            or split.username is not None
        ):
            return ""
        if split.port == 0:
            return ""
    except ValueError:
        return ""
    query = []
    for pair in split.query.split("&"):
        key = unquote_plus(pair.split("=", 1)[0]).lower()
        if key not in TRACKING_KEYS and not key.startswith("utm_"):
            query.append(pair)
    return urlunsplit((split.scheme, split.netloc, split.path, "&".join(query), split.fragment))


def urls(text: str) -> tuple[str, ...]:
    result: dict[str, None] = {}
    for match in URL_PATTERN.finditer(text):
        url = source_url(_bare_url(match[0]))
        if url:
            result[url] = None
    return tuple(result)


def _bare_url(value: str) -> str:
    value = value.rstrip(".,;:!?")
    while value.endswith(")") and value.count(")") > value.count("("):
        value = value[:-1]
    return value


def _navigation_url(url: str) -> str:
    return quote(_MARKDOWN.normalizeLink(url), safe=":/?#[]@!$&'*+,;=%~")


def _link_key(url: str) -> str:
    split = urlsplit(_navigation_url(url))
    return urlunsplit((split.scheme, split.netloc.lower(), split.path, split.query, split.fragment))


def _link_destination(url: str) -> str:
    # Keep literal entity-shaped query or fragment text through Markdown parsing.
    return ENTITY_AMPERSAND.sub("&amp;", _navigation_url(url))


def _citation_link(source: Source) -> str:
    return f"[({source.domain.removeprefix('www.')})]({_link_destination(source.url)})"


def render_research_citations(
    text: str, allowlist: dict[str, Source]
) -> tuple[str, EvidenceBundle]:
    # Strip model-authored links before inserting citations from trusted API annotations.
    text = re.sub(r"!?\[([^\[\]\n]+)\]\((?:[^()\n]|\([^()\n]*\))*\)", r"\1", text)
    text = URL_PATTERN.sub("", text)
    citations: list[Citation] = []
    cited: dict[str, Source] = {}

    def replace_marker(match: re.Match[str]) -> str:
        source = allowlist.get(match[1])
        if source is None:
            return ""
        cited[source.id] = source
        citations.append(Citation(source.id, 0, match.start(), match.end(), match[0]))
        return _citation_link(source)

    text = re.sub(r"\[\[([A-Za-z0-9_-]+)\]\]", replace_marker, text).strip()
    return text, EvidenceBundle(tuple(cited.values()), tuple(citations), text_block_count=1)


def _citation_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """Include parentheses that enclose only the existing citation marker."""
    while True:
        left, right = start, end
        while left > 0 and text[left - 1] in " \t":
            left -= 1
        while right < len(text) and text[right] in " \t":
            right += 1
        if (
            left == 0
            or text[left - 1] != "("
            or (left > 1 and text[left - 2] == "\\")
            or right == len(text)
            or text[right] != ")"
        ):
            return start, end
        start, end = left - 1, right + 1


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < right and left < end for left, right in spans)


def _markdown_spans(
    text: str,
) -> tuple[list[_TextLink], list[tuple[int, int]], list[tuple[int, int]]]:
    # Keep offsets in the original provider block, including CRLF and Unicode.
    line_offsets = [0, *(m.end() for m in re.finditer(r"\r\n?|\n", text)), len(text)]
    fenced = [
        (line_offsets[start], line_offsets[end])
        for start, end, _ in markdown_code_blocks(re.sub(r"\r\n?", "\n", text))
    ]
    env: dict[str, Any] = {"links": [], "code": [], "images": []}
    formatting = []
    cursor = 0
    for start, end in [*fenced, (len(text), len(text))]:
        # Inline delimiters cannot pair across a blank line or a code block.
        for paragraph in re.finditer(r"(?:[^\n]|\n(?![ \t\r]*\n))+", text[cursor:start]):
            offset = cursor + paragraph.start()
            local: dict[str, Any] = {"links": [], "code": [], "images": []}
            tokens = _MARKDOWN.inline.parse(paragraph[0], _MARKDOWN, local, []) or []
            openings = []
            for token in tokens:
                if token.type in {"em_open", "strong_open"}:
                    openings.append(token.meta["source_offset"] - len(token.markup) + 1)
                elif token.type in {"em_close", "strong_close"}:
                    end_marker = token.meta["source_offset"] + len(token.markup)
                    formatting.append((offset + openings.pop(), offset + end_marker))
            env["links"].extend(
                replace(item, start=item.start + offset, end=item.end + offset)
                for item in local["links"]
            )
            for kind in ("code", "images"):
                env[kind].extend((left + offset, right + offset) for left, right in local[kind])
        cursor = end
    code = fenced + env["code"]
    links: list[_TextLink] = env["links"]
    protected = code + env["images"] + [(item.start, item.end) for item in links]
    for match in URL_PATTERN.finditer(text):
        value = _bare_url(match[0])
        start, end = match.start(), match.start() + len(value)
        if start > 0 and text[start - 1] == "(" and text[end : end + 1] == ")":
            start, end = start - 1, end + 1
        if not _overlaps(start, end, protected) and (url := source_url(value)):
            links.append(_TextLink(start, end, "", url))
            protected.append((start, end))
    # Unlinked domain labels have no URL. Only use them as display text
    # accompanying a real citation at the same position.
    for match in DOMAIN_MARKER.finditer(text):
        if not _overlaps(*match.span(), protected):
            links.append(_TextLink(*match.span(), match[1], ""))
    return sorted(links, key=lambda item: item.start), code, formatting


def _render_citations(
    text: str,
    citations: list[Citation],
    sources: dict[str, Source],
    links: list[_TextLink],
    formatting: list[tuple[int, int]],
    supplied: tuple[str, ...],
) -> str:
    spans = sorted(formatting + [(item.start, item.end) for item in links])
    source_ranges: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for citation in citations:
        position = citation.end_index
        while position > citation.start_index and text[position - 1].isspace():
            position -= 1
        for left, right in spans:
            if left >= position:
                break
            if position < right:
                position = right
        locations = source_ranges[citation.source_id]
        start, end = citation.start_index, citation.end_index
        if locations and start < locations[-1][1] and "\n" not in text[start : locations[-1][1]]:
            old_start, old_end, old_position = locations.pop()
            start, end, position = old_start, max(end, old_end), max(position, old_position)
        locations.append((start, end, position))

    placements: dict[int, dict[str, Source]] = defaultdict(dict)
    ranges: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for source_id, locations in source_ranges.items():
        source = sources[source_id]
        for start, _, position in locations:
            placements[position][_link_key(source.url)] = source
            ranges[position].append((start, position))
    edits: dict[int, tuple[int, str]] = {}
    used: set[int] = set()
    unverified: set[int] = set()
    inserts: dict[int, str] = {}
    for position, group in sorted(placements.items()):
        domains = {source.domain.removeprefix("www.") for source in group.values()}
        placed = set()
        tail = scan_end = position
        for item in links:
            overlap = _overlaps(item.start, item.end, ranges[position])
            adjacent = item.start >= scan_end and ADJACENT.fullmatch(text, scan_end, item.start)
            if not overlap and not adjacent:
                if item.start >= position:
                    break
                continue
            scan_end = max(scan_end, item.end)
            label = item.label.strip()
            key = _link_key(item.url) if item.url else ""
            # Compare full normalized URLs. A bare domain has no destination
            # and can only be removed when its text matches an annotated host.
            if item.url:
                if key not in group:
                    if item.markdown and (
                        DOMAIN_MARKER.fullmatch(label) or SOURCE_LABEL.fullmatch(label)
                    ):
                        unverified.add(item.start)
                    continue
            elif item.markdown or item.label.lower().removeprefix("www.") not in domains:
                continue
            if item.start in used:
                continue
            is_source_label = (
                not item.url
                or not label
                or DOMAIN_MARKER.fullmatch(label)
                or SOURCE_LABEL.fullmatch(label)
                or label.strip("()").lower().removeprefix("www.") in domains
                or source_url(label) == item.url
            )
            if not is_source_label and item.url in supplied:
                # The user supplied a regular link, which keeps its own label
                # and destination even if a nearby claim cites the same page.
                continue
            used.add(item.start)
            left, right = item.start, item.end
            if is_source_label or not overlap:
                left, right = _citation_bounds(text, left, right)
            if key and key not in placed and (is_source_label or not overlap):
                placed.add(key)
                edits[left] = (right, _citation_link(group[key]))
            elif not is_source_label and overlap:
                edits[left] = (right, item.label)
            else:
                while left > (tail if adjacent else 0) and text[left - 1] in " \t":
                    left -= 1
                edits[left] = (right, "")
            tail = max(position, right)
            scan_end = max(scan_end, right)
        inserts[tail] = inserts.get(tail, "") + "".join(
            f" {_citation_link(source)}" for key, source in group.items() if key not in placed
        )

    for item in links:
        if not item.markdown or item.start in used or item.start not in unverified:
            continue
        if not item.url:
            edits[item.start] = (item.end, item.label)
            continue
        classification = "ссылка из запроса" if item.url in supplied else "ссылка без проверки"
        edits[item.start] = (
            item.end,
            f"[{item.label} — {classification}]({_link_destination(item.url)})",
        )
    rendered: list[str] = []
    cursor = 0
    for position in sorted(edits.keys() | inserts.keys()):
        if position < cursor:
            continue
        rendered.extend((text[cursor:position], inserts.get(position, "")))
        cursor = position
        if position in edits:
            cursor, replacement = edits[position]
            rendered.append(replacement)
    rendered.append(text[cursor:])
    return "".join(rendered)


def extract_evidence(
    response: Any,
    user_text: str = "",
    *,
    retain_citation_context: bool = False,
) -> tuple[str, EvidenceBundle]:
    seen: dict[str, Source] = {}
    cited: dict[str, Source] = {}
    consulted: dict[str, Source] = {}
    citations: list[Citation] = []
    original_blocks: list[str] = []
    rendered_blocks: list[str] = []
    invalid = 0
    accessed_at = datetime.now(UTC)
    supplied = urls(user_text)

    def get_source(item: Any) -> Source | None:
        url = source_url(getattr(item, "url", None))
        if not url:
            return None
        key = _link_key(url)
        if key not in seen:
            seen[key] = Source(
                f"s{len(seen) + 1}",
                url,
                getattr(item, "title", None),
                urlsplit(url).hostname or "",
                accessed_at,
            )
        return seen[key]

    for item in getattr(response, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            text = getattr(part, "text", None)
            if not isinstance(text, str) or not text:
                continue
            block_citations: list[Citation] = []
            links, code, formatting = _markdown_spans(text)
            seen_ranges = set()
            block_number = len(original_blocks)
            original_blocks.append(text)
            for annotation in getattr(part, "annotations", None) or []:
                if getattr(annotation, "type", None) != "url_citation":
                    continue
                start = getattr(annotation, "start_index", None)
                end = getattr(annotation, "end_index", None)
                if (
                    type(start) is not int
                    or type(end) is not int
                    or not 0 <= start < end <= len(text)
                ):
                    invalid += 1
                    continue
                if _overlaps(start, end, code) or (source := get_source(annotation)) is None:
                    invalid += 1
                    continue
                key = (source.id, start, end)
                if key in seen_ranges:
                    continue
                seen_ranges.add(key)
                excerpt = ""
                if retain_citation_context:
                    before = text[max(0, start - 450) : start]
                    excerpt = (
                        f"{before.rsplit(chr(10), 1)[-1]}{text[start : min(end, start + 450)]}"
                    )
                block_citations.append(
                    Citation(source.id, block_number, start, end, text[start:end], excerpt.strip())
                )
            block_citations.sort(key=lambda citation: (citation.start_index, citation.end_index))
            sources = {source.id: source for source in seen.values()}
            for citation in block_citations:
                source = sources[citation.source_id]
                cited[_link_key(source.url)] = source
            citations.extend(block_citations)
            rendered_blocks.append(
                _render_citations(
                    text,
                    block_citations,
                    sources,
                    links,
                    formatting,
                    supplied,
                )
            )
    snippets: dict[str, str] = {}
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) != "web_search_call":
            continue
        for entry in getattr(getattr(item, "action", None), "sources", None) or []:
            if (source := get_source(entry)) is not None:
                consulted[source.url] = source
        if getattr(item, "status", None) != "completed":
            continue
        # Some SDK versions expose results as untyped extra fields.
        for hit in getattr(item, "results", None) or ():
            raw_url = hit.get("url") if isinstance(hit, dict) else getattr(hit, "url", None)
            snippet = hit.get("snippet") if isinstance(hit, dict) else getattr(hit, "snippet", None)
            url = source_url(raw_url)
            if not url or not isinstance(snippet, str) or not snippet.strip():
                continue
            source = cited.get(_link_key(url))
            if source and source.id not in snippets and len(snippets) < 8:
                snippets[source.id] = snippet.strip()[:1200]

    raw = "\n".join(original_blocks) or str(getattr(response, "output_text", None) or "")
    text = "\n".join(rendered_blocks) if rendered_blocks else raw
    return text.strip(), EvidenceBundle(
        tuple(cited.values()),
        tuple(citations),
        tuple(consulted.values()),
        supplied,
        tuple(url for url in urls(raw) if _link_key(url) not in cited and url not in supplied),
        invalid,
        len(original_blocks) or int(bool(raw)),
        tuple(SourceExcerpt(key, value) for key, value in snippets.items()),
    )
