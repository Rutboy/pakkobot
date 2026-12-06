import re
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote, unquote_plus, urlsplit, urlunsplit

TRACKING_KEYS = {"fbclid", "gclid", "yclid", "mc_cid", "mc_eid", "igshid"}
URL_PATTERN = re.compile(r'https?://[^\s<>\[\]"]+')
MARKDOWN_LINK = re.compile(r"\[([^][\n]+)]\((https?://(?:[^\s()]|\([^\s()]*\))+)\)")
FORMATTED_SPAN = re.compile(r"\*\*[^\n]+?\*\*|`[^`\n]+`")
FENCED_CODE = re.compile(r"^```[^\n]*\n.*?(?:^```[^\n]*$|\Z)", re.M | re.S)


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


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    sources: tuple[Source, ...] = ()
    citations: tuple[Citation, ...] = ()
    consulted_sources: tuple[Source, ...] = ()
    user_urls: tuple[str, ...] = ()
    generated_urls: tuple[str, ...] = ()
    invalid_annotations: int = 0

    def with_block_offset(self, preceding_blocks: int) -> "EvidenceBundle":
        return replace(
            self,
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
        value = match[0].rstrip(".,;:!?")
        while value.endswith(")") and value.count(")") > value.count("("):
            value = value[:-1]
        url = source_url(value)
        if url:
            result[url] = None
    return tuple(result)


def _qualify_links(
    segment: str,
    start: int,
    valid: list[tuple[int, int, Any]],
    supplied: tuple[str, ...],
) -> str:
    code = [match.span() for match in FENCED_CODE.finditer(segment)]
    code.extend(
        match.span() for match in FORMATTED_SPAN.finditer(segment) if match[0].startswith("`")
    )

    def qualify(match: re.Match[str]) -> str:
        if any(left <= match.start() < right for left, right in code):
            return match[0]
        url = source_url(match[2])
        if not url:
            return match[1]
        left, right = start + match.start(), start + match.end()
        if any(
            left < cite_end
            and cite_start < right
            and source_url(getattr(annotation, "url", None)) == url
            for cite_start, cite_end, annotation in valid
        ):
            return match[1]
        classification = "ссылка из запроса" if url in supplied else "ссылка без проверки"
        destination = quote(url, safe=":/?#[]@!$&'*+,;=%~")
        return f"[{match[1]} — {classification}]({destination})"

    return MARKDOWN_LINK.sub(qualify, segment)


def extract_evidence(
    response: Any,
    user_text: str = "",
    *,
    search_available: bool = True,
    label_unverified: bool = True,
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
        if url not in seen:
            seen[url] = Source(
                f"s{len(seen) + 1}",
                url,
                getattr(item, "title", None),
                urlsplit(url).hostname or "",
                accessed_at,
            )
        return seen[url]

    for item in getattr(response, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            text = getattr(part, "text", None)
            if not isinstance(text, str) or not text:
                continue
            valid = []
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
                if not source_url(getattr(annotation, "url", None)):
                    invalid += 1
                    continue
                if any(
                    start < right and left < end
                    for left, right in (
                        *(match.span() for match in FENCED_CODE.finditer(text)),
                        *(
                            match.span()
                            for match in FORMATTED_SPAN.finditer(text)
                            if match[0].startswith("`")
                        ),
                    )
                ):
                    invalid += 1
                    continue
                valid.append((start, end, annotation))
            seen_ranges = set()
            placements: dict[int, dict[int, Source]] = defaultdict(dict)
            fences = [match.span() for match in FENCED_CODE.finditer(text)]
            fence_ends = {end for _, end in fences}
            spans = sorted(
                [match.span() for match in MARKDOWN_LINK.finditer(text)]
                + [match.span() for match in FORMATTED_SPAN.finditer(text)]
                + [match.span() for match in URL_PATTERN.finditer(text)]
                + fences
            )
            # Boundaries inside Markdown links, bold spans and code move to their closing delimiter.
            for start, end, annotation in sorted(valid, key=lambda value: value[:2]):
                source = get_source(annotation)
                assert source is not None
                key = (source.id, start, end)
                if key in seen_ranges:
                    continue
                seen_ranges.add(key)
                cited[source.url] = source
                number = int(source.id[1:])
                citations.append(Citation(source.id, block_number, start, end, text[start:end]))
                position = end
                for left, right in spans:
                    if left >= position:
                        break
                    if left < position < right:
                        position = max(position, right)
                placements[position][number] = source

            cursor = 0
            rendered = []
            for end, links in sorted(placements.items()):
                segment = text[cursor:end]
                if search_available and label_unverified:
                    segment = _qualify_links(segment, cursor, valid, supplied)
                rendered.append(segment)
                if end in fence_ends:
                    rendered.append("\n")
                for number, source in sorted(links.items()):
                    link = quote(source.url, safe=":/?#[]@!$&'*+,;=%~")
                    rendered.append(f" [↗{number}]({link})")
                cursor = end
            segment = text[cursor:]
            rendered.append(
                _qualify_links(segment, cursor, valid, supplied)
                if search_available and label_unverified
                else segment
            )
            rendered_blocks.append("".join(rendered))
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) != "web_search_call":
            continue
        for entry in getattr(getattr(item, "action", None), "sources", None) or []:
            if (source := get_source(entry)) is not None:
                consulted[source.url] = source

    raw = "\n".join(original_blocks) or str(getattr(response, "output_text", None) or "")
    text = "\n".join(rendered_blocks) if rendered_blocks else raw
    return text.strip(), EvidenceBundle(
        tuple(cited.values()),
        tuple(citations),
        tuple(consulted.values()),
        supplied,
        tuple(url for url in urls(raw) if url not in cited and url not in supplied),
        invalid,
    )
