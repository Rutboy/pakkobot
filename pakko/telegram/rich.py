import re
from html import escape
from urllib.parse import urlsplit

from markdown_it import MarkdownIt

MAX_RICH_CHARS = 32_768
_MARKDOWN = MarkdownIt("commonmark", {"html": False, "maxNesting": 32}).enable("table")
_MARKDOWN.disable(["image", "html_inline", "html_block", "autolink"])
_MATH = re.compile(r"(?<![\w$])\$([^$\n]{1,250})\$(?![\w$])")


def _safe_link(url: str) -> bool:
    try:
        target = urlsplit(url)
        return (
            target.scheme in {"http", "https"}
            and bool(target.hostname)
            and target.username is None
            and target.password is None
            and len(url) <= 2048
        )
    except ValueError:
        return False


_MARKDOWN.validateLink = _safe_link  # type: ignore[method-assign]


def rich_html(text: str) -> str:
    """Render a bounded subset of Markdown as Telegram's Rich HTML."""
    if len(text.encode("utf-16-le")) // 2 > MAX_RICH_CHARS:
        raise ValueError("Rich message text exceeds the rendering limit")
    tokens = _MARKDOWN.parse(text)
    if len(tokens) > 500:
        raise ValueError("Rich message has too many blocks")
    columns = 0
    for token in tokens:
        if token.level >= 15:
            raise ValueError("Rich message has too many nested blocks")
        for child in token.children or ():
            if token.level + child.level >= 15:
                raise ValueError("Rich message has too much nested formatting")
            if child.type == "text" and "$" in child.content:
                escaped = escape(child.content, quote=False)
                formatted = _MATH.sub(r"<tg-math>\1</tg-math>", escaped)
                if formatted != escaped:
                    child.type = "html_inline"
                    child.content = formatted
        if token.type == "tr_open":
            columns = 0
        if token.type in {"th_open", "td_open"}:
            columns += 1
            if columns > 20:
                raise ValueError("Rich message table has too many columns")
            style = token.attrs.pop("style", None)
            if style in {"text-align:left", "text-align:center", "text-align:right"}:
                token.attrSet("align", style.split(":")[1])
        if token.type == "fence" and len(token.info) > 32:
            token.info = ""
        if token.type == "blockquote_open" and token.map and token.map[1] - token.map[0] > 4:
            token.attrSet("expandable", "")
        if token.type == "fence" and token.info.strip() in {"math", "latex"}:
            token.type = "html_block"
            token.content = (
                "<tg-math-block>" + escape(token.content, quote=False) + "</tg-math-block>"
            )
    rendered = _MARKDOWN.renderer.render(tokens, _MARKDOWN.options, {})
    return re.sub(r"</?(?:thead|tbody)>\n?", "", rendered)
