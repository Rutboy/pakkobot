from collections.abc import Iterator

from markdown_it import MarkdownIt

_BLOCKS = MarkdownIt("commonmark", {"html": False})


def markdown_code_blocks(text: str) -> Iterator[tuple[int, int, str]]:
    """Yield source line ranges and literal content for fenced or indented code."""
    for token in _BLOCKS.block.parse(text, _BLOCKS, {}, []) or ():
        if token.type in {"fence", "code_block"} and token.map:
            start, end = token.map
            yield start, end, token.content.removesuffix("\n")
