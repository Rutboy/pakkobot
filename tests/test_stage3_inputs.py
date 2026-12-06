import pytest

from pakko.telegram.albums import Albums
from pakko.telegram.rich import rich_html
from pakko.telegram.voice import voice_duration


def test_rich_renderer_escapes_model_html_and_preserves_citations():
    html = rich_html(
        "## Heading\n\n| Result | Evidence |\n| --- | --- |\n"
        '| OK | [↗1](https://example.test/) |\n\n<img src="https://invalid.test/a">'
    )
    assert "<table>" in html
    assert 'href="https://example.test/"' in html
    assert "<img" not in html
    assert "&lt;img" in html


def test_ogg_metadata_cannot_claim_voice_duration_without_opus_stream():
    with pytest.raises(ValueError):
        voice_duration(b"OggS" + b"\0" * 50)


async def test_album_is_sorted_and_late_duplicate_is_ignored():
    albums = Albums(wait_seconds=0.01, limit=2)
    key = (12, 3, "abc", 14)
    import asyncio

    pending = asyncio.create_task(albums.collect(key, 2, "second"))
    await asyncio.sleep(0)
    assert await albums.collect(key, 1, "first") is None
    assert await albums.collect(key, 2, "dup") is None
    assert await pending == ("first", "second")
    assert await albums.collect(key, 3, "late") is None
