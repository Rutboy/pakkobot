from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import SendMessage

from pakko.config import Settings
from pakko.request import RequestBudget
from pakko.telegram import handlers
from pakko.telegram.formatting import TelegramChunk


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        max_input_file_bytes=8,
    )


async def test_html_parse_fallback_disables_default_mode_and_sends_readable_text(
    settings: Settings,
) -> None:
    answer = AsyncMock(
        side_effect=[
            TelegramBadRequest(SendMessage(chat_id=1, text="ignored"), "can't parse entities"),
            None,
        ]
    )
    await handlers._answer_chunk_safely(
        SimpleNamespace(answer=answer),
        TelegramChunk("<b>hello &amp; world</b>", "hello & world"),
        None,
        RequestBudget.start(settings),
        0,
    )
    assert answer.await_args.args[0] == "hello & world"
    assert answer.await_args.kwargs["parse_mode"] is None


async def test_download_stops_when_stream_exceeds_limit(settings: Settings) -> None:
    async def download(path: str, *, destination: object, **kwargs: object) -> None:
        destination.write(b"%PDF-12")
        destination.write(b"more data")
        pytest.fail("download continued past the byte limit")

    bot = SimpleNamespace(
        get_file=AsyncMock(return_value=SimpleNamespace(file_path="path", file_size=None)),
        download_file=download,
    )
    document = SimpleNamespace(
        file_name="report.pdf",
        mime_type="application/pdf",
        file_id="id",
        file_size=None,
        file_unique_id="unique",
    )
    attachments, rejected = await handlers._collect_input_attachments(
        SimpleNamespace(bot=bot, photo=[], document=document),
        settings,
    )
    assert not attachments
    assert rejected


async def test_download_rejects_spoofed_pdf(settings: Settings) -> None:
    async def download(path: str, *, destination: object, **kwargs: object) -> None:
        destination.write(b"not pdf")

    message = SimpleNamespace(
        photo=[],
        document=SimpleNamespace(
            file_name="report.pdf",
            mime_type="application/pdf",
            file_id="id",
            file_size=7,
            file_unique_id="unique",
        ),
        bot=SimpleNamespace(
            get_file=AsyncMock(return_value=SimpleNamespace(file_path="path", file_size=7)),
            download_file=download,
        ),
    )
    attachments, rejected = await handlers._collect_input_attachments(message, settings)
    assert not attachments
    assert rejected
