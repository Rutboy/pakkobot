import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from struct import pack
from unittest.mock import AsyncMock, patch

import pytest
from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError, TelegramRetryAfter
from aiogram.methods import (
    DeleteMessage,
    EditMessageReplyMarkup,
    SendMessage,
    SendMessageDraft,
    SendRichMessage,
)
from aiogram.types import Chat, Message, MessageGenerationStopped, PhotoSize, Update, User, Voice

from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.llm.client import LLMResult, LLMUsage, OpenAIResponsesClient
from pakko.memory import MemoryService, SQLiteMemoryRepository
from pakko.memory.repository import DeliveryReceipt
from pakko.request import RequestSlots, Stage
from pakko.summarization import SummarizationService
from pakko.telegram.handlers import build_router


@pytest.fixture
async def runtime(tmp_path: Path, request):
    profile = getattr(request, "param", None)
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "test.sqlite3",
        telegram_delivery_retries=1,
        search_strategy="always",
        citation_strategy="legacy",
        answer_verification="off",
        telegram_rich_messages=profile == "rich",
        enable_voice_messages=profile == "voice",
        max_attachments=4 if profile == "album" else 1,
    )
    if profile != "default":
        settings.telegram_streaming_mode = "off"
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    llm = AsyncMock(spec=OpenAIResponsesClient)
    summary = SummarizationService(settings, repository, llm)
    assistant = AssistantService(settings, MemoryService(settings, repository), llm, summary)
    dispatcher = Dispatcher()
    dispatcher.include_router(build_router(settings, assistant, repository, RequestSlots(settings)))
    async with Bot(settings.telegram_bot_token.get_secret_value()) as bot:
        yield bot, dispatcher, llm, repository


def message_update(update_id: int = 1, text: str = "question", message_id: int = 10) -> Update:
    return Update(
        update_id=update_id,
        message=Message(
            message_id=message_id,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
            text=text,
            from_user=User(id=1, is_bot=False, first_name="Test"),
        ),
    )


async def test_repeated_update_only_generates_once_even_if_status_delete_fails(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    status_sent = asyncio.Event()
    deletion_attempted = False
    sent = []

    async def generate(*args, budget, **kwargs):
        budget.report(Stage.SEARCH)
        async with asyncio.timeout(3):
            await status_sent.wait()
        return LLMResult("visible answer", LLMUsage(), "model", [], True)

    async def telegram(bot, method, **kwargs):
        nonlocal deletion_attempted
        if isinstance(method, DeleteMessage):
            deletion_attempted = True
            raise TelegramForbiddenError(method, "cannot delete status")
        sent.append(method.text)
        status_sent.set()
        return Message(
            message_id=11,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    llm.create_response.side_effect = generate
    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
        await dispatcher.feed_update(bot, message_update(update_id=2))
    assert llm.create_response.await_count == 1
    assert deletion_attempted
    assert sent[-1] == "visible answer"
    assert [row.content for row in await repository.list_messages(1)] == [
        "question",
        "visible answer",
    ]


async def test_partial_delivery_retries_only_the_unsent_chunk(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    first = ("a" * 100 + "\n") * 40
    llm.create_response.return_value = LLMResult(
        first + "\n" + "LAST " * 500,
        LLMUsage(),
        "model",
        [],
        True,
    )
    attempts: list[str] = []

    async def telegram(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            return True
        assert isinstance(method, SendMessage)
        attempts.append(method.text)
        if len(attempts) == 2:
            raise TelegramRetryAfter(method, "slow down", retry_after=0)
        if len(attempts) == 3:
            raise TelegramForbiddenError(method, "cannot send remaining chunk")
        return Message(
            message_id=11,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
    assert len(attempts) == 4
    assert attempts[1] == attempts[2]
    assert attempts[0] != attempts[1]
    stored = (await repository.list_messages(1))[-1].content
    assert stored.endswith("[Ответ доставлен частично.]")
    assert "LAST" not in stored


async def test_clear_during_generation_discards_the_old_answer(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    generating = asyncio.Event()
    resume = asyncio.Event()
    sent = []

    async def create(*args, **kwargs):
        generating.set()
        await resume.wait()
        return LLMResult("obsolete answer", LLMUsage(), "model", [], True)

    llm.create_response.side_effect = create

    async def telegram(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            return True
        sent.append(method.text)
        return Message(
            message_id=11,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(2):
            request = asyncio.create_task(dispatcher.feed_update(bot, message_update()))
            await generating.wait()
            await dispatcher.feed_update(bot, message_update(2, "очисти память", message_id=12))
            resume.set()
            await request
    assert "obsolete answer" not in sent
    assert any("Контекст очищен" in text for text in sent)
    assert (await repository.status(1)).message_count == 0


async def test_history_contains_the_actual_plain_fallback(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    llm.create_response.return_value = LLMResult(
        "**Read** [source](https://example.test/guide)", LLMUsage(), "model", [], True
    )
    fallback = []

    async def telegram(bot, method, **kwargs):
        if isinstance(method, DeleteMessage):
            return True
        if method.text.startswith("<b>"):
            raise TelegramBadRequest(method, "can't parse entities")
        if method.parse_mode is None:
            fallback.append(method.text)
        return Message(
            message_id=11,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
        ).as_(bot)

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
    assert fallback == ["Read source\n\nhttps://example.test/guide"]
    assert (await repository.list_messages(1))[-1].content == fallback[0]


@pytest.mark.parametrize("runtime", ["default"], indirect=True)
async def test_native_stop_cancels_the_matching_topic_without_saving_history(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    draft = asyncio.Event()
    seen = []
    topic = message_update()
    assert topic.message
    topic = topic.model_copy(
        update={
            "message": topic.message.model_copy(
                update={"is_topic_message": True, "message_thread_id": 7}
            )
        }
    )

    async def generate(*args, budget, **kwargs):
        budget.report(Stage.GENERATION)
        await asyncio.Future()

    async def telegram(bot, method, **kwargs):
        seen.append(method)
        if isinstance(method, SendMessageDraft):
            draft.set()
            return True
        assert isinstance(method, SendMessage)
        return Message(
            message_id=21,
            date=datetime.now(UTC),
            chat=topic.message.chat,
            message_thread_id=7,
            is_topic_message=True,
        ).as_(bot)

    llm.create_response.side_effect = generate
    with patch.object(bot.session, "make_request", telegram):
        async with asyncio.timeout(4):
            pending = asyncio.create_task(dispatcher.feed_update(bot, topic))
            await draft.wait()
            assert seen[0].can_stop and seen[0].message_thread_id == 7
            stopped = Update(
                update_id=2,
                stopped_message_generation=MessageGenerationStopped(
                    chat=topic.message.chat,
                    draft_id=seen[0].draft_id,
                    message_thread_id=7,
                ),
            )
            await dispatcher.feed_update(bot, stopped)
            await pending
    assert len(seen) == 2
    assert seen[-1].message_thread_id == 7
    assert "остановлена" in seen[-1].text
    route = await repository.conversation(1, 7, None)
    assert not await repository.list_messages(route.context_id)


async def test_private_mode_answers_without_saving_the_exchange(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    llm.create_response.return_value = LLMResult("visible answer", LLMUsage(), "model", [], True)
    previous = await repository.conversation(1, None, None, legacy_private=True)
    assert await repository.set_conversation_preference(previous, "ttl_seconds", 0)
    sent = []

    async def telegram(bot, method, **kwargs):
        assert isinstance(method, SendMessage)
        sent.append(method.text)
        return Message(message_id=11, date=datetime.now(UTC), chat=Chat(id=1, type="private")).as_(
            bot
        )

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
    assert sent == ["visible answer"]
    route = await repository.conversation(1, None, None, legacy_private=True)
    assert route.private
    assert not await repository.list_messages(route.context_id)


@pytest.mark.parametrize("runtime", ["rich"], indirect=True)
async def test_rich_rejection_falls_back_without_second_generation(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    llm.create_response.return_value = LLMResult(
        "## Heading\n\n**answer**", LLMUsage(), "model", [], True
    )
    seen = []

    async def telegram(bot, method, **kwargs):
        seen.append(method)
        if isinstance(method, SendRichMessage):
            assert "<h2>Heading</h2>" in method.rich_message.html
            raise TelegramBadRequest(method, "unsupported rich message")
        return Message(message_id=11, date=datetime.now(UTC), chat=Chat(id=1, type="private")).as_(
            bot
        )

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
    assert [type(method) for method in seen] == [SendRichMessage, SendMessage]
    assert "<b>answer</b>" in seen[1].text
    assert llm.create_response.await_count == 1
    assert (await repository.list_messages(1))[-1].content == "## Heading\n\n**answer**"


@pytest.mark.parametrize("runtime", ["rich"], indirect=True)
async def test_long_answer_over_rich_limit_preserves_every_part_and_citation(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    url = "https://example.test/guide"
    paragraphs = [f"Section {i:02} " + "🔍" * 1000 for i in range(35)]
    text = "\n\n".join(paragraphs + [f"Last paragraph [1]({url})"])
    llm.create_response.return_value = LLMResult(text, LLMUsage(), "model", [], True)
    sent = []

    async def telegram(bot, method, **kwargs):
        if isinstance(method, EditMessageReplyMarkup):
            assert method.message_id == 100 + len(sent)
            return True
        assert isinstance(method, SendMessage)
        sent.append(method.text)
        return Message(
            message_id=100 + len(sent), date=datetime.now(UTC), chat=Chat(id=1, type="private")
        ).as_(bot)

    with patch.object(bot.session, "make_request", telegram):
        await dispatcher.feed_update(bot, message_update())
    assert len(sent) > 1
    expected = "\n\n".join(paragraphs + [f'Last paragraph <a href="{url}">1</a>'])
    assert "".join(sent) == expected
    assert (await repository.list_messages(1))[-1].content == text


async def test_reply_does_not_restore_bot_text_from_expired_context(runtime) -> None:
    bot, dispatcher, llm, repository = runtime
    with patch.object(repository, "_now", return_value=datetime.now(UTC) - timedelta(hours=2)):
        await repository.append_exchange(
            1,
            "old user input",
            "expired bot text",
            receipt=DeliveryReceipt(1, (11,)),
        )
    update = message_update(2, "fresh question", message_id=12)
    assert update.message
    old_reply = update.message.model_copy(
        update={
            "message_id": 11,
            "text": "expired bot text",
            "from_user": User(id=bot.id, first_name="Pakko", is_bot=True),
        }
    )
    update = update.model_copy(
        update={"message": update.message.model_copy(update={"reply_to_message": old_reply})}
    )
    llm.create_response.return_value = LLMResult("fresh answer", LLMUsage(), "model", [], True)
    sent = update.message.model_copy(update={"message_id": 13, "text": "fresh answer"})

    with patch.object(bot.session, "make_request", AsyncMock(return_value=sent.as_(bot))):
        await dispatcher.feed_update(bot, update)
    assert llm.create_response.await_count == 1
    assert "expired bot text" not in repr(llm.create_response.await_args)


@pytest.mark.parametrize("runtime", ["voice"], indirect=True)
async def test_voice_transcript_reaches_the_normal_answer_pipeline(runtime) -> None:
    bot, dispatcher, llm, repository = runtime

    def page(number: int, flags: int, granule: int, packet: bytes) -> bytes:
        return (
            b"OggS\x00"
            + bytes([flags])
            + pack("<QIII", granule, 1, number, 0)
            + bytes([1, len(packet)])
            + packet
        )

    audio = (
        page(0, 2, 0, b"OpusHead\x01\x01" + bytes(9))
        + page(1, 0, 0, b"OpusTags" + bytes(8))
        + page(2, 4, 960, b"\xf8\xff\xfe")
    )
    update = message_update()
    assert update.message
    voice = update.message.model_copy(
        update={
            "text": None,
            "voice": Voice(
                file_id="audio", file_unique_id="voice-1", duration=1, file_size=len(audio)
            ),
        }
    )
    update = update.model_copy(update={"message": voice})
    llm.transcribe_voice.return_value = "Расскажи о фотосинтезе"
    llm.create_response.return_value = LLMResult("visible answer", LLMUsage(), "model", [], True)
    delivered = voice.model_copy(update={"message_id": 11, "text": "visible answer"})
    with (
        patch("pakko.telegram.handlers._download_file_bytes", AsyncMock(return_value=audio)),
        patch.object(bot.session, "make_request", AsyncMock(return_value=delivered.as_(bot))),
    ):
        await dispatcher.feed_update(bot, update)
    assert llm.transcribe_voice.await_count == 1
    assert llm.transcribe_voice.await_args.args[:2] == (audio, 1)
    assert llm.create_response.await_count == 1
    assert [row.content for row in await repository.list_messages(1)] == [
        "Расскажи о фотосинтезе",
        "visible answer",
    ]


@pytest.mark.parametrize("runtime", ["album"], indirect=True)
async def test_album_reaches_the_model_once_with_both_images_in_order(runtime) -> None:
    bot, dispatcher, llm, _ = runtime
    updates = []
    for msg_id, caption in ((31, None), (30, "Compare these photos")):
        update = message_update(update_id=msg_id, message_id=msg_id)
        assert update.message
        item = update.message.model_copy(
            update={
                "text": None,
                "caption": caption,
                "media_group_id": "album-1",
                "photo": [
                    PhotoSize(file_id=str(msg_id), file_unique_id=str(msg_id), width=20, height=20)
                ],
            }
        )
        updates.append(update.model_copy(update={"message": item}))
    llm.create_response.return_value = LLMResult("visible answer", LLMUsage(), "model", [], True)
    answer = Message(message_id=32, date=datetime.now(UTC), chat=Chat(id=1, type="private")).as_(
        bot
    )
    download = AsyncMock(side_effect=[b"\xff\xd8\xffone", b"\xff\xd8\xfftwo"])
    with (
        patch("pakko.telegram.attachments._download_file_bytes", download),
        patch.object(bot.session, "make_request", AsyncMock(return_value=answer)),
    ):
        await asyncio.gather(*(dispatcher.feed_update(bot, update) for update in updates))
    assert [call.args[1] for call in download.await_args_list] == ["30", "31"]
    assert llm.create_response.await_count == 1
    content = llm.create_response.await_args.args[0][-1]["content"]
    assert content[0]["type"] == "input_text"
    assert "Compare these photos" in content[0]["text"]
    assert [item["type"] for item in content[1:]] == ["input_image", "input_image"]
