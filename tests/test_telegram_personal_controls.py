from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

from aiogram import Bot, Dispatcher
from aiogram.methods import SendMessage
from aiogram.types import CallbackQuery, Chat, Message, MessageEntity, Update, User

from pakko.assistant import AssistantService
from pakko.config import Settings
from pakko.llm.client import OpenAIResponsesClient
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.memory.service import MemoryService
from pakko.request import RequestSlots
from pakko.scheduling import ReminderService
from pakko.summarization.service import SummarizationService
from pakko.telegram.handlers import build_router


async def test_private_controls_ignore_quoted_commands_and_unauthorized_callbacks(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="placeholder",
        database_path=tmp_path / "personal-controls.db",
        enable_long_term_memory=True,
        enable_reminders=True,
        telegram_streaming_mode="off",
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    llm = AsyncMock(spec=OpenAIResponsesClient)
    memory = MemoryService(settings, repository)
    assistant = AssistantService(
        settings, memory, llm, SummarizationService(settings, repository, llm)
    )
    dp = Dispatcher()
    dp.include_router(build_router(settings, assistant, repository, RequestSlots(settings)))
    private = Chat(id=5, type="private")
    owner = User(id=5, first_name="User", is_bot=False)

    def message(id, text, *, chat=private, entity=None):
        return Message(
            chat=chat,
            from_user=owner,
            message_id=id,
            date=datetime.now(UTC),
            text=text,
            entities=[MessageEntity(type=entity, offset=0, length=len(text))] if entity else None,
        )

    await memory.long_term.set_mode(owner.id, "explicit")
    async with Bot("123456:placeholder") as bot:
        with patch.object(Bot, "__call__", new_callable=AsyncMock) as send:
            await dp.feed_update(
                bot, Update(update_id=1, message=message(1, "Запомни, что я работаю на Windows"))
            )
            (record,) = await memory.long_term.list_records(owner.id)
            assert record.content == "я работаю на Windows"
            for index, chat in enumerate(
                (Chat(id=-10, type="group"), Chat(id=6, type="private")), 2
            ):
                button = CallbackQuery(
                    id=str(index),
                    chat_instance="test",
                    from_user=owner,
                    data=f"pm:delete:{record.id}:{record.revision}",
                    message=message(index, "panel", chat=chat),
                )
                await dp.feed_update(bot, Update(update_id=index, callback_query=button))
            assert (await memory.long_term.list_records(owner.id))[0].id == record.id
            await dp.feed_update(
                bot, Update(update_id=5, message=message(5, "/timezone Europe/Moscow"))
            )
            quoted = message(6, "Напомни через три часа проверить документ", entity="blockquote")
            await dp.feed_update(bot, Update(update_id=6, message=quoted))
            reminders = ReminderService(settings, repository)
            assert not await reminders.list_reminders(owner.id)
            direct = message(7, "Напомни через три часа проверить документ")
            await dp.feed_update(bot, Update(update_id=7, message=direct))
            await dp.feed_update(bot, Update(update_id=8, message=direct))
            jobs = await reminders.list_reminders(owner.id)
            assert [job.spec.content for job in jobs] == ["проверить документ"]
            assert any(
                isinstance(call.args[0], SendMessage)
                and "Напоминание сохранено" in call.args[0].text
                for call in send.await_args_list
            )
