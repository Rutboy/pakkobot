from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiogram.types import InlineKeyboardButton

from pakko.config import Settings
from pakko.memory.repository import AnswerLink, SQLiteMemoryRepository
from pakko.telegram.actions import action_keyboard, inline_button, send_sources


def test_keyboard_groups_actions_and_highlights_only_the_selected_rating():
    link = SimpleNamespace(
        link_id="aa" * 16,
        actions=("sources", "more", "recheck", "helpful", "error", "no_search"),
        sources=(("One", "https://example.test/"),),
    )
    expected = [
        [("📚 Источники (1)", "primary")],
        [("Подробнее", None)],
        [("🔄 Перепроверить", None)],
        [("👍 Полезно", None), ("👎 Есть ошибка", None)],
    ]
    for rating, selected in (
        (None, expected[-1]),
        ("helpful", [("✓ Полезно", "success"), ("👎 Есть ошибка", None)]),
        ("error", [("👍 Полезно", None), ("✓ Есть ошибка", "danger")]),
    ):
        keyboard = action_keyboard(link, "ru", rating=rating)
        assert [
            [(button.text, button.style) for button in row] for row in keyboard.inline_keyboard
        ] == [*expected[:-1], selected]
        assert all(
            1 <= len(button.callback_data.encode()) <= 64
            for row in keyboard.inline_keyboard
            for button in row
        )


def test_older_sdk_uses_neutral_buttons_with_selected_label(monkeypatch):
    monkeypatch.delitem(InlineKeyboardButton.model_fields, "style")
    button = inline_button("✓ Helpful", "a:helpful:answer", style="success")
    assert button.text == "✓ Helpful"
    assert "style" not in button.model_dump(exclude_none=True)


async def test_answer_actions_expire_on_clear_and_claim_only_once(tmp_path):
    repo = SQLiteMemoryRepository(tmp_path / "memory.db")
    await repo.init()
    route = await repo.conversation(42, 2, None)
    context = await repo.get_context(route.context_id, 10)
    link = AnswerLink(
        "aa" * 16,
        42,
        2,
        42,
        (13, 14),
        ("more", "sources", "helpful", "error"),
        (("Source", "https://example.test/"),),
        (),
        600,
        "model",
        "v3",
        "factual",
        True,
        False,
    )
    assert await repo.append_exchange(
        route.context_id, "question", "answer", context.generation, link=link
    )
    latest = await repo.answer_link(route.context_id, 42)
    assert latest and latest.link_id == link.link_id
    stored = await repo.answer_link(route.context_id, 42, link_id=link.link_id, message_id=14)
    assert stored and stored.sources == link.sources
    assert not await repo.answer_link(route.context_id, 43, link_id=link.link_id, message_id=14)
    assert not await repo.answer_link(route.context_id, 42, link_id=link.link_id, message_id=13)
    settings = Settings(
        _env_file=None, telegram_bot_token="123456:placeholder", openai_api_key="placeholder"
    )
    action = (link.link_id, "more", route.context_id)
    assert await repo.admit_message(42, 0, 42, settings, action=action)
    assert not await repo.admit_message(42, 0, 42, settings, action=action)
    assert await repo.rate_answer(link.link_id, 43, "helpful")
    assert await repo.rate_answer(link.link_id, 43, "error")
    await repo.clear_chat(route.context_id)
    assert not await repo.answer_link(route.context_id, 42, link_id=link.link_id)
    assert not await repo.rate_answer(link.link_id, 43, "helpful")


async def test_group_source_panel_is_recipient_only_and_omits_consulted_pages():
    message = SimpleNamespace(chat=SimpleNamespace(type="supergroup"), answer=AsyncMock())
    linked = SimpleNamespace(
        sources=(("Title & author", "https://cited.test/"),),
        consulted=(("Consulted", "https://consulted.test/"),),
    )
    await send_sources(message, linked, "en", 44, callback_id="99")
    args, kwargs = message.answer.await_args
    assert args == (
        'Cited sources\n1. <a href="https://cited.test/">Title &amp; author</a> · cited.test',
    )
    assert kwargs["ephemeral_message_parameters"].receiver_user_id == 44
    assert kwargs["ephemeral_message_parameters"].callback_query_id == "99"
