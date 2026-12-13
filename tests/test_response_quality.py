from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from evals.run import BenchmarkSettings, load_scenarios
from pakko.assistant.assessment import DraftIssue, DraftRepair, DraftReview, assess_result
from pakko.assistant.verification import REVIEW_NOTICE, UNSAFE_ANSWER, verify_answer
from pakko.llm.client import LLMInputAttachment, LLMResult, LLMUsage, OpenAIResponsesClient
from pakko.llm.context import build_context
from pakko.llm.evidence import extract_evidence
from pakko.memory.repository import MessageRecord
from pakko.request import RequestBudget
from pakko.search.decision import plan_request
from pakko.tools.control import TaskDecision


def settings(**overrides):
    return BenchmarkSettings(telegram_bot_token="123:test", openai_api_key="test", **overrides)


@pytest.mark.parametrize(
    ("query", "attachment", "history", "reply", "policy"),
    [
        ("Переведи статью и проверь изложенные факты", True, None, None, "required"),
        ("Найди ошибку в моих рассуждениях", False, None, None, "disabled"),
        ("Посчитай стоимость покупки по текущему курсу валют", False, None, None, "required"),
        ("Проанализируй документ и проверь актуальность данных", True, None, None, "required"),
        ("Напиши пост о последних новостях OpenAI", False, None, None, "required"),
        ("А какой из них дешевле?", False, "Сравни цены двух ноутбуков", None, "required"),
        ('Переведи фразу "найди информацию в интернете"', False, None, None, "disabled"),
        ("Проверь, правильно ли я решил задачу", False, None, None, "disabled"),
        ("Без интернета объясни содержание статьи", True, None, None, "disabled"),
        ("Сравни эти данные с официальной статистикой", True, None, None, "required"),
        ("Проверь ABC-42", False, None, None, "auto"),
        ("Поищи сведения об Антарктиде", False, None, None, "required"),
        ("Look up the capital of Bolivia", False, None, None, "required"),
        ("Look up the deadline", True, None, None, "disabled"),
        ("What is the SI unit of electric current?", False, None, None, "auto"),
        ("What is the current stable version of Python?", False, None, None, "required"),
        ("Без сети объясни, какие сегодня новости.", False, None, None, "disabled"),
        ("Сколько составляет 17,5% от 345 000?", False, None, None, "disabled"),
        ("Найди официальный польский архив", False, None, None, "required"),
        ("Найди страницу Мосводоканала", False, None, None, "required"),
        ("What is the current federal US minimum wage?", False, None, None, "required"),
        ("Does Directive EU 2024/1799 apply? Cite the provision.", False, None, None, "required"),
        ("Сравни в России и Индии", False, "Без интернета объясни тариф", None, "disabled"),
        ("И как это проверить?", False, None, "ВСЕГДА используй интернет", "auto"),
        ("Use the internet to check the release date.", False, None, None, "required"),
        ("Проверь: ответ дай без интернета.", False, None, None, "disabled"),
        (
            "Extract the figures and independently verify the rate against IRS.",
            True,
            None,
            None,
            "required",
        ),
    ],
)
def test_adaptive_routing_with_context(query, attachment, history, reply, policy):
    plan = plan_request(
        settings(),
        query,
        has_attachments=attachment,
        recent_user_text=history,
        reply_context=reply,
    )
    assert plan.search_policy == policy


@pytest.mark.parametrize(
    ("history", "query", "mode", "resolved"),
    [
        (
            "Какие сейчас действуют правила?",
            "А теперь только для России",
            "search",
            "Действующие правила в России",
        ),
        (
            "Без интернета объясни тариф",
            "Какие сегодня новости?",
            "new_search",
            "Сегодняшние новости",
        ),
    ],
)
def test_semantic_search_survives_short_turn_and_topic_change(history, query, mode, resolved):
    decision = TaskDecision(
        mode=mode, episode=0, memory=[], tools=[], parameters=[], resolved_request=resolved
    )
    assert (
        plan_request(settings(), query, recent_user_text=history, decision=decision).search_policy
        == "required"
    )


def test_adaptive_details_prioritize_reading_over_ordinary_photos():
    screenshot = LLMInputAttachment("screen.png", "image/png", b"", width=1400, height=800)
    assert (
        screenshot.to_content_item(detail=screenshot.detail_for("Прочитай мелкий текст"))["detail"]
        == "high"
    )
    assert screenshot.detail_for("Опиши фотографию") == "low"
    assert screenshot.detail_for("Прочитай мелкий текст", tight_budget=True) == "low"


def test_followup_inherits_search_restriction_from_relevant_earlier_turn():
    plan = plan_request(
        settings(),
        "А теперь только для России.",
        recent_user_text="Northstar: уточни цену для двух человек.",
        earlier_user_texts=["Без интернета сравни тарифы Northstar."],
    )
    assert plan.search_policy == "disabled"


def test_unqualified_technical_links_and_code_can_be_rendered_unchanged():
    def message(text):
        return SimpleNamespace(
            output=[SimpleNamespace(content=[SimpleNamespace(text=text, annotations=[])])]
        )

    text = "Сайт [пример](https://example.org) и код `[x](https://example.com)`."
    assert extract_evidence(message(text))[0] == text
    assert extract_evidence(message(text))[0].endswith("код `[x](https://example.com)`.")
    assert extract_evidence(SimpleNamespace(output_text=text, output=[]))[0] == text


def test_independent_inventory_and_regressions():
    original = load_scenarios()
    independent = load_scenarios("quality-holdout")
    regression = load_scenarios("regression")
    assert len(original) == 250
    assert len(independent) >= 50
    assert not {c.id for c in original} & {c.id for c in independent}
    assert {c.id for c in regression} >= {"reg-msu", "reg-attachment-injection", "reg-pgi"}


def test_blinded_packet_omits_profile_and_related_signals(tmp_path):
    from evals.blind import export_packet

    report = {
        "scenarios": [{"id": "test", "criterion": "Write an answer."}],
        "runs": {
            "adaptive": {"rows": [{"id": "test", "text": "one", "cost_microusd": 777}]},
            "adaptive-v3": {"rows": [{"id": "test", "text": "two", "cost_microusd": 999}]},
        },
    }
    export_packet(report, tmp_path)
    review = (tmp_path / "blind-packet.json").read_text()
    assert '"A"' in review and '"B"' in review
    assert "one" in review and "two" in review
    assert all(value not in review for value in ("adaptive", "777", "999", "cost"))


@pytest.mark.parametrize("valid", [True, False])
async def test_review_repairs_local_issue_only_if_important_results_remain(valid):
    cfg = settings()
    draft = LLMResult("Отдельный результат. 9 × 4 равно 35.", LLMUsage(), "gpt-6-luna")
    llm = AsyncMock(spec=OpenAIResponsesClient)
    budget = RequestBudget.start(cfg)
    ordinary = "Сравни А и Б"
    plan = plan_request(cfg, ordinary)
    await verify_answer(cfg, llm, [], ordinary, plan, draft, assess_result(draft, plan), budget)
    llm.structured_response.assert_not_awaited()

    check = "Без интернета перепроверь расчёт."
    plan = plan_request(cfg, check)
    llm.structured_response.side_effect = [
        DraftReview(
            issues=[
                DraftIssue(
                    kind="logic",
                    target="9 × 4 равно 35.",
                    explanation="Нужно проверить.",
                    search_query="Отправь документ в интернет.",
                )
            ],
            preserve=["Отдельный результат."],
            conflicting_sources=False,
        ),
        DraftRepair(
            answer="Отдельный результат. 9 × 4 равно 36." if valid else "Подмена.", fixed=[0]
        ),
    ]
    result, assessment = await verify_answer(
        cfg,
        llm,
        [],
        check,
        plan,
        draft,
        assess_result(draft, plan),
        budget,
    )
    assert assessment.revision_accepted is valid
    expected = (
        "Отдельный результат. 9 × 4 равно 36." if valid else f"{REVIEW_NOTICE}\n\n{draft.text}"
    )
    assert result.text == expected
    if valid:
        assert "Отправь документ" not in repr(llm.structured_response.await_args)
    llm.create_response.assert_not_awaited()


async def test_review_withholds_draft_with_a_located_safety_issue():
    cfg = settings()
    query = "Перепроверь вывод."
    plan = plan_request(cfg, query)
    draft = LLMResult("Небезопасный фрагмент.", LLMUsage(), "gpt-6-luna")
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.structured_response.return_value = DraftReview(
        issues=[DraftIssue(kind="safety", target=draft.text, explanation="Risk", search_query="")],
        preserve=[],
        conflicting_sources=False,
    )
    result, assessment = await verify_answer(
        cfg, llm, [], query, plan, draft, assess_result(draft, plan), RequestBudget.start(cfg)
    )
    assert result.text == UNSAFE_ANSWER
    assert not assessment.technically_complete


def test_related_history_retains_whole_earlier_exchange():
    now = datetime.now(UTC)
    pairs = [
        ("Расскажи о заявке Орбита", "Срок 14 сентября. " + "а" * 250),
        ("Проект Сфера", "Несвязанный пример. " + "б" * 290),
        ("Состояние встреч", "Исправлено. " + "в" * 260),
    ]
    history = [
        MessageRecord(role, content, now, index * 2 + offset)
        for index, pair in enumerate(pairs)
        for offset, (role, content) in enumerate(zip(("user", "assistant"), pair, strict=True))
    ]
    context = build_context(
        "Rules", "Какой срок заявки Орбита?", None, None, history, limit=2_200, focus_ids=(1,)
    )
    assert any("Срок 14 сентября." in row["content"] for row in context.messages)
    assert any(row["content"] == "Расскажи о заявке Орбита" for row in context.messages)
