import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pakko.assistant.assessment import EvidenceStatus, VerificationResult, assess_result
from pakko.assistant.verification import REVIEW_NOTICE, UNSAFE_ANSWER, verify_answer
from pakko.config import Settings
from pakko.llm.client import LLMResult, LLMUsage, OpenAIResponsesClient
from pakko.llm.context import build_context, estimate_messages
from pakko.llm.evidence import extract_evidence, source_url
from pakko.memory.repository import MessageRecord
from pakko.request import RequestBudget, RequestLimitError
from pakko.search.decision import SearchPolicy, plan_request
from pakko.telegram.formatting import telegram_chunks


def settings(**overrides):
    return Settings(
        telegram_bot_token="123:test", openai_api_key="test", _env_file=None, **overrides
    )


@pytest.mark.parametrize(
    ("query", "policy"),
    [
        ("Переведи на русский: what is the latest iPhone price?", "disabled"),
        ("Исправь ошибки: мы придём завтра", "disabled"),
        ("Какие сегодня новости науки?", "required"),
        ("Сколько сейчас стоит iPhone?", "required"),
        ("Какая актуальная версия Python?", "required"),
        ("Поищи в интернете сведения об Антарктиде", "required"),
        ("Без интернета: какие сегодня новости?", "disabled"),
        ("Не пользуйся интернетом. Какие сейчас новости?", "disabled"),
        ("Do not browse. What is the latest Python version?", "disabled"),
        ("Найди производную x²", "disabled"),
        ("Проверь, правильно ли я решил 2+2=4", "disabled"),
        ("2 + 2", "disabled"),
        ("Как это работает?", "auto"),
    ],
)
def test_search_policy(query, policy):
    assert plan_request(settings(), query).search_policy == policy


def test_context_and_override():
    current = plan_request(settings(), "А сколько он стоит?", recent_user_text="Обсудим iPhone")
    assert current.search_policy is SearchPolicy.REQUIRED
    blocked = plan_request(settings(enable_web_search=False), "Какие сегодня новости?")
    assert blocked.search_policy is SearchPolicy.DISABLED and blocked.search_blocked
    assert (
        plan_request(settings(), "Подведи итоги", has_attachments=True).search_policy == "disabled"
    )


def test_reasoning_profiles_and_budget():
    cfg = settings(max_reasoning_effort="medium")
    assert plan_request(cfg, "Привет").reasoning_effort == "low"
    assert (
        plan_request(cfg, "Проведи исследование климатических данных").reasoning_effort == "medium"
    )
    budget = RequestBudget.start(cfg)
    budget.output_left = 200
    assert plan_request(cfg, "Проведи исследование данных", budget=budget).reasoning_effort == "low"
    fixed = settings(reasoning_strategy="fixed", openai_reasoning_effort="none")
    assert plan_request(fixed, "Проведи исследование данных").reasoning_effort == "none"
    assert plan_request(settings(openai_model="gpt-4.1"), "Привет").reasoning_effort is None


@pytest.mark.asyncio
async def test_auto_can_complete_without_search(monkeypatch):
    client = OpenAIResponsesClient(settings())
    params = {}

    async def create(**kwargs):
        params.update(kwargs)
        return SimpleNamespace(status="completed", output=[], output_text="Готово")

    monkeypatch.setattr(client._client.responses, "create", create)
    try:
        result = await client.create_response(
            [{"role": "user", "content": "Объясни явление"}],
            use_web_search=True,
            search_policy=SearchPolicy.AUTO,
            reasoning_effort="low",
        )
    finally:
        await client.close()
    assert result.status == "completed"
    assert not result.web_search_used
    assert params["tool_choice"] == "auto"
    assert params["include"] == ["web_search_call.action.sources"]


def test_document_search_local_scope():
    plan = plan_request(
        settings(), "Найди в приложенном документе актуальную цену", has_attachments=True
    )
    assert plan.search_policy is SearchPolicy.DISABLED
    plan = plan_request(settings(), "Сравни по внешним источникам доступность открытых данных")
    assert plan.search_policy is SearchPolicy.REQUIRED


@pytest.mark.parametrize(
    ("text", "history", "attachment"),
    [
        ("Найди новости", "api_key: secret-example", False),
        ("Какая актуальная версия Python?", None, True),
    ],
)
def test_sensitive_context_is_considered(text, history, attachment):
    plan = plan_request(
        settings(),
        text,
        recent_user_text=history,
        has_attachments=attachment,
    )
    assert plan.search_policy is SearchPolicy.DISABLED


@pytest.mark.asyncio
async def test_exact_attachment_count_enforces_configured_context_ceiling(monkeypatch):
    client = OpenAIResponsesClient(settings(context_token_budget=6500))
    count = AsyncMock(return_value=SimpleNamespace(input_tokens=7000))
    create = AsyncMock()
    monkeypatch.setattr(client._client.responses.input_tokens, "count", count)
    monkeypatch.setattr(client._client.responses, "create", create)
    try:
        with pytest.raises(RequestLimitError):
            await client.create_response(
                [{"role": "user", "content": [{"type": "input_file", "file_id": "test"}]}],
                use_web_search=False,
            )
    finally:
        await client.close()
    count.assert_awaited_once()
    create.assert_not_awaited()


def annotation(start, end, url):
    return SimpleNamespace(
        type="url_citation",
        start_index=start,
        end_index=end,
        title="Source",
        url=url,
    )


def test_citations_preserve_text_offsets_and_provenance():
    first = "🧪 **Результат** — известен, но есть оговорки."
    source = "https://example.test/a?ref=important&q=a%20b&utm_medium=test#table"
    other = "https://example.test/b"
    cited = [
        annotation(5, 10, other),
        annotation(3, 11, source),
        annotation(3, 11, source),
        annotation(-1, 200, source),
        annotation(1, 3, "javascript:alert(1)"),
    ]
    second = "x " * 8 + "https://example.test/generated"
    second_citations = [
        annotation(index * 2, index * 2 + 1, f"https://example.test/{index}") for index in range(8)
    ]
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="web_search_call",
                action=SimpleNamespace(
                    sources=[
                        SimpleNamespace(url=source),
                        SimpleNamespace(url="https://example.test/consulted"),
                    ]
                ),
            ),
            SimpleNamespace(
                content=[
                    SimpleNamespace(text=first, annotations=cited),
                    SimpleNamespace(text=second, annotations=second_citations),
                ]
            ),
        ]
    )
    text, evidence = extract_evidence(response, "https://example.test/provided")
    assert "🧪 **Результат** [" in text and "— известен, но есть оговорки." in text
    assert len(evidence.citations) == 10
    assert len(evidence.sources) == 10
    assert evidence.invalid_annotations == 2
    assert evidence.sources[0].url == "https://example.test/a?ref=important&q=a%20b#table"
    assert evidence.consulted_sources[0] == evidence.sources[0]
    assert all(citation.block_index == 1 for citation in evidence.citations[2:])
    assert evidence.generated_urls == ("https://example.test/generated",)
    assert evidence.user_urls == ("https://example.test/provided",)
    assert sum(chunk.html.count("<a href=") for chunk in telegram_chunks(text * 120)) >= 1200


@pytest.mark.parametrize(
    "value",
    [
        "https://user@example.com",
        "https://host:99999/",
        "https://host/a\rb",
        "https://host\\evil.test",
        "file:///etc/hosts",
        "https:",
    ],
)
def test_source_url_rejects_non_web_or_unsafe_syntax(value):
    assert source_url(value) == ""


def test_model_markdown_links_distinguish_annotated_from_generated_urls():
    draft = (
        "Факт [источник](https://example.test/real) и [↗1](https://example.test/fake), "
        "[ваш сайт](https://example.test/user)"
    )
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                content=[
                    SimpleNamespace(
                        text=draft,
                        annotations=[
                            annotation(5, draft.index(" и "), "https://example.test/real")
                        ],
                    )
                ]
            )
        ]
    )
    text, evidence = extract_evidence(response, "https://example.test/user")
    assert "Факт источник [↗1](https://example.test/real)" in text
    assert "[↗1 — ссылка без проверки](https://example.test/fake)" in text
    assert "[ваш сайт — ссылка из запроса](https://example.test/user)" in text
    assert evidence.generated_urls == ("https://example.test/fake",)


def test_budgeted_context_preserves_request_summary_and_complete_pairs():
    now = datetime.now(UTC)

    def message(role, text):
        return MessageRecord(role, text, now)

    history = [
        message("assistant", "orphan"),
        message("user", "old relevant request"),
        message("assistant", "old relevant result"),
        message("user", "recent long query"),
        message("assistant", "🧪" * 800),
    ]
    result = build_context(
        "Trusted rule",
        "Keep this request",
        'Reply with "quotes"',
        "Previous decision " * 150,
        history,
        limit=1900,
    )
    assert result.messages[0]["role"] == "developer"
    assert result.messages[1]["role"] == "user"
    assert "Previous decision" in result.messages[1]["content"]
    assert [entry["content"] for entry in result.messages[2:]] == [
        "old relevant request",
        "old relevant result",
    ]
    assert json.loads(result.current)["current_request"] == "Keep this request"
    assert (
        estimate_messages(result.messages + [{"role": "user", "content": result.current}])
        == result.estimate
    )


@pytest.mark.parametrize(
    "review_outcome", ["minor", "major", "critical", "invalid", "timeout", "fallback"]
)
async def test_verification_decides_if_draft_can_be_replaced(review_outcome):
    cfg = settings()
    query = "Докажи это утверждение"
    if review_outcome == "fallback":
        query = "Проведи исследование влияния дорожного шума"
    plan = plan_request(cfg, query, budget=RequestBudget.start(cfg))
    draft = LLMResult("Исходный вывод", LLMUsage(), "gpt-6-luna", [])
    updated = LLMResult(
        "Исправленный вывод\n[[pakko_confidence level=high source=reliable web_needed=no]]",
        LLMUsage(),
        "gpt-6-luna",
        [],
    )
    assessment = assess_result(draft, plan, search_failed=review_outcome == "fallback")
    llm = AsyncMock(spec=OpenAIResponsesClient)
    llm.create_response.return_value = updated
    if review_outcome == "invalid":
        llm.structured_response.side_effect = ValueError()
    elif review_outcome == "timeout":
        llm.structured_response.side_effect = TimeoutError()
    else:
        llm.structured_response.return_value = VerificationResult.model_validate(
            {
                "verdict": "revise",
                "evidence_status": "unverified",
                "semantic_complete": False,
                "issues": [
                    {
                        "severity": "major" if review_outcome == "fallback" else review_outcome,
                        "category": "logic",
                        "description": "There is a logical mistake.",
                        "suggested_fix": "Fix the proof.",
                    }
                ],
                "needs_more_research": False,
            }
        )
    result, final = await verify_answer(
        cfg,
        llm,
        [{"role": "user", "content": query}],
        query,
        plan,
        draft,
        assessment,
        RequestBudget.start(cfg),
    )
    if review_outcome in {"major", "fallback"}:
        assert result is updated
        assert result.text == "Исправленный вывод"
        assert final.search_failed == (review_outcome == "fallback")
        assert llm.create_response.await_args.kwargs["search_policy"] is SearchPolicy.DISABLED
    else:
        llm.create_response.assert_not_awaited()
        assert result.text == (UNSAFE_ANSWER if review_outcome == "critical" else draft.text)


def test_technical_assessment_distinguishes_evidence_from_citations():
    result = LLMResult("Утверждение", LLMUsage(), "gpt-6-luna", ["https://example.test"], True)
    plan = plan_request(settings(), "Какая актуальная версия Python?")
    assessment = assess_result(result, plan)
    assert assessment.citation_count == 1
    assert assessment.evidence_status is EvidenceStatus.UNVERIFIED
    assert not assessment.needs_more_research
    incomplete = assess_result(
        LLMResult(
            "",
            LLMUsage(),
            "gpt-6-luna",
            [],
            status="incomplete",
            incomplete_reason="max_output_tokens",
        ),
        plan,
    )
    assert incomplete.budget_exhausted and incomplete.needs_more_research
    assert not incomplete.technically_complete


async def test_optional_review_respects_call_budget_and_keeps_draft_with_notice():
    cfg = settings()
    plan = plan_request(cfg, "Докажи это утверждение")
    draft = LLMResult("Исходный вывод", LLMUsage(), "gpt-6-luna", [])
    assessment = assess_result(draft, plan)
    llm = AsyncMock(spec=OpenAIResponsesClient)
    budget = RequestBudget.start(cfg)
    budget.calls_left = 1

    async def verify(*args, budget, **kwargs):
        budget.begin_call()
        return VerificationResult.model_validate(
            {
                "verdict": "revise",
                "evidence_status": "unverified",
                "semantic_complete": False,
                "issues": [
                    {
                        "severity": "major",
                        "category": "logic",
                        "description": "Gap",
                        "suggested_fix": "Fill it",
                    }
                ],
                "needs_more_research": False,
            }
        )

    llm.structured_response.side_effect = verify
    result, final = await verify_answer(
        cfg,
        llm,
        [{"role": "user", "content": "Докажи это утверждение"}],
        "Докажи это утверждение",
        plan,
        draft,
        assessment,
        budget,
    )
    assert result.text == f"{REVIEW_NOTICE}\n\n{draft.text}"
    assert final.budget_exhausted
    llm.create_response.assert_not_awaited()
