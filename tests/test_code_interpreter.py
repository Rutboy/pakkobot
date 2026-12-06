from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pakko.config import Settings
from pakko.llm.client import LLMInputAttachment, OpenAIResponsesClient
from pakko.llm.container_files import confirmed_container_files, extract_artifact
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.request import RequestBudget, SpendLimitError


def test_only_completed_owned_container_artifacts_are_candidate_downloads() -> None:
    def annotation(container: str, file: str, filename: str) -> SimpleNamespace:
        return SimpleNamespace(
            type="container_file_citation", container_id=container, file_id=file, filename=filename
        )

    items = [
        SimpleNamespace(type="code_interpreter_call", status="completed", container_id="cntr_own"),
        SimpleNamespace(
            type="message",
            content=[
                SimpleNamespace(
                    annotations=[
                        annotation("cntr_other", "cfile_other", "secret.txt"),
                        annotation("cntr_own", "cfile_input", "input.csv"),
                        annotation("cntr_own", "cfile_invalid", "code.py"),
                        annotation("cntr_own", "cfile_report", "report.csv"),
                        annotation("cntr_own", "cfile_report", "report.csv"),
                    ]
                )
            ],
        ),
    ]
    assert confirmed_container_files(items, "cntr_own", {"cfile_input"}) == (
        ("cfile_report", "report.csv"),
    )
    assert confirmed_container_files(items[1:], "cntr_own", set()) == ()


@pytest.mark.asyncio
async def test_combined_cost_is_required_before_container_creation(tmp_path, monkeypatch) -> None:
    settings = Settings(
        TELEGRAM_BOT_TOKEN="123456:fake-token",
        OPENAI_API_KEY="test",
        enable_code_interpreter=True,
        global_daily_budget_usd=0.031,
        _env_file=None,
    )
    repository = SQLiteMemoryRepository(tmp_path / "ledger.sqlite3")
    await repository.init()
    client = OpenAIResponsesClient(settings, repository)

    async def create(**kwargs):
        pytest.fail("A container must not be purchased when only its fee is funded")

    monkeypatch.setattr(client._client.containers, "create", create)
    try:
        with pytest.raises(SpendLimitError):
            await client.analyze_data(
                "Plot the data",
                [LLMInputAttachment("sample.csv", "text/csv", b"a,b\n1,2")],
                RequestBudget.start(settings, user_id=12),
            )
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_container_file_with_unknown_size_uses_bounded_stream() -> None:
    from contextlib import asynccontextmanager

    async def metadata(file_id, **kwargs):
        return SimpleNamespace(
            id=file_id,
            container_id=kwargs["container_id"],
            source="assistant",
            path="/mnt/data/report.txt",
            bytes=None,
        )

    class Stream:
        async def iter_bytes(self, **kwargs):
            yield b"verified data"

    @asynccontextmanager
    async def retrieve(file_id, **kwargs):
        yield Stream()

    client = SimpleNamespace(
        containers=SimpleNamespace(
            files=SimpleNamespace(
                retrieve=metadata,
                content=SimpleNamespace(with_streaming_response=SimpleNamespace(retrieve=retrieve)),
            )
        )
    )
    result = await extract_artifact(client, "cntr_own", "cfile_report", "report.txt", 64)
    assert result.data == b"verified data"
    with pytest.raises(ValueError):
        await extract_artifact(client, "cntr_own", "cfile_report", "report.txt", 5)


@pytest.mark.parametrize(
    ("question", "provider_status"),
    [
        ("Plot monthly sales as a PNG.", "incomplete"),
        ("Calculate statistics and save the result as a CSV.", "completed"),
    ],
)
async def test_hosted_analysis_uses_configured_output_budget_and_preserves_partial_result(
    tmp_path,
    monkeypatch,
    question,
    provider_status,
) -> None:
    settings = Settings(
        TELEGRAM_BOT_TOKEN="123456:fake-token",
        OPENAI_API_KEY="test",
        enable_code_interpreter=True,
        max_output_tokens=6_000,
        _env_file=None,
    )
    repository = SQLiteMemoryRepository(tmp_path / "ledger.sqlite3")
    await repository.init()
    budget = RequestBudget.start(settings)
    budget.output_left = 4_000
    client = OpenAIResponsesClient(settings, repository)
    container_id = "cntr_sample"
    monkeypatch.setattr(
        client._client.containers,
        "create",
        AsyncMock(return_value=SimpleNamespace(id=container_id)),
    )
    monkeypatch.setattr(
        client._client.containers.files,
        "create",
        AsyncMock(
            return_value=SimpleNamespace(
                id="cfile_input", container_id=container_id, path="/mnt/data/input-1.csv"
            )
        ),
    )
    monkeypatch.setattr(client._client.containers, "delete", AsyncMock())
    response = AsyncMock(
        return_value=SimpleNamespace(
            status=provider_status,
            incomplete_details=(
                SimpleNamespace(reason="max_output_tokens")
                if provider_status == "incomplete"
                else None
            ),
            output=[
                SimpleNamespace(
                    type="code_interpreter_call", status="completed", container_id=container_id
                )
            ],
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=4000,
                output_tokens_details=SimpleNamespace(reasoning_tokens=4000),
            ),
        )
    )
    monkeypatch.setattr(client._client.responses, "create", response)
    try:
        result = await client.analyze_data(
            question,
            [LLMInputAttachment("sample.csv", "text/csv", b"month,sales\nMay,7\n")],
            budget,
        )
    finally:
        await client.close()
    assert response.await_args.kwargs["max_output_tokens"] == 4_000
    assert response.await_args.kwargs["reasoning"] == {"effort": "low"}
    assert result.status == "incomplete"
    assert "Не удалось подтвердить или получить запрошенный файл" in result.text
    assert result.artifacts == ()
