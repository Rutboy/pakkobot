from datetime import UTC, datetime, timedelta
from pathlib import Path

from pakko.config import Settings
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.request import request_id


async def test_report_counts_delivered_requests_and_uses_matching_denominators(tmp_path: Path):
    from pakko.analytics import ProductEvent, read_report

    settings = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="not-a-key",
        database_path=tmp_path / "metrics.sqlite3",
        enable_product_metrics=True,
    )
    repository = SQLiteMemoryRepository(settings.database_path)
    await repository.init()
    now = datetime.now(UTC)
    token = request_id.set("fixture-a")
    try:
        await repository.product_event(settings, ProductEvent.REQUEST, user_id=1)
        await repository.product_event(
            settings,
            ProductEvent.DELIVERED,
            ProductEvent.MEMORY_USED,
            user_id=1,
            elapsed_ms=1200,
        )
    finally:
        request_id.reset(token)
    await repository.product_event(settings, ProductEvent.REQUEST, user_id=2)
    token = request_id.set("outside-report-window")
    try:
        await repository.product_event(settings, ProductEvent.DELIVERED, user_id=3)
    finally:
        request_id.reset(token)
    report = read_report(settings.database_path, now - timedelta(days=1))
    assert report["active_users"] == 2
    assert report["users_with_delivery"] == 1
    assert report["delivery_rate"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert report["memory_share"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert report["p95_delivery_ms"] == 1200
    assert "not-a-key" not in repr(report)
