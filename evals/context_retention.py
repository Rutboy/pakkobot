"""Offline, provider-free replay on a disposable SQLite database."""

import asyncio
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from pakko.config import Settings
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.memory.service import MemoryService


async def run(path: Path) -> None:
    s = Settings(
        _env_file=None,
        telegram_bot_token="123456:placeholder",
        openai_api_key="test",
        database_path=path,
    )
    r = SQLiteMemoryRepository(path)
    await r.init()
    for i in range(25):
        await r.append_exchange(7, f"q{i}", f"a{i}")
        snap = await r.summary_snapshot(7, 24, 12)
        if snap and snap.messages:
            await r.commit_summary(snap, "compressed")
    r = SQLiteMemoryRepository(path)
    await r.init()
    generation = (await r.get_context(7, 0)).generation
    targets = [await r.answer_history(7, generation, i, 1, 12) for i in range(2, 51, 2)]
    print("targets", sum(bool(rows) for rows in targets))
    with patch.object(r, "_now", return_value=r._now() + timedelta(hours=2)):
        await r.cleanup(s)
    print(
        "after gap", len((await MemoryService(s, r).load_context_with_status(7)).context.messages)
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(run(Path(d) / "probe.db"))
