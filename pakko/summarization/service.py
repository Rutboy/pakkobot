import asyncio
import json
import logging
import re
from sqlite3 import Error as SQLiteError

from openai import APIError

from pakko.config import Settings
from pakko.llm.client import ModelResponseError, OpenAIResponsesClient
from pakko.llm.prompts import SUMMARY_PROMPT
from pakko.memory.repository import SQLiteMemoryRepository
from pakko.request import RequestBudget, RequestLimitError

logger = logging.getLogger(__name__)
SUMMARY_ERROR = re.compile(r"^(?:error\s*:|ошибка\s*:|не удалось (составить|сформировать))", re.I)


class SummarizationService:
    def __init__(
        self,
        settings: Settings,
        repository: SQLiteMemoryRepository,
        llm: OpenAIResponsesClient,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._llm = llm
        self._queue: asyncio.Queue[int] = asyncio.Queue(settings.summary_queue_size)
        self._scheduled: set[int] = set()

    def schedule(self, chat_id: int) -> None:
        if chat_id in self._scheduled:
            return
        try:
            self._queue.put_nowait(chat_id)
        except asyncio.QueueFull:
            logger.warning("summary_queue_full")
            return
        self._scheduled.add(chat_id)

    async def run(self) -> None:
        while True:
            chat_id = await self._queue.get()
            try:
                await self.summarize_if_needed(chat_id)
            except (
                APIError,
                SQLiteError,
                TimeoutError,
                ModelResponseError,
                RequestLimitError,
            ) as exc:
                logger.warning("summary_failed error=%s", type(exc).__name__)
            finally:
                self._scheduled.discard(chat_id)
                self._queue.task_done()

    async def summarize_if_needed(self, chat_id: int) -> None:
        budget = RequestBudget.start(self._settings, maintenance=True)
        async with budget.timeout():
            snapshot = await self._repository.summary_snapshot(
                chat_id,
                self._settings.summarize_after_messages,
                self._settings.max_recent_messages,
                max_message_bytes=self._settings.max_input_tokens,
            )
            if not snapshot or not snapshot.messages:
                return
            entries: list[dict[str, str]] = []
            payload = {"previous_summary": snapshot.summary, "messages": entries}
            used = (
                len(SUMMARY_PROMPT.encode("utf-8"))
                + len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
                + 64
            )
            selected = []
            for message in snapshot.messages:
                entry = {"role": message.role, "content": message.content}
                size = len(json.dumps(entry, ensure_ascii=False).encode("utf-8")) + 2
                if used + size > self._settings.max_input_tokens:
                    continue
                used += size
                entries.append(entry)
                selected.append(message)
            if not entries:
                logger.warning("summary_input_limit")
                return
            snapshot.messages = selected
            result = await self._llm.summarize(
                [
                    {"role": "developer", "content": SUMMARY_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                budget=budget,
            )
            summary = result.text.strip()
            if result.status != "completed" or not summary or SUMMARY_ERROR.match(summary):
                logger.warning("summary_rejected status=%s", result.status)
                return
            if await self._repository.commit_summary(snapshot, summary):
                logger.info(
                    "context_summarized messages=%s tokens=%s cost_usd=%.6f",
                    len(entries),
                    result.usage.total_tokens,
                    result.usage.estimated_cost_usd,
                )
