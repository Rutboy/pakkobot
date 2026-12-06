import asyncio
import json
import logging
import re
from sqlite3 import Error as SQLiteError

from openai import APIError

from pakko.assistant.guard import protected_literals, redact_protected
from pakko.config import Settings
from pakko.llm.client import ModelResponseError, OpenAIResponsesClient
from pakko.llm.context import estimate_text_tokens, exchange_pairs
from pakko.llm.prompts import SAFETY_PROMPT, SUMMARY_PROMPT, SUMMARY_PROMPT_V2
from pakko.memory.repository import MessageRecord, SQLiteMemoryRepository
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
        budgeted = self._settings.context_strategy != "legacy"
        relevant = self._settings.context_strategy == "relevant"
        threshold = self._settings.summary_token_threshold
        prompt = (
            SUMMARY_PROMPT
            if self._settings.prompt_version == "v1"
            else f"{SAFETY_PROMPT}\n\n{SUMMARY_PROMPT_V2}"
        )
        if self._settings.prompt_version == "v3":
            prompt += (
                "\nСохраняй привязку каждого срока, ограничения и источника к его теме. "
                "Различай решения, версии, исправления и неподтверждённые сведения."
            )
        async with budget.timeout():
            snapshot = await self._repository.summary_snapshot(
                chat_id,
                self._settings.summarize_after_messages,
                self._settings.max_recent_messages,
                max_message_bytes=self._settings.max_input_tokens,
                token_threshold=threshold * 3 // 2
                if relevant and threshold
                else (threshold if budgeted else None),
                keep_pairs=budgeted,
            )
            if not snapshot or not snapshot.messages:
                return
            entries: list[dict[str, str]] = []
            payload = {"previous_summary": snapshot.summary, "messages": entries}
            used = (
                estimate_text_tokens(prompt)
                + estimate_text_tokens(json.dumps(payload, ensure_ascii=False))
                + 64
            )
            selected: list[MessageRecord] = []
            turns = (
                exchange_pairs(snapshot.messages)
                if budgeted
                else ((message,) for message in snapshot.messages)
            )
            for turn in turns:
                new_entries = [
                    {"role": message.role, "content": message.content} for message in turn
                ]
                size = sum(
                    estimate_text_tokens(json.dumps(entry, ensure_ascii=False)) + 2
                    for entry in new_entries
                )
                if used + size > self._settings.max_input_tokens:
                    continue
                used += size
                entries.extend(new_entries)
                selected.extend(turn)
            if not entries:
                logger.warning("summary_input_limit")
                return
            snapshot.messages = selected
            result = await self._llm.summarize(
                [
                    {"role": "developer", "content": prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                budget=budget,
            )
            summary = result.text.strip()
            if self._settings.prompt_version == "v3":
                summary = redact_protected(
                    summary,
                    protected_literals(
                        [snapshot.summary, *(message.content for message in selected)]
                    ),
                )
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
