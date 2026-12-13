import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

from pakko.memory.repository import MessageRecord
from pakko.request import RequestLimitError

logger = logging.getLogger(__name__)
MESSAGE_OVERHEAD = 32
FOLLOWUP_RESERVE = 1_024


def estimate_text_tokens(text: str) -> int:
    # The model has no locally installed, documented tokenizer. UTF-8 bytes
    # provide a conservative bound for ordinary text, not an exact token count.
    return len(text.encode("utf-8", errors="replace"))


PROSE = re.compile(r"[\u0400-\u04ffA-Za-z0-9\s,.!?;:—–()«»\-\"/]+")


def estimate_context_tokens(text: str) -> int:
    """Approximate prose for allocation. The API client enforces the hard limit."""
    strict = estimate_text_tokens(text)
    if not PROSE.fullmatch(text):
        return strict
    cyrillic = sum("\u0400" <= char <= "\u04ff" for char in text)
    return strict - cyrillic // 2


def estimate_messages(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        if "content" not in message and message.get("type") == "reasoning":
            # Encrypted reasoning is provider state, rather than user-supplied prose.
            total += MESSAGE_OVERHEAD
            continue
        content = message.get("content")
        if content is None:
            content = json.dumps(message, ensure_ascii=False)
        if isinstance(content, list):
            content = "".join(item.get("text", "") for item in content)
        total += MESSAGE_OVERHEAD + estimate_text_tokens(content)
    return total


def exchange_pairs(messages: list[MessageRecord]) -> Iterator[tuple[MessageRecord, MessageRecord]]:
    index = 0
    while index + 1 < len(messages):
        user, assistant = messages[index : index + 2]
        if (
            user.role == "user"
            and assistant.role == "assistant"
            and (not user.id or assistant.id == user.id + 1)
        ):
            yield user, assistant
            index += 2
        else:
            index += 1


@dataclass(slots=True)
class BudgetedContext:
    messages: list[dict[str, str]]
    current: str
    estimate: int


def _fit(text: str, capacity: int, estimate=estimate_text_tokens) -> str:
    if estimate(text) <= capacity:
        return text
    marker = " [сокращено]"
    if capacity < estimate(marker):
        return ""
    left, right = 0, len(text)
    while left < right:
        middle = (left + right + 1) // 2
        if estimate(text[:middle] + marker) <= capacity:
            left = middle
        else:
            right = middle - 1
    return text[:left] + marker


def build_context(
    instructions: str,
    current: str,
    reply: str | None,
    summary: str | None,
    history: list[MessageRecord],
    *,
    limit: int,
    attachment_reserve: int = 0,
    personal_memory: str | None = None,
    task_context: dict[str, str] | None = None,
    focus_ids: tuple[int, ...] = (),
) -> BudgetedContext:
    estimate = estimate_context_tokens
    if estimate_text_tokens(instructions) + estimate_text_tokens(current) <= (
        limit - attachment_reserve
    ):
        base_estimate = estimate_text_tokens
    else:
        base_estimate = estimate
    messages = [{"role": "developer", "content": instructions}]
    base = base_estimate(instructions) + base_estimate(current) + 2 * MESSAGE_OVERHEAD
    if base > limit - attachment_reserve:
        raise RequestLimitError("Required context exceeds the configured token budget")
    extra_reserve = min(FOLLOWUP_RESERVE, (limit - attachment_reserve - base) // 2)
    base += extra_reserve

    def pack(key: str, text: str, capacity: int, **extra: str) -> str | None:
        empty = json.dumps({key: "", **extra}, ensure_ascii=False)
        fitted = _fit(text, capacity - estimate_text_tokens(empty), estimate)
        while fitted:
            output = json.dumps({key: fitted, **extra}, ensure_ascii=False)
            spill = estimate_text_tokens(output) - capacity
            if spill <= 0:
                return output
            fitted = _fit(text, estimate_text_tokens(fitted) - spill)
        return None

    original = current
    if reply:
        current = (
            pack(
                "quoted_telegram_reply",
                reply,
                (limit - attachment_reserve - base) // (2 if task_context else 1)
                + estimate_text_tokens(current),
                current_request=current,
            )
            or current
        )
    remaining = (
        limit
        - attachment_reserve
        - base
        - (estimate_text_tokens(current) - estimate_text_tokens(original))
    )
    initial_remaining = remaining
    packed_task = None
    if task_context:
        # Keep a single structured object. A truncated JSON string can lose
        # the selected target or make metadata appear to be a separate request.
        available = remaining // 2 - MESSAGE_OVERHEAD
        fields: dict[str, str] = {}
        for name, value in task_context.items():
            candidate = json.dumps({"task_context": {**fields, name: value}}, ensure_ascii=False)
            if estimate_text_tokens(candidate) <= available:
                fields[name] = value
                packed_task = candidate
        if packed_task:
            remaining -= MESSAGE_OVERHEAD + estimate_text_tokens(packed_task)
    memory_size = MESSAGE_OVERHEAD + estimate_text_tokens(personal_memory or "")
    include_memory = personal_memory and memory_size <= remaining
    if include_memory:
        remaining -= memory_size
    summary_tokens = 0
    if summary:
        # A long summary can use half of the optional space once history is present.
        summary_capacity = remaining // 2 if history else remaining
        packed = pack("conversation_summary", summary, summary_capacity - MESSAGE_OVERHEAD)
        if packed:
            messages.append({"role": "user", "content": packed})
            summary_tokens = MESSAGE_OVERHEAD + estimate_text_tokens(packed)
            remaining -= summary_tokens

    pairs = list(enumerate(exchange_pairs(history)))
    selected = []
    priority = {answer_id: i for i, answer_id in enumerate(focus_ids, 1)}
    pairs.sort(key=lambda item: (priority.get(item[1][1].id, 0), item[0]), reverse=True)
    for index, pair in pairs:
        size = sum(MESSAGE_OVERHEAD + estimate(message.content) for message in pair)
        if size > remaining:
            if pair[1].id not in priority or remaining < 256:
                continue
            # Preserve both roles even if a single long report exceeds the entire window.
            capacity = remaining - 2 * MESSAGE_OVERHEAD
            request = _fit(pair[0].content, capacity // 3, estimate)
            response = _fit(pair[1].content, capacity - estimate(request), estimate)
            if not request or not response:
                continue
            pair = (replace(pair[0], content=request), replace(pair[1], content=response))
            size = 2 * MESSAGE_OVERHEAD + estimate(request) + estimate(response)
        remaining -= size
        selected.append((index, pair))
    messages.extend(
        {"role": message.role, "content": message.content}
        for _, pair in sorted(selected)
        for message in pair
    )
    if packed_task:
        messages.append({"role": "user", "content": packed_task})
    if include_memory and personal_memory:
        messages.append({"role": "user", "content": personal_memory})
    estimated_tokens = limit - attachment_reserve - remaining - extra_reserve
    logger.info(
        "context_budget input_limit=%s estimate=%s instructions=%s current=%s reply=%s "
        "summary=%s history=%s selected_pairs=%s attachment_reserve=%s",
        limit,
        estimated_tokens,
        estimate_text_tokens(instructions),
        estimate_text_tokens(original),
        estimate_text_tokens(current) - estimate_text_tokens(original),
        summary_tokens,
        initial_remaining - remaining - summary_tokens,
        len(selected),
        attachment_reserve,
    )
    return BudgetedContext(messages, current, estimated_tokens)
