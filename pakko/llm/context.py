import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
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


def estimate_messages(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = "".join(item.get("text", "") for item in content)
        total += MESSAGE_OVERHEAD + estimate_text_tokens(content)
    return total


def exchange_pairs(messages: list[MessageRecord]) -> Iterator[tuple[MessageRecord, MessageRecord]]:
    index = 0
    while index + 1 < len(messages):
        user, assistant = messages[index : index + 2]
        if user.role == "user" and assistant.role == "assistant":
            yield user, assistant
            index += 2
        else:
            index += 1


@dataclass(slots=True)
class BudgetedContext:
    messages: list[dict[str, str]]
    current: str
    estimate: int


def _fit(text: str, capacity: int) -> str:
    if estimate_text_tokens(text) <= capacity:
        return text
    marker = " [сокращено]"
    if capacity < estimate_text_tokens(marker):
        return ""
    buffer = text.encode("utf-8", errors="replace")
    return (
        buffer[: capacity - estimate_text_tokens(marker)].decode("utf-8", errors="ignore") + marker
    )


def build_context(
    instructions: str,
    current: str,
    reply: str | None,
    summary: str | None,
    history: list[MessageRecord],
    *,
    limit: int,
    attachment_reserve: int = 0,
) -> BudgetedContext:
    messages = [{"role": "developer", "content": instructions}]
    base = estimate_text_tokens(instructions) + estimate_text_tokens(current) + 2 * MESSAGE_OVERHEAD
    if base > limit - attachment_reserve:
        raise RequestLimitError("Required context exceeds the configured token budget")
    extra_reserve = min(FOLLOWUP_RESERVE, (limit - attachment_reserve - base) // 2)
    base += extra_reserve

    def pack(key: str, text: str, capacity: int, **extra: str) -> str | None:
        empty = json.dumps({key: "", **extra}, ensure_ascii=False)
        fitted = _fit(text, capacity - estimate_text_tokens(empty))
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
                limit - attachment_reserve - base + estimate_text_tokens(current),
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
    summary_tokens = 0
    if summary:
        # A long summary can use half of the optional space once history is present.
        summary_capacity = remaining // 2 if history else remaining
        packed = pack("conversation_summary", summary, summary_capacity - MESSAGE_OVERHEAD)
        if packed:
            messages.append({"role": "user", "content": packed})
            summary_tokens = MESSAGE_OVERHEAD + estimate_text_tokens(packed)
            remaining -= summary_tokens

    selected = []
    for pair in reversed(list(exchange_pairs(history))):
        size = sum(MESSAGE_OVERHEAD + estimate_text_tokens(message.content) for message in pair)
        if size > remaining:
            continue
        remaining -= size
        selected.append(pair)
    messages.extend(
        {"role": message.role, "content": message.content}
        for pair in reversed(selected)
        for message in pair
    )
    estimate = limit - attachment_reserve - remaining - extra_reserve
    logger.info(
        "context_budget input_limit=%s estimate=%s instructions=%s current=%s reply=%s "
        "summary=%s history=%s selected_pairs=%s attachment_reserve=%s",
        limit,
        estimate,
        estimate_text_tokens(instructions),
        estimate_text_tokens(original),
        estimate_text_tokens(current) - estimate_text_tokens(original),
        summary_tokens,
        initial_remaining - remaining - summary_tokens,
        len(selected),
        attachment_reserve,
    )
    return BudgetedContext(messages, current, estimate)
