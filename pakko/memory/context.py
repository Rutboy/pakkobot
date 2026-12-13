"""A request-local view of the delivered ledger. Only SQLite can supply a focus."""

import json
from dataclasses import dataclass, replace

from pakko.memory.repository import ChatContext, Episode, MessageRecord


def _size(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode())


@dataclass(frozen=True, slots=True)
class WorkingContext:
    user_id: int
    history: ChatContext
    focus: tuple[MessageRecord, ...] = ()
    episodes: tuple[Episode, ...] = ()
    reply: str | None = None
    anchored: bool = False
    subjects: tuple[str, ...] = ()
    search_first: bool = False

    @property
    def previous_answer(self) -> MessageRecord | None:
        return self.focus[-1] if self.focus else None

    @property
    def previous_request(self) -> MessageRecord | None:
        return self.focus[-2] if len(self.focus) >= 2 else None

    @property
    def turns(self) -> tuple[MessageRecord, ...]:
        if not self.previous_request or self.previous_request.public_search_owner != self.user_id:
            return ()
        return tuple(
            m for m in self.focus if m.role == "user" and m.public_search_owner == self.user_id
        )

    @property
    def titles(self) -> tuple[str, ...]:
        if not self.turns:
            return ()
        return tuple(
            dict.fromkeys(t for m in reversed(self.focus) for t in m.public_search_titles)
        )[:24]

    def routing_data(
        self,
        control_request: str | None,
        capacity: int,
        *,
        pending: dict[str, object] | None = None,
    ) -> str:
        # Keep the original numbering even when an excerpt has to be omitted.
        data: dict[str, object] = {
            "control_request": control_request,
            "current_turn": len(self.turns),
            "reply_targets_previous_answer": self.anchored,
            "memory_subjects": self.subjects,
        }
        remaining = capacity - _size(data) - (_size(pending) + 32 if pending else 0)
        for key, text, chars in (
            (
                "previous_request",
                self.previous_request.content if self.previous_request else "",
                1200,
            ),
            (
                "working_task",
                self.previous_request.state.task if self.previous_request else "",
                1200,
            ),
            ("previous_answer", self.previous_answer.content if self.previous_answer else "", 3000),
            ("telegram_reply", self.reply or "", 1200),
            ("summary", self.history.summary or "", 1500),
        ):
            value = text[: min(chars, max(0, remaining // 5))]
            data[key] = value
            remaining -= _size({key: value})

        def add(key: str, items: list[dict[str, object]], fraction: float) -> None:
            nonlocal remaining
            selected = []
            space = int(remaining * fraction)
            for item in items:
                size = _size(item) + 2
                if size <= space:
                    selected.append(item)
                    space -= size
            data[key] = selected
            remaining -= _size({key: selected})

        add(
            "public_task_turns",
            [
                {
                    "turn": i,
                    "text": (
                        t.content
                        if t.public_search_spans is None
                        else "\n".join(t.public_search_spans)
                    )[:1200],
                    "at": t.created_at.isoformat(),
                }
                for i, t in enumerate(self.turns)
            ],
            0.4,
        )
        add(
            "public_sources",
            [{"turn": i, "title": t} for i, t in enumerate(self.titles, len(self.turns) + 1)],
            0.35,
        )
        # Expose both ends of a long timeline. Prefer heads of topics to replaced steps.
        by_id = {e.answer_id: i for i, e in enumerate(self.episodes, 1)}
        parents = {e.state.parent_answer for e in self.episodes}

        def lineage(e: Episode) -> list[str]:
            chain: list[str] = []
            while e.public and len(chain) < 64:
                chain.append(e.public)
                parent = by_id.get(e.state.parent_answer or 0)
                if parent is None:
                    break
                e = self.episodes[parent - 1]
            return list(reversed(chain))

        # The active public chain is already available with zero-based span indices.
        # Listing it again as independent episodes lets a partial ancestor replace it.
        active = {turn.id + 1 for turn in self.turns}
        alternatives = [e for e in self.episodes if e.answer_id not in active]
        heads = [e for e in alternatives if e.answer_id not in parents]
        ordering = [
            *heads[:1],
            *reversed(heads[1:]),
            *(e for e in alternatives if e.answer_id in parents),
        ]
        add(
            "episodes",
            [
                {
                    "episode": by_id[e.answer_id],
                    "at": e.at,
                    "request": e.request,
                    "task": e.state.task,
                    "answer": e.answer,
                    "outcome": e.state.outcome[:320],
                    "parent": by_id.get(e.state.parent_answer or 0),
                    "public": lineage(e),
                }
                for e in ordering
            ],
            1,
        )
        if pending is not None:
            data["pending_operation"] = pending
        return json.dumps(data, ensure_ascii=False)

    def for_answer(self, prior_focus: tuple[MessageRecord, ...] = ()) -> ChatContext:
        # Only a Telegram Reply scopes the window to a specific exchange.
        if self.anchored:
            return replace(self.history, messages=list(self.focus), summary=None)
        if not self.focus:
            return self.history
        # The selected exchange and its lineage outrank unrelated recent history.
        messages = {m.id: m for m in self.history.messages}
        messages.update({m.id: m for m in self.focus})
        # A later choice in the same chain may already have left the recent window.
        if any(m.id == self.focus[-1].id for m in prior_focus):
            messages.update({m.id: m for m in prior_focus if m.id > self.focus[-1].id})
        return replace(self.history, messages=sorted(messages.values(), key=lambda m: m.id))
