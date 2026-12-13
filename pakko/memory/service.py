from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

from pakko.config import Settings
from pakko.documents import DocumentSnapshot
from pakko.memory.context import WorkingContext
from pakko.memory.long_term import LongTermMemory
from pakko.memory.repository import (
    AnswerLink,
    ChatContext,
    DeliveryReceipt,
    LinkedAnswer,
    MessageRecord,
    SQLiteMemoryRepository,
    TurnState,
)


@dataclass(slots=True)
class LoadedContext:
    context: ChatContext
    reset_due_to_inactivity: bool = False


class MemoryService:
    def __init__(self, settings: Settings, repository: SQLiteMemoryRepository) -> None:
        self.long_term = LongTermMemory(settings, repository)
        self._settings = settings
        self._repository = repository

    async def load_context_with_status(
        self,
        chat_id: int,
        ttl_seconds: int | None = None,
    ) -> LoadedContext:
        limit = 0 if ttl_seconds == 0 else self._settings.max_recent_messages
        context = await self._repository.get_context(chat_id, limit, settings=self._settings)
        if ttl_seconds == 0:
            context.summary = None
            return LoadedContext(context)
        age_seconds = (datetime.now(UTC) - context.last_activity_at).total_seconds()
        ttl = (
            self._settings.context_ttl_seconds
            if ttl_seconds is None
            else min(ttl_seconds, self._settings.max_context_ttl_seconds)
        )
        if age_seconds >= ttl:
            await self._repository.clear_chat(
                chat_id, context.generation, idle_before=datetime.now(UTC) - timedelta(seconds=ttl)
            )
            return LoadedContext(
                context=await self._repository.get_context(
                    chat_id,
                    self._settings.max_recent_messages,
                    settings=self._settings,
                ),
                reset_due_to_inactivity=True,
            )
        return LoadedContext(context=context)

    def message_cutoff(self) -> str:
        return (
            datetime.now(UTC) - timedelta(seconds=self._settings.message_retention_seconds)
        ).isoformat()

    async def answer_history(
        self, chat_id: int, generation: str, answer_id: int, user_id: int
    ) -> list[MessageRecord]:
        return await self._repository.answer_history(
            chat_id, generation, answer_id, user_id, 64, cutoff=self.message_cutoff()
        )

    async def working_context(
        self,
        history: ChatContext,
        user_id: int,
        *,
        reply_answer_id: int | None = None,
        reply: str | None = None,
        personal: bool = False,
        search_first: bool = False,
    ) -> WorkingContext | None:
        focus: list[MessageRecord] = []
        episodes = []
        if history.messages:
            target = reply_answer_id or history.messages[-1].id
            focus = await self.answer_history(history.chat_id, history.generation, target, user_id)
            if reply_answer_id is not None and not focus:
                return None
            episodes = await self._repository.episodes(history, user_id, self.message_cutoff())
        elif reply_answer_id is not None:
            return None
        subjects: tuple[str, ...] = ()
        if personal and self._settings.enable_long_term_memory:
            subjects = tuple(
                r.subject for r in await self.long_term.list_records(user_id, active_only=True)
            )
        return WorkingContext(
            user_id,
            history,
            tuple(focus),
            tuple(episodes),
            reply,
            reply_answer_id is not None,
            subjects,
            search_first,
        )

    async def select_episode(self, view: WorkingContext, episode: int) -> WorkingContext | None:
        if not episode or view.anchored:
            return view
        if not 1 <= episode <= len(view.episodes):
            return None
        selected = view.episodes[episode - 1]
        records = await self.answer_history(
            view.history.chat_id, view.history.generation, selected.answer_id, view.user_id
        )
        if not records:
            return None
        return replace(view, focus=tuple(records), anchored=True)

    async def append_exchange(
        self,
        chat_id: int,
        user_text: str,
        assistant_text: str,
        generation: str | None = None,
        *,
        link: AnswerLink | None = None,
        receipt: DeliveryReceipt | None = None,
        document: DocumentSnapshot | None = None,
        memory_source: tuple[int, int] | None = None,
        public_search_owner: int | None = None,
        continues_public_search: bool = False,
        user_created_at: datetime | None = None,
        public_search_titles: tuple[str, ...] = (),
        public_search_parent: int | None = None,
        public_search_spans: tuple[str, ...] | None = None,
        state: TurnState | None = None,
    ) -> bool:
        return await self._repository.append_exchange(
            chat_id,
            user_text,
            assistant_text,
            generation,
            link=link,
            receipt=receipt,
            document=document,
            memory_source=memory_source,
            public_search_owner=public_search_owner,
            continues_public_search=continues_public_search,
            user_created_at=user_created_at,
            public_search_titles=public_search_titles,
            public_search_parent=public_search_parent,
            public_search_spans=public_search_spans,
            state=state,
        )

    async def latest_document(
        self,
        chat_id: int,
        user_id: int,
        generation: str,
    ) -> DocumentSnapshot | None:
        return await self._repository.latest_document(chat_id, user_id, generation)

    async def last_research(self, chat_id: int, user_id: int) -> LinkedAnswer | None:
        return await self._repository.answer_link(chat_id, user_id, profile="deep_research")

    async def is_current(self, chat_id: int, generation: str) -> bool:
        return await self._repository.is_current(chat_id, generation)
