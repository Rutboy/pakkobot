import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from openai import APIError

from pakko.assistant.assessment import AnswerAssessment, assess_result
from pakko.assistant.confidence import (
    ConfidenceAssessment,
    assess_confidence,
    strip_confidence_marker,
)
from pakko.assistant.verification import verify_answer
from pakko.config import Settings
from pakko.llm.client import (
    LLMInputAttachment,
    LLMResult,
    ModelResponseError,
    OpenAIResponsesClient,
    WebSearchUnavailable,
)
from pakko.llm.context import build_context
from pakko.llm.evidence import urls
from pakko.llm.prompts import (
    CORE_PROMPT,
    RESEARCH_PROMPT,
    SAFETY_PROMPT,
    SEARCH_PROMPT,
    SYSTEM_PROMPT,
    TELEGRAM_PROMPT,
)
from pakko.memory.repository import MessageRecord
from pakko.memory.service import MemoryService
from pakko.request import RequestBudget, RequestLimitError
from pakko.search.decision import (
    RequestPlan,
    SearchPolicy,
    TaskType,
    contains_private_data,
    plan_request,
)
from pakko.summarization.service import SummarizationService

logger = logging.getLogger(__name__)

WEB_SEARCH_RETRY_PROMPT = """Предыдущая попытка ответа получилась низкой уверенности
или попросила веб-проверку через технический маркер.
Используй веб-поиск, чтобы проверить факты и усилить ответ, но не затягивай исследование.
Если после веб-поиска уверенность все еще низкая, дай лучший доступный ответ
и отметь это только в техническом маркере.
Не начинай с технических пояснений о повторной попытке."""


WEB_SEARCH_UNAVAILABLE_PROMPT = """Веб-поиск недоступен из-за технического сбоя.
Ответь без веб-поиска: используй доступный контекст, знания модели и осторожные выводы.
Не отказывайся от ответа только из-за отсутствия веб-проверки.
Если вопрос зависит от свежих данных, кратко скажи пользователю,
что интернет-проверка сейчас не сработала,
и явно отдели уверенные факты от предположений."""

EMPTY_RESPONSE_FALLBACK = (
    "Я не получил содержательный ответ от модели. Попробуйте переформулировать запрос "
    "или добавить деталей, и я разберу его по существу."
)
SEARCH_NOTICE = "Интернет-проверка сейчас недоступна."
EVIDENCE_NOTICE = "Поиск не дал источников, подтверждающих ответ."
LINK_NOTICE = "Обычные ссылки без знака ↗ не подтверждены поиском."
CLEARED_NOTICE = "Контекст очищен. Начинаем новый диалог."


@dataclass(frozen=True, slots=True)
class PreparedAnswer:
    text: str
    generation: str | None = None
    user_text: str | None = None
    search_policy: SearchPolicy | None = None
    citation_urls: tuple[str, ...] = ()
    assessment: AnswerAssessment | None = None


class AssistantService:
    def __init__(
        self,
        settings: Settings,
        memory: MemoryService,
        llm: OpenAIResponsesClient,
        summarization: SummarizationService,
    ) -> None:
        self._settings = settings
        self._memory = memory
        self._llm = llm
        self._summarization = summarization

    async def answer(
        self,
        chat_id: int,
        user_text: str,
        reply_context: str | None = None,
        attachments: list[LLMInputAttachment] | None = None,
    ) -> str:
        if self._memory.is_clear_intent(user_text):
            await self._memory.clear_chat(chat_id)
            return CLEARED_NOTICE

        budget = RequestBudget.start(self._settings)
        async with budget.timeout():
            prepared = await self.prepare_answer(
                chat_id,
                user_text,
                reply_context=reply_context,
                attachments=attachments,
                budget=budget,
            )
            await self.record_delivery(chat_id, prepared, prepared.text)
        return prepared.text

    async def prepare_answer(
        self,
        chat_id: int,
        user_text: str,
        *,
        reply_context: str | None = None,
        attachments: list[LLMInputAttachment] | None = None,
        budget: RequestBudget,
        on_search_required: Callable[[], Awaitable[None]] | None = None,
    ) -> PreparedAnswer:
        if len(user_text) > self._settings.max_user_message_chars:
            raise RequestLimitError("User message exceeds configured length")
        loaded_context = await self._memory.load_context_with_status(chat_id)
        context = loaded_context.context
        input_attachments = attachments or []
        if (
            len(input_attachments) > self._settings.max_attachments
            or sum(len(item.data) for item in input_attachments)
            > self._settings.max_attachment_bytes
            or any(
                len(item.data) > self._settings.max_input_file_bytes for item in input_attachments
            )
        ):
            raise RequestLimitError("Attachments exceed request limits")
        if reply_context:
            reply_context = reply_context[: self._settings.max_user_message_chars]
        recent_user_text = next(
            (message.content for message in reversed(context.messages) if message.role == "user"),
            None,
        )
        plan = plan_request(
            self._settings,
            user_text,
            recent_user_text=recent_user_text,
            reply_context=reply_context,
            has_attachments=bool(input_attachments),
            budget=budget,
            private_context=contains_private_data(
                [context.summary, *(message.content for message in context.messages)],
            ),
        )
        instructions = self._instructions(plan)
        current_user_prompt = self._build_current_user_prompt(user_text, reply_context)
        if self._settings.context_strategy == "legacy":
            messages = self._build_messages(
                current_user_prompt,
                context.summary,
                context.messages,
                attachments=input_attachments,
                instructions=instructions,
            )
        else:
            limit = min(
                budget.input_left,
                self._settings.context_token_budget or self._settings.max_input_tokens,
            )
            # Binary/provider framing is estimated here, then counted authoritatively by Responses.
            attachment_reserve = min(
                limit // 4,
                sum(
                    len(attachment.data) if attachment.mime_type.startswith("text/") else 1_024
                    for attachment in input_attachments
                ),
            )
            context_input = build_context(
                instructions,
                user_text,
                reply_context,
                context.summary,
                context.messages,
                limit=limit,
                attachment_reserve=attachment_reserve,
            )
            messages = [
                *context_input.messages,
                {
                    "role": "user",
                    "content": self._build_user_content(
                        context_input.current,
                        input_attachments,
                    ),
                },
            ]

        if on_search_required and plan.search_policy == SearchPolicy.REQUIRED and budget.tools_left:
            await on_search_required()

        started = perf_counter()
        deadline = budget.deadline
        budget.deadline -= min(
            self._settings.telegram_delivery_reserve_seconds, budget.remaining() / 3
        )
        try:
            result, fallback = await self._generate(messages, plan, budget, current_user_prompt)
            assessment = assess_result(
                result,
                plan,
                search_failed=fallback,
                budget_exhausted=budget.calls_left <= 0 or budget.output_left < 16,
            )
            result, assessment = await verify_answer(
                self._settings,
                self._llm,
                messages,
                current_user_prompt,
                plan,
                result,
                assessment,
                budget,
            )
        finally:
            budget.deadline = deadline

        logger.info(
            "assistant_response status=%s web_search_used=%s input=%s output=%s "
            "search_calls=%s final_call_cost_usd=%.6f context_reset=%s task=%s search=%s "
            "reason=%s effort=%s prompt=%s evidence=%s citations=%s invalid_annotations=%s "
            "duration_ms=%.0f llm_calls=%s provider_attempts=%s search_failed=%s "
            "request_cost_usd=%.6f unknown_cost_reserve_usd=%.6f",
            result.status,
            result.web_search_used,
            result.usage.input_tokens,
            result.usage.output_tokens,
            result.usage.web_search_calls,
            result.usage.estimated_cost_usd,
            loaded_context.reset_due_to_inactivity,
            plan.task_type,
            plan.search_policy,
            plan.decision_reason,
            plan.reasoning_effort,
            self._settings.prompt_version,
            assessment.evidence_status,
            assessment.citation_count,
            assessment.invalid_annotations,
            (perf_counter() - started) * 1_000,
            self._settings.max_llm_calls_per_request - budget.calls_left,
            budget.provider_attempts,
            assessment.search_failed,
            budget.estimated_cost_usd,
            budget.reserved_unknown_cost_usd,
        )
        prepared = PreparedAnswer(
            "",
            context.generation,
            search_policy=plan.search_policy,
            citation_urls=(
                tuple(source.url for source in result.evidence.sources)
                or tuple(url for label in result.sources for url in urls(label))
            ),
            assessment=assessment,
        )
        if result.status == "verification_rejected":
            return replace(prepared, text=result.text, citation_urls=())
        if result.status == "refused" or result.incomplete_reason == "content_filter":
            return replace(prepared, text="Модель не смогла ответить на этот запрос.")
        if not result.text:
            notice = (
                "Ответ не завершён в пределах лимита генерации."
                if (result.status == "incomplete")
                else EMPTY_RESPONSE_FALLBACK
            )
            return replace(prepared, text=notice)
        text = result.text
        if result.status == "incomplete":
            text = f"Ответ получился неполным.\n\n{text}"
        if (
            plan.search_blocked
            or assessment.search_failed
            or (
                result.status == "incomplete"
                and assessment.search_requested
                and not assessment.search_succeeded
            )
        ):
            text = f"{SEARCH_NOTICE}\n\n{text}"
        elif (
            self._settings.citation_strategy == "structured"
            and assessment.search_succeeded
            and not assessment.citation_count
        ):
            text = f"{EVIDENCE_NOTICE}\n\n{text}"
        if (
            assessment.search_executed or assessment.search_requested
        ) and result.evidence.generated_urls:
            text = f"{text}\n\n{LINK_NOTICE}"
        return replace(
            prepared, text=text, user_text=self._memory_user_text(user_text, input_attachments)
        )

    async def is_current(self, chat_id: int, answer: PreparedAnswer) -> bool:
        return not answer.generation or await self._memory.is_current(chat_id, answer.generation)

    async def record_delivery(
        self, chat_id: int, answer: PreparedAnswer, delivered_text: str, *, partial: bool = False
    ) -> None:
        if answer.user_text is None or not delivered_text:
            return
        if partial:
            delivered_text += "\n\n[Ответ доставлен частично.]"
        if await self._memory.append_exchange(
            chat_id, answer.user_text, delivered_text, answer.generation
        ):
            self._summarization.schedule(chat_id)

    async def _generate(
        self,
        messages: list[dict[str, Any]],
        plan: RequestPlan,
        budget: RequestBudget,
        user_text: str,
    ) -> tuple[LLMResult, bool]:
        policy = plan.search_policy
        fallback = policy == SearchPolicy.REQUIRED and budget.tools_left <= 0
        first_messages = (
            self._build_web_search_unavailable_messages(messages)
            if fallback or plan.search_blocked
            else messages
        )
        if fallback:
            policy = SearchPolicy.DISABLED
        try:
            async with budget.timeout():
                result = await self._llm.create_response(
                    first_messages,
                    use_web_search=policy != SearchPolicy.DISABLED,
                    budget=budget,
                    search_policy=policy,
                    reasoning_effort=plan.reasoning_effort,
                    user_text=user_text,
                )
        except WebSearchUnavailable:
            if policy == SearchPolicy.DISABLED:
                raise
            fallback = True
            async with budget.timeout():
                result = await self._llm.create_response(
                    self._build_web_search_unavailable_messages(messages),
                    use_web_search=False,
                    budget=budget,
                    search_policy=SearchPolicy.DISABLED,
                    reasoning_effort=plan.reasoning_effort,
                    user_text=user_text,
                )
        if self._settings.prompt_version != "v1":
            result.text = strip_confidence_marker(result.text)
            return result, fallback
        assessment = self._apply_confidence_assessment(result)
        if (
            not fallback
            and plan.search_policy == SearchPolicy.AUTO
            and not result.web_search_used
            and result.status == "completed"
            and assessment.should_improve_with_web_search
            and budget.remaining() > 1
        ):
            try:
                async with budget.timeout():
                    improved = await self._llm.create_response(
                        self._build_retry_messages(messages),
                        use_web_search=True,
                        budget=budget,
                        search_policy=SearchPolicy.REQUIRED,
                        reasoning_effort=plan.reasoning_effort,
                        user_text=user_text,
                    )
                self._apply_confidence_assessment(improved)
                if improved.status == "completed" and improved.text:
                    result = improved
            except (
                TimeoutError,
                APIError,
                RequestLimitError,
                ModelResponseError,
                WebSearchUnavailable,
            ) as exc:
                logger.warning("web_search_improvement_failed error=%s", type(exc).__name__)
        return result, fallback

    def _instructions(self, plan: RequestPlan) -> str:
        today = datetime.now(UTC).date().isoformat()
        if self._settings.prompt_version == "v1":
            return f"{SYSTEM_PROMPT}\nТекущая дата UTC: {today}."
        prompts = [CORE_PROMPT, SAFETY_PROMPT, TELEGRAM_PROMPT]
        if plan.search_policy != SearchPolicy.DISABLED:
            prompts.append(SEARCH_PROMPT)
        if plan.task_type in {TaskType.RESEARCH, TaskType.COMPARISON}:
            prompts.append(RESEARCH_PROMPT)
        prompts.append(f"Текущая дата UTC: {today}.")
        return "\n\n".join(prompts)

    @staticmethod
    def _apply_confidence_assessment(result: LLMResult) -> ConfidenceAssessment:
        assessment = assess_confidence(result.text)
        result.text = assessment.clean_text
        return assessment

    @staticmethod
    def _build_current_user_prompt(user_text: str, reply_context: str | None) -> str:
        if not reply_context:
            return user_text
        return json.dumps(
            {"quoted_telegram_reply": reply_context.strip(), "current_request": user_text},
            ensure_ascii=False,
        )

    @staticmethod
    def _build_retry_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not messages:
            return [{"role": "developer", "content": WEB_SEARCH_RETRY_PROMPT}]
        return [
            *messages[:-1],
            {"role": "developer", "content": WEB_SEARCH_RETRY_PROMPT},
            messages[-1],
        ]

    @staticmethod
    def _build_web_search_unavailable_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not messages:
            return [{"role": "developer", "content": WEB_SEARCH_UNAVAILABLE_PROMPT}]
        return [
            *messages[:-1],
            {"role": "developer", "content": WEB_SEARCH_UNAVAILABLE_PROMPT},
            messages[-1],
        ]

    def _build_messages(
        self,
        user_text: str,
        summary: str | None,
        recent_messages: list[MessageRecord],
        *,
        attachments: list[LLMInputAttachment] | None = None,
        instructions: str | None = None,
    ) -> list[dict[str, Any]]:
        if instructions is None:
            today = datetime.now(UTC).date().isoformat()
            instructions = f"{SYSTEM_PROMPT}\nТекущая дата UTC: {today}."
        messages: list[dict[str, Any]] = [{"role": "developer", "content": instructions}]
        # Leave room for trusted search instructions and per-message framing.
        used = len(instructions.encode()) + len(user_text.encode()) + 1024
        recent = []
        for message in reversed(recent_messages):
            if message.role not in {"user", "assistant"}:
                continue
            message_size = len(message.content.encode()) + 32
            if used + message_size > self._settings.max_input_tokens:
                break
            used += message_size
            recent.append({"role": message.role, "content": message.content})
        if summary:
            summary_context = json.dumps({"conversation_summary": summary}, ensure_ascii=False)
            if used + len(summary_context.encode()) + 32 <= self._settings.max_input_tokens:
                messages.append({"role": "user", "content": summary_context})
        messages.extend(reversed(recent))
        messages.append(
            {
                "role": "user",
                "content": self._build_user_content(user_text, attachments or []),
            }
        )
        return messages

    @staticmethod
    def _build_user_content(
        user_text: str,
        attachments: list[LLMInputAttachment],
    ) -> str | list[dict[str, str]]:
        if not attachments:
            return user_text
        return [
            {"type": "input_text", "text": user_text},
            *(attachment.to_content_item() for attachment in attachments),
        ]

    @staticmethod
    def _memory_user_text(user_text: str, attachments: list[LLMInputAttachment]) -> str:
        if not attachments:
            return user_text
        names = ", ".join(attachment.filename for attachment in attachments)
        return f"{user_text}\n\n[Attachments: {names}]"
