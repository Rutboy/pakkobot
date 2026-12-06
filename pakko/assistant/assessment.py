from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from pakko.llm.client import LLMResult
from pakko.search.decision import RequestPlan, SearchPolicy


class EvidenceStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNVERIFIED = "unverified"
    CONFLICTING = "conflicting"
    NOT_APPLICABLE = "not_applicable"


@dataclass(slots=True)
class AnswerAssessment:
    evidence_status: EvidenceStatus
    response_status: str
    has_text: bool
    technically_complete: bool
    search_requested: bool
    search_executed: bool
    search_succeeded: bool
    search_failed: bool
    citation_count: int
    invalid_annotations: int
    budget_exhausted: bool
    needs_more_research: bool
    verification: "VerificationResult | None" = None
    review_calls: int = 0
    revision_accepted: bool = False
    review_seconds: float = 0
    revision_seconds: float = 0
    review_cost_usd: float = 0
    revision_cost_usd: float = 0
    consulted_count: int = 0
    search_state: str = "not_executed"


class VerificationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["minor", "major", "critical"]
    category: Literal["safety", "factual", "logic", "coverage", "evidence", "constraints"]
    description: str
    suggested_fix: str


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["pass", "revise", "insufficient_evidence"]
    evidence_status: EvidenceStatus
    semantic_complete: bool
    issues: list[VerificationIssue]
    needs_more_research: bool


class DraftIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["safety", "factual", "logic", "evidence", "coverage", "format"]
    target: str
    explanation: str
    search_query: str


class DraftReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issues: list[DraftIssue]
    preserve: list[str]
    conflicting_sources: bool


class DraftRepair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    fixed: list[int]


def assess_result(
    result: LLMResult,
    plan: RequestPlan,
    *,
    search_failed: bool = False,
    budget_exhausted: bool = False,
) -> AnswerAssessment:
    count = len(result.evidence.citations) or len(result.sources)
    requested = plan.search_policy == SearchPolicy.REQUIRED or plan.search_blocked
    return AnswerAssessment(
        evidence_status=(
            EvidenceStatus.NOT_APPLICABLE
            if plan.search_policy == SearchPolicy.DISABLED and not plan.search_blocked
            else EvidenceStatus.UNVERIFIED
        ),
        response_status=result.status,
        has_text=bool(result.text.strip()),
        technically_complete=result.status == "completed" and bool(result.text.strip()),
        search_requested=requested,
        search_executed=result.web_search_used or result.usage.web_search_calls > 0,
        search_succeeded=result.web_search_used,
        search_failed=search_failed
        or result.search_failed
        or result.status == "search_unavailable",
        citation_count=count,
        invalid_annotations=result.evidence.invalid_annotations,
        budget_exhausted=budget_exhausted or result.incomplete_reason == "max_output_tokens",
        needs_more_research=requested and (not result.web_search_used or count == 0),
        consulted_count=len(result.evidence.consulted_sources),
        search_state=(
            "unavailable"
            if search_failed or result.search_failed or result.status == "search_unavailable"
            else "cited"
            if count
            else "sources_found"
            if result.evidence.consulted_sources
            else "executed"
            if result.web_search_used
            else "blocked"
            if plan.search_blocked
            else "user_forbidden"
            if plan.decision_reason in {"explicit_no_web", "inherited_no_web"}
            else "not_needed"
            if plan.search_policy == SearchPolicy.DISABLED
            else "not_executed"
        ),
    )
