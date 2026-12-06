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
    )
