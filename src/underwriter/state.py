"""LangGraph-facing underwriting state (architecture §5.3 + tenant_id)."""

from __future__ import annotations

import operator
from datetime import UTC, datetime
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

Decision = Literal["ACCEPT", "REJECT", "REFER_TO_HUMAN"]
SourceChannel = Literal["email", "api", "portal"]
SubmissionStatus = Literal[
    "received",
    "processing",
    "awaiting_human",
    "completed",
    "failed",
]
AppetiteStatus = Literal["IN_APPETITE", "OUT_OF_APPETITE", "UNCLEAR"]
CompletenessStatus = Literal["COMPLETE", "MISSING_RECOVERABLE", "MISSING_IRRECOVERABLE"]
TpdFinding = Literal["REVEALS_VIOLATION", "CONFIRMS_CLEAN", "STILL_AMBIGUOUS"]
DecisionSource = Literal["rules", "agent", "critic", "human"]


class DocumentRef(TypedDict):
    doc_id: str
    gcs_uri: str
    filename: str
    doc_type: str | None
    classification_confidence: float | None


class AgentStepRecord(TypedDict):
    agent_name: str
    timestamp: str
    input_summary: dict
    output: dict
    model: str | None
    latency_ms: int


class UnderwritingState(TypedDict, total=False):
    # Identity
    submission_id: str
    tenant_id: str
    thread_id: str
    created_at: str
    updated_at: str

    # Intake
    source_channel: SourceChannel
    broker_id: str | None
    line_of_business: str
    effective_date: str | None
    documents: list[DocumentRef]
    business_type: str
    raw_application: dict

    # Extracted & enriched data
    extracted_fields: dict
    enrichment_data: dict
    logistic_cap: float | None

    # Agent pipeline outputs
    appetite_result: dict | None
    appetite_status: AppetiteStatus | None
    completeness_result: dict | None
    completeness_status: CompletenessStatus | None
    tpd_finding: TpdFinding | None
    retrieval_context: Annotated[list[dict], operator.add]

    # Decision
    tentative_decision: Decision | None
    decision: Decision | None
    decision_source: DecisionSource | None
    rationale: str | None
    decisive_facts: Annotated[list[str], operator.add]
    guideline_citations: Annotated[list[str], operator.add]
    confidence_score: float | None

    # HITL
    hitl_required: bool
    hitl_reason: str | None
    human_decision: Decision | None
    human_notes: str | None
    human_reviewer_id: str | None

    # Audit
    agent_steps: Annotated[list[AgentStepRecord], operator.add]
    errors: Annotated[list[dict], operator.add]
    audit_record: dict | None
    status: SubmissionStatus


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def make_agent_step(
    agent_name: str,
    input_summary: dict,
    output: dict,
    *,
    model: str | None = None,
    latency_ms: int = 0,
) -> AgentStepRecord:
    return AgentStepRecord(
        agent_name=agent_name,
        timestamp=utc_now_iso(),
        input_summary=input_summary,
        output=output,
        model=model,
        latency_ms=latency_ms,
    )


def new_underwriting_state(
    *,
    tenant_id: str,
    submission_id: str | None = None,
    line_of_business: str = "BOP",
    source_channel: SourceChannel = "api",
    broker_id: str | None = None,
    effective_date: str | None = None,
    documents: list[DocumentRef] | None = None,
    raw_application: dict | None = None,
    extracted_fields: dict | None = None,
) -> UnderwritingState:
    """Build a received-state record with empty pipeline fields."""
    now = utc_now_iso()
    sid = submission_id or f"sub_{uuid4().hex[:12]}"
    return UnderwritingState(
        submission_id=sid,
        tenant_id=tenant_id,
        thread_id=sid,
        created_at=now,
        updated_at=now,
        source_channel=source_channel,
        broker_id=broker_id,
        line_of_business=line_of_business,
        effective_date=effective_date,
        documents=list(documents or []),
        business_type="",
        raw_application=dict(raw_application or {}),
        extracted_fields=dict(extracted_fields or {}),
        enrichment_data={},
        logistic_cap=None,
        appetite_result=None,
        appetite_status=None,
        completeness_result=None,
        completeness_status=None,
        tpd_finding=None,
        retrieval_context=[],
        tentative_decision=None,
        decision=None,
        decision_source=None,
        rationale=None,
        decisive_facts=[],
        guideline_citations=[],
        confidence_score=None,
        hitl_required=False,
        hitl_reason=None,
        human_decision=None,
        human_notes=None,
        human_reviewer_id=None,
        agent_steps=[],
        errors=[],
        audit_record=None,
        status="received",
    )
