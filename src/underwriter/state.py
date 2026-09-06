"""LangGraph-facing underwriting state (architecture §5.3 + tenant_id)."""

from datetime import datetime, timezone
from typing import Literal, Optional, TypedDict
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


class DocumentRef(TypedDict):
    doc_id: str
    gcs_uri: str
    filename: str
    doc_type: Optional[str]
    classification_confidence: Optional[float]


class AgentStepRecord(TypedDict):
    agent_name: str
    timestamp: str
    input_summary: dict
    output: dict
    model: Optional[str]
    latency_ms: int


class UnderwritingState(TypedDict):
    # Identity
    submission_id: str
    tenant_id: str
    thread_id: str
    created_at: str
    updated_at: str

    # Intake
    source_channel: SourceChannel
    broker_id: Optional[str]
    line_of_business: str
    effective_date: Optional[str]
    documents: list[DocumentRef]

    # Extracted & enriched data
    extracted_fields: dict
    enrichment_data: dict

    # Agent pipeline outputs
    appetite_result: Optional[dict]
    completeness_result: Optional[dict]
    retrieval_context: list[dict]

    # Decision
    decision: Optional[Decision]
    rationale: Optional[str]
    decisive_facts: list[str]
    guideline_citations: list[str]
    confidence_score: Optional[float]

    # HITL
    hitl_required: bool
    hitl_reason: Optional[str]
    human_decision: Optional[Decision]
    human_notes: Optional[str]
    human_reviewer_id: Optional[str]

    # Audit
    agent_steps: list[AgentStepRecord]
    errors: list[dict]
    status: SubmissionStatus


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_underwriting_state(
    *,
    tenant_id: str,
    submission_id: str | None = None,
    line_of_business: str = "BOP",
    source_channel: SourceChannel = "api",
    broker_id: str | None = None,
    effective_date: str | None = None,
    documents: list[DocumentRef] | None = None,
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
        extracted_fields={},
        enrichment_data={},
        appetite_result=None,
        completeness_result=None,
        retrieval_context=[],
        decision=None,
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
        status="received",
    )
