"""Decision + critic agents (BOP pattern: critic may only confirm ACCEPT or escalate)."""

from __future__ import annotations

import time

from underwriter.agents.schemas import CriticLLMResult, GraphDeps
from underwriter.bop.application import application_text, third_party_text
from underwriter.llm.gemini import GeminiCompletionError
from underwriter.state import Decision, UnderwritingState, make_agent_step, utc_now_iso

_CRITIC_PROMPT = """\
You are a senior underwriting reviewer performing a final confirmatory check.
This application has ALREADY passed appetite, the statistical risk screen, and
a completeness check. The standing decision is ACCEPT.

Your DEFAULT is to UPHOLD the ACCEPT. Overturn it to REFER_TO_HUMAN ONLY if
you can point to a SPECIFIC, DECISIVE business-specific exclusion for this
business type whose deciding fact is genuinely absent or contradicted.

Do NOT overturn for: routine undocumented requirements, unstated dates,
ancillary coverages, generic ambiguity, or anything the completeness check
already cleared. If you cannot name a specific decisive missing exclusion,
UPHOLD ACCEPT.

Business type: {business_type}
Prior reasoning: {reason}

=== APPLICATION ===
{app_text}

=== THIRD-PARTY DATA ===
{tpd_text}

=== GUIDELINES ===
{guidelines}
"""


def _path_decision(state: UnderwritingState) -> tuple[Decision, str, str]:
    """Map graph path so far onto a tentative decision (no extra LLM)."""
    appetite = state.get("appetite_status")
    completeness = state.get("completeness_status")
    tpd = state.get("tpd_finding")
    reason = state.get("rationale") or ""

    if appetite == "OUT_OF_APPETITE":
        return "REJECT", reason or "Out of appetite.", "rules"
    if completeness == "MISSING_IRRECOVERABLE":
        return "REFER_TO_HUMAN", reason or "Missing irrecoverable facts.", "agent"
    if tpd == "REVEALS_VIOLATION":
        return "REJECT", reason or "Third-party data reveals a guideline violation.", "agent"
    if completeness == "COMPLETE" or tpd == "CONFIRMS_CLEAN":
        cap = state.get("logistic_cap")
        suffix = f" Passed risk screen (cap={cap})." if cap is not None else ""
        return "ACCEPT", (reason or "Application is compliant.") + suffix, "agent"
    return (
        "REFER_TO_HUMAN",
        reason or "Insufficient information for an automated decision.",
        "agent",
    )


def reject_early_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    _ = deps
    reason = state.get("rationale") or "Rejected by appetite rules."
    return {
        "tentative_decision": "REJECT",
        "decision": "REJECT",
        "decision_source": "rules",
        "rationale": reason,
        "confidence_score": 1.0,
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "reject_early",
                {"appetite_status": state.get("appetite_status")},
                {"decision": "REJECT", "reason": reason},
            )
        ],
    }


def refer_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    _ = deps
    reason = state.get("hitl_reason") or state.get("rationale") or (
        "Insufficient information to render an automated decision."
    )
    return {
        "tentative_decision": "REFER_TO_HUMAN",
        "decision": "REFER_TO_HUMAN",
        "decision_source": "agent",
        "rationale": reason,
        "hitl_required": True,
        "hitl_reason": reason,
        "confidence_score": 0.0,
        "status": "awaiting_human",
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "refer",
                {"completeness_status": state.get("completeness_status")},
                {"decision": "REFER_TO_HUMAN", "reason": reason},
            )
        ],
    }


def decision_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    started = time.perf_counter()
    tentative, reason, source = _path_decision(state)
    elapsed = int((time.perf_counter() - started) * 1000)
    confidence = 1.0 if tentative == "REJECT" else 0.92 if tentative == "ACCEPT" else 0.0
    return {
        "tentative_decision": tentative,
        "rationale": reason,
        "decision_source": source,
        "confidence_score": confidence,
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "decision",
                {
                    "appetite_status": state.get("appetite_status"),
                    "completeness_status": state.get("completeness_status"),
                    "tpd_finding": state.get("tpd_finding"),
                },
                {"tentative_decision": tentative, "reason": reason, "source": source},
                latency_ms=elapsed,
            )
        ],
    }


def reflect_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    started = time.perf_counter()
    tentative: Decision = state.get("tentative_decision") or "REFER_TO_HUMAN"
    threshold = deps.settings.auto_accept_threshold
    model: str | None = None
    source = state.get("decision_source") or "agent"
    reason = state.get("rationale") or ""
    confidence = state.get("confidence_score")
    citations: list[str] = []

    if tentative != "ACCEPT":
        final: Decision = tentative
        critic = {"skipped": True, "reason": f"critic does not overturn {tentative}"}
    elif deps.llm is None:
        final = "ACCEPT"
        critic = {"skipped": True, "reason": "no LLM client; upholding ACCEPT"}
        if confidence is None:
            confidence = 0.92
        if confidence < threshold:
            final = "REFER_TO_HUMAN"
            reason = f"[critic] confidence {confidence} below auto-accept threshold {threshold}"
            source = "critic"
    else:
        fields = state.get("extracted_fields") or {}
        business_type = state.get("business_type") or "Unknown"
        chunks = state.get("retrieval_context") or deps.guidelines.retrieval_chunks(
            str(business_type)
        )
        guidelines = "\n\n".join(
            str(chunk.get("text") if isinstance(chunk, dict) else chunk) for chunk in chunks
        )
        prompt = _CRITIC_PROMPT.format(
            business_type=business_type,
            reason=reason,
            app_text=application_text(fields, limit=9000),
            tpd_text=third_party_text(state.get("enrichment_data") or {}),
            guidelines=guidelines[:4000],
        )
        model = deps.settings.gemini_pro_model
        try:
            payload = deps.complete_json(prompt, CriticLLMResult, model)
            parsed = CriticLLMResult.model_validate(payload)
            named = (parsed.specific_missing_exclusion or "").strip()
            confidence = float(parsed.confidence)
            # Discipline: only honor escalation if the critic named a concrete gap
            # AND confidence is below the auto-accept threshold, or a named exclusion.
            if parsed.decision == "REFER_TO_HUMAN" and named:
                final = "REFER_TO_HUMAN"
                source = "critic"
                reason = f"[critic escalated to REFER] {parsed.reason}"
                citations.append(named)
            elif confidence < threshold:
                final = "REFER_TO_HUMAN"
                source = "critic"
                reason = (
                    f"[critic] confidence {confidence} below auto-accept "
                    f"threshold {threshold}: {parsed.reason}"
                )
            else:
                final = "ACCEPT"
                source = "critic"
                reason = f"[critic confirmed ACCEPT] {parsed.reason}"
            critic = parsed.model_dump()
        except (GeminiCompletionError, RuntimeError, ValueError) as exc:
            final = "REFER_TO_HUMAN"
            source = "critic"
            reason = f"[critic parse failure — default REFER] {exc}"
            confidence = 0.0
            critic = {"error": str(exc), "default": "REFER_TO_HUMAN"}

    hitl = final == "REFER_TO_HUMAN"
    elapsed = int((time.perf_counter() - started) * 1000)
    update: dict = {
        "decision": final,
        "tentative_decision": tentative,
        "decision_source": source,
        "rationale": reason,
        "confidence_score": confidence,
        "hitl_required": hitl,
        "hitl_reason": reason if hitl else state.get("hitl_reason"),
        "status": "awaiting_human" if hitl else "processing",
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "reflect",
                {"tentative_decision": tentative},
                {"decision": final, "critic": critic, "confidence": confidence},
                model=model,
                latency_ms=elapsed,
            )
        ],
    }
    if citations:
        update["guideline_citations"] = citations
    return update
