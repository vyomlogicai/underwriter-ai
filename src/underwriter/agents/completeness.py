"""Completeness agent — missing decisive facts; recoverable vs irrecoverable."""

from __future__ import annotations

import time
from typing import Any

from underwriter.agents.schemas import CompletenessLLMResult, GraphDeps, TpdLLMResult
from underwriter.bop.application import operations_narrative, third_party_text
from underwriter.llm.gemini import GeminiCompletionError
from underwriter.rules.scan import find_restriction_hits, has_compliance_disclaimer
from underwriter.state import UnderwritingState, make_agent_step, utc_now_iso

_COMPLETENESS_PROMPT = """\
Read the {business_type} application below and answer ONE factual question.

QUESTION: In its free-text operations narrative (e.g. DESCRIPTION OF OPERATIONS
or a 'Compliance Confirmation' statement), does the applicant proactively
disclaim engaging in activities that are specifically RESTRICTED for THIS kind
of business?

CRITICAL — what does NOT count:
  - The standard general-information questionnaire (items labeled G1-G16).
  - Generic boilerplate ('we comply with all laws/regulations').
  - Descriptions of what the business DOES.

Answer YES only if the operations narrative volunteers a disclaimer of a
BUSINESS-TYPE-SPECIFIC restricted activity (naming the activity).

=== APPLICATION NARRATIVE ===
{narrative}
"""

_TPD_PROMPT = """\
You are searching third-party data for a missing underwriting fact.

Business type: {business_type}
Missing information: {looking_for}

=== THIRD-PARTY DATA ===
{tpd_text}

=== BUSINESS-SPECIFIC RESTRICTIONS ===
{restrictions}

Classify the third-party finding as EXACTLY ONE of:
  REVEALS_VIOLATION  — Third-party data explicitly shows the prohibited /
                       restricted activity.
  CONFIRMS_CLEAN     — Third-party data SPECIFICALLY addresses the missing
                       exclusion and affirmatively establishes the business
                       does NOT engage in it. Generic praise does NOT count.
  STILL_AMBIGUOUS    — Third-party data does not speak to the missing
                       exclusion at all. Default here when the data is silent.
"""


def _disclaimer_via_llm(deps: GraphDeps, business_type: str, narrative: str) -> dict[str, Any]:
    model = deps.settings.gemini_flash_model
    prompt = _COMPLETENESS_PROMPT.format(business_type=business_type, narrative=narrative[:9000])
    try:
        payload = deps.complete_json(prompt, CompletenessLLMResult, model)
        parsed = CompletenessLLMResult.model_validate(payload)
        return {
            "has_disclaimer": bool(parsed.has_compliance_disclaimer),
            "quote": parsed.quote,
            "model": model,
        }
    except (GeminiCompletionError, RuntimeError, ValueError) as exc:
        return {"has_disclaimer": False, "quote": "", "model": model, "error": str(exc)}


def _tpd_via_llm(
    deps: GraphDeps,
    business_type: str,
    looking_for: str,
    tpd_text: str,
    restrictions: list[str],
) -> dict[str, Any]:
    model = deps.settings.gemini_pro_model
    prompt = _TPD_PROMPT.format(
        business_type=business_type,
        looking_for=looking_for,
        tpd_text=tpd_text or "(none)",
        restrictions="\n".join(f"- {item}" for item in restrictions[:12]) or "(none)",
    )
    try:
        payload = deps.complete_json(prompt, TpdLLMResult, model)
        parsed = TpdLLMResult.model_validate(payload)
        finding = parsed.tpd_finding
        if finding not in {"REVEALS_VIOLATION", "CONFIRMS_CLEAN", "STILL_AMBIGUOUS"}:
            finding = "STILL_AMBIGUOUS"
        return {"tpd_finding": finding, "reason": parsed.reason, "model": model}
    except (GeminiCompletionError, RuntimeError, ValueError):
        return {
            "tpd_finding": "STILL_AMBIGUOUS",
            "reason": "Third-party LLM parse failed; defaulting to STILL_AMBIGUOUS",
            "model": model,
        }


def completeness_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    started = time.perf_counter()
    fields = state.get("extracted_fields") or {}
    enrichment = state.get("enrichment_data") or {}
    business_type = str(state.get("business_type") or fields.get("uw_business_type") or "Unknown")
    narrative = operations_narrative(fields)
    restrictions = deps.guidelines.restriction_rules(business_type)
    model: str | None = None
    citations: list[str] = []
    facts: list[str] = []

    has_disclaimer = has_compliance_disclaimer(narrative)
    quote = ""
    if not has_disclaimer and deps.llm is not None:
        llm = _disclaimer_via_llm(deps, business_type, narrative)
        has_disclaimer = bool(llm.get("has_disclaimer"))
        quote = str(llm.get("quote") or "")
        model = llm.get("model")

    tpd_finding = None
    reason = ""
    if has_disclaimer:
        completeness = "COMPLETE"
        reason = quote or "Operations narrative includes an affirmative compliance disclaimer."
    else:
        reviews = enrichment.get("Google Reviews") or []
        review_text = "\n".join(str(item) for item in reviews)
        hits = find_restriction_hits(review_text, restrictions)
        if hits:
            completeness = "MISSING_RECOVERABLE"
            tpd_finding = "REVEALS_VIOLATION"
            reason = f"Third-party data reveals restriction: {hits[0]['rule']}"
            citations.append(f"Third-party evidence — {hits[0]['rule']}")
            facts.append(hits[0]["phrase"])
        elif deps.llm is not None:
            llm = _tpd_via_llm(
                deps,
                business_type,
                "business-specific restricted activity not addressed in the application",
                third_party_text(enrichment),
                restrictions,
            )
            tpd_finding = llm["tpd_finding"]
            reason = llm["reason"]
            model = llm.get("model") or model
            if tpd_finding == "REVEALS_VIOLATION":
                completeness = "MISSING_RECOVERABLE"
            elif tpd_finding == "CONFIRMS_CLEAN":
                completeness = "COMPLETE"
            else:
                completeness = "MISSING_IRRECOVERABLE"
                reason = reason or (
                    "Application has no compliance disclaimer and third-party data is silent."
                )
        else:
            completeness = "MISSING_IRRECOVERABLE"
            tpd_finding = "STILL_AMBIGUOUS"
            reason = (
                "Application contains no affirmative compliance disclaimer for "
                "its business-specific exclusions, and third-party data does not "
                "speak to those exclusions."
            )

    elapsed = int((time.perf_counter() - started) * 1000)
    result = {
        "status": completeness,
        "has_compliance_disclaimer": has_disclaimer,
        "tpd_finding": tpd_finding,
        "reason": reason,
        "quote": quote,
    }
    update: dict = {
        "completeness_status": completeness,
        "completeness_result": result,
        "tpd_finding": tpd_finding,
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "completeness",
                {"business_type": business_type, "narrative_chars": len(narrative)},
                result,
                model=model,
                latency_ms=elapsed,
            )
        ],
    }
    if completeness == "MISSING_IRRECOVERABLE":
        update["hitl_required"] = True
        update["hitl_reason"] = reason
        citations.append("Completeness — missing irrecoverable business-specific exclusion")
    if citations:
        update["guideline_citations"] = citations
    if facts:
        update["decisive_facts"] = facts
    if reason:
        update["rationale"] = reason
    return update
