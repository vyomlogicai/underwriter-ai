"""Appetite agent — deterministic rules first; Gemini Pro only if UNCLEAR."""

from __future__ import annotations

import time
from typing import Any

from underwriter.agents.schemas import AppetiteLLMResult, GraphDeps
from underwriter.bop.application import application_text, logistic_cap, operations_narrative
from underwriter.llm.gemini import GeminiCompletionError
from underwriter.rules.scan import find_restriction_hits
from underwriter.state import UnderwritingState, make_agent_step, utc_now_iso

_APPETITE_PROMPT = """\
You are an experienced commercial-insurance underwriter evaluating a Business
Owner Policy application for the business type: {business_type}.

=== APPLICATION ===
{app_text}

=== UNDERWRITING GUIDELINES ===
{guidelines}

Classify the application into EXACTLY ONE of three categories:
  IN_APPETITE       — The business's core operations fall within appetite and
                      nothing in the application evidences a violation of a
                      business-specific exclusion. This is the DEFAULT for a
                      normal, compliant-looking application.
  OUT_OF_APPETITE   — The application evidences that the business violates at
                      least one specific guideline (the prohibited activity is
                      described or clearly implied).
  UNCLEAR           — Reserve this ONLY when a SPECIFIC, DECISIVE
                      business-specific exclusion cannot be determined because
                      the relevant fact is genuinely absent.

Do NOT return UNCLEAR for incidental gaps, missing documentation, unstated
routine safety programs, or generic questionnaire items. When the core
business is clearly in appetite and no decisive exclusion is in question,
return IN_APPETITE.
"""


def _guidelines_blob(deps: GraphDeps, business_type: str) -> tuple[str, list[dict[str, str]]]:
    chunks = deps.guidelines.retrieval_chunks(business_type)
    text = "\n\n---\n\n".join(chunk["text"] for chunk in chunks)[:6000]
    return text or "(no guidelines loaded)", chunks


def _llm_appetite(deps: GraphDeps, state: UnderwritingState) -> dict[str, Any]:
    fields = state.get("extracted_fields") or {}
    business_type = state.get("business_type") or fields.get("uw_business_type") or "Unknown"
    guidelines, chunks = _guidelines_blob(deps, str(business_type))
    prompt = _APPETITE_PROMPT.format(
        business_type=business_type,
        app_text=application_text(fields, limit=9000),
        guidelines=guidelines,
    )
    model = deps.settings.gemini_pro_model
    try:
        payload = deps.complete_json(prompt, AppetiteLLMResult, model)
        parsed = AppetiteLLMResult.model_validate(payload)
    except (GeminiCompletionError, RuntimeError, ValueError) as exc:
        return {
            "appetite_status": "UNCLEAR",
            "reason": f"Appetite LLM failed; defaulting to UNCLEAR ({exc})",
            "model": model,
            "chunks": chunks,
            "error": str(exc),
        }
    status = parsed.appetite
    if status not in {"IN_APPETITE", "OUT_OF_APPETITE", "UNCLEAR"}:
        status = "UNCLEAR"
    return {
        "appetite_status": status,
        "reason": parsed.reason,
        "citation": parsed.citation,
        "model": model,
        "chunks": chunks,
    }


def appetite_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    started = time.perf_counter()
    fields = dict(state.get("extracted_fields") or {})
    enrichment = dict(state.get("enrichment_data") or {})
    business_type = str(state.get("business_type") or fields.get("uw_business_type") or "")
    cap = logistic_cap(fields, enrichment)

    rules_result = deps.rules.evaluate(fields, enrichment, business_type=business_type)
    citations: list[str] = []
    facts: list[str] = []
    model: str | None = None
    retrieval = list(state.get("retrieval_context") or [])
    reason = ""
    source = "rules"
    errors: list[dict] = []

    if rules_result.outcome == "REJECT":
        status = "OUT_OF_APPETITE"
        reason = "; ".join(item.detail for item in rules_result.fired if item.action == "REJECT")
        citations.extend(rules_result.citations)
        facts.extend(
            f"{item.id}: {item.detail}" for item in rules_result.fired if item.action == "REJECT"
        )
    else:
        restrictions = deps.guidelines.restriction_rules(business_type)
        hits = find_restriction_hits(operations_narrative(fields), restrictions)
        if hits:
            status = "OUT_OF_APPETITE"
            source = "rules"
            reason = f"Operations evidence restriction: {hits[0]['rule']}"
            citations.append(f"Guidebook restriction — {business_type}: {hits[0]['rule']}")
            facts.append(hits[0]["phrase"])
        elif rules_result.outcome == "REFER":
            # Missing required field — still continue to completeness, but mark unclear.
            status = "UNCLEAR"
            reason = "; ".join(item.detail for item in rules_result.fired)
            citations.extend(rules_result.citations)
        elif rules_result.outcome == "UNCLEAR":
            llm = _llm_appetite(deps, state)
            status = llm["appetite_status"]
            reason = llm["reason"]
            model = llm.get("model")
            source = "agent"
            if llm.get("citation"):
                citations.append(str(llm["citation"]))
            retrieval = llm.get("chunks") or []
            if llm.get("error"):
                errors.append({"agent": "appetite", "error": llm["error"]})
        else:
            status = "IN_APPETITE"
            reason = "Deterministic rules passed; no evidenced business-specific violation."
            citations.append(f"BOP guidebook — in appetite for {business_type or 'BOP'}")

    elapsed = int((time.perf_counter() - started) * 1000)
    result = {
        "status": status,
        "reason": reason,
        "rules": rules_result.as_dict(),
        "logistic_cap": cap,
        "source": source,
    }
    update: dict = {
        "appetite_status": status,
        "appetite_result": result,
        "logistic_cap": cap,
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "appetite",
                {"business_type": business_type, "rules_outcome": rules_result.outcome},
                result,
                model=model,
                latency_ms=elapsed,
            )
        ],
    }
    if citations:
        update["guideline_citations"] = citations
    if facts:
        update["decisive_facts"] = facts
    if retrieval:
        update["retrieval_context"] = retrieval
    if errors:
        update["errors"] = errors
    if reason and not state.get("rationale"):
        update["rationale"] = reason
    return update
