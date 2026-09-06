"""Intake agent — normalize broker / LOB / effective date from JSON."""

from __future__ import annotations

import time

from underwriter.agents.schemas import GraphDeps
from underwriter.bop.application import business_type_from_app, flat_application_view
from underwriter.state import UnderwritingState, make_agent_step, utc_now_iso


def intake_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    _ = deps
    started = time.perf_counter()
    raw = state.get("raw_application") or {}
    existing = dict(state.get("extracted_fields") or {})
    enrichment = dict(state.get("enrichment_data") or {})

    if raw:
        flat_app, flat_tp = flat_application_view(raw)
        extracted = {**flat_app, **existing}
        if not enrichment:
            enrichment = {
                "Number of Claims": flat_tp.get("Number of Claims", 0),
                "Total Losses": flat_tp.get("Total Losses", 0),
                "Google Rating": flat_tp.get("Google Rating"),
                "Google Reviews": list(flat_tp.get("Google Reviews") or []),
                "raw": flat_tp.get("raw") or {},
            }
        business_type = str(extracted.get("uw_business_type") or business_type_from_app(raw))
    else:
        extracted = existing
        business_type = str(extracted.get("uw_business_type") or state.get("business_type") or "")

    broker = (
        state.get("broker_id")
        or extracted.get("CONTACT FOR INSPECTION")
        or extracted.get("NAME")
    )
    if broker is not None:
        broker = str(broker)[:200]
    effective = state.get("effective_date") or extracted.get("EFFECTIVE DATE")
    if effective is not None:
        effective = str(effective)

    elapsed = int((time.perf_counter() - started) * 1000)
    return {
        "extracted_fields": extracted,
        "enrichment_data": enrichment,
        "business_type": business_type,
        "broker_id": broker,
        "effective_date": effective,
        "line_of_business": state.get("line_of_business") or "BOP",
        "status": "processing",
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "intake",
                {"has_raw_application": bool(raw), "field_count": len(extracted)},
                {
                    "broker_id": broker,
                    "effective_date": effective,
                    "business_type": business_type,
                    "line_of_business": state.get("line_of_business") or "BOP",
                },
                latency_ms=elapsed,
            )
        ],
    }
