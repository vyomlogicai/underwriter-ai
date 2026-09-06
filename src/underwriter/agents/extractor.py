"""Extractor stub (Phase 3 fills this in). JSON submissions already have fields."""

from __future__ import annotations

from underwriter.agents.schemas import GraphDeps
from underwriter.state import UnderwritingState, make_agent_step, utc_now_iso


def extractor_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    _ = deps
    documents = list(state.get("documents") or [])
    fields = state.get("extracted_fields") or {}
    skipped = len(documents) == 0
    return {
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "extractor",
                {"document_count": len(documents), "existing_fields": len(fields)},
                {
                    "skipped": skipped,
                    "reason": "JSON path — fields already present"
                    if skipped
                    else "stub — Document AI extraction deferred to Phase 3",
                },
            )
        ],
    }
