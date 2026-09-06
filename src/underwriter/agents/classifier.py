"""Document classifier stub (Phase 3 fills this in)."""

from __future__ import annotations

from underwriter.agents.schemas import GraphDeps
from underwriter.state import UnderwritingState, make_agent_step, utc_now_iso


def classifier_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    _ = deps
    documents = list(state.get("documents") or [])
    skipped = len(documents) == 0
    return {
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "classifier",
                {"document_count": len(documents)},
                {
                    "skipped": skipped,
                    "reason": (
                        "no documents"
                        if skipped
                        else "stub — classification deferred to Phase 3"
                    ),
                    "documents": documents,
                },
            )
        ],
    }
