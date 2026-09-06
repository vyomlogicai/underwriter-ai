"""Enrichment stub — pass through BOP simulated third-party data."""

from __future__ import annotations

from underwriter.agents.schemas import GraphDeps
from underwriter.state import UnderwritingState, make_agent_step, utc_now_iso


def enrichment_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    _ = deps
    data = dict(state.get("enrichment_data") or {})
    reviews = data.get("Google Reviews") or []
    return {
        "enrichment_data": data,
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "enrichment",
                {"simulated": True},
                {
                    "provider": "bop_simulated",
                    "claims": data.get("Number of Claims"),
                    "google_rating": data.get("Google Rating"),
                    "review_count": len(reviews) if isinstance(reviews, list) else 0,
                },
            )
        ],
    }
