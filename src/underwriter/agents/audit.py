"""Audit agent — no LLM; hash outputs and write the local JSON ledger."""

from __future__ import annotations

from underwriter.agents.schemas import GraphDeps
from underwriter.audit.ledger import build_audit_record, write_ledger
from underwriter.state import UnderwritingState, make_agent_step, utc_now_iso


def audit_node(state: UnderwritingState, deps: GraphDeps) -> dict:
    decision = state.get("decision")
    hitl = bool(state.get("hitl_required") and decision == "REFER_TO_HUMAN")
    status = "awaiting_human" if hitl else "completed"
    merged = dict(state)
    merged["status"] = status
    record = build_audit_record(merged)  # type: ignore[arg-type]
    path = write_ledger(record, settings=deps.settings)
    record = {**record, "ledger_path": str(path)}
    return {
        "audit_record": record,
        "status": status,
        "updated_at": utc_now_iso(),
        "agent_steps": [
            make_agent_step(
                "audit",
                {"decision": decision, "steps": len(state.get("agent_steps") or [])},
                {
                    "ledger_path": str(path),
                    "output_hashes": [item["output_hash"] for item in record["timeline"]],
                    "final_decision": decision,
                    "decision_source": record.get("decision_source"),
                },
            )
        ],
    }
