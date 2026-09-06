"""Local JSON decision ledger (Phase 1 stand-in for Firestore)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from underwriter.config import Settings, get_settings
from underwriter.state import UnderwritingState, utc_now_iso


def hash_payload(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()


def build_audit_record(state: UnderwritingState) -> dict[str, Any]:
    timeline = []
    models: list[str] = []
    for step in state.get("agent_steps") or []:
        timeline.append(
            {
                "agent": step.get("agent_name"),
                "timestamp": step.get("timestamp"),
                "output_hash": hash_payload(step.get("output") or {}),
                "model": step.get("model"),
                "latency_ms": step.get("latency_ms", 0),
            }
        )
        model = step.get("model")
        if model and model not in models:
            models.append(model)
    decision_source = state.get("decision_source") or "agent"
    return {
        "submission_id": state.get("submission_id"),
        "thread_id": state.get("thread_id"),
        "tenant_id": state.get("tenant_id"),
        "final_decision": state.get("decision"),
        "decision_source": decision_source,
        "timeline": timeline,
        "guideline_citations": list(state.get("guideline_citations") or []),
        "decisive_facts": list(state.get("decisive_facts") or []),
        "models_used": models,
        "human_override": {
            "decision": state.get("human_decision"),
            "notes": state.get("human_notes"),
            "reviewer_id": state.get("human_reviewer_id"),
        }
        if state.get("human_decision")
        else None,
        "created_at": utc_now_iso(),
        "rationale": state.get("rationale"),
        "confidence_score": state.get("confidence_score"),
    }


def write_ledger(
    record: dict[str, Any],
    directory: Path | None = None,
    settings: Settings | None = None,
) -> Path:
    settings = settings or get_settings()
    root = directory or settings.ledger_path
    root.mkdir(parents=True, exist_ok=True)
    submission_id = str(record.get("submission_id") or "unknown")
    path = root / f"{submission_id}.json"
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return path
