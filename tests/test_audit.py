from pathlib import Path

from underwriter.audit.ledger import build_audit_record, hash_payload, write_ledger
from underwriter.state import make_agent_step, new_underwriting_state


def test_hash_is_stable() -> None:
    assert hash_payload({"a": 1, "b": 2}) == hash_payload({"b": 2, "a": 1})
    assert hash_payload({"a": 1}).startswith("sha256:")


def test_write_ledger(tmp_path: Path) -> None:
    state = new_underwriting_state(tenant_id="t1", submission_id="sub_ledger_1")
    state["decision"] = "ACCEPT"
    state["decision_source"] = "agent"
    state["rationale"] = "ok"
    state["guideline_citations"] = ["GQ-01"]
    state["agent_steps"] = [
        make_agent_step("intake", {}, {"ok": True}),
        make_agent_step("audit", {}, {"done": True}),
    ]
    record = build_audit_record(state)
    path = write_ledger(record, directory=tmp_path)
    assert path.exists()
    assert record["timeline"][0]["output_hash"].startswith("sha256:")
    assert record["final_decision"] == "ACCEPT"
    assert record["guideline_citations"] == ["GQ-01"]
