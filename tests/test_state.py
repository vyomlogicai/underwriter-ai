from underwriter.state import new_underwriting_state


def test_new_state_has_required_identity_and_empty_pipeline() -> None:
    state = new_underwriting_state(tenant_id="tenant_pilot")

    assert state["tenant_id"] == "tenant_pilot"
    assert state["submission_id"]
    assert state["thread_id"] == state["submission_id"]
    assert state["line_of_business"] == "BOP"
    assert state["source_channel"] == "api"
    assert state["status"] == "received"
    assert state["documents"] == []
    assert state["extracted_fields"] == {}
    assert state["decision"] is None
    assert state["agent_steps"] == []
    assert state["hitl_required"] is False


def test_new_state_accepts_explicit_submission_id() -> None:
    state = new_underwriting_state(
        tenant_id="t1",
        submission_id="sub_demo_001",
        line_of_business="BOP",
    )
    assert state["submission_id"] == "sub_demo_001"
    assert state["thread_id"] == "sub_demo_001"
