"""Scripted Gemini double for UNCLEAR / critic paths."""

from pathlib import Path

from underwriter.agents.decision import reflect_node
from underwriter.config import Settings
from underwriter.graph.builder import build_deps
from underwriter.state import new_underwriting_state

REPO = Path(__file__).resolve().parents[1]


class _Scripted:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls: list[dict] = []

    def complete_json(self, prompt: str, schema, model: str | None = None) -> dict:  # noqa: ANN001
        self.calls.append({"prompt": prompt, "model": model, "schema": schema})
        return dict(self.payload)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        gcp_project="demo",
        appetite_rules_dir=str(REPO / "appetite_rules"),
        ledger_dir=str(tmp_path / "ledger"),
        bop_data_dir=str(REPO / "datasets" / "bop"),
        auto_accept_threshold=0.90,
    )


def test_critic_escalates_only_with_named_exclusion(tmp_path: Path) -> None:
    llm = _Scripted(
        {
            "decision": "REFER_TO_HUMAN",
            "specific_missing_exclusion": "drone use for photography",
            "reason": "Cannot tell if drones are used",
            "confidence": 0.4,
        }
    )
    deps = build_deps(settings=_settings(tmp_path), llm=llm)
    state = new_underwriting_state(tenant_id="t1", submission_id="sub_c1")
    state["tentative_decision"] = "ACCEPT"
    state["decision_source"] = "agent"
    state["rationale"] = "looks fine"
    state["confidence_score"] = 0.95
    state["business_type"] = "Photography Studios and Supplies"
    out = reflect_node(state, deps)
    assert out["decision"] == "REFER_TO_HUMAN"
    assert out["decision_source"] == "critic"
    assert llm.calls


def test_critic_ignores_bare_refer(tmp_path: Path) -> None:
    llm = _Scripted(
        {
            "decision": "REFER_TO_HUMAN",
            "specific_missing_exclusion": "",
            "reason": "just a feeling",
            "confidence": 0.95,
        }
    )
    deps = build_deps(settings=_settings(tmp_path), llm=llm)
    state = new_underwriting_state(tenant_id="t1")
    state["tentative_decision"] = "ACCEPT"
    state["rationale"] = "ok"
    state["confidence_score"] = 0.95
    out = reflect_node(state, deps)
    assert out["decision"] == "ACCEPT"
