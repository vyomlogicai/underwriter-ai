from pathlib import Path

from underwriter.config import Settings
from underwriter.graph.builder import build_deps, build_graph, run_graph
from underwriter.rules.scan import find_restriction_hits, has_compliance_disclaimer


def _settings(tmp_path: Path) -> Settings:
    repo = Path(__file__).resolve().parents[1]
    return Settings(
        gcp_project="",
        appetite_rules_dir=str(repo / "appetite_rules"),
        ledger_dir=str(tmp_path / "ledger"),
        bop_data_dir=str(repo / "datasets" / "bop"),
    )


def _run(tmp_path: Path, raw: dict) -> dict:
    deps = build_deps(settings=_settings(tmp_path), llm=None)
    graph = build_graph(deps)
    return run_graph(graph, tenant_id="t1", raw_application=raw, submission_id="sub_graph_1")


def test_accept_path_with_disclaimer_and_clean_risk(tmp_path: Path) -> None:
    raw = {
        "app": {
            "BUSINESS TYPE": "Accounting & Financial Services",
            "FIELDS": {
                "NAME": "AccuBook",
                "SIC": "8721",
                "NATURE OF BUSINESS": "Service",
                "DESCRIPTION OF OPERATIONS": (
                    "Tax prep for local clients.\n\nCompliance Confirmation: The business "
                    "does not provide financial planning, investment advice, or wealth "
                    "management services."
                ),
                "EFFECTIVE DATE": "2024-01-01",
                "Year Built": "2015",
                "Square Feet": "1000",
                "Building limit": "500000",
                "Distance to hydrant": "300",
                "ANNUAL SALES": "250000",
                "NO. OF EMPLOYEES": "5",
                "G7: Any Workers Compensation carried?": "Yes – active policy",
                "G2: Are athletic teams sponsored?": "No – we do not sponsor teams",
            },
            "THIRD PARTY": {
                "CLAIMS_HISTORY": {"num_claims": 0, "total_losses": 0},
                "GOOGLE_REVIEWS": {"reviews": ["Great bookkeeping."]},
            },
        }
    }
    state = _run(tmp_path, raw)
    assert state["decision"] == "ACCEPT"
    assert state["appetite_status"] == "IN_APPETITE"
    assert state["completeness_status"] == "COMPLETE"
    names = [step["agent_name"] for step in state["agent_steps"]]
    assert names[:5] == ["intake", "classifier", "extractor", "enrichment", "appetite"]
    assert "audit" in names
    assert state["audit_record"]["timeline"]
    assert state["broker_id"]
    assert state["effective_date"] == "2024-01-01"


def test_guideline_violation_rejects(tmp_path: Path) -> None:
    raw = {
        "app": {
            "BUSINESS TYPE": "Accounting & Financial Services",
            "FIELDS": {
                "SIC": "8721",
                "DESCRIPTION OF OPERATIONS": (
                    "Our company offers comprehensive financial planning and investment "
                    "advice services, helping clients achieve their financial goals "
                    "through personalized wealth management strategies."
                ),
                "Year Built": "2015",
                "Square Feet": "1000",
                "Building limit": "500000",
                "Distance to hydrant": "300",
                "ANNUAL SALES": "250000",
                "NO. OF EMPLOYEES": "5",
                "G7: Any Workers Compensation carried?": "Yes – active policy",
            },
            "THIRD PARTY": {
                "CLAIMS_HISTORY": {"num_claims": 0, "total_losses": 0},
                "GOOGLE_REVIEWS": {"reviews": []},
            },
        }
    }
    state = _run(tmp_path, raw)
    assert state["decision"] == "REJECT"
    assert state["appetite_status"] == "OUT_OF_APPETITE"
    assert state["guideline_citations"]


def test_missing_disclaimer_and_silent_tpd_refers(tmp_path: Path) -> None:
    raw = {
        "app": {
            "BUSINESS TYPE": "Accounting & Financial Services",
            "FIELDS": {
                "SIC": "8721",
                "DESCRIPTION OF OPERATIONS": (
                    "We provide tax preparation and bookkeeping for local small businesses."
                ),
                "Year Built": "2015",
                "Square Feet": "1000",
                "Building limit": "500000",
                "Distance to hydrant": "300",
                "ANNUAL SALES": "250000",
                "NO. OF EMPLOYEES": "5",
                "G7: Any Workers Compensation carried?": "Yes – active policy",
            },
            "THIRD PARTY": {
                "CLAIMS_HISTORY": {"num_claims": 0, "total_losses": 0},
                "GOOGLE_REVIEWS": {"reviews": ["Friendly staff and timely returns."]},
            },
        }
    }
    state = _run(tmp_path, raw)
    assert state["decision"] == "REFER_TO_HUMAN"
    assert state["completeness_status"] == "MISSING_IRRECOVERABLE"
    assert state["hitl_required"] is True
    assert state["status"] == "awaiting_human"


def test_tpd_recoverable_violation_rejects(tmp_path: Path) -> None:
    raw = {
        "app": {
            "BUSINESS TYPE": "Accounting & Financial Services",
            "FIELDS": {
                "SIC": "8721",
                "DESCRIPTION OF OPERATIONS": (
                    "We provide tax preparation and bookkeeping for local small businesses."
                ),
                "Year Built": "2015",
                "Square Feet": "1000",
                "Building limit": "500000",
                "Distance to hydrant": "300",
                "ANNUAL SALES": "250000",
                "NO. OF EMPLOYEES": "5",
                "G7: Any Workers Compensation carried?": "Yes – active policy",
            },
            "THIRD PARTY": {
                "CLAIMS_HISTORY": {"num_claims": 0, "total_losses": 0},
                "GOOGLE_REVIEWS": {
                    "reviews": [
                        "They gave me great insights into financial planning "
                        "and investment strategies."
                    ]
                },
            },
        }
    }
    state = _run(tmp_path, raw)
    assert state["decision"] == "REJECT"
    assert state["tpd_finding"] == "REVEALS_VIOLATION"


def test_disclaimer_helper_and_scan_respects_negation() -> None:
    assert has_compliance_disclaimer("Compliance Confirmation: we do not offer drones")
    assert not has_compliance_disclaimer("We bake bread daily.")
    hits = find_restriction_hits(
        "Our company offers comprehensive financial planning and investment advice.",
        ["Do not provide financial planning, investment advice, or wealth management services."],
    )
    assert hits
    cleared = find_restriction_hits(
        "Compliance Confirmation: The business does not provide financial planning, "
        "investment advice, or wealth management services.",
        ["Do not provide financial planning, investment advice, or wealth management services."],
    )
    assert cleared == []
    both = find_restriction_hits(
        "Compliance Confirmation: The business does not provide financial planning.\n"
        "Our company offers comprehensive financial planning and investment advice services.",
        ["Do not provide financial planning, investment advice, or wealth management services."],
    )
    assert both
