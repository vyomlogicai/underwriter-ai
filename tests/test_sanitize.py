from underwriter.bop.application import (
    extract_ground_truth,
    flat_application_view,
    sanitize_app_for_eval,
)
from underwriter.eval.dataset import normalize_decision


def test_sanitize_strips_leakage_keys() -> None:
    raw = {
        "scenario": "accept",
        "business_type": "Bakery",
        "ground_truth": {"decision": "ACCEPT"},
        "app": {
            "BUSINESS TYPE": "Bakery",
            "FIELDS": {"NATURE OF BUSINESS": "Service", "DESCRIPTION OF OPERATIONS": "bakes bread"},
            "THIRD PARTY": {
                "GOOGLE_REVIEWS": {
                    "reviews": ["great"],
                    "tpd_violation_seeded": True,
                    "tpd_violation_reason": "secret",
                }
            },
            "ground_truth": {"decision": "ACCEPT"},
            "scenario": "accept",
            "decision": "accept",
            "_checks": {"compliance_attested": True},
            "business_type": "Bakery",
        },
    }
    sanitized = sanitize_app_for_eval(raw)
    assert "ground_truth" not in sanitized
    assert "scenario" not in sanitized
    inner = sanitized["app"]
    assert "ground_truth" not in inner
    assert "_checks" not in inner
    assert inner["BUSINESS TYPE"] == "Bakery"
    reviews = inner["THIRD PARTY"]["GOOGLE_REVIEWS"]
    assert "tpd_violation_seeded" not in reviews
    assert reviews["reviews"] == ["great"]


def test_flatten_keeps_business_type_and_tpd() -> None:
    sanitized = {
        "app": {
            "BUSINESS TYPE": "Accounting & Financial Services",
            "FIELDS": {
                "NATURE OF BUSINESS": "Service",
                "ANNUAL SALES": "$250000",
                "SIC": "8721",
            },
            "THIRD PARTY": {
                "CLAIMS_HISTORY": {"num_claims": 2, "total_losses": 5000},
                "GOOGLE_RATING": 4.5,
                "GOOGLE_REVIEWS": {"reviews": ["nice"]},
            },
        }
    }
    flat_app, flat_tp = flat_application_view(sanitized)
    assert flat_app["uw_business_type"] == "Accounting & Financial Services"
    assert flat_app["ANNUAL SALES"] == "$250000"
    assert flat_tp["Number of Claims"] == 2
    assert flat_tp["Google Reviews"] == ["nice"]


def test_extract_and_normalize_ground_truth() -> None:
    raw = {
        "scenario": "incomplete_irrecoverable",
        "business_type": "Bakery",
        "ground_truth": {"decision": "REFER_TO_HUMAN_REVIEW", "reason": "missing"},
        "app": {"ground_truth": {"decision": "REFER_TO_HUMAN_REVIEW"}},
    }
    gt = extract_ground_truth(raw)
    assert normalize_decision(gt["decision"]) == "REFER_TO_HUMAN"
