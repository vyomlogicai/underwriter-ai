"""BOP application sanitization, flattening, and logistic risk screen.

Adapted from the published agentic-bop-underwriting eval helpers so our
pipeline sees the same underwriter-facing surface (no ground-truth leakage).
"""

from __future__ import annotations

import copy
import datetime as dt
import re
from typing import Any

# Keys we strip at the top of the raw JSON file.
_LEAKAGE_TOP_KEYS = {
    "ground_truth",
    "chosen_reason",
    "scenario",
    "validation",
    "mode",
    "business_type",
}
# Keys we strip from app["app"] (the inner application dict).
_LEAKAGE_APP_KEYS = {
    "ground_truth",
    "chosen_reason",
    "scenario",
    "decision",
    "_checks",
    "meta",
    "business_type",
}
# Keys we strip from app["app"]["THIRD PARTY"]["GOOGLE_REVIEWS"].
_LEAKAGE_TPD_REVIEW_KEYS = {
    "tpd_violation_seeded",
    "tpd_violation_reason",
}

_SIC_BASE_RATES = {
    "20": 0.40,
    "50": 0.40,
    "52": 0.35,
    "53": 0.35,
    "54": 0.35,
    "55": 0.35,
    "56": 0.35,
    "57": 0.35,
    "58": 0.70,
    "59": 0.35,
    "72": 0.55,
    "73": 0.55,
    "75": 0.55,
    "76": 0.55,
    "80": 0.50,
    "81": 0.50,
    "82": 0.50,
    "87": 0.50,
    "40": 0.45,
    "41": 0.45,
    "42": 0.45,
    "48": 0.45,
}

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "Year Built": ("Year Built", "YEAR BUILT"),
    "Square Feet": ("Square Feet", "SQUARE FOOTAGE"),
    "Building limit": ("Building limit", "BUILDING LIMIT"),
    "ANNUAL SALES": ("ANNUAL SALES", "Annual Sales", "annual_revenue"),
    "Distance to hydrant": ("Distance to hydrant", "DISTANCE TO HYDRANT"),
    "NATURE OF BUSINESS": ("NATURE OF BUSINESS",),
    "SIC": ("SIC",),
    "NO. OF EMPLOYEES": ("NO. OF EMPLOYEES", "NUMBER OF EMPLOYEES", "Employees"),
}


def sanitize_app_for_eval(raw: dict) -> dict:
    """Return a deep-copied record with all ground-truth signals removed."""
    raw = copy.deepcopy(raw)
    inner = raw.get("app", raw)
    for key in list(raw.keys()):
        if key in _LEAKAGE_TOP_KEYS:
            raw.pop(key, None)
    if isinstance(inner, dict):
        for key in list(inner.keys()):
            if key in _LEAKAGE_APP_KEYS:
                inner.pop(key, None)
        third_party = inner.get("THIRD PARTY", {})
        if isinstance(third_party, dict):
            reviews = third_party.get("GOOGLE_REVIEWS", {})
            if isinstance(reviews, dict):
                for key in list(reviews.keys()):
                    if key in _LEAKAGE_TPD_REVIEW_KEYS:
                        reviews.pop(key, None)
    return raw


def extract_ground_truth(raw: dict) -> dict[str, Any]:
    """Read labels from the unsanitized record (eval harness only)."""
    inner = raw.get("app") if isinstance(raw.get("app"), dict) else {}
    gt = raw.get("ground_truth") or inner.get("ground_truth") or {}
    return {
        "decision": gt.get("decision") or inner.get("decision") or "",
        "reason": gt.get("reason") or "",
        "scenario": raw.get("scenario") or inner.get("scenario") or "",
        "business_type": raw.get("business_type")
        or inner.get("business_type")
        or inner.get("BUSINESS TYPE")
        or "",
    }


def business_type_from_app(sanitized: dict) -> str:
    inner = sanitized.get("app", sanitized)
    if not isinstance(inner, dict):
        return ""
    fields = inner.get("FIELDS") or {}
    return str(
        inner.get("BUSINESS TYPE")
        or fields.get("NATURE OF BUSINESS")
        or sanitized.get("BUSINESS TYPE")
        or ""
    ).strip()


def flat_application_view(sanitized: dict) -> tuple[dict, dict]:
    """Convert a sanitized record into (flat_application, flat_third_party)."""
    inner = sanitized.get("app", sanitized)
    if not isinstance(inner, dict):
        inner = {}
    fields = dict(inner.get("FIELDS") or {})
    third_party = inner.get("THIRD PARTY") or {}

    flat_app: dict = dict(fields)
    for canonical, opts in _FIELD_ALIASES.items():
        for key in opts:
            if key in fields and fields[key] not in (None, ""):
                flat_app[canonical] = fields[key]
                break
    flat_app["uw_business_type"] = business_type_from_app(sanitized)
    if inner.get("NAME"):
        flat_app.setdefault("NAME", inner.get("NAME"))

    flat_tp = {
        "Number of Claims": (third_party.get("CLAIMS_HISTORY") or {}).get("num_claims", 0),
        "Total Losses": (third_party.get("CLAIMS_HISTORY") or {}).get("total_losses", 0),
        "Google Rating": third_party.get("GOOGLE_RATING"),
        "Google Reviews": (third_party.get("GOOGLE_REVIEWS") or {}).get("reviews", []),
        "raw": third_party,
    }
    return flat_app, flat_tp


def parse_number(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    match = re.search(r"-?\d[\d,]*\.?\d*", str(value))
    if not match:
        return default
    try:
        return float(match.group().replace(",", ""))
    except ValueError:
        return default


def logistic_cap(application: dict, third_party: dict) -> float:
    """Paper Appendix A logistic risk score (single 1.75 cutoff)."""
    sic = str(application.get("SIC", "")) or "9999"
    sic = re.sub(r"\D", "", sic) or "9999"
    sic = (sic + "0000")[:4]
    base = _SIC_BASE_RATES.get(sic[:2], 0.50)

    year_built = int(parse_number(application.get("Year Built"), 2000) or 2000)
    year_built = max(year_built, 1850)
    sq_ft = max(parse_number(application.get("Square Feet"), 3000.0) or 3000.0, 100.0)
    building = max(
        parse_number(application.get("Building limit"), 500_000.0) or 500_000.0, 0.0
    )
    hydrant = max(
        parse_number(application.get("Distance to hydrant"), 500.0) or 500.0, 0.0
    )
    sales = max(parse_number(application.get("ANNUAL SALES"), 300_000.0) or 300_000.0, 1_000.0)
    claims = max(int(parse_number(third_party.get("Number of Claims"), 0) or 0), 0)

    age = min(dt.datetime.now().year - year_built, 80)
    age_factor = 0.75 + 0.0075 * age
    sq_ft_factor = (sq_ft / 2000) ** 0.15
    limit_factor = min(1 + 0.002 * max(0, building / 1000 - 250), 3.0)
    hydrant_factor = min(1 + 0.00003 * hydrant, 1.30)
    loss_factor = min(1.0 * (1.25**claims), 3.0)
    sales_factor = (sales / 100_000) ** 0.10
    total = (
        age_factor
        * sq_ft_factor
        * limit_factor
        * hydrant_factor
        * loss_factor
        * sales_factor
        * base
    )
    return float(round(max(min(total, 2.5), 0.5), 3))


def logistic_decision(
    application: dict,
    third_party: dict,
    threshold: float = 1.75,
) -> tuple[str, float]:
    cap = logistic_cap(application, third_party)
    return ("ACCEPT" if cap < threshold else "REJECT"), cap


def application_text(application: dict, limit: int = 14000) -> str:
    lines: list[str] = []
    for key, value in application.items():
        if value in (None, ""):
            continue
        text = str(value)
        if len(text) > 800:
            text = text[:800] + "..."
        lines.append(f"{key}: {text}")
    blob = "\n".join(lines)
    if len(blob) > limit:
        blob = blob[:limit] + "\n...[truncated]"
    return blob


def third_party_text(third_party: dict) -> str:
    parts: list[str] = []
    if third_party.get("Number of Claims") is not None:
        parts.append(
            f"Claims: {third_party['Number of Claims']} in last 3 years, "
            f"total losses ${third_party.get('Total Losses', 0)}"
        )
    if third_party.get("Google Rating") is not None:
        parts.append(f"Google rating: {third_party['Google Rating']}")
    reviews = third_party.get("Google Reviews") or []
    if reviews:
        parts.append("Google reviews:")
        for index, review in enumerate(reviews, 1):
            if review:
                parts.append(f"  {index}. {review}")
    return "\n".join(parts)


def operations_narrative(application: dict) -> str:
    for key in ("DESCRIPTION OF OPERATIONS", "Description of Operations", "operations"):
        value = application.get(key)
        if value:
            return str(value)
    return ""
