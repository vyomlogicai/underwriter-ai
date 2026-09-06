"""Deterministic JSON/YAML appetite rules engine.

Rules return REJECT, REFER, or UNCLEAR. If none fire, the outcome is PASS
(in-appetite from the rules layer). The appetite agent calls Gemini only on
UNCLEAR (architecture §7.4).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from pathlib import Path
from typing import Any, Literal

import yaml

from underwriter.bop.application import logistic_cap, parse_number

RuleAction = Literal["REJECT", "REFER", "UNCLEAR"]
RuleOutcome = Literal["PASS", "REJECT", "REFER", "UNCLEAR"]

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "annual_revenue": ("ANNUAL SALES", "Annual Sales", "annual_revenue"),
    "ANNUAL SALES": ("ANNUAL SALES", "Annual Sales", "annual_revenue"),
    "sprinkler_system": ("SPRINKLER PERCENTAGE", "sprinkler_system", "SPRINKLER"),
    "SPRINKLER PERCENTAGE": ("SPRINKLER PERCENTAGE", "sprinkler_system"),
    "NO. OF EMPLOYEES": ("NO. OF EMPLOYEES", "NUMBER OF EMPLOYEES", "Employees"),
}

_YES_RE = re.compile(r"^\s*yes\b", re.IGNORECASE)
_NO_RE = re.compile(r"^\s*no\b", re.IGNORECASE)


def resolve_field(fields: Mapping[str, Any], name: str | None) -> Any:
    if not name:
        return None
    if name in fields and fields[name] not in (None, ""):
        return fields[name]
    for alias in _FIELD_ALIASES.get(name, ()):
        if alias in fields and fields[alias] not in (None, ""):
            return fields[alias]
    lowered = name.lower()
    for key, value in fields.items():
        if str(key).lower() == lowered and value not in (None, ""):
            return value
    return None


def resolve_field_prefix(fields: Mapping[str, Any], prefix: str) -> Any:
    for key, value in fields.items():
        if str(key).startswith(prefix):
            return value
    return None


def parse_yes_no(value: Any) -> bool | None:
    if value is None:
        return None
    text = str(value).strip()
    if _YES_RE.match(text):
        return True
    if _NO_RE.match(text):
        return False
    return None


def _as_number(value: Any) -> float | None:
    return parse_number(value)


def _compare(left: Any, operator: str, right: Any) -> bool | None:
    op = (operator or "").strip()
    if op in {">", ">=", "<", "<="}:
        left_n = _as_number(left)
        right_n = _as_number(right)
        if left_n is None or right_n is None:
            return None
        if op == ">":
            return left_n > right_n
        if op == ">=":
            return left_n >= right_n
        if op == "<":
            return left_n < right_n
        return left_n <= right_n
    if op in {"==", "eq"}:
        if left is None and right is None:
            return True
        if left is None or right is None:
            return False
        return str(left).strip().lower() == str(right).strip().lower()
    if op in {"!=", "ne"}:
        if left is None and right is None:
            return False
        if left is None or right is None:
            return True
        return str(left).strip().lower() != str(right).strip().lower()
    if op == "in":
        haystack = right if isinstance(right, (list, tuple, set)) else [right]
        return str(left).strip().lower() in {str(item).strip().lower() for item in haystack}
    if op == "not_in":
        haystack = right if isinstance(right, (list, tuple, set)) else [right]
        return str(left).strip().lower() not in {str(item).strip().lower() for item in haystack}
    if op == "contains":
        if left is None:
            return False
        return str(right).lower() in str(left).lower()
    if op == "exists":
        return left not in (None, "")
    if op == "missing":
        return left in (None, "")
    if op == "regex":
        if left is None:
            return False
        return re.search(str(right), str(left), flags=re.IGNORECASE) is not None
    raise ValueError(f"Unsupported operator: {operator}")


@dataclass
class Rule:
    id: str
    action: RuleAction
    citation: str
    operator: str
    type: str = "exclusion"
    field: str | None = None
    field_prefix: str | None = None
    value: Any = None
    polarity: str | None = None
    business_types: list[str] = dc_field(default_factory=list)
    when: list[dict[str, Any]] = dc_field(default_factory=list)
    description: str | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Rule:
        action = str(raw.get("action") or "UNCLEAR").upper()
        if action not in {"REJECT", "REFER", "UNCLEAR"}:
            raise ValueError(f"Invalid rule action: {action}")
        when = raw.get("when") or []
        if isinstance(when, dict):
            when = [when]
        types = raw.get("business_types") or []
        if isinstance(types, str):
            types = [types]
        return cls(
            id=str(raw.get("id") or ""),
            action=action,  # type: ignore[arg-type]
            citation=str(raw.get("citation") or raw.get("id") or ""),
            operator=str(raw.get("operator") or "=="),
            type=str(raw.get("type") or "exclusion"),
            field=raw.get("field"),
            field_prefix=raw.get("field_prefix"),
            value=raw.get("value"),
            polarity=raw.get("polarity"),
            business_types=[str(item) for item in types],
            when=list(when),
            description=raw.get("description") or raw.get("rule"),
        )


@dataclass
class FiredRule:
    id: str
    action: RuleAction
    citation: str
    detail: str


@dataclass
class RulesResult:
    outcome: RuleOutcome
    fired: list[FiredRule] = dc_field(default_factory=list)

    @property
    def citations(self) -> list[str]:
        return [item.citation for item in self.fired if item.citation]

    def as_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "fired": [
                {
                    "id": item.id,
                    "action": item.action,
                    "citation": item.citation,
                    "detail": item.detail,
                }
                for item in self.fired
            ],
        }


def _business_type_matches(rule: Rule, business_type: str) -> bool:
    if not rule.business_types:
        return True
    needle = (business_type or "").strip().lower()
    for allowed in rule.business_types:
        token = allowed.strip().lower()
        if token and (token == needle or token in needle or needle in token):
            return True
    return False


def _when_holds(
    fields: Mapping[str, Any],
    enrichment: Mapping[str, Any],
    clause: Mapping[str, Any],
) -> bool:
    merged: dict[str, Any] = {**enrichment, **fields}
    field_name = clause.get("field")
    prefix = clause.get("field_prefix")
    value = resolve_field_prefix(merged, prefix) if prefix else resolve_field(merged, field_name)
    result = _compare(value, str(clause.get("operator") or "exists"), clause.get("value"))
    return bool(result)


def _eval_rule(
    rule: Rule,
    fields: Mapping[str, Any],
    enrichment: Mapping[str, Any],
    *,
    logistic_threshold: float,
) -> tuple[bool | None, str]:
    merged: dict[str, Any] = {**dict(enrichment), **dict(fields)}
    op = rule.operator.strip()

    if op == "logistic_cap":
        cap = logistic_cap(dict(fields), dict(enrichment))
        threshold = _as_number(rule.value) if rule.value is not None else logistic_threshold
        threshold = float(threshold if threshold is not None else logistic_threshold)
        fired = cap >= threshold
        return fired, f"logistic_cap={cap} threshold={threshold}"

    left = (
        resolve_field_prefix(merged, rule.field_prefix)
        if rule.field_prefix
        else resolve_field(merged, rule.field)
    )

    if op == "yes_no":
        parsed = parse_yes_no(left)
        if parsed is None:
            if left in (None, ""):
                # Exclusion not evidenced — skip rather than forcing UNCLEAR.
                return False, f"{rule.field or rule.field_prefix} missing"
            return None, f"{rule.field or rule.field_prefix} unparseable"
        polarity = (rule.polarity or "yes_fails").strip()
        if polarity == "no_fails":
            return (not parsed), f"yes_no={parsed} polarity=no_fails"
        return parsed, f"yes_no={parsed} polarity=yes_fails"

    compared = _compare(left, op, rule.value)
    return compared, f"{rule.field or rule.field_prefix} {op} {rule.value!r} (left={left!r})"


class RulesEngine:
    def __init__(self, rules: Sequence[Rule], *, logistic_threshold: float = 1.75) -> None:
        self.rules = list(rules)
        self.logistic_threshold = logistic_threshold

    def evaluate(
        self,
        fields: Mapping[str, Any],
        enrichment: Mapping[str, Any] | None = None,
        *,
        business_type: str = "",
    ) -> RulesResult:
        enrichment = enrichment or {}
        fired: list[FiredRule] = []
        unclear = False
        for rule in self.rules:
            if not _business_type_matches(rule, business_type):
                continue
            if any(not _when_holds(fields, enrichment, clause) for clause in rule.when):
                continue
            matched, detail = _eval_rule(
                rule,
                fields,
                enrichment,
                logistic_threshold=self.logistic_threshold,
            )
            if matched is None:
                unclear = True
                fired.append(
                    FiredRule(
                        id=rule.id,
                        action="UNCLEAR",
                        citation=rule.citation,
                        detail=detail,
                    )
                )
                continue
            if matched:
                fired.append(
                    FiredRule(
                        id=rule.id,
                        action=rule.action,
                        citation=rule.citation,
                        detail=detail,
                    )
                )

        if any(item.action == "REJECT" for item in fired if item.action != "UNCLEAR"):
            # Keep UNCLEAR rows for audit but REJECT wins.
            return RulesResult(outcome="REJECT", fired=fired)
        if any(item.action == "REFER" for item in fired if item.action != "UNCLEAR"):
            return RulesResult(outcome="REFER", fired=fired)
        if unclear or any(item.action == "UNCLEAR" for item in fired):
            return RulesResult(outcome="UNCLEAR", fired=fired)
        return RulesResult(outcome="PASS", fired=fired)


def _load_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        payload = yaml.safe_load(text) or {}
    else:
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError(f"Rules file must be a mapping: {path}")
    return payload


def load_rules_dir(directory: Path) -> list[Rule]:
    if not directory.is_dir():
        return []
    rules: list[Rule] = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".yaml", ".yml", ".json"}:
            continue
        payload = _load_file(path)
        raw_rules = payload.get("rules")
        if not isinstance(raw_rules, list):
            continue
        for item in raw_rules:
            if isinstance(item, dict):
                rules.append(Rule.from_dict(item))
    return rules


def load_engine(directory: Path, *, logistic_threshold: float = 1.75) -> RulesEngine:
    return RulesEngine(load_rules_dir(directory), logistic_threshold=logistic_threshold)
