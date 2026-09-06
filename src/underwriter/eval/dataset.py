"""BOP published-app discovery and ground-truth JSONL."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from underwriter.bop.application import extract_ground_truth
from underwriter.config import Settings, get_settings

SCENARIO_DIRS = (
    "accept",
    "reject_guideline",
    "reject_logit",
    "incomplete_recoverable",
    "incomplete_irrecoverable",
)

PUBLISHED_AGENTIC_ACCURACY = 0.5638
ACCURACY_TOLERANCE = 0.02


@dataclass(frozen=True)
class EvalCase:
    path: Path
    scenario: str
    file_name: str
    ground_truth_decision: str
    ground_truth_reason: str
    business_type: str
    raw: dict


def published_apps_root(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.bop_dataset_path / "outputs" / "apps_published_v1"


def normalize_decision(label: str) -> str:
    text = (label or "").strip().upper()
    if "REFER" in text or "HUMAN" in text:
        return "REFER_TO_HUMAN"
    if "REJECT" in text:
        return "REJECT"
    if "ACCEPT" in text:
        return "ACCEPT"
    return ""


def load_eval_cases(
    apps_root: Path | None = None,
    *,
    per_scenario: int | None = None,
    settings: Settings | None = None,
) -> list[EvalCase]:
    root = apps_root or published_apps_root(settings)
    by_scenario: dict[str, list[Path]] = defaultdict(list)
    for name in SCENARIO_DIRS:
        folder = root / name
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            by_scenario[name].append(path)

    cases: list[EvalCase] = []
    for scenario, paths in by_scenario.items():
        selected = paths[:per_scenario] if per_scenario is not None else paths
        for path in selected:
            raw = json.loads(path.read_text(encoding="utf-8"))
            gt = extract_ground_truth(raw)
            cases.append(
                EvalCase(
                    path=path,
                    scenario=scenario,
                    file_name=path.name,
                    ground_truth_decision=normalize_decision(str(gt.get("decision") or "")),
                    ground_truth_reason=str(gt.get("reason") or ""),
                    business_type=str(gt.get("business_type") or ""),
                    raw=raw,
                )
            )
    return cases


def write_ground_truth_jsonl(cases: list[EvalCase], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(
                json.dumps(
                    {
                        "file": case.file_name,
                        "scenario": case.scenario,
                        "business_type": case.business_type,
                        "decision": case.ground_truth_decision,
                        "reason": case.ground_truth_reason,
                    }
                )
                + "\n"
            )
    return path
