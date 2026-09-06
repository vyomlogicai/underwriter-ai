"""Run the underwriting graph against BOP apps and score vs ground truth."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from underwriter.bop.application import sanitize_app_for_eval
from underwriter.config import Settings, get_settings
from underwriter.eval.dataset import (
    ACCURACY_TOLERANCE,
    PUBLISHED_AGENTIC_ACCURACY,
    EvalCase,
    load_eval_cases,
    normalize_decision,
    write_ground_truth_jsonl,
)
from underwriter.graph.builder import build_deps, build_graph, run_graph

DECISIONS = ("ACCEPT", "REJECT", "REFER_TO_HUMAN")


def evaluate_case(compiled, case: EvalCase, *, tenant_id: str = "eval") -> dict[str, Any]:
    sanitized = sanitize_app_for_eval(case.raw)
    started = time.perf_counter()
    error = ""
    try:
        state = run_graph(
            compiled,
            tenant_id=tenant_id,
            raw_application=sanitized,
            submission_id=f"eval_{case.scenario}_{case.path.stem}"[:80],
        )
        predicted = normalize_decision(str(state.get("decision") or ""))
    except Exception as exc:  # noqa: BLE001 — eval must continue
        state = {}
        predicted = "ERROR"
        error = f"{type(exc).__name__}: {exc}"
    elapsed = round(time.perf_counter() - started, 2)
    steps = state.get("agent_steps") or []
    return {
        "file": case.file_name,
        "scenario": case.scenario,
        "business_type": case.business_type,
        "ground_truth_decision": case.ground_truth_decision,
        "ground_truth_reason": case.ground_truth_reason,
        "predicted_decision": predicted,
        "correct": predicted == case.ground_truth_decision and predicted in DECISIONS,
        "rationale": (state.get("rationale") or "")[:1000],
        "citations": list(state.get("guideline_citations") or []),
        "agent_steps": [step.get("agent_name") for step in steps],
        "agent_step_count": len(steps),
        "decision_source": state.get("decision_source"),
        "logistic_cap": state.get("logistic_cap"),
        "appetite_status": state.get("appetite_status"),
        "completeness_status": state.get("completeness_status"),
        "tpd_finding": state.get("tpd_finding"),
        "confidence_score": state.get("confidence_score"),
        "latency_sec": elapsed,
        "error": error,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [
        row
        for row in rows
        if row["predicted_decision"] in DECISIONS and row["ground_truth_decision"] in DECISIONS
    ]
    correct = sum(1 for row in valid if row["correct"])
    accuracy = correct / len(valid) if valid else 0.0
    matrix = {gt: {pred: 0 for pred in DECISIONS} for gt in DECISIONS}
    for row in valid:
        matrix[row["ground_truth_decision"]][row["predicted_decision"]] += 1

    per_scenario: dict[str, Any] = {}
    for scenario in sorted({row["scenario"] for row in rows}):
        subset = [row for row in rows if row["scenario"] == scenario]
        n_ok = sum(1 for row in subset if row["correct"])
        n_valid = sum(1 for row in subset if row["predicted_decision"] in DECISIONS)
        per_scenario[scenario] = {
            "n": n_valid,
            "accuracy": (n_ok / n_valid) if n_valid else 0.0,
            "predictions": dict(Counter(row["predicted_decision"] for row in subset)),
        }

    latencies = [row["latency_sec"] for row in rows if row.get("latency_sec") is not None]
    latencies_sorted = sorted(latencies)
    p95 = latencies_sorted[int(0.95 * (len(latencies_sorted) - 1))] if latencies_sorted else 0.0
    baseline = PUBLISHED_AGENTIC_ACCURACY
    delta = accuracy - baseline
    return {
        "n_apps": len(rows),
        "n_valid": len(valid),
        "n_errors": sum(1 for row in rows if row["predicted_decision"] == "ERROR"),
        "accuracy_overall": round(accuracy, 4),
        "published_agentic_accuracy": baseline,
        "delta_vs_published": round(delta, 4),
        "within_tolerance": accuracy >= baseline - ACCURACY_TOLERANCE,
        "confusion_matrix_rows_gt": matrix,
        "per_scenario": per_scenario,
        "latency_sec": {
            "mean": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p95": round(p95, 2),
        },
        "missing_steps_or_citations": sum(
            1 for row in rows if not row.get("agent_steps") or row.get("agent_step_count", 0) == 0
        ),
    }


def run_eval(
    *,
    smoke: bool = False,
    limit: int | None = None,
    use_vertex: bool = False,
    settings: Settings | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    per_scenario = 2 if smoke else None
    cases = load_eval_cases(per_scenario=per_scenario, settings=settings)
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        raise FileNotFoundError(
            f"No BOP apps found under {settings.bop_dataset_path}. "
            "Run python scripts/fetch_bop_dataset.py"
        )

    deps = build_deps(settings=settings, use_vertex=use_vertex)
    compiled = build_graph(deps)
    rows = [evaluate_case(compiled, case) for case in cases]
    summary = summarize(rows)

    dest = output_dir or (settings.ledger_path / "eval")
    dest.mkdir(parents=True, exist_ok=True)
    write_ground_truth_jsonl(cases, dest / "ground_truth.jsonl")
    with (dest / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not summary["within_tolerance"]:
        failures = defaultdict(list)
        for row in rows:
            if not row["correct"]:
                failures[row["scenario"]].append(
                    {
                        "file": row["file"],
                        "gt": row["ground_truth_decision"],
                        "pred": row["predicted_decision"],
                        "appetite": row.get("appetite_status"),
                        "completeness": row.get("completeness_status"),
                        "tpd": row.get("tpd_finding"),
                        "reason": row.get("rationale"),
                    }
                )
        analysis = {
            "message": (
                f"Overall accuracy {summary['accuracy_overall']} is outside "
                f"±{ACCURACY_TOLERANCE} of published agentic {PUBLISHED_AGENTIC_ACCURACY}."
            ),
            "failures_by_scenario": {key: items[:8] for key, items in failures.items()},
            "per_scenario": summary["per_scenario"],
        }
        (dest / "failure_analysis.json").write_text(
            json.dumps(analysis, indent=2),
            encoding="utf-8",
        )
        summary["failure_analysis_path"] = str(dest / "failure_analysis.json")
    summary["output_dir"] = str(dest)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="2 apps per scenario (10 total)")
    parser.add_argument("--full", action="store_true", help="All 635 published apps")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--vertex",
        action="store_true",
        help="Use Vertex Gemini for UNCLEAR appetite / critic / completeness fallback",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    smoke = args.smoke or not args.full
    if args.full:
        smoke = False
    summary = run_eval(
        smoke=smoke,
        limit=args.limit,
        use_vertex=args.vertex,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2))
    if summary["n_errors"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
