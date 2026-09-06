from pathlib import Path

import pytest

from underwriter.config import Settings
from underwriter.eval.dataset import load_eval_cases, published_apps_root
from underwriter.eval.harness import run_eval

REPO = Path(__file__).resolve().parents[1]


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        gcp_project="",
        appetite_rules_dir=str(REPO / "appetite_rules"),
        ledger_dir=str(tmp_path / "ledger"),
        bop_data_dir=str(REPO / "datasets" / "bop"),
    )


@pytest.fixture
def require_bop_apps() -> None:
    root = published_apps_root(
        Settings(bop_data_dir=str(REPO / "datasets" / "bop"), gcp_project="")
    )
    if not (root / "accept").is_dir():
        pytest.skip("BOP published apps not fetched")


def test_smoke_eval_ten_apps(tmp_path: Path, require_bop_apps: None) -> None:
    summary = run_eval(
        smoke=True,
        settings=_settings(tmp_path),
        output_dir=tmp_path / "eval",
    )
    assert summary["n_apps"] == 10
    assert summary["n_errors"] == 0
    assert summary["missing_steps_or_citations"] == 0
    assert (tmp_path / "eval" / "ground_truth.jsonl").exists()
    assert summary["within_tolerance"] is True
    assert summary["accuracy_overall"] >= 0.5


def test_load_two_per_scenario(require_bop_apps: None) -> None:
    cases = load_eval_cases(
        per_scenario=2,
        settings=Settings(bop_data_dir=str(REPO / "datasets" / "bop"), gcp_project=""),
    )
    assert len(cases) == 10
    scenarios = {case.scenario for case in cases}
    assert len(scenarios) == 5
