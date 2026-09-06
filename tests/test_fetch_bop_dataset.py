import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_bop_dataset.py"
_SPEC = importlib.util.spec_from_file_location("fetch_bop_dataset", _SCRIPT)
assert _SPEC and _SPEC.loader
fetch_bop = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch_bop)


def test_count_published_apps(tmp_path: Path) -> None:
    apps = tmp_path / "outputs" / "apps_published_v1"
    for name in fetch_bop.SCENARIO_DIRS:
        folder = apps / name
        folder.mkdir(parents=True)
        (folder / "app.json").write_text("{}", encoding="utf-8")
    (apps / "all_apps.jsonl").write_text("{}\n", encoding="utf-8")
    assert fetch_bop.count_published_apps(apps) == 5
