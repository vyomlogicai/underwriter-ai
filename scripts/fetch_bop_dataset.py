"""Clone the BOP reference dataset into datasets/bop/ (do not fork into repo root).

Source: https://github.com/drbob-richardson/agentic-bop-underwriting
Expected: 635 published JSON applications under outputs/apps_published_v1/.
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

REPO_URL = "https://github.com/drbob-richardson/agentic-bop-underwriting.git"
ZIP_URL = (
    "https://github.com/drbob-richardson/agentic-bop-underwriting/archive/refs/heads/main.zip"
)
EXPECTED_APP_COUNT = 635
SCENARIO_DIRS = (
    "accept",
    "reject_guideline",
    "reject_logit",
    "incomplete_recoverable",
    "incomplete_irrecoverable",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_dest() -> Path:
    return repo_root() / "datasets" / "bop"


def published_apps_root(dest: Path) -> Path:
    return dest / "outputs" / "apps_published_v1"


def count_published_apps(apps_root: Path) -> int:
    if not apps_root.is_dir():
        return 0
    total = 0
    for name in SCENARIO_DIRS:
        scenario = apps_root / name
        if scenario.is_dir():
            total += sum(1 for path in scenario.glob("*.json") if path.is_file())
    return total


def _rmtree(path: Path) -> None:
    def _fix(func, p, _err):  # noqa: ANN001
        os.chmod(p, stat.S_IWRITE)
        func(p)

    # 3.12+ prefers onexc; older shutil.rmtree only has onerror.
    if "onexc" in shutil.rmtree.__code__.co_varnames:
        shutil.rmtree(path, onexc=_fix)
    else:
        shutil.rmtree(path, onerror=_fix)


def _strip_nested_git(dest: Path) -> None:
    git_dir = dest / ".git"
    if git_dir.exists():
        _rmtree(git_dir)


def _clone_git(dest: Path, repo_url: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "--single-branch", repo_url, str(dest)],
        check=True,
    )
    _strip_nested_git(dest)


def _download_zip(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "bop.zip"
        urlretrieve(ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(tmp)
        extracted = [p for p in Path(tmp).iterdir() if p.is_dir()]
        if not extracted:
            raise RuntimeError("BOP zip archive contained no directory")
        shutil.copytree(extracted[0], dest)


def fetch_dataset(dest: Path, repo_url: str = REPO_URL, force: bool = False) -> int:
    apps_root = published_apps_root(dest)
    if dest.exists() and not force:
        count = count_published_apps(apps_root)
        if count == EXPECTED_APP_COUNT:
            print(f"Already present: {count} apps in {apps_root}")
            return count
        print(f"Incomplete dataset ({count} apps); re-fetching into {dest}")
        _rmtree(dest)
    elif dest.exists() and force:
        _rmtree(dest)

    try:
        _clone_git(dest, repo_url)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"git clone failed ({exc}); falling back to zip download")
        if dest.exists():
            _rmtree(dest)
        _download_zip(dest)

    count = count_published_apps(published_apps_root(dest))
    guidebook = dest / "data" / "guidebook.json"
    globals_path = dest / "data" / "global_general_guidelines.json"
    print(f"Fetched {count} published BOP apps into {published_apps_root(dest)}")
    if guidebook.exists():
        print(f"Guidebook: {guidebook}")
    if globals_path.exists():
        print(f"Global guidelines: {globals_path}")
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=default_dest(),
        help="Destination directory (default: datasets/bop)",
    )
    parser.add_argument(
        "--repo-url",
        default=REPO_URL,
        help="Git URL of the BOP reference repository",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete dest and re-fetch even if 635 apps are already present",
    )
    args = parser.parse_args(argv)

    try:
        count = fetch_dataset(args.dest, repo_url=args.repo_url, force=args.force)
    except Exception as exc:
        print(f"Failed to fetch BOP dataset: {exc}", file=sys.stderr)
        return 1

    if count != EXPECTED_APP_COUNT:
        print(
            f"Expected {EXPECTED_APP_COUNT} apps, found {count}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
