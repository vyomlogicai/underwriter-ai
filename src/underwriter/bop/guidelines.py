"""Load BOP guidebook + global exclusions for retrieval and restriction scans."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from dataclasses import field as dc_field
from functools import lru_cache
from pathlib import Path
from typing import Any

from underwriter.config import Settings, get_settings


def _norm_name(name: str) -> str:
    text = (name or "").strip().lower()
    text = text.replace("&", "and")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class BusinessGuidelines:
    name: str
    appetite_level: str
    restrictions: list[dict[str, str]] = dc_field(default_factory=list)
    appetite: dict[str, list[str]] = dc_field(default_factory=dict)
    notes: str = ""

    def as_text(self, limit: int = 4000) -> str:
        payload = {
            "name": self.name,
            "appetite_level": self.appetite_level,
            "restrictions": self.restrictions,
            "not_acceptable": (self.appetite or {}).get("not_acceptable", []),
            "notes": self.notes,
        }
        text = json.dumps(payload, indent=2)
        return text[:limit]


@dataclass
class GuidelineIndex:
    global_text: str
    global_rules: list[dict[str, Any]]
    by_name: dict[str, BusinessGuidelines]

    def for_business(self, business_type: str) -> BusinessGuidelines | None:
        key = _norm_name(business_type)
        if key in self.by_name:
            return self.by_name[key]
        # Prefix / containment fallback (e.g. "Restaurants" vs long published name).
        for name, pack in self.by_name.items():
            if key and (key in name or name in key):
                return pack
        return None

    def restriction_rules(self, business_type: str) -> list[str]:
        pack = self.for_business(business_type)
        if not pack:
            return []
        return [str(item.get("rule") or "") for item in pack.restrictions if item.get("rule")]

    def retrieval_chunks(self, business_type: str) -> list[dict[str, str]]:
        chunks: list[dict[str, str]] = []
        if self.global_text:
            chunks.append({"source": "global_general_guidelines", "text": self.global_text[:4000]})
        pack = self.for_business(business_type)
        if pack:
            chunks.append({"source": f"guidebook:{pack.name}", "text": pack.as_text()})
        return chunks


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_guideline_index(
    data_dir: Path | None = None,
    settings: Settings | None = None,
) -> GuidelineIndex:
    settings = settings or get_settings()
    root = Path(data_dir) if data_dir else settings.bop_dataset_path / "data"
    return _load_guideline_index_cached(str(root.resolve()))


@lru_cache
def _load_guideline_index_cached(root: str) -> GuidelineIndex:
    root_path = Path(root)
    global_path = root_path / "global_general_guidelines.json"
    guidebook_path = root_path / "guidebook.json"

    global_rules: list[dict[str, Any]] = []
    global_text = ""
    if global_path.exists():
        payload = _load_json(global_path)
        global_rules = list(payload.get("never_cover") or [])
        global_text = json.dumps(payload, indent=2)

    by_name: dict[str, BusinessGuidelines] = {}
    if guidebook_path.exists():
        guidebook = _load_json(guidebook_path)
        for item in guidebook.get("business_types") or []:
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            pack = BusinessGuidelines(
                name=name,
                appetite_level=str(item.get("appetite_level") or ""),
                restrictions=list(item.get("restrictions") or []),
                appetite=dict(item.get("appetite") or {}),
                notes=str(item.get("notes") or ""),
            )
            by_name[_norm_name(name)] = pack
    return GuidelineIndex(
        global_text=global_text,
        global_rules=global_rules,
        by_name=by_name,
    )


@lru_cache
def default_guideline_index() -> GuidelineIndex:
    return load_guideline_index()
