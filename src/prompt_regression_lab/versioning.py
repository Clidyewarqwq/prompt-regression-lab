"""Dataset versioning: content-addressed manifests and diffs.

A manifest pins a dataset by SHA-256 over the canonical JSON of its cases
(sorted keys, case order preserved), with a per-case hash so a diff can say
exactly which cases were added / removed / changed and in which fields.
Versions are semver strings; ``suggest_bump`` maps a diff to a bump level
(removed/changed expectations = major, added cases = minor, metadata-only
= patch) so baseline runs are never silently compared across dataset edits.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .dataset import Case
from .errors import DatasetError

_SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
CASE_FIELDS = ("input", "expected", "tags", "vars", "assertions")


def case_to_dict(case: Case) -> dict[str, Any]:
    return {"id": case.id, "input": case.input, "expected": case.expected,
            "tags": list(case.tags), "vars": dict(case.vars),
            "assertions": list(case.assertions)}


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))


def case_hash(case: Case) -> str:
    return hashlib.sha256(_canonical(case_to_dict(case)).encode()).hexdigest()


def dataset_hash(cases: Sequence[Case]) -> str:
    return hashlib.sha256(
        _canonical([case_to_dict(c) for c in cases]).encode()).hexdigest()


def parse_version(version: str) -> tuple[int, int, int]:
    m = _SEMVER.match(version or "")
    if not m:
        raise DatasetError(f"version must be semver X.Y.Z, got {version!r}")
    return tuple(int(x) for x in m.groups())  # type: ignore[return-value]


def bump_version(version: str, level: str) -> str:
    major, minor, patch = parse_version(version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise DatasetError(f"unknown bump level {level!r} (major|minor|patch)")


@dataclass
class DatasetManifest:
    name: str
    version: str
    content_hash: str
    case_hashes: dict[str, str]
    num_cases: int
    created_at: str = ""
    parent_hash: str | None = None
    notes: str = ""
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, obj: Any) -> "DatasetManifest":
        if not isinstance(obj, dict):
            raise DatasetError("manifest must be a JSON object")
        try:
            manifest = cls(
                name=str(obj["name"]), version=str(obj["version"]),
                content_hash=str(obj["content_hash"]),
                case_hashes={str(k): str(v)
                             for k, v in obj["case_hashes"].items()},
                num_cases=int(obj["num_cases"]),
                created_at=str(obj.get("created_at", "")),
                parent_hash=obj.get("parent_hash"),
                notes=str(obj.get("notes", "")),
                schema_version=int(obj.get("schema_version", 1)))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise DatasetError(f"invalid manifest: {exc}") from exc
        parse_version(manifest.version)
        return manifest

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
                     + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "DatasetManifest":
        p = Path(path)
        if not p.is_file():
            raise DatasetError(f"manifest not found: {p}")
        try:
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{p}: invalid JSON: {exc.msg}") from exc


def make_manifest(cases: Sequence[Case], *, name: str, version: str,
                  parent: DatasetManifest | None = None,
                  notes: str = "") -> DatasetManifest:
    parse_version(version)
    if not cases:
        raise DatasetError("cannot version an empty dataset")
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise DatasetError("duplicate case ids")
    return DatasetManifest(
        name=name, version=version, content_hash=dataset_hash(cases),
        case_hashes={c.id: case_hash(c) for c in cases},
        num_cases=len(cases),
        created_at=datetime.now(timezone.utc).isoformat(),
        parent_hash=parent.content_hash if parent else None, notes=notes)


def verify_manifest(manifest: DatasetManifest,
                    cases: Sequence[Case]) -> dict[str, Any]:
    actual = dataset_hash(cases)
    return {"ok": actual == manifest.content_hash
            and len(cases) == manifest.num_cases,
            "expected_hash": manifest.content_hash, "actual_hash": actual,
            "expected_cases": manifest.num_cases, "actual_cases": len(cases)}


def diff_cases(old: Sequence[Case], new: Sequence[Case]) -> dict[str, Any]:
    old_by = {c.id: c for c in old}
    new_by = {c.id: c for c in new}
    changed = []
    for cid in sorted(old_by.keys() & new_by.keys()):
        if case_hash(old_by[cid]) == case_hash(new_by[cid]):
            continue
        fields = [f for f in CASE_FIELDS
                  if case_to_dict(old_by[cid])[f] != case_to_dict(new_by[cid])[f]]
        changed.append({"id": cid, "fields": fields})
    return {"added": sorted(new_by.keys() - old_by.keys()),
            "removed": sorted(old_by.keys() - new_by.keys()),
            "changed": changed,
            "unchanged": len(old_by.keys() & new_by.keys()) - len(changed)}


def diff_manifests(old: DatasetManifest,
                   new: DatasetManifest) -> dict[str, Any]:
    return {"from_version": old.version, "to_version": new.version,
            "added": sorted(new.case_hashes.keys() - old.case_hashes.keys()),
            "removed": sorted(old.case_hashes.keys() - new.case_hashes.keys()),
            "changed": sorted(cid for cid in
                              old.case_hashes.keys() & new.case_hashes.keys()
                              if old.case_hashes[cid] != new.case_hashes[cid]),
            "same_content": old.content_hash == new.content_hash}


def suggest_bump(diff: dict[str, Any]) -> str:
    """major: cases removed or expectations/inputs changed (scores not
    comparable); minor: cases added; patch: metadata-only edits."""
    changed = diff.get("changed", [])
    breaking = any(isinstance(c, dict)
                   and set(c.get("fields", [])) & {"input", "expected",
                                                   "assertions"}
                   for c in changed) or bool(changed and isinstance(changed[0], str))
    if diff.get("removed") or breaking:
        return "major"
    if diff.get("added"):
        return "minor"
    return "patch"
