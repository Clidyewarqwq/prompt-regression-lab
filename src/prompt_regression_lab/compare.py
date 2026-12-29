from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigError


def load_run(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"run file not found: {p}")
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{p}: invalid JSON: {exc.msg}") from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("cases"), list):
        raise ConfigError(f"{p}: not a prompt-regression-lab run file")
    return obj


@dataclass
class Gate:
    max_new_failures: int = 0
    max_mean_score_drop: float = 0.0
    max_latency_increase_ratio: float | None = None  # e.g. 0.5 = +50%
    max_latency_increase_ms: float | None = None


@dataclass
class Diff:
    new_failures: list[str] = field(default_factory=list)
    fixed: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    score_changes: dict[str, dict[str, float]] = field(default_factory=dict)
    latency_changes: dict[str, dict[str, float]] = field(default_factory=dict)
    baseline_mean_score: float = 0.0
    current_mean_score: float = 0.0
    baseline_mean_latency_ms: float = 0.0
    current_mean_latency_ms: float = 0.0
    violations: list[str] = field(default_factory=list)

    @property
    def mean_score_drop(self) -> float:
        return self.baseline_mean_score - self.current_mean_score

    @property
    def ok(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "new_failures": self.new_failures, "fixed": self.fixed,
            "added": self.added, "removed": self.removed,
            "score_changes": self.score_changes,
            "latency_changes": self.latency_changes,
            "baseline_mean_score": self.baseline_mean_score,
            "current_mean_score": self.current_mean_score,
            "mean_score_drop": round(self.mean_score_drop, 6),
            "baseline_mean_latency_ms": self.baseline_mean_latency_ms,
            "current_mean_latency_ms": self.current_mean_latency_ms,
            "violations": self.violations, "ok": self.ok,
        }


def _mean(cases: list[dict[str, Any]], key: str) -> float:
    if not cases:
        return 0.0
    return round(sum(float(c.get(key, 0)) for c in cases) / len(cases), 6)


def compare_runs(baseline: dict[str, Any], current: dict[str, Any],
                 gate: Gate | None = None) -> Diff:
    gate = gate or Gate()
    base = {c["id"]: c for c in baseline["cases"]}
    cur = {c["id"]: c for c in current["cases"]}
    diff = Diff(
        added=sorted(set(cur) - set(base)),
        removed=sorted(set(base) - set(cur)),
        baseline_mean_score=_mean(baseline["cases"], "score"),
        current_mean_score=_mean(current["cases"], "score"),
        baseline_mean_latency_ms=_mean(baseline["cases"], "latency_ms"),
        current_mean_latency_ms=_mean(current["cases"], "latency_ms"),
    )
    for case_id in sorted(set(base) & set(cur)):
        b, c = base[case_id], cur[case_id]
        if b.get("passed") and not c.get("passed"):
            diff.new_failures.append(case_id)
        if not b.get("passed") and c.get("passed"):
            diff.fixed.append(case_id)
        if float(b.get("score", 0)) != float(c.get("score", 0)):
            diff.score_changes[case_id] = {
                "baseline": float(b.get("score", 0)),
                "current": float(c.get("score", 0)),
                "delta": round(float(c.get("score", 0)) - float(b.get("score", 0)), 6),
            }
        if float(b.get("latency_ms", 0)) != float(c.get("latency_ms", 0)):
            diff.latency_changes[case_id] = {
                "baseline_ms": float(b.get("latency_ms", 0)),
                "current_ms": float(c.get("latency_ms", 0)),
                "delta_ms": round(float(c.get("latency_ms", 0))
                                  - float(b.get("latency_ms", 0)), 3),
            }
    if len(diff.new_failures) > gate.max_new_failures:
        diff.violations.append(
            f"new failures {len(diff.new_failures)} > allowed "
            f"{gate.max_new_failures}: {diff.new_failures}")
    if diff.mean_score_drop > gate.max_mean_score_drop:
        diff.violations.append(
            f"mean score drop {diff.mean_score_drop:.4f} > allowed "
            f"{gate.max_mean_score_drop:.4f}")
    latency_delta = diff.current_mean_latency_ms - diff.baseline_mean_latency_ms
    if (gate.max_latency_increase_ms is not None
            and latency_delta > gate.max_latency_increase_ms):
        diff.violations.append(
            f"mean latency increase {latency_delta:.1f} ms > allowed "
            f"{gate.max_latency_increase_ms:.1f} ms")
    if gate.max_latency_increase_ratio is not None and diff.baseline_mean_latency_ms > 0:
        ratio = latency_delta / diff.baseline_mean_latency_ms
        if ratio > gate.max_latency_increase_ratio:
            diff.violations.append(
                f"mean latency increase {ratio:.1%} > allowed "
                f"{gate.max_latency_increase_ratio:.1%}")
    return diff


def render_diff_markdown(diff: Diff) -> str:
    lines = ["# Baseline comparison", "",
             f"- Mean score: {diff.baseline_mean_score:.4f} -> "
             f"{diff.current_mean_score:.4f} (drop {diff.mean_score_drop:.4f})",
             f"- Mean latency: {diff.baseline_mean_latency_ms:.1f} ms -> "
             f"{diff.current_mean_latency_ms:.1f} ms",
             f"- New failures: {diff.new_failures or 'none'}",
             f"- Fixed: {diff.fixed or 'none'}",
             f"- Added cases: {diff.added or 'none'}",
             f"- Removed cases: {diff.removed or 'none'}", ""]
    if diff.score_changes:
        lines += ["## Score changes", "",
                  "| Case | Baseline | Current | Delta |", "|---|---:|---:|---:|"]
        for cid, ch in diff.score_changes.items():
            lines.append(f"| {cid} | {ch['baseline']:.4f} | {ch['current']:.4f} "
                         f"| {ch['delta']:+.4f} |")
        lines.append("")
    if diff.violations:
        lines += ["## Gate violations", ""] + [f"- {v}" for v in diff.violations]
    else:
        lines += ["Gate: **passed**"]
    return "\n".join(lines) + "\n"
