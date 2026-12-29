from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(obj: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                 encoding="utf-8")
    return p


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")[:120]


def render_markdown(run: dict[str, Any]) -> str:
    s = run["summary"]
    lines = [
        "# Prompt regression report", "",
        f"- Provider: `{run.get('provider', '?')}`",
        f"- Cases: {s['passed']}/{s['total']} passed "
        f"(pass rate {s['pass_rate']:.1%}, mean score {s['mean_score']:.4f})",
        f"- Mean latency: {s['mean_latency_ms']:.1f} ms",
        f"- Tokens (estimated): {s['total_input_tokens']} in / "
        f"{s['total_output_tokens']} out",
        f"- Estimated cost: {s['total_cost']:.6f} (config pricing units)", "",
        "## By tag", "",
        "| Tag | Passed | Total | Pass rate | Mean score |",
        "|---|---:|---:|---:|---:|",
    ]
    for tag, b in s["by_tag"].items():
        lines.append(f"| {_cell(tag)} | {b['passed']} | {b['total']} | "
                     f"{b['pass_rate']:.1%} | {b['mean_score']:.4f} |")
    lines += ["", "## Cases", "",
              "| Case | Tags | Result | Score | Latency ms | Cost | Detail |",
              "|---|---|---|---:|---:|---:|---|"]
    for c in run["cases"]:
        detail = c.get("error") or "; ".join(
            a["detail"] for a in c.get("assertions", [])
            if not a["passed"] and a.get("detail"))
        lines.append(
            f"| {_cell(c['id'])} | {_cell(', '.join(c['tags']))} | "
            f"{'PASS' if c['passed'] else 'FAIL'} | {c['score']:.4f} | "
            f"{c['latency_ms']:.1f} | {c['cost']:.6f} | {_cell(detail)} |")
    lines += ["", "> Mock/recorded outputs measure your assertions and pipeline, "
              "not real model quality.", ""]
    return "\n".join(lines)
