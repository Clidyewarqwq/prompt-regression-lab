from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .compare import Gate, compare_runs, load_run, render_diff_markdown
from .dataset import load_dataset
from .errors import PromptRegressionError
from .report import render_markdown, write_json
from .runner import RunConfig, run_dataset
from .versioning import (DatasetManifest, bump_version, diff_cases,
                         make_manifest, suggest_bump, verify_manifest)

DEMO_DATASET = """\
{"id": "capital-fr", "input": "What is the capital of France?", "expected": "Paris", "tags": ["geography", "short-answer"]}
{"id": "sum", "input": "Compute 17 + 25. Answer with a number.", "expected": 42, "tags": ["math"], "assertions": [{"type": "numeric_tolerance", "tolerance": 0}]}
{"id": "json-user", "input": "Return JSON for a user named Ada.", "tags": ["json"], "assertions": [{"type": "json_valid"}, {"type": "json_keys", "keys": ["name", "role"]}]}
{"id": "greeting", "input": "Greet {{name}} warmly.", "vars": {"name": "Sam"}, "expected": "Hello Sam, welcome!", "tags": ["template", "short-answer"], "assertions": [{"type": "contains", "value": "Sam"}, {"type": "tfidf", "threshold": 0.3}]}
{"id": "regex-code", "input": "Give an order code like AB-1234.", "tags": ["format"], "assertions": [{"type": "regex", "pattern": "[A-Z]{2}-[0-9]{4}"}]}
"""

DEMO_CONFIG = {
    "prompt_template": "Answer concisely.\n\n{{input}}",
    "provider": {
        "type": "mock",
        "delay_ms": 1,
        "rules": [
            {"contains": "capital of France", "response": "Paris"},
            {"contains": "17 + 25", "response": "42"},
            {"contains": "JSON for a user", "response": "{\"name\": \"Ada\", \"role\": \"admin\"}"},
            {"contains": "Greet Sam", "response": "Hello Sam, welcome!"},
            {"contains": "order code", "response": "AB-1234"},
        ],
        "default_response": "I don't know.",
    },
    "default_assertions": [{"type": "exact"}],
    "concurrency": 4,
    "retries": 1,
    "timeout_ms": 5000,
    "pass_threshold": 1.0,
    "pricing": {"input_per_1k": 0.001, "output_per_1k": 0.002},
}


def _add_gate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-new-failures", type=int, default=0)
    parser.add_argument("--max-mean-score-drop", type=float, default=0.0)
    parser.add_argument("--max-latency-increase-ratio", type=float, default=None,
                        help="e.g. 0.5 allows +50%% mean latency")
    parser.add_argument("--max-latency-increase-ms", type=float, default=None)


def _gate(args: argparse.Namespace) -> Gate:
    return Gate(max_new_failures=args.max_new_failures,
                max_mean_score_drop=args.max_mean_score_drop,
                max_latency_increase_ratio=args.max_latency_increase_ratio,
                max_latency_increase_ms=args.max_latency_increase_ms)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt-regression-lab",
        description="Offline LLM prompt regression testing with mock/recorded providers.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a dataset and write JSON/Markdown reports")
    run.add_argument("--dataset", required=True, help="JSONL dataset path")
    run.add_argument("--config", required=True, help="JSON config path")
    run.add_argument("--out", default="run.json", help="run JSON output path")
    run.add_argument("--markdown", default=None, help="Markdown report path")
    run.add_argument("--baseline", default=None,
                     help="baseline run JSON; exits non-zero if the gate fails")
    _add_gate_args(run)

    cmp_ = sub.add_parser("compare", help="diff two run JSON files against a gate")
    cmp_.add_argument("baseline")
    cmp_.add_argument("current")
    cmp_.add_argument("--out", default=None, help="write diff JSON here")
    cmp_.add_argument("--markdown", default=None, help="write diff Markdown here")
    _add_gate_args(cmp_)

    ds = sub.add_parser("dataset", help="dataset versioning: manifest/verify/diff")
    ds_sub = ds.add_subparsers(dest="dataset_command", required=True)
    m = ds_sub.add_parser("manifest", help="write a content-addressed manifest")
    m.add_argument("--dataset", required=True); m.add_argument("--name", required=True)
    m.add_argument("--version", required=True); m.add_argument("--out", required=True)
    m.add_argument("--parent", default=None, help="parent manifest JSON")
    m.add_argument("--notes", default="")
    v = ds_sub.add_parser("verify", help="check a dataset against its manifest")
    v.add_argument("--dataset", required=True); v.add_argument("--manifest", required=True)
    d = ds_sub.add_parser("diff", help="diff two dataset versions + suggested bump")
    d.add_argument("old"); d.add_argument("new")
    d.add_argument("--from-version", default=None, help="also print bumped version")

    demo = sub.add_parser("init-demo", help="write a runnable demo dataset + config")
    demo.add_argument("--dir", default="prompt-regression-demo")
    demo.add_argument("--force", action="store_true", help="overwrite existing files")
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    cases = load_dataset(args.dataset)
    cfg = RunConfig.from_file(args.config)
    run = run_dataset(cases, cfg)
    write_json(run, args.out)
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(render_markdown(run), encoding="utf-8")
    s = run["summary"]
    print(f"{s['passed']}/{s['total']} passed "
          f"(pass_rate={s['pass_rate']:.1%}, mean_score={s['mean_score']:.4f}, "
          f"mean_latency_ms={s['mean_latency_ms']:.1f}, "
          f"est_cost={s['total_cost']:.6f})")
    for tag, b in s["by_tag"].items():
        print(f"  tag {tag}: {b['passed']}/{b['total']} "
              f"({b['pass_rate']:.1%}, mean {b['mean_score']:.4f})")
    print(f"wrote {args.out}" + (f" and {args.markdown}" if args.markdown else ""))
    if args.baseline:
        diff = compare_runs(load_run(args.baseline), run, _gate(args))
        print(render_diff_markdown(diff), end="")
        if not diff.ok:
            print("regression gate FAILED", file=sys.stderr)
            return 1
    return 0 if s["failed"] == 0 else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    diff = compare_runs(load_run(args.baseline), load_run(args.current), _gate(args))
    print(render_diff_markdown(diff), end="")
    if args.out:
        write_json(diff.to_dict(), args.out)
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(render_diff_markdown(diff), encoding="utf-8")
    if not diff.ok:
        print("regression gate FAILED", file=sys.stderr)
        return 1
    return 0


def _cmd_init_demo(args: argparse.Namespace) -> int:
    target = Path(args.dir)
    dataset_path, config_path = target / "dataset.jsonl", target / "config.json"
    if not args.force and (dataset_path.exists() or config_path.exists()):
        raise PromptRegressionError(
            f"{target} already has demo files; pass --force to overwrite")
    target.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text(DEMO_DATASET, encoding="utf-8")
    config_path.write_text(json.dumps(DEMO_CONFIG, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {dataset_path} and {config_path}")
    print("run it with:")
    print(f"  prompt-regression-lab run --dataset {dataset_path} "
          f"--config {config_path} --out {target / 'run.json'} "
          f"--markdown {target / 'report.md'}")
    return 0


def _cmd_dataset(args) -> int:
    if args.dataset_command == "manifest":
        parent = DatasetManifest.load(args.parent) if args.parent else None
        manifest = make_manifest(load_dataset(args.dataset), name=args.name,
                                 version=args.version, parent=parent,
                                 notes=args.notes)
        manifest.save(args.out)
        print(f"{manifest.name} {manifest.version} cases={manifest.num_cases} "
              f"hash={manifest.content_hash[:16]}... wrote {args.out}")
        return 0
    if args.dataset_command == "verify":
        result = verify_manifest(DatasetManifest.load(args.manifest),
                                 load_dataset(args.dataset))
        print(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1
    diff = diff_cases(load_dataset(args.old), load_dataset(args.new))
    diff["suggested_bump"] = suggest_bump(diff)
    if args.from_version:
        diff["next_version"] = bump_version(args.from_version, diff["suggested_bump"])
    print(json.dumps(diff, indent=2))
    return 0

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "dataset":
            return _cmd_dataset(args)
        if args.command == "init-demo":
            return _cmd_init_demo(args)
    except PromptRegressionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
