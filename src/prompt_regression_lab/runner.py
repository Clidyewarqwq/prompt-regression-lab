from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .assertions import score_case
from .dataset import Case, render_prompt
from .errors import ConfigError, PromptRegressionError
from .core.events import EventBus
from .providers import BaseProvider, ProviderResponse, build_provider
from .versioning import dataset_hash


@dataclass
class RunConfig:
    prompt_template: str | None = None
    provider: dict[str, Any] = field(default_factory=lambda: {"type": "echo"})
    default_assertions: list[dict[str, Any]] = field(default_factory=list)
    concurrency: int = 4
    retries: int = 0
    retry_backoff_ms: float = 10.0
    timeout_ms: float | None = None
    pass_threshold: float = 1.0
    pricing: dict[str, float] = field(default_factory=dict)  # per 1k tokens
    base_dir: Path | None = None

    @classmethod
    def from_dict(cls, obj: Any, base_dir: Path | None = None) -> "RunConfig":
        if not isinstance(obj, dict):
            raise ConfigError("config must be a JSON object")
        cfg = cls(
            prompt_template=obj.get("prompt_template"),
            provider=obj.get("provider", {"type": "echo"}),
            default_assertions=obj.get("default_assertions", []),
            concurrency=int(obj.get("concurrency", 4)),
            retries=int(obj.get("retries", 0)),
            retry_backoff_ms=float(obj.get("retry_backoff_ms", 10)),
            timeout_ms=(None if obj.get("timeout_ms") is None
                        else float(obj["timeout_ms"])),
            pass_threshold=float(obj.get("pass_threshold", 1.0)),
            pricing=dict(obj.get("pricing", {})),
            base_dir=base_dir,
        )
        if cfg.concurrency < 1:
            raise ConfigError("concurrency must be >= 1")
        if cfg.retries < 0:
            raise ConfigError("retries must be >= 0")
        if cfg.timeout_ms is not None and cfg.timeout_ms <= 0:
            raise ConfigError("timeout_ms must be > 0")
        if not 0.0 <= cfg.pass_threshold <= 1.0:
            raise ConfigError("pass_threshold must be in [0, 1]")
        if not isinstance(cfg.default_assertions, list):
            raise ConfigError("default_assertions must be a list")
        return cfg

    @classmethod
    def from_file(cls, path: str | Path) -> "RunConfig":
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config not found: {p}")
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{p}: invalid JSON: {exc.msg}") from exc
        return cls.from_dict(obj, base_dir=p.resolve().parent)

    def cost(self, resp: ProviderResponse) -> float:
        in_price = float(self.pricing.get("input_per_1k", 0.0))
        out_price = float(self.pricing.get("output_per_1k", 0.0))
        return resp.input_tokens / 1000 * in_price + resp.output_tokens / 1000 * out_price


@dataclass
class CaseResult:
    id: str
    tags: list[str]
    prompt: str
    output: str | None
    score: float
    passed: bool
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost: float
    attempts: int
    assertions: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "tags": self.tags, "prompt": self.prompt,
            "output": self.output, "score": round(self.score, 6),
            "passed": self.passed, "latency_ms": round(self.latency_ms, 3),
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "cost": round(self.cost, 8), "attempts": self.attempts,
            "assertions": self.assertions, "error": self.error,
        }


def _call_with_timeout(provider: BaseProvider, prompt: str, case: Case,
                       timeout_ms: float | None) -> ProviderResponse:
    if timeout_ms is None:
        return provider.complete(prompt, case)
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(provider.complete, prompt, case)
    try:
        return future.result(timeout=timeout_ms / 1000.0)
    except FutureTimeout as exc:
        raise PromptRegressionError(
            f"provider timed out after {timeout_ms:g} ms") from exc
    finally:
        pool.shutdown(wait=False)


def run_case(case: Case, provider: BaseProvider, cfg: RunConfig) -> CaseResult:
    try:
        prompt = render_prompt(case, cfg.prompt_template)
    except PromptRegressionError as exc:
        return CaseResult(case.id, case.tags, "", None, 0.0, False, 0.0,
                          0, 0, 0.0, 0, [], error=str(exc))
    attempts = 0
    last_error: Exception | None = None
    while attempts <= cfg.retries:
        attempts += 1
        started = time.perf_counter()
        try:
            resp = _call_with_timeout(provider, prompt, case, cfg.timeout_ms)
        except Exception as exc:  # provider errors are per-case results
            last_error = exc
            if attempts <= cfg.retries:
                time.sleep(cfg.retry_backoff_ms / 1000.0 * attempts)
                continue
            return CaseResult(
                case.id, case.tags, prompt, None, 0.0, False,
                (time.perf_counter() - started) * 1000.0, 0, 0, 0.0,
                attempts, [], error=f"{type(exc).__name__}: {exc}")
        specs = case.assertions or cfg.default_assertions
        try:
            score, passed, results = score_case(
                specs, resp.text, case.expected, cfg.pass_threshold)
        except PromptRegressionError as exc:
            return CaseResult(case.id, case.tags, prompt, resp.text, 0.0, False,
                              resp.latency_ms, resp.input_tokens,
                              resp.output_tokens, cfg.cost(resp), attempts, [],
                              error=f"{type(exc).__name__}: {exc}")
        return CaseResult(case.id, case.tags, prompt, resp.text, score, passed,
                          resp.latency_ms, resp.input_tokens, resp.output_tokens,
                          cfg.cost(resp), attempts,
                          [r.to_dict() for r in results])
    raise AssertionError(f"unreachable: {last_error}")  # pragma: no cover


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    by_tag: dict[str, dict[str, Any]] = {}
    for r in results:
        for tag in r.tags or ["(untagged)"]:
            bucket = by_tag.setdefault(
                tag, {"total": 0, "passed": 0, "_score": 0.0})
            bucket["total"] += 1
            bucket["passed"] += int(r.passed)
            bucket["_score"] += r.score
    for bucket in by_tag.values():
        bucket["pass_rate"] = round(bucket["passed"] / bucket["total"], 6)
        bucket["mean_score"] = round(bucket.pop("_score") / bucket["total"], 6)
    return {
        "total": total, "passed": passed, "failed": total - passed,
        "pass_rate": round(passed / total, 6) if total else 0.0,
        "mean_score": round(sum(r.score for r in results) / total, 6) if total else 0.0,
        "mean_latency_ms": round(
            sum(r.latency_ms for r in results) / total, 3) if total else 0.0,
        "total_input_tokens": sum(r.input_tokens for r in results),
        "total_output_tokens": sum(r.output_tokens for r in results),
        "total_cost": round(sum(r.cost for r in results), 8),
        "by_tag": dict(sorted(by_tag.items())),
    }


def run_dataset(cases: list[Case], cfg: RunConfig,
                provider: BaseProvider | None = None,
                bus: EventBus | None = None) -> dict[str, Any]:
    provider = provider or build_provider(cfg.provider, cfg.base_dir)
    if bus is not None:
        bus.publish("run.started", num_cases=len(cases),
                    provider=getattr(provider, "name", "custom"))
    if cfg.concurrency == 1 or len(cases) == 1:
        results = [run_case(c, provider, cfg) for c in cases]
    else:
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            results = list(pool.map(lambda c: run_case(c, provider, cfg), cases))
    summary = summarize(results)
    if bus is not None:
        for r in results:
            bus.publish("case.finished", id=r.id, passed=r.passed, score=r.score)
        bus.publish("run.finished", **summary)
    return {
        "schema_version": 1,
        "dataset_hash": dataset_hash(cases),
        "tool": "prompt-regression-lab",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provider": getattr(provider, "name", "custom"),
        "summary": summary,
        "cases": [r.to_dict() for r in results],
    }
