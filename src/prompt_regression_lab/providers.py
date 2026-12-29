from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dataset import Case
from .errors import ConfigError, ProviderError, RecordedMissError


def estimate_tokens(text: str) -> int:
    """Rough, deterministic estimate (~4 chars/token). Not a real tokenizer."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


@dataclass
class ProviderResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model: str = "mock"


class BaseProvider:
    name = "base"

    def complete(self, prompt: str, case: Case) -> ProviderResponse:
        raise NotImplementedError


class _DelayMixin:
    def __init__(self, delay_ms: float = 0.0, fail_first_n: int = 0):
        if delay_ms < 0:
            raise ConfigError("delay_ms must be >= 0")
        self.delay_ms = float(delay_ms)
        self.fail_first_n = int(fail_first_n)
        self._calls = 0
        self._lock = threading.Lock()

    def _before(self) -> float:
        with self._lock:
            self._calls += 1
            call = self._calls
        if call <= self.fail_first_n:
            raise ProviderError(f"simulated transient failure (call {call})")
        start = time.perf_counter()
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000.0)
        return start

    @staticmethod
    def _elapsed(start: float) -> float:
        return (time.perf_counter() - start) * 1000.0


class EchoProvider(_DelayMixin, BaseProvider):
    name = "echo"

    def __init__(self, prefix: str = "", delay_ms: float = 0.0, fail_first_n: int = 0):
        super().__init__(delay_ms, fail_first_n)
        self.prefix = prefix

    def complete(self, prompt: str, case: Case) -> ProviderResponse:
        start = self._before()
        text = f"{self.prefix}{prompt}"
        return ProviderResponse(text, estimate_tokens(prompt), estimate_tokens(text),
                                self._elapsed(start), model="echo")


class MockRuleProvider(_DelayMixin, BaseProvider):
    """Deterministic rule-based mock. Rules are checked in order.

    Each rule: {"contains": str} or {"regex": str}, plus "response": str
    and optional per-rule "delay_ms". ``{input}``/``{id}`` in a response are
    substituted from the case.
    """
    name = "mock"

    def __init__(self, rules: list[dict[str, Any]] | None = None,
                 default_response: str = "", delay_ms: float = 0.0,
                 fail_first_n: int = 0):
        super().__init__(delay_ms, fail_first_n)
        self.rules = rules or []
        self.default_response = default_response
        for i, rule in enumerate(self.rules):
            if not isinstance(rule, dict) or "response" not in rule:
                raise ConfigError(f"mock rule {i}: needs a 'response'")
            if "contains" not in rule and "regex" not in rule:
                raise ConfigError(f"mock rule {i}: needs 'contains' or 'regex'")
            if "regex" in rule:
                try:
                    re.compile(rule["regex"])
                except re.error as exc:
                    raise ConfigError(f"mock rule {i}: bad regex: {exc}") from exc

    def complete(self, prompt: str, case: Case) -> ProviderResponse:
        start = self._before()
        text = self.default_response
        extra_delay = 0.0
        for rule in self.rules:
            matched = (rule["contains"] in prompt) if "contains" in rule else bool(
                re.search(rule["regex"], prompt))
            if matched:
                text = str(rule["response"])
                extra_delay = float(rule.get("delay_ms", 0))
                break
        if extra_delay:
            time.sleep(extra_delay / 1000.0)
        text = text.replace("{input}", case.input).replace("{id}", case.id)
        return ProviderResponse(text, estimate_tokens(prompt), estimate_tokens(text),
                                self._elapsed(start), model="mock-rules")


class RecordedProvider(BaseProvider):
    """Replay previously recorded outputs, keyed by case id (preferred)
    or exact rendered prompt. A missing recording is an error."""
    name = "recorded"

    def __init__(self, recordings: dict[str, Any] | None = None,
                 recordings_path: str | Path | None = None):
        data: dict[str, Any] = {}
        if recordings_path is not None:
            p = Path(recordings_path)
            if not p.is_file():
                raise ConfigError(f"recordings file not found: {p}")
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ConfigError(f"{p}: invalid JSON: {exc.msg}") from exc
        if recordings:
            data.update(recordings)
        if not isinstance(data, dict):
            raise ConfigError("recordings must be a JSON object")
        self.recordings = data

    def complete(self, prompt: str, case: Case) -> ProviderResponse:
        start = time.perf_counter()
        entry = self.recordings.get(case.id, self.recordings.get(prompt))
        if entry is None:
            raise RecordedMissError(
                f"no recording for case {case.id!r} (and none for its prompt)")
        if isinstance(entry, dict):
            if "output" not in entry:
                raise ProviderError(f"recording for {case.id!r} has no 'output'")
            text = str(entry["output"])
            in_tok = int(entry.get("input_tokens", estimate_tokens(prompt)))
            out_tok = int(entry.get("output_tokens", estimate_tokens(text)))
            latency = float(entry.get("latency_ms", (time.perf_counter() - start) * 1000))
            model = str(entry.get("model", "recorded"))
        else:
            text = str(entry)
            in_tok, out_tok = estimate_tokens(prompt), estimate_tokens(text)
            latency = (time.perf_counter() - start) * 1000
            model = "recorded"
        return ProviderResponse(text, in_tok, out_tok, latency, model=model)


class HttpProvider(BaseProvider):
    """OpenAI-compatible chat endpoint. Opt-in only.

    Construction refuses to proceed unless ``allow_network`` is explicitly
    true and endpoint+model are configured. The API key is read from the
    named environment variable at call time and never stored in config.
    Tests must not call this provider.
    """
    name = "http"

    def __init__(self, endpoint: str = "", model: str = "",
                 api_key_env: str = "", allow_network: bool = False,
                 timeout_s: float = 30.0):
        if not allow_network:
            raise ConfigError(
                "http provider requires explicit allow_network=true in config")
        if not endpoint.startswith(("https://", "http://")):
            raise ConfigError("http provider requires an http(s) endpoint")
        if not model:
            raise ConfigError("http provider requires a model name")
        self.endpoint, self.model = endpoint, model
        self.api_key_env, self.timeout_s = api_key_env, float(timeout_s)

    def complete(self, prompt: str, case: Case) -> ProviderResponse:
        start = time.perf_counter()
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env, "")
            if not key:
                raise ProviderError(f"env var {self.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(self.endpoint, data=payload, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # network/HTTP/JSON all surface uniformly
            raise ProviderError(f"http provider call failed: {exc}") from exc
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("unexpected http provider response shape") from exc
        usage = body.get("usage") or {}
        return ProviderResponse(
            str(text),
            int(usage.get("prompt_tokens", estimate_tokens(prompt))),
            int(usage.get("completion_tokens", estimate_tokens(str(text)))),
            (time.perf_counter() - start) * 1000.0, model=self.model)


def build_provider(cfg: dict[str, Any], base_dir: Path | None = None) -> BaseProvider:
    if not isinstance(cfg, dict):
        raise ConfigError("provider config must be an object")
    kind = cfg.get("type", "mock")
    if kind == "echo":
        return EchoProvider(prefix=str(cfg.get("prefix", "")),
                            delay_ms=float(cfg.get("delay_ms", 0)),
                            fail_first_n=int(cfg.get("fail_first_n", 0)))
    if kind == "mock":
        return MockRuleProvider(rules=cfg.get("rules", []),
                                default_response=str(cfg.get("default_response", "")),
                                delay_ms=float(cfg.get("delay_ms", 0)),
                                fail_first_n=int(cfg.get("fail_first_n", 0)))
    if kind == "recorded":
        path = cfg.get("recordings_path") or cfg.get("path")
        if path and base_dir is not None and not Path(path).is_absolute():
            path = str(base_dir / path)
        return RecordedProvider(recordings=cfg.get("recordings"), recordings_path=path)
    if kind == "http":
        return HttpProvider(endpoint=str(cfg.get("endpoint", "")),
                            model=str(cfg.get("model", "")),
                            api_key_env=str(cfg.get("api_key_env", "")),
                            allow_network=bool(cfg.get("allow_network", False)),
                            timeout_s=float(cfg.get("timeout_s", 30)))
    raise ConfigError(f"unknown provider type: {kind!r} "
                      "(expected echo|mock|recorded|http)")
