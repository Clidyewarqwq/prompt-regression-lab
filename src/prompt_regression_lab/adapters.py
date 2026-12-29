"""Multi-provider adapter layer.

One internal interface (``BaseProvider.complete``) over the wire shapes of
OpenAI-compatible APIs (OpenAI / DeepSeek / Qwen / Moonshot / local Ollama
compat), Anthropic Messages, Ollama native chat and Gemini generateContent.

Safety model is unchanged from ``HttpProvider``: construction refuses to
touch the network unless ``allow_network=true``; keys come from a named env
var at call time, never from config. A ``transport`` callable can be
injected (tests, proxies, recording) — with a transport no network flag is
needed because this code performs no I/O itself.

Payload building and response parsing are pure functions per adapter, so
wire-shape changes are unit-testable offline.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .core.plugins import PluginRegistry
from .dataset import Case
from .errors import ConfigError, ProviderError
from .providers import BaseProvider, ProviderResponse, build_provider, estimate_tokens

Transport = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]

# preset -> (endpoint, default api-key env var)
OPENAI_PRESETS: dict[str, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/chat/completions", "DEEPSEEK_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
             "DASHSCOPE_API_KEY"),
    "moonshot": ("https://api.moonshot.cn/v1/chat/completions", "MOONSHOT_API_KEY"),
    "ollama-openai": ("http://localhost:11434/v1/chat/completions", ""),
}


class AdapterProvider(BaseProvider):
    """Base: build_payload / parse_response are pure; complete() does I/O."""

    name = "adapter"
    default_endpoint = ""
    default_key_env = ""

    def __init__(self, *, model: str, endpoint: str = "", api_key_env: str = "",
                 allow_network: bool = False, timeout_s: float = 30.0,
                 temperature: float = 0.0, max_tokens: int | None = None,
                 system: str = "", transport: Transport | None = None):
        if not model:
            raise ConfigError(f"{self.name} provider requires a model name")
        self.endpoint = endpoint or self.default_endpoint
        if not self.endpoint.startswith(("https://", "http://")):
            raise ConfigError(f"{self.name} provider requires an http(s) endpoint")
        if transport is None and not allow_network:
            raise ConfigError(
                f"{self.name} provider requires explicit allow_network=true "
                "(or an injected transport)")
        self.model = model
        self.api_key_env = api_key_env or self.default_key_env
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        self.max_tokens = max_tokens
        self.system = system
        self._transport = transport

    # -- wire shape (override) -------------------------------------------
    def build_payload(self, prompt: str) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def parse_response(self, body: dict[str, Any],
                       prompt: str) -> tuple[str, int, int]:  # pragma: no cover
        raise NotImplementedError

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env, "")
            if not key and self._transport is None:
                raise ProviderError(f"env var {self.api_key_env} is not set")
            if key:
                headers["Authorization"] = f"Bearer {key}"
        return headers

    # -- execution --------------------------------------------------------
    def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = self.headers()
        if self._transport is not None:
            return self._transport(self.endpoint, headers, payload)
        req = urllib.request.Request(
            self.endpoint, data=json.dumps(payload).encode("utf-8"),
            headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise ProviderError(f"{self.name} provider call failed: {exc}") from exc

    def complete(self, prompt: str, case: Case) -> ProviderResponse:
        start = time.perf_counter()
        body = self._send(self.build_payload(prompt))
        try:
            text, in_tok, out_tok = self.parse_response(body, prompt)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                f"unexpected {self.name} response shape: {exc}") from exc
        return ProviderResponse(text, in_tok, out_tok,
                                (time.perf_counter() - start) * 1000.0,
                                model=self.model)


class OpenAICompatibleAdapter(AdapterProvider):
    name = "openai-compatible"

    def __init__(self, *, preset: str = "openai", **kw: Any):
        if preset not in OPENAI_PRESETS:
            raise ConfigError(f"unknown preset {preset!r}; "
                              f"choose one of {', '.join(sorted(OPENAI_PRESETS))}")
        endpoint, key_env = OPENAI_PRESETS[preset]
        self.preset = preset
        self.default_endpoint, self.default_key_env = endpoint, key_env
        super().__init__(**kw)

    def build_payload(self, prompt: str) -> dict[str, Any]:
        messages = ([{"role": "system", "content": self.system}]
                    if self.system else [])
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {"model": self.model, "messages": messages,
                                   "temperature": self.temperature}
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        return payload

    def parse_response(self, body: dict[str, Any], prompt: str):
        text = str(body["choices"][0]["message"]["content"])
        usage = body.get("usage") or {}
        return (text,
                int(usage.get("prompt_tokens", estimate_tokens(prompt))),
                int(usage.get("completion_tokens", estimate_tokens(text))))


class AnthropicAdapter(AdapterProvider):
    name = "anthropic"
    default_endpoint = "https://api.anthropic.com/v1/messages"
    default_key_env = "ANTHROPIC_API_KEY"

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json",
                   "anthropic-version": "2023-06-01"}
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if not key and self._transport is None:
            raise ProviderError(f"env var {self.api_key_env} is not set")
        if key:
            headers["x-api-key"] = key
        return headers

    def build_payload(self, prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens or 1024,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.system:
            payload["system"] = self.system
        return payload

    def parse_response(self, body: dict[str, Any], prompt: str):
        parts = [b.get("text", "") for b in body.get("content", [])
                 if isinstance(b, dict) and b.get("type") == "text"]
        if not parts:
            raise ProviderError("anthropic response has no text blocks")
        text = "".join(parts)
        usage = body.get("usage") or {}
        return (text,
                int(usage.get("input_tokens", estimate_tokens(prompt))),
                int(usage.get("output_tokens", estimate_tokens(text))))


class OllamaAdapter(AdapterProvider):
    name = "ollama"
    default_endpoint = "http://localhost:11434/api/chat"
    default_key_env = ""

    def build_payload(self, prompt: str) -> dict[str, Any]:
        messages = ([{"role": "system", "content": self.system}]
                    if self.system else [])
        messages.append({"role": "user", "content": prompt})
        return {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": self.temperature}}

    def parse_response(self, body: dict[str, Any], prompt: str):
        text = str(body["message"]["content"])
        return (text,
                int(body.get("prompt_eval_count", estimate_tokens(prompt))),
                int(body.get("eval_count", estimate_tokens(text))))


class GeminiAdapter(AdapterProvider):
    name = "gemini"
    default_key_env = "GEMINI_API_KEY"

    def __init__(self, **kw: Any):
        model = kw.get("model", "")
        self.default_endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent")
        super().__init__(**kw)

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if not key and self._transport is None:
            raise ProviderError(f"env var {self.api_key_env} is not set")
        if key:
            headers["x-goog-api-key"] = key
        return headers

    def build_payload(self, prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": self.temperature},
        }
        if self.system:
            payload["systemInstruction"] = {"parts": [{"text": self.system}]}
        if self.max_tokens:
            payload["generationConfig"]["maxOutputTokens"] = self.max_tokens
        return payload

    def parse_response(self, body: dict[str, Any], prompt: str):
        parts = body["candidates"][0]["content"]["parts"]
        text = "".join(str(p.get("text", "")) for p in parts)
        usage = body.get("usageMetadata") or {}
        return (text,
                int(usage.get("promptTokenCount", estimate_tokens(prompt))),
                int(usage.get("candidatesTokenCount", estimate_tokens(text))))


# -- composition wrappers (plugins over any provider) ----------------------

class FallbackProvider(BaseProvider):
    """Try providers in order; only ProviderError triggers the next one."""

    name = "fallback"

    def __init__(self, providers: list[BaseProvider]):
        if not providers:
            raise ConfigError("fallback provider needs at least one provider")
        self.providers = providers

    def complete(self, prompt: str, case: Case) -> ProviderResponse:
        errors = []
        for provider in self.providers:
            try:
                return provider.complete(prompt, case)
            except ProviderError as exc:
                errors.append(f"{getattr(provider, 'name', '?')}: {exc}")
        raise ProviderError("all fallback providers failed: " + "; ".join(errors))


class CachingProvider(BaseProvider):
    """Memoise by (model-ish name, prompt hash); optional JSON file cache."""

    name = "cache"

    def __init__(self, inner: BaseProvider, cache_path: str | Path | None = None):
        self.inner = inner
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict[str, Any]] = {}
        self.hits = self.misses = 0
        if self.cache_path and self.cache_path.is_file():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._cache = {}

    def _key(self, prompt: str) -> str:
        return hashlib.sha256(
            f"{getattr(self.inner, 'name', '')}\0{prompt}".encode()).hexdigest()

    def complete(self, prompt: str, case: Case) -> ProviderResponse:
        key = self._key(prompt)
        if key in self._cache:
            self.hits += 1
            e = self._cache[key]
            return ProviderResponse(e["text"], e["input_tokens"],
                                    e["output_tokens"], 0.0,
                                    model=e.get("model", "cache"))
        self.misses += 1
        resp = self.inner.complete(prompt, case)
        self._cache[key] = {"text": resp.text, "input_tokens": resp.input_tokens,
                            "output_tokens": resp.output_tokens,
                            "model": resp.model}
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, indent=2),
                                       encoding="utf-8")
        return resp


adapter_registry: PluginRegistry[Any] = PluginRegistry("provider-adapter")
for _cls in (OpenAICompatibleAdapter, AnthropicAdapter, OllamaAdapter,
             GeminiAdapter):
    adapter_registry.register(_cls.name, _cls)
for _preset in OPENAI_PRESETS:
    adapter_registry.register(_preset, OpenAICompatibleAdapter)


def build_adapter(cfg: dict[str, Any], base_dir: Path | None = None,
                  transport: Transport | None = None) -> BaseProvider:
    """Build any provider: legacy types delegate to build_provider."""
    if not isinstance(cfg, dict):
        raise ConfigError("provider config must be an object")
    kind = str(cfg.get("type", "mock"))
    if kind in ("echo", "mock", "recorded", "http"):
        return build_provider(cfg, base_dir)
    if kind == "fallback":
        chain = cfg.get("providers") or []
        if not chain:
            raise ConfigError("fallback provider needs a non-empty 'providers' list")
        return FallbackProvider([build_adapter(c, base_dir, transport)
                                 for c in chain])
    if kind == "cache":
        inner = build_adapter(cfg.get("provider") or {}, base_dir, transport)
        path = cfg.get("cache_path")
        if path and base_dir is not None and not Path(path).is_absolute():
            path = str(base_dir / path)
        return CachingProvider(inner, path)
    common = dict(model=str(cfg.get("model", "")),
                  endpoint=str(cfg.get("endpoint", "")),
                  api_key_env=str(cfg.get("api_key_env", "")),
                  allow_network=bool(cfg.get("allow_network", False)),
                  timeout_s=float(cfg.get("timeout_s", 30)),
                  temperature=float(cfg.get("temperature", 0)),
                  max_tokens=cfg.get("max_tokens"),
                  system=str(cfg.get("system", "")),
                  transport=transport)
    if kind in OPENAI_PRESETS or kind == "openai-compatible":
        return OpenAICompatibleAdapter(
            preset=str(cfg.get("preset", kind if kind in OPENAI_PRESETS else "openai")),
            **common)
    cls = adapter_registry.get(kind) if kind in adapter_registry else None
    if cls is None:
        raise ConfigError(
            f"unknown provider type: {kind!r} (expected echo|mock|recorded|http|"
            f"{'|'.join(sorted(OPENAI_PRESETS))}|anthropic|ollama|gemini|"
            "fallback|cache)")
    return cls(**common)
