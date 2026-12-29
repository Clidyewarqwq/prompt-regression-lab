"""Offline LLM prompt regression testing (mock/recorded providers)."""

from .adapters import (AnthropicAdapter, CachingProvider,
                       FallbackProvider, GeminiAdapter, OllamaAdapter,
                       OpenAICompatibleAdapter, adapter_registry,
                       build_adapter)
from .assertions import evaluate_assertion, score_case, tfidf_similarity
from .core import Event, EventBus, PluginRegistry
from .compare import Gate, compare_runs, load_run
from .dataset import Case, load_dataset, render_prompt, render_template
from .providers import (EchoProvider, HttpProvider, MockRuleProvider,
                        RecordedProvider, build_provider, estimate_tokens)
from .runner import RunConfig, run_dataset

from .versioning import (DatasetManifest, bump_version, dataset_hash,
                         diff_cases, diff_manifests, make_manifest,
                         suggest_bump, verify_manifest)

__version__ = "0.2.0"

__all__ = [
    "AnthropicAdapter", "CachingProvider", "Case",
    "DatasetManifest", "EchoProvider", "Event", "EventBus",
    "FallbackProvider", "GeminiAdapter", "OllamaAdapter",
    "OpenAICompatibleAdapter", "PluginRegistry", "adapter_registry",
    "build_adapter", "bump_version", "dataset_hash", "diff_cases",
    "diff_manifests", "make_manifest", "suggest_bump", "verify_manifest", "Gate", "HttpProvider", "MockRuleProvider",
    "RecordedProvider", "RunConfig", "__version__", "build_provider",
    "compare_runs", "estimate_tokens", "evaluate_assertion", "load_dataset",
    "load_run", "render_prompt", "render_template", "run_dataset",
    "score_case", "tfidf_similarity",
]
