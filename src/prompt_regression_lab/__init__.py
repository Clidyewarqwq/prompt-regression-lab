"""Offline LLM prompt regression testing (mock/recorded providers)."""

from .assertions import evaluate_assertion, score_case, tfidf_similarity
from .compare import Gate, compare_runs, load_run
from .dataset import Case, load_dataset, render_prompt, render_template
from .providers import (EchoProvider, HttpProvider, MockRuleProvider,
                        RecordedProvider, build_provider, estimate_tokens)
from .runner import RunConfig, run_dataset

__version__ = "0.1.0"

__all__ = [
    "Case", "EchoProvider", "Gate", "HttpProvider", "MockRuleProvider",
    "RecordedProvider", "RunConfig", "__version__", "build_provider",
    "compare_runs", "estimate_tokens", "evaluate_assertion", "load_dataset",
    "load_run", "render_prompt", "render_template", "run_dataset",
    "score_case", "tfidf_similarity",
]
