# Changelog

## 0.2.0 - 2026-12-29

- Multi-provider adapter layer: OpenAI-compatible presets
  (openai/deepseek/qwen/moonshot/ollama-openai), Anthropic, Ollama native,
  Gemini; `fallback` and `cache` composition wrappers. Pure payload/parse
  functions, injectable transport for offline tests, same
  `allow_network` + env-var-key safety model.
- Dataset versioning: content-addressed manifests (SHA-256, per-case
  hashes), verify, field-level diffs, semver bump suggestion
  (CLI: `dataset manifest|verify|diff`). Runs record `dataset_hash`.
- `core/` package with `EventBus` (run.started/case.finished/run.finished)
  and `PluginRegistry`; `docs/` architecture and plugin guides.

## 0.1.0 - 2026-12-29

- Initial release.
- JSONL datasets with `{{var}}` template rendering (missing variables error).
- Providers: echo, deterministic mock rules (configurable delay, simulated
  transient failures), recorded replay (missing recordings error), and an
  opt-in HTTP provider that refuses to run without explicit
  `allow_network: true`.
- Assertions: exact, contains, regex, json_valid, json_keys (dotted paths),
  numeric_tolerance, TF-IDF similarity; weighted per-case scoring.
- Concurrent runner with retries, per-case timeout, token/cost estimation.
- Baseline diff (new failures / fixed / score / latency) with a regression
  gate that exits non-zero.
- Per-tag slice summaries; JSON + Markdown reports.
- CLI: `run`, `compare`, `init-demo`.
