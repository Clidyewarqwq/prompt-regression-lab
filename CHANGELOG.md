# Changelog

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
