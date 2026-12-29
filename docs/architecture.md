# Architecture

Go-monorepo style: small packages, one `core`, no upward imports.

```text
src/prompt_regression_lab/
  core/          events.py (EventBus) + plugins.py (PluginRegistry)
  dataset.py     Case, JSONL loading, {{var}} rendering
  versioning.py  content-addressed dataset manifests, diffs, semver bumps
  providers.py   offline providers: echo / mock / recorded / http shim
  adapters.py    multi-provider adapter layer + fallback/cache wrappers
  assertions.py  weighted scoring
  runner.py      concurrency, retries, timeouts, events, dataset hash
  compare.py     baseline diff + CI gate
  report.py cli.py
docs/ examples/ tests/
```

`run_dataset(..., bus=EventBus())` publishes `run.started`,
`case.finished`, `run.finished`; every run records `dataset_hash` so a
baseline can be checked against the exact dataset version that produced it.
