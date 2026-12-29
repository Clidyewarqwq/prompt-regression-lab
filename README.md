# prompt-regression-lab

Offline LLM prompt regression testing in pure Python (standard library only,
Python >= 3.10). Define a JSONL dataset and weighted assertions, run them
against a deterministic **mock** or **recorded** provider, slice results by
tag, and gate changes against a saved baseline — no API key and no network
required.

The point is test-driven prompt engineering: when you edit a prompt template,
re-run the same cases and see exactly which ones regressed, instead of
eyeballing a few chat replies.

## Install

```bash
git clone <this-repo>
cd prompt-regression-lab
pip install -e .          # or just use PYTHONPATH=src, no dependencies
```

## Quick start

Run the bundled demo (mock provider, fully offline):

```bash
PYTHONPATH=src python -m prompt_regression_lab run \
  --dataset examples/dataset.jsonl \
  --config examples/config.json \
  --out run.json --markdown report.md
```

Real output:

```text
5/5 passed (pass_rate=100.0%, mean_score=1.0000, mean_latency_ms=1.4, est_cost=0.000099)
  tag format: 1/1 (100.0%, mean 1.0000)
  tag geography: 1/1 (100.0%, mean 1.0000)
  tag json: 1/1 (100.0%, mean 1.0000)
  tag short-answer: 2/2 (100.0%, mean 1.0000)
  tag template: 1/1 (100.0%, mean 1.0000)
wrote run.json and report.md
```

Or scaffold your own demo and replay recorded outputs instead:

```bash
prompt-regression-lab init-demo --dir my-demo
prompt-regression-lab run --dataset examples/dataset.jsonl \
  --config examples/config-recorded.json --out run.json
# 5/5 passed (pass_rate=100.0%, mean_score=1.0000, mean_latency_ms=99.0, ...)
```

Save a baseline and gate later runs against it (exit code is non-zero when
the gate fails, so this drops into CI):

```bash
prompt-regression-lab run --dataset examples/dataset.jsonl \
  --config examples/config.json --out current.json --baseline run.json \
  --max-new-failures 0 --max-mean-score-drop 0.02 \
  --max-latency-increase-ratio 0.5
prompt-regression-lab compare run.json current.json   # same diff, standalone
```

## Dataset format (JSONL)

One JSON object per line:

```json
{"id": "capital-fr", "input": "What is the capital of France?", "expected": "Paris", "tags": ["geography"]}
{"id": "greeting", "input": "Greet {{name}} warmly.", "vars": {"name": "Sam"}, "expected": "Hello Sam, welcome!", "tags": ["template"], "assertions": [{"type": "contains", "value": "Sam"}]}
```

- `id` (unique, required), `input` (required), `expected`, `tags`, `vars`,
  and per-case `assertions` (falling back to the config's
  `default_assertions`, then to exact match against `expected`).
- `{{var}}` placeholders in `input` and in the config `prompt_template`
  (`{{input}}`, `{{id}}` are built in) are rendered from `vars`.
  A missing variable is an error for that case — never silently blank.

## Config format (JSON)

```json
{
  "prompt_template": "Answer concisely.\n\n{{input}}",
  "provider": {"type": "mock", "delay_ms": 1,
               "rules": [{"contains": "capital of France", "response": "Paris"}],
               "default_response": "I don't know."},
  "default_assertions": [{"type": "exact"}],
  "concurrency": 4,
  "retries": 1,
  "timeout_ms": 5000,
  "pass_threshold": 1.0,
  "pricing": {"input_per_1k": 0.001, "output_per_1k": 0.002}
}
```

Providers:

| Type | Behavior |
|---|---|
| `echo` | Returns the rendered prompt (optional `prefix`, `delay_ms`). |
| `mock` | Ordered rules (`contains` or `regex` → `response`, optional per-rule `delay_ms`), plus `default_response`. `fail_first_n` simulates transient failures for retry testing. |
| `recorded` | Replays `recordings` inline or from `recordings_path` (relative to the config file), keyed by case id or exact prompt. A missing recording fails the case. |
| `http` | OpenAI-compatible chat endpoint. **Opt-in only**: refuses to construct unless `allow_network: true` plus `endpoint` and `model` are set; the key is read from the env var named by `api_key_env`, never from config. |

Each case result records score, pass/fail, latency, estimated input/output
tokens (~4 chars/token), and estimated cost from the `pricing` table.
Runs execute on a thread pool (`concurrency`), retry provider errors
(`retries`, linear backoff), and enforce a per-attempt `timeout_ms`.

## Multi-provider adapters

Beyond the offline providers, one adapter layer speaks the wire shapes of
OpenAI-compatible APIs (presets: `openai`, `deepseek`, `qwen`, `moonshot`,
`ollama-openai`), `anthropic`, `ollama` (native) and `gemini`, plus
`fallback` (try providers in order) and `cache` (memoise, optional JSON
file) wrappers. Same safety model: network adapters refuse to construct
without `allow_network: true`; keys come from the named env var at call
time, never from config. See [docs/plugins.md](docs/plugins.md).

```json
{"provider": {"type": "fallback", "providers": [
  {"type": "qwen", "model": "qwen-plus", "allow_network": true},
  {"type": "mock", "default_response": "offline fallback"}]}}
```

## Dataset versioning

Pin a dataset by content hash so baselines are never silently compared
across dataset edits. Every run records `dataset_hash`.

```bash
prompt-regression-lab dataset manifest --dataset examples/dataset.jsonl \
  --name demo --version 1.0.0 --out manifest.json
prompt-regression-lab dataset verify --dataset examples/dataset.jsonl \
  --manifest manifest.json        # exit 1 on mismatch
prompt-regression-lab dataset diff old.jsonl new.jsonl --from-version 1.0.0
# added/removed/changed (with fields), suggested_bump, next_version
# removed or input/expected/assertion edits = major, additions = minor,
# metadata-only = patch
```

## Assertions

Each case can carry several assertions; the case score is the weighted mean
of assertion scores and passes when it reaches `pass_threshold`.

| Type | Passes when | Options |
|---|---|---|
| `exact` | Output equals `value`/`expected` | `strip` (default true), `case_sensitive` (default true) |
| `contains` | Output contains `value` | `case_sensitive` |
| `regex` | `pattern` matches anywhere in output | — |
| `json_valid` | Output parses as JSON | — |
| `json_keys` | Parsed JSON object has all `keys` (dotted paths like `user.name`) | — |
| `numeric_tolerance` | First number in output is within `tolerance` of `value`/`expected` | `tolerance` |
| `tfidf` | TF-IDF cosine similarity to `value`/`expected` ≥ `threshold`; score is the similarity itself | `threshold` (default 0.5) |

All assertions accept `weight` (default 1).

## Baseline diff & gate

`compare` (or `run --baseline`) diffs two run JSON files: new failures,
fixed cases, added/removed cases, per-case score and latency changes, and
mean score/latency deltas. Gate flags `--max-new-failures`,
`--max-mean-score-drop`, `--max-latency-increase-ratio`, and
`--max-latency-increase-ms` turn violations into a non-zero exit code.

Reports: the run JSON (`summary` with per-tag pass rate / mean score, plus
per-case detail) and an optional Markdown report with the same slices.

## Limitations

- **Mock and recorded outputs do not measure real model quality.** They test
  your assertions, templates, parsing, and regression plumbing. A green mock
  run says nothing about how a real model answers.
- TF-IDF similarity is lexical overlap over two documents, not semantic
  similarity; paraphrases with disjoint vocabulary score near 0.
- Token counts are a ~4-chars/token estimate, and cost is only as real as
  the pricing table you configure.
- The HTTP provider is a thin opt-in shim (single-turn, temperature 0); it
  is not exercised by the test suite and has no streaming/tool support.
- Timeouts abandon the worker thread; a hung provider call may linger in
  the background until it returns.

## Development

```bash
PYTHONPATH=src python -m unittest discover -s tests -v   # 49 tests
```

## License

MIT — see [LICENSE](LICENSE).

## Support

If this project saved you some prompt-debugging time, tips are welcome:

- TRC20 (USDT): `TTdkQmdTAsDrD5cFfNEP3iV3W8T7P7sphG`
