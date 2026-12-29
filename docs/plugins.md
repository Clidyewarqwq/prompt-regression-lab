# Provider adapters & plugins

One interface (`complete(prompt, case) -> ProviderResponse`), many wire
shapes. Payload building / response parsing are pure per adapter and unit
tested offline with injected transports.

| type | endpoint | key env (default) |
|---|---|---|
| `openai` / `deepseek` / `qwen` / `moonshot` / `ollama-openai` | OpenAI-compatible chat | per preset |
| `anthropic` | Messages API | `ANTHROPIC_API_KEY` |
| `ollama` | native `/api/chat` | none |
| `gemini` | generateContent | `GEMINI_API_KEY` |
| `fallback` | try `providers` list in order | — |
| `cache` | memoise inner provider, optional JSON file | — |
| `echo`/`mock`/`recorded`/`http` | original offline providers | — |

Network adapters refuse to construct without `allow_network: true`
(unless a transport is injected in code); keys are read from the named
env var at call time, never from config. New adapters register in
`adapter_registry`; duplicate names raise.
