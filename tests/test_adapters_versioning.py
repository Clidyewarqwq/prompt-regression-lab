import json
import tempfile
import unittest
from pathlib import Path

from prompt_regression_lab import (Case, EventBus, RunConfig, build_adapter,
                                   bump_version, dataset_hash, diff_cases,
                                   make_manifest, run_dataset, suggest_bump,
                                   verify_manifest)
from prompt_regression_lab.adapters import (AnthropicAdapter, CachingProvider,
                                            FallbackProvider, GeminiAdapter,
                                            OllamaAdapter,
                                            OpenAICompatibleAdapter)
from prompt_regression_lab.errors import ConfigError, ProviderError
from prompt_regression_lab.providers import EchoProvider, build_provider

CASE = Case(id="c1", input="hi")


def transport_returning(body, seen=None):
    def _t(endpoint, headers, payload):
        if seen is not None:
            seen.update(endpoint=endpoint, headers=headers, payload=payload)
        return body
    return _t


class AdapterTests(unittest.TestCase):
    def test_openai_preset_payload_and_parse(self):
        seen = {}
        p = OpenAICompatibleAdapter(
            preset="deepseek", model="deepseek-chat",
            transport=transport_returning(
                {"choices": [{"message": {"content": "hello"}}],
                 "usage": {"prompt_tokens": 3, "completion_tokens": 2}}, seen))
        resp = p.complete("hi", CASE)
        self.assertEqual((resp.text, resp.input_tokens, resp.output_tokens),
                         ("hello", 3, 2))
        self.assertIn("deepseek.com", seen["endpoint"])
        self.assertEqual(seen["payload"]["messages"][-1]["content"], "hi")

    def test_anthropic_shape_and_headers(self):
        seen = {}
        p = AnthropicAdapter(model="claude-x", transport=transport_returning(
            {"content": [{"type": "text", "text": "bonjour"}],
             "usage": {"input_tokens": 5, "output_tokens": 1}}, seen))
        self.assertEqual(p.complete("hi", CASE).text, "bonjour")
        self.assertEqual(seen["headers"]["anthropic-version"], "2023-06-01")
        self.assertIn("max_tokens", seen["payload"])

    def test_ollama_and_gemini_shapes(self):
        o = OllamaAdapter(model="llama3", transport=transport_returning(
            {"message": {"content": "yo"}, "prompt_eval_count": 4,
             "eval_count": 1}))
        self.assertEqual(o.complete("hi", CASE).input_tokens, 4)
        g = GeminiAdapter(model="gemini-x", transport=transport_returning(
            {"candidates": [{"content": {"parts": [{"text": "salut"}]}}],
             "usageMetadata": {"promptTokenCount": 2,
                               "candidatesTokenCount": 1}}))
        self.assertEqual(g.complete("hi", CASE).text, "salut")
        self.assertIn("gemini-x:generateContent", g.endpoint)

    def test_network_refused_without_flag_or_transport(self):
        with self.assertRaises(ConfigError):
            AnthropicAdapter(model="claude-x")
        with self.assertRaises(ConfigError):
            build_adapter({"type": "qwen", "model": "qwen-plus"})
        with self.assertRaises(ConfigError):
            build_adapter({"type": "nope", "model": "x"})

    def test_bad_response_shape_is_provider_error(self):
        p = OllamaAdapter(model="m", transport=transport_returning({"x": 1}))
        with self.assertRaises(ProviderError):
            p.complete("hi", CASE)

    def test_fallback_and_cache(self):
        failing = build_provider({"type": "mock", "fail_first_n": 99,
                                  "default_response": "never"})
        fb = FallbackProvider([failing, EchoProvider(prefix="ok:")])
        self.assertEqual(fb.complete("hi", CASE).text, "ok:hi")
        with tempfile.TemporaryDirectory() as td:
            cache_file = Path(td) / "cache.json"
            cached = CachingProvider(EchoProvider(), cache_file)
            cached.complete("hi", CASE)
            cached.complete("hi", CASE)
            self.assertEqual((cached.hits, cached.misses), (1, 1))
            reloaded = CachingProvider(EchoProvider(prefix="DIFFERENT"),
                                       cache_file)
            self.assertEqual(reloaded.complete("hi", CASE).text, "hi")

    def test_build_provider_delegates_to_adapters(self):
        p = build_provider({"type": "fallback", "providers": [
            {"type": "echo", "prefix": "x"}]})
        self.assertEqual(p.complete("hi", CASE).text, "xhi")


class VersioningTests(unittest.TestCase):
    def setUp(self):
        self.cases = [Case(id="a", input="1+1", expected="2", tags=["math"]),
                      Case(id="b", input="capital", expected="Paris")]

    def test_manifest_roundtrip_and_verify(self):
        m = make_manifest(self.cases, name="demo", version="1.2.3")
        self.assertEqual(m.content_hash, dataset_hash(self.cases))
        with tempfile.TemporaryDirectory() as td:
            path = m.save(Path(td) / "manifest.json")
            from prompt_regression_lab import DatasetManifest
            loaded = DatasetManifest.load(path)
        self.assertTrue(verify_manifest(loaded, self.cases)["ok"])
        changed = [Case(id="a", input="1+1", expected="3"), self.cases[1]]
        self.assertFalse(verify_manifest(loaded, changed)["ok"])

    def test_diff_and_bump_rules(self):
        added = self.cases + [Case(id="c", input="new")]
        d = diff_cases(self.cases, added)
        self.assertEqual(d["added"], ["c"])
        self.assertEqual(suggest_bump(d), "minor")
        changed = [Case(id="a", input="1+1", expected="3"), self.cases[1]]
        d = diff_cases(self.cases, changed)
        self.assertEqual(d["changed"], [{"id": "a", "fields": ["expected", "tags"]}])
        self.assertEqual(suggest_bump(d), "major")
        tag_only = [Case(id="a", input="1+1", expected="2", tags=["arith"]),
                    self.cases[1]]
        self.assertEqual(suggest_bump(diff_cases(self.cases, tag_only)), "patch")
        self.assertEqual(suggest_bump(diff_cases(self.cases, self.cases[:1])),
                         "major")
        self.assertEqual(bump_version("1.2.3", "minor"), "1.3.0")
        self.assertEqual(bump_version("1.2.3", "major"), "2.0.0")

    def test_run_emits_events_and_dataset_hash(self):
        bus = EventBus()
        run = run_dataset(self.cases, RunConfig(provider={"type": "echo"},
                                                concurrency=1), bus=bus)
        self.assertEqual(run["dataset_hash"], dataset_hash(self.cases))
        names = [e.name for e in bus.history]
        self.assertEqual(names[0], "run.started")
        self.assertEqual(names[-1], "run.finished")
        self.assertEqual(names.count("case.finished"), 2)


if __name__ == "__main__":
    unittest.main()
