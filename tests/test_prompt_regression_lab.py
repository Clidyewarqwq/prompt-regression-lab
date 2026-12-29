import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prompt_regression_lab.assertions import (evaluate_assertion, score_case,
                                              tfidf_similarity)
from prompt_regression_lab.cli import main
from prompt_regression_lab.compare import Gate, compare_runs
from prompt_regression_lab.dataset import Case, load_dataset, render_prompt, render_template
from prompt_regression_lab.errors import (AssertionConfigError, ConfigError,
                                          DatasetError, RecordedMissError,
                                          TemplateError)
from prompt_regression_lab.providers import (EchoProvider, HttpProvider,
                                             MockRuleProvider, RecordedProvider,
                                             build_provider, estimate_tokens)
from prompt_regression_lab.report import render_markdown
from prompt_regression_lab.runner import RunConfig, run_dataset


def case(cid="c1", inp="hello", expected="hello", tags=None, **kw):
    return Case(id=cid, input=inp, expected=expected, tags=tags or [], **kw)


class TemplateTests(unittest.TestCase):
    def test_render_var(self):
        self.assertEqual(render_template("Hi {{ name }}!", {"name": "Ada"}), "Hi Ada!")

    def test_missing_var_raises(self):
        with self.assertRaises(TemplateError):
            render_template("Hi {{name}}", {})

    def test_render_prompt_template_and_input_vars(self):
        c = case(inp="Greet {{name}}", vars={"name": "Sam"})
        self.assertEqual(render_prompt(c, "Say: {{input}}"), "Say: Greet Sam")

    def test_non_string_var_json_encoded(self):
        self.assertEqual(render_template("{{n}}", {"n": 3}), "3")


class DatasetTests(unittest.TestCase):
    def _write(self, text):
        tmp = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        tmp.write(text)
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        return tmp.name

    def test_load_ok(self):
        path = self._write('{"id":"a","input":"x","expected":"y","tags":["t"]}\n\n')
        cases = load_dataset(path)
        self.assertEqual(cases[0].tags, ["t"])

    def test_bad_json_reports_line(self):
        with self.assertRaisesRegex(DatasetError, ":1:"):
            load_dataset(self._write("{nope}\n"))

    def test_duplicate_id_rejected(self):
        with self.assertRaisesRegex(DatasetError, "duplicate"):
            load_dataset(self._write('{"id":"a","input":"x"}\n{"id":"a","input":"y"}\n'))

    def test_missing_field_rejected(self):
        with self.assertRaisesRegex(DatasetError, "missing required"):
            load_dataset(self._write('{"id":"a"}\n'))

    def test_empty_dataset_rejected(self):
        with self.assertRaisesRegex(DatasetError, "empty"):
            load_dataset(self._write("\n"))

    def test_missing_file_rejected(self):
        with self.assertRaises(DatasetError):
            load_dataset("/nonexistent/dataset.jsonl")


class AssertionTests(unittest.TestCase):
    def test_exact_strip_and_case(self):
        self.assertTrue(evaluate_assertion({"type": "exact"}, " Paris ", "Paris").passed)
        self.assertFalse(evaluate_assertion({"type": "exact"}, "paris", "Paris").passed)
        self.assertTrue(evaluate_assertion(
            {"type": "exact", "case_sensitive": False}, "paris", "Paris").passed)

    def test_contains(self):
        self.assertTrue(evaluate_assertion(
            {"type": "contains", "value": "cat"}, "the cat sat", None).passed)
        self.assertFalse(evaluate_assertion(
            {"type": "contains", "value": "dog"}, "the cat sat", None).passed)

    def test_regex(self):
        self.assertTrue(evaluate_assertion(
            {"type": "regex", "pattern": r"[A-Z]{2}-\d{4}"}, "code AB-1234", None).passed)
        with self.assertRaises(AssertionConfigError):
            evaluate_assertion({"type": "regex", "pattern": "("}, "x", None)

    def test_json_valid(self):
        self.assertTrue(evaluate_assertion({"type": "json_valid"}, '{"a":1}', None).passed)
        self.assertFalse(evaluate_assertion({"type": "json_valid"}, "nope", None).passed)

    def test_json_keys_nested_and_missing(self):
        out = '{"user": {"name": "Ada"}, "role": "admin"}'
        self.assertTrue(evaluate_assertion(
            {"type": "json_keys", "keys": ["user.name", "role"]}, out, None).passed)
        bad = evaluate_assertion({"type": "json_keys", "keys": ["user.email"]}, out, None)
        self.assertFalse(bad.passed)
        self.assertIn("user.email", bad.detail)

    def test_numeric_tolerance(self):
        spec = {"type": "numeric_tolerance", "tolerance": 0.5}
        self.assertTrue(evaluate_assertion(spec, "about 42.4 units", 42).passed)
        self.assertFalse(evaluate_assertion(spec, "about 43 units", 42).passed)
        self.assertFalse(evaluate_assertion(spec, "no number", 42).passed)

    def test_tfidf_similarity_ordering(self):
        same = tfidf_similarity("the cat sat", "the cat sat")
        diff = tfidf_similarity("the cat sat", "quantum flux capacitor")
        self.assertAlmostEqual(same, 1.0)
        self.assertLess(diff, 0.1)
        self.assertTrue(evaluate_assertion(
            {"type": "tfidf", "threshold": 0.9}, "the cat sat", "the cat sat").passed)

    def test_weighted_score(self):
        score, passed, _ = score_case(
            [{"type": "contains", "value": "cat", "weight": 3},
             {"type": "contains", "value": "dog", "weight": 1}],
            "the cat sat", None, pass_threshold=0.7)
        self.assertAlmostEqual(score, 0.75)
        self.assertTrue(passed)

    def test_unknown_assertion_rejected(self):
        with self.assertRaises(AssertionConfigError):
            evaluate_assertion({"type": "vibes"}, "x", "x")


class ProviderTests(unittest.TestCase):
    def test_echo_and_token_estimate(self):
        resp = EchoProvider(prefix="> ").complete("hello world", case())
        self.assertEqual(resp.text, "> hello world")
        self.assertGreater(resp.output_tokens, 0)
        self.assertEqual(estimate_tokens(""), 0)

    def test_mock_rules_first_match_and_default(self):
        p = MockRuleProvider(
            rules=[{"contains": "capital", "response": "Paris"},
                   {"regex": r"\d+", "response": "number"}],
            default_response="unknown")
        self.assertEqual(p.complete("capital?", case()).text, "Paris")
        self.assertEqual(p.complete("42", case()).text, "number")
        self.assertEqual(p.complete("???", case()).text, "unknown")

    def test_mock_bad_rule_rejected(self):
        with self.assertRaises(ConfigError):
            MockRuleProvider(rules=[{"response": "x"}])

    def test_recorded_replay_by_id_and_prompt(self):
        p = RecordedProvider(recordings={"c1": {"output": "recorded!", "latency_ms": 5},
                                         "some prompt": "by prompt"})
        self.assertEqual(p.complete("anything", case()).text, "recorded!")
        self.assertEqual(p.complete("some prompt", case(cid="other")).text, "by prompt")

    def test_recorded_missing_raises(self):
        with self.assertRaises(RecordedMissError):
            RecordedProvider(recordings={}).complete("x", case())

    def test_http_requires_explicit_opt_in(self):
        with self.assertRaisesRegex(ConfigError, "allow_network"):
            HttpProvider(endpoint="https://example.invalid/v1", model="m")
        with self.assertRaises(ConfigError):
            build_provider({"type": "http", "endpoint": "https://x", "model": "m"})

    def test_unknown_provider_rejected(self):
        with self.assertRaises(ConfigError):
            build_provider({"type": "carrier-pigeon"})


class RunnerTests(unittest.TestCase):
    def test_run_summary_and_tags(self):
        cfg = RunConfig.from_dict({
            "provider": {"type": "echo"},
            "pricing": {"input_per_1k": 1.0, "output_per_1k": 2.0},
            "concurrency": 2})
        run = run_dataset([case("a", "hi", "hi", ["t1"]),
                           case("b", "yo", "nope", ["t1", "t2"])], cfg)
        self.assertEqual(run["summary"]["passed"], 1)
        self.assertEqual(run["summary"]["by_tag"]["t1"]["total"], 2)
        self.assertGreater(run["summary"]["total_cost"], 0)
        self.assertIn("By tag", render_markdown(run))

    def test_retries_recover_from_transient_failure(self):
        cfg = RunConfig.from_dict({
            "provider": {"type": "mock", "fail_first_n": 1,
                         "default_response": "ok"},
            "retries": 2, "retry_backoff_ms": 1, "concurrency": 1})
        run = run_dataset([case(expected="ok")], cfg)
        self.assertTrue(run["cases"][0]["passed"])
        self.assertEqual(run["cases"][0]["attempts"], 2)

    def test_timeout_marks_case_failed(self):
        cfg = RunConfig.from_dict({
            "provider": {"type": "mock", "delay_ms": 300,
                         "default_response": "slow"},
            "timeout_ms": 20, "concurrency": 1})
        run = run_dataset([case(expected="slow")], cfg)
        self.assertFalse(run["cases"][0]["passed"])
        self.assertIn("timed out", run["cases"][0]["error"])

    def test_missing_template_var_is_case_error(self):
        cfg = RunConfig.from_dict({"provider": {"type": "echo"}})
        run = run_dataset([case(inp="Hi {{name}}")], cfg)
        self.assertFalse(run["cases"][0]["passed"])
        self.assertIn("missing template variable", run["cases"][0]["error"])

    def test_recorded_run_end_to_end(self):
        cfg = RunConfig.from_dict({"provider": {
            "type": "recorded", "recordings": {"c1": "hello"}}})
        run = run_dataset([case()], cfg)
        self.assertEqual(run["summary"]["pass_rate"], 1.0)

    def test_bad_config_rejected(self):
        with self.assertRaises(ConfigError):
            RunConfig.from_dict({"concurrency": 0})


def _run(cases):
    return {"cases": [{"id": cid, "passed": p, "score": s, "latency_ms": lat}
                      for cid, p, s, lat in cases]}


class CompareTests(unittest.TestCase):
    def test_diff_new_failure_and_fixed(self):
        diff = compare_runs(_run([("a", True, 1.0, 10), ("b", False, 0.0, 10)]),
                            _run([("a", False, 0.0, 20), ("b", True, 1.0, 10)]),
                            Gate(max_new_failures=5, max_mean_score_drop=1.0))
        self.assertEqual(diff.new_failures, ["a"])
        self.assertEqual(diff.fixed, ["b"])
        self.assertEqual(diff.score_changes["a"]["delta"], -1.0)
        self.assertEqual(diff.latency_changes["a"]["delta_ms"], 10.0)
        self.assertTrue(diff.ok)

    def test_gate_fails_on_new_failure(self):
        diff = compare_runs(_run([("a", True, 1.0, 10)]),
                            _run([("a", False, 0.0, 10)]))
        self.assertFalse(diff.ok)
        self.assertTrue(any("new failures" in v for v in diff.violations))

    def test_gate_score_drop_and_latency(self):
        diff = compare_runs(_run([("a", True, 1.0, 100)]),
                            _run([("a", True, 0.8, 200)]),
                            Gate(max_mean_score_drop=0.1,
                                 max_latency_increase_ratio=0.5))
        self.assertEqual(len(diff.violations), 2)

    def test_added_removed_cases(self):
        diff = compare_runs(_run([("a", True, 1.0, 1)]),
                            _run([("b", True, 1.0, 1)]),
                            Gate(max_mean_score_drop=1.0))
        self.assertEqual(diff.added, ["b"])
        self.assertEqual(diff.removed, ["a"])


class CliTests(unittest.TestCase):
    def test_init_demo_then_run_and_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            demo = Path(tmp) / "demo"
            self.assertEqual(main(["init-demo", "--dir", str(demo)]), 0)
            self.assertEqual(main(["init-demo", "--dir", str(demo)]), 2)  # no overwrite
            out = Path(tmp) / "run.json"
            self.assertEqual(main([
                "run", "--dataset", str(demo / "dataset.jsonl"),
                "--config", str(demo / "config.json"),
                "--out", str(out), "--markdown", str(Path(tmp) / "r.md")]), 0)
            self.assertEqual(json.loads(out.read_text())["summary"]["total"], 5)
            self.assertEqual(main(["compare", str(out), str(out)]), 0)

    def test_run_missing_dataset_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "c.json"
            cfg.write_text("{}")
            self.assertEqual(main(["run", "--dataset", str(Path(tmp) / "no.jsonl"),
                                   "--config", str(cfg)]), 2)

    def test_compare_gate_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, cur = Path(tmp) / "b.json", Path(tmp) / "c.json"
            base.write_text(json.dumps(_run([("a", True, 1.0, 1)])))
            cur.write_text(json.dumps(_run([("a", False, 0.0, 1)])))
            self.assertEqual(main(["compare", str(base), str(cur)]), 1)


if __name__ == "__main__":
    unittest.main()
