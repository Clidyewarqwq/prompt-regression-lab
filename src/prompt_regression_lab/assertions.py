from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .errors import AssertionConfigError

_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

ASSERTION_TYPES = ("exact", "contains", "regex", "json_valid", "json_keys",
                   "numeric_tolerance", "tfidf")


@dataclass
class AssertionResult:
    type: str
    passed: bool
    score: float
    weight: float
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "passed": self.passed,
                "score": round(self.score, 6), "weight": self.weight,
                "detail": self.detail}


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def tfidf_similarity(a: str, b: str) -> float:
    """Cosine similarity over TF-IDF vectors built from the two documents.

    With only two documents IDF is coarse; this is a lexical-overlap signal,
    not a semantic embedding.
    """
    docs = [_tokens(a), _tokens(b)]
    if not docs[0] or not docs[1]:
        return 0.0
    vocab = sorted(set(docs[0]) | set(docs[1]))
    df = {t: sum(1 for d in docs if t in d) for t in vocab}
    vectors = []
    for doc in docs:
        counts = Counter(doc)
        vectors.append([counts.get(t, 0) / len(doc) *
                        (math.log((1 + 2) / (1 + df[t])) + 1.0) for t in vocab])
    dot = sum(x * y for x, y in zip(*vectors))
    norms = [math.sqrt(sum(x * x for x in v)) for v in vectors]
    if norms[0] == 0 or norms[1] == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (norms[0] * norms[1])))


def _expected_value(spec: dict[str, Any], expected: Any) -> Any:
    return spec["value"] if "value" in spec else expected


def evaluate_assertion(spec: dict[str, Any], output: str, expected: Any) -> AssertionResult:
    if not isinstance(spec, dict) or "type" not in spec:
        raise AssertionConfigError(f"assertion needs a 'type': {spec!r}")
    kind = spec["type"]
    weight = float(spec.get("weight", 1.0))
    if weight < 0:
        raise AssertionConfigError("assertion weight must be >= 0")
    value = _expected_value(spec, expected)

    def result(passed: bool, detail: str = "", score: float | None = None):
        return AssertionResult(kind, passed,
                               (1.0 if passed else 0.0) if score is None else score,
                               weight, detail)

    if kind == "exact":
        if value is None:
            raise AssertionConfigError("exact assertion needs value/expected")
        lhs, rhs = output, str(value)
        if spec.get("strip", True):
            lhs, rhs = lhs.strip(), rhs.strip()
        if not spec.get("case_sensitive", True):
            lhs, rhs = lhs.lower(), rhs.lower()
        return result(lhs == rhs, "" if lhs == rhs else f"got {output!r}")
    if kind == "contains":
        if value is None:
            raise AssertionConfigError("contains assertion needs value/expected")
        hay, needle = output, str(value)
        if not spec.get("case_sensitive", True):
            hay, needle = hay.lower(), needle.lower()
        return result(needle in hay, "" if needle in hay else f"missing {value!r}")
    if kind == "regex":
        pattern = spec.get("pattern", value)
        if pattern is None:
            raise AssertionConfigError("regex assertion needs pattern/value")
        try:
            found = re.search(str(pattern), output) is not None
        except re.error as exc:
            raise AssertionConfigError(f"bad regex {pattern!r}: {exc}") from exc
        return result(found, "" if found else f"no match for {pattern!r}")
    if kind == "json_valid":
        try:
            json.loads(output)
            return result(True)
        except (json.JSONDecodeError, TypeError) as exc:
            return result(False, f"invalid JSON: {exc}")
    if kind == "json_keys":
        keys = spec.get("keys", value)
        if not isinstance(keys, list) or not keys:
            raise AssertionConfigError("json_keys needs a non-empty 'keys' list")
        try:
            parsed = json.loads(output)
        except json.JSONDecodeError as exc:
            return result(False, f"invalid JSON: {exc.msg}")
        if not isinstance(parsed, dict):
            return result(False, "JSON root is not an object")
        missing = []
        for key in keys:
            node: Any = parsed
            for part in str(key).split("."):
                if not isinstance(node, dict) or part not in node:
                    missing.append(str(key))
                    break
                node = node[part]
        return result(not missing, f"missing keys: {missing}" if missing else "")
    if kind == "numeric_tolerance":
        if value is None:
            raise AssertionConfigError("numeric_tolerance needs value/expected")
        tolerance = float(spec.get("tolerance", 0.0))
        if tolerance < 0:
            raise AssertionConfigError("tolerance must be >= 0")
        match = _NUMBER.search(output.replace(",", ""))
        if not match:
            return result(False, "no number found in output")
        got, want = float(match.group()), float(value)
        diff = abs(got - want)
        return result(diff <= tolerance,
                      f"got {got}, want {want} ±{tolerance} (diff {diff:g})")
    if kind == "tfidf":
        if value is None:
            raise AssertionConfigError("tfidf assertion needs value/expected")
        threshold = float(spec.get("threshold", 0.5))
        if not 0.0 <= threshold <= 1.0:
            raise AssertionConfigError("tfidf threshold must be in [0, 1]")
        sim = tfidf_similarity(output, str(value))
        return result(sim >= threshold,
                      f"similarity {sim:.4f} vs threshold {threshold}", score=sim)
    raise AssertionConfigError(
        f"unknown assertion type {kind!r}; expected one of {ASSERTION_TYPES}")


def score_case(specs: list[dict[str, Any]], output: str, expected: Any,
               pass_threshold: float = 1.0) -> tuple[float, bool, list[AssertionResult]]:
    if not specs:
        # No assertions: fall back to exact match against expected if present.
        if expected is None:
            return 1.0, True, []
        specs = [{"type": "exact"}]
    results = [evaluate_assertion(s, output, expected) for s in specs]
    total_weight = sum(r.weight for r in results)
    if total_weight == 0:
        return 1.0, True, results
    score = sum(r.score * r.weight for r in results) / total_weight
    return score, score >= pass_threshold, results
