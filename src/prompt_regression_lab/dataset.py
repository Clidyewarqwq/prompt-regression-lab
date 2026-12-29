from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import DatasetError, TemplateError

_VAR = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\}\}")


@dataclass
class Case:
    id: str
    input: str
    expected: Any = None
    tags: list[str] = field(default_factory=list)
    vars: dict[str, Any] = field(default_factory=dict)
    assertions: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, obj: Any, where: str) -> "Case":
        if not isinstance(obj, dict):
            raise DatasetError(f"{where}: each line must be a JSON object")
        for key in ("id", "input"):
            if key not in obj:
                raise DatasetError(f"{where}: missing required field {key!r}")
        if not isinstance(obj["id"], str) or not obj["id"].strip():
            raise DatasetError(f"{where}: 'id' must be a non-empty string")
        if not isinstance(obj["input"], str):
            raise DatasetError(f"{where}: 'input' must be a string")
        tags = obj.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise DatasetError(f"{where}: 'tags' must be a list of strings")
        variables = obj.get("vars", {})
        if not isinstance(variables, dict):
            raise DatasetError(f"{where}: 'vars' must be an object")
        assertions = obj.get("assertions", [])
        if not isinstance(assertions, list) or not all(isinstance(a, dict) for a in assertions):
            raise DatasetError(f"{where}: 'assertions' must be a list of objects")
        return cls(id=obj["id"], input=obj["input"], expected=obj.get("expected"),
                   tags=list(tags), vars=dict(variables), assertions=list(assertions))


def load_dataset(path: str | Path) -> list[Case]:
    p = Path(path)
    if not p.is_file():
        raise DatasetError(f"dataset not found: {p}")
    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{p}:{lineno}: invalid JSON: {exc.msg}") from exc
        case = Case.from_dict(obj, f"{p}:{lineno}")
        if case.id in seen:
            raise DatasetError(f"{p}:{lineno}: duplicate case id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise DatasetError(f"{p}: dataset is empty")
    return cases


def render_template(template: str, variables: dict[str, Any]) -> str:
    """Render {{var}} placeholders. Missing variables are an error, never blank."""
    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            raise TemplateError(f"missing template variable: {name}")
        value = variables[name]
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return _VAR.sub(repl, template)


def render_prompt(case: Case, prompt_template: str | None) -> str:
    variables = dict(case.vars)
    variables.setdefault("id", case.id)
    # The input itself may contain {{var}}; render it first so a global
    # template embedding {{input}} receives the fully rendered text.
    rendered_input = render_template(case.input, variables)
    if prompt_template:
        variables["input"] = rendered_input
        return render_template(prompt_template, variables)
    return rendered_input
