"""Memo checks (CLAUDE.md §12 step 4).

check_template: the memo text (with placeholders unrendered) may contain no numbers of its own except
Q1-Q5, E<n>, G<n> and the proposal's own parameter values. Every other number must come from a
{{placeholder}} rendered from metrics.json.
check_rendered: no placeholder may be left unresolved.
"""

from __future__ import annotations

import re

PLACEHOLDER = re.compile(r"\{\{\s*[\w.]+\s*\}\}")
ALLOWED_LABELS = re.compile(r"\b(?:Q[1-5]|E\d+|G\d)\b")
NUMBER = re.compile(r"(?<![\w.])[-+−]?\d+(?:[.,]\d+)*%?")


def param_tokens(params: dict) -> list[str]:
    out = []
    for v in params.values():
        if isinstance(v, (int, float)):
            out += [f"{v:g}", f"{float(v):.2f}", f"{v * 100:g}%", f"{v * 100:g}"]
    return out


def check_template(text: str, allowed) -> list[str]:
    t = PLACEHOLDER.sub(" ", text)
    t = ALLOWED_LABELS.sub(" ", t)
    ok = set(allowed)
    return [f"stray number {m.group()!r}" for m in NUMBER.finditer(t)
            if m.group().lstrip("+-−") not in ok]


def check_rendered(text: str) -> list[str]:
    left = re.findall(r"\{\{[^}]*\}\}|\{\{|\}\}", text)
    return [f"unresolved placeholder {x!r}" for x in left]
