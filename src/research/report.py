"""Research report of one session. Task 10 placeholder: step statuses only; the full report is Task 11."""

from __future__ import annotations

import json
from pathlib import Path


def write_report(cfg, paths, session_dir) -> Path:
    d = Path(session_dir)
    state = json.loads((d / "state.json").read_text(encoding="utf-8"))
    lines = [f"# Factor research report: session {state['session_id']}", ""]
    for name, st in state["steps"].items():
        reason = st["detail"].get("reason", "") if isinstance(st.get("detail"), dict) else ""
        lines.append(f"- {name}: {st['status']}" + (f" ({reason})" if reason else ""))
    p = d / "report.md"
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return p
