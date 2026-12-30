"""Write a portable, offline HTML report from the latest *fixture* run only."""

import json
from pathlib import Path

import pandas as pd


def export():
    root = Path("artifacts/fixture")
    folder = root / (root / "LATEST").read_text().strip()
    assert json.loads((folder / "manifest.json").read_text())["mode"] == "fixture"

    def read(name):
        return pd.read_parquet(folder / (name + ".parquet"))

    p = read("decisions")
    p = p[p.horizon == 1]
    outcomes = read("outcomes")
    g = p.merge(
        outcomes[outcomes.horizon == 1],
        on=["key", "security_id", "cluster", "decision_at", "horizon"],
        validate="1:1",
    )
    g = g[(g.status == "Candidate") | ((g.offset == 0) & (g.own == 1))].sort_values(
        ["status", "checkpoint"],
        key=lambda s: s.map({"Candidate": 0, "Wait": 1, "Abstain": 2}) if s.name == "status" else s,
    )
    for k in ["decision_at", "entry_at", "exit_at"]:
        g[k] = g[k].dt.strftime("%d %b %Y · %H:%M")
    data = g[
        [
            "security_id",
            "cluster",
            "decision_at",
            "entry_at",
            "exit_at",
            "family",
            "reason",
            "status",
            "total_impact",
            "missed_reaction",
            "remaining",
            "opportunity_decay",
            "evidence_count",
            "p_net_excess",
            "expected_net",
            "lower_net",
        ]
    ]
    manifest = json.loads((folder / "validation.json").read_text())
    book = read("portfolio")
    table = book[(book.bps == 10) & book.model.isin(["M2", "M6", "MatchedM2", "MatchedSPY"])].pivot(
        index="date", columns="model", values="nav"
    )
    table = table.div(100000).sub(1).mul(100)
    colors = {"M6": "#067e6a", "M2": "#dc612f", "MatchedM2": "#4669ae", "MatchedSPY": "#8d799e"}
    series = []
    for name, color in colors.items():
        points = " ".join(
            f"{60 + i / (len(table) - 1) * 870:.1f},{18 + (20 - val) * 4.4:.1f}"
            for i, val in enumerate(table[name])
        )
        series.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" fill="none"/>')
    grid = "".join(
        f'<path d="M60 {18 + (20 - v) * 4.4}h870" stroke="#cedcdc"/><text x="4" y="{23 + (20 - v) * 4.4}">{v}%</text>'
        for v in range(-40, 21, 10)
    )
    legend = "".join(
        f'<span style="color:{color}">● {name} {table[name].iloc[-1]:+.2f}%</span>'
        for name, color in colors.items()
    )
    summaries = "".join(
        f"<div><small>{key}</small><strong>{sum(p.status == key):,}</strong></div>"
        for key in ["Candidate", "Wait", "Abstain"]
    )
    summaries += (
        f"<div><small>Event blocks</small><strong>{manifest['primary']['blocks']}</strong></div>"
    )
    doc = Path("scripts/preview_template.html").read_text(encoding="utf8")
    for a, b in [
        ("%%CARDS%%", summaries),
        ("%%CHART%%", grid + "".join(series)),
        ("%%LEGEND%%", legend),
        ("%%DATA%%", data.to_json(orient="records").replace("<", "\\u003c")),
    ]:
        doc = doc.replace(a, b)
    Path("dist").mkdir(exist_ok=True)
    Path("dist/Event_Rotation_V3.html").write_text(doc, encoding="utf8")


if __name__ == "__main__":
    export()
