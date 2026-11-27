"""Experiment registry: the only rule changes the agent may propose (CLAUDE.md §12)."""

from __future__ import annotations

DESCRIPTIONS = {
    "hold_buffer": ("Each sleeve keeps a current holding while the name stays in the top b of ranks; "
                    "free slots are then filled from the top 20% by score, up to the Q5 count."),
}


def allowed(cfg) -> dict[str, list[float]]:
    return {k: [float(v) for v in vals] for k, vals in cfg.agent.registry.items()}


def in_registry(cfg, experiment: dict) -> bool:
    reg = allowed(cfg)
    t = experiment.get("type")
    if t not in reg:
        return False
    params = experiment.get("params", {})
    if t == "hold_buffer":
        b = params.get("buffer")
        return isinstance(b, (int, float)) and any(abs(float(b) - v) < 1e-12 for v in reg[t])
    return False
