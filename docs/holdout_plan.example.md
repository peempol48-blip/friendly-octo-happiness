---
# Copy this file to holdout_plan.md at the repo root, fill it in, commit it, then:
#   git tag holdout-ready
#   uv run python run_lab.py holdout --plan holdout_plan.md
# The command runs once. It asks you to type the first 8 hex characters of this file's sha256.
snapshot_id: 20261127-e9c8ef10          # must equal data.snapshot_id in the baseline config
holdout_end: 2026-10-30                 # last date to evaluate (<= snapshot data_end)
configs:                                # the baseline plus at most 1 variant
  - path: config/experiment.yaml
    sha256: <sha256 of config/experiment.yaml>   # PowerShell: (Get-FileHash config/experiment.yaml).Hash.ToLower()
  # - path: config/experiment.yaml
  #   sha256: <same sha256>
  #   experiment: {type: hold_buffer, params: {buffer: 0.25}}
expected_direction: <what you expect, written before opening, e.g. Momentum Q5-Q1 > 0>
success_criterion: <the gate or rule that decides success, e.g. G1 Momentum: IC > 0 on the holdout>
approved_by_human: true
---

Write here, before opening the holdout, what you will conclude for each possible outcome.
