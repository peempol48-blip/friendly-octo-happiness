# Event Rotation verification

Use Python 3.11 and run `uv sync --locked --extra dev` in this directory.
Run `uv run --locked --extra dev python scripts/verify.py` to check the synthetic fixture, tests and data availability.

The fixture exports a daily calendar, omitted-family decisions, three policy variants and simulated stress scenarios.
The synthetic experiment cannot establish performance on real news. See [input requirements](DATA_ONBOARDING.md).
