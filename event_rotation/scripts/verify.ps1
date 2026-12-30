$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    uv sync --locked --extra dev
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --locked --extra dev python scripts/verify.py
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
