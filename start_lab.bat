@echo off
rem S&P 500 Factor Lab - one entry point. Double-click, or: start_lab.bat view ^| demo ^| baseline ^| research
setlocal
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
  echo uv is not installed. Install it from https://docs.astral.sh/uv/ then run this file again.
  pause
  exit /b 1
)
if "%~1"=="" (
  uv run python run_lab.py open
) else (
  uv run python run_lab.py open --mode %1
)
if errorlevel 1 pause
