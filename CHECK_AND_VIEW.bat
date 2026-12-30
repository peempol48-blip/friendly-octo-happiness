@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set UV_OFFLINE=1
set UV_NO_SYNC=1
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
set ANTHROPIC_API_KEY=
set OPENAI_API_KEY=
set FACTOR_LAB_REAL_ROOT=
if not exist ".venv\Scripts\python.exe" goto setup
where uv >nul 2>nul
if errorlevel 1 goto setup
echo Factor Lab - checking data, annual windows and dashboard. No new trials.
".venv\Scripts\python.exe" -B -m tools.lab_check
if errorlevel 1 goto failed
if /i "%~1"=="--check-only" exit /b 0
start "" "reports\lab_check\index.html"
call start_lab.bat view
exit /b %errorlevel%
:setup
echo Missing uv or project environment. See docs\USAGE_TH.md.
if /i not "%~1"=="--check-only" pause
exit /b 2
:failed
echo Check failed. The dashboard was not opened. See the error above.
if /i not "%~1"=="--check-only" pause
exit /b 1
