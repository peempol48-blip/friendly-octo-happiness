@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
set OPENAI_API_KEY=
set ANTHROPIC_API_KEY=
set FACTOR_LAB_REAL_ROOT=
set FACTOR_LAB_APP_SOURCE=
set PYTHONPATH=
if not exist ".venv\Scripts\python.exe" goto failed
if not exist "event_rotation\.venv\Scripts\python.exe" goto failed
pushd event_rotation
set PYTHONPATH=src
set ROTATION_OFFLINE_TEST=1
if /i "%~1"=="--rebuild" goto build
".venv\Scripts\python.exe" -B -c "from pathlib import Path; from rotation.cli import verify_manifest; from rotation.config import load_config; c=load_config('configs/fixture.yaml','fixture'); root=c.paths.artifacts_dir; p=root/(root/'LATEST').read_text().strip(); assert p.parent.resolve()==root.resolve(); verify_manifest(p,c); assert (p/'event_review.json').exists()"
if not errorlevel 1 goto tests
:build
echo Building a new synthetic fixture only.
".venv\Scripts\python.exe" -B -m rotation.cli run --config configs/fixture.yaml --mode fixture
if errorlevel 1 goto eventfailed
:tests
".venv\Scripts\python.exe" -B -m pytest -q -p no:cacheprovider tests/test_event_watch.py
if errorlevel 1 goto eventfailed
popd
set PYTHONPATH=
".venv\Scripts\python.exe" -B -m tools.event_replay
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -B -m pytest -q tests/test_event_view.py
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -B -m tools.event_check
if errorlevel 1 goto failed
echo Software checked. Daily news evidence is simulated. See reports\event_replay\check.json
if /i "%~1"=="--check-only" exit /b 0
".venv\Scripts\python.exe" -B -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
exit /b %errorlevel%
:eventfailed
popd
:failed
echo Event checks failed. See docs\EVENTS_TH.md. No real trial was opened.
if /i not "%~1"=="--check-only" pause
exit /b 1
