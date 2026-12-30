@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\rotation.exe" (
  uv sync --locked --extra dev
  if errorlevel 1 goto fail
)
".venv\Scripts\rotation.exe" run --config configs/fixture.yaml --mode fixture
if errorlevel 1 goto fail
".venv\Scripts\python.exe" scripts\preview.py
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m streamlit run dashboard\app.py --server.address 127.0.0.1
if errorlevel 1 goto fail
exit /b 0
:fail
echo Unable to start. Check Python 3.11 and uv, or open dist\Event_Rotation_V3.html.
pause
exit /b 1
