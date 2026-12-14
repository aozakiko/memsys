@echo off
setlocal
cd /d "%~dp0"
echo Starting the local memory demonstration at http://127.0.0.1:8765
echo Press Ctrl+C to stop cleanly.
if defined BISHE_PYTHON goto check
set "BISHE_PYTHON=python"
python -c "import sys; raise SystemExit(sys.version_info < (3,11))" >nul 2>&1
if not errorlevel 1 goto check
if exist "%USERPROFILE%\anaconda3\python.exe" set "BISHE_PYTHON=%USERPROFILE%\anaconda3\python.exe"
:check
"%BISHE_PYTHON%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if errorlevel 1 (
  echo Python 3.11 or newer is required. Set BISHE_PYTHON to its executable.
  pause
  exit /b 1
)
"%BISHE_PYTHON%" -X utf8 -m memory_system --data demo_data serve --port 8765 --open-browser
if errorlevel 1 pause
endlocal
