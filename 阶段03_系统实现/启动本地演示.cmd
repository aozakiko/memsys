@echo off
setlocal
cd /d "%~dp0"
echo Starting the local memory demonstration at http://127.0.0.1:8765
echo Open that address in your browser. Press Ctrl+C to stop cleanly.
if not defined BISHE_PYTHON set "BISHE_PYTHON=python"
"%BISHE_PYTHON%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if errorlevel 1 (
  echo Python 3.11 or newer is required. Set BISHE_PYTHON to its executable.
  pause
  exit /b 1
)
"%BISHE_PYTHON%" -X utf8 -m memory_system --data demo_data serve --port 8765
if errorlevel 1 pause
endlocal
