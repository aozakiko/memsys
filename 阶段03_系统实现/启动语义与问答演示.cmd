@echo off
setlocal
cd /d "%~dp0"
if not defined BISHE_PYTHON if exist "%USERPROFILE%\anaconda3\python.exe" set "BISHE_PYTHON=%USERPROFILE%\anaconda3\python.exe"
if not defined BISHE_PYTHON set "BISHE_PYTHON=python"
"%BISHE_PYTHON%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if errorlevel 1 (
  echo Python 3.11 or newer is required. Set BISHE_PYTHON to its executable.
  pause
  exit /b 1
)
if not defined BISHE_BGE set "BISHE_BGE=%~dp0models\bge-small-zh-v1.5"
if not defined BISHE_MODEL_CACHE if exist "%~dp0models\qwen-cache.txt" set /p "BISHE_MODEL_CACHE=" < "%~dp0models\qwen-cache.txt"
if not defined BISHE_MODEL_CACHE set "BISHE_MODEL_CACHE=%~dp0models"
if not defined BISHE_QWEN (
  set "BISHE_QWEN=%BISHE_MODEL_CACHE%\Qwen2.5-0.5B-Instruct"
  if exist "%BISHE_MODEL_CACHE%\Qwen2.5-1.5B-Instruct\tokenizer.json" if exist "%BISHE_MODEL_CACHE%\Qwen2.5-1.5B-Instruct\tokenizer_config.json" if exist "%BISHE_MODEL_CACHE%\Qwen2.5-1.5B-Instruct\config.json" if exist "%BISHE_MODEL_CACHE%\Qwen2.5-1.5B-Instruct\model.safetensors" set "BISHE_QWEN=%BISHE_MODEL_CACHE%\Qwen2.5-1.5B-Instruct"
)
if not exist "%BISHE_BGE%\model.safetensors" (
  echo Missing local BGE weights. See docs for the explicit downloader.
  pause
  exit /b 1
)
for %%F in (config.json model.safetensors tokenizer.json tokenizer_config.json) do if not exist "%BISHE_QWEN%\%%F" (
  echo Missing local Qwen file: %%F. See docs for cache configuration.
  pause
  exit /b 1
)
echo Loading local neural models on CPU. Open http://127.0.0.1:8765 when ready.
echo Qwen model and tokenizer: "%BISHE_QWEN%"
echo Answers are experimental. Press Ctrl+C to save and stop.
"%BISHE_PYTHON%" -X utf8 -m memory_system --data demo_semantic_v2 --embedding transformers --embedding-path "%BISHE_BGE%" --tokenizer-path "%BISHE_QWEN%" --generator-path "%BISHE_QWEN%" serve --port 8765
if errorlevel 1 pause
endlocal
