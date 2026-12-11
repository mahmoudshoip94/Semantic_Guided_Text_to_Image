@echo off
setlocal enabledelayedexpansion
title Semantic-Guided Text-to-Image

REM ── 1. Move to project root ─────────────────────────────────────────────
cd /d "%~dp0"

REM ── 2. Locate the venv Python ────────────────────────────────────────────
set "VENV_PY=backend\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment not found at backend\.venv
    echo         Create it with:
    echo             python -m venv backend\.venv
    echo             backend\.venv\Scripts\activate
    echo             pip install -r backend\requirements.txt
    pause
    exit /b 1
)

REM ── 3. Start FastAPI (module path = backend.main:app) ───────────────────
echo Starting FastAPI on http://127.0.0.1:8000 ...
start "SDXL Backend" cmd /k ""%VENV_PY%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

REM ── 4. Wait for /health, then open the browser ─────────────────────────
echo Waiting for the server to become healthy...
:waitloop
timeout /t 2 >nul
powershell -NoProfile -Command ^
  "try { Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 3 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 goto waitloop

echo Server is ready. Opening browser...
start http://127.0.0.1:8000

echo.
echo Backend is running in a separate window.
echo Close that window (or press Ctrl+C there) to stop the server.
endlocal