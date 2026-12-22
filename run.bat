@echo off
setlocal enabledelayedexpansion
title Semantic Image Studio

REM ── 1. Move to project root ─────────────────────────────────────────────
cd /d "%~dp0"
if not defined HF_XET_CACHE set "HF_XET_CACHE=%CD%\.cache\xet"

REM ── 2. Locate the venv Python ────────────────────────────────────────────
set "VENV_PY=backend\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment not found at backend\.venv
    echo         Create it with:
    echo             python -m venv backend\.venv
    echo             backend\.venv\Scripts\activate
    echo             pip install -r backend\requirements.txt
    echo         Install the CUDA PyTorch build separately. See README.md for full setup.
    pause
    exit /b 1
)

REM ── 3. Start FastAPI (module path = backend.main:app) ───────────────────
REM Never mistake an old server's /health for the process we are starting.
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }"
if errorlevel 1 (
    echo [ERROR] Port 8000 is already in use. Close the existing backend window first.
    echo         Restart this launcher to load the current correction implementation.
    pause
    exit /b 1
)
echo Starting FastAPI on http://127.0.0.1:8000 ...
start "FLUX NF4 Backend" cmd /k ""%VENV_PY%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1"

REM ── 4. Wait for /health, then open the browser ─────────────────────────
echo Waiting for the server to become healthy...
set "STARTUP_DEADLINE="
for /f %%T in ('powershell -NoProfile -Command "[DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 120"') do set "STARTUP_DEADLINE=%%T"
:waitloop
timeout /t 2 >nul
powershell -NoProfile -Command ^
  "try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 3; if ($r.api_contract -eq 'three-image-flux-v1' -and -not $r.restart_required) { exit 0 }; exit 1 } catch { exit 1 }"
if not errorlevel 1 goto ready
powershell -NoProfile -Command "if ([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() -ge %STARTUP_DEADLINE%) { exit 1 } else { exit 0 }"
if not errorlevel 1 goto waitloop
echo [ERROR] Backend did not become ready within 120 seconds.
echo Check the FLUX NF4 Backend window for startup errors. Models load on the first request.
pause
exit /b 1

:ready
echo Server is ready. Opening browser...
echo Models load on the first request. Follow the actual progress in the studio.
start http://127.0.0.1:8000

echo.
echo Backend is running in a separate window.
echo Close that window (or press Ctrl+C there) to stop the server.
endlocal
