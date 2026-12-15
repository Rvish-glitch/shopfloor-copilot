@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

title BiztelAI Shop Floor Copilot Server

set "PORT=8505"
if exist ".env" (
    for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
        if /i "%%A"=="PORT" if not "%%B"=="" set "PORT=%%B"
    )
) else (
    echo [WARNING] .env file not found. Copy .env.example to .env and add your GEMINI_API_KEY.
    echo.
)

set "LOCAL_IP=127.0.0.1"
for /f "delims=" %%I in ('powershell -NoProfile -Command "try { $s = New-Object System.Net.Sockets.UdpClient; $s.Connect('8.8.8.8', 80); $s.Client.LocalEndPoint.Address.IPAddressToString; $s.Close() } catch { '127.0.0.1' }"') do set "LOCAL_IP=%%I"

echo ============================================================
echo   BiztelAI Shop Floor Copilot (LangGraph + ChromaDB)
echo ============================================================
echo   Laptop URL : http://localhost:%PORT%
echo   Phone URL  : http://%LOCAL_IP%:%PORT%
echo ============================================================
echo.

where uv >nul 2>&1
if %errorlevel%==0 (
    if not exist ".venv" (
        echo Creating .venv and syncing dependencies with uv...
        uv sync
        if errorlevel 1 (
            echo [ERROR] uv sync failed.
            pause
            exit /b 1
        )
    )
    echo Starting server via uv...
    uv run --no-sync uvicorn app.main:app --host 0.0.0.0 --port %PORT%
) else (
    echo uv not found, falling back to system Python...
    python -m uvicorn app.main:app --host 0.0.0.0 --port %PORT%
)

if errorlevel 1 (
    echo.
    echo [ERROR] Server exited with code %errorlevel%.
    pause
)
