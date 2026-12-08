@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"

curl --fail --silent --output NUL --max-time 1 "http://127.0.0.1:8000/"
if errorlevel 1 (
  start "stillwell server" "%PYTHON%" -m uvicorn app:app --host 127.0.0.1 --port 8000
  timeout /t 3 /nobreak >nul
)

start "" "http://127.0.0.1:8000/"

