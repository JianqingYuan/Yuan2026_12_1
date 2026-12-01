@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" reproduce.py
) else (
    python reproduce.py
)
if errorlevel 1 (
    echo See README.md for the Python 3.12 installation steps.
    pause
    exit /b 1
)
start "" "output\index.html"
