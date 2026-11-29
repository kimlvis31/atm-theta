@echo off
setlocal
title ATM Theta Live Core Launcher
cd /d "%~dp0" || exit /b 1

if not exist "src\live\core\main.py" (
    echo [ERROR] Entry point not found: src\live\core\main.py
    pause
    exit /b 1
)

if not exist ".venv-live-core\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found: .venv-live-core
    echo Please run 'setup\setup-live-core.bat' first.
    pause
    exit /b 1
)

echo [System] Activating virtual environment...
call ".venv-live-core\Scripts\activate.bat" || exit /b 1
echo [System] Starting AutoTradeMachine_Theta Live Core...
".venv-live-core\Scripts\python.exe" "src\live\core\main.py"
set "app_exit=%errorlevel%"
echo [System] Program Terminated.
pause
exit /b %app_exit%
