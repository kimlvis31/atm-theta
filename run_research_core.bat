@echo off
setlocal
title ATM Theta Research Core Launcher
cd /d "%~dp0" || exit /b 1

if not exist "src\research\core\main.py" (
    echo [ERROR] Entry point not found: src\research\core\main.py
    pause
    exit /b 1
)

if not exist ".venv-research-core\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found: .venv-research-core
    echo Please run 'setup\setup-research-core.bat' first.
    pause
    exit /b 1
)

echo [System] Activating virtual environment...
call ".venv-research-core\Scripts\activate.bat" || exit /b 1
echo [System] Starting AutoTradeMachine_Theta Research Core...
".venv-research-core\Scripts\python.exe" "src\research\core\main.py"
set "app_exit=%errorlevel%"
echo [System] Program Terminated.
pause
exit /b %app_exit%
