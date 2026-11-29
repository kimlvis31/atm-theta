@echo off
setlocal
title ATM Theta Research GUI Launcher
cd /d "%~dp0" || exit /b 1

if not exist "src\research\gui\main.py" (
    echo [ERROR] Entry point not found: src\research\gui\main.py
    pause
    exit /b 1
)

if not exist ".venv-research-gui\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found: .venv-research-gui
    echo Please run 'setup\setup-research-gui.bat' first.
    pause
    exit /b 1
)

echo [System] Activating virtual environment...
call ".venv-research-gui\Scripts\activate.bat" || exit /b 1
echo [System] Starting AutoTradeMachine_Theta Research GUI...
".venv-research-gui\Scripts\python.exe" "src\research\gui\main.py"
set "app_exit=%errorlevel%"
echo [System] Program Terminated.
pause
exit /b %app_exit%
