@echo off
setlocal
title ATM Theta Live GUI Launcher
cd /d "%~dp0" || exit /b 1

if not exist "src\live\gui\main.py" (
    echo [ERROR] Entry point not found: src\live\gui\main.py
    pause
    exit /b 1
)

if not exist ".venv-live-gui\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found: .venv-live-gui
    echo Please run 'setup\setup-live-gui.bat' first.
    pause
    exit /b 1
)

echo [System] Activating virtual environment...
call ".venv-live-gui\Scripts\activate.bat" || exit /b 1
echo [System] Starting AutoTradeMachine_Theta Live GUI...
".venv-live-gui\Scripts\python.exe" "src\live\gui\main.py"
set "app_exit=%errorlevel%"
echo [System] Program Terminated.
pause
exit /b %app_exit%
