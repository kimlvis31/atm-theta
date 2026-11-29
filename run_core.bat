@echo off
title ATM Theta Launcher

:: 1. Check Virtual Environment
if exist .venv-core goto FOUND
echo [ERROR] Virtual Environment (.venv-core) Not Found!
echo Please run 'setup\setup-core.bat' first.
pause
exit

:FOUND
:: 2. Activate Virtual Environment
echo [System] Activating virtual environment...
call .venv-core\Scripts\activate.bat

:: 3. Run src\main_core.py
echo [System] Starting AutoTradeMachine_Theta...
python src\main_core.py

:: 4. Termination
echo [System] Program Terminated.
pause