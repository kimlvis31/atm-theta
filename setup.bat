@echo off
title ATM Theta Setup

echo [System] Starting Environment Setup...

:: [1]: Check Python Installation
py -3.12 --version >nul 2>&1
if %errorlevel% neq 0 goto NO_PYTHON

:: [2]: Check .venv Existence
if exist .venv goto VENV_EXISTS

:: [3]: Create Virtual Environment
echo [System] Creating virtual environment (.venv)...
py -3.12 -m venv .venv
if not exist .venv goto VENV_FAIL
echo [System] .venv created successfully.
goto INSTALL_PACKAGES

:VENV_EXISTS
echo [System] Virtual environment (.venv) already exists.
.venv\Scripts\python.exe -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if errorlevel 1 (
    echo [ERROR] An existing .venv must use Python 3.12.
    pause
    exit /b 1
)

:INSTALL_PACKAGES
:: [4]: Activate Virtual Environment and Install Requirements
echo [System] Activating .venv and installing requirements...
call .venv\Scripts\activate.bat

:: [5]: Upgrade PIP
python -m pip install --upgrade pip

:: [6]: Install Requirements.txt
if exist requirements.txt (
    pip install -r requirements.txt
    goto SUCCESS
) else (
    goto NO_REQ_FILE
)

:SUCCESS
echo.
echo -------------------------------------------------------
echo [Success] Setup Completed! 
echo Now you can run 'run.bat'.
pause
exit

:NO_PYTHON
echo.
echo [ERROR] Python 3.12 could not be found by the Windows Python launcher.
pause
exit

:VENV_FAIL
echo.
echo [ERROR] Failed to create virtual environment.
pause
exit

:NO_REQ_FILE
echo.
echo [WARNING] requirements.txt not found.
echo Virtual environment is ready, but no packages were installed.
pause
exit