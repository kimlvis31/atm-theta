@echo off
cd /d "%~dp0.." || exit /b 1
title ATM Theta Setup

echo [System] Starting Environment Setup...

:: [1]: Check Python Installation
py -3.12 --version >nul 2>&1
if %errorlevel% neq 0 goto NO_PYTHON

:: [2]: Check .venv-gui Existence
if exist .venv-gui goto VENV_EXISTS

:: [3]: Create Virtual Environment
echo [System] Creating virtual environment (.venv-gui)...
py -3.12 -m venv .venv-gui
if not exist .venv-gui goto VENV_FAIL
echo [System] .venv-gui created successfully.
goto INSTALL_PACKAGES

:VENV_EXISTS
echo [System] Virtual environment (.venv-gui) already exists.
.venv-gui\Scripts\python.exe -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if errorlevel 1 (
    echo [ERROR] An existing .venv-gui must use Python 3.12.
    pause
    exit /b 1
)

:INSTALL_PACKAGES
:: [4]: Activate Virtual Environment and Install Requirements
echo [System] Activating .venv-gui and installing requirements...
call .venv-gui\Scripts\activate.bat

:: [5]: Upgrade PIP
python -m pip install --upgrade pip

:: [6]: Install setup\requirements.txt
if exist setup\requirements.txt (
    pip install -r setup\requirements.txt
    goto SUCCESS
) else (
    goto NO_REQ_FILE
)

:SUCCESS
echo.
echo -------------------------------------------------------
echo [Success] Setup Completed!
echo You can now run 'run_live_gui.bat' or 'run_research_gui.bat'.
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
echo [WARNING] setup\requirements.txt not found.
echo Virtual environment is ready, but no packages were installed.
pause
exit