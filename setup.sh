#!/bin/bash

echo "[System] Starting Environment Setup..."

#[1]: Check Python
if ! command -v python3.12 &> /dev/null
then
    echo "[ERROR] Python 3.12 could not be found. Please install Python 3.12."
    exit 1
fi

#[2]: Check Virtual Environment and Create
if [ -d ".venv" ]; then
    echo "[System] Virtual environment (.venv) already exists."
    if ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
        echo "[ERROR] An existing .venv must use Python 3.12."
        exit 1
    fi
else
    echo "[System] Creating virtual environment (.venv)..."
    python3.12 -m venv .venv
    if [ ! -d ".venv" ]; then
        echo "[ERROR] Failed to create virtual environment."
        exit 1
    fi
    echo "[System] .venv created successfully."
fi

#[3]: Activate and Install Packages
echo "[System] Activating .venv and installing requirements..."
source .venv/bin/activate

#[4]: Upgrade PIP
pip install --upgrade pip

#[5]: Install requirements.txt
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    echo ""
    echo "-------------------------------------------------------"
    echo "[Success] Setup Completed! Now you can run './run.sh'"
else
    echo "[WARNING] requirements.txt not found."
    echo "Virtual environment is ready, but no packages were installed."
fi