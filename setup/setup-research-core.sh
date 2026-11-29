#!/bin/bash
CDPATH= cd -- "$(dirname -- "$0")/.." || exit 1

echo "[System] Starting Environment Setup..."

#[1]: Check Python
if ! command -v python3.12 &> /dev/null
then
    echo "[ERROR] Python 3.12 could not be found. Please install Python 3.12."
    exit 1
fi

#[2]: Check Virtual Environment and Create
if [ -d ".venv-research-core" ]; then
    echo "[System] Virtual environment (.venv-research-core) already exists."
    if ! .venv-research-core/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
        echo "[ERROR] An existing .venv-research-core must use Python 3.12."
        exit 1
    fi
else
    echo "[System] Creating virtual environment (.venv-research-core)..."
    python3.12 -m venv .venv-research-core
    if [ ! -d ".venv-research-core" ]; then
        echo "[ERROR] Failed to create virtual environment."
        exit 1
    fi
    echo "[System] .venv-research-core created successfully."
fi

#[3]: Activate and Install Packages
echo "[System] Activating .venv-research-core and installing requirements..."
source .venv-research-core/bin/activate

#[4]: Upgrade PIP
pip install --upgrade pip

#[5]: Install setup/requirements.txt
if [ -f "setup/requirements.txt" ]; then
    pip install -r setup/requirements.txt
    echo ""
    echo "-------------------------------------------------------"
    echo "[Success] Setup Completed! Now you can run './run_research_core.sh'"
else
    echo "[WARNING] setup/requirements.txt not found."
    echo "Virtual environment is ready, but no packages were installed."
fi