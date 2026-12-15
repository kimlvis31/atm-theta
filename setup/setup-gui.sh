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
if [ -d ".venv-gui" ]; then
    echo "[System] Virtual environment (.venv-gui) already exists."
    if ! .venv-gui/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
        echo "[ERROR] An existing .venv-gui must use Python 3.12."
        exit 1
    fi
else
    echo "[System] Creating virtual environment (.venv-gui)..."
    python3.12 -m venv .venv-gui
    if [ ! -d ".venv-gui" ]; then
        echo "[ERROR] Failed to create virtual environment."
        exit 1
    fi
    echo "[System] .venv-gui created successfully."
fi

#[3]: Activate and Install Packages
echo "[System] Activating .venv-gui and installing requirements..."
source .venv-gui/bin/activate

#[4]: Upgrade PIP
pip install --upgrade pip

#[5]: Install setup/requirements.txt
if [ -f "setup/requirements.txt" ]; then
    pip install -r setup/requirements.txt
    echo ""
    echo "-------------------------------------------------------"
    echo "[Success] Setup Completed! You can now run './run_live_gui.sh' or './run_research_gui.sh'."
else
    echo "[WARNING] setup/requirements.txt not found."
    echo "Virtual environment is ready, but no packages were installed."
fi