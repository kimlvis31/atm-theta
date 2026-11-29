#!/bin/bash
CDPATH= cd -- "$(dirname -- "$0")" || exit 1

if [ ! -f "src/research/gui/main.py" ]; then
    echo "[ERROR] Entry point not found: src/research/gui/main.py" >&2
    exit 1
fi

if [ ! -x ".venv-research-gui/bin/python" ]; then
    echo "[ERROR] Virtual environment not found: .venv-research-gui" >&2
    echo "Please run './setup/setup-research-gui.sh' first." >&2
    exit 1
fi

echo "[System] Activating virtual environment..."
source ".venv-research-gui/bin/activate" || exit 1
export QT_QPA_PLATFORM=xcb
echo "[System] Starting AutoTradeMachine_Theta Research GUI..."
".venv-research-gui/bin/python" "src/research/gui/main.py"
app_exit=$?
echo "[System] Program Terminated. Press Enter Key To Exit."
read -r
exit "$app_exit"
