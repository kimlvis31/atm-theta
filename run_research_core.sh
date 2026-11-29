#!/bin/bash
CDPATH= cd -- "$(dirname -- "$0")" || exit 1

if [ ! -f "src/research/core/main.py" ]; then
    echo "[ERROR] Entry point not found: src/research/core/main.py" >&2
    exit 1
fi

if [ ! -x ".venv-research-core/bin/python" ]; then
    echo "[ERROR] Virtual environment not found: .venv-research-core" >&2
    echo "Please run './setup/setup-research-core.sh' first." >&2
    exit 1
fi

echo "[System] Activating virtual environment..."
source ".venv-research-core/bin/activate" || exit 1
export QT_QPA_PLATFORM=xcb
echo "[System] Starting AutoTradeMachine_Theta Research Core..."
".venv-research-core/bin/python" "src/research/core/main.py"
app_exit=$?
echo "[System] Program Terminated. Press Enter Key To Exit."
read -r
exit "$app_exit"
