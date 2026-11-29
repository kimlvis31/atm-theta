#!/bin/bash
CDPATH= cd -- "$(dirname -- "$0")" || exit 1

if [ ! -f "src/live/core/main.py" ]; then
    echo "[ERROR] Entry point not found: src/live/core/main.py" >&2
    exit 1
fi

if [ ! -x ".venv-live-core/bin/python" ]; then
    echo "[ERROR] Virtual environment not found: .venv-live-core" >&2
    echo "Please run './setup/setup-live-core.sh' first." >&2
    exit 1
fi

echo "[System] Activating virtual environment..."
source ".venv-live-core/bin/activate" || exit 1
export QT_QPA_PLATFORM=xcb
echo "[System] Starting AutoTradeMachine_Theta Live Core..."
".venv-live-core/bin/python" "src/live/core/main.py"
app_exit=$?
echo "[System] Program Terminated. Press Enter Key To Exit."
read -r
exit "$app_exit"
