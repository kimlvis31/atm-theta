"""Standalone read-only Live collection inspector (uses the core environment)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from live.core.inspection.command import main


if __name__ == '__main__':
    raise SystemExit(main(root=ROOT))
