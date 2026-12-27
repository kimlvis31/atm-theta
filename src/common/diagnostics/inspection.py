"""Read-only, JSON-safe inspection shared by CLI and future GUI clients."""
import json
import re
from pathlib import Path


_RUN = re.compile(r'^\d{8}T\d{6}Z-[a-f0-9]{12}$')


def inspect(root, mode, start = None, end = None):
    """Return UTC epoch-second [start,end) windows; empty data is unavailable.

    Keys: status, window, runs, metrics, incidents, resources, coverage,
    bottlenecks, comparison, health, errors. No file is created or modified.
    """
    if mode not in ('live', 'research'):
        raise ValueError('diagnostics mode must be live or research')
    from .storage import readInspection
    return readInspection(Path(root), mode, start, end)
