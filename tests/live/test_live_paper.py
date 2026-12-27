"""Read-only local selection helpers retained for offline migration tools.

The former opt-in live provisioning, resume and dedicated monitor drivers are retired.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs/live/core/collection50_20261214_2321"


def selection():
    with (LOG_DIR / 'selection.jsonl').open(encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    summaries = [item for item in records if item.get('event') == 'selection_summary']
    records = [item for item in records if item.get('event') == 'selection']
    if len(records) != 50 or len(summaries) != 1:
        raise ValueError('Expected the fixed 50-symbol selection')
    if {item.get('rank') for item in records} != set(range(1, 51)):
        raise ValueError('Selection ranks are invalid')
    symbols = [item['symbol'] for item in sorted(records, key=lambda item: item['rank'])]
    if summaries[0].get('symbols') != symbols:
        raise ValueError('Selection summary differs from ranked selection')
    if len(set(symbols)) != 50 or any(not isinstance(symbol, str) or
            not 0 < len(symbol) <= 64 or not symbol.isascii() or
            not symbol.isalnum() for symbol in symbols):
        raise ValueError('Selection symbols are invalid')
    return symbols


def log_bytes():
    total = sum(path.stat().st_size for path in (ROOT / 'logs').rglob('*') if path.is_file())
    if total >= 20_000_000_000:
        raise RuntimeError('20 GB log ceiling reached; no deletion or shutdown attempted')
    return total
