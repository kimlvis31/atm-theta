"""Read-only schedule extraction for the offline inference benchmark."""

from __future__ import annotations

import json
import re
from pathlib import Path


_MODEL_RE = re.compile(r"ATM_PAPER_FIXTURE_[A-Z0-9_]+")
_EXPECTED_SYMBOLS = 50


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _safe_repo_path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Path is outside repository: {value}")
    if not resolved.is_file():
        raise ValueError(f"Not a file: {value}")
    return resolved


def _model_codes(value) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "nnCode" or "NeuralNetworkCode" in key or "neuralNetworkCode" in key:
                if isinstance(child, str) and _MODEL_RE.fullmatch(child):
                    found.add(child)
            found.update(_model_codes(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_model_codes(child))
    return found


def _configuration_model(root: Path, configuration_code: str) -> str:
    if not re.fullmatch(r"PAPER_A\d{2}", configuration_code):
        raise ValueError(f"Unexpected configuration code: {configuration_code}")
    path = _safe_repo_path(
        root / "sys" / "data" / "live" / "core" / "tm" / "cac" / f"{configuration_code}.cac",
        root,
    )
    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    codes = _model_codes(config)
    if len(codes) != 1:
        raise ValueError(f"{configuration_code} must resolve to exactly one fixture model; found {sorted(codes)}")
    return next(iter(codes))


def _older_arrivals(row: dict) -> list[int]:
    values = [row.get("paperPrevReceived_ns"), row.get("paperEarlierReceived_ns")]
    flattened: list[int] = []
    for value in values:
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, (int, float)) and item > 0:
                flattened.append(int(item))
    return flattened


def loadSchedule(monitorPath: str | Path, rounds: int, endBar: int | None = None) -> dict:
    """Load the newest `rounds` complete, clean 50-symbol frames from a monitor log."""
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds <= 0:
        raise ValueError("rounds must be a positive integer")
    root = _repo_root()
    path = _safe_repo_path(monitorPath, root)
    samples: list[dict] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("event") == "paper_monitor_sample" and record.get("missing_samples") == 0:
                samples.append(record)

    frames_by_bar: dict[int, dict] = {}
    placements_by_bar: dict[int, dict[str, tuple[int, str]]] = {}
    for sample in samples:
        rows = sample.get("analysis")
        if not isinstance(rows, list) or len(rows) != _EXPECTED_SYMBOLS:
            continue
        frame_rows: dict[str, dict] = {}
        for row in rows:
            if not isinstance(row, dict):
                break
            symbol, config = row.get("symbol"), row.get("configurationCode")
            bar, received = row.get("lastReceived"), row.get("paperReceived_ns")
            if (not isinstance(symbol, str) or not isinstance(config, str)
                    or not isinstance(bar, int) or bar <= 0
                    or not isinstance(received, (int, float)) or received <= 0
                    or row.get("nnaReady") is not True
                    or row.get("chronologicalStatus") != "current"
                    or row.get("status") not in {"ANALYZING", "WAITINGANALYSIS", "READY"}
                    or not isinstance(row.get("barCloseToReceive_ms"), (int, float))
                    or float(row["barCloseToReceive_ms"]) < 0):
                break
            older = _older_arrivals(row)
            if len(older) < 2 or any(value >= int(received) for value in older):
                break
            if symbol in frame_rows:
                break
            frame_rows[symbol] = row
        if len(frame_rows) != _EXPECTED_SYMBOLS:
            continue
        bars = {row["lastReceived"] for row in frame_rows.values()}
        if len(bars) != 1:
            continue
        arrivals = {symbol: float(row["paperReceived_ns"]) for symbol, row in frame_rows.items()}
        earliest = min(arrivals.values())
        spread_ms = (max(arrivals.values()) - earliest) / 1_000_000
        if spread_ms > 10_000:
            continue
        bar = next(iter(bars))
        frames_by_bar[bar] = {
            "bar": bar,
            "offset_ms": {symbol: (arrival - earliest) / 1_000_000 for symbol, arrival in arrivals.items()},
            "spread_ms": spread_ms,
        }
        placements_by_bar[bar] = {
            symbol: (int(row["analyzer"].removeprefix("ANALYZER")), row["configurationCode"])
            for symbol, row in frame_rows.items()
        }

    selected = sorted(frames_by_bar.values(), key=lambda frame: frame["bar"])[-rounds:]
    if len(selected) != rounds:
        raise ValueError(f"Requested {rounds} clean complete frames; found {len(selected)}")
    if not selected:
        raise ValueError("No complete frames found")
    if endBar is not None:
        if not isinstance(endBar, int) or isinstance(endBar, bool):
            raise ValueError("endBar must be an integer epoch")
        selected = [frame for frame in sorted(frames_by_bar.values(), key=lambda frame: frame["bar"]) if frame["bar"] <= endBar][-rounds:]
        if len(selected) != rounds:
            raise ValueError(f"Requested {rounds} clean frames through bar {endBar}; found {len(selected)}")
    # Placement comes from the latest sample containing all 50 configured symbols.
    placement = None
    for record in reversed(samples):
        rows = record.get("analysis", [])
        if len(rows) == _EXPECTED_SYMBOLS and all(isinstance(r, dict) and r.get("configurationCode") for r in rows):
            placement = rows
            break
    if placement is None:
        raise ValueError("No latest 50-symbol placement found")
    assignments = []
    for row in placement:
        analyzer = row.get("analyzer")
        if not isinstance(analyzer, str) or not analyzer.startswith("ANALYZER"):
            raise ValueError(f"Invalid analyzer placement: {analyzer!r}")
        config = row["configurationCode"]
        assignments.append({
            "analyzer": int(analyzer.removeprefix("ANALYZER")),
            "symbol": row["symbol"],
            "configurationCode": config,
            "modelCode": _configuration_model(root, config),
        })
    if len(assignments) != 50 or len({a["symbol"] for a in assignments}) != 50:
        raise ValueError("Latest placement is not 50 unique symbols")
    analyzer_counts = {analyzer: sum(a["analyzer"] == analyzer for a in assignments) for analyzer in range(10)}
    if analyzer_counts != {analyzer: 5 for analyzer in range(10)}:
        raise ValueError(f"Expected five symbols on each analyzer 0..9; found {analyzer_counts}")
    model_counts = {suffix: sum(a["modelCode"].endswith(suffix) for a in assignments) for suffix in ("_CPU", "_CUDA")}
    if model_counts != {"_CPU": 5, "_CUDA": 45}:
        raise ValueError(f"Expected 5 CPU and 45 CUDA placements; found {model_counts}")
    latest_placement = {
        row["symbol"]: (int(row["analyzer"].removeprefix("ANALYZER")), row["configurationCode"])
        for row in placement
    }
    if placements_by_bar.get(selected[-1]["bar"]) != latest_placement:
        raise ValueError("Latest clean frame does not match the latest 50-symbol placement")
    return {"assignments": assignments, "frames": selected}
