"""Read-only local evidence for the separately launched live trade test monitor.

No engine, IPC, exchange, activation file, asset table or order table is opened.
Account activation must be established separately with official getLiveStatus;
ordinary diagnostics deliberately do not publish account ACTIVE/INACTIVE.
"""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time


SYMBOLS = ("XRPUSDT", "RKLBUSDT")
_ACCOUNT = "MyAccount"
_RUN = re.compile(r"\d{8}T\d{6}Z-[a-f0-9]{12}")
_SYMBOL = re.compile(r"[^\W]{2,256}", re.UNICODE)
_POSITION_COLUMNS = (
    "symbol", "tradeStatus", "reduceOnly", "stopTradeOnFSL",
    "stopTradeOnUnknownTrade", "currencyAnalysisCode", "tradeConfigurationCode",
    "assumedRatio", "maxAllocatedBalance", "leverage", "isolated",
)
# This is the official full inspector, isolated to avoid changing the caller's
# import path. -B prevents Python bytecode writes. Arguments never contain secrets.
_INSPECT = (
    "import json,sys;from pathlib import Path;"
    "root=Path(sys.argv[1]);sys.path.insert(0,str(root/'src'));"
    "from common.diagnostics import inspect;"
    "report=inspect(root,'live',float(sys.argv[2]),float(sys.argv[3]));"
    "print(json.dumps(report,allow_nan=False))"
)


class EvidenceError(RuntimeError):
    """Unavailable or ambiguous evidence; messages contain no private values."""


def _require(condition, message):
    if not condition:
        raise EvidenceError(message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _runtime(root):
    """Find the single existing repository MAIN without opening IPC or sockets."""
    try:
        import psutil
    except ImportError:
        raise EvidenceError("Local process inspection is unavailable") from None
    expected = (root / "src/live/core/main.py").resolve()
    candidates = []
    try:
        for process in psutil.process_iter():
            try:
                command = process.cmdline()
                for argument in command[1:]:
                    if argument.startswith("-"):
                        continue
                    script = Path(argument)
                    if not script.is_absolute():
                        script = Path(process.cwd()) / script
                    if script.resolve() == expected:
                        candidates.append(process)
                    break
            except (psutil.Error, OSError, ValueError):
                continue
        _require(len(candidates) == 1, "Exactly one repository Live MAIN is required")
        process = candidates[0]
        created = process.create_time()
        _require(process.is_running() and _number(created), "Live MAIN is unavailable")
        return psutil, process, created
    except EvidenceError:
        raise
    except Exception:
        raise EvidenceError("Local process inspection failed") from None


def _report(root, start, end):
    try:
        completed = subprocess.run(
            [sys.executable, "-B", "-c", _INSPECT, str(root), str(start), str(end)],
            cwd=str(root), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, encoding="utf-8", errors="strict",
            timeout=30, check=False,
        )
        _require(completed.returncode == 0, "Official diagnostic inspection failed")
        report = json.loads(completed.stdout)
        _require(type(report) is dict, "Official diagnostic report is invalid")
        return report
    except EvidenceError:
        raise
    except Exception:
        raise EvidenceError("Official diagnostic inspection is unavailable") from None


def _coverage(live, now, created):
    _require(type(live) is dict and live.get("status") == "available"
             and not live.get("truncated"), "Complete live diagnostics are required")
    coverage = live.get("coverage")
    _require(type(coverage) is dict, "Diagnostic coverage is unavailable")
    identities = []
    for name in ("accounts", "analyses"):
        row = coverage.get(name)
        _require(type(row) is dict and row.get("status") == "available"
                 and row.get("complete") is True and not row.get("reason")
                 and not row.get("clockChanged") and row.get("omittedRows") == 0,
                 "Fresh complete diagnostic coverage is required")
        observed, run = row.get("observedUtc"), row.get("run")
        _require(_number(observed) and max(created, now - 90) <= observed <= now,
                 "Diagnostic snapshot is stale or outside the current runtime")
        _require(type(run) is str and _RUN.fullmatch(run) is not None,
                 "Diagnostic run identity is invalid")
        identities.append((run, observed))
    # The official accumulator exposes observedUtc rather than the snapshot token.
    # TradeManager publishes both sections with one observedUtc and snapshot token.
    _require(identities[0] == identities[1], "Account and analysis snapshots differ")
    return identities[0]


def _collector(root, run, psutil, process, created):
    try:
        path = root / "logs/live/diagnostics" / run / "metadata.json"
        with path.open("r", encoding="utf-8") as stream:
            metadata = json.load(stream)
        _require(type(metadata) is dict and metadata.get("schema") == 1
                 and metadata.get("mode") == "live" and metadata.get("run") == run
                 and metadata.get("status") == "running",
                 "Diagnostic collector metadata is invalid")
        pid, owner_created = metadata.get("ownerPid"), metadata.get("ownerCreated")
        _require(type(pid) is int and pid > 0 and _number(owner_created),
                 "Diagnostic collector identity is unavailable")
        collector = psutil.Process(pid)
        _require(process.is_running() and abs(process.create_time() - created) < 0.1
                 and collector.is_running()
                 and abs(collector.create_time() - owner_created) < 0.1
                 and owner_created >= created
                 and process.pid in {parent.pid for parent in collector.parents()},
                 "Diagnostics do not match the existing Live MAIN")
    except EvidenceError:
        raise
    except Exception:
        raise EvidenceError("Diagnostic collector verification failed") from None


def _analyses(live, now):
    rows = live.get("analyses")
    _require(type(rows) is list and all(type(row) is dict for row in rows),
             "Analysis diagnostics are invalid")
    result = {}
    for symbol in SYMBOLS:
        matching = [row for row in rows if row.get("symbol") == symbol]
        _require(len(matching) == 1, "Each intended symbol requires one existing analysis")
        row = matching[0]
        code, received, output = row.get("code"), row.get("lastReceived"), row.get("latestOutputTimestamp")
        _require(type(code) is str and bool(code) and len(code) <= 96,
                 "Existing analysis code is invalid")
        _require(row.get("chronologicalStatus") == "current"
                 and _number(received) and _number(output) and received == output
                 and now - 180 <= output <= now,
                 "Existing analysis output is not current")
        result[symbol] = code
    _require(len(set(result.values())) == len(SYMBOLS), "Existing analysis identities overlap")
    return result


def _settings(root):
    """Read public position configuration only, in one read-only transaction."""
    path = root / "sys/data/live/core/tm/atmTheta_accounts.db"
    _require(path.is_file(), "Account settings database is unavailable")
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only=ON")
            connection.execute("BEGIN")
            descriptions = connection.execute(
                "SELECT localID,accountType,positionsTableName FROM accountDescriptions "
                "WHERE lower(localID)=lower(?)", (_ACCOUNT,),
            ).fetchall()
            _require(len(descriptions) <= 1, "Target account identity is ambiguous")
            if not descriptions:
                return False, {}
            description = descriptions[0]
            _require(description["localID"] == _ACCOUNT and description["accountType"] == "ACTUAL"
                     and description["positionsTableName"] == "apt_MyAccount",
                     "Target account is not verified ACTUAL")
            rows = connection.execute(
                'SELECT ' + ','.join(_POSITION_COLUMNS) + ' FROM "apt_MyAccount"'
            ).fetchall()
            result = {}
            for row in rows:
                symbol = row["symbol"]
                _require(type(symbol) is str and _SYMBOL.fullmatch(symbol) is not None
                         and symbol not in result and row["tradeStatus"] in (0, 1),
                         "Stored position settings are invalid or ambiguous")
                result[symbol] = dict(row)
            return True, result
    except EvidenceError:
        raise
    except Exception:
        raise EvidenceError("Read-only account settings inspection failed") from None


def snapshot(root: Path, *, now=None) -> dict:
    """Return one verified runtime snapshot, or raise a sanitized EvidenceError.

    account is the public ordinary diagnostic row for the sole ACTUAL target, or
    None before registration. It contains no activation status or quantities.
    settings includes all that target's public persisted position settings so the
    caller can detect connections or enabled symbols beyond the intended two.
    analyses maps each intended symbol to its single current existing CA code.
    The caller must obtain ACTIVE and exchange state through its separate module.
    """
    root = Path(root).resolve()
    observed_now = time.time() if now is None else now
    _require(_number(observed_now) and observed_now >= 0, "Observation time is invalid")
    psutil, process, created = _runtime(root)
    report = _report(root, max(created, observed_now - 180), observed_now)
    live = report.get("liveStatus")
    run, observed = _coverage(live, observed_now, created)
    _collector(root, run, psutil, process, created)
    analyses = _analyses(live, observed_now)
    registered, settings = _settings(root)
    rows = live.get("accounts")
    _require(type(rows) is list and all(type(row) is dict for row in rows),
             "Account diagnostics are invalid")
    worker = "a" + hashlib.blake2s(("account\0" + _ACCOUNT).encode("utf-8"), digest_size=12).hexdigest()
    matching = [row for row in rows if row.get("worker") == worker]
    _require(len(matching) == int(registered), "Stored and diagnostic account registration differs")
    account = matching[0] if matching else None
    if account is not None:
        _require(account.get("virtual") is False and type(account.get("tradeStatus")) is bool
                 and type(account.get("positions")) is dict
                 and account.get("omittedSymbolCount") == 0,
                 "Complete ACTUAL target diagnostics are required")
    # Recheck process ownership after reading both stores, catching MAIN restarts.
    _collector(root, run, psutil, process, created)
    final_now = time.time() if now is None else observed_now
    _coverage(live, final_now, created)
    _analyses(live, final_now)
    return {"observedUtc": observed, "run": run, "account": account,
            "analyses": analyses, "settings": settings}
