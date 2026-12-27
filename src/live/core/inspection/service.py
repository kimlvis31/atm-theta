"""Shared read-only inspection and automatic checkpoint orchestration."""

import copy
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

from .logs import inspectLogs
from .market import inspectMarket
from .paper import inspectPaper
from .runtime import inspectRuntime

_ROW_BYTES = {'kline': 132, 'depth': 156, 'aggTrade': 105, 'metric': 81}
_VERSION = 1


def _minute(value, name):
    if type(value) is not int or value < 0 or value % 60:
        raise ValueError(name + ' must be a non-negative UTC epoch second on a minute boundary.')
    return value


def _statePath(root, hourly):
    return root / 'sys' / 'data' / 'live' / 'core' / ('collection_inspection_hourly.json' if hourly else 'collection_inspection.json')


def _emptyState():
    return {'version': _VERSION, 'checkpoint': None, 'outstanding': [],
            'snapshot': None, 'lastReport': None}


def _loadState(path):
    try:
        state = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return _emptyState()
    except (OSError, ValueError, UnicodeError):
        raise ValueError('Saved inspection state is unreadable; inspect the local state file before resuming.') from None
    if (type(state) is not dict or state.get('version') != _VERSION or
            'checkpoint' not in state or
            type(state.get('outstanding')) is not list or
            (state.get('snapshot') is not None and type(state['snapshot']) is not dict) or
            (state.get('lastReport') is not None and type(state['lastReport']) is not dict)):
        raise ValueError('Saved inspection state has an unsupported schema; checkpoint was not changed.')
    if state.get('checkpoint') is not None:
        _minute(state['checkpoint'], 'Saved checkpoint')
    snapshot, report = state.get('snapshot'), state.get('lastReport')
    if snapshot and report and report.get('status') == 'ok':
        observed = snapshot.get('observedAt')
        window = report.get('window')
        market = report.get('market')
        history = market.get('history') if type(market) is dict else None
        if (type(observed) in (int, float) and math.isfinite(observed) and observed >= 0 and
                type(report.get('observedAt')) in (int, float) and observed == report['observedAt'] and
                type(window) is dict and type(window.get('end')) is int and
                type(snapshot.get('end')) is int and snapshot['end'] == window['end'] and
                type(history) is dict and history and all(type(symbol) is str for symbol in history)):
            restored = []
            for symbol, targets in sorted(history.items()):
                if type(targets) is not dict or set(targets) != set(_ROW_BYTES):
                    break
                for target in _ROW_BYTES:
                    row = targets[target]
                    first = row.get('first_open') if type(row) is dict else None
                    if type(first) is not int or first < 0:
                        break
                    restored.append([symbol, target, first])
                else:
                    continue
                break
            else:
                # Restore only a fully corroborated legacy scope, in memory.
                if snapshot.get('scope') == [row[:2] for row in restored]:
                    snapshot['scope'] = restored
    return state


@contextmanager
def _stateLock(path):
    """OS-owned nonblocking lock survives process crashes without a stale lock owner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b'\0')
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise ValueError('Another inspection is using this checkpoint; retry after it completes.') from None
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise ValueError('Another inspection is using this checkpoint; retry after it completes.') from None
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _saveState(path, state):
    """Checkpoint and last report are a single atomic document, never separate commits."""
    encoded = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    staging = path.with_suffix('.pending')
    with staging.open('w', encoding='utf-8') as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, path)


def _issue(component, code, **values):
    return {'component': component, 'code': code, **values}


def _physicalLogs(root):
    directory = root / 'logs' / 'live' / 'core'
    if not directory.is_dir():
        return None
    try:
        return sum(path.stat().st_size for path in directory.rglob('*') if path.is_file())
    except OSError:
        return None


def _snapshot(market, logs, runtime, observedAt, end, root):
    totals = {target: 0 for target in _ROW_BYTES}
    available = True
    history = market.get('history', {})
    scope = []
    for symbol, targets in sorted(history.items()):
        if type(targets) is not dict:
            available = False
            continue
        for target in _ROW_BYTES:
            row = targets.get(target)
            value = row.get('good_seconds') if type(row) is dict else None
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                available = False
            else:
                totals[target] += value
            scope.append([symbol, target, row.get('first_open') if type(row) is dict else None])
    if not history:
        available = False
    return {'observedAt': observedAt, 'end': end, 'scope': scope,
            'collection': market.get('collection'),
            'databaseIdentity': market.get('database_identity'),
            'validSeconds': totals if available else None,
            'databaseBytes': market.get('database_size_bytes'), 'logBytes': _physicalLogs(root),
            'runtime': runtime}


def _compare(snapshot, previous):
    rates = {'available': False, 'reason': 'no_comparable_snapshot', 'kips': None, 'logicalMBps': None}
    physical = {name: {'bytes': snapshot.get(key), 'deltaBytes': None, 'MBps': None}
                for name, key in (('database', 'databaseBytes'), ('logs', 'logBytes'))}
    if not previous:
        return rates, physical
    elapsed = snapshot['observedAt'] - previous.get('observedAt', snapshot['observedAt'])
    sameScope = (snapshot['scope'] == previous.get('scope') and snapshot['collection'] == previous.get('collection') and
                 snapshot.get('databaseIdentity') == previous.get('databaseIdentity'))
    if elapsed <= 0 or not sameScope:
        rates['reason'] = 'nonpositive_elapsed' if elapsed <= 0 else 'scope_changed'
        return rates, physical
    for name, key in (('database', 'databaseBytes'), ('logs', 'logBytes')):
        current, old = snapshot.get(key), previous.get(key)
        if type(current) is int and type(old) is int:
            physical[name].update(deltaBytes=current - old, MBps=(current - old) / elapsed / 1000000)
    current, old = snapshot.get('validSeconds'), previous.get('validSeconds')
    if (type(current) is not dict or type(old) is not dict or snapshot['end'] < previous.get('end', snapshot['end']) or
            any(type(old.get(target)) not in (int, float) for target in _ROW_BYTES)):
        return rates, physical
    delta = {target: current[target] - old[target] for target in _ROW_BYTES}
    if any(value < 0 for value in delta.values()):
        rates['reason'] = 'valid_seconds_decreased'
        return rates, physical
    kips = {target: value / elapsed / 1000 for target, value in delta.items()}
    rates.update(available=True, reason=None, elapsedSeconds=elapsed, validSecondsDelta=delta,
                 kips=kips, logicalMBps=sum(kips[target] * _ROW_BYTES[target] / 60000 for target in _ROW_BYTES))
    return rates, physical


def _runtimeDelta(runtime, previous):
    live = runtime.get('live', {})
    oldRuntime = previous.get('runtime', {}) if previous else {}
    oldLive = oldRuntime.get('live', {})
    elapsed = runtime.get('observedAt', 0) - oldRuntime.get('observedAt', 0)
    current, old = live.get('cpuSeconds'), oldLive.get('cpuSeconds')
    if (live.get('processIdentities') and live.get('processIdentities') == oldLive.get('processIdentities') and
            live.get('processCount') == live.get('observedProcessCount') and
            oldLive.get('processCount') == oldLive.get('observedProcessCount') and elapsed > 0 and
            type(current) in (int, float) and type(old) in (int, float) and current >= old):
        live['cpuPercent'] = (current - old) / elapsed * 100
        live['cpuPercentReason'] = None
        live['cpuIntervalSeconds'] = elapsed
        live['cpuPercentScale'] = '100_percent_per_cpu_core'


def inspectDiagnostics(root, start = None, end = None, **filters):
    """Shared read-only diagnostic supplement for hourly reports and UI clients.

    Failures cannot advance or invalidate collection checkpoints. The common
    adapter retains exact full-evidence counts before it bounds displayed rows.
    """
    try:
        from common.diagnostics.cli import inspectCompact
        return inspectCompact(root, 'live', start, end, **filters)
    except Exception as error:
        return {'status': 'unavailable', 'level': 'UNKNOWN',
                'health': {'level': 'UNKNOWN', 'reason': 'inspection_failed'},
                'errorType': type(error).__name__}


def _scan(root, start, end, state, mode, legacyPaper = True):
    issues, components = [], {}
    observedAt = time.time()
    for name, scan in (('logs', lambda: inspectLogs(root, start, end)),
                       ('market', lambda: inspectMarket(root, start, end, previous_gaps=state['outstanding']))):
        try:
            result = scan()
            if name == 'market':
                observedAt = time.time()
            # Validate the public contract here, including NaN and unexpected driver types.
            components[name] = json.loads(json.dumps(result, allow_nan=False))
            if type(components[name]) is not dict:
                raise TypeError
        except Exception as error:
            components[name] = {'status': 'error', 'complete': False}
            issues.append(_issue(name, 'read_failed', errorType=type(error).__name__))
    runtimeSnapshot = None
    try:
        from common.diagnostics.cli import runtimeSnapshot
        diagnostics = inspectDiagnostics(root, start, end)
    except Exception as error:
        diagnostics = {'status': 'unavailable', 'errorType': type(error).__name__}
    try:
        runtime = runtimeSnapshot(diagnostics) if runtimeSnapshot is not None else None
        if runtime is None:
            runtime = inspectRuntime(root)
    except Exception as error:
        runtime = {'kind': 'runtime_snapshot', 'status': 'unavailable'}
        issues.append(_issue('runtime', 'snapshot_unavailable', errorType=type(error).__name__))
    market, logs = components['market'], components['logs']
    if runtime.get('live', {}).get('mainProcessCount', 0) > 1:
        issues.append(_issue('runtime', 'multiple_live_main_processes',
                             count=runtime['live']['mainProcessCount']))
    complete = market.get('complete') is True and logs.get('coverage', {}).get('complete') is True
    for name, component in components.items():
        rows = component.get('issues', [])
        if isinstance(rows, list):
            issues.extend(dict(row, component=name) for row in rows if type(row) is dict)
    if market.get('complete') is not True:
        issues.append(_issue('market', 'incomplete_input'))
    if logs.get('coverage', {}).get('complete') is not True:
        issues.append(_issue('logs', 'incomplete_input'))
    _runtimeDelta(runtime, state.get('snapshot'))
    snapshot = _snapshot(market, logs, runtime, observedAt, end, root)
    rates, physical = _compare(snapshot, state.get('snapshot'))
    if not complete:
        rates = {'available': False, 'reason': 'incomplete_input', 'kips': None, 'logicalMBps': None}
    report = {'version': _VERSION, 'status': 'ok' if complete else 'partial', 'mode': mode,
              'observedAt': observedAt, 'window': {'start': start, 'end': end, 'endExclusive': True},
              'checkpoint': {'previous': state['checkpoint'], 'current': state['checkpoint'], 'advanced': False},
              'logs': logs, 'market': market, 'runtime': runtime, 'rates': rates,
              'physical': physical, 'issues': issues, 'hourly': market.get('hourly', [])}
    # Diagnostic availability cannot change existing collection completeness or checkpoints.
    report['diagnostics'] = diagnostics
    liveStatus = diagnostics.get('liveStatus') or {
        'status': 'unavailable',
        'coverage': {name: {'complete': False, 'reason': 'status_not_observed'} for name in ('accounts', 'analyses')},
        'semantics': 'latest observed requested-window snapshot; not current health'}
    report['live'] = {key: liveStatus[key] for key in ('status', 'coverage', 'counts', 'semantics', 'asOf') if key in liveStatus}
    report['live']['checkpointIndependent'] = True
    # Historical paper evidence is explicitly optional; general Live status does
    # not depend on starting a second monitor or scanning legacy timing logs.
    report['paper'] = {'status': 'not_requested', 'reason': 'historical_paper_disabled'}
    if legacyPaper:
        try:
            paper = json.loads(json.dumps(inspectPaper(root, start, end), allow_nan=False))
            if type(paper) is not dict:
                raise TypeError
            report['paper'] = paper
        except Exception as error:
            report['paper'] = {'status': 'unavailable', 'errorType': type(error).__name__}
    return report, snapshot, complete


def inspectCollection(root, start=None, end=None, *, hourly=False, last=False, resumeFrom=None, now=None, legacyPaper=True):
    """Inspect UTC [start,end); explicit windows never write checkpoints.

    Automatic minute and hourly modes have independent atomic states. Data gaps
    remain queued for reinspection; unavailable input never advances the
    completed checkpoint. ``last`` reads the saved report without any rescan.
    """
    root = Path(root).resolve()
    path = _statePath(root, hourly)
    if last:
        if start is not None or end is not None or resumeFrom is not None:
            raise ValueError('Last-report reads cannot include a time window.')
        return copy.deepcopy(_loadState(path).get('lastReport') or {'version': _VERSION, 'status': 'no_report'})
    currentTime = time.time() if now is None else now
    if type(currentTime) not in (int, float) or not math.isfinite(currentTime) or currentTime < 0:
        raise ValueError('Inspection clock must be a non-negative epoch time.')
    cutoff = int(currentTime // (3600 if hourly else 60)) * (3600 if hourly else 60)
    if resumeFrom is not None:
        _minute(resumeFrom, 'Initial checkpoint')
    manual = start is not None or end is not None
    if manual:
        if hourly or resumeFrom is not None:
            raise ValueError('Explicit windows cannot be combined with automatic checkpoint options.')
        end = cutoff if end is None else _minute(end, 'End')
        start = max(0, end - 3600) if start is None else _minute(start, 'Start')
        if start >= end or end > cutoff:
            raise ValueError('Inspection needs a nonempty closed-minute window with start before end.')
        state = _loadState(path)
        # Manual windows never recheck or mutate the automatic queue.
        state['outstanding'] = []
        report, _, _ = _scan(root, start, end, state, 'manual', legacyPaper = legacyPaper)
        report['rates'] = {'available': False, 'reason': 'manual_window', 'kips': None, 'logicalMBps': None}
        return report
    with _stateLock(path):
        state = _loadState(path)
        checkpoint = state['checkpoint']
        failedStart = (state.get('lastReport') or {}).get('window', {}).get('start')
        if failedStart is not None:
            _minute(failedStart, 'Previous inspection start')
        start = (checkpoint if checkpoint is not None else
                 failedStart if failedStart is not None else
                 resumeFrom if resumeFrom is not None else max(0, cutoff - 3600))
        if cutoff <= start:
            if checkpoint is not None and state.get('lastReport'):
                report = copy.deepcopy(state['lastReport'])
                report['cached'] = True
                report['checkpoint']['advanced'] = False
                return report
            raise ValueError('No completed interval is available after the initial checkpoint.')
        report, snapshot, complete = _scan(root, start, cutoff, state, 'hourly' if hourly else 'automatic', legacyPaper = legacyPaper)
        candidate = copy.deepcopy(state)
        if complete:
            candidate['checkpoint'] = max(checkpoint or 0, cutoff)
            candidate['outstanding'] = report['market'].get('outstanding_gaps', [])
            candidate['snapshot'] = snapshot
            report['checkpoint'].update(current=candidate['checkpoint'], advanced=True)
        candidate['lastReport'] = report
        try:
            _saveState(path, candidate)
        except (OSError, ValueError, TypeError) as error:
            report['status'] = 'partial'
            report['checkpoint'].update(current=checkpoint, advanced=False)
            report['issues'].append(_issue('state', 'save_failed', errorType=type(error).__name__))
        return report
