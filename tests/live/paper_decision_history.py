"""Read-only, bounded paper decision evidence. No strategy/account code is imported."""

from array import array
from collections import Counter, OrderedDict
from contextlib import closing
from datetime import datetime, timedelta, timezone
import gzip
from common.logs.archive import open_binary, paths_for, source_stat
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat as file_stat
import threading


_ACCOUNTS = tuple('ATM_PAPER_%02d' % value for value in range(1, 5))
_KST = timezone(timedelta(hours=9))
_NAME = re.compile(r'^(\d{4}-\d{2}-\d{2})(?:\.(\d+))?(?:\.(?:trace|abnormal))?\.log(?:\.(?:gz|zst))?$')
_SYMBOL = re.compile(r'[A-Z0-9_]{2,40}')
_TIMING = re.compile(r'\bPaperDecisionTiming account=(ATM_PAPER_0[1-4]) data=')
_IDENTITY = re.compile(r'\b(?:Local\s+ID|localID|account(?:\s+ID)?)\s*[:=]\s*[\'\"]?([A-Za-z0-9_-]+)', re.I)
_PHASES = ('tm_to_queue', 'timer_wait', 'timer_late', 'prior_accounts', 'snapshot',
           'update', 'handle_to_pop', 'pop_to_strategy', 'strategy', 'total')
_CACHE = OrderedDict()
_LOCK = threading.RLock()
_MAX_FILES = 64
_MAX_EVENTS = 150000
_MAX_BYTES = 512 * 1024 * 1024
_MAX_SCAN_BYTES = 2 * 1024 * 1024 * 1024
_MAX_DECISIONS = 2000000
_MAX_LINE = 1024 * 1024
_MAX_INCIDENTS = 200
_FILL_LIMIT = 250000
_FILL_PAGE = 64
_OMISSION_REASONS = frozenset(('missing_configuration', 'expired_missing_close', 'expired_price', 'expired_time',
                              'missing_timing', 'missing_round', 'queued_after_round_start', 'invalid_chronology'))
_OMISSION_FIELDS = ('deviation', 'delay_ms', 'queued_after_start_ms')
_OLD_OVERLAP = 300
_BOUND_BYTES = 64 * 1024


def _measurement():
    return {'count': 0, 'sampled': 0, 'records': 0, 'invalid_rows': 0, 'values': [array('d') for _ in range(11)],
            'slowest': [None]*11, 'maxima': [-1]*11}


def _measure(target, event):
    row = event['row']
    values = [*row[3:], row[12]-row[4]]
    target['count'] += 1
    target['sampled'] += row[2]
    for index, value in enumerate(values):
        target['values'][index].append(value/1e6)
        if value > target['maxima'][index]:
            target['maxima'][index] = value
            target['slowest'][index] = {'symbol': row[0], 'time': event['time'], 'open_time': row[1]}


def _measurementStatistics(values, slowest):
    ordered = sorted(values)
    return {'count': len(ordered), 'mean_ms': sum(ordered)/len(ordered) if ordered else None,
            'p95_ms': ordered[math.ceil(len(ordered)*.95)-1] if ordered else None,
            'max_ms': ordered[-1] if ordered else None, 'slowest': slowest}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _epoch(record):
    stamp = datetime.fromisoformat(record['timestamp'])
    value = stamp.timestamp()
    if stamp.tzinfo is None or not math.isfinite(value):
        raise ValueError('timezone required')
    return value


def _sourceKey(record, cache):
    process, module, pid = record['process'], record.get('module', ''), record.get('pid')
    if not isinstance(process, str) or not isinstance(module, str):
        raise ValueError('invalid fields')
    # Keep only the digest in persistent continuation state. The small transient
    # cache avoids JSON encoding/hashing the same valid logger source per line.
    source = (process, pid, module) if type(pid) is int else None
    if source is not None and source in cache:
        return cache[source]
    key = hashlib.sha256(json.dumps([process, pid, module], default=str).encode()).digest()
    if source is not None:
        if len(cache) >= 128:
            cache.clear()
        cache[source] = key
    return key


def _category(process, module, text, level):
    lower = text.lower()
    if module == 'common.neural_networks.inference_service' or 'inference service' in lower:
        component = 'inference'
    elif (process.startswith('ANALYZER') and process[8:].isdecimal()) or 'analyzer process' in lower:
        component = 'analyzer'
    elif process == 'TRADEMANAGER':
        component = 'trade_manager'
    elif process == 'MAIN' and 'core startup or main loop failed' in lower:
        component = 'core'
    else:
        return None
    # These exact source-defined messages describe normal pre-order validation,
    # including INFO zero-quantity skips. Their word "Failed" is not an exception.
    if process == 'TRADEMANAGER':
        if 'a trade handler failed quantity test and will be discarded.' in lower:
            return 'trade_handler_quantity_rejected'
        if 'a trade handler failed server filter test and will be discarded.' in lower:
            return 'trade_handler_server_filter_rejected'
    if 'paper test analysis result processing was slow' in lower:
        return 'analysis_processing_slow'
    if 'paper test trade handler processing was slow' in lower:
        return 'trade_handler_processing_slow'
    if 'paperdecisiontiming checkpoint failed' in lower:
        return 'timing_checkpoint_error'
    if re.search(r'process failed|exited(?: with code| during)|crash|fatal|core startup or main loop failed', lower):
        return component + '_crash'
    if level in ('ERROR', 'CRITICAL') or re.search(r'exception|traceback|\bfailed\b|unexpected error', lower):
        return component + '_error'
    return None


def _parse(record, pending, stamp=None, key=None):
    if stamp is None:
        stamp = _epoch(record)
    text, process = record['message'], record['process']
    module = record.get('module', '')
    if not all(isinstance(value, str) for value in (text, process, module)):
        raise ValueError('invalid fields')
    if key is None:
        key = _sourceKey(record, {})
    continuation = re.match(r'\s*(?:\*|Traceback|File |\w*(?:Error|Exception):)', text)
    identity = _IDENTITY.search(text) if continuation else None
    account = identity[1] if identity else None
    previous = pending.get(key)
    if continuation:
        if previous is not None and 0 <= stamp-previous['time'] <= 2:
            if account:
                if account not in _ACCOUNTS:
                    previous['excluded'] = True
                else:
                    previous['account'] = account
            if previous['category'].endswith('_slow'):
                match = re.search(r'\bSlowest Symbol:\s*([A-Z0-9_]{2,40})\b', text)
                if match:
                    previous['symbol'] = match[1]
                match = re.search(r'(?<!Slowest )\bElapsed \[ms\]:\s*([0-9.]+)', text)
                if match:
                    try:
                        value = float(match[1])
                        if _number(value):
                            previous['elapsed_ms'] = value
                    except ValueError:
                        pass
                for label, name in (('Queue Depth Before', 'queue_before'), ('Queue Depth After', 'queue_after'),
                                    ('Results Processed', 'results_processed'), ('Positions Visited', 'positions_visited')):
                    match = re.search(re.escape(label)+r':\s*(\d{1,9})\b', text)
                    if match:
                        previous[name] = int(match[1])
        return []
    pending.pop(key, None)
    timing = _TIMING.search(text)
    if timing and process == 'TRADEMANAGER':
        account = timing[1]
        payload = json.loads(text[timing.end():])
        if (not isinstance(payload, dict) or type(payload.get('version')) is not int or
                payload['version'] != 1 or payload.get('unit') != 'ns' or
                not isinstance(payload.get('rows'), list)):
            raise ValueError('unsupported timing payload')
        # A diagnostics-only round must not increase the historical timing count.
        events = ([{'time': stamp, 'account': account, 'kind': 'record'}]
                  if payload['rows'] or 'omissions' not in payload else [])
        for row in payload['rows']:
            if (not isinstance(row, list) or len(row) != 13 or not isinstance(row[0], str) or
                    not _SYMBOL.fullmatch(row[0]) or not _number(row[1]) or type(row[2]) is not bool or
                    not all(type(value) is int and 0 <= value <= 2**63-1 for value in row[3:]) or
                    sum(row[3:12]) != row[12]):
                events.append({'time': stamp, 'account': account, 'kind': 'invalid_row'})
                continue
            # Only fixed-position, scalar allowlisted evidence enters the cache.
            events.append({'time': stamp, 'account': account, 'kind': 'decision', 'row': tuple(row)})
        omissions = payload.get('omissions')
        if omissions is not None:
            if (account == _ACCOUNTS[3] or not isinstance(omissions, dict) or
                    not isinstance(omissions.get('counts'), dict) or
                    not isinstance(omissions.get('evidence'), list) or len(omissions['evidence']) > 8 or
                    type(omissions.get('omitted')) is not int or omissions['omitted'] < 0):
                raise ValueError('invalid omission payload')
            counters = omissions['counts']
            if any(reason not in _OMISSION_REASONS or type(value) is not int or value <= 0
                   for reason, value in counters.items()):
                raise ValueError('invalid omission counter')
            evidence = []
            for item in omissions['evidence']:
                if (not isinstance(item, dict) or not isinstance(item.get('symbol'), str) or
                        not _SYMBOL.fullmatch(item['symbol']) or not _number(item.get('openTime')) or
                        item.get('reason') not in counters):
                    raise ValueError('invalid omission evidence')
                clean = {name: item[name] for name in ('symbol', 'openTime', 'reason')}
                for name in _OMISSION_FIELDS:
                    if name in item:
                        value = item[name]
                        if type(value) not in (int, float) or not math.isfinite(value):
                            raise ValueError('invalid omission value')
                        clean[name] = value
                evidence.append(clean)
            events.append({'time': stamp, 'account': account, 'kind': 'omissions',
                           'counts': counters, 'evidence': evidence, 'omitted': omissions['omitted']})
        return events
    identity = _IDENTITY.search(text)
    account = identity[1] if identity else None
    if account is not None and account not in _ACCOUNTS:
        return []
    # Account/order diagnostics cannot safely become shared-process incidents.
    if account is None and re.search(r'\baccount\b|\border\b|listenkey|user.?stream', text, re.I):
        return []
    category = _category(process, module, text, record.get('level'))
    if category is None:
        return []
    event = {'time': stamp, 'kind': 'validation_rejection' if category.endswith('_rejected') else 'incident',
             'category': category}
    if account is not None:
        event['account'] = account
    pending[key] = event
    # Bound independent continuation sources even if a log contains forged pids.
    while len(pending) > 128:
        pending.pop(next(iter(pending)))
    return [event]


def _read(path, start, end, budget):
    stat = path.stat()
    compressed = path.name.endswith(('.gz', '.zst'))
    source = source_stat(path)
    identity = (str(path.parent.resolve()), source.st_dev, source.st_ino)
    if not stat.st_ino:
        identity += (path.name,)
    signature = (stat.st_size, stat.st_mtime_ns, compressed)
    state = _CACHE.get(identity)
    if state and state['signature'] == signature and state['start'] == start and state['end'] == end and not state['limited']:
        _CACHE.move_to_end(identity)
        return state, True
    reset = (state is None or compressed or start != state['start'] or end != state['end'] or
             stat.st_size < state['offset'] or
             (stat.st_size == state['signature'][0] and signature != state['signature']))
    if reset:
        previous = state
        state = dict(signature=signature, identity=identity, offset=0, events=[], pending={}, invalid=0,
                     oversized=0, partial=False, omitted=0, start=start, end=end,
                     future=None, limited=False, measurements={}, measured=0,
                     observed_start=None, observed_end=None)
        if previous is not None:
            previous.clear()
            previous.update(state)
            state = previous
    state.update(start=start, end=end, limited=False)
    retained = {event['_offset'] for event in state['events']}
    source_keys = {}
    with open_binary(path, opener = gzip.open if path.name.endswith('.gz') else open) as stream:
        try:
            opened = os.fstat(stream.fileno())
        except (AttributeError, OSError):
            opened = None
        if opened is not None and (opened.st_dev, opened.st_ino) != (stat.st_dev, stat.st_ino):
            raise OSError('rotation during open')
        if not compressed:
            stream.seek(state['offset'])
        while budget[0] > 0:
            offset = state['offset']
            line = stream.readline(min(_MAX_LINE+1, budget[0]+1))
            if not line:
                state['partial'] = False
                break
            budget[0] -= len(line)
            if budget[0] < 0:
                state['limited'] = True
                break
            if len(line) > _MAX_LINE:
                state['oversized'] += 1
                consumed = len(line)
                while line and not line.endswith(b'\n') and budget[0] > 0:
                    line = stream.readline(min(_MAX_LINE+1, budget[0]+1))
                    budget[0] -= len(line)
                    consumed += len(line)
                if line and not line.endswith(b'\n'):
                    state['limited'] = True
                    break
                state['offset'] = offset+consumed
                continue
            if not line.endswith(b'\n'):
                state['partial'] = True
                state['offset'] = offset
                break
            state['offset'] = offset+len(line)
            if not (b'TRADEMANAGER' in line or b'ANALYZER' in line or b'inference_service' in line or
                    b'Inference service' in line or b'Core startup or main loop failed' in line):
                continue
            # Literal byte searches run in C. Newline/tab JSON escapes do not
            # obscure diagnostic keywords; unicode escapes can, so decode those.
            lower = line.lower()
            evidence = (b'paperdecisiontiming' in lower or b'slow' in lower or b'failed' in lower or
                        b'error' in lower or b'critical' in lower or b'exception' in lower or
                        b'traceback' in lower or b'crash' in lower or b'fatal' in lower or
                        b'exited' in lower or b'*' in lower or b'file ' in lower or b'\\u' in line)
            if not state['pending'] and not evidence:
                continue
            try:
                record = json.loads(line)
                stamp = _epoch(record)
                if stamp >= end:
                    if state['future'] is None:
                        state['future'] = offset
                    continue
                if stamp < start:
                    continue
                if offset in retained:
                    continue
                key = _sourceKey(record, source_keys)
                if not evidence:
                    if not isinstance(record['message'], str):
                        raise ValueError('invalid fields')
                    state['pending'].pop(key, None)
                    continue
                events = _parse(record, state['pending'], stamp, key)
                if events and events[0]['kind'] == 'record':
                    state['observed_start'] = stamp if state['observed_start'] is None else min(state['observed_start'], stamp)
                    state['observed_end'] = stamp if state['observed_end'] is None else max(state['observed_end'], stamp)
                for event in events:
                    event['_offset'] = offset
                for event in events:
                    if event['kind'] in ('record', 'invalid_row'):
                        target = state['measurements'].get(event['account'])
                        if target is None:
                            target = state['measurements'][event['account']] = _measurement()
                        target['records' if event['kind'] == 'record' else 'invalid_rows'] += 1
                        continue
                    if event['kind'] == 'decision':
                        if state['measured'] < _MAX_DECISIONS:
                            target = state['measurements'].get(event['account'])
                            if target is None:
                                target = state['measurements'][event['account']] = _measurement()
                            _measure(target, event)
                            state['measured'] += 1
                        else:
                            state['omitted'] += 1
                    elif len(state['events']) < _MAX_EVENTS:
                        state['events'].append(event)
                    else:
                        state['omitted'] += 1
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                state['invalid'] += 1
        else:
            state['limited'] = True
    state['signature'] = signature
    _CACHE[identity] = state
    _CACHE.move_to_end(identity)
    while (len(_CACHE) > _MAX_FILES or
           sum(len(item['events'])+item['measured'] for item in _CACHE.values()) > _MAX_EVENTS):
        _CACHE.popitem(last=False)
    return state, False


def _oldRotation(path, start, budget, proven=None, end=None):
    """Conservative same-host clock evidence; never infer age from record order.

    For old rotations, mtime and both edge samples precede the window by five
    minutes. With end supplied, mtime and samples must follow the window by the
    same margin (also allowed for a stable active file). Metadata must remain
    stable across the read. Compressed files and uncertain/incomplete evidence
    retain the bounded scan. This assumes consistent same-host clocks; edge
    samples cannot prove absence of arbitrary interior timestamp anomalies.
    """
    match = _NAME.fullmatch(path.name)
    newer = end is not None
    if match is None or (match[2] is None and not newer) or path.name.endswith(('.gz', '.zst')):
        return None
    try:
        before = path.stat()
        if not file_stat.S_ISREG(before.st_mode):
            return None
        if (before.st_mtime_ns/1e9 <= end+_OLD_OVERLAP if newer else
                before.st_mtime_ns/1e9 >= start-_OLD_OVERLAP):
            return None
        identity = (str(path.parent.resolve()), before.st_dev, before.st_ino)
        if not before.st_ino:
            return None
        signature = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        proof_key = (identity, signature, start, end)
        if proven is not None and proof_key in proven:
            return identity, proven[proof_key]
        previous = _CACHE.get(identity)
        if previous is not None and (previous['limited'] or previous['omitted'] or previous['partial'] or
                previous['invalid'] or previous['oversized'] or previous['future'] is not None or
                previous.get('measured', 0) or
                any(event['time'] <= end+_OLD_OVERLAP if newer else event['time'] >= start-_OLD_OVERLAP
                    for event in previous['events'])):
            return None
        sample_size = min(before.st_size, 2*_BOUND_BYTES)
        if sample_size <= 0 or budget[0] < sample_size:
            return None
        def unchanged(value):
            return signature == (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
        with open(path, 'rb') as stream:
            if not unchanged(os.fstat(stream.fileno())):
                return None
            head = stream.read(min(before.st_size, _BOUND_BYTES))
            budget[0] -= len(head)
            if before.st_size > _BOUND_BYTES:
                stream.seek(max(_BOUND_BYTES, before.st_size-_BOUND_BYTES))
                position = stream.tell()
                tail = stream.read(_BOUND_BYTES)
                budget[0] -= len(tail)
                # Discard only the first potentially incomplete tail record.
                tail = tail.partition(b'\n')[2] if position else tail
                head = head.rpartition(b'\n')[0]+b'\n'
            else:
                tail = head
            if not head.endswith(b'\n') or not tail.endswith(b'\n'):
                return None
            heads, tails = head.splitlines(), tail.splitlines()
            if not heads or not tails or any(not line for line in (*heads, *tails)):
                return None
            timestamps = [_epoch(json.loads(line)) for line in (*heads, *tails)]
            if not unchanged(os.fstat(stream.fileno())) or not unchanged(path.stat()):
                return None
        if (min(timestamps) <= end+_OLD_OVERLAP if newer else max(timestamps) >= start-_OLD_OVERLAP):
            return None
        evidence = {'file': path.name, 'bytes': before.st_size, 'modified_time': before.st_mtime_ns/1e9,
                    'sampled_min_time': min(timestamps), 'sampled_max_time': max(timestamps),
                    'sampled_bytes': sample_size,
                    'reason': ('stable_mtime_and_edge_samples_follow_window' if newer else
                               'stable_rotated_mtime_and_edge_samples_precede_window')}
        if proven is not None:
            proven[proof_key] = evidence
        return identity, evidence
    except (AttributeError, OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return None


def _compressedPriority(path, start, end, budget):
    """Prioritize compressed rotations using a bounded timestamp head probe.

    A newer head is not proof of absent interior timestamps. Such a file is
    explicitly deferred with incomplete coverage instead of consuming the
    entire window budget before relevant older rotations can be inspected.
    """
    if not path.name.endswith(('.gz', '.zst')) or budget[0] <= 0:
        return 1, None
    try:
        before = path.stat()
        source = source_stat(path)
        identity = (str(path.parent.resolve()), source.st_dev, source.st_ino)
        if not before.st_ino:
            identity += (path.name,)
        cached = _CACHE.get(identity)
        signature = (before.st_size, before.st_mtime_ns, True)
        if (cached is not None and cached['signature'] == signature and cached['start'] == start
                and cached['end'] == end and not cached['limited']):
            return 0, None
        if before.st_mtime_ns/1e9 <= end + _OLD_OVERLAP:
            return 1, None
        with open_binary(path, opener = gzip.open if path.name.endswith('.gz') else open) as stream:
            head = stream.read(min(_BOUND_BYTES, budget[0]))
        budget[0] -= len(head)
        if not head:
            return 1, None
        lines = head.rpartition(b'\n')[0].splitlines()
        if not lines:
            return 1, None
        timestamps = [_epoch(json.loads(line)) for line in lines]
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            return 1, None
        if any(start <= stamp < end for stamp in timestamps):
            return 0, None
        if min(timestamps) > end + _OLD_OVERLAP and before.st_mtime_ns/1e9 > end + _OLD_OVERLAP:
            return 2, {'file': path.name, 'reason': 'compressed_newer_head_deferred_not_absence_proof',
                       'sampled_bytes': len(head), 'sampled_min_time': min(timestamps),
                       'sampled_max_time': max(timestamps), 'complete': False}
    except (AttributeError, OSError, EOFError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return 1, None
    return 1, None


def _fills(root, start, end):
    """Only exact virtual descriptions authorize reads of three constant tables."""
    result = {'status': 'unavailable', 'read_only': True, 'accounts': {}, 'recent_id_limit': _FILL_LIMIT,
              'complete': False, 'unavailable_reason': None}
    path = Path(root) / 'sys/data/live/core/tm/atmTheta_accounts.db'
    if not path.is_file():
        result['unavailable_reason'] = 'database_missing'
        return result
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=1)) as connection:
            connection.execute('PRAGMA query_only=ON')
            # A VM instruction budget also bounds work on malformed/unindexed DBs.
            remaining = [20000]
            def progress():
                remaining[0] -= 1
                return remaining[0] <= 0
            connection.set_progress_handler(progress, 1000)
            for account in _ACCOUNTS[:3]:
                rows = connection.execute('SELECT localID,accountType,buid,tradeLogsTableName '
                    'FROM accountDescriptions WHERE localID = ? COLLATE BINARY LIMIT 2', (account,)).fetchall()
                expected = 'atlt_'+account
                if len(rows) != 1 or tuple(rows[0]) != (account, 'VIRTUAL', None, expected):
                    result['accounts'][account] = {'status': 'unavailable', 'unavailable_reason': 'virtual_identity_not_proven'}
                    continue
                schema = connection.execute('SELECT type FROM sqlite_master WHERE name=? COLLATE BINARY', (expected,)).fetchone()
                columns = connection.execute('PRAGMA table_info("'+expected+'")').fetchall()
                # INTEGER PRIMARY KEY makes ORDER BY id DESC LIMIT bounded via rowid.
                if schema != ('table',) or not any(row[1] == 'id' and row[2].upper() == 'INTEGER' and row[5] == 1 for row in columns):
                    result['accounts'][account] = {'status': 'unavailable', 'unavailable_reason': 'indexed_trade_table_not_proven'}
                    continue
                upper = connection.execute('SELECT max(id) FROM "'+expected+'"').fetchone()[0]
                schema_version = connection.execute('PRAGMA schema_version').fetchone()[0]
                def pages():
                    before = None
                    left = _FILL_LIMIT+1
                    while upper is not None and left > 0:
                        # Each small page has its own read transaction. Retain an id
                        # high-water mark, never infer timestamp order from id order.
                        connection.execute('BEGIN')
                        try:
                            identity = connection.execute('SELECT localID,accountType,buid,tradeLogsTableName '
                                'FROM accountDescriptions WHERE localID = ? COLLATE BINARY LIMIT 2', (account,)).fetchall()
                            version = connection.execute('PRAGMA schema_version').fetchone()[0]
                            if identity != [(account, 'VIRTUAL', None, expected)] or version != schema_version:
                                raise sqlite3.DatabaseError('identity or schema changed')
                            bound = 'id <= ?' if before is None else 'id < ?'
                            cursor = connection.execute('SELECT id,substr(tradeLog,1,?) FROM "'+expected+'" '
                                'WHERE '+bound+' ORDER BY id DESC LIMIT ?',
                                (_MAX_LINE+1, upper if before is None else before, min(_FILL_PAGE, left)))
                            batch = cursor.fetchall()
                        finally:
                            connection.rollback()
                        if not batch:
                            break
                        yield from batch
                        before = batch[-1][0]
                        left -= len(batch)
                candidates = pages()
                count = unknown = invalid = examined = 0
                first = last = None
                truncated = False
                for index, encoded in candidates:
                    if examined == _FILL_LIMIT:
                        truncated = True
                        break
                    examined += 1
                    if not isinstance(encoded, str) or len(encoded) > _MAX_LINE:
                        invalid += 1
                        continue
                    try:
                        log = json.loads(encoded)
                        stamp = log.get('timestamp') if isinstance(log, dict) else None
                        if not _number(stamp):
                            raise ValueError('invalid time')
                        if not start <= stamp < end:
                            continue
                        known = (log.get('logicSource') not in (None, 'UNKNOWN') and
                                 log.get('side') in ('BUY', 'SELL') and type(log.get('requestComplete')) is bool and
                                 _number(log.get('quantity')) and log['quantity'] > 0 and
                                 _number(log.get('price')) and log['price'] > 0)
                        count += int(known)
                        unknown += int(not known)
                        if known:
                            first = stamp if first is None else min(first, stamp)
                            last = stamp if last is None else max(last, stamp)
                    except (ValueError, TypeError, RecursionError):
                        invalid += 1
                result['accounts'][account] = {'status': 'observed', 'confirmed_executions': count,
                    'unconfirmed_records': unknown, 'invalid_records': invalid, 'examined_records': examined,
                    'truncated': truncated, 'first_execution_time': first, 'last_execution_time': last,
                    'id_high_watermark': upper, 'page_size': _FILL_PAGE,
                    'incomplete_reason': 'historical_id_limit' if truncated else None}
            result['status'] = 'observed'
            result['complete'] = all(item['status'] == 'observed' and not item['truncated'] and not item['invalid_records']
                                     for item in result['accounts'].values())
    except (sqlite3.Error, OSError, ValueError):
        result.update(status='unavailable', unavailable_reason='database_read_failed', complete=False)
    return result


def inspectDecisions(root, start, end):
    """Summarize log-emission times in UTC seconds [start,end), using KST filenames.

    Timings end at strategy evaluation, not order submission/fill. Missing or
    skipped checkpoints cannot be counted from the emitted timing rows.
    """
    if type(start) is not int or type(end) is not int or start < 0 or end <= start:
        raise ValueError('start and end must be UTC integer seconds with 0 <= start < end')
    first, last = datetime.fromtimestamp(start, _KST).date(), datetime.fromtimestamp(end-1, _KST).date()
    # Date comparisons avoid enumerating every historical date/file.
    directory = Path(root) / 'logs/live/core'
    coverage = dict(requested_start=start, requested_end=end, filename_timezone='Asia/Seoul',
                    files=[], errors=[], invalid_records=0, partial_lines=0, oversized_lines=0,
                    omitted_records=0, scan_limited=False, observed_start=None, observed_end=None, complete=False,
                    skipped_old_files=[], skipped_new_files=[], old_file_safety_overlap_s=_OLD_OVERLAP)
    coverage['deferred_compressed_files'] = []
    events, seen, present, proven, probes = [], set(), set(), {}, {}
    measurements = {}
    hours = max(1, math.ceil((end-start)/3600))
    budget = [min(_MAX_SCAN_BYTES, _MAX_BYTES*hours)]
    coverage['scan_budget_bytes'] = budget[0]
    coverage['decision_sample_limit'] = _MAX_DECISIONS
    measured_total = 0
    with _LOCK:
        for attempt in range(2):
            try:
                paths = [path for path in paths_for(directory, '*.log') if (match := _NAME.fullmatch(path.name))
                         and first.isoformat() <= match[1] <= last.isoformat()]
                paths.sort(key=lambda path: (path.name[:10], int(_NAME.fullmatch(path.name)[2] or '1000000000')), reverse=True)
                prioritized = []
                for path in paths[:_MAX_FILES]:
                    metadata = path.stat()
                    key = (str(path), metadata.st_size, metadata.st_mtime_ns, metadata.st_ino)
                    if key not in probes:
                        probes[key] = _compressedPriority(path, start, end, budget)
                    prioritized.append((path, *probes[key]))
                prioritized.sort(key=lambda row: row[1])
            except OSError:
                coverage['errors'].append({'reason': 'discovery_failed'})
                break
            if len(paths) > _MAX_FILES:
                coverage['scan_limited'] = True
            for path, priority, deferred in prioritized[:_MAX_FILES]:
                if budget[0] <= 0:
                    coverage['scan_limited'] = True
                    break
                if deferred is not None:
                    if deferred not in coverage['deferred_compressed_files']:
                        coverage['deferred_compressed_files'].append(deferred)
                    coverage['scan_limited'] = True
                    continue
                old = _oldRotation(path, start, budget, proven)
                newer = False
                if old is None:
                    old = _oldRotation(path, start, budget, proven, end=end)
                    newer = old is not None
                if old is not None:
                    identity, evidence = old
                    if identity not in seen:
                        seen.add(identity)
                        present.add(path.name[:10])
                        coverage['skipped_new_files' if newer else 'skipped_old_files'].append(evidence)
                        coverage['files'].append({'file': path.name, 'bytes': evidence['bytes'], 'cached': False,
                                                  'skipped_new' if newer else 'skipped_old': True})
                    continue
                try:
                    state, cached = _read(path, start, end, budget)
                except (OSError, EOFError):
                    coverage['errors'].append({'file': path.name, 'reason': 'file_unreadable'})
                    continue
                if state['identity'] in seen:
                    continue
                seen.add(state['identity'])
                present.add(path.name[:10])
                coverage['files'].append({'file': path.name, 'bytes': state['signature'][0], 'cached': cached})
                for name in ('invalid', 'oversized', 'omitted'):
                    coverage[{'invalid': 'invalid_records', 'oversized': 'oversized_lines', 'omitted': 'omitted_records'}[name]] += state[name]
                coverage['partial_lines'] += int(state['partial'])
                coverage['scan_limited'] |= state['limited']
                if state['observed_start'] is not None:
                    coverage['observed_start'] = (state['observed_start'] if coverage['observed_start'] is None else
                                                  min(coverage['observed_start'], state['observed_start']))
                    coverage['observed_end'] = (state['observed_end'] if coverage['observed_end'] is None else
                                                max(coverage['observed_end'], state['observed_end']))
                available = max(0, _MAX_EVENTS-len(events))
                selected = [event for event in state['events'] if start <= event['time'] < end]
                events.extend(selected[:available])
                coverage['omitted_records'] += max(0, len(selected)-available)
                for account, source in state['measurements'].items():
                    target = measurements.get(account)
                    if target is None:
                        target = measurements[account] = _measurement()
                    target['records'] += source['records']
                    target['invalid_rows'] += source['invalid_rows']
                    take = min(source['count'], max(0, _MAX_DECISIONS-measured_total))
                    coverage['omitted_records'] += source['count']-take
                    if not take:
                        continue
                    # All samples from a file are required for exact maxima and
                    # sampled counts. A partial merge is explicitly incomplete.
                    if take != source['count']:
                        coverage['omitted_records'] += take
                        continue
                    target['count'] += source['count']
                    target['sampled'] += source['sampled']
                    measured_total += take
                    for index in range(11):
                        target['values'][index].extend(source['values'][index])
                        if source['maxima'][index] > target['maxima'][index]:
                            target['maxima'][index] = source['maxima'][index]
                            target['slowest'][index] = source['slowest'][index]
                # The returned state can exceed the cache budget; release its
                # arrays before opening the next file once merged.
                del state
    # Missing date count stays bounded even for a very large requested interval.
    coverage['missing_date_count'] = (last-first).days+1-len(present)
    counts, accounts, incidents = Counter(), {}, []
    rejections = {'count': 0, 'counts': {}, 'first_time': None, 'last_time': None}
    for account in _ACCOUNTS:
        measured = measurements.get(account) or _measurement()
        timings = {phase: _measurementStatistics(measured['values'][index], measured['slowest'][index])
                   for index, phase in enumerate(_PHASES)}
        timings['wait'] = dict(timings['timer_wait'])
        timings['active_path'] = _measurementStatistics(measured['values'][10], measured['slowest'][10])
        accounts[account] = {'status': 'measured' if measured['count'] else 'unmeasured',
            'measured_decisions': measured['count'], 'sampled_decisions': measured['sampled'],
            'timing_records': measured['records'],
            'invalid_rows': measured['invalid_rows'],
            'unmeasured_decisions': None,
            'unavailable_reason': None if measured['count'] else ('account_not_instrumented' if account == _ACCOUNTS[3] else 'no_valid_timing_rows'),
            'timings': timings, 'diagnostic_counts': {}, 'diagnostic_evidence': [],
            'diagnostic_evidence_omitted': 0}
    for event in events:
        if event.get('excluded'):
            continue
        stamp = event['time']
        coverage['observed_start'] = stamp if coverage['observed_start'] is None else min(coverage['observed_start'], stamp)
        coverage['observed_end'] = stamp if coverage['observed_end'] is None else max(coverage['observed_end'], stamp)
        if event['kind'] == 'omissions':
            target = accounts[event['account']]
            for reason, value in event['counts'].items():
                target['diagnostic_counts'][reason] = target['diagnostic_counts'].get(reason, 0)+value
            available = max(0, _MAX_INCIDENTS-len(target['diagnostic_evidence']))
            target['diagnostic_evidence'].extend(dict(item, time=stamp) for item in event['evidence'][:available])
            target['diagnostic_evidence_omitted'] += event['omitted']+max(0, len(event['evidence'])-available)
            continue
        if event['kind'] in ('incident', 'validation_rejection'):
            counts[event['category']] += 1
            if event['kind'] == 'validation_rejection':
                rejections['count'] += 1
                name = event['category']
                rejections['counts'][name] = rejections['counts'].get(name, 0)+1
                rejections['first_time'] = stamp if rejections['first_time'] is None else min(rejections['first_time'], stamp)
                rejections['last_time'] = stamp if rejections['last_time'] is None else max(rejections['last_time'], stamp)
                continue
            item = {name: event[name] for name in ('time', 'category', 'account', 'symbol', 'elapsed_ms',
                    'queue_before', 'queue_after', 'results_processed', 'positions_visited') if name in event}
            item['scope'] = ('paper_account' if 'account' in item else
                             'paper_accounts_unattributed' if event['category'].endswith('_slow') else 'shared_process')
            incidents.append(item)
    incidents.sort(key=lambda item: (not item['category'].endswith('_crash'), not item['category'].endswith('_error'), -item['time']))
    coverage['complete'] = not any((coverage['missing_date_count'], coverage['errors'], coverage['invalid_records'],
        coverage['partial_lines'], coverage['oversized_lines'], coverage['omitted_records'], coverage['scan_limited']))
    warnings = ['Log evidence cannot prove continuous operation or count decisions without checkpoints.',
                'active_path includes scheduling and blocking; it is not CPU compute time.',
                'Decision timing ends at strategy evaluation; order submission and fill latency are unavailable.']
    if not coverage['complete']:
        warnings.append('Some requested log evidence is missing, malformed, incomplete or outside inspection limits.')
    if coverage['skipped_old_files'] or coverage['skipped_new_files']:
        warnings.append('Out-of-window file exclusion uses stable filesystem time plus bounded timestamp samples; '
                        'it assumes consistent same-host clocks and unmodified file metadata.')
    status = 'partial' if not coverage['complete'] else ('observed' if events or measurements else 'unavailable')
    return {'status': status, 'accounts': accounts, 'counts': dict(counts), 'incidents': sorted(incidents[:_MAX_INCIDENTS], key=lambda item: item['time']),
            'incidents_omitted': max(0, len(incidents)-_MAX_INCIDENTS), 'coverage': coverage,
            'validation_rejections': rejections, 'fills': _fills(root, start, end), 'warnings': warnings}
