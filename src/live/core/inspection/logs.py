"""Read-only market collection diagnostics from core JSONL logs.

Only allowlisted summaries survive parsing. Raw messages, context, styled text,
account information and response payloads are never cached or returned.
"""

import ast
from collections import Counter, OrderedDict
import copy
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import threading

from common.logs.archive import open_binary, paths_for


_KST = timezone(timedelta(hours=9))
_NAME = re.compile(r'^(\d{4}-\d{2}-\d{2})(?:\.(\d+))?(?:\.(?:trace|abnormal))?\.log(?:\.(?:gz|zst))?$')
_CACHE = OrderedDict()
_LOCK = threading.RLock()
_MAX_FILES = 128
_MAX_LINE = 1024 * 1024
_READ_THROUGH = 3600
_ENDPOINTS = ('openInterestHist', 'globalLongShortAccountRatio', 'klines',
              'depth', 'aggTrades', 'exchangeInfo', 'data.binance.vision')
_RECOVERY_EVENTS = {'registered', 'dispatch', 'still_missing_dispatch', 'dispatch_failed',
                    'request_failed', 'request_complete', 'request_terminate', 'ipc_received',
                    'response_processed', 'db_committed', 'recovered', 'waiting_active',
                    'waiting_buffer', 'waiting_pause'}
_BLOCKS = {'stream_poll_priority', 'dm_pause', 'fetch_block', 'retry_after',
           'ack_row_budget', 'rolling_300s_total', 'rolling_300s_dm', 'dm_pair_spacing'}
_NUMERIC_FIELDS = ('rssBytes', 'vmsBytes', 'queuedRows', 'bufferedRows', 'validRows',
                   'recoveries', 'recoveryHeap', 'fetchAge_s', 'saveAge_s', 'rss_bytes',
                   'dispatch_rows', 'dispatch_pending', 'oldest_ack_wait_s', 'pending')


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _value(text, name):
    # ASCII substring absence proves the case-insensitive field regex cannot
    # match. Unicode keeps the regex's broader case-insensitive semantics.
    if text.isascii() and name.lower() not in text.lower():
        return None
    match = re.search(r'(?<![\w])' + re.escape(name) + r'\s*[:=]\s*([^\n,]+)', text, re.I)
    return match.group(1).strip().strip("'\"") if match else None


def _numeric(text, name):
    value = _value(text, name)
    try:
        return _number(float(value)) if value is not None else None
    except (ValueError, OverflowError):
        return None


def _literal(text, name):
    """Read one small diagnostic literal without evaluating arbitrary code."""
    match = re.search(r'\b' + re.escape(name) + r'\s*=\s*', text)
    if match is None:
        return None
    tail = text[match.end():match.end()+8192]
    if not tail or tail[0] not in '[{(':
        return None
    depth, quoted, escaped = 0, None, False
    for index, char in enumerate(tail):
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == quoted:
                quoted = None
        elif char in "'\"":
            quoted = char
        elif char in '[{(':
            depth += 1
        elif char in ']})':
            depth -= 1
            if depth == 0:
                try:
                    return ast.literal_eval(tail[:index+1])
                except (ValueError, SyntaxError, RecursionError):
                    return None
    return None


def _fields(event, text):
    symbol = _value(text, 'symbol')
    if symbol and re.fullmatch(r'[A-Z0-9_]{2,40}', symbol):
        event['symbol'] = symbol
    endpoint = _value(text, 'endpoint')
    if endpoint:
        event['endpoint'] = next((name for name in _ENDPOINTS if name == endpoint), None)
    for label in ('HTTP Status', 'Status Code', 'status_code'):
        status = _numeric(text, label)
        if status is not None and status.is_integer() and 100 <= status < 600:
            event['http_status'] = int(status)
    code = re.search(r'(?:APIError\(code=|\bcode\s*[:=]\s*)(-?\d{1,8})', text, re.I)
    if code:
        event['code'] = int(code.group(1))
        if event['code'] in (-1121, -1122):
            event['tags'].add('invalid_symbol')
    bucket = _numeric(text, 'Timestamp')
    if bucket is not None and bucket >= 0:
        event['bucket'] = int(bucket)//300*300
    extra = _numeric(text, 'Count')
    if extra is not None and extra >= 0:
        event['extra_rows'] = int(extra)
    retry = _numeric(text, 'Retry-After')
    if retry is not None and retry >= 0:
        event['retry_after_s'] = retry
    # HTTP-date Retry-After is useful, but its original text need not survive.
    if retry is None:
        match = re.search(r'Retry-After:\s*([^\n]+)', text, re.I)
        if match:
            from email.utils import parsedate_to_datetime
            try:
                stamp = parsedate_to_datetime(match.group(1).strip())
                if stamp.tzinfo is not None:
                    event['retry_after_s'] = max(0, stamp.timestamp()-event['time'])
            except (TypeError, ValueError, OverflowError):
                pass
    deadline = _numeric(text, 'Retry Deadline')
    if deadline is not None:
        event['retry_deadline'] = deadline
    for label, target in (('Start Time Ms', 'request_start_ms'), ('End Time Ms', 'request_end_ms')):
        value = _numeric(text, label)
        if value is not None and value >= 0 and value.is_integer():
            event[target] = int(value)
    if re.search(r'\bEOF(?:Error)?\b|unexpected eof', text, re.I):
        event['tags'].add('eof')
        event['tags'].add('disconnect')
    elif re.search(r'disconnect|connection.*(?:closed|lost|reset)|websocket.*closed', text, re.I):
        if 'websocket_renewal' not in event['tags']:
            event['tags'].add('disconnect')


def _parse(record, pending, epoch=None):
    if epoch is None:
        stamp = datetime.fromisoformat(record['timestamp'])
        if stamp.tzinfo is None:
            raise ValueError('timezone required')
        epoch = stamp.timestamp()
        if not math.isfinite(epoch):
            raise ValueError('invalid timestamp')
    message, process = record['message'], record['process']
    if not isinstance(message, str) or not isinstance(process, str):
        raise ValueError('invalid log fields')
    possibleMarket = (process.startswith(('BINANCEAPI', 'HISTORYFETCHER', 'DATAMANAGER')) or
                      '[DATAMANAGER-MARKETDATAWORKER]' in message)
    # Pending continuations are indexed by process so unrelated paper/analyzer
    # rows avoid hashing, serialization and regex work altogether.
    if not possibleMarket and process not in pending:
        return None
    key = hashlib.sha256(json.dumps([process, record.get('pid'), record.get('module')],
                                   default=str).encode()).digest()
    sourcePending = pending.get(process, {})
    lower = message.lower()
    # Reject private/trading messages before examining even their numeric fields.
    private = re.search(r'account|created order|order (?:id|creation|status|trades)|user.?stream|listenkey|paper ', lower)
    if private and 'globallongshortaccountratio' not in lower and 'invalid symbol' not in lower:
        sourcePending.pop(key, None)
        if not sourcePending:
            pending.pop(process, None)
        return None
    previous = sourcePending.get(key)
    if message.lstrip().startswith('*') or re.match(r'\s*(?:Traceback|File |\w*(?:Error|Exception):)', message):
        if previous is not None and 0 <= epoch-previous['last_time'] <= 2:
            _fields(previous, message)
            previous['last_time'] = epoch
        return None
    sourcePending.pop(key, None)
    if not sourcePending:
        pending.pop(process, None)
    market = ('[DATAMANAGER-MARKETDATAWORKER]' in message or
              (process.startswith(('BINANCEAPI', 'HISTORYFETCHER', 'DATAMANAGER')) and
               re.search(r'metric|kline|aggtrade|depth|market|websocket|\btwm\b|binance server|'
                         r'first open|vision|history fetch|recovery|network probe|connection state|api memory ownership', lower)))
    if not market:
        return None
    event = {'time': epoch, 'last_time': epoch, 'tags': set()}
    tags = event['tags']
    _fields(event, message)
    errorText = lower
    if 'connection state transition:' in lower:
        # These probe fields explicitly report no exception. Keep non-None
        # values and any separate error evidence available to classification.
        errorText = re.sub(r'(?<![\w])(?:network_exception|binance_exception)=none(?=\s|,|$)',
                           '', lower)
    if record.get('level') in ('ERROR', 'CRITICAL') or re.search(r'\berror\b|exception|failed|traceback', errorText):
        tags.add('error')
    if record.get('level') == 'WARNING':
        tags.add('warning')
    if 'expired for renewal' in lower or 'succesfully expired' in lower:
        tags.add('websocket_renewal')
        tags.discard('disconnect')
    elif 'succesfully terminated' in lower:
        tags.add('websocket_terminated')
    if 'connection generated' in lower:
        tags.add('websocket_connected')
    if 'invalid symbol' in lower or event.get('code') in (-1121, -1122):
        tags.add('invalid_symbol')
    if re.search(r'rate.?limit|too many requests', lower):
        tags.add('rate_limit')
    if 'timeout' in lower or 'timed out' in lower:
        tags.add('timeout')
    if 'history fetch paused' in lower:
        tags.add('history_paused')
    if 'history fetch resumed' in lower:
        tags.add('history_resumed')
    if 'queue overflow' in lower:
        tags.add('queue_overflow')
    if 'historical metric extras' in lower and 'outside requested ranges' in lower:
        tags.add('metric_out_of_range')
        event['extra_rows'] = int(_numeric(message, 'Count') or 0)
        if 'missing fields' in lower:
            tags.add('metric_out_of_range_missing_fields')
    elif 'expected metric was partially or not fetched' in lower:
        tags.add('metric_requested_missing')
    elif 'unexpected metric detected' in lower:
        tags.add('metric_unexpected')
    if 'metric recovery:' in lower:
        name = _value(message, 'event')
        if name in _RECOVERY_EVENTS:
            event['recovery_event'] = name
        request = _value(message, 'requestID')
        if request and request != 'None' and re.fullmatch(r'[A-Za-z0-9_-]{1,80}', request):
            event['request_id'] = request
        mode = _value(message, 'mode')
        if mode in ('recent', 'historical'):
            event['mode'] = mode
        for name in ('attempts', 'modeAttempts', 'rangeCount', 'nextRetry'):
            value = _numeric(message, name)
            if value is not None:
                event[name] = value
        ranges = _literal(message, 'rangeSample')
        if isinstance(ranges, list) and len(ranges) <= 3 and all(
                isinstance(pair, (list, tuple)) and len(pair) == 2 and
                all(type(value) is int and value >= 0 for value in pair) and pair[0] <= pair[1] for pair in ranges):
            event['ranges'] = [list(pair) for pair in ranges]
        fields = _literal(message, 'observedFields')
        if isinstance(fields, dict):
            event['observed'] = {name: value for name, value in fields.items()
                                 if name in ('rows', 'complete', 'allMissing', 'openInterestMissing',
                                             'openInterestValueMissing', 'longShortRatioMissing')
                                 and type(value) is int and value >= 0}
    if 'recent metric recovery queue summary' in lower:
        reasons = _literal(message, 'block_reasons')
        event['block_reasons'] = sorted(set(reasons) & _BLOCKS) if isinstance(reasons, list) and all(isinstance(x, str) for x in reasons) else []
    if 'market worker memory:' in lower or 'api memory ownership summary' in lower or 'recent metric recovery queue summary' in lower:
        event['resources'] = {name: value for name in _NUMERIC_FIELDS
                              if (value := _numeric(message, name)) is not None}
        pause = _value(message, 'pause')
        if pause in ('True', 'False'):
            event['resources']['pause'] = pause == 'True'
        sizes = _literal(message, 'taskQueues')
        if isinstance(sizes, dict):
            event['resources']['taskQueues'] = {name: value for name, value in sizes.items()
                if name in ('priority', 'normal', 'stream', 'fetch') and type(value) is int and value >= 0}
        encoded = re.search(r'\bcounts=', message)
        if encoded:
            try:
                values, _ = json.JSONDecoder().raw_decode(message[encoded.end():])
                if isinstance(values, dict):
                    for name in ('stream_queue_items', 'connection_buffer_items', 'ack_pending', 'ack_rows',
                                 'metric_oi_cache_rows', 'total_task_count', 'inspected_task_count',
                                 'dispatch_wait_tasks', 'scan_ms'):
                        value = _number(values.get(name))
                        if value is not None and value >= 0:
                            event['resources'][name] = value
            except (ValueError, TypeError, RecursionError):
                pass
    pending.setdefault(process, {})[key] = event
    return event


def _read(path, start, stop):
    """Incremental per-inode cache also follows an active file after rotation."""
    stat = path.stat()
    # Archived source inodes can be reused by unrelated active files. Cache
    # cursors belong to the physical file, never to its archived provenance.
    identity = (str(path.parent.resolve()), stat.st_dev, stat.st_ino)
    if not stat.st_ino:
        identity += (path.name,)
    compressed = path.name.endswith(('.gz', '.zst'))
    signature = (stat.st_size, stat.st_mtime_ns, compressed)
    state = _CACHE.get(identity)
    if (state is not None and state['signature'] == signature and
            state['start'] == start and state['stop'] == stop):
        _CACHE.move_to_end(identity)
        return state, True
    reset = (state is None or compressed or start < state['start'] or stop < state['stop'] or
             stat.st_size < state['offset'] or
             (stat.st_size == state['signature'][0] and signature != state['signature']))
    if reset:
        previous = state
        state = {'signature': signature, 'offset': 0, 'events': {}, 'pending': {},
                 'invalid': 0, 'oversized': 0, 'partial': False, 'omitted': 0,
                 'start': start, 'stop': stop, 'future_offset': None}
        if previous is not None:
            previous.clear()
            previous.update(state)
            state = previous
    else:
        state['events'] = {offset: event for offset, event in state['events'].items()
                           if start <= event['time'] < stop}
        if state['future_offset'] is not None:
            state['offset'] = min(state['offset'], state['future_offset'])
        state['future_offset'] = None
    state['start'], state['stop'] = start, stop
    with open_binary(path, opener = gzip.open if path.name.endswith('.gz') else open) as stream:
        try:
            opened = os.fstat(stream.fileno())
        except (AttributeError, OSError):
            opened = None
        if opened is not None and (opened.st_dev, opened.st_ino) != (stat.st_dev, stat.st_ino):
            raise OSError('file rotated while opening')
        if not compressed:
            stream.seek(state['offset'])
        while True:
            offset = stream.tell()
            line = stream.readline(_MAX_LINE+1)
            if not line:
                state['partial'] = False
                break
            if len(line) > _MAX_LINE:
                state['oversized'] += 1
                while line and not line.endswith(b'\n'):
                    line = stream.readline(_MAX_LINE+1)
                state['offset'] = stream.tell()
                continue
            if not line.endswith(b'\n'):
                state['partial'] = True
                state['offset'] = offset
                break
            state['offset'] = stream.tell()
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError('record must be an object')
                timestamp = datetime.fromisoformat(record['timestamp'])
                if timestamp.tzinfo is None:
                    raise ValueError('timezone required')
                epoch = timestamp.timestamp()
                if not math.isfinite(epoch):
                    raise ValueError('invalid timestamp')
                if epoch < start:
                    continue
                if epoch >= stop:
                    if state['future_offset'] is None:
                        state['future_offset'] = offset
                    continue
                if offset in state['events']:
                    continue
                event = _parse(record, state['pending'], epoch)
                if event is not None:
                    state['events'][offset] = event
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                state['invalid'] += 1
    state['signature'] = signature
    _CACHE[identity] = state
    _CACHE.move_to_end(identity)
    while len(_CACHE) > _MAX_FILES:
        _CACHE.popitem(last=False)
    return state, False


def _statistics(values):
    values = sorted(value for value in values if value >= 0 and math.isfinite(value))
    return {'count': len(values), 'mean_s': sum(values)/len(values) if values else None,
            'p95_s': values[max(0, math.ceil(len(values)*.95)-1)] if values else None,
            'max_s': max(values) if values else None}


def _summarize(events, start, end):
    counts, recovery, waits, blocks = Counter(), Counter(), Counter(), Counter()
    attempts = {'recent': Counter(), 'historical': Counter()}
    maxAttempts, observedFields = {}, {}
    resources, incidents, missing, hourly = {}, [], set(), {}
    dispatches, ipc = {}, {}
    durations = {'metric_dispatch_to_complete': [], 'metric_ipc_to_commit': [],
                 'metric_recovery_close_to_commit': [], 'candle_close_to_commit': []}
    unmatched, incidentOmitted = Counter(), 0
    first = last = None
    for event in sorted(events, key=lambda item: item['time']):
        stamp, symbol = event['time'], event.get('symbol')
        inside = start <= stamp < end
        if inside:
            before = counts.copy()
            first = stamp if first is None else min(first, stamp)
            last = stamp if last is None else max(last, stamp)
            counts['market_records'] += 1
            counts.update(event['tags'])
            status = event.get('http_status')
            if status is not None:
                counts['http_'+str(status)] += 1
                if status in (418, 429):
                    counts['rate_limit_http'] += 1
                if status == 503 and 'retry_after_s' in event:
                    counts['http_503_retry_after'] += 1
            if 'metric_requested_missing' in event['tags'] and symbol and 'bucket' in event:
                missing.add((symbol, event['bucket']))
            if 'metric_out_of_range' in event['tags']:
                counts['metric_out_of_range_rows'] += event.get('extra_rows', 0)
            if 'resources' in event:
                for name, value in event['resources'].items():
                    if isinstance(value, dict):
                        resources[name] = value
                    elif type(value) is bool:
                        resources[name] = value
                        counts['pause_samples'] += value
                    else:
                        item = resources.setdefault(name, {'latest': value, 'max': value})
                        item['latest'], item['max'] = value, max(item['max'], value)
            blocks.update(event.get('block_reasons', []))
            name = event.get('recovery_event')
            if name:
                recovery[name] += 1
                if symbol and event.get('observed'):
                    observedFields[symbol] = event['observed']
                if name.startswith('waiting_'):
                    waits[name[8:]] += 1
                if event.get('mode') in attempts and name in ('dispatch', 'still_missing_dispatch', 'request_failed', 'dispatch_failed'):
                    attempt = int(event.get('modeAttempts', event.get('attempts', 0)))
                    attempts[event['mode']][str(attempt)] += 1
                    maxAttempts[event['mode']] = max(maxAttempts.get(event['mode'], 0), attempt)
            significant = event['tags']-{'websocket_renewal', 'websocket_connected', 'websocket_terminated'}
            if significant or name in ('request_failed', 'request_terminate', 'dispatch_failed') or event.get('http_status'):
                item = {key: event[key] for key in ('time', 'symbol', 'endpoint', 'code', 'http_status',
                        'retry_after_s', 'retry_deadline', 'request_start_ms', 'request_end_ms',
                        'recovery_event', 'mode', 'attempts', 'modeAttempts') if key in event}
                item['categories'] = sorted(event['tags'])
                priority = (5 if event.get('http_status') or 'eof' in significant or 'disconnect' in significant else
                            4 if 'error' in significant or name in ('request_failed', 'dispatch_failed') else 1)
                candidate = (priority, stamp, counts['market_records'], item)
                if len(incidents) < 200:
                    heapq.heappush(incidents, candidate)
                else:
                    heapq.heappushpop(incidents, candidate)
                    incidentOmitted += 1
            hourly.setdefault(int(stamp)//3600*3600, Counter()).update(counts-before)
        name, request = event.get('recovery_event'), event.get('request_id')
        key = (symbol, request)
        if symbol in ipc and name in ('registered', 'dispatch', 'still_missing_dispatch',
                                       'response_processed', 'request_complete'):
            previousRequest = ipc[symbol][0].get('request_id')
            if name in ('registered', 'dispatch', 'still_missing_dispatch') or request != previousRequest:
                ipc.pop(symbol, None)
        if name in ('dispatch', 'still_missing_dispatch') and symbol and request:
            dispatches[key] = event
        elif name == 'request_complete' and symbol and request:
            dispatched = dispatches.pop(key, None)
            if dispatched and start <= dispatched['time'] < end and 0 <= stamp-dispatched['time'] <= _READ_THROUGH:
                durations['metric_dispatch_to_complete'].append(stamp-dispatched['time'])
            elif inside:
                unmatched['request_complete'] += 1
        elif name in ('request_failed', 'request_terminate', 'dispatch_failed'):
            dispatches.pop(key, None)
            ipc.pop(symbol, None)
        if name == 'ipc_received' and symbol:
            # A newer IPC replaces, rather than falls back to, an older candidate.
            ipc[symbol] = (event, dispatches.get(key))
        elif name == 'db_committed' and symbol:
            candidate = ipc.pop(symbol, None)
            received, dispatched = candidate if candidate else (None, None)
            rows = event.get('observed', {}).get('rows', 0)
            reliable = (received is not None and rows > 0 and
                        rows == received.get('observed', {}).get('rows') and
                        0 <= stamp-received['time'] <= 5)
            if reliable and start <= received['time'] < end:
                durations['metric_ipc_to_commit'].append(stamp-received['time'])
                ranges = dispatched.get('ranges', []) if dispatched else []
                full = dispatched and dispatched.get('rangeCount') == len(ranges) and ranges
                if full and sum((right-left+1)//60 for left, right in ranges) == rows:
                    closed = max(right for left, right in ranges)+1
                    if start <= closed < end and closed <= received['time']:
                        durations['metric_recovery_close_to_commit'].append(stamp-closed)
            elif inside:
                unmatched['db_committed'] += 1
    statistics = {name: _statistics(values) for name, values in durations.items()}
    statistics['metric_ipc_to_commit'].update(estimated=True,
        method='latest_same_symbol_equal_positive_rows_within_5_seconds')
    statistics['metric_recovery_close_to_commit'].update(estimated=True,
        method='matched_metric_recovery_range_end_plus_one_not_general_stream_latency')
    statistics['candle_close_to_commit']['unavailable_reason'] = 'core_logs_do_not_identify_stream_candle_commit_pairs'
    return {'counts': dict(counts), 'incidents': [item[3] for item in sorted(incidents, key=lambda item: item[1:3])],
            'incidents_omitted': incidentOmitted,
            'hourly_counts': [{'start': max(start, hour), 'end': min(end, hour+3600), 'counts': dict(values)}
                              for hour, values in sorted(hourly.items())],
            'timings': statistics,
            'recovery': {'events': dict(recovery), 'wait_reasons': dict(waits), 'block_reasons': dict(blocks),
                         'attempts_by_mode': {mode: dict(values) for mode, values in attempts.items()},
                         'max_attempts_by_mode': maxAttempts, 'latest_observed_fields': observedFields,
                         'unmatched': dict(unmatched)},
            'metric_missing': {'requested_missing_buckets': len(missing),
                               'deduplication': 'symbol_and_300_second_bucket'},
            'resources': resources, '_observed': (first, last)}


def inspectLogs(root, start, end):
    """Inspect UTC seconds [start, end); discover log filename dates in KST.

    Reads up to one hour beyond ``end`` only to finish latency pairs. Logs are
    evidence, not proof of uninterrupted collection or complete DB coverage.
    """
    if type(start) is not int or type(end) is not int or start < 0 or end <= start:
        raise ValueError('start and end must be UTC integer seconds with 0 <= start < end')
    directory = Path(root) / 'logs' / 'live' / 'core'
    first = datetime.fromtimestamp(start, _KST).date()
    last = datetime.fromtimestamp(end+_READ_THROUGH-1, _KST).date()
    days = []
    while first <= last:
        days.append(first.isoformat())
        first += timedelta(days=1)
    coverage = {'requested_start': start, 'requested_end': end, 'filename_timezone': 'Asia/Seoul',
                'read_through_end': end+_READ_THROUGH, 'files': [], 'missing_dates': [], 'errors': [],
                'invalid_records': 0, 'partial_lines': 0, 'oversized_lines': 0,
                'omitted_records': 0, 'complete': False}
    warnings, events, states = [], [], {}
    with _LOCK:
        # Discover again after reading to tolerate active->numbered rotation.
        for _ in range(2):
            try:
                paths = sorted((path for path in paths_for(directory, '*.log')
                                if (match := _NAME.fullmatch(path.name)) and match[1] in days),
                               key=lambda path: (path.name[:10], int((_NAME.fullmatch(path.name)[2] or '1000000000')), path.name))
            except OSError as error:
                coverage['errors'].append({'reason': 'discovery_failed', 'error_type': type(error).__name__})
                break
            # Only aggregate the latest successful discovery. A plain file can
            # become a different physical compressed file between passes (and
            # can also acquire a numbered name); retaining both doubles it.
            previousStates, states = states, {}
            for path in paths:
                try:
                    state, cached = _read(path, start, end+_READ_THROUGH)
                except (OSError, EOFError) as error:
                    coverage['errors'].append({'file': path.name, 'reason': 'file_unreadable', 'error_type': type(error).__name__})
                    continue
                previous = states.get(id(state), previousStates.get(id(state)))
                states[id(state)] = (state, path.name, cached and (previous[2] if previous else True))
        for state, filename, cached in states.values():
            coverage['files'].append({'file': filename, 'bytes': state['signature'][0], 'cached': cached})
            events.extend(copy.deepcopy([event for event in state['events'].values()
                                         if start <= event['time'] < end+_READ_THROUGH]))
            coverage['invalid_records'] += state['invalid']
            coverage['partial_lines'] += int(state['partial'])
            coverage['oversized_lines'] += state['oversized']
            coverage['omitted_records'] += state['omitted']
    present = {item['file'][:10] for item in coverage['files']}
    readable = {item['file'] for item in coverage['files']}
    errors = {(item.get('file'), item['reason'], item['error_type']): item for item in coverage['errors']
              if item.get('file') not in readable}
    coverage['errors'] = list(errors.values())
    requiredLast = datetime.fromtimestamp(end-1, _KST).date().isoformat()
    coverage['missing_dates'] = [day for day in days if day <= requiredLast and day not in present]
    coverage['read_through_missing_dates'] = [day for day in days if day > requiredLast and day not in present]
    coverage['complete'] = not (coverage['missing_dates'] or coverage['errors'] or coverage['invalid_records'] or
                                coverage['partial_lines'] or coverage['oversized_lines'] or coverage['omitted_records'])
    result = _summarize(events, start, end)
    coverage['observed_start'], coverage['observed_end'] = result.pop('_observed')
    warnings.append('Log evidence does not establish uninterrupted collection or database coverage.')
    if coverage['missing_dates']:
        warnings.append('Requested KST log dates are missing.')
    if coverage['errors'] or coverage['invalid_records'] or coverage['oversized_lines'] or coverage['omitted_records']:
        warnings.append('Some log evidence could not be read or retained; counts may be incomplete.')
    if coverage['partial_lines']:
        warnings.append('Incomplete final lines remain pending and were not parsed.')
    if coverage['read_through_missing_dates']:
        warnings.append('Some latency read-through dates are unavailable; late completion samples may be absent.')
    if not result['timings']['candle_close_to_commit']['count']:
        warnings.append('No reliable candle-close to commit pair is identifiable in the available logs.')
    result.update(coverage=coverage, warnings=warnings)
    return result
