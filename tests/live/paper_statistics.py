"""Bounded, read-only statistics for one explicitly selected paper-test launch.

No command-line entry point, live IPC, database reads or report files. The test
runner may call run_statistics(emit), and redirect its JSON stdout as needed.
ATM_PAPER_STATS_LAUNCH is required; ATM_PAPER_STATS_START/END optionally select
UTC epoch seconds. Missing observations remain unknown, never synthetic zeros.
"""
from bisect import bisect_right
from collections import Counter, defaultdict, deque
import gzip
import json
import math
import os
from pathlib import Path
import re
import unittest
from common.logs import archive


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / 'logs/live/core/collection50_20261214_2321'
MAX_BYTES = 256 * 1024 * 1024
MAX_RECORDS = 250000
MAX_LINE = 2 * 1024 * 1024
ACCOUNT_IDS = {'ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03'}
TEMPERATURE_FIELDS = ('gpu_c', 'vram_c', 'cpu_c', 'ram_c')


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _memory_usage(total, used):
    if not _number(total) or not _number(used) or total <= 0 or not 0 <= used <= total:
        return {'bytes': None, 'pct': None}
    return {'bytes': used, 'pct': 100 * used / total}


def _analysis_readiness(analysis):
    """Count observed booleans separately from absent analysis/result fields."""
    rows = {}
    for item in (analysis if isinstance(analysis, list) else []):
        if isinstance(item, dict) and isinstance(item.get('code'), str) and item['code']:
            rows[item['code']] = item
    known = [item['nnaReady'] for item in rows.values() if type(item.get('nnaReady')) is bool]
    return {'analysisCount': len(rows) if rows else None,
            'nnaReadyCount': sum(value is True for value in known) if known else None,
            'nnaNotReadyCount': sum(value is False for value in known) if known else None,
            'nnaKnownCount': len(known) if rows else None,
            'nnaUnknownCount': len(rows) - len(known) if rows else None}


def distribution(values):
    """Finite observations and linearly interpolated sample percentiles."""
    values = sorted(value for value in values if _number(value))
    if not values:
        return {'count': 0, 'mean': None, 'p50': None, 'p95': None, 'max': None}
    def percentile(fraction):
        position = (len(values) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (position - lower)
    return {'count': len(values), 'mean': math.fsum(values) / len(values),
            'p50': percentile(0.5), 'p95': percentile(0.95), 'max': values[-1]}


def _latency_observations(item):
    """Only measured durations belonging to this exact accepted output."""
    timing = item.get('paperTiming')
    if not isinstance(timing, dict) or timing.get('openTime') != item.get('latestOutputTimestamp'):
        return {}
    result = {}
    for field in ('generation_ms', 'dispatchToTradeManager_ms'):
        value = timing.get(field)
        if _number(value) and value >= 0:
            result['analysis_' + field] = value
    rows = timing.get('dataTypes', {})
    for label in ('K', 'D', 'A', 'M'):
        row = rows.get(label, {}) if isinstance(rows, dict) else {}
        if not isinstance(row, dict):
            continue
        for field in ('apiToAnalyzer_ms', 'analyzerStreamHandling_ms',
                      'arrivalToGenerationStart_ms', 'arrivalToTradeManager_ms'):
            value = row.get(field)
            if _number(value) and value >= 0:
                result['analysis_' + label + '_' + field] = value
    return result


def _gaps(epochs, expected = None):
    epochs = sorted(set(epoch for epoch in epochs if _number(epoch)))
    gaps = [right - left for left, right in zip(epochs, epochs[1:])]
    return {'samples': len(epochs), 'firstEpoch': epochs[0] if epochs else None,
            'lastEpoch': epochs[-1] if epochs else None,
            'gapSeconds': distribution(gaps), 'expectedIntervalSeconds': expected,
            'gapsOverTwiceInterval': sum(gap > 2 * expected for gap in gaps) if expected else None}


def _previous_receipt(item):
    """TM emits this stamp only for an accepted output exactly 60 seconds earlier."""
    latest, received = item.get('latestOutputTimestamp'), item.get('paperPrevReceived_ns')
    if (type(latest) in (int, float) and 60 <= latest <= 2 ** 53 and latest % 60 == 0
            and type(received) is int and 0 < received <= 2 ** 63 - 1):
        return {latest - 60: received}
    return {}


def _additional_receipt_latencies(item, seen, start = None, end = None):
    """Consecutive receipts use acceptance-time windowing and shared latest dedup."""
    symbol = item.get('symbol')
    if not isinstance(symbol, str) or not symbol:
        return []
    values = []
    for timestamp, received in _consecutive_receipts(item).items():
        epoch = received / 1e9
        if (start is not None and epoch < start) or (end is not None and epoch >= end):
            continue
        key = (symbol, timestamp)
        if key not in seen:
            seen.add(key)
            values.append((received - (int(timestamp) + 60) * 1000000000) / 1e6)
    return values


def _consecutive_receipts(item):
    """Optional bounded history is usable only through a valid preceding minute."""
    receipts = _previous_receipt(item)
    earlier = item.get('paperEarlierReceived_ns')
    if not receipts or not isinstance(earlier, (tuple, list)) or len(earlier) > 3:
        return receipts
    latest = item['latestOutputTimestamp']
    for offset, received in enumerate(earlier, 2):
        timestamp = latest - offset * 60
        if timestamp < 0 or type(received) is not int or not 0 < received <= 2 ** 63 - 1:
            break
        receipts[timestamp] = received
    return receipts


def _output_observations(monitors, start = None, end = None):
    """Bounded examples of unseen minute outputs; never infer delivery failure."""
    previous, counts, examples = {}, Counter(), []
    for monitor in monitors:
        for item in monitor['analysis'] or []:
            if not isinstance(item, dict):
                continue
            status = item.get('chronologicalStatus')
            counts['staleSymbolObservations'] += int(status == 'stale')
            identity = tuple(item.get(key) for key in ('code', 'symbol', 'analyzer'))
            if not all(isinstance(value, str) and value for value in identity):
                continue
            timestamp = item.get('latestOutputTimestamp')
            if (item.get('status') != 'ANALYZING' or not _number(timestamp)
                    or timestamp % 60 or item.get('lastReceived') != timestamp):
                previous.pop(identity, None)
                continue
            prior = previous.get(identity)
            previous[identity] = (timestamp, monitor['epoch'])
            if prior is None or timestamp - prior[0] <= 60:
                continue
            first = prior[0] + 60
            last = timestamp - 60
            if start is not None:
                first = max(first, math.ceil(start / 60) * 60)
            if end is not None:
                last = min(last, (math.ceil(end / 60) - 1) * 60)
            count = max(0, int((last - first) // 60) + 1)
            if not count:
                continue
            counts['forwardJumpObservations'] += 1
            counts['unseenMinuteTimes'] += count
            receipts = _consecutive_receipts(item)
            paired = {time: accepted for time, accepted in receipts.items() if first <= time <= last}
            counts['unseenMinuteTimesWithReceiptEvidence'] += len(paired)
            counts['unseenMinuteTimesWithoutReceiptEvidence'] += count - len(paired)
            received = item.get('paperReceived_ns')
            for offset in range(min(count, 10 - len(examples))):
                unseen = first + offset * 60
                accepted = paired.get(unseen)
                examples.append({'code': identity[0], 'symbol': identity[1], 'analyzer': identity[2],
                                 'unseenOutputTimestamp': unseen,
                                 'paperReceived_ns': accepted,
                                 'barCloseToReceive_ms': (accepted - (int(unseen) + 60) * 1000000000) / 1e6 if accepted is not None else None,
                                 'previousOutputTimestamp': prior[0], 'nextOutputTimestamp': timestamp,
                                 'previousSampleEpochSeconds': prior[1],
                                 'nextSampleEpochSeconds': monitor['epoch'],
                                 'nextPaperReceived_ns': received if type(received) is int and received > 0 else None,
                                 'outputGapSeconds': timestamp - prior[0]})
    return {'staleSymbolObservations': counts['staleSymbolObservations'],
            'forwardJumpObservations': counts['forwardJumpObservations'],
            'unseenMinuteTimes': counts['unseenMinuteTimes'],
            'unseenMinuteTimesWithReceiptEvidence': counts['unseenMinuteTimesWithReceiptEvidence'],
            'unseenMinuteTimesWithoutReceiptEvidence': counts['unseenMinuteTimesWithoutReceiptEvidence'],
            'examples': examples,
            'limitation': 'Unseen minute times between consecutive valid ANALYZING observations are missing '
                          'latest-output observer samples, not proof of lost outputs. paperPrevReceived_ns establishes '
                          'TM acceptance and measured bar-close latency only for latestOutputTimestamp minus 60 seconds; '
                          'TM supplies this stamp only when the actual preceding output is exactly 60 seconds earlier. '
                          'Optional paperEarlierReceived_ns extends this evidence by at most three consecutive '
                          'minutes, ordered latest minus 120, 180 and 240 seconds; invalid or missing entries stop continuity. '
                          'Other unseen times remain unknown, not losses. Stale observations '
                          'are counted separately and may repeat an output. Only matching lastReceived and '
                          'latestOutputTimestamp minute boundaries qualify; invalid observations reset continuity. '
                          'Window edges and bounded log retention can censor gaps; examples are capped at 10.'}


def _epoch(row):
    for key in ('sampleEpochSeconds', 'epoch', 'started_epoch'):
        if _number(row.get(key)):
            return row[key]
    return None


def _files(directory, launch):
    names = {f'db_stages_{launch:03d}.jsonl', f'db_timing_{launch:03d}.jsonl'}
    selected = {}
    candidates = archive.paths_for(directory, 'paper_*.jsonl')
    for name in sorted(names):
        candidates.extend(archive.paths_for(directory, name))
    for path in candidates:
        logical = re.sub(r'\.(?:gz|zst)$', '', path.name)
        match = re.search(r'(\d+)\.jsonl$', logical)
        if match and int(match.group(1)) == launch:
            selected[logical] = path
    if len(selected) > 64:
        raise ValueError('Statistics input exceeds 64 files for one launch')
    return [selected[name] for name in sorted(selected)]


def _compressed_read(stream, path, allowance, record_allowance, budget, report):
    """Bound decompressed bytes; a prefix never claims recent-tail coverage."""
    retained, consumed, line = deque(maxlen=record_allowance), 0, 0
    report.update(compressed=True, readMode='bounded_decompressed_prefix', tailMode=False,
                  headBytesSkipped=0, uncompressedSizeUnknown=True)
    while consumed < allowance:
        raw = stream.readline(min(MAX_LINE+1, allowance-consumed))
        consumed += len(raw)
        budget['bytesRead'] += len(raw)
        line += 1
        if not raw:
            break
        if len(raw) > MAX_LINE:
            raise ValueError('Statistics input exceeds the bounded JSON line size')
        if not raw.endswith(b'\n'):
            budget['incompleteTailLines'] += 1
            break
        try:
            row = json.loads(raw.decode('utf-8-sig'))
        except (ValueError, UnicodeError):
            budget['invalidLines'] += 1
            continue
        budget['recordsScanned'] += 1
        if not isinstance(row, dict) or not isinstance(row.get('event'), str):
            budget['invalidLines'] += 1
            continue
        if len(retained) == record_allowance:
            budget['recordsDroppedFromHead'] += 1
        retained.append((line, row))
    report['recentTailUnavailable'] = consumed >= allowance
    if report['recentTailUnavailable']:
        budget['boundedStop'] = True
    budget['recordsRead'] += len(retained)
    for retained_line, row in retained:
        epoch = _epoch(row)
        if epoch is not None:
            if report['firstRetainedEpoch'] is None:
                report['firstRetainedEpoch'] = epoch
            report['lastRetainedEpoch'] = epoch
        yield path.name, retained_line, row


def _read(paths, budget):
    """Split the read bound across files and seek to each file's recent tail."""
    for file_index, path in enumerate(paths):
        if path.is_symlink():
            raise ValueError('Linked statistics inputs are not supported')
        size = path.stat().st_size
        available = budget['maxBytes'] - budget['bytesRead']
        allowance = min(size, available // (len(paths) - file_index))
        offset = max(0, size - allowance)
        report = {'name': path.name, 'snapshotBytes': size, 'headBytesSkipped': offset,
                  'tailMode': offset > 0, 'firstRetainedEpoch': None, 'lastRetainedEpoch': None}
        budget['files'].append(report)
        record_allowance = max(1, (MAX_RECORDS - budget['recordsRead']) // (len(paths) - file_index))
        retained = deque(maxlen = record_allowance)
        with archive.open_binary(path) as stream:
            if path.name.endswith(('.gz', '.zst')) or isinstance(stream, (gzip.GzipFile, archive._ForwardReader)):
                yield from _compressed_read(stream, path, max(0, available // (len(paths)-file_index)),
                                            record_allowance, budget, report)
                continue
            # Retain the bounded identity/symbol header even when seeking a tail.
            if offset:
                header = stream.readline(min(MAX_LINE + 1, allowance))
                budget['bytesRead'] += len(header)
                allowance -= len(header)
                if header.endswith(b'\n') and len(header) <= MAX_LINE:
                    try:
                        row = json.loads(header.decode('utf-8-sig'))
                        if isinstance(row, dict) and row.get('event') in ('stage_start', 'timing_start', 'performance_start'):
                            yield path.name, 1, row
                    except (ValueError, UnicodeError):
                        budget['invalidLines'] += 1
                if allowance > 0:
                    allowance -= 1
                offset = max(offset, size - allowance)
                stream.seek(offset)
                # The seek may land inside JSON. Discard only that partial line.
                if offset > 0 and allowance > 0:
                    stream.seek(offset - 1)
                    boundary = stream.read(1)
                    budget['bytesRead'] += 1
                    if boundary != b'\n':
                        skipped = stream.readline(min(MAX_LINE + 1, allowance))
                        allowance -= len(skipped)
                        budget['bytesRead'] += len(skipped)
                budget['tailFiles'] += 1
            report['headBytesSkipped'] = stream.tell()
            remaining, line = min(size - stream.tell(), allowance), 0
            while remaining > 0:
                allowed = min(MAX_LINE + 1, remaining, budget['maxBytes'] - budget['bytesRead'])
                if allowed <= 0:
                    budget['boundedStop'] = True
                    break
                raw = stream.readline(allowed)
                remaining -= len(raw)
                budget['bytesRead'] += len(raw)
                line += 1
                if not raw:
                    break
                if len(raw) > MAX_LINE:
                    raise ValueError('Statistics input exceeds the bounded JSON line size')
                if not raw.endswith(b'\n'):
                    if remaining > 0:
                        budget['boundedStop'] = True
                        return
                    budget['incompleteTailLines'] += 1
                    break
                try:
                    row = json.loads(raw.decode('utf-8-sig'))
                except (ValueError, UnicodeError):
                    budget['invalidLines'] += 1
                    continue
                budget['recordsScanned'] += 1
                if not isinstance(row, dict) or not isinstance(row.get('event'), str):
                    budget['invalidLines'] += 1
                    continue
                if len(retained) == record_allowance:
                    budget['recordsDroppedFromHead'] += 1
                retained.append((None if offset else line, row))
            budget['recordsRead'] += len(retained)
            for retained_line, row in retained:
                epoch = _epoch(row)
                if epoch is not None:
                    if report['firstRetainedEpoch'] is None:
                        report['firstRetainedEpoch'] = epoch
                    report['lastRetainedEpoch'] = epoch
                yield path.name, retained_line, row


def cpu_delta(previous, current):
    """Only compare cumulative counters for identities present in both snapshots."""
    elapsed = current['epoch'] - previous['epoch']
    if elapsed <= 0:
        return None
    shared = set(previous['members']) & set(current['members'])
    deltas = []
    reset = 0
    for identity in shared:
        first, last = previous['members'][identity], current['members'][identity]
        if _number(first) and _number(last):
            if last >= first:
                deltas.append(last - first)
            else:
                reset += 1
    total = math.fsum(deltas)
    return {'elapsedSeconds': elapsed, 'cpuSeconds': total if deltas else None,
            'oneCorePct': 100 * total / elapsed if deltas else None,
            'matchedIdentities': len(deltas), 'counterResets': reset,
            'appearedIdentities': len(set(current['members']) - set(previous['members'])),
            'disappearedIdentities': len(set(previous['members']) - set(current['members']))}


def _tree(row, launch):
    tree = row.get('process_tree', {})
    if (tree.get('root_pid') != launch['main'] or not _number(tree.get('root_created_epoch'))
            or abs(tree['root_created_epoch'] - launch['created']) > 0.1):
        return None
    epoch = tree.get('started_epoch', row.get('epoch'))
    if not _number(epoch):
        return None
    members = {(item.get('pid'), item.get('created_epoch')): item.get('cpu_total_seconds')
               for item in tree.get('members', [])
               if type(item.get('pid')) is int and _number(item.get('created_epoch'))}
    totals = tree.get('totals', {})
    return {'epoch': epoch, 'members': members, 'rss_bytes': totals.get('rss_bytes'),
            'private_bytes': totals.get('private_bytes'),
            'processes': tree.get('process_count'), 'errors': len(tree.get('errors', [])),
            'privateContributors': tree.get('contributing_processes', {}).get('private_bytes'),
            'rssContributors': tree.get('contributing_processes', {}).get('rss_bytes')}


def _load(monitor, analyzer_status):
    analyses = monitor.get('analysis')
    accounts = monitor.get('accounts')
    if not isinstance(analyses, list) or not isinstance(accounts, list):
        return None
    if any(item.get('id') not in ACCOUNT_IDS or type(item.get('tradeStatus')) is not bool for item in accounts):
        return None
    count = analyzer_status.get('nRunningAnalyzers') if analyzer_status else None
    return (count if type(count) is int else None, _analysis_readiness(analyses)['analysisCount'],
            sum(item['tradeStatus'] is True for item in accounts))


def _db_statistics(snapshots, symbols):
    first = {}
    required = defaultdict(set)
    first_snapshot = {}
    present_on_first = set()
    metric_null = Counter()
    snapshot_phases = Counter()
    minute_symbols = defaultdict(set)
    for row in sorted(snapshots, key = lambda item: item['started_epoch']):
        minute = row.get('minute')
        if not _number(minute):
            continue
        first_snapshot.setdefault(minute, row['started_epoch'])
        snapshot_phases[str(row.get('phase', 'unknown'))] += 1
        selected = symbols or set(row.get('agg_required_symbols', []))
        minute_symbols[minute].update(selected)
        required[minute].update(row.get('agg_required_symbols', []))
        for table in ('klines', 'depths', 'metrics', 'aggtrades'):
            query = row.get('queries', {}).get(table, {})
            ended = query.get('ended_epoch')
            missing = query.get('missing_symbols')
            if query.get('status') != 'ok' or not _number(ended) or not isinstance(missing, list):
                continue
            for symbol in selected - set(missing):
                key = (minute, symbol, table)
                first.setdefault(key, ended)
                if row['started_epoch'] == first_snapshot[minute]:
                    present_on_first.add(key)
        for field, missing in row.get('metric_null_symbols', {}).items():
            if isinstance(missing, list):
                metric_null[field] += len(missing)
    rows = defaultdict(list)
    required_rows, kdm_minutes, all_minutes = [], [], []
    incomplete_kdm = incomplete_all = 0
    for (minute, symbol, table), epoch in first.items():
        if table != 'aggtrades' or symbol in required[minute]:
            rows[table].append(epoch - minute - 60)
    for minute, selected in minute_symbols.items():
        close = minute + 60
        kdm = [first.get((minute, symbol, table)) for symbol in selected
               for table in ('klines', 'depths', 'metrics')]
        agg = [first.get((minute, symbol, 'aggtrades')) for symbol in required[minute]]
        required_rows.extend(epoch - close for epoch in agg if epoch is not None)
        if selected and all(epoch is not None for epoch in kdm):
            kdm_minutes.append(max(kdm) - close)
            if all(epoch is not None for epoch in agg):
                all_minutes.append(max(kdm + agg) - close)
            else:
                incomplete_all += 1
        else:
            incomplete_kdm += 1
            incomplete_all += 1
    return {'snapshots': len(snapshots), 'distinctMinutes': len(minute_symbols),
            'selectionKnown': bool(symbols), 'selectionSymbols': len(symbols),
            'requiredAggtradeRows': sum(len(value) for value in required.values()),
            'observedRequiredAggtradeRows': len(required_rows),
            'snapshotPhases': dict(snapshot_phases),
            'firstObservedRowDelaySeconds': {key: distribution(rows[key])
                                            for key in ('klines', 'depths', 'metrics')},
            'requiredAggtradeRowDelaySeconds': distribution(required_rows),
            'allSymbolsKDMCompletionSeconds': distribution(kdm_minutes),
            'allSymbolsKDMAndRequiredACompletionSeconds': distribution(all_minutes),
            'incompleteKDMMinutes': incomplete_kdm, 'incompleteRequiredAMinutes': incomplete_all,
            'rowsAlreadyPresentOnFirstSnapshot': len(present_on_first),
            'metricNullSymbolObservations': dict(metric_null),
            'limitation': 'First observed query completion is an upper bound on visibility, not commit time. '
                          'Separate table reads are not atomic. First-snapshot rows are left censored. '
                          'Metric NULL fields do not imply missing rows; A is required only for observed positive-trade symbols.'}


def summarize(directory = DIRECTORY, launch = None, start = None, end = None, max_bytes = MAX_BYTES):
    """Summarize sanitized known schemas from one launch, returning JSON data."""
    if type(launch) is not int or not 1 <= launch <= 999:
        raise ValueError('An explicit launch number in 1..999 is required')
    if any(value is not None and not _number(value) for value in (start, end)) or (
            start is not None and end is not None and start >= end):
        raise ValueError('Optional statistics range must be finite increasing UTC epoch seconds')
    if type(max_bytes) is not int or not 1 <= max_bytes <= 1024 * 1024 * 1024:
        raise ValueError('Statistics byte bound must be in 1..1073741824')
    directory = Path(directory).resolve(strict = True)
    launch_path = directory / f'launch_{launch:02d}.json'
    if launch_path.is_symlink() or launch_path.stat().st_size > 65536:
        raise ValueError('Invalid bounded launch record')
    identity = json.loads(launch_path.read_text(encoding = 'utf-8-sig'))
    if type(identity.get('main')) is not int or not _number(identity.get('created')):
        raise ValueError('Launch identity is missing')
    budget = {'maxBytes': max_bytes, 'maxRetainedRecords': MAX_RECORDS,
              'bytesRead': 0, 'recordsRead': 0, 'recordsScanned': 0, 'recordsDroppedFromHead': 0, 'invalidLines': 0,
              'incompleteTailLines': 0, 'boundedStop': False, 'tailFiles': 0, 'files': []}
    hosts, trees, snapshots, monitors, monitor_references, phases, temperatures = [], [], [], [], [], [], []
    analyzer_pids, symbols, events = {}, set(), Counter()
    pending_status = {}
    logical_cpus = None
    def inside(epoch):
        return _number(epoch) and (start is None or epoch >= start) and (end is None or epoch < end)
    for source, line, row in _read(_files(directory, launch), budget):
        event, epoch = row['event'], _epoch(row)
        if event == 'performance_start':
            if row.get('pid') != identity['main'] or abs(row.get('created', 0) - identity['created']) > 0.1:
                raise ValueError('Performance log belongs to another process identity')
            logical_cpus = row.get('logical_cpus')
        if event in ('stage_start', 'timing_start'):
            if row.get('pid') != identity['main'] or not _number(row.get('process_created_epoch')) or abs(
                    row['process_created_epoch'] - identity['created']) > 0.1:
                raise ValueError('Database observer log belongs to another process identity')
        if event == 'timing_start':
            symbols.update(row.get('symbols', []))
        if event == 'paper_analyzer_status':
            pending_status[source] = row
            for analyzer in row.get('analyzers', []):
                if type(analyzer.get('pid')) is int and isinstance(analyzer.get('name'), str):
                    analyzer_pids[analyzer['pid']] = analyzer['name']
        monitor = None
        if event == 'paper_monitor_sample' and _number(epoch):
            monitor = {'epoch': epoch, 'load': _load(row, pending_status.get(source)),
                       'analysis': row.get('analysis') if isinstance(row.get('analysis'), list) else None}
            monitor_references.append(monitor)
        if event.startswith('paper_') and event not in ('paper_monitor_sample', 'paper_analysis_status'):
            phase = {'source': source, 'line': line, 'event': event, 'epoch': epoch,
                     'timing': 'recorded' if epoch is not None else 'not recorded'}
            for key in ('mode', 'nAnalyzers', 'nRunningAnalyzers', 'target', 'analyses', 'ready', 'expected'):
                if type(row.get(key)) in (str, int, bool):
                    phase[key] = row[key]
            if epoch is None or inside(epoch):
                phases.append(phase)
        if not inside(epoch):
            continue
        events[event] += 1
        if event == 'host_sample':
            hosts.append({key: row.get(key) for key in ('epoch', 'cpu_pct', 'gpu_pct', 'vram_used_bytes',
                                                       'vram_total_bytes', 'ram_available_bytes', 'ram_total_bytes',
                                                       'late_ms', 'sample_ms')})
        elif event == 'temperature_sample':
            temperatures.append({'epoch': epoch, **{key: row.get(key) for key in TEMPERATURE_FIELDS}})
        elif event == 'stage_sample':
            tree = _tree(row, identity)
            if tree is not None:
                trees.append(tree)
        elif event == 'timing_snapshot':
            snapshots.append(row)
        elif event == 'paper_monitor_sample':
            monitors.append(monitor)
    trees.sort(key = lambda item: item['epoch'])
    hosts.sort(key = lambda item: item['epoch'])
    monitors.sort(key = lambda item: item['epoch'])
    temperatures.sort(key = lambda item: item['epoch'])
    monitor_references.sort(key = lambda item: item['epoch'])
    monitor_reference_epochs = [item['epoch'] for item in monitor_references]
    monitor_epochs = [item['epoch'] for item in monitors]
    tree_epochs = [item['epoch'] for item in trees]
    def load_at(epoch, tree = None):
        index = bisect_right(monitor_reference_epochs, epoch) - 1
        if index >= 0 and epoch - monitor_reference_epochs[index] <= 90 and monitor_references[index]['load'] is not None:
            return monitor_references[index]['load']
        if tree is None:
            index = bisect_right(tree_epochs, epoch) - 1
            tree = trees[index] if index >= 0 and epoch - tree_epochs[index] <= 10 else None
        count = len({analyzer_pids[pid] for pid, created in tree['members'] if pid in analyzer_pids}) if tree else None
        return (count, None, None)
    groups = {}
    def group(load):
        if load not in groups:
            groups[load] = {'epochs': [], 'series': defaultdict(list), 'cpuPairs': [],
                            'partialMemorySamples': 0, 'processErrors': 0, 'analyzerTimes': {}, 'snapshots': [],
                            'temperatures': [], 'readiness': []}
        return groups[load]
    for snapshot in snapshots:
        bucket = group(load_at(snapshot['started_epoch']))
        bucket['epochs'].append(snapshot['started_epoch'])
        bucket['snapshots'].append(snapshot)
    for tree in trees:
        bucket = group(load_at(tree['epoch'], tree))
        bucket['epochs'].append(tree['epoch'])
        for key in ('rss_bytes', 'private_bytes', 'processes'):
            bucket['series'][key].append(tree.get(key))
        bucket['partialMemorySamples'] += int(tree['privateContributors'] != tree['processes'] or
                                               tree['rssContributors'] != tree['processes'])
        bucket['processErrors'] += tree['errors']
    for previous, current in zip(trees, trees[1:]):
        load = load_at(current['epoch'], current)
        if load != load_at(previous['epoch'], previous):
            continue
        delta = cpu_delta(previous, current)
        if delta is not None:
            bucket = group(load)
            bucket['cpuPairs'].append(delta)
            bucket['series']['tree_one_core_cpu_pct'].append(delta['oneCorePct'])
    for host in hosts:
        bucket = group(load_at(host['epoch']))
        bucket['epochs'].append(host['epoch'])
        for key in ('cpu_pct', 'gpu_pct', 'vram_used_bytes', 'late_ms', 'sample_ms'):
            bucket['series']['host_' + key].append(host.get(key))
        total, available = host.get('ram_total_bytes'), host.get('ram_available_bytes')
        ram = _memory_usage(total, total - available if _number(total) and _number(available) else None)
        vram = _memory_usage(host.get('vram_total_bytes'), host.get('vram_used_bytes'))
        bucket['series']['host_ram_used_bytes'].append(ram['bytes'])
        bucket['series']['host_ram_used_pct'].append(ram['pct'])
        bucket['series']['host_vram_used_pct'].append(vram['pct'])
    for temperature in temperatures:
        bucket = group(load_at(temperature['epoch']))
        bucket['epochs'].append(temperature['epoch'])
        bucket['temperatures'].append(temperature)
    seen_nna, seen_analyzer, seen_latency = set(), set(), set()
    invalid_receipts = Counter()
    for monitor in monitors:
        bucket = group(monitor['load'] or load_at(monitor['epoch']))
        bucket['epochs'].append(monitor['epoch'])
        readiness = {'epoch': monitor['epoch'], **_analysis_readiness(monitor['analysis'])}
        bucket['readiness'].append(readiness)
        for key, value in readiness.items():
            if key != 'epoch':
                bucket['series']['monitor_' + key].append(value)
        for item in monitor['analysis'] or []:
            if not isinstance(item, dict):
                continue
            symbol, timestamp = item.get('symbol'), item.get('latestOutputTimestamp')
            latency_key = (item.get('code'), item.get('analyzer'), item.get('paperReceived_ns'), timestamp)
            if latency_key not in seen_latency:
                seen_latency.add(latency_key)
                for field, value in _latency_observations(item).items():
                    bucket['series'][field].append(value)
            value, received = item.get('barCloseToReceive_ms'), item.get('paperReceived_ns')
            if isinstance(symbol, str) and _number(timestamp):
                key = (symbol, timestamp)
                if key not in seen_nna:
                    if _number(value) and type(received) is int:
                        seen_nna.add(key)
                        bucket['series']['bar_close_to_tm_receive_ms'].append(value)
                        invalid_receipts['before_bar_close'] += int(value < 0)
                    else:
                        invalid_receipts['missing_receipt_timestamp'] += 1
            for receipt_value in _additional_receipt_latencies(item, seen_nna, start, end):
                bucket['series']['bar_close_to_tm_receive_ms'].append(receipt_value)
                invalid_receipts['before_bar_close'] += int(receipt_value < 0)
            status = item.get('chronologicalStatus')
            if status in ('stale', 'future', 'empty'):
                invalid_receipts[status + '_symbol_observations'] += 1
            analyzer, average = item.get('analyzer'), item.get('averageAnalysisGenerationTime_ns')
            key = (monitor['epoch'], analyzer)
            if isinstance(analyzer, str) and _number(average) and key not in seen_analyzer:
                seen_analyzer.add(key)
                bucket['series']['analyzer_average_generation_ns'].append(average)
                bucket['analyzerTimes'].setdefault(analyzer, []).append(average)
    loads = []
    for load, bucket in groups.items():
        pairs = bucket['cpuPairs']
        usable = [item for item in pairs if item['cpuSeconds'] is not None]
        cpu_seconds = math.fsum(item['cpuSeconds'] for item in usable)
        elapsed = math.fsum(item['elapsedSeconds'] for item in usable)
        one_core = 100 * cpu_seconds / elapsed if elapsed else None
        loads.append({'load': {'analyzers': load[0], 'analyses': load[1], 'activeVirtualAccounts': load[2]},
                      'observed': _gaps(bucket['epochs']),
                      'statistics': {key: distribution(values) for key, values in bucket['series'].items()},
                      'temperatureCelsius': {key: distribution([item.get(key) for item in bucket['temperatures']])
                                             for key in TEMPERATURE_FIELDS},
                      'temperatureObservedSamples': len(bucket['temperatures']),
                      'analysisReadinessSamples': bucket['readiness'],
                      'cpu': {'pairedSamples': len(pairs), 'usablePairs': len(usable),
                              'pairedElapsedSeconds': elapsed, 'matchedCpuSeconds': cpu_seconds if usable else None,
                              'weightedOneCorePct': one_core,
                              'weightedHostCapacityPct': one_core / logical_cpus if one_core is not None and
                                                         type(logical_cpus) is int and logical_cpus > 0 else None,
                              'matchedIdentityObservations': sum(item['matchedIdentities'] for item in pairs),
                              'appearedIdentityObservations': sum(item['appearedIdentities'] for item in pairs),
                              'disappearedIdentityObservations': sum(item['disappearedIdentities'] for item in pairs),
                              'counterResets': sum(item['counterResets'] for item in pairs)},
                      'perAnalyzerAverageAnalysisGeneration_ns': {key: distribution(values)
                                                                for key, values in bucket['analyzerTimes'].items()},
                      'database': _db_statistics(bucket['snapshots'], symbols),
                      'partialMemorySamples': bucket['partialMemorySamples'],
                      'processSampleErrors': bucket['processErrors']})
    return {'event': 'paper_statistics', 'launch': launch, 'mainPid': identity['main'],
            'processCreatedEpoch': identity['created'], 'launchEpoch': identity.get('launch_epoch'),
            'range': {'startInclusive': start, 'endExclusive': end}, 'logicalCpus': logical_cpus,
            'input': budget, 'events': dict(events), 'phases': phases, 'loads': loads,
            'sampling': {'host': _gaps([item['epoch'] for item in hosts], 5),
                         'temperature': _gaps([item['epoch'] for item in temperatures]),
                         'processTree': _gaps(tree_epochs, 5), 'paperMonitor': _gaps(monitor_epochs),
                         'databaseSnapshots': _gaps([item['started_epoch'] for item in snapshots])},
            'analysisReceiptObservations': dict(invalid_receipts),
            'analysisOutputObservations': _output_observations(monitors, start, end),
            'database': _db_statistics(snapshots, symbols),
            'temperatureCelsius': {key: distribution([item.get(key) for item in temperatures])
                                   for key in TEMPERATURE_FIELDS},
            'limitations': ['Null load dimensions mean no timed evidence; no monitor yet is not zero accounts/analyses.',
                            'Monitor load carries forward at most 90 seconds; host/process joins use a preceding tree within 10 seconds.',
                            'Without monitors, analyzer counts are observed PID/name matches from status records, not configured capacity.',
                            'Untimed phase events cannot establish exact transition times; file modification times are not used.',
                            'CPU uses adjacent same PID+created counters; new/exited identities are excluded from that interval.',
                            'RSS/private are totals within one sequential tree snapshot, not summed per-process lifetime peaks; shared RSS can double count.',
                            'GPU and VRAM describe GPU 0 host-wide; CPU percent in host samples is also host-wide.',
                            'RAM/VRAM used percent measures memory capacity consumption, separately from GPU computation utilization.',
                            'Temperatures are Celsius sensor observations from the separate temperature log; unsupported values stay null and contribute no valid samples.',
                            'Analysis/NNA-ready counts describe each monitor sample, not new inference completions; absent or entirely unknown fields are not zero results.',
                            'Analyzer averages are sampler observations of averageAnalysisGenerationTime_ns, not individual inference timings.',
                            'Detailed paper latency samples one closed minute per five minutes, staggered by symbol; basic receipt remains every accepted minute. K/D/A/M missing stamps stay unknown. Generation includes raw replay, indicators, NNA, retention and linearization, not isolated inference. API stamps measure API dispatch to Analyzer handler, not exchange arrival. Monitor polling can miss outputs.',
                            'Receipt latency is deduplicated by symbol/openTime and measures bar close to TM acceptance, not model inference. Optional paperPrevReceived_ns identifies latestOutputTimestamp minus 60 seconds, guaranteed by TM. Optional paperEarlierReceived_ns extends valid preceding receipt evidence by up to three consecutive minutes in latest minus 120, 180, 240 order. These receipts contribute only acceptance times inside the requested window, assigned to the observing monitor load; latest-field behavior is unchanged.',
                            'Reads seek to recent file tails when byte limits apply; first/last retained epochs and skipped bytes disclose range censoring.',
                            'Append tails, bounded reads, missing samples and requested time windows can censor observations.']}


def run_statistics(emit):
    """Runner hook; emits one JSON object and never opens live connections."""
    launch = int(os.environ['ATM_PAPER_STATS_LAUNCH'])
    start = float(os.environ['ATM_PAPER_STATS_START']) if os.environ.get('ATM_PAPER_STATS_START') else None
    end = float(os.environ['ATM_PAPER_STATS_END']) if os.environ.get('ATM_PAPER_STATS_END') else None
    maximum = int(os.environ.get('ATM_PAPER_STATS_MAX_BYTES', str(MAX_BYTES)))
    result = summarize(launch = launch, start = start, end = end, max_bytes = maximum)
    emit(result['event'], **{key: value for key, value in result.items() if key != 'event'})
    return result


class PaperStatisticsTests(unittest.TestCase):
    def test_burst_receipts_continuity_validation_and_boundaries(self):
        item = {'symbol': 'KNCUSDT', 'latestOutputTimestamp': 300,
                'paperPrevReceived_ns': 303000000000,
                'paperEarlierReceived_ns': [302000000000, 301000000000, 300000000000]}
        expected = {240: 303000000000, 180: 302000000000,
                    120: 301000000000, 60: 300000000000}
        self.assertEqual(_consecutive_receipts(item), expected)
        self.assertEqual(_consecutive_receipts(dict(item, paperEarlierReceived_ns =
                         tuple(item['paperEarlierReceived_ns']))), expected)
        for value in (None, {}, 'invalid', [1, 2, 3, 4]):
            self.assertEqual(_consecutive_receipts(dict(item, paperEarlierReceived_ns = value)),
                             {240: 303000000000})
        for value in (None, True, 0, -1, 1.5, 2 ** 63):
            self.assertEqual(_consecutive_receipts(dict(item, paperEarlierReceived_ns =
                             [302000000000, value, 300000000000])),
                             {240: 303000000000, 180: 302000000000})
        self.assertEqual(_consecutive_receipts(dict(item, paperPrevReceived_ns = None)), {})
        self.assertEqual(_consecutive_receipts(dict(item, latestOutputTimestamp = 60)),
                         {0: 303000000000})
        self.assertEqual(_additional_receipt_latencies(item, set(), 301, 303), [62000, 121000])
        seen = {('KNCUSDT', 300), ('KNCUSDT', 180)}
        self.assertEqual(_additional_receipt_latencies(item, seen), [3000, 121000, 180000])
        self.assertEqual(_additional_receipt_latencies(item, seen), [])
        # A subsequent latest observation and its overlapping history share keys.
        next_item = dict(item, latestOutputTimestamp = 360,
                         paperPrevReceived_ns = 363000000000,
                         paperEarlierReceived_ns = [303000000000, 302000000000])
        self.assertEqual(_additional_receipt_latencies(next_item, seen), [])

    def test_three_bar_burst_has_receipt_evidence_for_both_unseen_minutes(self):
        def monitor(timestamp, **fields):
            return {'epoch': timestamp + 61, 'analysis': [dict(
                    code = 'PAPER_KNCUSDT', symbol = 'KNCUSDT', analyzer = 'Analyzer1',
                    status = 'ANALYZING', lastReceived = timestamp,
                    latestOutputTimestamp = timestamp, **fields)]}
        result = _output_observations([monitor(60), monitor(240,
                    paperPrevReceived_ns = 243000000000,
                    paperEarlierReceived_ns = [242000000000])])
        self.assertEqual(result['unseenMinuteTimes'], 2)
        self.assertEqual(result['unseenMinuteTimesWithReceiptEvidence'], 2)
        self.assertEqual(result['unseenMinuteTimesWithoutReceiptEvidence'], 0)
        self.assertEqual([row['barCloseToReceive_ms'] for row in result['examples']],
                         [62000, 3000])

    def test_previous_receipt_dedup_and_acceptance_window(self):
        item = {'symbol': 'BTCUSDT', 'latestOutputTimestamp': 240,
                'paperPrevReceived_ns': 243000000000}
        seen = {('BTCUSDT', 240)}  # Latest fields have already contributed this output.
        self.assertEqual(_additional_receipt_latencies(item, seen, 180, 300), [3000])
        self.assertEqual(_additional_receipt_latencies(item, seen, 180, 300), [])
        self.assertEqual(_additional_receipt_latencies(item, set(), 244, 300), [])
        self.assertEqual(_additional_receipt_latencies(item, {('BTCUSDT', 180)}), [])
        self.assertEqual(_additional_receipt_latencies({'symbol': 'BTCUSDT'}, set()), [])
        self.assertEqual(_additional_receipt_latencies(item, set(), 243, 244), [3000])
        self.assertEqual(_additional_receipt_latencies(item, set(), 182, 243), [])
        timestamp = 1797367320
        precise = {'symbol': 'BTCUSDT', 'latestOutputTimestamp': timestamp + 60,
                   'paperPrevReceived_ns': (timestamp + 60) * 1000000000 + 1}
        self.assertEqual(_additional_receipt_latencies(precise, set()), [0.000001])

    def test_previous_receipt_rejects_malformed_and_missing_stamps(self):
        self.assertEqual(_previous_receipt({'latestOutputTimestamp': 120,
                         'paperPrevReceived_ns': 121000000000}), {60: 121000000000})
        for value in (None, {}, 'invalid', True, -1, 0, 1.5, 2 ** 10000):
            self.assertEqual(_previous_receipt({'latestOutputTimestamp': 120,
                             'paperPrevReceived_ns': value}), {})
        for value in (None, {}, True, 61, -60, 0, 2 ** 10000, float('inf'), float('nan')):
            self.assertEqual(_previous_receipt({'latestOutputTimestamp': value,
                             'paperPrevReceived_ns': 121000000000}), {})
        self.assertEqual(_previous_receipt({'latestOutputTimestamp': 120}), {})

    def test_jump_receipts_distinguish_known_acceptance_from_unknown(self):
        def monitor(epoch, timestamp, received = None):
            return {'epoch': epoch, 'analysis': [{'code': 'PAPER_BTCUSDT', 'symbol': 'BTCUSDT',
                    'analyzer': 'Analyzer1', 'status': 'ANALYZING', 'lastReceived': timestamp,
                    'latestOutputTimestamp': timestamp, 'paperPrevReceived_ns': received}]}
        rows = [monitor(121, 60), monitor(361, 300, 303000000000)]
        result = _output_observations(rows)
        self.assertEqual(result['unseenMinuteTimes'], 3)
        self.assertEqual(result['unseenMinuteTimesWithReceiptEvidence'], 1)
        self.assertEqual(result['unseenMinuteTimesWithoutReceiptEvidence'], 2)
        self.assertEqual(result['examples'][2]['paperReceived_ns'], 303000000000)
        self.assertEqual(result['examples'][2]['barCloseToReceive_ms'], 3000)
        self.assertIsNone(result['examples'][1]['paperReceived_ns'])
        self.assertIsNone(result['examples'][1]['barCloseToReceive_ms'])
        self.assertEqual(_output_observations(rows, start = 181)['unseenMinuteTimesWithReceiptEvidence'], 1)
        old = _output_observations([monitor(121, 60), monitor(361, 300)])
        self.assertEqual(old['unseenMinuteTimesWithReceiptEvidence'], 0)
        self.assertEqual(old['unseenMinuteTimesWithoutReceiptEvidence'], 3)

    def test_unseen_minutes_are_separate_from_stale_observations(self):
        def monitor(epoch, timestamp, **changes):
            item = {'code': 'PAPER_ZRXUSDT', 'symbol': 'ZRXUSDT', 'analyzer': 'Analyzer1',
                    'status': 'ANALYZING', 'lastReceived': timestamp,
                    'latestOutputTimestamp': timestamp, 'paperReceived_ns': 123,
                    'chronologicalStatus': 'stale'}
            item.update(changes)
            return {'epoch': epoch, 'analysis': [item]}
        rows = [monitor(1797367381, 1797367320), monitor(1797367501, 1797367440)]
        result = _output_observations(rows)
        self.assertEqual(result['unseenMinuteTimes'], 1)
        self.assertEqual(result['staleSymbolObservations'], 2)
        self.assertEqual(result['examples'][0]['unseenOutputTimestamp'], 1797367380)
        self.assertEqual(result['examples'][0]['previousSampleEpochSeconds'], 1797367381)
        self.assertEqual(result['examples'][0]['nextPaperReceived_ns'], 123)
        self.assertEqual(_output_observations(rows, end = 1797367380)['unseenMinuteTimes'], 0)
        self.assertEqual(_output_observations(rows, start = 1797367381)['unseenMinuteTimes'], 0)
        changed = [rows[0], monitor(1797367501, 1797367440, analyzer = 'Analyzer2')]
        self.assertEqual(_output_observations(changed)['unseenMinuteTimes'], 0)
        invalid = monitor(1797367390, 1797367320, status = 'IDLE')
        self.assertEqual(_output_observations([rows[0], invalid, rows[1]])['unseenMinuteTimes'], 0)
        bounded = _output_observations([monitor(1, 60), monitor(2, 6000, paperReceived_ns = -1)])
        self.assertEqual(bounded['unseenMinuteTimes'], 98)
        self.assertEqual(len(bounded['examples']), 10)
        self.assertIsNone(bounded['examples'][0]['nextPaperReceived_ns'])

    def test_memory_capacity_percent_and_missing_temperature_samples(self):
        self.assertEqual(_memory_usage(100, 25), {'bytes': 25, 'pct': 25.0})
        self.assertEqual(_memory_usage(100, 0), {'bytes': 0, 'pct': 0.0})
        for total, used in ((None, 25), (100, None), (0, 0), (100, 101), (100, -1)):
            self.assertEqual(_memory_usage(total, used), {'bytes': None, 'pct': None})
        self.assertEqual(distribution([None, 70.0, None, 72.0])['count'], 2)
        self.assertEqual(distribution([None, None])['mean'], None)

    def test_observed_analysis_and_nna_ready_counts_remain_distinct(self):
        rows = [{'code': 'PAPER_BTCUSDT', 'nnaReady': True},
                {'code': 'PAPER_ETHUSDT', 'nnaReady': False}, {'code': 'PAPER_LTCUSDT', 'nnaReady': None}]
        self.assertEqual(_analysis_readiness(rows), {'analysisCount': 3, 'nnaReadyCount': 1,
                         'nnaNotReadyCount': 1, 'nnaKnownCount': 2, 'nnaUnknownCount': 1})
        self.assertEqual(_analysis_readiness(rows[1:2])['nnaReadyCount'], 0)
        self.assertIsNone(_analysis_readiness(rows[2:])['nnaReadyCount'])
        self.assertIsNone(_analysis_readiness([])['analysisCount'])
        self.assertIsNone(_analysis_readiness(None)['nnaReadyCount'])

    def test_explicit_summary(self):
        if not os.environ.get('ATM_PAPER_STATS_LAUNCH'):
            self.skipTest('ATM_PAPER_STATS_LAUNCH required for read-only log statistics')
        def emit(event, **values):
            print(json.dumps({'event': event, **values}, allow_nan = False, separators = (',', ':')), flush = True)
        result = run_statistics(emit)
        self.assertGreater(result['input']['recordsRead'], 0)

    def test_percentiles_and_empty_values(self):
        self.assertEqual(distribution([1, 2, None, float('nan'), 3, 4])['p50'], 2.5)
        self.assertEqual(distribution([])['count'], 0)
        self.assertAlmostEqual(distribution([1, 2, 3, 4])['p95'], 3.85)

    def test_cpu_delta_excludes_new_exited_and_reused_pids(self):
        previous = {'epoch': 10, 'members': {(1, 1.0): 2, (2, 2.0): 100}}
        current = {'epoch': 15, 'members': {(1, 1.0): 4, (2, 3.0): 1, (3, 4.0): 2}}
        result = cpu_delta(previous, current)
        self.assertEqual(result['cpuSeconds'], 2)
        self.assertEqual(result['oneCorePct'], 40)
        self.assertEqual(result['matchedIdentities'], 1)
        self.assertEqual(result['appearedIdentities'], 2)
        self.assertEqual(result['disappearedIdentities'], 1)
