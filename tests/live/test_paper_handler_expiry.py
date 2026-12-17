"""Read-only paper-log diagnostic. No production imports, DB, IPC or network.

Run only through tests/run_tests.py test_paper_handler_expiry. START/END are
required Unix seconds; ATM_PAPER_EXPIRY_DATE selects the rotation date (default
2026-12-16). Output is JSON lines; EXPIRED rows contain no order identifiers.
Synthetic cases run in memory and never create files.
"""
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import time
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
ACCOUNTS = ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')
ACCOUNT_MODULE = 'live.core.trading.accounts.account'
PAIR = re.compile(r'(ATM_PAPER_0[123])-([A-Z0-9_]+)')
FIELD = re.compile(r'^\s*[*-]\s*([^:]+):\s*(.*?)\s*$')
LIFETIME = 12.0  # account.py: KLINTERVAL_S / 5 (60-second interval).
LOOKBACK = 300.0
MAX_BYTES = 1024 * 1024 * 1024
MAX_FILES = 16
MAX_EVENTS = 200000
MAX_SECONDS = 50.0
MAX_LINE = 65536


def stamp(value):
    return datetime.fromisoformat(value).timestamp()


def emit(kind, value):
    print(kind + ' ' + json.dumps(value, sort_keys=True, ensure_ascii=True))


def handler_key(event):
    fields = event['fields']
    try:
        return (event['account'], event['symbol'], event['pid'],
                int(fields['generation']), fields['type'], fields['side'])
    except (KeyError, ValueError):
        return None


class Decoder:
    """Reassemble only a same-process/module record; never share continuations.

    A new worker header closes the preceding record. A continuation over two
    seconds later closes it as timed out. The full record is bounded at 64 lines.
    """
    def __init__(self):
        self.pending = {}
        self.events = []
        self.counts = Counter()
        self.sequence = 0

    def finish(self, source, reason=None):
        event = self.pending.pop(source, None)
        if event is not None:
            if reason:
                self.counts[reason] += 1
            if event['kind']:
                self.events.append(event)

    def feed(self, record):
        if record.get('process') != 'TRADEMANAGER' or record.get('module') != ACCOUNT_MODULE:
            return
        try:
            source = (record['pid'], record['module'])
            ts = stamp(record['timestamp'])
        except (KeyError, ValueError, TypeError):
            self.counts['invalid_source_timestamp'] += 1
            return
        for message in record.get('message', '').splitlines():
            if message.startswith('[TRADEMANAGER-'):
                self.finish(source)
                self.sequence += 1
                kind = None
                if 'A Trade Handler Generated.' in message:
                    kind = 'generated'
                elif 'A Trade Handler Is Expired And Will Be Discarded.' in message:
                    kind = 'expired'
                elif 'An Expired Strategy Handler Was Discarded For ' in message:
                    kind = 'unidentified_expired'
                elif 'OCR ' in message:
                    for word in ('Generated', 'Regenerated', 'Waiting', 'Terminated', 'Canceling', 'Cancellation Requested'):
                        if 'OCR ' + word in message:
                            kind = 'ocr_' + word.lower().replace(' ', '_')
                            break
                pair = PAIR.search(message)
                self.pending[source] = {
                    'kind': kind, 'time': ts, 'pid': source[0], 'fields': {}, 'sequence': self.sequence,
                    'account': pair[1] if pair else None,
                    'symbol': pair[2] if pair else None,
                    'resting': 'On Resting Order' in message,
                    'cancel': 'Cancel' in message,
                    'lines': 0,
                }
                continue
            event = self.pending.get(source)
            if event is None:
                self.counts['orphan_continuation'] += 1
                continue
            event['lines'] += 1
            if not 0 <= ts - event['time'] <= 2 or event['lines'] > 64:
                self.finish(source, 'continuation_timeout_or_limit')
                continue
            match = FIELD.match(message)
            if not match:
                continue
            name, value = match[1].strip().lower(), match[2]
            name = {'generationtime_ns': 'generation', 'generation time [ns]': 'generation',
                    'suspendedtime_ns': 'suspended', 'local id': 'account',
                    'client order id': 'client', 'trade handler id': 'handler_id'}.get(name, name)
            if name in ('account', 'symbol'):
                event[name] = value
            elif name in ('generation', 'suspended', 'type', 'side', 'timestamp', 'id',
                          'client', 'handler_id', 'status'):
                if name in event['fields']:
                    self.counts['duplicate_field'] += 1
                    # Ambiguous joined records cannot be used for attribution.
                    event['kind'] = None
                event['fields'][name] = value

    def close(self):
        for source in list(self.pending):
            self.finish(source)


def file_edges(path, size):
    """Bounded reads for rotation selection, including a possible partial tail."""
    with path.open('rb') as stream:
        first = stream.readline(MAX_LINE)
        stream.seek(max(0, size - MAX_LINE))
        tail_bytes = stream.read(MAX_LINE)
        tail = tail_bytes.splitlines()
    edges = []
    for lines in ([first], reversed(tail)):
        found = None
        for line in lines:
            try:
                found = stamp(json.loads(line)['timestamp'])
                break
            except (ValueError, KeyError, TypeError):
                continue
        edges.append(found)
    return edges, len(first) + len(tail_bytes)


def read_events(day, start, end):
    logging_dir = ROOT / 'logs' / 'live' / 'core'
    # Restrict names as well as location, and cap directory-wide work.
    days = [day]
    midnight = datetime.fromisoformat(day).timestamp()
    if midnight <= start and start - LOOKBACK < midnight:
        days.insert(0, (date.fromisoformat(day) - timedelta(days=1)).isoformat())
    paths = []
    for selected_day in days:
        daily = [p for p in logging_dir.glob(selected_day + '*.log')
                 if re.fullmatch(re.escape(selected_day) + r'(?:\.\d+)?\.log', p.name)]
        daily.sort(key=lambda p: int(p.name[len(selected_day) + 1:-4])
                   if p.name != selected_day + '.log' else 10**9)
        paths.extend(daily)
    info = {'files_available': len(paths), 'files_scanned': [], 'bytes_read': 0,
            'lookback_seconds': LOOKBACK, 'limits': [], 'malformed_lines': 0,
            'window_start': start, 'window_end': end, 'observed_min': None, 'observed_max': None}
    decoder = Decoder()
    began = time.monotonic()
    selected = []
    lower, upper = start - LOOKBACK, end + 2
    boundary_covered = False
    for path in paths:
        # Edge inspection counts toward the same read/time budget as content.
        if (info['bytes_read'] + 2 * MAX_LINE > MAX_BYTES
                or time.monotonic() - began > MAX_SECONDS):
            info['limits'].append('byte_time_or_event_limit')
            break
        size = path.stat().st_size  # Snapshot: never follow a growing file.
        (first, last), edge_bytes = file_edges(path, size)
        info['bytes_read'] += edge_bytes
        if time.monotonic() - began > MAX_SECONDS:
            info['limits'].append('byte_time_or_event_limit')
            break
        known = first is not None and last is not None and first <= last
        if known and (last < lower or first > upper):
            continue
        if known and first <= lower <= last:
            boundary_covered = True
        # Unknown bounds cannot safely be excluded from the evidence window.
        selected.append((path, size))
    if len(selected) > MAX_FILES:
        info['limits'].append('file_limit')
    if not boundary_covered:
        info['limits'].append('lookback_boundary_uncovered')
    for path, size in selected[:MAX_FILES]:
        info['files_scanned'].append(path.name)
        with path.open('rb') as stream:
            remaining = size
            while remaining:
                if (info['bytes_read'] >= MAX_BYTES or time.monotonic() - began > MAX_SECONDS
                        or len(decoder.events) >= MAX_EVENTS):
                    info['limits'].append('byte_time_or_event_limit')
                    break
                line = stream.readline(min(MAX_LINE, remaining, MAX_BYTES - info['bytes_read']))
                if not line:
                    break
                remaining -= len(line)
                info['bytes_read'] += len(line)
                if not line.endswith(b'\n'):
                    info['malformed_lines'] += 1
                    continue
                # Avoid decoding large volumes from unrelated modules.
                if b'"TRADEMANAGER"' not in line or ACCOUNT_MODULE.encode() not in line:
                    continue
                try:
                    record = json.loads(line)
                    ts = stamp(record['timestamp'])
                except (ValueError, KeyError, TypeError):
                    info['malformed_lines'] += 1
                    continue
                if start - LOOKBACK <= ts <= end + 2:
                    info['observed_min'] = ts if info['observed_min'] is None else min(info['observed_min'], ts)
                    info['observed_max'] = ts if info['observed_max'] is None else max(info['observed_max'], ts)
                    decoder.feed(record)
        if 'byte_time_or_event_limit' in info['limits']:
            break
    decoder.close()
    info['parser_counts'] = dict(decoder.counts)
    info['elapsed_seconds'] = round(time.monotonic() - began, 3)
    return sorted(decoder.events, key=lambda event: (event['time'], event['sequence'])), info


def intervals_from(events):
    """Observed OCR intervals, keyed by paper account/symbol/pid.

    Client identifiers remain private in memory. Without a matching termination,
    coverage ends at the last observed event rather than an invented timeout.
    Regeneration changes client ID but preserves the request's active interval.
    """
    intervals, active, counts = defaultdict(list), {}, Counter()
    for event in events:
        kind = event['kind']
        if not kind.startswith('ocr_'):
            continue
        key = (event['account'], event['symbol'], event['pid'])
        client = event['fields'].get('client')
        if not client or client == 'None' or key[0] not in ACCOUNTS:
            counts['ocr_without_identity'] += 1
            continue
        current = active.get(key)
        regeneration = kind == 'ocr_regenerated'
        if current is None or (current['client'] != client and not regeneration):
            if current is not None:
                counts['ocr_replaced_without_termination'] += 1
            current = {'start': event['time'], 'last': event['time'], 'client': client,
                       'created_observed': kind == 'ocr_generated', 'terminated': False,
                       'resting': [], 'cancel': []}
            intervals[key].append(current)
            active[key] = current
        elif regeneration:
            current['client'] = client
        current['last'] = max(current['last'], event['time'])
        if event['resting']:
            current['resting'].append(event['time'])
        if event['cancel']:
            current['cancel'].append(event['time'])
        if kind == 'ocr_terminated':
            current['terminated'] = True
            del active[key]
    counts['ocr_open_at_read_end'] = len(active)
    return intervals, counts


def union_seconds(ranges):
    total, right = 0.0, None
    for start, end in sorted(ranges):
        total += max(0, end - max(start, right if right is not None else start))
        right = max(end, right if right is not None else end)
    return total


def classify(events, start, end):
    generations = defaultdict(list)
    ticks = defaultdict(list)
    for event in events:
        if event['kind'] == 'generated' and handler_key(event):
            generations[handler_key(event)].append(event)
            ticks[(event['account'], event['symbol'], event['pid'],
                   event['fields'].get('timestamp'), event['fields'].get('id'))].append(event)
    intervals, counts = intervals_from(events)
    rows = []
    for event in events:
        if event['kind'] not in ('expired', 'unidentified_expired') or not start <= event['time'] <= end:
            continue
        if event['account'] not in ACCOUNTS:
            counts['expired_unknown_or_nonpaper_account'] += 1
            continue
        key = handler_key(event)
        matched = [g for g in generations.get(key, []) if g['time'] <= event['time']]
        row = {'account': event['account'], 'symbol': event['symbol'], 'pid': event['pid'],
               'expiry_unix': event['time'], 'classification': 'unmatched_generation',
               'generation_matches': len(matched)}
        if key:
            row.update(generationTime_ns=key[3], type=key[4], side=key[5],
                       age_seconds=round(event['time'] - key[3] / 1e9, 6))
        if len(matched) == 1:
            generation = matched[0]
            tick = ticks[(event['account'], event['symbol'], event['pid'],
                          generation['fields'].get('timestamp'), generation['fields'].get('id'))]
            generated = key[3] / 1e9
            deadline = generated + LIFETIME
            queue = (event['account'], event['symbol'], event['pid'])
            observed = [i for i in intervals.get(queue, [])
                        if i['last'] >= generated and i['start'] <= event['time']]
            ranges = [(max(generated, i['start']), min(event['time'], i['last'])) for i in observed]
            covers = deadline <= event['time'] and any(i['start'] <= deadline <= i['last'] for i in observed)
            row['classification'] = ('ocr_observed_spans_12s' if covers else
                                     'ocr_partial_queue_overlap' if union_seconds(ranges) > 0 else
                                     'no_observed_ocr_overlap')
            if row['age_seconds'] < 0:
                row['classification'] = 'invalid_negative_age'
            row.update(queue_ocr_observed_seconds=round(union_seconds(ranges), 6),
                       generation_log_unix=generation['time'],
                       nominal_expiration_unix=deadline,
                       expiry_minus_12s_seconds=round(event['time'] - deadline, 6),
                       ocr_intervals=len(observed), ocr_created_before_generation=sum(i['created_observed'] and i['start'] < generated for i in observed),
                       ocr_unknown_start=sum(not i['created_observed'] for i in observed),
                       ocr_without_termination=sum(not i['terminated'] for i in observed),
                       resting_observations=sum(generated <= t <= event['time'] for i in observed for t in i['resting']),
                       cancellation_observations=sum(generated <= t <= event['time'] for i in observed for t in i['cancel']),
                       terminated_intervals=sum(i['terminated'] and i['last'] <= event['time'] for i in observed),
                       last_ocr_observed_unix=max((min(event['time'], i['last']) for i in observed), default=None),
                       same_tick_handlers=len(tick),
                       same_tick_preceding_handlers=next(i for i, item in enumerate(tick) if item is generation),
                       same_tick_types=dict(Counter(item['fields']['type'] + ':' + item['fields']['side'] for item in tick)))
        elif len(matched) > 1:
            row['classification'] = 'ambiguous_generation'
        if event['kind'] == 'unidentified_expired':
            row['classification'] = 'unidentified_strategy_expiry'
        rows.append(row)
    return rows, counts


class TestPaperHandlerExpirySynthetic(unittest.TestCase):
    def events(self, ocr_start=95, ocr_end=115):
        base = {'account': ACCOUNTS[0], 'symbol': 'BTCUSDT', 'pid': 1,
                'resting': False, 'cancel': False}
        fields = {'generation': str(100 * 10**9), 'type': 'ENTRY', 'side': 'BUY',
                  'timestamp': '60', 'id': '4'}
        return [dict(base, kind='ocr_generated', time=ocr_start, fields={'client': 'private'}),
                dict(base, kind='generated', time=100, fields=fields),
                dict(base, kind='ocr_waiting', time=110, fields={'client': 'private'}, resting=True),
                dict(base, kind='ocr_terminated', time=ocr_end, fields={'client': 'private'}),
                dict(base, kind='expired', time=116, fields=fields)]

    def test_prior_ocr_spans_expiration(self):
        row = classify(self.events(), 100, 120)[0][0]
        self.assertEqual(row['classification'], 'ocr_observed_spans_12s')
        self.assertEqual(row['queue_ocr_observed_seconds'], 15)
        self.assertEqual(row['ocr_created_before_generation'], 1)

    def test_no_invented_open_interval_or_cross_account(self):
        events = self.events()
        del events[3]
        self.assertEqual(classify(events, 100, 120)[0][0]['classification'], 'ocr_partial_queue_overlap')
        for event in events:
            if event['kind'].startswith('ocr_'):
                event['account'] = ACCOUNTS[1]
        self.assertEqual(classify(events, 100, 120)[0][0]['classification'], 'no_observed_ocr_overlap')

    def test_same_tick_requires_type_and_side(self):
        events = self.events()
        other = dict(events[1], fields=dict(events[1]['fields'], type='CLEAR'))
        events.insert(2, other)
        row = classify(events, 100, 120)[0][0]
        self.assertEqual(row['generation_matches'], 1)
        self.assertEqual(row['same_tick_handlers'], 2)
        events[1]['fields'] = dict(events[1]['fields'], side='SELL')
        self.assertEqual(classify(events, 100, 120)[0][0]['classification'], 'unmatched_generation')

    def test_interleaved_process_continuations(self):
        decoder = Decoder()
        def feed(pid, message, ts=100):
            decoder.feed({'process': 'TRADEMANAGER', 'module': ACCOUNT_MODULE,
                          'pid': pid, 'timestamp': datetime.fromtimestamp(ts, timezone.utc).isoformat(),
                          'message': message})
        feed(1, '[TRADEMANAGER-ACCOUNTWORKER-x] [ATM_PAPER_01-BTCUSDT] A Trade Handler Generated.')
        feed(2, '[TRADEMANAGER-ACCOUNTWORKER-x] [ATM_PAPER_02-ETHUSDT] A Trade Handler Generated.')
        feed(1, ' * type: ENTRY')
        feed(2, ' * type: CLEAR')
        feed(1, ' * side: BUY', 104)
        decoder.close()
        self.assertEqual(decoder.events[0]['fields'], {'type': 'ENTRY'})
        self.assertEqual(decoder.counts['continuation_timeout_or_limit'], 1)
        self.assertEqual(decoder.events[1]['fields'], {'type': 'CLEAR'})


class TestPaperHandlerExpiryRotationWindow(unittest.TestCase):
    def read_memory(self, ranges, start, end, file_days=None, **limits):
        day = '2026-12-16'
        files = []
        for index, (first, last) in enumerate(ranges):
            file_day = day if file_days is None else file_days[index]
            name = file_day + ('.' + str(index + 1) if index < len(ranges) - 1 else '') + '.log'
            records = []
            for ts in (first, last):
                records.append(json.dumps({
                    'timestamp': datetime.fromtimestamp(ts, timezone.utc).isoformat(),
                    'process': 'TRADEMANAGER', 'module': ACCOUNT_MODULE, 'pid': 1,
                    'message': '[TRADEMANAGER-x] [ATM_PAPER_01-BTCUSDT] A Trade Handler Generated.',
                }).encode() + b'\n')
            content = b''.join(records)
            files.append(SimpleNamespace(name=name, stat=lambda n=len(content): SimpleNamespace(st_size=n),
                                         open=lambda mode, data=content: BytesIO(data)))
        directory = SimpleNamespace(glob=lambda pattern: files)
        root = unittest.mock.MagicMock()
        root.__truediv__.return_value.__truediv__.return_value.__truediv__.return_value = directory
        with patch.dict(globals(), ROOT=root, **limits):
            return read_events(day, start, end)

    def test_recent_window_after_seventeen_rotations(self):
        ranges = [(i * 100, (i + 1) * 100) for i in range(18)]
        events, info = self.read_memory(ranges, 1750, 1790)
        self.assertFalse(info['limits'])
        self.assertIn('2026-12-16.log', info['files_scanned'])
        self.assertEqual(len(info['files_scanned']), 4)
        self.assertTrue(any(event['time'] == 1700 for event in events))

    def test_midnight_lookback_reads_previous_date_before_current_date(self):
        midnight = datetime.fromisoformat('2026-12-16').timestamp()
        events, info = self.read_memory(
            [(midnight - 400, midnight - 1), (midnight, midnight + 100)],
            midnight + 60, midnight + 90,
            file_days=['2026-12-15', '2026-12-16'])
        self.assertFalse(info['limits'])
        self.assertEqual(info['files_scanned'], ['2026-12-15.1.log', '2026-12-16.log'])
        self.assertTrue(any(event['time'] == midnight - 1 for event in events))

    def test_exact_lookback_midnight_does_not_include_previous_date(self):
        midnight = datetime.fromisoformat('2026-12-16').timestamp()
        _, info = self.read_memory(
            [(midnight - 400, midnight + 400), (midnight, midnight + 400)],
            midnight + LOOKBACK, midnight + LOOKBACK + 60,
            file_days=['2026-12-15', '2026-12-16'])
        self.assertFalse(info['limits'])
        self.assertEqual(info['files_scanned'], ['2026-12-16.log'])

    def test_cross_date_reads_share_existing_file_and_byte_limits(self):
        midnight = datetime.fromisoformat('2026-12-16').timestamp()
        ranges = [(midnight - 400, midnight + 100)] * 2
        days = ['2026-12-15', '2026-12-16']
        _, info = self.read_memory(ranges, midnight + 60, midnight + 90,
                                   file_days=days, MAX_FILES=1)
        self.assertIn('file_limit', info['limits'])
        self.assertEqual(info['files_scanned'], ['2026-12-15.1.log'])
        _, info = self.read_memory(ranges, midnight + 60, midnight + 90,
                                   file_days=days, MAX_BYTES=1)
        self.assertIn('byte_time_or_event_limit', info['limits'])
        self.assertLessEqual(info['bytes_read'], 1)

    def test_old_window_keeps_previous_boundary_and_lookback(self):
        ranges = [(i * 100, (i + 1) * 100) for i in range(18)]
        events, info = self.read_memory(ranges, 550, 590)
        self.assertFalse(info['limits'])
        self.assertEqual(info['files_scanned'], ['2026-12-16.3.log', '2026-12-16.4.log',
                                                  '2026-12-16.5.log', '2026-12-16.6.log'])
        self.assertTrue(any(event['time'] == 300 for event in events))

    def test_actual_overlap_limit_and_missing_boundary_are_reported(self):
        _, info = self.read_memory([(0, 1000)] * 18, 500, 600)
        self.assertIn('file_limit', info['limits'])
        self.assertEqual(len(info['files_scanned']), MAX_FILES)
        _, info = self.read_memory([(400, 1000)], 500, 600)
        self.assertIn('lookback_boundary_uncovered', info['limits'])

    def test_byte_and_time_budgets_remain_enforced(self):
        _, info = self.read_memory([(0, 1000)], 500, 600, MAX_BYTES=1)
        self.assertIn('byte_time_or_event_limit', info['limits'])
        self.assertLessEqual(info['bytes_read'], 1)
        with patch.object(time, 'monotonic', side_effect=[0, 51, 51]):
            _, info = self.read_memory([(0, 1000)], 500, 600)
        self.assertIn('byte_time_or_event_limit', info['limits'])
        self.assertEqual(info['files_scanned'], [])


class TestPaperHandlerExpiryLogs(unittest.TestCase):
    def test_read_only_expiry_evidence(self):
        if not os.environ.get('ATM_PAPER_EXPIRY_START') or not os.environ.get('ATM_PAPER_EXPIRY_END'):
            self.skipTest('Set ATM_PAPER_EXPIRY_START and ATM_PAPER_EXPIRY_END Unix seconds for log diagnostic.')
        start, end = (float(os.environ['ATM_PAPER_EXPIRY_' + name]) for name in ('START', 'END'))
        self.assertTrue(math.isfinite(start) and math.isfinite(end) and 0 < end - start <= 21600,
                        'Require finite Unix start < end, at most six hours.')
        day = os.environ.get('ATM_PAPER_EXPIRY_DATE', '2026-12-16')
        self.assertEqual(date.fromisoformat(day).isoformat(), day)
        events, info = read_events(day, start, end)
        rows, counts = classify(events, start, end)
        emit('EXPIRY_READ', info)
        emit('EXPIRY_LIMITATIONS', {
            'meaning': 'Observed same-slot OCR overlap is evidence, not proof of expiry cause.',
            'coverage': 'Selected date rotations and, only when the 300s prewindow crosses midnight, '
                        'previous date rotations under the same shared limits; missing creation/termination is unknown.',
            'timing': 'JSON timestamps have millisecond precision; exact 12s boundary is approximate.',
            'unlogged': 'Absolute handler expiration, final suspended time and removal causes are not logged here.',
            'open_requests': 'Open OCRs cover only their last logged observation; no timeout duration is inferred.',
            'ordering': 'Events sorted by timestamp, stable file order at equal timestamp; no cross-pid matching.',
        })
        for account in ACCOUNTS:
            selected = [row for row in rows if row['account'] == account]
            ages = sorted(row['age_seconds'] for row in selected if 'age_seconds' in row)
            emit('EXPIRY_ACCOUNT', {'account': account, 'expired': len(selected),
                                   'classes': dict(Counter(row['classification'] for row in selected)),
                                   'age_min_seconds': ages[0] if ages else None,
                                   'age_max_seconds': ages[-1] if ages else None,
                                   'examples': selected[:3]})
        emit('EXPIRY_UNKNOWN', dict(counts))
        # Machine-readable per-expiry rows allow a separate read-only cross-check.
        for row in rows:
            emit('EXPIRY_ROW', row)
        self.assertTrue(info['files_scanned'], 'No matching rotation files overlap the requested window.')
        self.assertFalse(info['limits'], 'Diagnostic bounded read was truncated; inspect EXPIRY_READ.')
        self.assertIsNotNone(info['observed_min'], 'No qualifying account log evidence in the requested read range.')
