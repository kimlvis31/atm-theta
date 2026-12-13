"""Offline rolling review, with no collector or DB access.

ATM_MULTI_REVIEW=recent and ATM_MULTI_MONITOR=<original monitor.jsonl> required.
ATM_MULTI_REVIEW_SINCE=<absolute epoch seconds> optionally sets the lower
time boundary to a prior check; it must be positive and no later than the
latest timestamp in the log. If absent, the review uses the existing 20-minute
window. Run via tests/run_tests.py test_live_multisymbol_review. Reads at most
128 MiB backwards in 1 MiB blocks; incomplete final lines are deferred. Old
unresolved candidates are never called recovered merely because they leave the
DB window.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import unittest


LIMIT = 128 * 1024 * 1024
BLOCK = 1024 * 1024
MAX_LINE = 8 * 1024 * 1024


def emit(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=True), flush=True)


def backwards(path, diagnostics):
    with path.open('rb') as stream:
        size = os.fstat(stream.fileno()).st_size
        stream.seek(max(0, size-1))
        skip_tail = bool(size and stream.read(1) != b'\n')
        diagnostics['incomplete_final_line_deferred'] = skip_tail
        position, consumed, pending = size, 0, b''
        while position > 0 and consumed < LIMIT:
            length = min(BLOCK, position, LIMIT-consumed)
            position -= length
            stream.seek(position)
            chunk = stream.read(length)
            consumed += len(chunk)
            diagnostics.update(bytes_read=consumed, file_size_at_open=size,
                               size_limit_reached=position > 0 and consumed >= LIMIT)
            parts = (chunk + pending).split(b'\n')
            pending = parts.pop(0)
            for line in reversed(parts):
                if line.strip():
                    if skip_tail:
                        skip_tail = False
                        continue
                    if len(line) > MAX_LINE:
                        raise ValueError('JSONL line exceeds 8 MiB safety limit')
                    yield json.loads(line.decode('utf-8'))
            if len(pending) > MAX_LINE:
                raise ValueError('JSONL line exceeds 8 MiB safety limit')
        if position == 0 and pending.strip() and not skip_tail:
            yield json.loads(pending.decode('utf-8'))
        diagnostics.update(bytes_read=consumed, file_size_at_open=size,
                           size_limit_reached=position > 0)


def timestamp(item):
    report = item.get('report', {})
    for value in (item.get('observed_at'), item.get('sampled_at'),
                  report.get('observed_at'), item.get('completed_at'), item.get('started_at')):
        if isinstance(value, (int, float)):
            return value
    return None


def history_totals(report):
    result = defaultdict(Counter)
    for targets in report.get('history', {}).values():
        for target, values in targets.items():
            for key in ('available_seconds', 'dummy_seconds'):
                if isinstance(values.get(key), int):
                    result[target][key] += values[key]
                    result[target][key + '_samples'] += 1
    return dict(result)


class LiveMultisymbolReview(unittest.TestCase):
    def test_offline_recent_review(self):
        if os.environ.get('ATM_MULTI_REVIEW') != 'recent':
            self.skipTest('ATM_MULTI_REVIEW=recent required')
        diagnostics = {}
        latest = earliest = anchor = lower = None
        since_value = os.environ.get('ATM_MULTI_REVIEW_SINCE')
        since = None
        if since_value is not None:
            try:
                since = float(since_value)
            except ValueError:
                raise ValueError('ATM_MULTI_REVIEW_SINCE must be positive epoch seconds')
            if not (since > 0 and since < float('inf')):
                raise ValueError('ATM_MULTI_REVIEW_SINCE must be positive epoch seconds')
        states, observations, resources = {}, [], []
        counts, warnings, components = Counter(), Counter(), Counter()
        newest_history = oldest_history = None
        final_minutes = {}
        try:
            path = Path(os.environ['ATM_MULTI_MONITOR'])
            iterator = backwards(path, diagnostics)
            try:
                for item in iterator:
                    if not isinstance(item, dict):
                        raise ValueError('JSONL object required')
                    at = timestamp(item)
                    if at is not None:
                        latest = at if latest is None else latest
                        anchor = at if anchor is None else max(anchor, at)
                        if since is not None:
                            if since > anchor:
                                raise ValueError('ATM_MULTI_REVIEW_SINCE is later than the latest log timestamp')
                            lower = since
                        else:
                            lower = anchor-1200
                        if at < lower:
                            diagnostics['time_boundary_reached'] = True
                            break
                        earliest = at
                    event = item.get('event')
                    counts[event] += 1
                    if event == 'component_error':
                        components[item.get('component', 'unknown')] += 1
                    report = item.get('report', {})
                    if event == 'observation':
                        at = report['observed_at']
                        observations.append(at)
                        totals = history_totals(report)
                        if newest_history is None:
                            newest_history = totals
                        oldest_history = totals
                        for symbol, targets in report['recent'].items():
                            for target, values in targets.items():
                                for minute in values['minutes']:
                                    tick = minute['minute']
                                    key = (symbol, target, tick)
                                    normal = minute.get('normal_rows', 0)
                                    rows = minute.get('rows', 0)
                                    state = ('normal' if rows > 0 and normal == rows else
                                             'missing' if tick in values['missing_candidates'] else
                                             'abnormal' if tick in values['abnormal_candidates'] else 'unconfirmed')
                                    if key not in states:
                                        states[key] = {'state': state, 'latest_observed_at': at,
                                                       'metric_null_fields': [], 'was_abnormal': False}
                                        final_minutes[key] = (state, 3 in minute.get('sources', []))
                                    record = states[key]
                                    if state in ('missing', 'abnormal'):
                                        record['was_abnormal'] = True
                                        fields = [name for name, value in minute.get('metric_nulls', {}).items()
                                                  if name != 'partial_rows' and value]
                                        record['metric_null_fields'] = sorted(set(record['metric_null_fields']) | set(fields))
                                        if record['state'] == 'normal' and record['latest_observed_at'] > at:
                                            record['state'] = 'recovered_confirmed_in_db'
                    elif event == 'logs':
                        for level, count in report.get('counts', {}).items():
                            if 'WARNING' in level.upper() or 'ERROR' in level.upper() or 'CRITICAL' in level.upper():
                                warnings[level] += count
                        warnings['log_gap_records'] += len(report.get('gaps', []))
                    elif event == 'resources':
                        resources.append({'at': at,
                            'rss_bytes': report.get('process_tree', {}).get('rss_bytes'),
                            'free_disk_bytes': report.get('configured_data_disk', {}).get('free')})
            finally:
                iterator.close()
            self.assertTrue(observations, 'No complete observation within bounded tail')
            classifications = Counter(record['state'] for record in states.values())
            compact = defaultdict(list)
            for (symbol, target, tick), record in states.items():
                if record['state'] in ('normal', 'unconfirmed'):
                    continue
                compact[(record['state'], target, tick,
                         tuple(record['metric_null_fields']))].append(symbol)
            gaps = [{'from': left, 'to': right, 'seconds': right-left}
                    for left, right in zip(sorted(set(observations)), sorted(set(observations))[1:])
                    if right-left > 90]
            last_tick = max((key[2] for key in final_minutes), default=None)
            last = defaultdict(lambda: {'normal_symbols': 0, 'source3_symbols': 0})
            for (symbol, target, tick), (state, streamed) in final_minutes.items():
                if tick == last_tick:
                    last[target]['normal_symbols'] += int(state == 'normal')
                    last[target]['source3_symbols'] += int(streamed)
            progress = {}
            for target, values in (newest_history or {}).items():
                previous = oldest_history.get(target, {})
                progress[target] = {}
                for key in ('available_seconds', 'dummy_seconds'):
                    before = previous.get(key + '_samples', 0)
                    after = values.get(key + '_samples', 0)
                    progress[target][key + '_delta'] = (values.get(key, 0)-previous.get(key, 0)
                                                        if before == after == 50 else None)
                    progress[target][key + '_samples_before_after'] = [before, after]
            trend = {}
            for field in ('rss_bytes', 'free_disk_bytes'):
                samples = [sample[field] for sample in resources if sample[field] is not None]
                trend[field] = {'minimum': min(samples), 'maximum': max(samples)} if samples else None
            emit('recent_review', from_epoch=earliest, through_epoch=anchor,
                 classifications=dict(classifications), latest_minute=last_tick,
                 latest_minute_by_type=dict(last), descriptor_progress_seconds=progress,
                 event_counts=dict(counts), component_errors=dict(components),
                 log_warnings=dict(warnings), observation_gaps=gaps, resource_ranges=trend,
                 resources_first=resources[-1] if resources else None,
                 resources_latest=resources[0] if resources else None, read_diagnostics=diagnostics,
                 limitation='Only bounded recent evidence; expired candidates remain unresolved. '
                            'Recovery requires later normal DB rows for the identical key. '
                            'Descriptor range seconds are not actual row counts; no file or DB changes.')
            for (state, target, tick, fields), grouped_symbols in sorted(compact.items()):
                emit('recent_review_anomalies', state=state, target=target, minute=tick,
                     minute_utc=datetime.fromtimestamp(tick, timezone.utc).isoformat(),
                     symbols=sorted(grouped_symbols), metric_null_fields=list(fields))
        except Exception as error:
            emit('recent_review_error', error_type=type(error).__name__,
                 reason='Offline review incomplete; no recovery or normality conclusion',
                 read_diagnostics=diagnostics)
            self.fail(f'Offline review failed: {type(error).__name__}')
