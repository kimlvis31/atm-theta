"""Offline rolling review, with no collector or DB access.

ATM_MULTI_REVIEW=recent and ATM_MULTI_MONITOR=<original monitor.jsonl> required.
ATM_MULTI_REVIEW_SINCE=<absolute epoch seconds> optionally sets the lower
time boundary to a prior check; it must be positive and no later than the
latest timestamp in the log. If absent, the review uses the existing 20-minute
window. Run via tests/run_tests.py test_live_multisymbol_review. Reads at most
128 MiB backwards in 1 MiB blocks; incomplete final lines are deferred. Old
unresolved candidates are never called recovered merely because they leave the
DB window.

ATM_MULTI_REVIEW=shutdown selects a separate offline date-log diagnosis.
Requires ATM_MULTI_SHUTDOWN_LOG=<YYYY-MM-DD[.rotation].log> and explicit
ATM_MULTI_REVIEW_SINCE/UNTIL epoch seconds. Optional
ATM_MULTI_SHUTDOWN_STARTED_AT supplies the known original run epoch when its
MAIN startup marker is outside the bounded tail. Same-date rotations are read
without changing files; no raw messages, row payloads or traceback text emitted.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
import hashlib
import math
import os
from pathlib import Path
import re
import unittest
from common.logs import archive


LIMIT = 128 * 1024 * 1024
BLOCK = 1024 * 1024
MAX_LINE = 8 * 1024 * 1024


def emit(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=True), flush=True)


def backwards(path, diagnostics):
    with archive.open_binary(path) as stream:
        if path.name.endswith(('.gz', '.zst')) or isinstance(stream, (gzip.GzipFile, archive._ForwardReader)):
            # Compressed files have forward cursors. Never decompress an
            # unbounded prefix merely to emulate a recent-tail seek.
            retained, consumed = [], 0
            diagnostics.update(compressed=True, read_mode='bounded_decompressed_prefix',
                               incomplete_final_line_deferred=False)
            while consumed < LIMIT and len(retained) < 250000:
                raw = stream.readline(min(MAX_LINE+1, LIMIT-consumed))
                consumed += len(raw)
                if not raw:
                    break
                if len(raw) > MAX_LINE:
                    raise ValueError('JSONL line exceeds 8 MiB safety limit')
                if not raw.endswith(b'\n'):
                    diagnostics['incomplete_final_line_deferred'] = True
                    break
                if raw.strip():
                    retained.append(json.loads(raw.decode('utf-8-sig')))
            diagnostics.update(bytes_read=consumed, size_limit_reached=consumed >= LIMIT,
                               record_limit_reached=len(retained) >= 250000,
                               recent_tail_unavailable=consumed >= LIMIT or len(retained) >= 250000)
            yield from reversed(retained)
            return
        size = stream.seek(0, os.SEEK_END)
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


def shutdown_paths(path):
    match = re.fullmatch(r'(\d{4}-\d{2}-\d{2})(?:\.\d+)?(?:\.(?:trace|abnormal))?\.log(?:\.(?:gz|zst))?', path.name)
    if not match or not path.is_file():
        raise ValueError('Existing JSON date log required')
    day = match[1]
    pattern = re.compile(re.escape(day)+r'(?:\.\d+)?(?:\.(?:trace|abnormal))?\.log(?:\.(?:gz|zst))?')
    return sorted((current for current in archive.paths_for(path.parent, day+'*.log')
                   if pattern.fullmatch(current.name)), key=lambda current: current.name)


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
    def test_offline_shutdown_review(self):
        if os.environ.get('ATM_MULTI_REVIEW') != 'shutdown':
            self.skipTest('ATM_MULTI_REVIEW=shutdown required')
        diagnostics = {'files': [], 'duplicates_excluded': 0, 'trace_records_excluded': 0,
                       'context_duplicates_excluded': 0, 'context_trace_records_excluded': 0,
                       'invalid_records': 0, 'record_limit_reached': False}
        try:
            since = float(os.environ['ATM_MULTI_REVIEW_SINCE'])
            until = float(os.environ['ATM_MULTI_REVIEW_UNTIL'])
            explicit = os.environ.get('ATM_MULTI_SHUTDOWN_STARTED_AT')
            explicit = None if explicit is None else float(explicit)
            if not (math.isfinite(since) and math.isfinite(until) and 0 < since < until):
                raise ValueError('Positive ordered epoch bounds required')
            if explicit is not None and not (math.isfinite(explicit) and 0 < explicit <= since):
                raise ValueError('Invalid explicit run boundary')
            path = Path(os.environ['ATM_MULTI_SHUTDOWN_LOG']).resolve()
            paths = shutdown_paths(path)
            diagnostics['files_discovered'] = len(paths)
            diagnostics['file_limit_reached'] = len(paths) > 32
            # Always include the specified file even when rotation discovery is capped.
            logical = lambda current: re.sub(r'\.(?:gz|zst)$', '', current.name)
            paths = [path]+[p for p in paths if logical(p) != logical(path)][:31]
            records, seen, consumed = [], Counter(), 0
            worker_fields = ('rssBytes', 'vmsBytes', 'queuedRows', 'bufferedRows', 'validRows',
                             'recoveries', 'recoveryHeap', 'lastDispatchID', 'fetchAge_s', 'saveAge_s')
            api_fields = ('ack_pending', 'ack_rows', 'metric_oi_cache_rows', 'dispatch_wait_tasks',
                          'total_task_count', 'inspected_task_count', 'stream_queue_items',
                          'connection_buffer_items', 'scan_ms', 'truncated')
            for current in paths:
                if consumed >= LIMIT:
                    diagnostics['total_byte_limit_reached'] = True
                    break
                report = {'file': current.name}
                diagnostics['files'].append(report)
                iterator = backwards(current, report)
                file_occurrences = Counter()
                try:
                    for item in iterator:
                        if report.get('recent_tail_unavailable'):
                            diagnostics['compressed_evidence_truncated'] = True
                        if consumed+report.get('bytes_read', 0) > LIMIT:
                            diagnostics['total_byte_limit_reached'] = True
                            break
                        try:
                            stamp = datetime.fromisoformat(item['timestamp'])
                            if stamp.tzinfo is None:
                                raise ValueError('Timezone required')
                            at = stamp.timestamp()
                            pid, process, message = item['pid'], item['process'], item['message']
                            if type(pid) is not int or pid <= 0 or not isinstance(message, str):
                                raise ValueError('Invalid log metadata')
                            if not math.isfinite(at):
                                raise ValueError('Invalid timestamp')
                        except (KeyError, TypeError, ValueError, OverflowError):
                            diagnostics['invalid_records'] += 1
                            continue
                        if at > until or (explicit is not None and at < explicit):
                            continue
                        if not isinstance(process, str) or not re.fullmatch(r'(?:MAIN|DATAMANAGER|WORKER|BINANCEAPI)\d*', process):
                            continue
                        fingerprint = hashlib.sha256(json.dumps(
                            [item['timestamp'], pid, process, item.get('level'), item.get('module'), message],
                            ensure_ascii=True).encode()).digest()
                        file_occurrences[fingerprint] += 1
                        # Preserve repeated identical events inside one file, including same-ms
                        # events. Across rotations exclude only matching occurrence multiplicity.
                        if file_occurrences[fingerprint] <= seen[fingerprint]:
                            diagnostics['duplicates_excluded' if at >= since else 'context_duplicates_excluded'] += 1
                            continue
                        if len(seen)+len(file_occurrences) > 250000:
                            diagnostics['record_limit_reached'] = True
                            break
                        text = re.sub(r'\x1b\[[0-9;]*m', '', message).strip()
                        # The original worker/API logger prefixes messages before JSON emission.
                        text = re.sub(r'^\[(?:DATAMANAGER-MARKETDATAWORKER|BINANCEAPI)-'
                                      r'\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\]\s*', '', text)
                        if (text.startswith(('Traceback (most recent call last):', 'File "', 'During handling of the above',
                                             'The above exception was the direct cause')) or
                                re.match(r'^(?:[\w.]+(?:Error|Exception)|KeyboardInterrupt|SystemExit):', text)):
                            diagnostics['trace_records_excluded' if at >= since else 'context_trace_records_excluded'] += 1
                            continue
                        record = {'at': at, 'pid': pid, 'process': process, 'kind': None}
                        if process == 'MAIN' and '[1/4] Verifying System Requirements' in text:
                            record['kind'] = 'run_start'
                        elif 'Initializing' in text and 'Manager' in text:
                            record['kind'] = 'process_start'
                        elif text.startswith('Market Worker Memory:'):
                            record['kind'] = 'worker_memory'
                            record['values'] = {}
                            for field in worker_fields:
                                value = re.search(r'\b'+field+r'=(None|\d+(?:\.\d+)?)\b', text)
                                if value:
                                    record['values'][field] = (None if value[1] == 'None' else
                                                              float(value[1]) if '.' in value[1] else int(value[1]))
                        elif text.startswith('API Memory Ownership Summary ') and ' counts=' in text:
                            values = json.loads(text.split(' counts=', 1)[1])
                            record['kind'] = 'api_memory'
                            record['values'] = {key: values[key] for key in api_fields
                                                if isinstance(values.get(key), (int, float, bool))}
                            for key in ('requests', 'tasks', 'futures', 'payload', 'stream_items', 'buffer_items', 'cache_items'):
                                group = values.get(key, {})
                                if isinstance(group, dict):
                                    # Payload rows/items/bytes use different units; retain separate totals.
                                    for suffix in (('_rows', '_items', '_bytes') if key == 'payload' else ('',)):
                                        record['values'][key+suffix+'_total'] = sum(value for name, value in group.items()
                                            if isinstance(name, str) and name.endswith(suffix) and type(value) in (int, float))
                        elif text.startswith('Market Shutdown Incomplete:'):
                            record['kind'] = 'shutdown_incomplete'
                            amount = re.search(r'retained (\d+) unsaved fetched rows', text)
                            record['retained_fetched_rows'] = int(amount[1]) if amount else None
                            record['unsaved_streamed_ranges'] = 'unsaved streamed ranges' in text
                        elif item.get('level') in ('WARNING', 'ERROR', 'CRITICAL'):
                            record['kind'] = 'error'
                            lower = text.lower()
                            record['category'] = next((name for name, pattern in (
                                ('storage', r'sav|commit|database|postgres|transaction|compress|unsaved'),
                                ('rate_limit', r'rate.?limit|too many requests|\b429\b|\b418\b'),
                                ('timeout', r'timeout|timed out'), ('ipc', r'\bipc\b|acknowledg'),
                                ('disconnect', r'disconnect|connection.*(?:closed|lost|reset)'),
                                ('fetch', r'fetch|collection')) if re.search(pattern, lower)), 'other')
                        if record['kind']:
                            records.append(record)
                finally:
                    iterator.close()
                    consumed += report.get('bytes_read', 0)
                    for fingerprint, count in file_occurrences.items():
                        seen[fingerprint] = max(seen[fingerprint], count)
                if diagnostics['record_limit_reached']:
                    break
            records.sort(key=lambda item: item['at'])
            process_starts = {}
            boundary = None
            for record in records:
                if record['kind'] == 'run_start':
                    boundary = record
                    process_starts.clear()
                record['run_boundary'] = boundary['at'] if boundary else explicit
                record['main_pid'] = boundary['pid'] if boundary else None
                if record['kind'] == 'process_start':
                    process_starts[record['pid']] = record['at']
                record['process_boundary'] = process_starts.get(record['pid'])
            events = [item for item in records if item['kind'] == 'shutdown_incomplete' and since <= item['at'] <= until]
            for event in events:
                context = [item for item in records if item['at'] <= event['at'] and
                           item['run_boundary'] == event['run_boundary'] and
                           (event['run_boundary'] is None or item['at'] >= event['run_boundary'])]
                workers = [item for item in context if item['kind'] == 'worker_memory' and item['pid'] == event['pid']
                           and item['process_boundary'] == event['process_boundary']] if event['run_boundary'] is not None else []
                apis = [item for item in context if item['kind'] == 'api_memory'] if event['run_boundary'] is not None else []
                # Keep each API PID separate; temporal proximity alone does not prove a peer relationship.
                latest_api = {item['pid']: item for item in apis}
                errors = [item for item in context if item['kind'] == 'error' and item['pid'] == event['pid']
                          and item['process_boundary'] == event['process_boundary']
                          and event['at']-600 <= item['at']] if event['run_boundary'] is not None else []
                def compact(item):
                    return dict(epoch=item['at'], pid=item['pid'], age_seconds=event['at']-item['at'], values=item['values'])
                emit('shutdown_review_event', epoch=event['at'], pid=event['pid'],
                     run_started_epoch=event['run_boundary'], main_pid=event['main_pid'],
                     process_initialization_epoch=event['process_boundary'],
                     boundary_source=('main_start_log' if event['main_pid'] is not None else
                                      'explicit_epoch' if explicit is not None else 'unverified'),
                     retained_fetched_rows=event['retained_fetched_rows'],
                     unsaved_streamed_ranges=event['unsaved_streamed_ranges'],
                     previous_worker_memory=compact(workers[-1]) if workers else None,
                     previous_api_memory=[compact(item) for item in latest_api.values()],
                     previous_same_pid_error_counts=dict(Counter(item['category'] for item in errors)),
                     previous_error_window_seconds=600)
            emit('shutdown_review', since_epoch=since, until_epoch=until, shutdown_events=len(events),
                 read_diagnostics=diagnostics,
                 limitation='Bounded offline same-date current/rotation logs only; no DB or process access. '
                            'Exact metadata/message equality deduplicates rotation copies by occurrence count; '
                            'same-file repeats and distinct same-millisecond events remain separate. '
                            'Trace exclusions inside the requested window and earlier context are counted separately. '
                            'Missing or truncated evidence is not zero retained data or a successful drain. '
                            'MAIN startup marker or caller epoch bounds a run, not OS process creation identity; '
                            'PID reuse inside a run remains unverified. API PIDs are separate possible peers. '
                            'A MAIN exit code, even zero, is not evidence that worker buffers were committed. '
                            'API ownership counters may be partial rotating samples; no row payload or error text emitted.')
        except Exception as error:
            emit('shutdown_review_error', error_type=type(error).__name__, read_diagnostics=diagnostics,
                 reason='Offline shutdown evidence incomplete; sensitive text omitted')
            self.fail(f'Offline shutdown review failed: {type(error).__name__}')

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
                    if diagnostics.get('recent_tail_unavailable'):
                        raise ValueError('Compressed prefix cannot establish the latest log timestamp within its byte bound')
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
