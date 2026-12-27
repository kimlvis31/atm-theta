"""Owned JSONL records, bounded rollups, retention, and read-only inspection."""
from collections import OrderedDict
import datetime
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time

from common.logs.archive import Archive, open_text, paths_for


_RUN = re.compile(r'^\d{8}T\d{6}Z-[a-f0-9]{12}$')
_RECORD = re.compile(r'^\d{8}T\d{2}\.(records|normal|trace|trace_events|abnormal|hourly|daily)\.\d+\.jsonl$')
_MAX_INSPECT = 2000
_MAX_SERIES = 16384
_TOTAL_UNITS = {'market_stream_publish_attempt': 'attempts',
                'market_provisional_close_prepared': 'preparations',
                'market_verified_zero_publish_attempt': 'attempts',
                'market_duplicate': 'events', 'analysis_rows_generated': 'rows',
                'analysis_dispatch_attempts': 'attempts', 'order_roundtrip': 'roundtrips',
                'order_account_fill': 'fills', 'order_account_reconciliation': 'checks',
                'virtual_wallet_reconciliation': 'checks'}
_AMOUNT_METRICS = frozenset(('order_roundtrip_gross_pnl', 'order_roundtrip_net_pnl',
                            'order_fill_realized_pnl', 'order_fill_commission'))


def _utc(value):
    return datetime.datetime.fromtimestamp(value, datetime.timezone.utc)


def _load(path):
    with open_text(path) as stream:
        return json.load(stream)


def _merge(target, metric):
    count = metric.get('count', 0)
    if not count:
        return
    previous = target.get('count', 0)
    target['count'] = previous + count
    target['sum'] = target.get('sum', 0) + metric.get('sum', metric.get('avg', 0) * count)
    target['avg'] = target['sum'] / target['count']
    for key in ('p95', 'p99', 'max'):
        if metric.get(key) is not None:
            target[key] = max(target.get(key, metric[key]), metric[key])
    target['sampleCount'] = target.get('sampleCount', 0) + metric.get('sampleCount', 0)
    target['percentilesApproximate'] = bool(previous or metric.get('percentilesApproximate'))
    target['percentileMethod'] = ('maximum_of_window_sample_percentiles' if previous else
                                  metric.get('percentileMethod', 'bounded_reservoir'))


def _metricKey(process, metric):
    return json.dumps([process, metric.get('name'), metric.get('tags', {})], sort_keys = True, separators = (',', ':'))


def _resourcePeaks(target, packet):
    target['samples'] = target.get('samples', 0) + 1
    target['semantics'] = 'observed sample peaks; unobserved transient peaks and causes are unknown'
    system = target.setdefault('system', {})
    for name in ('cpuPercent', 'ramUsedBytes'):
        value = packet.get('system', {}).get(name)
        if type(value) in (int, float):
            system[name] = max(system.get(name, value), value)
    value = packet.get('system', {}).get('ramAvailableBytes')
    if type(value) in (int, float):
        system['ramAvailableBytesMin'] = min(system.get('ramAvailableBytesMin', value), value)
    for group, rows, identity, fields, capacity in (
        ('processes', packet.get('processes', []), 'process', ('cpuPercent', 'rssBytes', 'privateBytes', 'threads'), 256),
        ('gpus', packet.get('gpus', []), 'index', ('utilizationPercent', 'vramUsedMiB', 'temperatureC', 'powerW'), 32)):
        aggregates = target.setdefault(group, {})
        for row in rows:
            key = str(row.get(identity, 'unknown'))
            if key not in aggregates and len(aggregates) >= capacity:
                continue
            aggregate = aggregates.setdefault(key, {})
            for field in fields:
                value = row.get(field)
                if type(value) in (int, float):
                    aggregate[field] = max(aggregate.get(field, value), value)


def _mergeResourcePeaks(target, source):
    target['samples'] = target.get('samples', 0) + source.get('samples', 0)
    target['semantics'] = source.get('semantics')
    for group in ('system', 'processes', 'gpus'):
        destination = target.setdefault(group, {})
        for key, value in source.get(group, {}).items():
            if isinstance(value, dict):
                row = destination.setdefault(key, {})
                for field, number in value.items():
                    row[field] = max(row.get(field, number), number)
            elif type(value) in (int, float):
                operation = min if key.endswith('Min') else max
                destination[key] = operation(destination.get(key, value), value)


class Storage:
    def __init__(self, root, mode, run, settings):
        self.root, self.mode, self.run, self.settings = Path(root), mode, run, settings
        self.directory = self.root / 'logs' / mode / 'diagnostics' / run
        self.directory.mkdir(parents = True, exist_ok = False)
        self.started = time.time()
        self.observedStart = self.observedEnd = self.started
        self.active = OrderedDict()
        self.recurrences = OrderedDict()
        self.buckets = {}
        self.currentFiles = {}
        self.sequences = {}
        self.totalBytes = 0
        self.lastMaintenance = -float('inf')
        self.dropped = 0
        self.warnings = set()
        self.finished = False
        self.producerStatus = None
        self.ownerPid = os.getpid()
        self.ownerCreated = None
        try:
            import psutil
            self.ownerCreated = psutil.Process(self.ownerPid).create_time()
        except (ImportError, OSError):
            pass
        self.archive = Archive(self.root, mode, settings)
        from .series import Writer
        from .rules import Evaluator
        self.series = Writer(self.root, mode, settings, self.archive)
        self.evaluator = Evaluator(self.root, mode, settings)
        self.fileEnds = {}
        self._recoverClosed()
        self._metadata()
        self._maintain()

    def _metadata(self, ended = None):
        document = {'schema': 1, 'run': self.run, 'mode': self.mode, 'start': self.started,
                    'observedStart': self.observedStart, 'observedEnd': self.observedEnd,
                    'ownerPid': self.ownerPid, 'ownerCreated': self.ownerCreated,
                    'end': ended, 'status': 'failed' if self.finished and ended is None else
                    ('complete' if ended is not None else 'running'),
                    'storageDropped': self.dropped, 'warnings': sorted(self.warnings),
                    'producerShutdown': self.producerStatus,
                    'unresolvedCount': len(self.active),
                    'protectedFiles': sorted({value['file'] for value in self.active.values() if value.get('file')})}
        with (self.directory / 'metadata.json').open('w', encoding = 'utf-8') as stream:
            json.dump(document, stream, allow_nan = False)
        self.archive.observe(self.directory / 'metadata.json')

    def _recoverClosed(self):
        # Startup only, within this owner's run directories. Never repeatedly
        # walk the full log tree. Unknown and possibly active writers are safe.
        directories = sorted((path for path in self.directory.parent.iterdir()
                              if _RUN.fullmatch(path.name) and path != self.directory and not path.is_symlink()), reverse = True)
        for directory in directories[:256]:
            try:
                metadata = _load(directory / 'metadata.json')
                if metadata.get('schema') != 1 or metadata.get('mode') != self.mode or metadata.get('run') != directory.name:
                    continue
                if metadata.get('status') == 'running':
                    pid, created = metadata.get('ownerPid'), metadata.get('ownerCreated')
                    if type(pid) is not int or created is None:
                        continue
                    try:
                        import psutil
                        process = psutil.Process(pid)
                        if abs(process.create_time() - created) < 1:
                            continue
                    except ImportError:
                        continue
                    except psutil.NoSuchProcess:
                        pass
                    except psutil.Error:
                        continue
                for path in directory.iterdir():
                    match = _RECORD.fullmatch(path.name)
                    if not match or path.is_symlink():
                        continue
                    stamp = datetime.datetime.strptime(path.name[:11], '%Y%m%dT%H').replace(tzinfo = datetime.timezone.utc).timestamp()
                    kind = match[1]
                    policy = 'abnormal' if kind == 'records' else 'normal' if kind in ('hourly', 'daily') else 'trace' if kind == 'trace_events' else kind
                    end = stamp + (86400 if kind == 'daily' else 3600)
                    self.archive.seal(path, policy, end)
            except (OSError, ValueError, TypeError):
                self.warnings.add('archive_recovery_incomplete')

    def _maintain(self):
        if time.monotonic() - self.lastMaintenance < 30:
            return
        self.lastMaintenance = time.monotonic()
        # The shared archive maintains its own incremental catalog. No recursive
        # log scan or competing retention owner runs in this collector.
        self.series.maintain()
        status = self.archive.status()
        self.totalBytes = status.get('totalBytes', self.totalBytes)
        if status.get('warning'):
            self.warnings.add(status['warning'])
        self.warnings.update(self.series.warnings)

    def _seal(self, path, kind):
        policy = 'normal' if kind in ('hourly', 'daily') else 'trace' if kind == 'trace_events' else kind
        protected = any(value.get('file') == path.name for value in self.active.values())
        self.archive.seal(path, policy, self.fileEnds.pop(str(path), time.time()), protected = protected)

    def flush(self):
        self.series.flush()

    def _append(self, packet, kind = 'normal', sync = False):
        stamp = _utc(packet.get('utc', time.time())).strftime('%Y%m%dT%H')
        line = json.dumps(packet, ensure_ascii = False, allow_nan = False, separators = (',', ':')) + '\n'
        size = len(line.encode('utf-8'))
        budget = int(self.settings['maxTotalLogs_GB'] * 1_000_000_000)
        if self.totalBytes + size > budget:
            self.dropped += 1
            self.warnings.add('storage_budget_exhausted')
            return None
        previous = self.currentFiles.get(kind)
        path = previous
        if (path is None or path.name[:11] != stamp or
                (path.exists() and path.stat().st_size + size > self.settings['maxFileSize_MB'] * 1024 ** 2)):
            # Never reopen a sealed name, including while compression is still
            # queued. One counter per kind stays bounded across late hours,
            # rotations, compression and retention removal alike.
            sequence = self.sequences.get(kind, 0)
            self.sequences[kind] = sequence + 1
            path = self.directory / f'{stamp}.{kind}.{sequence}.jsonl'
            if previous is not None:
                self._seal(previous, kind)
        self.currentFiles[kind] = path
        end = packet.get('utc', time.time()) + (3600 if kind == 'hourly' else 86400 if kind == 'daily' else 0)
        self.fileEnds[str(path)] = max(self.fileEnds.get(str(path), 0), end)
        with path.open('a', encoding = 'utf-8', newline = '\n') as stream:
            stream.write(line)
            stream.flush()
            if sync:
                import os
                os.fsync(stream.fileno())
        self.totalBytes += size
        self.archive.observe(path)
        return path

    def _event(self, packet):
        from .producer import _eventKey
        from .rules import classifyEvent
        key = (packet.get('process'), packet.get('instance'),
               _eventKey(packet.get('name'), packet.get('trace'), packet.get('tags', {})))
        event = dict(packet)
        expectedKey = hashlib.sha256(json.dumps([self.run, key], sort_keys = True).encode()).hexdigest()
        expected = self.series.expectedLink(expectedKey) if key not in self.active else None
        explicitChange = (packet['kind'] == 'incident' and
                          any(key in packet.get('tags', {}) for key in ('reason', 'code')) and
                          classifyEvent(packet) != 'TRACE')
        expectedOutcome = (expected is not None and not explicitChange) or (packet['kind'] == 'incident' and classifyEvent(packet) == 'TRACE')
        if expectedOutcome:
            event['tags'] = {**(expected or {}).get('tags', {}), **event.get('tags', {})}
            event.update(level = 'TRACE', expectedOutcome = True,
                         incidentId = expected['eventId'] if expected else packet['eventId'],
                         linkStatus = 'expected_outcome_matched' if expected else 'expected_outcome_observed')
            if expected:
                event['duration_s'] = max(0, packet['monotonic'] - expected['monotonic'])
            count = (expected or {}).get('occurrences', 0) + packet.get('repeatCount', 1 if packet['kind'] == 'incident' else 0)
            event['occurrence' if packet['kind'] == 'incident' else 'occurrences'] = count
            path = self._append(event, 'abnormal' if packet['kind'] == 'recovery' else 'trace_events')
            if path is not None:
                if packet['kind'] == 'recovery':
                    self.series.expectedLink(expectedKey, remove = True)
                else:
                    self.series.expectedLink(expectedKey, {'eventId': event['incidentId'], 'utc': packet['utc'],
                        'monotonic': (expected or packet)['monotonic'], 'occurrences': count,
                        'tags': event['tags'], 'level': 'TRACE'})
                self.series.event({**event, 'run': self.run})
            return path is not None
        if packet['kind'] == 'incident':
            active = self.active.get(key)
            if active is not None:
                event['tags'] = {**active.get('tags', {}), **event.get('tags', {})}
                if active.get('level'):
                    event.setdefault('level', active['level'])
                active['occurrences'] += packet.get('repeatCount', 1)
                event.update({'incidentId': active['eventId'], 'occurrence': active['occurrences'],
                              'duration_s': max(0, packet['monotonic'] - active['monotonic']), 'recent': []})
            else:
                if len(self.active) >= 256:
                    # Preserve earlier unresolved evidence instead of evicting it silently.
                    event['linkStatus'] = 'active_incident_capacity_exceeded'
                    self.warnings.add('active_incident_capacity_exceeded')
                else:
                    occurrences = self.recurrences.get(key, 0) + 1
                    self.recurrences[key] = occurrences
                    if len(self.recurrences) > 256:
                        self.recurrences.popitem(last = False)
                    event['recurrence'] = occurrences
                    self.active[key] = {**packet, 'occurrences': 1, 'file': None}
                    event['incidentId'] = packet['eventId']
        else:
            active = self.active.pop(key, None)
            event['incidentId'] = active['eventId'] if active else None
            event['linkStatus'] = 'matched' if active else 'no_observed_incident'
            if active:
                event['tags'] = {**active.get('tags', {}), **event.get('tags', {})}
                if active.get('level'):
                    event.setdefault('level', active['level'])
                event['duration_s'] = max(0, packet['monotonic'] - active['monotonic'])
                event['occurrences'] = active['occurrences'] + packet.get('repeatCount', 0)
        path = self._append(event, 'abnormal')
        if path is not None:
            if expected is not None:
                self.series.expectedLink(expectedKey, remove = True)
            self.series.event({**event, 'run': self.run})
        if key in self.active and path is not None and self.active[key]['file'] is None:
            self.active[key]['file'] = path.name
        self._metadata()
        return path is not None

    def _rollup(self, packet):
        for kind, width in (('hourly', 3600), ('daily', 86400)):
            bucket = int(packet['utc'] // width) * width
            old = self.buckets.get(kind)
            if old is None or old['utc'] != bucket:
                if old is not None:
                    self._append(self._rollupPacket(kind, old), kind)
                old = self.buckets[kind] = {'utc': bucket, 'metrics': {}, 'dropped': 0, 'elapsed_s': 0}
            old['dropped'] += packet.get('dropped', 0)
            old['elapsed_s'] = max(old['elapsed_s'], packet['utc'] - bucket)
            for metric in packet.get('metrics', []):
                key = _metricKey(packet.get('process'), metric)
                if key not in old['metrics']:
                    if len(old['metrics']) >= _MAX_SERIES:
                        self.warnings.add('rollup_series_capacity_exceeded')
                        continue
                    old['metrics'][key] = {'name': metric['name'], 'tags': metric.get('tags', {}),
                                           'process': packet.get('process')}
                _merge(old['metrics'][key], metric)

    def _rollupResource(self, packet):
        for kind, width in (('hourly', 3600), ('daily', 86400)):
            bucket = int(packet['utc'] // width) * width
            old = self.buckets.get(kind)
            if old is None or old['utc'] != bucket:
                if old is not None:
                    self._append(self._rollupPacket(kind, old), kind)
                old = self.buckets[kind] = {'utc': bucket, 'metrics': {}, 'dropped': 0, 'elapsed_s': 0}
            _resourcePeaks(old.setdefault('resources', {}), packet)

    def _rollupPacket(self, kind, bucket):
        return {'kind': kind, 'utc': bucket['utc'], 'elapsed_s': bucket['elapsed_s'],
                'dropped': bucket['dropped'], 'metrics': list(bucket['metrics'].values()),
                'resources': bucket.get('resources', {})}

    def write(self, packet):
        if packet.get('kind') == 'evidence_batch':
            records = packet.get('records')
            if (not isinstance(records, list) or not 1 <= len(records) <= 64 or
                    any(type(row) is not dict or row.get('kind') != 'evidence' for row in records)):
                return False
            # Every child still passes the normal scalar/privacy allowlist.
            saved = [self.write(row) for row in records]
            return all(saved)
        try:
            self._maintain()
            observed = packet.get('utc')
            if type(observed) in (int, float) and math.isfinite(observed):
                self.observedStart = min(self.observedStart, observed)
                self.observedEnd = max(self.observedEnd, observed)
            if packet.get('kind') in ('status', 'evidence'):
                from .producer import _name, _statusValue, _evidenceTags, _TRACE
                if _name(packet.get('name')) is None:
                    return False
                safe = {key: packet[key] for key in ('kind', 'name', 'utc', 'process', 'pid', 'instance', 'slot', 'sequence')
                        if key in packet}
                if packet['kind'] == 'status':
                    safe.update({key: packet[key] for key in ('observedUtc', 'batch', 'batches', 'totalRows', 'omittedRows')
                                 if type(packet.get(key)) in (int, float) and math.isfinite(packet[key])})
                    snapshot = packet.get('snapshot')
                    safe['snapshot'] = snapshot if isinstance(snapshot, str) and _TRACE.fullmatch(snapshot) else None
                    safe['rows'] = [_statusValue(row) for row in packet.get('rows', [])[:50] if type(row) is dict]
                else:
                    safe['tags'] = _evidenceTags(packet.get('tags', {}), self.settings.get('accountDetails', False))
                    trace = packet.get('trace')
                    safe['trace'] = trace if isinstance(trace, str) and _TRACE.fullmatch(trace) else None
                    safe.update({key: packet[key] for key in ('repeatCount', 'firstUtc', 'lastUtc')
                                 if type(packet.get(key)) in (int, float) and math.isfinite(packet[key])})
                abnormal = (packet['kind'] == 'evidence' and
                            (packet.get('name', '').endswith('_slow') or
                             packet.get('name') == 'decision_skipped' and safe.get('tags', {}).get('reason') not in
                             ('account_stopped', 'position_stopped', 'missing_timing', 'missing_round')))
                saved = self._append(safe, 'abnormal' if abnormal else 'normal') is not None
                if packet['kind'] == 'status' and packet.get('batch', 0) == 0:
                    self._metadata()
                return saved
            self.series.feed(packet)
            derived = list(self.evaluator.feed(packet))
            derivedSaved = True
            for event in derived:
                derivedSaved = self._event(event) and derivedSaved
            if packet.get('kind') in ('incident', 'recovery'):
                return self._event(packet) and derivedSaved
            if packet.get('kind') == 'summary':
                self._rollup(packet)
                eventSaved = True
                for event in packet.get('events', [])[:256]:
                    eventSaved = self._event({**packet, **event, 'kind': 'incident', 'metrics': [], 'events': []}) and eventSaved
            elif packet.get('kind') == 'resource':
                self._rollupResource(packet)
            normal = dict(packet)
            normal.pop('recent', None)
            normal.pop('events', None)
            saved = self._append(normal, sync = bool(packet.get('final'))) is not None and derivedSaved
            if packet.get('recent') and self.settings.get('detailedRecords', True):
                saved = self._append({'kind': 'trace', 'utc': packet['utc'], 'process': packet.get('process'),
                                      'instance': packet.get('instance'), 'recent': packet['recent']}, 'trace') is not None and saved
            if packet.get('kind') == 'summary':
                saved = saved and eventSaved
            if packet.get('final'):
                self._metadata()
            return saved
        except (OSError, ValueError, TypeError, sqlite3.Error):
            self.dropped += 1
            self.warnings.add('storage_write_failed')
            return False

    def finish(self, failed = False, producerStatus = None):
        if self.finished:
            return
        self.finished = True
        self.producerStatus = producerStatus
        if producerStatus is not None and not producerStatus.get('confirmed'):
            self.warnings.add('producer_final_records_unconfirmed')
        try:
            for kind, bucket in self.buckets.items():
                self._append(self._rollupPacket(kind, bucket), kind, sync = True)
        except (OSError, ValueError, TypeError):
            self.dropped += 1
            self.warnings.add('final_storage_write_failed')
            failed = True
        try:
            self.evaluator.close()
            self.series.close()
            self.warnings.update(self.series.warnings)
            for kind, path in self.currentFiles.items():
                self._seal(path, kind)
            self.archive.close()
        except Exception:
            self.dropped += 1
            self.warnings.add('final_archive_write_failed')
            failed = True
        self._metadata(ended = None if failed else time.time())


def _records(directory, start, end, errors):
    def inWindow(path):
        if not _RECORD.fullmatch(path.name.removesuffix('.zst').removesuffix('.gz')):
            return False
        try:
            stamp = datetime.datetime.strptime(path.name[:11], '%Y%m%dT%H').replace(tzinfo = datetime.timezone.utc).timestamp()
            return stamp < end and stamp + 3600 > start
        except ValueError:
            errors.add('record_unreadable')
            return False
    paths = []
    for kind in ('records', 'normal', 'abnormal', 'trace_events'):
        paths.extend(paths_for(directory, '*.' + kind + '.*.jsonl', preserve_distinct = True, path_filter = inWindow))
    compressed = {str(path).rsplit('.', 1)[0] for path in paths if path.suffix in ('.zst', '.gz')}
    for path in sorted(paths):
        try:
            # A distinct compressed sibling is read separately. If this plain
            # file disappears, falling back to that sibling would count it twice.
            with open_text(path, fallback = str(path).removesuffix('.zst').removesuffix('.gz') not in compressed) as stream:
                for line in stream:
                    try:
                        packet = json.loads(line)
                        if start <= packet.get('utc', -1) < end:
                            yield packet
                    except (ValueError, TypeError):
                        errors.add('record_incomplete_or_invalid')
        except (OSError, ValueError):
            errors.add('record_unreadable')


def _bottlenecks(metrics):
    result = []
    for metric in metrics:
        name = metric['name'].lower()
        if (metric.get('valueSemantics') == 'interval_total' or
                name.endswith(('_per_s', '_per_second')) or not name.endswith(('_ms', '_s'))):
            continue
        classification = 'unconfirmed'
        for category, words in (('database', ('db.', 'database', 'storage', 'save')),
                                ('ipc', ('ipc', 'queue', 'socket')),
                                ('external', ('rest', 'api.', 'stream', 'exchange')),
                                ('compute', ('inference', 'analysis', 'strategy', 'training', 'simulation'))):
            if any(word in name for word in words):
                classification = category
                break
        result.append({'name': metric['name'], 'process': metric.get('process'), 'category': classification,
                       'p95': metric.get('p95'), 'max': metric.get('max'),
                       'unit': metric.get('unit'),
                       'evidence': 'observed_stage_latency', 'causality': 'unconfirmed'})
    return sorted(result, key = lambda item: (item.get('p95') or 0) * (1000 if item.get('unit') == 's' else 1),
                  reverse = True)[:20]


def _unit(name):
    if name in _TOTAL_UNITS:
        return _TOTAL_UNITS[name]
    if name.endswith(('_per_s', '_per_second')):
        if 'krows' in name:
            return 'krows/s'
        if 'bytes' in name:
            return 'bytes/s'
        if '_mb_' in name.lower():
            return 'MB/s'
        if 'rows' in name or 'records' in name:
            return 'rows/s'
        if 'units' in name:
            return 'units/s'
        return 'count/s'
    return 'ms' if name.endswith('_ms') else ('s' if name.endswith('_s') else 'value')


def _describeMetric(metric):
    """Distinguish observation frequency from the rate of accumulated values."""
    elapsed = metric.get('elapsed_s', 0)
    metric['unit'] = _unit(metric['name'])
    if metric['name'] in _AMOUNT_METRICS:
        asset = metric.get('tags', {}).get('code')
        metric['unit'] = asset if isinstance(asset, str) and re.fullmatch(r'[A-Z0-9]{1,20}', asset) else 'asset_amount_unknown'
        metric['valueSemantics'] = 'asset_amount'
    metric['denominator_s'] = elapsed
    metric['denominatorBasis'] = 'sum_of_producer_windows_containing_this_series'
    metric['observationCount'] = metric['count']
    metric['observationRate_per_s'] = metric['count'] / elapsed if elapsed > 0 else None
    # Preserve the existing field as observation frequency; it is not event throughput.
    metric['throughput_s'] = metric['observationRate_per_s']
    metric['throughputBasis'] = 'observation_count_per_denominator_s'
    total = metric['name'] in _TOTAL_UNITS or metric.get('tags', {}).get('stage') == 'minute_total'
    if metric['name'] not in _AMOUNT_METRICS:
        metric['valueSemantics'] = 'interval_total' if total else 'observation'
    if total:
        metric['total'] = metric['sum']
        metric['total_per_s'] = metric['sum'] / elapsed if elapsed > 0 else None
        metric['totalRateUnit'] = metric['unit'] + '/s'
        metric['totalRateBasis'] = 'sum_of_values_per_denominator_s'


def readInspection(root, mode, start, end, *, process=None):
    now = time.time()
    start = now - 3600 if start is None else float(start)
    end = now if end is None else float(end)
    if not math.isfinite(start) or not math.isfinite(end) or start > end:
        raise ValueError('diagnostics window requires finite UTC start <= end')
    result = {'status': 'unavailable', 'window': {'start': start, 'end': end, 'timezone': 'UTC', 'endExclusive': True},
              'runs': [], 'metrics': [], 'incidents': [], 'resources': [], 'coverage': [],
              'bottlenecks': [], 'comparison': {'status': 'unavailable'}, 'health': {}, 'errors': [],
              'evidence': [], 'evidenceCounts': {'records': 0, 'observations': 0, 'exact': True,
                                               'scope': 'retained_packets_with_observation_UTC_in_requested_window',
                                               'eventTimeExact': True}}
    if start == end:
        result['health'] = {'recordsRead': 0, 'producerDropped': 0, 'storageDropped': 0,
                            'unresolvedIncidents': 0, 'producerFinalization': []}
        result['coverage'].append({'status': 'unavailable', 'reason': 'empty_window'})
        return result
    base = root / 'logs' / mode / 'diagnostics'
    if not base.exists():
        result['coverage'].append({'status': 'unavailable', 'reason': 'no_diagnostics_records'})
        return result
    errors, metrics, baseline = set(), {}, {}
    from .inspection import FrequencyAccumulator, LiveStatusAccumulator
    frequencies = FrequencyAccumulator()
    liveStatus = LiveStatusAccumulator()
    from .inspection import LifecycleAccumulator
    lifecycle = LifecycleAccumulator()
    evidenceHeaps = {name: [] for name in ('decision', 'order', 'routine_skip', 'anomaly')}
    evidenceOmitted = dict.fromkeys(evidenceHeaps, 0)
    dropped = 0
    dropReasons = {}
    scanned = 0
    try:
        directories = sorted((path for path in base.iterdir() if _RUN.fullmatch(path.name)
                              and path.is_dir() and not path.is_symlink()), reverse = True)
    except OSError:
        result['errors'] = ['diagnostics_directory_unreadable']
        return result
    previous = None
    primary = None
    currentMetrics = {}
    resourcePeaks, baselineResources = {}, {}
    for index, directory in enumerate(directories):
        if index >= 256:
            errors.add('inspection_run_scan_limit_reached')
            break
        try:
            runStart = datetime.datetime.strptime(directory.name[:16], '%Y%m%dT%H%M%SZ').replace(tzinfo = datetime.timezone.utc).timestamp()
            metadata = _load(directory / 'metadata.json')
            if metadata.get('schema') != 1 or metadata.get('run') != directory.name or metadata.get('mode') != mode:
                errors.add('unrecognized_run_metadata')
                continue
            metadata = {key: metadata[key] for key in ('schema', 'run', 'mode', 'start', 'end', 'status',
                                                       'storageDropped', 'warnings', 'unresolvedCount',
                                                       'producerShutdown', 'observedStart', 'observedEnd') if key in metadata}
            # New runs record packet bounds so a clock adjustment does not
            # exclude observations; legacy runs retain their original pruning.
            if runStart > end + 1 and metadata.get('observedStart', runStart) > end + 1:
                continue
            if primary is not None and previous is None:
                previous = directory
            if metadata.get('end') is not None and metadata['end'] < start and metadata.get('observedEnd', metadata['end']) < start:
                if previous is None:
                    previous = directory
                continue
        except (OSError, ValueError, TypeError):
            errors.add('run_metadata_unreadable')
            continue
        result['runs'].append(metadata)
        if isinstance(metadata.get('producerShutdown'), dict) and not metadata['producerShutdown'].get('confirmed'):
            errors.add('producer_final_records_unconfirmed')
        if primary is None:
            primary = directory
        if len(result['runs']) > 128:
            errors.add('inspection_run_limit_reached')
            break
        for packet in _records(directory, start, end, errors):
            scanned += 1
            kind = packet.get('kind')
            if kind == 'summary':
                dropped += packet.get('dropped', 0)
                for reason, count in packet.get('dropReasons', {}).items():
                    if (reason in ('series_capacity', 'lock_contention', 'transport', 'evidence_capacity',
                                   'status_capacity', 'lifecycle_capacity', 'decision_capacity')
                            and type(count) is int and count >= 0):
                        dropReasons[reason] = dropReasons.get(reason, 0)+count
                for metric in packet.get('metrics', []):
                    key = _metricKey(packet.get('process'), metric)
                    if directory == primary and (key in currentMetrics or len(currentMetrics) < _MAX_SERIES):
                        if key not in currentMetrics:
                            currentMetrics[key] = {'name': metric['name'], 'tags': metric.get('tags', {}),
                                                   'process': packet.get('process')}
                        _merge(currentMetrics[key], metric)
                    if key not in metrics:
                        if len(metrics) >= _MAX_SERIES:
                            errors.add('inspection_series_limit_reached')
                            continue
                        metrics[key] = {'name': metric['name'], 'tags': metric.get('tags', {}),
                                        'process': packet.get('process'), 'elapsed_s': 0}
                    _merge(metrics[key], metric)
                    metrics[key]['elapsed_s'] += packet.get('elapsed_s', 0)
            elif kind == 'status':
                liveStatus.feed(packet, directory.name)
            elif kind == 'evidence':
                if process and packet.get('process') != process:
                    continue
                packet['run'] = directory.name
                result['evidenceCounts']['records'] += 1
                result['evidenceCounts']['observations'] += packet.get('repeatCount', 1)
                if packet.get('repeatCount', 1) > 1:
                    result['evidenceCounts']['eventTimeExact'] = False
                lifecycle.feed(packet)
                from .producer import _LIFECYCLE, _ROUTINE_SKIPS
                name = packet.get('name')
                group = ('decision' if name == 'decision_detail' else 'order' if name in _LIFECYCLE else
                         'routine_skip' if name == 'decision_skipped' and packet.get('tags', {}).get('reason') in _ROUTINE_SKIPS else 'anomaly')
                capacity = 2048 if group == 'decision' else 256 if group == 'anomaly' else 1024
                rows = evidenceHeaps[group]
                item = (packet.get('utc', 0), scanned, packet)
                if len(rows) < capacity:
                    heapq.heappush(rows, item)
                else:
                    heapq.heappushpop(rows, item)
                    evidenceOmitted[group] += 1
            elif kind in ('incident', 'recovery'):
                packet['run'] = directory.name
                frequencies.feed(packet)
                result['incidents'].append(packet)
                if len(result['incidents']) > _MAX_INSPECT:
                    result['incidents'].sort(key = lambda item: item.get('utc', 0))
                    result['incidents'].pop(0)
                    errors.add('incident_output_truncated')
            elif kind == 'resource':
                if directory == primary:
                    _resourcePeaks(resourcePeaks, packet)
                result['resources'].append(packet)
                if len(result['resources']) > _MAX_INSPECT:
                    result['resources'].sort(key = lambda item: item.get('utc', 0))
                    result['resources'].pop(0)
                    errors.add('resource_output_truncated')
                for gap in packet.get('coverage', []):
                    if gap not in result['coverage'] and len(result['coverage']) < 256:
                        result['coverage'].append(gap)
    for metric in metrics.values():
        _describeMetric(metric)
    result['metrics'] = list(metrics.values())
    result['resources'].sort(key = lambda item: item.get('utc', 0))
    result['incidents'].sort(key = lambda item: item.get('utc', 0))
    result['eventFrequencies'] = frequencies.result()
    result['evidence'] = [item[2] for rows in evidenceHeaps.values() for item in rows]
    result['evidence'].sort(key=lambda row: (row.get('utc', 0), row.get('sequence', 0)))
    result['lifecycleSummary'] = lifecycle.result()
    result['evidenceDisplay'] = {'truncated': any(evidenceOmitted.values()), 'omittedRecords': evidenceOmitted,
                                 'capacities': {'decision': 2048, 'order': 1024, 'routine_skip': 1024, 'anomaly': 256},
                                 'semantics': 'detail display cap only; summary counts include all scanned records'}
    result['liveStatus'] = liveStatus.result(end)
    if mode == 'live' and result['liveStatus']['status'] != 'available':
        result['coverage'].append({'status': result['liveStatus']['status'], 'reason': 'live_status_coverage_incomplete'})
    result['bottlenecks'] = _bottlenecks(result['metrics'])
    result['health'] = {'recordsRead': scanned, 'producerDropped': dropped,
                        'producerDropReasons': dropReasons,
                        'producerDropSemantics': 'lost_observations_or_incidents_plus_failed_envelopes',
                        'storageDropped': sum(item.get('storageDropped', 0) for item in result['runs']),
                        'unresolvedIncidents': sum(item.get('unresolvedCount', 0) for item in result['runs'])}
    result['health']['producerFinalization'] = [{'run': item['run'], **item['producerShutdown']}
                                               for item in result['runs'] if isinstance(item.get('producerShutdown'), dict)]
    result['resourcePeaks'] = resourcePeaks
    if dropped:
        result['evidenceCounts']['exact'] = False
        result['coverage'].append({'status': 'partial', 'reason': 'producer_records_dropped', 'count': dropped})
    if previous is not None:
        # Previous-run rollups are bounded aggregates; never read its full detail history.
        try:
            paths = sorted(paths_for(previous, '*.daily.*.jsonl', preserve_distinct = True))
            latest = set(sorted({str(path).removesuffix('.zst').removesuffix('.gz') for path in paths})[-2:])
            paths = [path for path in paths if str(path).removesuffix('.zst').removesuffix('.gz') in latest]
            compressed = {str(path).rsplit('.', 1)[0] for path in paths if path.suffix in ('.zst', '.gz')}
            for path in paths:
                if not _RECORD.fullmatch(path.name.removesuffix('.zst').removesuffix('.gz')) or path.is_symlink():
                    continue
                with open_text(path, fallback = str(path).removesuffix('.zst').removesuffix('.gz') not in compressed) as stream:
                    for line in stream:
                        packet = json.loads(line)
                        _mergeResourcePeaks(baselineResources, packet.get('resources', {}))
                        for metric in packet.get('metrics', [])[:_MAX_SERIES]:
                            key = _metricKey(metric.get('process'), metric)
                            if key not in baseline and len(baseline) < _MAX_SERIES:
                                baseline[key] = {'name': metric['name']}
                            if key in baseline:
                                _merge(baseline[key], metric)
            comparisons = []
            for metric in currentMetrics.values():
                old = baseline.get(_metricKey(metric.get('process'), metric))
                if old and old.get('avg'):
                    comparisons.append({'name': metric['name'], 'process': metric.get('process'),
                                        'previousAvg': old['avg'], 'currentAvg': metric['avg'],
                                        'changePercent': 100 * (metric['avg'] / old['avg'] - 1)})
            if comparisons:
                result['comparison'] = {'status': 'available', 'run': previous.name,
                                        'currentRun': primary.name if primary else None, 'metrics': comparisons,
                                        'previousScope': 'latest_two_daily_rollup_files',
                                        'currentScope': 'requested_window_in_latest_run',
                                        'conditionsMatched': False,
                                        'note': 'observational comparison; workload equivalence not established'}
            if baselineResources.get('samples') and resourcePeaks.get('samples'):
                result['comparison'].update({'status': 'available', 'run': previous.name,
                                             'currentRun': primary.name if primary else None,
                                             'previousScope': 'latest_two_daily_rollup_files',
                                             'currentScope': 'requested_window_in_latest_run',
                                             'conditionsMatched': False,
                                             'resources': {'previous': baselineResources, 'current': resourcePeaks}})
        except (OSError, ValueError, TypeError):
            errors.add('baseline_unavailable')
    if result.get('lifecycleSummary'):
        result['lifecycleSummary']['inputComplete'] = not (errors or dropped or result['health']['storageDropped'])
    result['errors'] = sorted(errors)
    if result['comparison']['status'] == 'unavailable':
        result['comparison']['reason'] = 'no_previous_run_or_comparable_recorded_baseline'
    if not resourcePeaks:
        result['coverage'].append({'status': 'unavailable', 'reason': 'no_resource_samples_in_requested_window'})
    if scanned:
        result['status'] = 'partial' if errors or dropped or result['health']['storageDropped'] else 'available'
    else:
        result['coverage'].append({'status': 'unavailable', 'reason': 'no_records_in_requested_window'})
    return result
