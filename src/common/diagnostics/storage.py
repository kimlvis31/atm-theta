"""Owned JSONL records, bounded rollups, retention, and read-only inspection."""
from collections import OrderedDict
import datetime
import json
import math
from pathlib import Path
import re
import time


_RUN = re.compile(r'^\d{8}T\d{6}Z-[a-f0-9]{12}$')
_RECORD = re.compile(r'^\d{8}T\d{2}\.(records|hourly|daily)\.\d+\.jsonl$')
_MAX_INSPECT = 2000
_MAX_SERIES = 16384
_TOTAL_UNITS = {'market_stream_publish_attempt': 'attempts',
                'market_provisional_close_prepared': 'preparations',
                'market_verified_zero_publish_attempt': 'attempts',
                'market_duplicate': 'events', 'analysis_rows_generated': 'rows',
                'analysis_dispatch_attempts': 'attempts'}


def _utc(value):
    return datetime.datetime.fromtimestamp(value, datetime.timezone.utc)


def _load(path):
    with path.open('r', encoding = 'utf-8') as stream:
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
        self._metadata()
        self._maintain()

    def _metadata(self, ended = None):
        document = {'schema': 1, 'run': self.run, 'mode': self.mode, 'start': self.started,
                    'end': ended, 'status': 'failed' if self.finished and ended is None else
                    ('complete' if ended is not None else 'running'),
                    'storageDropped': self.dropped, 'warnings': sorted(self.warnings),
                    'producerShutdown': self.producerStatus,
                    'unresolvedCount': len(self.active),
                    'protectedFiles': sorted({value['file'] for value in self.active.values() if value.get('file')})}
        with (self.directory / 'metadata.json').open('w', encoding = 'utf-8') as stream:
            json.dump(document, stream, allow_nan = False)

    def _maintain(self):
        if time.monotonic() - self.lastMaintenance < 300:
            return
        self.lastMaintenance = time.monotonic()
        now = time.time()
        candidates = []
        logRoot = self.root / 'logs'
        self.totalBytes = 0
        # Read size only for other log owners; never delete their files.
        for path in logRoot.rglob('*'):
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                self.totalBytes += path.stat().st_size
            except OSError:
                self.warnings.add('log_size_scan_incomplete')
        for mode in ('live', 'research'):
            base = logRoot / mode / 'diagnostics'
            if not base.exists():
                continue
            for directory in base.iterdir():
                if not _RUN.fullmatch(directory.name) or directory.is_symlink() or not directory.is_dir():
                    continue
                try:
                    metadata = _load(directory / 'metadata.json')
                except (OSError, ValueError):
                    continue
                if metadata.get('schema') != 1 or metadata.get('run') != directory.name or metadata.get('mode') != mode:
                    continue
                # Active writers, unresolved evidence, and unknown files are protected.
                if directory != self.directory and metadata.get('status') == 'running':
                    continue
                protected = set(metadata.get('protectedFiles', []))
                for path in directory.iterdir():
                    match = _RECORD.fullmatch(path.name)
                    if not match or path.is_symlink() or path.name in protected or path in self.currentFiles.values():
                        continue
                    try:
                        stamp = datetime.datetime.strptime(path.name[:11], '%Y%m%dT%H').replace(tzinfo = datetime.timezone.utc).timestamp()
                        age = self.settings['retentionDays' if match[1] == 'records' else 'rollupRetentionDays']
                        candidates.append((stamp, path, stamp < now - age * 86400))
                    except (OSError, ValueError):
                        continue
        budget = int(self.settings['maxTotalLogs_GB'] * 1_000_000_000)
        for _, path, expired in sorted(candidates):
            if not expired and self.totalBytes <= budget:
                continue
            try:
                size = path.stat().st_size
                path.unlink()
                self.totalBytes = max(0, self.totalBytes - size)
            except OSError:
                self.warnings.add('retention_failed')
        if self.totalBytes > budget:
            self.warnings.add('overall_log_limit_unachievable_owned_files_protected')

    def _append(self, packet, kind = 'records', sync = False):
        stamp = _utc(packet.get('utc', time.time())).strftime('%Y%m%dT%H')
        key = (stamp, kind)
        sequence = self.sequences.get(key, 0)
        path = self.directory / f'{stamp}.{kind}.{sequence}.jsonl'
        line = json.dumps(packet, ensure_ascii = False, allow_nan = False, separators = (',', ':')) + '\n'
        size = len(line.encode('utf-8'))
        budget = int(self.settings['maxTotalLogs_GB'] * 1_000_000_000)
        if self.totalBytes + size > budget:
            self.dropped += 1
            self.warnings.add('storage_budget_exhausted')
            return None
        if path.exists() and path.stat().st_size + size > self.settings['maxFileSize_MB'] * 1024 ** 2:
            sequence += 1
            self.sequences[key] = sequence
            path = self.directory / f'{stamp}.{kind}.{sequence}.jsonl'
        self.currentFiles[kind] = path
        with path.open('a', encoding = 'utf-8', newline = '\n') as stream:
            stream.write(line)
            stream.flush()
            if sync:
                import os
                os.fsync(stream.fileno())
        self.totalBytes += size
        # Bound filename/sequence bookkeeping to current hour, not run duration.
        self.sequences = {key: value for key, value in self.sequences.items() if key[0] == stamp}
        return path

    def _event(self, packet):
        from .producer import _eventKey
        key = (packet.get('process'), packet.get('instance'),
               _eventKey(packet.get('name'), packet.get('trace'), packet.get('tags', {})))
        event = dict(packet)
        if packet['kind'] == 'incident':
            active = self.active.get(key)
            if active is not None:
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
                event['duration_s'] = max(0, packet['monotonic'] - active['monotonic'])
                event['occurrences'] = active['occurrences'] + packet.get('repeatCount', 0)
        path = self._append(event)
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
        try:
            self._maintain()
            if packet.get('kind') in ('incident', 'recovery'):
                return self._event(packet)
            if packet.get('kind') == 'summary':
                self._rollup(packet)
                eventSaved = True
                for event in packet.get('events', [])[:256]:
                    eventSaved = self._event({**packet, **event, 'kind': 'incident', 'metrics': [], 'events': []}) and eventSaved
            elif packet.get('kind') == 'resource':
                self._rollupResource(packet)
            saved = self._append(packet, sync = bool(packet.get('final'))) is not None
            if packet.get('kind') == 'summary':
                saved = saved and eventSaved
            if packet.get('final'):
                self._metadata()
            return saved
        except (OSError, ValueError, TypeError):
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
        self._metadata(ended = None if failed else time.time())


def _records(directory, start, end, errors):
    for path in sorted(directory.glob('*.records.*.jsonl')):
        if not _RECORD.fullmatch(path.name) or path.is_symlink():
            continue
        try:
            stamp = datetime.datetime.strptime(path.name[:11], '%Y%m%dT%H').replace(tzinfo = datetime.timezone.utc).timestamp()
            if stamp >= end or stamp + 3600 <= start:
                continue
            with path.open('r', encoding = 'utf-8') as stream:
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
    metric['denominator_s'] = elapsed
    metric['denominatorBasis'] = 'sum_of_producer_windows_containing_this_series'
    metric['observationCount'] = metric['count']
    metric['observationRate_per_s'] = metric['count'] / elapsed if elapsed > 0 else None
    # Preserve the existing field as observation frequency; it is not event throughput.
    metric['throughput_s'] = metric['observationRate_per_s']
    metric['throughputBasis'] = 'observation_count_per_denominator_s'
    total = metric['name'] in _TOTAL_UNITS or metric.get('tags', {}).get('stage') == 'minute_total'
    metric['valueSemantics'] = 'interval_total' if total else 'observation'
    if total:
        metric['total'] = metric['sum']
        metric['total_per_s'] = metric['sum'] / elapsed if elapsed > 0 else None
        metric['totalRateUnit'] = metric['unit'] + '/s'
        metric['totalRateBasis'] = 'sum_of_values_per_denominator_s'


def readInspection(root, mode, start, end):
    now = time.time()
    start = now - 3600 if start is None else float(start)
    end = now if end is None else float(end)
    if not math.isfinite(start) or not math.isfinite(end) or start > end:
        raise ValueError('diagnostics window requires finite UTC start <= end')
    result = {'status': 'unavailable', 'window': {'start': start, 'end': end, 'timezone': 'UTC', 'endExclusive': True},
              'runs': [], 'metrics': [], 'incidents': [], 'resources': [], 'coverage': [],
              'bottlenecks': [], 'comparison': {'status': 'unavailable'}, 'health': {}, 'errors': []}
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
    dropped = 0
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
            # Run directory timestamp permits skipping future runs without opening files.
            runStart = datetime.datetime.strptime(directory.name[:16], '%Y%m%dT%H%M%SZ').replace(tzinfo = datetime.timezone.utc).timestamp()
            if runStart > end + 1:
                continue
            metadata = _load(directory / 'metadata.json')
            if metadata.get('schema') != 1 or metadata.get('run') != directory.name or metadata.get('mode') != mode:
                errors.add('unrecognized_run_metadata')
                continue
            metadata = {key: metadata[key] for key in ('schema', 'run', 'mode', 'start', 'end', 'status',
                                                       'storageDropped', 'warnings', 'unresolvedCount',
                                                       'producerShutdown') if key in metadata}
            if primary is not None and previous is None:
                previous = directory
            if metadata.get('end') is not None and metadata['end'] < start:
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
            elif kind in ('incident', 'recovery'):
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
    result['bottlenecks'] = _bottlenecks(result['metrics'])
    result['health'] = {'recordsRead': scanned, 'producerDropped': dropped,
                        'producerDropSemantics': 'lost_observations_or_incidents_plus_failed_envelopes',
                        'storageDropped': sum(item.get('storageDropped', 0) for item in result['runs']),
                        'unresolvedIncidents': sum(item.get('unresolvedCount', 0) for item in result['runs'])}
    result['health']['producerFinalization'] = [{'run': item['run'], **item['producerShutdown']}
                                               for item in result['runs'] if isinstance(item.get('producerShutdown'), dict)]
    result['resourcePeaks'] = resourcePeaks
    if dropped:
        result['coverage'].append({'status': 'partial', 'reason': 'producer_records_dropped', 'count': dropped})
    if previous is not None:
        # Previous-run rollups are bounded aggregates; never read its full detail history.
        try:
            paths = sorted(previous.glob('*.daily.*.jsonl'))[-2:]
            for path in paths:
                if not _RECORD.fullmatch(path.name) or path.is_symlink():
                    continue
                with path.open('r', encoding = 'utf-8') as stream:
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
