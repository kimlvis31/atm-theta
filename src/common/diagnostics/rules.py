"""Bounded, observational health rules; no polling, model, or trading actions.

Rules consume already collected windows. Missing sensors and silent business
streams are unknown, never zero. Thresholds describe observed effects, not causes.
"""
from collections import OrderedDict, deque
import hashlib
import json
import math
import uuid


LEVELS = ('TRACE', 'NORMAL', 'RECOVERED', 'WARNING', 'ERROR', 'CRITICAL', 'UNKNOWN')
SEVERITY = {'TRACE': 0, 'NORMAL': 0, 'RECOVERED': 0, 'WARNING': 1, 'ERROR': 2, 'CRITICAL': 3, 'UNKNOWN': -1}
_EFFECTS = ('uncertain', 'incomplete', 'mismatch', 'reconciliation', 'retry_limit',
            'delivery_failed', 'db_failure', 'analysis_failure', 'strategy_evaluation_failed', 'job_failure')
_EXPECTED = frozenset(('no_trade', 'no_trades', 'account_stopped', 'position_stopped',
                       'startup', 'warming_up', 'scheduled_retry', 'invalid_symbol_retry',
                       'external_no_trade', 'expected_gap', 'random_error', 'virtual_random_error',
                       'post_only_rejection', 'gtx_rejection', 'VIRTUALRANDOM', 'GTXREJECTED'))

# Public catalogue also documents deliberate limits to UI clients. Existing
# component incidents are the authoritative API/DB/IPC/analysis/order failures.
CATALOGUE = {
    'resources': 'sustained CPU/RAM/VRAM pressure, observed temperature, disk space and possible RSS leak; absent temperature is unknown',
    'process': 'OS availability, explicit stopped/zombie state, producer heartbeat',
    'network': 'API transport incidents and repeated reconnects; host byte rate alone is not a failure',
    'database': 'explicit read/write failure, conflicting rows, persistent database IO waiting/backlog and latency; host byte throughput alone is not pressure',
    'pipeline': 'observed missing rows, stream lag, queue waiting and healthy-baseline latency',
    'ipc': 'explicit delivery failures, response timeout/expiration and queue waiting',
    'analysis_nna_tm': 'explicit analysis/inference/delivery failures and per-process latency',
    'account_strategy_order': 'explicit uncertainty/reconciliation/strategy failures; expected rejections excluded',
    'research': 'explicit simulation/optimization/training failure and active-job progress uncertainty',
    'diagnostics': 'producer observation/envelope loss; unavailable sensors remain unknown'}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def classifyEvent(event):
    """Classify explicit evidence without creating a second incident."""
    if event.get('kind') == 'recovery':
        return 'TRACE' if event.get('expectedOutcome') else 'RECOVERED'
    if event.get('level') in LEVELS:
        return event['level']
    name, tags = event.get('name', ''), event.get('tags', {})
    # An expected failed request must not hide incomplete clearing or uncertainty.
    if any(token in name for token in _EFFECTS):
        return 'ERROR'
    if tags.get('reason') in _EXPECTED or tags.get('code') in ('VIRTUALRANDOM', 'GTX_REJECTED', 'POST_ONLY_REJECTED', -5022):
        return 'TRACE'
    if name in ('market_invalid_symbol', 'market_stream_fetch_pending', 'account_stream_baseline',
                'fill_stream_coverage', 'virtual_account_observation'):
        return 'WARNING'
    if event.get('kind') == 'incident':
        return 'ERROR'
    return 'TRACE'


class Evaluator:
    """At most 4096 states and 12 healthy observations per state, per collector.

    Repeated bad samples update evidence in memory, not incident frequency.
    Recovery requires two healthy observations. A collector restart starts new
    evidence; old unresolved incidents cannot be silently declared recovered.
    """
    def __init__(self, root, mode, settings):
        self.mode, self.settings = mode, settings
        self.states = OrderedDict()
        self.limit = 4096
        self.started = None
        self.closed = False
        self.capacityReported = False
        self.jobs = OrderedDict()

    def _check(self, packet, name, value, bad, *, level = 'WARNING', sustain = 120,
               tags = None, threshold = None, reason = None, baseline = None, healthyRequired = 2):
        if not _number(value) or type(bad) is not bool:
            return []
        tags = dict(tags or {})
        process = packet.get('process', 'SYSTEM')
        instance = packet.get('instance') or str(packet.get('pid', 'collector'))
        key = (name, process, instance, json.dumps(tags, sort_keys = True))
        now = packet['utc']
        state = self.states.get(key)
        if state is None:
            if len(self.states) >= self.limit:
                retired, oldest = next(iter(self.states.items()))
                if oldest['active'] or now - oldest['last'] <= 600:
                    if self.capacityReported:
                        return []
                    self.capacityReported = True
                    return [{'kind': 'incident', 'name': 'rule.diagnostics_rule_capacity',
                             'rule': 'diagnostics_rule_capacity', 'process': 'DIAGNOSTICS',
                             'instance': 'collector', 'utc': now, 'monotonic': now,
                             'eventId': uuid.uuid4().hex, 'trace': None, 'tags': {},
                             'repeatCount': 1, 'recent': [], 'level': 'WARNING',
                             'evidence': {'reason': 'new_rule_series_unobserved_capacity_limit',
                                          'capacity': self.limit, 'existingBaselinesPreserved': True,
                                          'firstObservedUtc': now, 'lastObservedUtc': now}}]
                self.states.pop(retired)
            state = self.states[key] = {'badSince': None, 'good': 0, 'active': False,
                                        'history': deque(maxlen = 12), 'last': now}
        if now < state['last']:
            return []
        self.states.move_to_end(key)
        # A large missing interval is not evidence of sustained degradation.
        if now - state['last'] > max(180, self.settings.get('summaryInterval_s', 60) * 4):
            state['badSince'], state['good'] = None, 0
            state['history'].clear()
        state['last'] = now
        evidence = {'reason': reason or name, 'value': value, 'threshold': threshold,
                    'lastObservedUtc': now, 'sustain_s': sustain, 'cause': 'unconfirmed'}
        if baseline is not None:
            evidence['healthyBaseline'] = baseline
        if bad:
            state['good'] = 0
            if state['badSince'] is None:
                state['badSince'] = now
            if state['active'] or now - state['badSince'] < sustain:
                return []
            state['active'] = True
            state['first'] = state['badSince']
            kind = 'incident'
        else:
            state['badSince'] = None
            state['history'].append((now, value))
            state['good'] += 1
            if not state['active'] or state['good'] < healthyRequired:
                return []
            state['active'] = False
            kind = 'recovery'
        evidence['firstObservedUtc'] = state['first']
        evidence['observationUtc'] = now
        if kind == 'recovery':
            evidence['recoveredUtc'] = now
        return [{'kind': kind, 'name': 'rule.' + name, 'rule': name,
                 'process': process, 'instance': instance, 'utc': now,
                 'monotonic': packet.get('monotonic', now), 'eventId': uuid.uuid4().hex,
                 'trace': None, 'tags': tags, 'repeatCount': 1 if kind == 'incident' else 0,
                 'recent': [], 'level': level if kind == 'incident' else 'RECOVERED',
                 'evidence': evidence}]

    def feed(self, packet):
        if self.closed or not _number(packet.get('utc')):
            return []
        self.started = packet['utc'] if self.started is None else self.started
        output = []
        if packet.get('kind') == 'resource':
            system = packet.get('system', {})
            def check(name, value, threshold, **kwargs):
                if _number(value):
                    output.extend(self._check(packet, name, value, value >= threshold,
                                              threshold = threshold, **kwargs))
            check('system_cpu_pressure', system.get('cpuPercent'), 98, sustain = 180)
            if _number(system.get('ramUsedBytes')) and _number(system.get('ramTotalBytes')) and system['ramTotalBytes'] > 0:
                check('system_ram_pressure', 100 * system['ramUsedBytes'] / system['ramTotalBytes'], 95)
            if _number(system.get('diskFreeBytes')):
                output.extend(self._check(packet, 'disk_space_exhaustion_risk', system['diskFreeBytes'],
                                          system['diskFreeBytes'] < 1024 ** 3, threshold = 1024 ** 3,
                                          level = 'CRITICAL', sustain = 30))
            for index, row in enumerate(system.get('temperatures', [])[:64]):
                check('cpu_temperature', row.get('temperatureC'), 90, sustain = 60, tags = {'device': str(index)})
            for row in packet.get('gpus', [])[:32]:
                tags = {'device': str(row.get('index', 'unknown'))}
                check('gpu_temperature', row.get('temperatureC'), 90, sustain = 60, tags = tags)
                if _number(row.get('vramUsedMiB')) and _number(row.get('vramTotalMiB')) and row['vramTotalMiB'] > 0:
                    check('gpu_memory_pressure', 100 * row['vramUsedMiB'] / row['vramTotalMiB'], 97, tags = tags)
            for row in packet.get('processes', [])[:256]:
                source = dict(packet, process = row.get('process', 'WORKER'),
                              instance = row.get('instance') or str(row.get('pid', 'unknown')))
                if row.get('producerFinal'):
                    continue
                if type(row.get('alive')) is bool:
                    output.extend(self._check(source, 'process_unavailable', int(not row['alive']),
                                              not row['alive'], level = 'ERROR', sustain = 0,
                                              reason = 'os_process_observation_unavailable'))
                if _number(row.get('heartbeatAge_s')):
                    threshold = max(180, self.settings.get('summaryInterval_s', 60) * 3)
                    output.extend(self._check(source, 'process_heartbeat_stale', row['heartbeatAge_s'],
                                              row['heartbeatAge_s'] > threshold, level = 'ERROR', sustain = 30,
                                              threshold = threshold, reason = 'producer_heartbeat_missing'))
                if row.get('status') in ('stopped', 'zombie', 'dead', 'running', 'sleeping', 'disk-sleep', 'idle'):
                    output.extend(self._check(source, 'process_stalled', int(row['status'] in ('stopped', 'zombie', 'dead')),
                                              row['status'] in ('stopped', 'zombie', 'dead'), level = 'ERROR', sustain = 60))
                if row.get('memoryGrowth') in ('sustained_growth', 'no_sustained_growth'):
                    output.extend(self._check(source, 'possible_memory_leak', row.get('rssGrowthBytes_h', 0),
                                              row['memoryGrowth'] == 'sustained_growth' and row.get('trendWindow_s', 0) >= 300,
                                              sustain = 300, reason = 'sustained_rss_growth_not_proof_of_leak'))
        elif packet.get('kind') == 'summary':
            dropped = packet.get('dropped')
            if _number(dropped):
                output.extend(self._check(packet, 'diagnostics_loss', dropped, dropped > 0,
                                          sustain = 0, reason = 'lost_observations_or_envelopes'))
            for metric in packet.get('metrics', [])[:2048]:
                output.extend(self._metric(packet, metric))
            output.extend(self._research(packet))
        return output

    def _research(self, packet):
        if self.mode != 'research':
            return []
        now = packet['utc']
        processKey = (packet.get('process'), packet.get('instance'))
        for metric in packet.get('metrics', [])[:2048]:
            name, tags = metric.get('name'), metric.get('tags', {})
            if name not in ('research_job_started', 'research_job_finished', 'research_stage_ms',
                            'research_processed_units', 'research_epoch_finished'):
                continue
            key = (*processKey, tags.get('type'), tags.get('device'))
            job = self.jobs.get(key)
            if job is None:
                if len(self.jobs) >= 128:
                    retired = next((key for key, value in self.jobs.items() if value['active'] == 0), None)
                    if retired is None:
                        continue
                    self.jobs.pop(retired)
                job = self.jobs[key] = {'active': 0, 'lastProgress': now, 'tags':
                                       {key: tags[key] for key in ('type', 'device') if key in tags}}
            count = metric.get('count', 0)
            if name == 'research_job_started':
                job['active'] += max(0, count)
            elif name == 'research_job_finished':
                job['active'] = max(0, job['active'] - max(0, count))
            job['lastProgress'] = now
        output = []
        for key, job in self.jobs.items():
            if key[:2] != processKey:
                continue
            age = max(0, now - job['lastProgress'])
            output.extend(self._check(packet, 'research_progress_unconfirmed', age,
                                      job['active'] > 0 and age > 1800, sustain = 60,
                                      threshold = 1800, tags = job['tags'],
                                      reason = 'active_job_without_recent_progress_not_proof_of_stall',
                                      healthyRequired = 1 if job['active'] == 0 else 2))
        return output

    def _metric(self, packet, metric):
        name, tags = metric.get('name', ''), metric.get('tags', {})
        value = metric.get('avg')
        if not _number(value) or tags.get('reason') in _EXPECTED:
            return []
        # Only observed effects are diagnosed. Counts of requests, no-trade
        # periods, expected retry waits and intentional virtual failures are not.
        if name in ('market_data_missing', 'analysis_result_missing'):
            return self._check(packet, name, value, value > 0, tags = tags,
                               threshold = 0, sustain = 300 if tags.get('stage') == 'metric' else 60,
                               reason = 'observed_missing_work')
        if name in ('ipc_response_timeouts', 'ipc_expired', 'market_db_conflicting_rows'):
            return self._check(packet, name, value, value > 0, tags = tags,
                               threshold = 0, sustain = 0, level = 'ERROR', reason = 'observed_failed_work')
        if name == 'market_db_io_waiting':
            return self._check(packet, name, value, value > 0, tags = tags,
                               threshold = 0, sustain = 180, reason = 'persistent_database_io_wait')
        if name in ('api_retries', 'stream_reconnect_attempts', 'ipc_socket_reconnect_attempts', 'order_retry'):
            return self._check(packet, name + '_pressure', value, value >= 3, tags = tags,
                               threshold = 3, sustain = 180, reason = 'repeated_retry_pressure')
        if name.endswith(('_queue_depth', '_queue_rows')) or name in ('ipc_pending_mt_requests', 'ipc_pending_responses'):
            return self._check(packet, name, value, value > 1000, tags = tags,
                               threshold = 1000, sustain = 180, reason = 'persistent_queue_backlog')
        if name == 'stream_receive_lag_ms':
            return self._check(packet, name, value, value > 15000, tags = tags,
                               threshold = 15000, sustain = 120, reason = 'observed_stale_stream_timestamp')
        if name.endswith(('_queue_age_ms', '_queue_wait_ms')):
            return self._check(packet, name, value, value > 5000, tags = tags,
                               threshold = 5000, sustain = 120)
        if not name.endswith('_ms') or metric.get('count', 0) < 5:
            return []
        # Workload identity includes tags; no cross-symbol/device comparisons.
        key = ('latency.' + name, packet.get('process', 'SYSTEM'),
               packet.get('instance') or str(packet.get('pid', 'collector')), json.dumps(tags, sort_keys = True))
        state = self.states.get(key)
        history = state['history'] if state else ()
        baseline = sorted(row[1] for row in history)[len(history) // 2] if len(history) >= 5 else None
        threshold = max(1000, baseline * 3) if baseline is not None else None
        bad = threshold is not None and value > threshold
        return self._check(packet, 'latency.' + name, value, bad, tags = tags,
                           threshold = threshold, baseline = baseline,
                           sustain = 120, reason = 'sustained_latency_above_recent_healthy_median')

    def close(self):
        self.closed = True
        self.states.clear()
        self.jobs.clear()


def identity(event):
    """Stable grouping for frequency; trace groups a request and its clearing."""
    tags = event.get('tags', {})
    linkedOrder = event.get('trace') and event.get('name') in ('order_request_failed', 'clear_incomplete')
    effect = 'order_effect' if linkedOrder else event.get('name')
    parts = [event.get('process'), effect, event.get('trace'),
             {key: tags[key] for key in ('symbol', 'component', 'device', 'type') + (() if linkedOrder else ('stage',)) if key in tags}]
    return hashlib.sha256(json.dumps(parts, sort_keys = True).encode()).hexdigest()[:20]
