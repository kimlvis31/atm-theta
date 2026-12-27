"""Read-only, bounded summaries of the optional 30-second paper observations.

Only numeric diagnostics and allowlisted identifiers leave this reader. Missing
observations are never interpreted as healthy accounts or idle trading.
"""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re
from common.logs.archive import open_text

_INTERVAL = 30
_MAX_LINE = 4 * 1024 * 1024
_MAX_GROUPS = 4096
_MAX_GAPS = 256
_RESERVOIR = 4096
_ACCOUNTS = tuple('ATM_PAPER_%02d' % value for value in range(1, 5))
_SYMBOL = re.compile(r'^[A-Z0-9_]{2,40}$')
_ANALYZER = re.compile(r'^ANALYZER(?:[0-9]|1[0-9])$')
_INDICATOR = re.compile(r'^[012]_(MMACD|SWING_0|SMA_0|EMA_0|WMA_0|BOL_0|DMIxADX_0|MFI_0|PSAR_0|VOL_0|NES_0|WOI_0|MST_0)$')
_DATA_TIMINGS = ('apiToAnalyzer_ms', 'analyzerStreamHandling_ms',
                 'arrivalToGenerationStart_ms', 'arrivalToTradeManager_ms')
_MEASUREMENT = ('requests', 'acknowledged', 'post_only_rejected', 'fill_events',
                'round_trips', 'clear_requests', 'open_positions', 'pending_orders',
                'response_latency_count', 'response_latency_total_ms', 'response_latency_max_ms')


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _list(value):
    return value if type(value) is list else []


class _Stats:
    def __init__(self, quantiles=False):
        self.count = 0
        self.total = 0.0
        self.minimum = self.maximum = self.first = self.last = None
        self.x = self.y = self.xx = self.xy = 0.0
        self.values = [] if quantiles else None
        self.random = random.Random(0) if quantiles else None
        self.worst = None
        self.origin = None
        self.delayed = self.recoveries = 0
        self.previousDelayed = {}
        self.changes = self.increases = self.decreases = 0

    def add(self, value, epoch, symbol=None, openTime=None):
        value = _number(value)
        if value is None:
            return
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        if self.maximum is None or value > self.maximum:
            self.maximum = value
            self.worst = {'epoch': epoch, 'symbol': symbol}
            if openTime is not None:
                self.worst['openTime'] = openTime
        point = (epoch, value)
        if self.last is not None and epoch > self.last[0]:
            self.changes += int(value != self.last[1])
            self.increases += int(value > self.last[1])
            self.decreases += int(value < self.last[1])
        if self.first is None or epoch < self.first[0]:
            self.first = point
        if self.last is None or epoch >= self.last[0]:
            self.last = point
        # Seconds since UTC day zero avoids large epoch-square subtraction.
        if self.origin is None:
            self.origin = epoch
        x = epoch - self.origin
        self.x += x
        self.y += value
        self.xx += x*x
        self.xy += x*value
        if self.values is not None:
            if symbol is not None:
                delayed = value >= 60000
                self.delayed += int(delayed)
                self.recoveries += int(self.previousDelayed.get(symbol) is True and not delayed)
                self.previousDelayed[symbol] = delayed
            if len(self.values) < _RESERVOIR:
                self.values.append(value)
            else:
                index = self.random.randrange(self.count)
                if index < _RESERVOIR:
                    self.values[index] = value

    def report(self, expected=None):
        denominator = self.count*self.xx - self.x*self.x
        result = {'count': self.count, 'mean': self.total/self.count if self.count else None,
                  'min': self.minimum, 'max': self.maximum,
                  'first': self.first[1] if self.first else None,
                  'last': self.last[1] if self.last else None,
                  'firstEpoch': self.first[0] if self.first else None,
                  'lastEpoch': self.last[0] if self.last else None, 'worst': self.worst,
                  'delta': self.last[1]-self.first[1] if self.count else None,
                  'changes': self.changes, 'increases': self.increases, 'decreases': self.decreases,
                  'slopePerHour': (3600*(self.count*self.xy-self.x*self.y)/denominator
                                   if denominator > 0 else None)}
        if expected is not None:
            result['missingObservations'] = max(0, expected-self.count)
        if self.values is not None:
            values = sorted(self.values)
            result.update(p95=values[math.ceil(.95*len(values))-1] if values else None,
                          p95Estimated=self.count > _RESERVOIR,
                          p95RetainedSamples=len(values), worst=self.worst,
                          fullMinuteDelayCount=self.delayed, recoveries=self.recoveries,
                          unrecoveredSymbols=sorted(symbol for symbol, delayed in self.previousDelayed.items() if delayed))
        return result


def _metric(groups, name, value, epoch, symbol=None, quantiles=False, openTime=None):
    if name not in groups and len(groups) >= _MAX_GROUPS:
        return
    if name not in groups:
        groups[name] = _Stats(quantiles)
    groups[name].add(value, epoch, symbol, openTime)


class _DelayIncidents:
    """Bounded observed episodes; missing observations never prove recovery."""
    def __init__(self):
        self.episodes = []
        self.episodeCount = 0
        self.active = None
        self.previousSlot = None
        self.previousStale = set()
        self.hourly = {}
        self.droppedHourlyIncidents = 0

    def _finish(self, resolution, recoveryEpoch=None):
        if self.active is None:
            return
        self.active.update(resolution=resolution, recoveryEpoch=recoveryEpoch,
                           unresolved=resolution != 'recovered')
        self.episodeCount += 1
        if len(self.episodes) < _MAX_GAPS:
            self.episodes.append(self.active)
        self.active = None

    def observe(self, epoch, observations):
        slot = int(epoch//_INTERVAL)*_INTERVAL
        stale = {symbol for symbol, (value, age) in observations.items() if value is True}
        continuous = self.previousSlot is not None and slot == self.previousSlot+_INTERVAL
        known = all(observations.get(symbol, (None, None))[0] is not None
                    for symbol in self.previousStale)
        if self.active is not None and (not continuous or not known):
            self._finish('unknown')
        if stale:
            if self.active is None:
                self.active = {'firstObservedEpoch': epoch, 'lastObservedEpoch': epoch,
                               'continuousObservedSamples': 0, 'peakBarCloseAgeSeconds': None,
                               'affectedSymbols': [], 'affectedSymbolsTruncated': False,
                               'simultaneousStaleSymbolsPeak': 0}
            incident = self.active
            incident['lastObservedEpoch'] = epoch
            incident['continuousObservedSamples'] += 1
            incident['simultaneousStaleSymbolsPeak'] = max(incident['simultaneousStaleSymbolsPeak'], len(stale))
            affected = sorted(set(incident['affectedSymbols']) | stale)
            incident['affectedSymbolsTruncated'] |= len(affected) > 64
            incident['affectedSymbols'] = affected[:64]
            ages = [observations[symbol][1] for symbol in stale if observations[symbol][1] is not None]
            if ages:
                peak = max(ages)
                old = incident['peakBarCloseAgeSeconds']
                incident['peakBarCloseAgeSeconds'] = peak if old is None else max(old, peak)
        elif self.active is not None:
            self._finish('recovered', epoch)
        self.previousSlot, self.previousStale = slot, stale

    def receipt(self, delay, epoch, symbol, bar):
        if delay is None or not 0 <= delay < 60000:
            return
        hour = int(epoch//3600)*3600
        old = self.hourly.get(hour)
        if old is None and len(self.hourly) >= _MAX_GAPS:
            self.droppedHourlyIncidents += 1
            return
        if old is None or delay > old['barCloseToReceiveMs']:
            self.hourly[hour] = {'hourStartEpoch': hour, 'epoch': epoch, 'symbol': symbol,
                                 'openTime': bar, 'barCloseToReceiveMs': delay}

    def report(self):
        self._finish('window_end')
        return {'staleEpisodes': self.episodes, 'staleEpisodeCount': self.episodeCount,
                'staleEpisodesTruncated': self.episodeCount > len(self.episodes),
                'staleEpisodeScope': 'consecutive_observed_samples_with_any_stale_symbol',
                'worstSubMinuteBarCloseToReceiveByHour': [self.hourly[key] for key in sorted(self.hourly)],
                'droppedSubMinuteHourlyIncidents': self.droppedHourlyIncidents}


class _ArmedIdleObservation:
    """Observed inactivity only; missing state or identity breaks continuity."""
    def __init__(self):
        self.active = self.longest = None
        self.previousSlot = self.identity = None

    @staticmethod
    def sample(row, epoch):
        items = [item for item in _list(row.get('accounts'))
                 if type(item) is dict and item.get('id') == 'ATM_PAPER_04']
        if len(items) != 1:
            return None
        item = items[0]
        risk = item.get('risk')
        measured = row.get('measurement')
        if type(risk) is not dict or type(measured) is not dict:
            return None
        observations = measured.get('observations')
        if type(observations) is not dict:
            return None
        requests = _number(observations.get('requests'))
        pid, created = row.get('pid'), _number(row.get('created'))
        if (type(pid) is not int or pid <= 0 or created is None or
                requests is None or requests < 0 or
                item.get('status') != 'ACTIVE' or
                any(item.get(key) is not True for key in ('exists', 'enabled', 'armed')) or
                measured.get('exists') is not True or measured.get('armed') is not True or
                _number(item.get('nEnabledPositions')) != 2 or
                any(_number(item.get(key)) != 0 for key in
                    ('nOpenPositions', 'nPendingHandlers', 'nPendingRequests')) or
                item.get('pendingSymbols') != [] or
                any(risk.get(key) is not False for key in
                    ('risk_halted', 'uncertain', 'restart_requires_manual_resume')) or
                risk.get('snapshot_known') is not True or
                any(_number(observations.get(key)) != 0 for key in ('open_positions', 'pending_orders'))):
            return None
        return epoch, requests, (pid, created)

    def observe(self, slot, sample):
        if sample is None:
            self.active = self.previousSlot = self.identity = None
            return
        epoch, requests, identity = sample
        continuous = (self.active is not None and self.previousSlot == slot-_INTERVAL and
                      self.identity == identity and self.active['requestCount'] == requests)
        if not continuous:
            self.active = {'firstObservedEpoch': epoch, 'lastObservedEpoch': epoch,
                           'observedDurationSeconds': 0, 'continuousObservedSamples': 0,
                           'requestCount': requests}
        self.active['lastObservedEpoch'] = epoch
        self.active['observedDurationSeconds'] = epoch-self.active['firstObservedEpoch']
        self.active['continuousObservedSamples'] += 1
        if (self.longest is None or
                self.active['observedDurationSeconds'] >= self.longest['observedDurationSeconds']):
            self.longest = dict(self.active)
        self.previousSlot, self.identity = slot, identity

    def report(self):
        span = dict(self.longest) if self.longest is not None else None
        if span is not None:
            span['stillObservedAtWindowEnd'] = self.active == self.longest
        return {'account': 'ATM_PAPER_04', 'longestContinuousSpan': span,
                'scope': 'consecutive_30_second_samples_with_unchanged_requests',
                'interpretation': 'observed_inactivity_only_not_a_fault_diagnosis'}


def _rows(path, diagnostics):
    try:
        with open_text(path) as handle:
            while True:
                line = handle.readline(_MAX_LINE+1)
                if not line:
                    break
                if len(line) > _MAX_LINE:
                    while line and not line.endswith('\n'):
                        line = handle.readline(_MAX_LINE+1)
                    diagnostics['oversizedRows'] += 1
                    continue
                try:
                    row = json.loads(line)
                    if type(row) is not dict:
                        raise ValueError
                    yield row
                except (ValueError, RecursionError):
                    diagnostics['invalidRows'] += 1
    except FileNotFoundError:
        diagnostics['missingFiles'] += 1
    except (OSError, EOFError, UnicodeError):
        diagnostics['unreadableFiles'] += 1


def _resources(row, epoch, metrics):
    resources = row.get('resources', {})
    if type(resources) is not dict:
        return
    host = resources.get('host', {})
    if type(host) is dict:
        for name in ('cpuPercent', 'ramTotalBytes', 'ramUsedBytes', 'ramPercent', 'temperatureC'):
            _metric(metrics, 'host.'+name, host.get(name), epoch)
    gpu = resources.get('gpu', {})
    for device in _list(gpu.get('devices')) if type(gpu) is dict else []:
        if type(device) is not dict or type(device.get('index')) not in (int, float):
            continue
        index = device['index']
        if not math.isfinite(index) or index < 0 or index > 64:
            continue
        for name in ('utilizationPercent', 'memoryUsedMiB', 'memoryTotalMiB', 'temperatureC', 'memoryTemperatureC'):
            _metric(metrics, 'gpu.%s.%s' % (int(index), name), device.get(name), epoch)
    totals = {'cpuPercent': 0, 'rssBytes': 0, 'privateBytes': 0}
    known = dict.fromkeys(totals, 0)
    processes = _list(resources.get('processes'))
    for process in processes:
        if type(process) is not dict:
            continue
        for name in totals:
            value = _number(process.get(name))
            if value is not None:
                totals[name] += value
                known[name] += 1
                pid = process.get('pid')
                created = _number(process.get('created'))
                if type(pid) is int and pid > 0 and created is not None:
                    _metric(metrics, 'process.%s.%s.%s' % (pid, created, name), value, epoch)
    for name in totals:
        _metric(metrics, 'atm.'+name, totals[name] if processes and known[name] == len(processes) else None, epoch)
    _metric(metrics, 'processErrors', resources.get('processErrors'), epoch)
    temperatures = resources.get('temperatures', {})
    readings = temperatures.get('readings', []) if type(temperatures) is dict else []
    for index, sensor in enumerate(_list(readings)[:64]):
        if type(sensor) is dict:
            _metric(metrics, 'temperature.%s.C' % index, sensor.get('temperatureC'), epoch)


def _accounts(row, epoch, accounts):
    for item in _list(row.get('accounts')):
        if type(item) is not dict or type(item.get('id')) is not str or item['id'] not in accounts:
            continue
        account = accounts[item['id']]
        account['observations'] += 1
        for key in ('exists', 'enabled', 'armed'):
            if type(item.get(key)) is bool:
                account[key+'TrueObservations'] += int(item[key])
            _metric(account['metrics'], key, int(item[key]) if type(item.get(key)) is bool else None, epoch)
        status = item.get('status')
        if status in ('ACTIVE', 'INACTIVE', 'STOPPED', 'STARTING', 'RUNNING'):
            account['statusCounts'][status] = account['statusCounts'].get(status, 0)+1
        for name in ('nEnabledPositions', 'nOpenPositions', 'nPendingHandlers', 'nPendingRequests'):
            _metric(account['metrics'], name, item.get(name), epoch)
        for symbol in _list(item.get('pendingSymbols')):
            if isinstance(symbol, str) and _SYMBOL.fullmatch(symbol) and len(account['pendingSymbols']) < _MAX_GROUPS:
                pending = account['pendingSymbols'].setdefault(symbol, {'observations': 0, 'first': epoch, 'last': epoch})
                pending['observations'] += 1
                pending['first'] = min(pending['first'], epoch)
                pending['last'] = max(pending['last'], epoch)
        risk = item.get('risk', {})
        if type(risk) is dict:
            for name in ('riskForcedCloses', 'rejectedOrders', 'riskEntriesDisabled',
                         'risk_halted', 'uncertain', 'snapshot_known', 'restart_requires_manual_resume'):
                value = risk.get(name)
                _metric(account['metrics'], name, int(value) if type(value) is bool else value, epoch)


def _analysis(row, epoch, symbols, latencies, diagnostics, start=None, end=None, incidents=None):
    slot = int(epoch//_INTERVAL)*_INTERVAL
    observations = {}
    for item in _list(row.get('analysis')):
        if type(item) is not dict or not isinstance(item.get('symbol'), str) or not _SYMBOL.fullmatch(item['symbol']):
            continue
        symbol = item['symbol']
        if symbol not in symbols and len(symbols) >= _MAX_GROUPS:
            diagnostics['groupLimitRows'] += 1
            continue
        state = symbols.setdefault(symbol, {'observations': 0, 'ready': {}, 'metrics': {},
                                           'lastBar': None, 'previousLagging': None,
                                           'laggingObservations': 0, 'stalledObservations': 0,
                                           'recoveries': 0, 'latestObservation': None,
                                           'barUnchangedSince': None, 'longestUnchangedBarSeconds': 0,
                                           'missingGeneralIndicatorCounts': {}, 'previousStale': None,
                                           'staleObservations': 0, 'staleRecoveries': 0,
                                           'statusCounts': {}, 'chronologicalStatusCounts': {},
                                           'lastSlot': None, 'observationGaps': 0})
        continuous = state['lastSlot'] is not None and slot == state['lastSlot']+_INTERVAL
        if state['lastSlot'] is not None and slot > state['lastSlot']+_INTERVAL:
            state['observationGaps'] += 1
        if not continuous:
            state['barUnchangedSince'] = slot
        state['lastSlot'] = max(slot, state['lastSlot']) if state['lastSlot'] is not None else slot
        state['observations'] += 1
        state['latestObservation'] = max(epoch, state['latestObservation'] or epoch)
        analyzer = item.get('analyzer')
        if isinstance(analyzer, str) and _ANALYZER.fullmatch(analyzer):
            mapping = state.setdefault('analyzerObservations', {})
            mapping[analyzer] = mapping.get(analyzer, 0)+1
            state['latestAnalyzer'] = analyzer
        status = item.get('status')
        if status in ('CURRENCYNOTFOUND', 'WAITINGTRADING', 'CONFIGNOTFOUND', 'WAITINGSTREAM',
                      'WAITINGDATAAVAILABLE', 'QUEUED', 'FETCHING', 'INITIALANALYZING', 'ANALYZING', 'ERROR'):
            state['statusCounts'][status] = state['statusCounts'].get(status, 0)+1
        chronological = item.get('chronologicalStatus')
        if chronological in ('empty', 'future', 'stale', 'current'):
            state['chronologicalStatusCounts'][chronological] = state['chronologicalStatusCounts'].get(chronological, 0)+1
        readiness = {'nnaReady': item.get('nnaReady'), 'generalIndicatorsReady': None}
        nnaCount = _number(item.get('nnaCount'))
        state['nnaExpected'] = nnaCount > 0 if nnaCount is not None else None
        if nnaCount == 0:
            readiness.pop('nnaReady')
        count, readyCount = _number(item.get('generalIndicatorCount')), _number(item.get('generalIndicatorsReady'))
        if count is not None and readyCount is not None:
            readiness['generalIndicatorsReady'] = count == readyCount
        strategies = item.get('strategyInputsReady', {})
        if type(strategies) is dict:
            for name in ('MMACDDEFAULT', 'SPDDEFAULT', 'example_momentum'):
                readiness['strategy.'+name] = strategies.get(name)
        for name, value in readiness.items():
            ready = state['ready'].setdefault(name, {'known': 0, 'ready': 0})
            if type(value) is bool:
                ready['known'] += 1
                ready['ready'] += int(value)
        for name in ('nnaCount', 'generalIndicatorCount', 'generalIndicatorsReady', 'lastReceived', 'latestOutputTimestamp'):
            _metric(state['metrics'], name, item.get(name), epoch)
        _metric(state['metrics'], 'missingGeneralIndicatorCount', item.get('missingGeneralIndicatorCount'), epoch)
        for name in _list(item.get('missingGeneralIndicators')):
            if isinstance(name, str) and _INDICATOR.fullmatch(name):
                state['missingGeneralIndicatorCounts'][name] = state['missingGeneralIndicatorCounts'].get(name, 0)+1
        bar = _number(item.get('latestOutputTimestamp'))
        received = _number(item.get('lastReceived'))
        age = epoch-(received+60) if received is not None else None
        delay = _number(item.get('barCloseToReceive_ms'))
        lagging = delay >= 60000 if delay is not None else None
        _metric(state['metrics'], 'sourceBarCloseAgeSeconds', age, epoch)
        freshnessBar = bar if bar is not None else received
        state['freshnessSource'] = 'latestOutputTimestamp' if bar is not None else 'lastReceived' if received is not None else None
        freshnessAge = epoch-(freshnessBar+60) if freshnessBar is not None else None
        _metric(state['metrics'], 'outputBarCloseAgeSeconds', freshnessAge, epoch)
        stale = (chronological == 'stale' if chronological in ('current', 'future', 'stale') else
                 freshnessAge > 120 if freshnessAge is not None else None)
        observations[symbol] = (stale, freshnessAge)
        if stale is not None:
            state['staleObservations'] += int(stale)
            state['staleRecoveries'] += int(state['previousStale'] is True and not stale)
            state['previousStale'] = stale
        if lagging is not None:
            state['laggingObservations'] += int(lagging)
            if state['previousLagging'] is True and not lagging:
                state['recoveries'] += 1
            state['previousLagging'] = lagging
        if bar is not None and state['lastBar'] is not None and bar <= state['lastBar']:
            if bar == state['lastBar']:
                state['longestUnchangedBarSeconds'] = max(state['longestUnchangedBarSeconds'], slot-state['barUnchangedSince'])
                # Repeated 30-second observations of the same minute are normal.
                missedTwoBars = freshnessAge is not None and freshnessAge >= 120
                state['stalledObservations'] += int(continuous and (missedTwoBars or chronological == 'stale'))
            diagnostics['duplicateBars' if bar == state['lastBar'] else 'outOfOrderBars'] += 1
            continue
        if bar is None:
            diagnostics['unidentifiedBarObservations'] += 1
            continue
        state['lastBar'] = bar
        state['barUnchangedSince'] = slot
        receivedNs = _number(item.get('paperReceived_ns'))
        receivedAt = receivedNs/1000000000 if receivedNs is not None else None
        latencyEpoch = receivedAt if receivedAt is not None else epoch
        if receivedAt is not None and ((start is not None and receivedAt < start) or
                                       (end is not None and receivedAt >= end)):
            diagnostics['outsideWindowReceipts'] += 1
            continue
        diagnostics['measuredBars'] += 1
        if incidents is not None:
            incidents.receipt(delay, latencyEpoch, symbol, bar)
        _metric(latencies, 'barCloseToReceive', item.get('barCloseToReceive_ms'), latencyEpoch, symbol, True, bar)
        average = _number(item.get('averageAnalysisGenerationTime_ns'))
        _metric(latencies, 'analysisGeneration', average/1000000 if average is not None else None, latencyEpoch, symbol, True, bar)
        timing = item.get('paperTiming', {})
        if type(timing) is dict:
            timingBar = _number(timing.get('openTime'))
            if timingBar is not None and timingBar != bar:
                diagnostics['mismatchedTimingBars'] += 1
                continue
            for name in ('generation_ms', 'dispatchToTradeManager_ms'):
                value = _number(timing.get(name))
                if value is not None and value >= 0:
                    _metric(latencies, name[:-3], value, latencyEpoch, symbol, True, bar)
            types = timing.get('dataTypes', {})
            if type(types) is dict:
                for kind in ('K', 'D', 'A', 'M'):
                    data = types.get(kind, {})
                    if type(data) is dict:
                        for name in _DATA_TIMINGS:
                            value = _number(data.get(name))
                            if value is not None and value >= 0:
                                _metric(latencies, kind+'.'+name[:-3], value, latencyEpoch, symbol, True, bar)
    if incidents is not None:
        incidents.observe(epoch, observations)


def inspectPaper(root, start, end):
    """Summarize UTC [start,end) without writing or contacting the running core."""
    if (type(start) is not int or type(end) is not int or start < 0 or end <= start):
        raise ValueError('Paper inspection needs a nonempty UTC epoch window.')
    root = Path(root)
    expected = (end-1)//_INTERVAL - (start+_INTERVAL-1)//_INTERVAL + 1
    coverage = {'intervalSeconds': _INTERVAL, 'expectedSamples': expected, 'observedSamples': 0,
                'failedSamples': 0, 'skippedSamples': 0, 'missingSamples': 0,
                'duplicateSamples': 0, 'gaps': [], 'gapGroups': 0, 'complete': False,
                'failureObservations': 0, 'skippedObservations': 0}
    diagnostics = dict.fromkeys(('invalidRows', 'oversizedRows', 'missingFiles', 'unreadableFiles',
                                'duplicateBars', 'outOfOrderBars', 'groupLimitRows', 'measuredBars',
                                'unidentifiedBarObservations', 'outsideWindowReceipts', 'mismatchedTimingBars'), 0)
    accounts = {name: {'observations': 0, 'existsTrueObservations': 0, 'enabledTrueObservations': 0,
                       'armedTrueObservations': 0, 'metrics': {}, 'statusCounts': {},
                       'pendingSymbols': {}} for name in _ACCOUNTS}
    metrics, symbols, measurement = {}, {}, {}
    names = ['barCloseToReceive', 'analysisGeneration', 'generation', 'dispatchToTradeManager']
    names.extend(kind+'.'+name[:-3] for kind in ('K', 'D', 'A', 'M') for name in _DATA_TIMINGS)
    latencies = {name: _Stats(True) for name in names}
    incidents = _DelayIncidents()
    armedIdle = _ArmedIdleObservation()
    day = start//86400*86400
    gap = None
    def finishGap():
        nonlocal gap
        if gap is not None:
            coverage['gapGroups'] += 1
            if len(coverage['gaps']) < _MAX_GAPS:
                coverage['gaps'].append(gap)
            gap = None
    while day < end:
        slots = {}
        idleSamples = {}
        date = datetime.fromtimestamp(day, timezone.utc).strftime('%Y%m%d')
        path = root/'logs'/'live'/'core'/('paper_samples_'+date+'.jsonl')
        for row in _rows(path, diagnostics):
            epoch = row.get('epoch')
            if (type(epoch) not in (int, float) or not math.isfinite(epoch) or
                    epoch < start or epoch >= end or epoch < day or epoch >= day+86400):
                continue
            if row.get('schemaVersion') != 1 or row.get('event') != 'paper_inspection_sample' or epoch % _INTERVAL:
                diagnostics['invalidRows'] += 1
                continue
            outcome = row.get('outcome')
            rank = 3 if outcome == 'ok' else 2 if outcome == 'failure' else 1 if outcome == 'skipped' else 0
            if not rank:
                if outcome != 'complete':
                    diagnostics['invalidRows'] += 1
                continue
            coverage['failureObservations'] += int(rank == 2)
            coverage['skippedObservations'] += int(rank == 1)
            old = slots.get(int(epoch), 0)
            coverage['duplicateSamples'] += int(bool(old))
            slots[int(epoch)] = max(old, rank)
            if rank != 3 or old == 3:
                continue
            observedEpoch = _number(row.get('observedEpochSeconds'))
            observedEpoch = observedEpoch if observedEpoch is not None and epoch <= observedEpoch < epoch+30 else epoch
            idleSamples[int(epoch)] = armedIdle.sample(row, observedEpoch)
            _resources(row, observedEpoch, metrics)
            _accounts(row, observedEpoch, accounts)
            _analysis(row, observedEpoch, symbols, latencies, diagnostics, start, end, incidents)
            for name in ('nAnalyzers', 'nRunningAnalyzers', 'expectedAnalyzers'):
                _metric(metrics, 'analyzers.'+name, row.get(name), observedEpoch)
            measured = row.get('measurement', {})
            observations = measured.get('observations', {}) if type(measured) is dict else {}
            if type(observations) is dict:
                for name in _MEASUREMENT:
                    _metric(measurement, name, observations.get(name), observedEpoch)
        first = max((start+29)//30*30, day)
        for epoch in range(first, min(end, day+86400), _INTERVAL):
            rank = slots.get(epoch, 0)
            armedIdle.observe(epoch, idleSamples.get(epoch) if rank == 3 else None)
            key = 'observedSamples' if rank == 3 else 'failedSamples' if rank == 2 else 'skippedSamples' if rank == 1 else 'missingSamples'
            coverage[key] += 1
            if rank == 3:
                finishGap()
            else:
                reason = 'failure' if rank == 2 else 'skipped' if rank == 1 else 'missing'
                if gap is not None and gap['end'] == epoch and gap['reason'] == reason:
                    gap['end'] = min(end, epoch+30)
                    gap['samples'] += 1
                else:
                    finishGap()
                    gap = {'start': epoch, 'end': min(end, epoch+30), 'samples': 1, 'reason': reason}
        day += 86400
    finishGap()
    observed = coverage['observedSamples']
    coverage['gapsTruncated'] = coverage['gapGroups'] > len(coverage['gaps'])
    coverage['complete'] = observed == expected and not any(diagnostics[key] for key in ('invalidRows', 'oversizedRows', 'unreadableFiles'))
    for account in accounts.values():
        account['missingObservations'] = max(0, observed-account['observations'])
        account['statusMissingObservations'] = max(0, account['observations']-sum(account['statusCounts'].values()))
        account['metrics'] = {key: value.report(observed) for key, value in account['metrics'].items()}
    for state in symbols.values():
        state['missingObservations'] = max(0, observed-state['observations'])
        state['metrics'] = {key: value.report(state['observations']) for key, value in state['metrics'].items()}
        for ready in state['ready'].values():
            ready['missingObservations'] = state['observations']-ready['known']
    try:
        from paper_decision_history import inspectDecisions
        decisions = json.loads(json.dumps(inspectDecisions(root, start, end), allow_nan=False))
        if type(decisions) is not dict:
            raise TypeError
    except Exception as error:
        decisions = {'status': 'unavailable', 'errorType': type(error).__name__}
    return {'schemaVersion': 1, 'source': 'historical_paper_monitor',
            'status': 'ok' if coverage['complete'] else 'partial' if observed else 'unavailable',
            'window': {'start': start, 'end': end, 'endExclusive': True}, 'coverage': coverage,
            'accounts': accounts, 'symbols': symbols, 'resources': {key: value.report(observed) for key, value in metrics.items()},
            'latencies': {'unit': 'ms', 'deduplication': 'symbol_latestOutputTimestamp',
                          'scope': 'latest_bars_visible_in_30_second_samples',
                          'windowClock': 'paperReceived_ns_when_available_else_sample_epoch',
                          'analysisGenerationKind': 'analyzer_running_average',
                          'timingSampleIntervalMinutes': 5,
                          'stages': {key: dict(value.report(), unmeasuredBars=max(0, diagnostics['measuredBars']-value.count))
                                     for key, value in latencies.items()}},
            'measurement': {key: value.report(observed) for key, value in measurement.items()},
            'fullMinuteDelayThresholdMs': 60000, 'staleBarCloseAgeSeconds': 120,
            'staleClassification': 'runtime_chronologicalStatus_else_bar_close_age_over_120_seconds',
            'cpuPercentScale': '100_percent_per_cpu_core',
            'delayIncidents': incidents.report(), 'armedIdleObservation': armedIdle.report(),
            'diagnostics': diagnostics, 'decisions': decisions}
