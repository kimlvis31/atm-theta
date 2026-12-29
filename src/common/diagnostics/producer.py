"""Process-local aggregation with bounded nonblocking collector delivery."""
from collections import deque
import math
import os
import queue
import re
import threading
import time
import uuid
from multiprocessing.util import Finalize


_producer = None
_NAME = re.compile(r'^[A-Za-z][A-Za-z0-9_.:-]{0,95}$')
_TRACE = re.compile(r'^[a-fA-F0-9]{16,64}$')
_TAGS = frozenset(('stage', 'component', 'result', 'reason', 'type', 'mode',
                   'interval', 'worker', 'queue', 'device', 'category', 'backend', 'code'))
_EVIDENCE_NUMBERS = frozenset(('currentPrice', 'closePrice', 'deviation', 'delay_ms', 'openTime',
                              'queued_after_start_ms', 'before', 'after', 'count', 'elapsed_ms', 'max_ms',
                              'observedAt', 'analysisTimestamp', 'attempt', 'nextOpenTime', 'fillRatio',
                              'firstAnalysisTimestamp', 'lastAnalysisTimestamp'))
_EVIDENCE_DETAILS = frozenset(('requestedQuantity', 'fillQuantity', 'cumulativeFilledQuantity', 'remainingQuantity'))
_EVIDENCE_ACCOUNT_NUMBERS = _EVIDENCE_NUMBERS | _EVIDENCE_DETAILS
_LIFECYCLE = frozenset(('order_detail', 'decision_detail', 'configuration_switch'))
_ROUTINE_SKIPS = frozenset(('expired_price', 'expired_time', 'account_stopped', 'position_stopped'))
_STATUS_KEYS = frozenset(('code', 'symbol', 'status', 'analyzer', 'lastReceived', 'received_ns',
                         'chronologicalStatus', 'latestOutputTimestamp', 'generalIndicatorCount',
                         'generalIndicatorsReady', 'missingGeneralIndicators', 'nnaReady', 'strategyInputsReady',
                         'strategyInputsStatus', 'nnaMissingKeys', 'generation_ms', 'dispatchToTradeManager_ms',
                         'worker', 'virtual', 'tradeStatus', 'positions', 'omittedSymbolCount', 'strategyType',
                         'teff_functionType', 'hasCurrentPrice', 'analysisQueueDepth', 'handlerQueueDepth',
                         'evaluation', 'timestamp', 'evaluatedAt', 'expired', 'requiredInputs'))
_STATUS_KEYS = _STATUS_KEYS | frozenset(('nnaInputStatus', 'nnaOutputStatus', 'symbolBatch', 'symbolBatches',
                                       'orderPending', 'orderUncertain', 'clearPending', 'handlerCount', 'barCloseToReceive_ms',
                                       'nnaStatus', 'key', 'inputStatus', 'outputStatus', 'modelStatus',
                                       'totalSymbolCount', 'unconfiguredSymbolCount', 'missingGeneralIndicatorCount',
                                       'nnaMissingCount', 'nnaStatusOmitted', 'strategyInputsOmitted',
                                       'tradable', 'currencyAnalysisReady', 'tradeConfigurationReady',
                                       'openOrderReady', 'marginModeMatches', 'leverageMatches',
                                       'analysisDetailBatch', 'analysisDetailBatches'))
_SYMBOL = re.compile(r'^[A-Z0-9]{2,20}(?:/[A-Z0-9]{2,12})?(?::[A-Z0-9]{2,12})?$')
_STATUS_TOKEN = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9_.:/+-]{0,95}$')


def _statusValue(value, context=None, depth=0):
    """Copy the declared public status schema with bounded nesting and scalars."""
    if depth > 6:
        return None
    if value is None or type(value) is bool:
        return value
    if type(value) in (int, float):
        return value if math.isfinite(value) and abs(value) <= 1e100 else None
    if type(value) is str:
        return value if _STATUS_TOKEN.fullmatch(value) else None
    if type(value) in (tuple, list):
        return [_statusValue(item, depth=depth+1) for item in value]
    if type(value) is dict:
        result = {}
        for key, item in value.items():
            if (context == 'positions' and isinstance(key, str) and _SYMBOL.fullmatch(key) or
                    context == 'strategyInputsReady' and isinstance(key, str) and _STATUS_TOKEN.fullmatch(key) or
                    context not in ('positions', 'strategyInputsReady') and key in _STATUS_KEYS):
                result[key] = _statusValue(item, context=key, depth=depth+1)
        return result
    return None


def _afterFork():
    # spawn starts with an empty module. A real fork must not retain the parent's
    # producer, thread, lock, feeder, or slot. This removes getpid() from hot calls.
    global _producer
    _producer = None


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child = _afterFork)


def _name(value):
    return value if isinstance(value, str) and _NAME.fullmatch(value) else None


def _tags(tags):
    # No arbitrary payloads, exception messages, account/order IDs, or keys.
    result = {key: value for key, value in tags.items() if key in _TAGS
            and ((isinstance(value, str) and _name(value) is not None)
                 or (type(value) in (int, float) and math.isfinite(value))
                 or type(value) is bool)}
    symbol = tags.get('symbol')
    if isinstance(symbol, str) and _SYMBOL.fullmatch(symbol):
        result['symbol'] = symbol
    return result


def _evidenceTags(tags, accountDetails=False):
    """Declare lifecycle metadata once for producer and collector privacy checks."""
    clean = _tags(tags)
    numbers = _EVIDENCE_ACCOUNT_NUMBERS if accountDetails else _EVIDENCE_NUMBERS
    clean.update((key, value) for key, value in tags.items() if key in numbers
                 and type(value) in (int, float) and math.isfinite(value) and abs(value) <= 1e100)
    for key in ('configurationTrace', 'analysisTrace', 'decisionTrace'):
        value = tags.get(key)
        if isinstance(value, str) and _TRACE.fullmatch(value):
            clean[key] = value
    if tags.get('traceSemantics') == 'last_observation':
        clean['traceSemantics'] = 'last_observation'
    tokens = ('strategyType', 'teff_functionType')
    if accountDetails:
        tokens += ('tradeConfigurationCode', 'currencyAnalysisCode')
    for key in tokens:
        value = tags.get(key)
        if _name(value) is not None:
            clean[key] = value
    return clean


def _eventKey(name, trace, tags):
    identity = tuple((key, tags[key]) for key in ('symbol', 'worker', 'component', 'stage', 'category', 'device', 'backend')
                     if key in tags)
    return name, trace, identity


class _Aggregate:
    def __init__(self, capacity):
        self.count = 0
        self.total = 0.0
        self.maximum = None
        self.minimum = None
        self.first = None
        self.last = None
        self.firstUtc = None
        self.maxUtc = None
        self.samples = []
        self.capacity = capacity

    def add(self, value, utc = None):
        self.count += 1
        self.total += value
        self.last = value
        if self.firstUtc is None:
            if utc is None:
                utc = time.time()
            self.first, self.firstUtc = value, utc
        if self.minimum is None or value < self.minimum:
            self.minimum = value
        if self.maximum is None or value > self.maximum:
            self.maximum = value
            if utc is None:
                utc = time.time()
            self.maxUtc = utc
        # Deterministic reservoir sampling, independent of global random state.
        if len(self.samples) < self.capacity:
            self.samples.append(value)
        else:
            index = ((self.count * 2654435761) & 0xffffffff) % self.count
            if index < self.capacity:
                self.samples[index] = value
        return utc

    def summary(self, elapsed):
        values = sorted(self.samples)
        def percentile(fraction):
            return values[max(0, math.ceil(len(values) * fraction) - 1)] if values else None
        return {'count': self.count, 'sum': self.total, 'avg': self.total / self.count,
                'min': self.minimum, 'first': self.first, 'last': self.last,
                'firstUtc': self.firstUtc, 'maxUtc': self.maxUtc,
                'lastTimePrecision': 'summary_window_end',
                'p95': percentile(.95), 'p99': percentile(.99), 'max': self.maximum,
                'throughput_s': self.count / max(elapsed, .000001),
                'sampleCount': len(values), 'percentilesApproximate': self.count > len(values)}


class _Producer:
    def __init__(self, channel, name):
        self.channel = channel
        self.name = _name(name) or 'WORKER'
        self.pid = os.getpid()
        self.instance = uuid.uuid4().hex[:12]
        slotLock = channel.slots.get_lock()
        if not slotLock.acquire(timeout = .1):
            raise RuntimeError('diagnostics producer registration lock unavailable')
        try:
            available = [index for index in range(len(channel.received))
                         if not channel.inUse[index] and not channel.unsaved[index]]
            if not available:
                raise RuntimeError('diagnostics producer capacity exceeded')
            self.slot = available[0]
            channel.inUse[self.slot] = 1
            channel.received[self.slot] = channel.saved[self.slot] = 0
            channel.slots.value += 1
        finally:
            slotLock.release()
        self.sequence = 0
        self.closed = False
        self.settings = channel.settings
        self.cacheCapacity = 3072 if self.name == 'TRADEMANAGER' else 1024
        self.lock = threading.Lock()
        self.flushLock = threading.Lock()
        self.deferred = None
        self.stop = threading.Event()
        self.wake = threading.Event()
        # Permits count observations, including batch members, rather than calls.
        self.backlogCapacity = min(4096, self.cacheCapacity * 2)
        self.backlogSlots = threading.BoundedSemaphore(self.backlogCapacity)
        self.backlog = queue.SimpleQueue()
        self.recordUtc = None
        self.recordMonotonic = None
        self.series = {}
        self.fast = {}
        self.batches = {}
        self.batchNames = set()
        self.last = None
        self.names = {}
        self.traces = {}
        self.recent = deque(maxlen = self.settings['recentEvents'] if self.settings['detailedRecords'] else 0)
        self.events = {}
        self.eventNames = {}
        self.eventTagLast = None
        self.eventKeyLast = None
        self.evidenceRows = {}
        self.skipRows = {}
        self.lifecycleRows = {}
        self.decisionRows = {}
        self.statusRows = []
        self.dropped = 0
        self.totalDropped = 0
        self.dropReasons = {'series_capacity': 0, 'lock_contention': 0, 'transport': 0, 'evidence_capacity': 0,
                            'status_capacity': 0, 'lifecycle_capacity': 0, 'decision_capacity': 0}
        self.totalDropReasons = dict(self.dropReasons)
        self.since = time.monotonic()
        self.utcSince = time.time()
        self._send({'kind': 'register'})
        self.thread = threading.Thread(target = self._run, name = 'DiagnosticsProducer', daemon = True)
        self.thread.start()
        # Runs before multiprocessing Queue's normal feeder join finalizer.
        self.finalizer = Finalize(self, self.close, exitpriority = 20)

    def _envelope(self, packet):
        self.sequence += 1
        observed = (packet.get('observedUtc') if packet.get('kind') == 'status' else
                    packet.get('lastUtc') if packet.get('kind') == 'evidence' else None)
        if observed is None:
            observed = self.recordUtc
        packet.update({'pid': self.pid, 'process': self.name, 'instance': self.instance,
                       'utc': observed if observed is not None else time.time(),
                       'slot': self.slot, 'sequence': self.sequence})
        return packet

    def _send(self, packet):
        self._envelope(packet)
        # Events raised during a flush follow its already-reserved sequence.
        # Their bounded local buffer prevents recovery from overtaking the
        # detached window's repeated-incident evidence.
        if self.deferred is not None:
            if len(self.deferred) < self.settings['queueSize']:
                self.deferred.append(packet)
                return True
        elif self._deliver(packet):
            return True
        missing = self._packetLoss(packet)
        self.dropped += missing
        self.totalDropped += missing
        self._dropReason('transport', missing)
        return False

    @staticmethod
    def _packetLoss(packet):
        if packet.get('kind') == 'evidence_batch':
            return sum(row.get('repeatCount', 1) for row in packet.get('records', []))
        if packet.get('kind') == 'evidence':
            return packet.get('repeatCount', 1)
        return 1

    def _dropReason(self, reason, count):
        self.dropReasons[reason] += count
        self.totalDropReasons[reason] += count

    def _deliver(self, packet):
        try:
            if packet.get('final'):
                self.channel.queue.put(packet, timeout = min(.5, self.settings['shutdownTimeout_s']))
            else:
                self.channel.queue.put_nowait(packet)
            return True
        except (queue.Full, OSError, ValueError, EOFError):
            return False

    def _defer(self, kind, args, count, reason):
        if not count:
            return
        reserved = 0
        for _ in range(count):
            if not self.backlogSlots.acquire(False):
                for _ in range(reserved):
                    self.backlogSlots.release()
                self.dropped += count
                self.totalDropped += count
                self._dropReason(reason, count)
                return
            reserved += 1
        # Copy caller-owned containers only on this uncommon path. SimpleQueue
        # put never waits for capacity; the separate permits bound its contents.
        if kind == 'observe_many':
            valid = [(name, value) for name, value in zip(args[0], args[1])
                     if type(value) in (int, float) and math.isfinite(value) and abs(value) <= 1e100]
            args = (tuple(name for name, _ in valid), tuple(value for _, value in valid), args[2], _tags(args[3]))
        elif kind in ('observe', 'event'):
            args = (*args[:-1], _tags(args[-1]))
        elif kind == 'evidence':
            args = (*args[:-1], dict(args[-1]))
        self.backlog.put((kind, args, count, time.time(), time.monotonic()))
        self.wake.set()

    def _drainBacklog(self):
        # Snapshot the number of calls so concurrent producers cannot extend
        # this critical section indefinitely. New arrivals wake the next flush.
        for _ in range(self.backlog.qsize()):
            kind, args, count, utc, monotonic = self.backlog.get_nowait()
            self.recordUtc, self.recordMonotonic = utc, monotonic
            try:
                getattr(self, kind)(*args, _locked = True)
            finally:
                self.recordUtc = self.recordMonotonic = None
                for _ in range(count):
                    self.backlogSlots.release()

    def observe(self, name, value, trace, tags, _locked = False):
        if not _locked and (not self.backlog.empty() or not self.lock.acquire(False)):
            self._defer('observe', (name, value, trace, tags), 1, 'lock_contention')
            return
        try:
            last = self.last
            if last is not None and name == last[0] and tags == last[1]:
                aggregate, clean = last[2], last[1]
                aggregate.add(value, self.recordUtc)
                if self.recent.maxlen:
                    self.recent.append((name, value, trace, clean, self.utcSince))
                return
            try:
                raw = (name, tuple(tags.items())) if tags else name
                cached = self.fast.get(raw)
            except TypeError:
                raw, cached = None, None
            if cached is None:
                clean = _tags(tags)
                key = (name, tuple(sorted(clean.items())))
                aggregate = self.series.get(key)
                if aggregate is None:
                    aggregate = self.series[key] = _Aggregate(self.settings['samplesPerSeries'])
                if raw is not None and len(self.fast) < self.cacheCapacity * 2 and clean == tags:
                    self.fast[raw] = (aggregate, clean)
                tags = clean
            else:
                aggregate, tags = cached
            self.last = (name, tags, aggregate)
            aggregate.add(value, self.recordUtc)
            if self.recent.maxlen:
                self.recent.append((name, value, trace, tags, self.utcSince))
        finally:
            if not _locked:
                self.lock.release()

    def observe_many(self, names, values, trace, tags, _locked = False):
        if not _locked and (not self.backlog.empty() or not self.lock.acquire(False)):
            count = sum(type(value) in (int, float) and math.isfinite(value) and abs(value) <= 1e100
                        for value in values)
            self._defer('observe_many', (names, values, trace, tags), count, 'lock_contention')
            return
        try:
            try:
                raw = (names, tuple(tags.items())) if tags else names
                cached = self.batches.get(raw)
            except TypeError:
                raw, cached = None, None
            if cached is None:
                clean = _tags(tags)
                identity = tuple(sorted(clean.items()))
                aggregates = []
                for name in names:
                    key = (name, identity)
                    aggregate = self.series.get(key)
                    if aggregate is None:
                        aggregate = self.series[key] = _Aggregate(self.settings['samplesPerSeries'])
                    aggregates.append(aggregate)
                if (raw is not None and clean == tags and len(self.batches) < self.cacheCapacity
                        and all(aggregate is not None for aggregate in aggregates)):
                    self.batches[raw] = (aggregates, clean)
                tags = clean
            else:
                aggregates, tags = cached
            recent = self.recent
            keepRecent, window = bool(recent.maxlen), self.utcSince
            utc = self.recordUtc
            for name, value, aggregate in zip(names, values, aggregates):
                if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e100:
                    continue
                # Members share this observation call's time; read the clock
                # lazily only when a first value or a new maximum needs it.
                utc = aggregate.add(value, utc)
                if keepRecent:
                    recent.append((name, value, trace, tags, window))
        finally:
            if not _locked:
                self.lock.release()

    def event(self, kind, name, trace, tags, _locked = False):
        if not _locked and (not self.backlog.empty() or not self.lock.acquire(False)):
            self._defer('event', (kind, name, trace, tags), 1, 'lock_contention')
            return
        try:
            # Account owns first-failure suppression and authoritative recovery
            # per OCR/stage. Retaining those same traces here would consume the
            # general incident state and duplicate account-owned recovery.
            if name == 'order_request_failed' and trace is not None:
                repeatCount = 1 if kind == 'incident' else 0
            else:
                previous = self.eventKeyLast
                if previous is not None and name == previous[0] and trace == previous[1] and tags == previous[2]:
                    key = previous[3]
                else:
                    key = _eventKey(name, trace, tags)
                    self.eventKeyLast = (name, trace, tags, key)
                repeated = self.events.get(key)
                repeatCount = 1
                if kind == 'incident':
                    if repeated is not None:
                        repeated[1] += 1
                        return
                    else:
                        self.events[key] = [self.recordMonotonic if self.recordMonotonic is not None else time.monotonic(), 0]
                        self.eventNames[name] = self.eventNames.get(name, 0) + 1
                else:
                    if repeated is None:
                        return
                    repeatCount = repeated[1]
                    self.events.pop(key, None)
                    self.eventNames[name] -= 1
                    if not self.eventNames[name]:
                        self.eventNames.pop(name, None)
            self._send({'kind': kind, 'name': name, 'trace': trace, 'tags': tags,
                        'eventId': uuid.uuid4().hex,
                        'monotonic': self.recordMonotonic if self.recordMonotonic is not None else time.monotonic(),
                        'repeatCount': repeatCount,
                        'recentTimePrecision': 'ordered_within_summary_window',
                        'recent': [dict(zip(('name', 'value', 'trace', 'tags', 'windowStart'), item)) for item in self.recent]
                        if kind == 'incident' and self.settings['detailedRecords'] else []})
        finally:
            if not _locked:
                self.lock.release()

    def evidence(self, name, trace, tags, _locked = False):
        if not _locked and (not self.backlog.empty() or not self.lock.acquire(False)):
            self._defer('evidence', (name, trace, tags), 1, 'lock_contention')
            return
        try:
            key = (name, tuple((key, tags[key]) for key in ('worker', 'symbol', 'reason', 'stage') if key in tags))
            expiredHistory = (name == 'decision_detail' and tags.get('stage') == 'evaluation'
                              and tags.get('reason') == 'expired_analysis'
                              and all(tags.get(field) is not None for field in
                                      ('worker', 'symbol', 'configurationTrace', 'analysisTrace'))
                              and type(tags.get('count')) is int and tags['count'] >= 0
                              and type(tags.get('analysisTimestamp')) in (int, float)
                              and math.isfinite(tags['analysisTimestamp'])
                              and type(tags.get('observedAt')) in (int, float)
                              and math.isfinite(tags['observedAt'])
                              and tags['observedAt']-tags['analysisTimestamp'] >= 120)
            if expiredHistory:
                # Only past, expired evaluations share a row. Live decisions,
                # orders and errors retain their existing per-trace identity.
                identity = tuple(sorted((field, value) for field, value in tags.items() if field not in
                                        ('observedAt', 'analysisTimestamp', 'decisionTrace',
                                         'firstAnalysisTimestamp', 'lastAnalysisTimestamp', 'traceSemantics')))
                key = (name, 'expired_history', identity)
                tags = dict(tags, firstAnalysisTimestamp=tags['analysisTimestamp'],
                            lastAnalysisTimestamp=tags['analysisTimestamp'], traceSemantics='last_observation')
            elif name in _LIFECYCLE:
                key += (trace, tags.get('attempt'), tags.get('cumulativeFilledQuantity'), tags.get('fillRatio'))
            routineSkip = name == 'decision_skipped' and tags.get('reason') in _ROUTINE_SKIPS
            rows = (self.decisionRows if name == 'decision_detail' else
                    self.lifecycleRows if name in _LIFECYCLE else self.skipRows if routineSkip else self.evidenceRows)
            previous = rows.get(key)
            if previous is not None:
                previous['repeatCount'] += 1
                if expiredHistory:
                    tags['firstAnalysisTimestamp'] = previous['tags']['firstAnalysisTimestamp']
                previous['tags'], previous['trace'] = tags, trace
                previous['lastUtc'] = self.recordUtc if self.recordUtc is not None else time.time()
                return
            capacity = 2048 if name == 'decision_detail' else 1024 if name in _LIFECYCLE or routineSkip else 256
            if len(rows) >= capacity:
                self._sendEvidenceRows(rows, name in _LIFECYCLE)
                rows.clear()
            now = self.recordUtc if self.recordUtc is not None else time.time()
            rows[key] = {'kind': 'evidence', 'name': name, 'trace': trace, 'tags': tags,
                                      'repeatCount': int(name in _LIFECYCLE), 'firstUtc': now, 'lastUtc': now}
            if name not in _LIFECYCLE:
                self._send(dict(rows[key], repeatCount=1))
        finally:
            if not _locked:
                self.lock.release()

    def _sendEvidenceRows(self, rows, batched):
        # Called under the observation lock. Existing transport/deferred queue
        # limits still apply; capacity rotates the aggregation window, not data.
        if batched:
            records = [self._envelope(dict(packet)) for packet in rows.values()]
            for index in range(0, len(records), 64):
                self._send({'kind': 'evidence_batch', 'records': records[index:index+64]})
        else:
            for packet in rows.values():
                if packet['repeatCount']:
                    self._send(dict(packet))

    def status(self, name, rows, metadata, _locked = False):
        if not _locked and (not self.backlog.empty() or not self.lock.acquire(False)):
            self._defer('status', (name, rows, metadata), 1, 'lock_contention')
            return
        try:
            if len(self.statusRows) >= 256:
                for packet in self.statusRows:
                    self._send(packet)
                self.statusRows.clear()
            self.statusRows.append({'kind': 'status', 'name': name, 'rows': rows, **metadata})
        finally:
            if not _locked:
                self.lock.release()

    def flush(self, final = False):
        # Serialize periodic and final flushes without holding the observation
        # lock during quantiles, UUID construction, or queue delivery.
        acquired = (self.flushLock.acquire(timeout = self.settings['shutdownTimeout_s']) if final
                    else self.flushLock.acquire(False))
        if not acquired:
            return None
        try:
            if self.closed and not final:
                return None
            newSeries, newFast, newBatches, newDeferred = {}, {}, {}, []
            with self.lock:
                self._drainBacklog()
                now, utc = time.monotonic(), time.time()
                series, oldCaches = self.series, (self.fast, self.batches, self.last)
                self.series, self.fast, self.batches, self.last = newSeries, newFast, newBatches, None
                since, utcSince = self.since, self.utcSince
                self.since, self.utcSince = now, utc
                dropped, self.dropped = self.dropped, 0
                totalDropped = self.totalDropped
                dropReasons, self.dropReasons = self.dropReasons, dict.fromkeys(self.dropReasons, 0)
                totalDropReasons = dict(self.totalDropReasons)
                recent = list(self.recent) if self.settings['detailedRecords'] and series else []
                repeats = []
                for key, pending in self.events.items():
                    if pending[1]:
                        repeats.append((key, pending[1]))
                        pending[1] = 0
                self.deferred = newDeferred
                pendingRecords = [self._envelope(packet) for rows in (self.evidenceRows, self.skipRows)
                                  for packet in rows.values() if packet['repeatCount']]
                # Orders have reserved capacity and are transported before routine decisions.
                for rows in (self.lifecycleRows, self.decisionRows):
                    records = [self._envelope(dict(packet)) for packet in rows.values()]
                    pendingRecords.extend(self._envelope({'kind': 'evidence_batch', 'records': records[index:index+64]})
                                          for index in range(0, len(records), 64))
                self.evidenceRows = {}
                self.skipRows = {}
                self.lifecycleRows = {}
                self.decisionRows = {}
                pendingRecords.extend(self._envelope(packet) for packet in self.statusRows)
                self.statusRows = []
                self.sequence += 1
                sequence = self.sequence
            # Keep references to old caches until after the lock is released:
            # destroying hundreds of cache entries is also observation work.
            del oldCaches
            elapsed = max(0, now - since)
            loss = totalLoss = 0
            delivered = False
            recordsDelivered = True
            try:
                metrics = [{'name': key[0], 'tags': dict(key[1]), **value.summary(elapsed)}
                           for key, value in series.items() if value.count]
                events = [{'name': key[0], 'trace': key[1], 'tags': dict(key[2]),
                           'repeatCount': count, 'monotonic': now,
                           'eventId': uuid.uuid4().hex, 'recent': []} for key, count in repeats]
                packet = {'kind': 'summary', 'start': utcSince, 'elapsed_s': elapsed,
                          'throughputBasis': 'observation_count_per_producer_window_second',
                          'metrics': metrics, 'dropped': dropped, 'totalDropped': totalDropped,
                          'dropReasons': dropReasons, 'totalDropReasons': totalDropReasons,
                          'events': events, 'final': final, 'pid': self.pid, 'process': self.name,
                          'recent': [dict(zip(('name', 'value', 'trace', 'tags', 'windowStart'), item)) for item in recent],
                          'recentTimePrecision': 'ordered_within_summary_window',
                          'instance': self.instance, 'utc': utc, 'slot': self.slot, 'sequence': sequence}
                for record in pendingRecords:
                    if not self._deliver(record):
                        recordsDelivered = False
                        missing = self._packetLoss(record)
                        loss += missing
                        totalLoss += missing
                delivered = self._deliver(packet)
            except Exception:
                # The detached observations cannot be silently lost if summary
                # construction or transport fails unexpectedly.
                delivered = False
            if not delivered:
                totalLoss += 1 + sum(value.count for value in series.values()) + sum(count for _, count in repeats)
                loss = dropped + totalLoss
            # Any event accepted while the detached summary was being built is
            # delivered afterwards. Move batches under the short lock and send
            # each batch outside it; new observations use the new series buffer.
            restoreReasons = dropReasons if not delivered else {}
            while True:
                with self.lock:
                    for reason, count in restoreReasons.items():
                        self.dropReasons[reason] += count
                    restoreReasons = {}
                    self.dropped += loss
                    self.totalDropped += totalLoss
                    if totalLoss:
                        self._dropReason('transport', totalLoss)
                    loss = totalLoss = 0
                    pending = self.deferred
                    if not pending:
                        self.deferred = None
                        break
                    self.deferred = []
                for packet in pending:
                    try:
                        sent = self._deliver(packet)
                    except Exception:
                        sent = False
                    if not sent:
                        missing = self._packetLoss(packet)
                        loss += missing
                        totalLoss += missing
                del pending
            return sequence if delivered and recordsDelivered else None
        finally:
            self.flushLock.release()

    def _run(self):
        deadline = time.monotonic() + self.settings['summaryInterval_s']
        while not self.stop.is_set():
            self.wake.wait(max(0, deadline - time.monotonic()))
            self.wake.clear()
            if self.stop.is_set():
                break
            try:
                if time.monotonic() >= deadline:
                    self.flush()
                    deadline = time.monotonic() + self.settings['summaryInterval_s']
                else:
                    with self.lock:
                        self._drainBacklog()
            except Exception:
                self.dropped += 1
                self.totalDropped += 1

    def close(self):
        if self.closed:
            return not self.channel.unsaved[self.slot]
        self.closed = True
        self.stop.set()
        self.wake.set()
        self.thread.join(timeout = .2)
        try:
            sequence = self.flush(final = True)
        except Exception:
            return self._failedClose(5)
        reason = 1 if sequence is None else 4
        deadline = time.monotonic() + self.settings['shutdownTimeout_s']
        while sequence is not None and time.monotonic() < deadline:
            # Read the publication marker first, then its saved outcome. Reading
            # saved first can observe an old value immediately before the writer
            # publishes both updates and falsely report a missing storage ACK.
            received = self.channel.received[self.slot]
            saved = self.channel.saved[self.slot]
            if received >= sequence and saved >= sequence:
                self.channel.inUse[self.slot] = 0
                if hasattr(self, 'finalizer'):
                    self.finalizer.cancel()
                return True
            if self.channel.state.value < 0 or received >= sequence:
                reason = 2 if self.channel.state.value < 0 else 3
                break
            time.sleep(.01)
        return self._failedClose(reason)

    def _failedClose(self, reason):
        self.stop.set()
        self.channel.unsaved[self.slot] = 1
        codes = getattr(self.channel, 'finalFailures', None)
        if codes is not None:
            codes[self.slot] = reason
        # Abnormal only: collector is dead, failed, full, or did not confirm disk flush.
        try:
            self.channel.queue.cancel_join_thread()
        except (OSError, ValueError):
            pass
        if hasattr(self, 'finalizer'):
            self.finalizer.cancel()
        return False


def enabled():
    producer = _producer
    return bool(producer is not None and not producer.closed
                and producer.channel.state.value == 1)


def attach(channel, name):
    global _producer
    detach()
    if channel is None or not channel.settings.get('enabled', True):
        return
    try:
        _producer = _Producer(channel, name)
    except Exception:
        failureLock = channel.attachFailures.get_lock()
        if failureLock.acquire(timeout = .1):
            try:
                channel.attachFailures.value += 1
            finally:
                failureLock.release()
        _producer = None


def detach():
    global _producer
    producer, _producer = _producer, None
    if producer is not None and producer.pid == os.getpid():
        try:
            return producer.close()
        except Exception:
            producer._failedClose(5)
            return False
    return True


def channel():
    return _producer.channel if _producer is not None and not _producer.closed else None


def option(name, default = False):
    current = channel()
    return bool(current.settings.get(name, default)) if current is not None else bool(default)


def observe(name, value = 1, *, trace = None, **tags):
    current = _producer
    if current is None or current.closed or current.channel.state.value != 1:
        return
    try:
        if name not in current.names:
            if _name(name) is None:
                return
            if len(current.names) < 2048:
                current.names[name] = True
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e100:
            return
        if trace is not None and trace not in current.traces:
            if not isinstance(trace, str) or not _TRACE.fullmatch(trace):
                trace = None
            elif len(current.traces) < 256:
                current.traces[trace] = True
        current.observe(name, value, trace, tags)
    except Exception:
        pass


def _event(kind, name, trace, tags):
    current = _producer
    if current is None or current.closed or current.channel.state.value != 1:
        return
    try:
        if (kind == 'recovery' and name not in current.eventNames and current.backlog.empty()
                and not current.lock.locked() and
                not (name == 'order_request_failed' and trace is not None)):
            return
        if name not in current.names:
            if _name(name) is None:
                return
            if len(current.names) < 2048:
                current.names[name] = True
        clean = current.eventTagLast
        if clean is None or clean != tags:
            clean = _tags(tags)
            if clean == tags:
                current.eventTagLast = clean
        if trace is not None and trace not in current.traces:
            if not isinstance(trace, str) or not _TRACE.fullmatch(trace):
                trace = None
            elif len(current.traces) < 256:
                current.traces[trace] = True
        current.event(kind, name, trace, clean)
    except Exception:
        pass


def incident(name, *, trace = None, **tags):
    _event('incident', name, trace, tags)


def recover(name, *, trace = None, **tags):
    _event('recovery', name, trace, tags)


def evidence(name, *, trace = None, **tags):
    """Retain anomaly and lifecycle evidence with bounded transport packets."""
    current = _producer
    if current is None or current.closed or current.channel.state.value != 1:
        return
    try:
        if not isinstance(name, str):
            return
        if name not in current.names:
            if _name(name) is None:
                return
            if len(current.names) < 2048:
                current.names[name] = True
        clean = _evidenceTags(tags, current.settings.get('accountDetails', False))
        if trace is not None and not isinstance(trace, str):
            trace = None
        elif trace is not None and trace not in current.traces:
            if not _TRACE.fullmatch(trace):
                trace = None
            elif len(current.traces) < 256:
                current.traces[trace] = True
        current.evidence(name, trace, clean)
    except Exception:
        pass


def status(name, rows, *, snapshot=None, batch=0, batches=1, totalRows=None, observedUtc=None):
    """Publish a bounded allowlisted snapshot batch without arbitrary payloads."""
    current = _producer
    if current is None or current.closed or current.channel.state.value != 1:
        return
    try:
        if _name(name) is None or type(rows) not in (tuple, list):
            return
        if (type(batch) is not int or type(batches) is not int or not 0 <= batch < batches or
                totalRows is not None and (type(totalRows) is not int or totalRows < 0)):
            return
        if snapshot is not None and (not isinstance(snapshot, str) or not _TRACE.fullmatch(snapshot)):
            return
        if type(observedUtc) not in (int, float) or not math.isfinite(observedUtc):
            observedUtc = time.time()
        metadata = {'observedUtc': observedUtc, 'snapshot': snapshot, 'batch': batch, 'batches': batches,
                    'totalRows': len(rows) if totalRows is None else totalRows,
                    'omittedRows': max(0, len(rows)-50)}
        current.status(name, [_statusValue(row) for row in rows[:50] if type(row) is dict], metadata)
    except Exception:
        pass


def observe_many(names, values, *, trace = None, **tags):
    """Observe 1..64 metrics with shared context and one nonblocking lock.

    Fixed tuples of metric names avoid repeated validation. Each valid value has
    exactly the same count, sum, sample, and breadcrumb meaning as ``observe``.
    This batches instrumentation work, never the application's business work.
    """
    current = _producer
    if current is None or current.closed or current.channel.state.value != 1:
        return
    try:
        if type(names) not in (tuple, list) or type(values) not in (tuple, list):
            return
        if not 0 < len(names) <= 64 or len(names) != len(values):
            return
        if type(names) is list:
            names = tuple(names)
        if names not in current.batchNames:
            if any(_name(name) is None for name in names):
                return
            if len(current.batchNames) < 512:
                current.batchNames.add(names)
        if trace is not None and trace not in current.traces:
            if not isinstance(trace, str) or not _TRACE.fullmatch(trace):
                trace = None
            elif len(current.traces) < 256:
                current.traces[trace] = True
        current.observe_many(names, values, trace, tags)
    except Exception:
        pass
