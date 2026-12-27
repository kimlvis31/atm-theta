"""Listen-only USD-M account observation; never a trading data source.

Only listenKey REST is issued here. Baselines come from existing REST reads.
Every gap requires a fresh REST request begun after that gap. No clock changes.
"""
from collections import deque
from copy import deepcopy
import json
import logging
import math
import threading
import time

import requests
from common import diagnostics as diagnostics

from live.core.trading.accounts.account_shadow import AccountShadow
from live.core.exchange.measurement_fills import MeasurementFills
from live.core.exchange.wallet_reflection import WalletReflection


_SAFE_FIELDS = ('walletBalance', 'crossWalletBalance', 'quantity', 'entryPrice',
                'isolatedWalletBalance', 'isolated', 'leverage',
                'positionInitialMargin', 'openOrderInitialMargin',
                'unrealizedPNL', 'availableBalance', 'marginBalance', 'asset', 'position')
_SAFE_REASONS = ('event-in-flight', 'not-observable', 'missing-stream-state',
                 'value-mismatch', 'missing-baseline-row', 'missing-account-update')
_SAFE_REASON_KEYS = frozenset(field+':'+reason for field in _SAFE_FIELDS
                              for reason in _SAFE_REASONS) | frozenset(
                                  ('state:initial-seed', 'state:stream-invalidated'))
_SAFE_COVERAGE_KEYS = frozenset(group+'.'+field for group in ('asset', 'position')
                                for field in _SAFE_FIELDS)


def _observe(name, value = 1, **tags):
    try:
        if diagnostics.enabled():
            diagnostics.observe(name, value, **tags)
    except Exception:
        pass


def _incident(name, recovered = False, **tags):
    try:
        if diagnostics.enabled():
            (diagnostics.recover if recovered else diagnostics.incident)(name, **tags)
    except Exception:
        pass


class AccountShadowStream:
    KEEPALIVE_SECONDS = 30 * 60
    ROTATE_SECONDS = 23 * 60 * 60
    SUMMARY_SECONDS = 30
    REST_URL = 'https://fapi.binance.com/fapi/v1/listenKey'
    WS_URL = 'wss://fstream.binance.com/private/ws/'
    _COUNTERS = ('connections', 'gaps', 'retries', 'errors', 'freshBaselines',
                 'events', 'accountEvents', 'orderEvents', 'configEvents',
                 'comparisons', 'compared', 'mismatches', 'missing',
                 'notVerified', 'inFlight', 'restSuccesses', 'restFailures',
                 'keySuccesses', 'keyFailures', 'budgetDenied',
                 'snapshotsSuperseded', 'snapshotsRejected', 'loggerErrors',
                 'baselineRequests', 'rotations', 'eventToRestSuperseded')
    _COMPARISON_FIELDS = ('seeded', 'compared', 'mismatches', 'missing',
                          'notVerified', 'inFlight', 'skipped', 'events', 'orders',
                          'fills', 'duplicates', 'stale', 'malformed')

    def __init__(self, apiKey, *, queueSize=128, connect=None, session=None,
                 shadow=None, clock=time.monotonic, wallClock=time.time,
                 accountID='account-unknown', logger=None, restRequest=None):
        if queueSize < 1:
            raise ValueError('queueSize must be positive')
        self._apiKey = apiKey
        self._capacity = queueSize
        self._connect = connect
        self._session = session
        self._restRequest = restRequest
        self._shadow = shadow if shadow is not None else AccountShadow()
        self._clock = clock
        self._wallClock = wallClock
        self._accountID = accountID if (isinstance(accountID, str) and
            accountID.startswith('account-') and accountID[8:].isdigit()) else 'account-unknown'
        self._log = logger
        self._lock = threading.Lock()
        self._measurementFills = MeasurementFills()
        self._walletReflection = WalletReflection()
        self._walletReflectionLogged = None
        self._stop = threading.Event()
        self._budget = threading.Event()
        self._budgetPending = False
        self._queue = deque()
        self._snapshot = None
        self._generation = 0
        self._appliedGeneration = -1
        self._gap_ms = 0
        self._gapReason = 'startup'
        self._report = {'status': 'disabled'}
        self._thread = None
        self._socket = None
        self._connected = False
        self._awaitingBaseline = True
        self._deferUntil = 0
        self._total = dict.fromkeys(self._COUNTERS, 0)
        self._previous = self._total.copy()
        self._timings = {name: dict(samples=0, total_ms=0.0, max_ms=0.0)
                         for name in ('rest', 'eventLatency', 'comparison', 'key', 'eventToRest')}
        self._lastEvent = None
        self._lastComparison = None
        self._lastRelevantEvent = None
        self._pendingAccountEvent = None
        self._lastSummary = self._clock()
        self._lastLoggedStatus = None
        # A websocket URL contains the key. Disable all library logging.
        self._logger = logging.Logger('account_shadow_transport', logging.CRITICAL + 1)

    def start(self):
        if self._thread is not None:
            return
        self._setStatus('starting')
        self._thread = threading.Thread(target=self._run, name='AccountShadow', daemon=True)
        try:
            self._thread.start()
        except Exception:
            self._thread = None
            self._apiKey = None
            self._setStatus('worker_failed')
            raise

    def stop(self, timeout=2):
        self._stop.set()
        self._budget.set()
        with self._lock:
            socket = self._socket
            self._budgetPending = False
            self._connected = False
            self._queue.clear()
            self._snapshot = None
        if socket is not None:
            try:
                socket.close()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            try:
                thread.join(timeout)
            except Exception:
                pass
        self._apiKey = None
        self._setStatus('stopping' if thread is not None and thread.is_alive() else 'stopped')

    def grantBudget(self, reserve):
        """Manager reserves one existing extra REQUEST_WEIGHT, without I/O."""
        with self._lock:
            if self._stop.is_set() or not self._budgetPending:
                return
            if reserve():
                self._budgetPending = False
                self._budget.set()
            else:
                self._total['budgetDenied'] += 1

    def submitSnapshot(self, accountData, requestStart_ms, received_ms, *, owned=False):
        # The manager hands off a fresh REST response never mutated locally.
        # IPC serializes its own copy. Keep that handoff O(1); other callers
        # retain defensive row copying. Parsing stays on this worker.
        assets, positions = accountData.get('assets', []), accountData.get('positions', [])
        if not owned:
            assets, positions = ([dict(row) for row in assets], [dict(row) for row in positions])
        with self._lock:
            self._total['restSuccesses'] += 1
            try:
                self._walletReflection.rest(assets, requestStart_ms, received_ms)
            except Exception:
                self._walletReflection.gap()
            self._timingLocked('rest', received_ms-requestStart_ms)
            if self._stop.is_set():
                return
            if self._snapshot is not None:
                self._total['snapshotsSuperseded'] += 1
            # Observational receive -> next REST completion, not proof of row
            # equality. This uses local receipt clocks and never adjusts time.
            if self._pendingAccountEvent is not None:
                _, eventWall = self._pendingAccountEvent
                if requestStart_ms > eventWall:
                    # received_ms was captured immediately after REST, before
                    # IPC serialization and this handoff. Do not include IPC
                    # overhead in the observation interval.
                    self._timingLocked('eventToRest', received_ms-eventWall)
                    self._pendingAccountEvent = None
            self._snapshot = (self._generation, 'snapshot',
                              (assets, positions, requestStart_ms, received_ms))

    def recordRESTFailure(self, requestStart_ms, received_ms):
        with self._lock:
            self._total['restFailures'] += 1
            self._timingLocked('rest', received_ms-requestStart_ms)

    def _timingLocked(self, name, duration):
        if not isinstance(duration, (int, float)) or not math.isfinite(duration):
            return
        timing = self._timings[name]
        timing['samples'] += 1
        timing['total_ms'] += max(0, duration)
        timing['max_ms'] = max(timing['max_ms'], max(0, duration))

    def diagnostics(self):
        now = self._clock()
        with self._lock:
            result = deepcopy(self._report)
            result.update(accountID=self._accountID, connected=self._connected,
                awaitingFreshBaseline=self._awaitingBaseline, total=self._total.copy(),
                interval={key: value-self._previous[key] for key, value in self._total.items()},
                intervalSeconds=max(0, now-self._lastSummary),
                timings={name: dict(samples=value['samples'],
                    mean_ms=(value['total_ms']/value['samples'] if value['samples'] else None),
                    max_ms=value['max_ms']) for name, value in self._timings.items()},
                lastEventAge_s=None if self._lastEvent is None else max(0, now-self._lastEvent),
                lastComparisonAge_s=None if self._lastComparison is None else max(0, now-self._lastComparison))
            return result

    def registerMeasurementOrder(self, clientOrderId, *, strategyID, symbol, sent_ms=None, action=None):
        with self._lock:
            return self._measurementFills.register(clientOrderId, strategyID=strategyID,
                                                   symbol=symbol, sent_ms=sent_ms, action=action)

    def recordMeasurementResponse(self, clientOrderId, received_ms, *, observed=True, outcome=None):
        with self._lock:
            self._measurementFills.response(clientOrderId, received_ms, observed=observed, outcome=outcome)

    def measurementCheckpoint(self):
        """Independent anonymized checkpoint; no account or order identifiers."""
        with self._lock:
            return self._measurementFills.checkpoint()

    def budgetDeferred(self):
        return self._clock() < self._deferUntil

    def _setStatus(self, status):
        with self._lock:
            if self._report.get('status') != status:
                self._report = {'status': status}

    def _emit(self, summary=False):
        try:
            self._emitReport(summary)
        except Exception:
            # Diagnostics are observational too; never emit an exception's
            # text through a worker traceback or disrupt the transport.
            with self._lock:
                self._total['loggerErrors'] += 1

    def _emitReport(self, summary=False):
        now = self._clock()
        with self._lock:
            walletReport = self._walletReflection.checkpoint()
            walletSignature = dict(walletReport, counts={key: value for key, value in
                walletReport['counts'].items() if key != 'unverifiedSnapshots'})
            walletChanged = ((self._walletReflection.lastStamp is not None or
                self._walletReflectionLogged is not None) and
                walletSignature != self._walletReflectionLogged)
            status = (self._report.get('status'), self._report.get('reason'),
                      self._report.get('errorCode'), self._report.get('comparison', {}).get('status'))
            changed = status != self._lastLoggedStatus
            due = now-self._lastSummary >= self.SUMMARY_SECONDS
        if walletChanged and self._log is not None:
            try:
                self._log('WalletReflection ' + json.dumps(walletReport, sort_keys=True))
            except Exception:
                with self._lock:
                    self._total['loggerErrors'] += 1
            else:
                with self._lock:
                    self._walletReflectionLogged = walletSignature
        if not changed and not due and not summary:
            return
        report = self.diagnostics()
        if self._log is not None:
            try:
                self._log('AccountShadow ' + json.dumps(report, sort_keys=True))
            except Exception:
                with self._lock:
                    self._total['loggerErrors'] += 1
            if due or summary:
                with self._lock:
                    measurement, checkpoint = self._measurementFills.pendingSummary()
                if (measurement['orders'] or (checkpoint['registeredOrders'] and
                        (measurement['streamGapDelta'] or measurement['rejectedRegistrationDelta']))):
                    try:
                        self._log('TwoSymbolMeasurement ' + json.dumps(measurement, sort_keys=True))
                    except Exception:
                        with self._lock:
                            self._total['loggerErrors'] += 1
                    else:
                        with self._lock:
                            self._measurementFills.commitSummary(checkpoint)
        with self._lock:
            self._lastLoggedStatus = status
            if due or summary:
                # Use precisely the emitted snapshot so concurrent increments
                # remain in the next interval instead of being lost.
                self._previous = report['total'].copy()
                self._lastSummary = now

    def _gapLocked(self, reason):
        if reason not in ('startup', 'connected', 'rotation', 'queue_overflow',
                          'stream_interrupted', 'malformed_event', 'observer_failed',
                          'snapshot_rejected', 'event_state_invalidated'):
            reason = 'observer_failed'
        _observe('account_stream_gaps', reason = reason)
        _incident('account_stream_baseline', stage = 'shadow')
        self._generation += 1
        self._walletReflection.gap()
        self._measurementFills.gap()
        self._gap_ms = int(self._wallClock() * 1000)
        self._gapReason = reason
        self._awaitingBaseline = True
        if reason == 'connected':
            self._total['baselineRequests'] += 1
        elif reason == 'rotation':
            self._total['rotations'] += 1
        else:
            self._total['gaps'] += 1
        self._lastEvent = None
        self._lastRelevantEvent = None
        self._lastComparison = None
        self._pendingAccountEvent = None
        self._queue.clear()
        self._snapshot = None
        self._report = ({'status': 'stopped'} if self._stop.is_set()
                        else {'status': 'resync', 'reason': reason})

    def _gap(self, reason):
        with self._lock:
            self._gapLocked(reason)

    def _enqueue(self, kind, payload):
        with self._lock:
            if self._stop.is_set():
                return
            if len(self._queue) >= self._capacity:
                self._gapLocked('queue_overflow')
                return
            if kind == 'event':
                payload = (payload, int(self._wallClock() * 1000), self._clock())
            self._queue.append((self._generation, kind, payload))

    def _drain(self):
        try:
            self._drainItems()
        except Exception:
            with self._lock:
                self._total['errors'] += 1
                self._gapLocked('observer_failed')

    def _drainItems(self):
        for _ in range(self._capacity+1):
            with self._lock:
                generation, reason, gap_ms = self._generation, self._gapReason, self._gap_ms
                connected = self._connected
                item = self._queue.popleft() if self._queue else self._snapshot
                if item is self._snapshot:
                    self._snapshot = None
            if generation != self._appliedGeneration:
                self._shadow.invalidate(reason)
                self._appliedGeneration = generation
            if item is None:
                return
            itemGeneration, kind, payload = item
            if itemGeneration != generation:
                continue
            if kind == 'event':
                event, received_ms, receivedMono = payload
                before = self._shadow.getDiagnostics()
                self._shadow.onEvent(event, received_ms=received_ms)
                after = self._shadow.getDiagnostics()
                if (isinstance(before, dict) and isinstance(after, dict) and
                        after.get('invalidations', 0) > before.get('invalidations', 0)):
                    self._gap('event_state_invalidated')
                elif event.get('e') == 'ACCOUNT_UPDATE' and isinstance(event.get('a'), dict):
                    with self._lock:
                        if generation == self._generation:
                            if self._pendingAccountEvent is not None:
                                self._total['eventToRestSuperseded'] += 1
                            self._pendingAccountEvent = (receivedMono, received_ms)
            else:
                assets, positions, requestStart_ms, received_ms = payload
                if not connected or requestStart_ms <= gap_ms:
                    with self._lock:
                        self._total['snapshotsRejected'] += 1
                    continue
                started = self._clock()
                try:
                    preparedFills = self._measurementFills.prepareSnapshot(positions)
                    with self._lock:
                        if generation == self._generation and self._connected:
                            self._measurementFills.snapshot(preparedFills, requestStart_ms, received_ms, prepared=True)
                except Exception:
                    with self._lock:
                        self._measurementFills.gap()
                report = self._shadow.compare(assets, positions,
                    requestStart_ms=requestStart_ms, received_ms=received_ms)
                with self._lock:
                    if generation != self._generation or not self._connected:
                        continue
                # Never publish error magnitudes, IDs, examples or values.
                safe = {key: report[key] for key in self._COMPARISON_FIELDS
                        if key in report and isinstance(report[key], (int, float, bool))}
                if report.get('status') in ('seeded', 'matched', 'partial', 'in-flight', 'mismatch'):
                    safe['status'] = report['status']
                counts = report.get('reasonCounts', {})
                if 'reasonCounts' in report and isinstance(counts, dict):
                    safe['reasonCounts'] = {key: value for key, value in counts.items()
                        if isinstance(key, str) and key in _SAFE_REASON_KEYS
                        and isinstance(value, int) and value >= 0}
                coverage = report.get('coverage', {})
                if 'coverage' in report and isinstance(coverage, dict):
                    safe['coverage'] = {key: {name: value[name] for name in
                        ('compared', 'notVerified') if isinstance(value.get(name), int)
                        and value[name] >= 0} for key, value in coverage.items()
                        if key in _SAFE_COVERAGE_KEYS and isinstance(value, dict)}
                with self._lock:
                    if generation == self._generation and self._connected:
                        self._timingLocked('comparison', (self._clock()-started)*1000)
                        self._total['comparisons'] += 1
                        for key in ('compared', 'mismatches', 'missing', 'notVerified', 'inFlight'):
                            self._total[key] += safe.get(key, 0)
                        baselineRecovered = self._awaitingBaseline
                        if baselineRecovered:
                            self._total['freshBaselines'] += 1
                        self._awaitingBaseline = False
                        self._lastComparison = self._clock()
                        _observe('account_stream_comparisons', stage = 'shadow')
                        for field in ('compared', 'mismatches', 'missing', 'notVerified', 'inFlight'):
                            count = safe.get(field, 0)
                            if isinstance(count, int) and count >= 0:
                                _observe('account_stream_comparison_rows', count, stage = field)
                        if safe.get('mismatches', 0):
                            if not getattr(self, '_diagnosticMismatch', False):
                                _incident('account_stream_mismatch', stage = 'shadow')
                            self._diagnosticMismatch = True
                        elif safe.get('compared', 0) and not safe.get('notVerified', 0) and getattr(self, '_diagnosticMismatch', False):
                            _incident('account_stream_mismatch', recovered = True, stage = 'shadow')
                            self._diagnosticMismatch = False
                        if baselineRecovered:
                            _incident('account_stream_baseline', recovered = True, stage = 'shadow')
                        status = ('baseline_ready' if safe.get('seeded') else
                                  'observing' if self._lastRelevantEvent is not None else 'idle_unverified')
                        self._report = {'status': status, 'comparison': safe}

    def _requestKey(self, listenKey=None):
        self._budget.clear()
        with self._lock:
            self._budgetPending = True
        while not self._stop.is_set():
            if self._budget.wait(0.1):
                break
            # Renewal budget waits must not stop account-event processing.
            # The initial key request has no socket yet.
            if listenKey is not None and self._socket is not None:
                self._receive(self._socket)
            self._drain()
            self._emit()
        if self._stop.is_set():
            return None
        started = self._clock()
        try:
            if self._restRequest is None:
                response = self._session.request('POST' if listenKey is None else 'PUT', self.REST_URL,
                    headers={'X-MBX-APIKEY': self._apiKey}, timeout=(3, 5), allow_redirects=False)
            else:
                response = self._restRequest(self._session.request,
                    method='POST' if listenKey is None else 'PUT', url=self.REST_URL,
                    headers={'X-MBX-APIKEY': self._apiKey}, timeout=(3, 5), allow_redirects=False)
            if 300 <= response.status_code < 400:
                raise RuntimeError('key_redirect_rejected')
            if response.status_code in (418, 429):
                minimum = 900 if response.status_code == 418 else 120
                try:
                    value = float(response.headers.get('Retry-After', minimum))
                    delay = max(minimum, value) if math.isfinite(value) else minimum
                except (TypeError, ValueError):
                    delay = minimum
                self._deferUntil = self._clock()+delay
                raise RuntimeError('rate_limited')
            response.raise_for_status()
            data = response.json()
            if listenKey is not None:
                if 'listenKey' in data and data['listenKey'] != listenKey:
                    raise RuntimeError('listen_key_changed')
                key = listenKey
            else:
                key = data.get('listenKey')
                if not isinstance(key, str) or not key or not key.isalnum():
                    raise ValueError('invalid_listen_key')
            with self._lock:
                self._total['keySuccesses'] += 1
            return key
        except Exception:
            with self._lock:
                self._total['keyFailures'] += 1
            raise
        finally:
            with self._lock:
                self._timingLocked('key', (self._clock()-started)*1000)

    def _receive(self, socket):
        try:
            raw = socket.recv(timeout=0.1)
        except TimeoutError:
            return
        try:
            event = json.loads(raw)
        except (TypeError, ValueError):
            self._gap('malformed_event')
            return
        if not isinstance(event, dict) or not isinstance(event.get('e'), str):
            self._gap('malformed_event')
            return
        if event['e'] == 'listenKeyExpired':
            raise RuntimeError('listen_key_expired')
        with self._lock:
            self._total['events'] += 1
            try:
                self._walletReflection.event(event, self._wallClock()*1000, self._connected)
            except Exception:
                self._walletReflection.gap()
            try:
                self._measurementFills.observe(event, self._wallClock()*1000)
            except Exception:
                # Observation must never suppress the pre-existing event path.
                self._measurementFills.gap()
            counter = {'ACCOUNT_UPDATE': 'accountEvents', 'ORDER_TRADE_UPDATE': 'orderEvents',
                       'ACCOUNT_CONFIG_UPDATE': 'configEvents'}.get(event['e'])
            if counter is not None:
                self._total[counter] += 1
            self._lastEvent = self._clock()
            if counter is not None:
                self._lastRelevantEvent = self._lastEvent
            stamp = event.get('E')
            if isinstance(stamp, (int, float)):
                self._timingLocked('eventLatency', self._wallClock()*1000-stamp)
        self._enqueue('event', event)

    def _run(self):
        session = self._session
        failures = 0
        try:
            if self._connect is None:
                from websockets.sync.client import connect
                self._connect = connect
            if self._session is None:
                self._session = requests.Session()
            while not self._stop.is_set():
                self._setStatus('connecting')
                self._emit()
                try:
                    key = self._requestKey()
                    if self._stop.is_set():
                        break
                    with self._connect(self.WS_URL+key, open_timeout=5,
                        close_timeout=1, ping_interval=180, ping_timeout=600,
                        max_queue=128, max_size=262144, logger=self._logger) as socket:
                        with self._lock:
                            self._socket = socket
                            self._connected = True
                            self._total['connections'] += 1
                            self._gapLocked('connected')
                        opened = refreshed = self._clock()
                        while not self._stop.is_set():
                            now = self._clock()
                            if now-opened >= self.ROTATE_SECONDS:
                                self._gap('rotation')
                                break
                            if now-refreshed >= self.KEEPALIVE_SECONDS:
                                self._requestKey(key)
                                refreshed = self._clock()
                            self._receive(socket)
                            self._drain()
                            self._emit()
                            if now-opened >= 60:
                                failures = 0
                except Exception as error:
                    with self._lock:
                        self._connected = False
                        self._total['errors'] += 1
                        self._gapLocked('stream_interrupted')
                        # External errors never enter reports. Only our fixed
                        # transport failures and exception types are exposed.
                        known = ('rate_limited', 'key_redirect_rejected',
                                 'listen_key_changed', 'listen_key_expired', 'invalid_listen_key')
                        reason = error.args[0] if error.args and error.args[0] in known else None
                        self._report['errorCode'] = reason or (
                            'transport_timeout' if isinstance(error, (TimeoutError, requests.exceptions.Timeout))
                            else 'transport_unavailable')
                    failures += 1
                finally:
                    with self._lock:
                        self._socket = None
                        self._connected = False
                if not self._stop.is_set():
                    with self._lock:
                        self._total['retries'] += 1
                    with self._lock:
                        self._report['status'] = 'backoff'
                    self._emit()
                    delay = max(min(60, 2**min(failures, 6)), self._deferUntil-self._clock())
                    while delay > 0 and not self._stop.is_set():
                        chunk = min(self.SUMMARY_SECONDS, delay)
                        if self._stop.wait(chunk):
                            break
                        delay -= chunk
                        self._emit()
        except Exception:
            with self._lock:
                self._total['errors'] += 1
            self._setStatus('worker_failed')
        finally:
            with self._lock:
                self._budgetPending = False
                self._connected = False
                self._queue.clear()
                self._snapshot = None
            # A key may be shared with another consumer. Never DELETE it.
            if session is None and self._session is not None:
                try:
                    self._session.close()
                except Exception:
                    pass
            self._apiKey = None
            if self._stop.is_set():
                self._setStatus('stopped')
            self._emit(summary=True)
