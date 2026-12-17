"""Opt-in, listen-only USD-M account observation; never a trading data source.

The manager grants existing rate-limit budget; this worker alone performs key
REST and WebSocket I/O. Snapshots come only from existing account reads. A gap
requires a fresh REST request begun after reconnect. No order endpoint is used.
"""
from collections import deque
from copy import deepcopy
import json
import logging
import threading
import time

import requests

from live.core.trading.accounts.account_shadow import AccountShadow


class AccountShadowStream:
    KEEPALIVE_SECONDS = 30 * 60
    ROTATE_SECONDS = 23 * 60 * 60
    REST_URL = 'https://fapi.binance.com/fapi/v1/listenKey'
    WS_URL = 'wss://fstream.binance.com/private/ws/'

    def __init__(self, apiKey, *, queueSize=128, connect=None, session=None,
                 shadow=None, clock=time.monotonic, wallClock=time.time):
        if queueSize < 1:
            raise ValueError('queueSize must be positive')
        self._apiKey = apiKey
        self._capacity = queueSize
        self._connect = connect
        self._session = session
        self._shadow = shadow if shadow is not None else AccountShadow()
        self._clock = clock
        self._wallClock = wallClock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._budget = threading.Event()
        self._budgetPending = False
        self._queue = deque()
        self._generation = 0
        self._appliedGeneration = -1
        self._gap_ms = 0
        self._gapReason = 'startup'
        self._report = {'status': 'disabled'}
        self._thread = None
        self._socket = None
        self._connected = False
        self._deferUntil = 0
        self._logger = logging.Logger('account_shadow_transport', logging.CRITICAL + 1)

    def start(self):
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name='AccountShadow', daemon=True)
        self._thread.start()

    def stop(self, timeout=2):
        self._stop.set()
        self._budget.set()
        with self._lock:
            socket = self._socket
        if socket is not None:
            try:
                socket.close()
            except Exception:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)
        self._setStatus('stopped')

    def grantBudget(self, reserve):
        """Manager thread only: reserve one REQUEST_WEIGHT, without network I/O."""
        with self._lock:
            if self._stop.is_set() or not self._budgetPending:
                return
            if reserve():
                self._budgetPending = False
                self._budget.set()

    def submitSnapshot(self, accountData, requestStart_ms, received_ms):
        # Copy only fields needed by the engine, never client/config credentials.
        # Binance account REST rows contain scalar fields. Row copies isolate
        # those values without recursively walking the full response on the
        # manager thread. The engine does all parsing and comparisons later.
        snapshot = ([dict(row) for row in accountData.get('assets', [])],
                    [dict(row) for row in accountData.get('positions', [])],
                    requestStart_ms, received_ms)
        self._enqueue('snapshot', snapshot)

    def diagnostics(self):
        with self._lock:
            return deepcopy(self._report)

    def budgetDeferred(self):
        return self._clock() < self._deferUntil

    def _setStatus(self, status):
        with self._lock:
            self._report = {'status': status}

    def _gapLocked(self, reason):
        self._generation += 1
        self._gap_ms = int(self._wallClock() * 1000)
        self._gapReason = reason
        self._queue.clear()
        self._report = ({'status': 'stopped'} if self._stop.is_set()
                        else {'status': 'resync', 'reason': reason})

    def _gap(self, reason):
        with self._lock:
            self._gapLocked(reason)

    def _enqueue(self, kind, payload):
        with self._lock:
            if self._stop.is_set():
                return
            if kind == 'snapshot':
                # REST observations may supersede one another; stream events
                # may never be discarded. Bound retained snapshots to one.
                self._queue = deque(item for item in self._queue if item[1] != 'snapshot')
            if len(self._queue) >= self._capacity:
                self._gapLocked('queue_overflow')
                return
            if kind == 'event':
                payload = (payload, int(self._wallClock() * 1000))
            self._queue.append((self._generation, kind, payload))

    def _drain(self):
        # Engine access stays on the worker thread. Generation prevents an old
        # snapshot or queued event from healing a lost WebSocket interval.
        for _ in range(self._capacity):
            with self._lock:
                generation = self._generation
                reason = self._gapReason
                gap_ms = self._gap_ms
                connected = self._connected
                item = self._queue.popleft() if self._queue else None
            if generation != self._appliedGeneration:
                self._shadow.invalidate(reason)
                self._appliedGeneration = generation
            if item is None:
                return
            itemGeneration, kind, payload = item
            if itemGeneration != generation:
                continue
            if kind == 'event':
                event, received_ms = payload
                self._shadow.onEvent(event, received_ms=received_ms)
            else:
                assets, positions, requestStart_ms, received_ms = payload
                if not connected or requestStart_ms <= gap_ms:
                    continue
                report = self._shadow.compare(assets, positions,
                                              requestStart_ms=requestStart_ms,
                                              received_ms=received_ms)
                with self._lock:
                    if generation == self._generation:
                        self._report = {'status': 'observing', 'comparison': report}

    def _requestKey(self, listenKey=None):
        self._budget.clear()
        with self._lock:
            self._budgetPending = True
        while not self._stop.is_set():
            if self._budget.wait(0.1):
                break
            self._drain()
        if self._stop.is_set():
            return None
        method = 'POST' if listenKey is None else 'PUT'
        response = self._session.request(method, self.REST_URL,
                                         headers={'X-MBX-APIKEY': self._apiKey},
                                         data={} if listenKey is None else {'listenKey': listenKey},
                                         timeout=(3, 5), allow_redirects=False)
        if 300 <= response.status_code < 400:
            # requests may forward custom API-key headers when redirecting.
            # Reject every redirect without inspecting or logging its target.
            raise RuntimeError('key_redirect_rejected')
        if response.status_code in (418, 429):
            minimum = 900 if response.status_code == 418 else 120
            try:
                delay = max(minimum, float(response.headers.get('Retry-After', minimum)))
            except (TypeError, ValueError):
                delay = minimum
            self._deferUntil = self._clock() + delay
            # Never include response bodies, exceptions, keys, URLs or headers.
            raise RuntimeError('rate_limited')
        response.raise_for_status()
        data = response.json()
        if listenKey is not None:
            if 'listenKey' in data and data['listenKey'] != listenKey:
                # The current socket observes the old key. Reconnect rather
                # than silently accepting a renewal for a different stream.
                raise RuntimeError('listen_key_changed')
            return listenKey
        key = data.get('listenKey')
        if not isinstance(key, str) or not key or not key.isalnum():
            raise ValueError('invalid_listen_key')
        return key

    def _receive(self, socket):
        try:
            raw = socket.recv(timeout=0.1)
        except TimeoutError:
            return
        event = json.loads(raw)
        if not isinstance(event, dict) or not isinstance(event.get('e'), str):
            self._gap('malformed_event')
            return
        if event['e'] == 'listenKeyExpired':
            raise RuntimeError('listen_key_expired')
        self._enqueue('event', event)

    def _run(self):
        # Imports and sessions are deferred until explicitly enabled.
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
                try:
                    key = self._requestKey()
                    if self._stop.is_set():
                        break
                    with self._connect(self.WS_URL + key, open_timeout=5,
                                       close_timeout=1, ping_interval=180,
                                       ping_timeout=600, max_queue=128,
                                       max_size=262144, logger=self._logger) as socket:
                        with self._lock:
                            self._socket = socket
                            self._connected = True
                        self._gap('connected')
                        opened = refreshed = self._clock()
                        while not self._stop.is_set():
                            now = self._clock()
                            if now - opened >= self.ROTATE_SECONDS:
                                self._gap('rotation')
                                break
                            if now - refreshed >= self.KEEPALIVE_SECONDS:
                                self._requestKey(key)
                                refreshed = self._clock()
                            self._receive(socket)
                            self._drain()
                            if now - opened >= 60:
                                failures = 0
                except Exception:
                    self._gap('stream_interrupted')
                    failures += 1
                finally:
                    with self._lock:
                        self._socket = None
                        self._connected = False
                delay = max(min(60, 2 ** min(failures, 6)), self._deferUntil - self._clock())
                if not self._stop.is_set():
                    self._stop.wait(delay)
        except Exception:
            self._setStatus('worker_failed')
        finally:
            with self._lock:
                self._budgetPending = False
            # Do not DELETE a listen key: Binance may share it with another
            # consumer on this same account. Closing this socket is sufficient.
            if session is None and self._session is not None:
                self._session.close()
            self._apiKey = None
            if self._stop.is_set():
                self._setStatus('stopped')
