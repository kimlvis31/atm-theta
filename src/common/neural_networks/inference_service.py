"""One supervised inference process, shared models and independent owner tensors.

Endpoints contain only spawn-safe IPC handles. Model files and device weights are
opened exclusively by the service. A client is local to one Analyzer process.
"""
from copy import deepcopy
from collections import deque
from dataclasses import dataclass
import heapq
import multiprocessing
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener
import os
import queue
import sys
import threading
import time
import uuid

import numpy


_TIMEOUT = 30.0
_HISTORY_SIZE = 1024
_HISTORY_FIELDS = 3
_QUEUE_HISTORY_NAMES = ('batch_queue_q', 'batch_queue_b', 'batch_target_ms',
                        'batch_queue_deadline_ms', 'batch_queue_wait_ms', 'batch_queue_initial_zero')
_STAT_NAMES = ('batches', 'forwarded_samples', 'tensor_bytes_transferred',
               'inference_seconds', 'last_inference_seconds', 'last_batch_size',
               'max_batch_size', 'rss_bytes', 'vram_allocated_bytes',
               'vram_reserved_bytes', 'errors', 'models')


class InferenceServiceError(RuntimeError):
    pass


class _ServiceRestart(InferenceServiceError):
    pass


class AdaptiveBatchQueue:
    """Arrival-time scheduler with a 10ms idle gap and a 100ms batch cap.

    Add arrivals in queue-registration order before polling the current time.
    Items are opaque; each ready result preserves their order within its model.
    """
    def __init__(self, idle_ms = 10, maxWait_ms = 100):
        from common.program_config import normalizeNnaBatchSettings
        settings = normalizeNnaBatchSettings({'EXTENSIVE': {'idle_ms': idle_ms, 'maxWait_ms': maxWait_ms}})['EXTENSIVE']
        self._idle = settings['idle_ms'] / 1000.0
        self._maximum = settings['maxWait_ms'] / 1000.0
        self._pending = {}
        self._ready = []
        self._order = 0
        self._lastArrival = float('-inf')

    def _expire(self, now):
        expired = [(batch['deadline'], batch['order'], key)
                   for key, batch in self._pending.items() if batch['deadline'] <= now]
        for deadline, order, key in expired:
            batch = self._pending.pop(key)
            heapq.heappush(self._ready, (deadline, order, key, batch['items']))

    def add(self, modelKey, item, arrived_at):
        if type(arrived_at) not in (int, float) or not numpy.isfinite(arrived_at) or arrived_at < self._lastArrival:
            raise ValueError('Adaptive arrivals must have finite nondecreasing timestamps')
        self._expire(arrived_at)
        self._lastArrival = arrived_at
        batch = self._pending.get(modelKey)
        if batch is None:
            self._pending[modelKey] = {'first': arrived_at, 'deadline': arrived_at + self._idle,
                                       'order': self._order, 'items': [item]}
            self._order += 1
        else:
            batch['deadline'] = min(batch['first'] + self._maximum, arrived_at + self._idle)
            batch['items'].append(item)

    def pop_ready(self, now):
        self._expire(now)
        if not self._ready:
            return None
        deadline, order, key, items = heapq.heappop(self._ready)
        return key, items

    def next_deadline(self):
        deadlines = [batch['deadline'] for batch in self._pending.values()]
        if self._ready:
            deadlines.append(self._ready[0][0])
        return min(deadlines) if deadlines else None


class _ArrivalQueue(queue.Queue):
    def _put(self, item):
        # Queue._put runs under its mutex: timestamp the registration itself,
        # so a preempted producer cannot backdate an already expired batch.
        super()._put((time.monotonic(), item))


class QueueBatchQueue:
    """Measured per-model queue policy; registration and collection share a lock.

    Q samples count requests still waiting, including collected requests, while
    successful B samples count actual forwarded rows. Popping a batch removes
    its requests from Q before its execution begins. No rate is predicted.
    """
    def __init__(self, queueWindow = 32, batchWindow = 8, batchWeight = 10, maxWait_ms = 100, maxsize = 1024):
        from common.program_config import normalizeNnaBatchSettings
        settings = normalizeNnaBatchSettings({'DYNAMIC': {'queueWindow': queueWindow, 'batchWindow': batchWindow,
            'batchWeight': batchWeight, 'maxWait_ms': maxWait_ms}})['DYNAMIC']
        if type(maxsize) is not int or maxsize < 1:
            raise ValueError('Queue capacity must be a positive integer')
        self._settings = settings
        self._maxsize = maxsize
        self._states = {}
        self._total = 0
        self._order = 0
        self._lastArrival = float('-inf')
        self._condition = threading.Condition(threading.RLock())
        self._closed = False

    def _refresh(self, state):
        q = sum(state['q']) / len(state['q'])
        b = sum(state['b']) / len(state['b']) if state['b'] else 1.0
        excess = q - 1.0
        target = self._settings['maxWait_ms'] * (excess / (excess + self._settings['batchWeight'] * b))
        planned = 0.0 if state['initial_zero'] else target
        state['decision'] = {'q': q, 'b': b, 'target_ms': target, 'deadline_ms': planned,
                             'initial_zero': state['initial_zero']}
        state['deadline'] = state['items'][0][0] + planned / 1000.0

    def _add(self, modelKey, item, arrived_at):
        if self._closed:
            raise InferenceServiceError('Execution queue is closed')
        if type(arrived_at) not in (int, float) or not numpy.isfinite(arrived_at) or arrived_at < self._lastArrival:
            raise ValueError('Queue arrivals must have finite nondecreasing timestamps')
        if self._total >= self._maxsize:
            raise queue.Full
        state = self._states.get(modelKey)
        if state is None:
            state = {'items': deque(), 'q': deque(maxlen = self._settings['queueWindow']),
                     'b': deque(maxlen = self._settings['batchWindow']), 'initial_zero': False,
                     'deadline': None, 'decision': None, 'order': 0}
            self._states[modelKey] = state
        first = not state['items']
        state['items'].append((arrived_at, item))
        state['q'].append(len(state['items']))
        if first:
            state['initial_zero'] = sum(state['q']) == len(state['q'])
            state['order'] = self._order
            self._order += 1
        self._refresh(state)
        self._lastArrival = arrived_at
        self._total += 1
        self._condition.notify_all()

    def add(self, modelKey, item, arrived_at):
        """Deterministic registration API, with an explicitly supplied clock."""
        with self._condition:
            self._add(modelKey, item, arrived_at)

    def put_nowait(self, item):
        with self._condition:
            # Timestamp while holding the same lock used to select due batches.
            self._add(item[1]['modelKey'], item, time.monotonic())

    def _nextDeadline(self):
        deadlines = [state['deadline'] for state in self._states.values() if state['items']]
        return min(deadlines) if deadlines else None

    def next_deadline(self):
        with self._condition:
            return self._nextDeadline()

    def _pop(self, now):
        candidates = [(state['deadline'], state['order'], key)
                      for key, state in self._states.items() if state['items']]
        if not candidates:
            return None
        deadline, order, key = min(candidates)
        if deadline > now:
            return None
        state = self._states[key]
        decision = dict(state['decision'], wait_ms = max(0.0, now - state['items'][0][0]) * 1000.0)
        items = [item for arrived, item in state['items']]
        state['items'].clear()
        state['deadline'] = state['decision'] = None
        self._total -= len(items)
        return key, items, decision

    def pop_ready(self, now):
        """Return (modelKey, ordered items, measured decision) or None."""
        with self._condition:
            return self._pop(now)

    def get_batch(self, stop):
        with self._condition:
            while not self._closed and not stop.is_set():
                now = time.monotonic()
                ready = self._pop(now)
                if ready is not None:
                    return ready
                deadline = self._nextDeadline()
                timeout = 0.1 if deadline is None else min(0.1, max(0.0, deadline - now))
                self._condition.wait(timeout = timeout)
        return None

    def record_success(self, modelKey, samples):
        if type(samples) is not int or samples < 1:
            raise ValueError('Successful batch samples must be a positive integer')
        with self._condition:
            state = self._states.get(modelKey)
            if state is None:
                return
            state['b'].append(samples)
            if state['items']:
                self._refresh(state)
            self._condition.notify_all()

    def waiting_count(self, modelKey = None):
        with self._condition:
            if modelKey is None:
                return self._total
            state = self._states.get(modelKey)
            return len(state['items']) if state is not None else 0

    def cancel(self, modelKey, predicate = None, forget = False):
        with self._condition:
            state = self._states.get(modelKey)
            if state is None:
                return []
            removed, kept = [], deque()
            for arrived, item in state['items']:
                if predicate is None or predicate(item):
                    removed.append(item)
                else:
                    kept.append((arrived, item))
            state['items'] = kept
            self._total -= len(removed)
            if not kept and forget:
                self._states.pop(modelKey)
            elif kept:
                self._refresh(state)
            else:
                state['deadline'] = state['decision'] = None
            self._condition.notify_all()
            return removed

    def close(self):
        with self._condition:
            self._closed = True
            self._states.clear()
            self._total = 0
            self._condition.notify_all()


def _collectAdaptive(channel, scheduler, stop):
    while not stop.is_set():
        drained = False
        lastArrival = None
        for _ in range(1024):
            checkedAt = time.monotonic()
            try:
                arrived, item = channel.get_nowait()
            except queue.Empty:
                drained = True
                break
            scheduler.add(item[1]['modelKey'], item, arrived)
            lastArrival = arrived
        # If a backlog remains, advance only through processed arrival times.
        # Earlier queued arrivals must get their chance to join/extend a batch
        # before wall-clock expiry is considered. Expired batches go first.
        ready = scheduler.pop_ready(checkedAt if drained else lastArrival)
        if ready is not None:
            return ready[1]
        if not drained:
            continue
        deadline = scheduler.next_deadline()
        timeout = 0.1 if deadline is None else min(0.1, max(0, deadline - time.monotonic()))
        try:
            arrived, item = channel.get(timeout = timeout)
        except queue.Empty:
            continue
        scheduler.add(item[1]['modelKey'], item, arrived)
    return []


@dataclass
class _Endpoint:
    port: object
    authkey: bytes
    generation: object
    active: object
    demand: object
    index: int


def _processAlive(pid):
    if pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error = True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        return False


def _rssBytes(pid = None):
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss
    except ImportError:
        if os.name != 'nt':
            try:
                with open('/proc/' + ('self' if pid is None else str(pid)) + '/statm', 'r') as source:
                    return int(source.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')
            except (OSError, ValueError, IndexError):
                return 0
        import ctypes
        from ctypes import wintypes
        class MemoryCounters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        *[(name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                        'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                        'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]]
        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL('kernel32')
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        psapi = ctypes.WinDLL('psapi')
        psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
        handle = kernel.GetCurrentProcess() if pid is None else kernel.OpenProcess(0x1000 | 0x10, False, pid)
        try:
            if handle and psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return counters.WorkingSetSize
            return 0
        finally:
            if pid is not None and handle:
                kernel.CloseHandle(handle)
    except Exception:
        return 0


class InferenceService:
    def __init__(self, path_project, period_ms = 100, adaptive = False, batch_mode = None, batch_settings = None,
                 native_executable = None):
        if type(period_ms) not in (int, float) or not numpy.isfinite(period_ms) or period_ms < 0:
            raise ValueError('period_ms must be finite and nonnegative')
        if type(adaptive) is not bool:
            raise ValueError('adaptive must be a boolean')
        from common.program_config import normalizeNnaBatchSettings, _validateNnaBatchMode
        self.batch_mode = _validateNnaBatchMode(batch_mode) if batch_mode is not None else ('EXTENSIVE' if adaptive else 'IMMEDIATE' if period_ms == 0 else 'FIXED')
        self.batch_settings = normalizeNnaBatchSettings(batch_settings, period_ms = period_ms)
        self.path_project = os.fspath(path_project)
        from common.neural_networks.native_inference import nativeExecutable
        self.native_executable = nativeExecutable(native_executable)
        self.period_ms = 0.0 if self.batch_mode == 'IMMEDIATE' else float(self.batch_settings['FIXED']['period_ms'])
        self.adaptive = self.batch_mode == 'EXTENSIVE'
        self._context = multiprocessing.get_context('spawn')
        self._port = self._context.RawValue('i', 0)
        self._authkey = os.urandom(32)
        # Telemetry and generation flags deliberately have no cross-process
        # locks: killing a child must never strand its supervisor on a held lock.
        self._generation = self._context.RawValue('q', 0)
        self._active = self._context.RawValue('b', False)
        self._demand = self._context.RawValue('b', False)
        self._native_pid = self._context.RawValue('q', 0)
        self._stats = self._context.RawArray('d', len(_STAT_NAMES))
        self._history = self._context.RawArray('d', _HISTORY_SIZE * _HISTORY_FIELDS)
        self._queue_history = self._context.RawArray('d', _HISTORY_SIZE * len(_QUEUE_HISTORY_NAMES)) if self.batch_mode == 'DYNAMIC' else None
        self._process = None
        self._closed = False
        self._lock = threading.RLock()
        self._ready = None
        self._startup_deadline = 0
        self._retry_at = 0
        self._failures = 0
        self._failure_recorded = False
        self._last_error = None

    def _launch(self):
        if self._process is not None:
            self._process.join(timeout = 0)
            self._process.close()
        self._generation.value += 1
        self._active.value = True
        self._demand.value = True
        self._port.value = 0
        self._native_pid.value = 0
        self._ready = self._context.RawValue('b', False)
        self._startup_deadline = time.monotonic() + _TIMEOUT
        self._failure_recorded = False
        self._process = self._context.Process(target = _serve,
            args = (self.path_project, self.period_ms, self.adaptive, self._port, self._authkey,
                    self._generation.value, self._active, self._stats, self._history, self._ready, os.getpid(),
                    self.batch_mode, self.batch_settings, self._queue_history, self.native_executable, self._native_pid),
            name = 'NNA-Inference-Service', daemon = True)
        try:
            self._process.start()
        except Exception:
            # A failed spawn has no child to join. Keeping its unstarted Process
            # would make the next supervisor retry fail in join() instead.
            failedProcess = self._process
            self._process = None
            try:
                failedProcess.close()
            except (OSError, ValueError):
                pass
            raise

    def _recordFailure(self, message):
        if self._failure_recorded:
            return
        self._failure_recorded = True
        self._last_error = message
        self._failures += 1
        delay = min(30.0, 0.5 * 2 ** min(self._failures - 1, 6))
        self._retry_at = time.monotonic() + delay
        from common.logs.logger import getLogger
        getLogger(__name__).error('%s; retrying in %.1f seconds', message, delay)

    def start(self):
        with self._lock:
            if self._closed:
                raise InferenceServiceError('Inference service is closed')
            if self._process is not None and self._process.is_alive() and self._ready.value:
                return self
            if self._process is None or not self._process.is_alive():
                self._launch()
            while not self._ready.value:
                if not self._process.is_alive() or time.monotonic() >= self._startup_deadline:
                    self._recordFailure('Inference service failed to start')
                    if self._process.is_alive():
                        self._process.terminate()
                        self._process.join(timeout = 2)
                    raise InferenceServiceError('Inference service failed to start')
                time.sleep(0.05)
            self._failures = 0
            return self

    def endpoint(self, index):
        if type(index) is not int or not 0 <= index < 20:
            raise ValueError('Analyzer index must be between 0 and 19')
        if self._closed:
            raise InferenceServiceError('Inference service is closed')
        return _Endpoint(self._port, self._authkey, self._generation, self._active, self._demand, index)

    def poll(self):
        """Supervise without waiting for startup; clients reload after a restart."""
        with self._lock:
            if self._closed or not self._demand.value:
                return False
            if self._process is not None:
                if self._process.is_alive():
                    if self._ready.value:
                        self._failures = 0
                    elif time.monotonic() >= self._startup_deadline:
                        self._recordFailure('Inference service startup timed out')
                        self._process.terminate()
                    return False
                self._recordFailure('Inference service exited with code ' + str(self._process.exitcode))
            if time.monotonic() >= self._retry_at:
                try:
                    self._launch()
                    return True
                except Exception as error:
                    self._recordFailure('Inference service launch failed: ' + type(error).__name__ + ': ' + str(error))
            return False

    def stats(self):
        result = dict(zip(_STAT_NAMES, self._stats[:]))
        for name in _STAT_NAMES:
            if name not in ('inference_seconds', 'last_inference_seconds'):
                result[name] = int(result[name])
        result.update(pid = self._process.pid if self._process is not None else None,
                      native_pid = self._native_pid.value or None,
                      backend = 'native' if self.native_executable is not None else 'python',
                      generation = self._generation.value,
                      alive = self._process is not None and self._process.is_alive(),
                      period_ms = self.period_ms, adaptive = self.adaptive, batch_mode = self.batch_mode,
                      batch_settings = deepcopy(self.batch_settings[self.batch_mode]), last_error = self._last_error)
        result['native_rss_bytes'] = _rssBytes(result['native_pid']) if result['native_pid'] else 0
        count = result['batches']
        indices = range(max(0, count - _HISTORY_SIZE), count)
        history = self._history[:]
        result['inference_samples_ms'] = [history[(index % _HISTORY_SIZE) * _HISTORY_FIELDS] * 1000 for index in indices]
        result['batch_sizes'] = [int(history[(index % _HISTORY_SIZE) * _HISTORY_FIELDS + 1]) for index in indices]
        result['batch_devices'] = ['cuda' if history[(index % _HISTORY_SIZE) * _HISTORY_FIELDS + 2] else 'cpu' for index in indices]
        queueHistory = self._queue_history[:] if self._queue_history is not None else None
        for field, name in enumerate(_QUEUE_HISTORY_NAMES):
            result[name] = [queueHistory[(index % _HISTORY_SIZE) * len(_QUEUE_HISTORY_NAMES) + field] for index in indices] if queueHistory is not None else [0.0] * len(indices)
        result['batch_queue_initial_zero'] = [bool(value) for value in result['batch_queue_initial_zero']]
        return result

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._active.value = False
            self._port.value = 0
            if self._process is not None:
                self._process.join(timeout = 3)
                if self._process.is_alive():
                    self._process.terminate()
                    self._process.join(timeout = 2)
                if not self._process.is_alive():
                    self._process.close()
                    self._process = None
                    self._native_pid.value = 0


class InferenceClient:
    def __init__(self, endpoint):
        self._endpoint = endpoint
        self._identity = uuid.uuid4().hex
        self._pending = {}
        self._owners = {}
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._connected = threading.Event()
        self._connection = None
        self._outgoing = queue.Queue(maxsize = 1024)
        self._receiver = threading.Thread(target = self._receive, name = 'NNA-Replies', daemon = True)
        self._sender = threading.Thread(target = self._send, name = 'NNA-Requests', daemon = True)
        self._receiver.start()
        self._sender.start()

    def _send(self):
        while not self._closed.is_set():
            try:
                request = self._outgoing.get(timeout = 0.1)
            except queue.Empty:
                continue
            while not self._closed.is_set():
                if request['generation'] != self._endpoint.generation.value or request['deadline'] <= time.monotonic():
                    break
                if self._connected.wait(timeout = 0.1):
                    connection = self._connection
                    try:
                        connection.send(request)
                    except (EOFError, OSError, AttributeError):
                        self._connected.clear()
                    break
            request = None

    def _receive(self):
        while not self._closed.is_set():
            if not self._endpoint.port.value:
                self._closed.wait(timeout = 0.1)
                continue
            generation = self._endpoint.generation.value
            try:
                connection = Client(('127.0.0.1', self._endpoint.port.value), authkey = self._endpoint.authkey)
                self._connection = connection
                self._connected.set()
                while not self._closed.is_set() and generation == self._endpoint.generation.value:
                    if not connection.poll(timeout = 0.1):
                        continue
                    reply = connection.recv()
                    if reply.get('client') != self._identity:
                        continue
                    with self._lock:
                        pending = self._pending.get(reply['id'])
                        if pending is not None and pending['generation'] == reply['generation']:
                            pending['reply'] = reply
                            pending['event'].set()
            except (EOFError, OSError, ValueError, AuthenticationError):
                self._closed.wait(timeout = 0.1)
            finally:
                self._connected.clear()
                if self._connection is not None:
                    self._connection.close()
                    self._connection = None

    def _rpc(self, operation, deadline, generation = None, **data):
        if self._closed.is_set():
            raise InferenceServiceError('Inference service or client is closed')
        if self._endpoint.generation.value and not self._endpoint.active.value:
            raise InferenceServiceError('Inference service is closed')
        self._endpoint.demand.value = True
        generation = self._endpoint.generation.value if generation is None else generation
        if generation != self._endpoint.generation.value:
            raise _ServiceRestart('Inference service restarted')
        requestId = uuid.uuid4().hex
        pending = {'generation': generation, 'event': threading.Event()}
        request = dict(data, operation = operation, id = requestId, client = self._identity,
                       index = self._endpoint.index, pid = os.getpid(), generation = generation, deadline = deadline)
        with self._lock:
            self._pending[requestId] = pending
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Inference request timed out')
            try:
                self._outgoing.put(request, timeout = min(remaining, 1.0))
            except queue.Full as error:
                raise TimeoutError('Inference request queue is full') from error
            while not pending['event'].wait(timeout = 0.1):
                if generation != self._endpoint.generation.value:
                    raise _ServiceRestart('Inference service restarted')
                if self._closed.is_set():
                    raise InferenceServiceError('Inference service or client is closed')
                if self._endpoint.generation.value and not self._endpoint.active.value:
                    raise InferenceServiceError('Inference service is closed')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Inference request timed out')
            reply = pending['reply']
            if not reply['ok']:
                if reply.get('resync'):
                    raise _ServiceRestart(reply['error'])
                raise InferenceServiceError(reply['error'])
            return reply['result'], generation
        finally:
            with self._lock:
                self._pending.pop(requestId, None)

    def load(self, neuralNetworkCode, owner):
        if not isinstance(owner, str) or not owner:
            raise ValueError('owner must be a nonempty unique string')
        with self._lock:
            if owner in self._owners:
                raise ValueError('Inference owner is already loaded')
        deadline = time.monotonic() + _TIMEOUT
        try:
            while True:
                try:
                    metadata, generation = self._rpc('load', deadline, code = neuralNetworkCode, owner = owner)
                    break
                except _ServiceRestart:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Inference model loading timed out')
            proxy = _ModelProxy(self, owner, neuralNetworkCode, metadata, generation)
            with self._lock:
                self._owners[owner] = proxy
            return proxy, metadata['formatVersion']
        except Exception:
            # The service may have accepted the owner just before a reply was
            # lost or timed out, even though no local proxy was constructed.
            self.release(owner)
            raise

    def release(self, owner):
        with self._lock:
            proxy = self._owners.pop(owner, None)
        if proxy is not None:
            proxy._released.set()
        # Unknown local owners still require cleanup after an uncertain load.
        # Release need not wait behind a running device batch.
        try:
            self._rpc('release', time.monotonic() + 2, owner = owner)
        except (InferenceServiceError, TimeoutError, OSError, ValueError):
            pass

    def close(self):
        if self._closed.is_set():
            return
        try:
            if self._connected.is_set():
                self._rpc('disconnect', time.monotonic() + 2)
        except (InferenceServiceError, TimeoutError, OSError, ValueError):
            pass
        with self._lock:
            for proxy in self._owners.values():
                proxy._released.set()
            self._owners.clear()
            self._closed.set()
        self._receiver.join(timeout = 1)
        self._sender.join(timeout = 1)


class _ModelProxy:
    usesNumpyInput = True

    def __init__(self, client, owner, code, metadata, generation):
        self._client = client
        self._owner = owner
        self._code = code
        self._metadata = metadata
        self._generation = generation
        self._baseline = None
        self._sequence = 0
        self._lock = threading.Lock()
        self._released = threading.Event()
        self.inputs = deepcopy(metadata.get('inputs'))

    def getNKlines(self):
        return self._metadata['nKlines']

    def getInputs(self):
        return deepcopy(self.inputs)

    def getDevice(self):
        # InputTensorCache belongs to the Analyzer; device tensors live in NNA.
        return 'cpu'

    def getAnalysisScope(self):
        return self._metadata.get('analysisScope', 'interval')

    def getMinInterval(self):
        return self._metadata.get('minInterval', 0 if self.getAnalysisScope() == 'combined' else None)

    def forward(self, inputData):
        # Keep tensor compatibility for callers that already use PyTorch without
        # importing it in the NumPy-only Analyzer process.
        torch = sys.modules.get('torch')
        tensorInput = isinstance(inputData, getattr(torch, 'Tensor', ()))
        tensorOutput = tensorInput or (torch is not None and isinstance(inputData, (list, tuple)))
        if tensorInput:
            current = inputData.detach().to(device = 'cpu', dtype = torch.float32).contiguous().numpy()
        else:
            current = numpy.asarray(inputData, dtype = numpy.float32, order = 'C')
        width = len(self.inputs) if self.inputs is not None else 6
        single = current.ndim in (1, 2)
        if current.ndim == 1 and current.size == self.getNKlines() * width:
            current = current.reshape(1, self.getNKlines(), width)
        elif current.ndim == 2 and current.shape == (self.getNKlines(), width):
            current = current.reshape(1, self.getNKlines(), width)
        elif current.ndim != 3 or current.shape[1:] != (self.getNKlines(), width):
            raise ValueError('Invalid inference input shape')
        if current.shape[0] < 1 or not numpy.isfinite(current).all():
            raise ValueError('Inference input must contain a nonempty batch of finite values')
        current = numpy.ascontiguousarray(current)
        deadline = time.monotonic() + _TIMEOUT
        with self._lock:
            while True:
                if self._released.is_set():
                    raise InferenceServiceError('Inference owner was released')
                try:
                    if self._generation != self._client._endpoint.generation.value:
                        metadata, self._generation = self._client._rpc('load', deadline,
                            owner = self._owner, code = self._code, revision = self._metadata['revision'])
                        self._baseline = None
                        self._sequence = 0
                    full = self._baseline is None or self._baseline.shape != current.shape
                    indices = None if full else numpy.flatnonzero(current.view(numpy.uint32).reshape(-1) != self._baseline.view(numpy.uint32).reshape(-1)).astype('<u4')
                    if full or indices.nbytes * 2 >= current.nbytes:
                        payload = {'kind': 'full', 'values': current.tobytes()}
                    else:
                        payload = {'kind': 'patch', 'indices': indices.tobytes(),
                                   'values': current.reshape(-1)[indices].astype('<f4', copy = False).tobytes()}
                    result, generation = self._client._rpc('forward', deadline, generation = self._generation,
                        owner = self._owner, shape = current.shape, sequence = self._sequence + 1,
                        base = self._sequence, payload = payload)
                    if self._released.is_set():
                        raise InferenceServiceError('Inference owner was released')
                    self._generation = generation
                    self._sequence += 1
                    if full:
                        self._baseline = current.copy()
                    elif payload['kind'] == 'patch':
                        self._baseline.reshape(-1)[indices] = current.reshape(-1)[indices]
                    else:
                        numpy.copyto(self._baseline, current)
                    output = numpy.frombuffer(result['values'], dtype = '<f4').copy().reshape(result['shape'])
                    if tensorOutput:
                        output = torch.from_numpy(output)
                    return output[0] if single else output
                except _ServiceRestart:
                    self._baseline = None
                    self._sequence = 0
                    # Force a metadata/revision check and fresh owner registration.
                    self._generation = -1
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Inference recovery timed out')


def _serve(path_project, period_ms, adaptive, port, authkey, generation, active, stats, history, ready, parentPid,
           batch_mode = None, batch_settings = None, queue_history = None, native_executable = None, native_pid = None):
    native = None
    if native_executable is None:
        import torch
        from common.neural_networks.inference import _resolveDevice, createInferenceModel
        from common.neural_networks.model_store import loadInferenceData
        torch.set_num_threads(1)
    else:
        from common.neural_networks.native_inference import NativeInference, loadNativeData
        native = NativeInference(native_executable)
        if native_pid is not None:
            native_pid.value = native.process.pid
    from common.program_config import normalizeNnaBatchSettings, _validateNnaBatchMode

    # Keep all original positional arguments and the original history stride:
    # already running supervisors can spawn this version with their old handles.
    batch_mode = _validateNnaBatchMode(batch_mode) if batch_mode is not None else ('EXTENSIVE' if adaptive else 'IMMEDIATE' if period_ms == 0 else 'FIXED')
    batch_settings = normalizeNnaBatchSettings(batch_settings, period_ms = period_ms)
    queueMode = batch_mode == 'DYNAMIC'

    requests = queue.Queue(maxsize = 1024)
    listener = Listener(('127.0.0.1', 0), authkey = authkey)
    port.value = listener.address[1]

    owners = {}
    models = {}
    lock = threading.RLock()
    statsLock = threading.Lock()
    stop = threading.Event()
    queueType = _ArrivalQueue if adaptive else queue.Queue
    execution = ({device: QueueBatchQueue(**batch_settings['DYNAMIC']) for device in ('cpu', 'cuda')} if queueMode
                 else {'cpu': queueType(maxsize = 1024), 'cuda': queueType(maxsize = 1024)})

    def acceptConnections():
        def receive(connection, channel):
            try:
                while not stop.is_set():
                    if connection.poll(timeout = 0.2):
                        request = connection.recv()
                        request['_channel'] = channel
                        requests.put(request, timeout = 1)
                        request = None
            except (EOFError, OSError, ValueError, queue.Full):
                pass
            finally:
                channel['active'] = False
                connection.close()

        def send(connection, channel):
            try:
                while not stop.is_set() and channel['active']:
                    try:
                        message = channel['outgoing'].get(timeout = 0.2)
                    except queue.Empty:
                        continue
                    connection.send(message)
                    message = None
            except (EOFError, OSError, ValueError):
                channel['active'] = False

        while not stop.is_set():
            try:
                connection = listener.accept()
            except (EOFError, OSError, AuthenticationError):
                if stop.is_set():
                    return
                continue
            channel = {'active': True, 'outgoing': queue.Queue(maxsize = 1024)}
            threading.Thread(target = receive, args = (connection, channel), daemon = True).start()
            threading.Thread(target = send, args = (connection, channel), daemon = True).start()

    threading.Thread(target = acceptConnections, name = 'NNA-IPC', daemon = True).start()

    def updateStats(**values):
        with statsLock:
            for name, value in values.items():
                stats[_STAT_NAMES.index(name)] = value

    def updateMemory():
        updateStats(rss_bytes = _rssBytes() + (_rssBytes(native.process.pid) if native is not None else 0))
        if native is not None:
            allocated, reserved = native.memory()
            updateStats(vram_allocated_bytes = allocated, vram_reserved_bytes = reserved)
        elif torch.cuda.is_initialized():
            updateStats(vram_allocated_bytes = torch.cuda.memory_allocated(),
                        vram_reserved_bytes = torch.cuda.memory_reserved())

    def reply(request, result = None, error = None, resync = False):
        message = {'id': request['id'], 'client': request['client'], 'generation': generation,
                   'ok': error is None, 'result': result, 'error': error, 'resync': resync}
        try:
            request['_channel']['outgoing'].put_nowait(message)
        except (queue.Full, OSError, ValueError):
            pass

    def removeOwner(key):
        owner = owners.pop(key, None)
        if owner is None:
            return
        owner['active'] = False
        model = models[owner['modelKey']]
        model['references'] -= 1
        if queueMode:
            device = 'cuda' if model['device'].startswith('cuda') else 'cpu'
            removed = execution[device].cancel(owner['modelKey'], lambda item: item[1] is owner,
                                               forget = not model['references'])
            for request, queuedOwner, queuedModel in removed:
                reply(request, error = 'Inference owner was released')
        if not model['references']:
            models.pop(owner['modelKey'])
        if native is not None and native.alive() and not owner.get('nativeBusy', 0):
            native.release(owner['nativeId'])
        if native is not None and native.alive() and not model['references'] and not model.get('nativeBusy', 0):
            native.unload(model['nativeId'])
        updateStats(models = len(models))

    def finishNative(owner, model):
        with lock:
            owner['nativeBusy'] -= 1
            model['nativeBusy'] -= 1
            if native.alive() and not owner['active'] and not owner['nativeBusy']:
                native.release(owner['nativeId'])
            if native.alive() and not model['references'] and not model['nativeBusy']:
                native.unload(model['nativeId'])

    def ensureLoadActive(request):
        if request['deadline'] <= time.monotonic():
            raise TimeoutError('Inference model load expired before ownership commit')
        if not request['_channel']['active'] or not _processAlive(request['pid']):
            raise InferenceServiceError('Inference model owner disconnected before loading completed')

    def worker(device):
        channel = execution[device]
        scheduler = AdaptiveBatchQueue(**batch_settings['EXTENSIVE']) if adaptive else None
        while not stop.is_set():
            queueDecision = None
            if queueMode:
                collected = channel.get_batch(stop)
                if collected is None:
                    continue
                modelKey, pending, queueDecision = collected
                collected = None
            elif adaptive:
                pending = _collectAdaptive(channel, scheduler, stop)
                if not pending:
                    continue
            else:
                try:
                    pending = [channel.get(timeout = 0.1)]
                except queue.Empty:
                    continue
                period = period_ms / 1000.0
                now = time.monotonic()
                batchDeadline = (int(now / period) + 1) * period if period else now
                while len(pending) < 1024:
                    try:
                        if period_ms == 0:
                            pending.append(channel.get_nowait())
                        else:
                            remaining = batchDeadline - time.monotonic()
                            if remaining <= 0:
                                break
                            pending.append(channel.get(timeout = remaining))
                    except queue.Empty:
                        break
            groups = {}
            for request, owner, model in pending:
                nativeAcquired = False
                try:
                    if not owner['active']:
                        raise InferenceServiceError('Inference owner was released')
                    if time.monotonic() >= request['deadline']:
                        raise TimeoutError('Inference request expired before execution')
                    payload = request['payload']
                    shape = tuple(request['shape'])
                    expected = (model['metadata']['nKlines'], model['inputSize'])
                    if len(shape) != 3 or shape[0] < 1 or shape[1:] != expected:
                        raise ValueError('Invalid inference input shape')
                    if request['base'] != owner['sequence'] or request['sequence'] != owner['sequence'] + 1:
                        reply(request, error = 'Persistent tensor sequence requires resynchronization', resync = True)
                        continue
                    values = numpy.frombuffer(payload['values'], dtype = '<f4')
                    if not numpy.isfinite(values).all():
                        raise ValueError('Inference values must be finite')
                    if payload['kind'] == 'full':
                        if values.size != numpy.prod(shape):
                            raise ValueError('Invalid full tensor byte count')
                        if native is None:
                            source = torch.from_numpy(values.copy().reshape(shape))
                            if owner['tensor'] is not None and tuple(owner['tensor'].shape) == shape:
                                owner['tensor'].copy_(source)
                            else:
                                owner['tensor'] = source.to(device = model['device'])
                        byteCount = len(payload['values'])
                    elif payload['kind'] == 'patch':
                        oldShape = owner.get('shape') if native is not None else (tuple(owner['tensor'].shape) if owner['tensor'] is not None else None)
                        if oldShape != shape:
                            reply(request, error = 'Persistent tensor missing; full synchronization required', resync = True)
                            continue
                        indices = numpy.frombuffer(payload['indices'], dtype = '<u4')
                        if indices.size != values.size or (indices.size and int(indices.max()) >= numpy.prod(shape)):
                            raise ValueError('Invalid tensor patch indices')
                        if indices.size and native is None:
                            positions = torch.from_numpy(indices.astype(numpy.int64)).to(device = model['device'])
                            changed = torch.from_numpy(values.copy()).to(device = model['device'])
                            owner['tensor'].view(-1).index_copy_(0, positions, changed)
                        byteCount = len(payload['values']) + len(payload['indices'])
                    else:
                        raise ValueError('Unsupported tensor transfer kind')
                    if native is not None:
                        with lock:
                            if not owner['active']:
                                raise InferenceServiceError('Inference owner was released')
                            owner['nativeBusy'] = owner.get('nativeBusy', 0) + 1
                            model['nativeBusy'] = model.get('nativeBusy', 0) + 1
                            nativeAcquired = True
                        native.update(model['nativeId'], owner['nativeId'], shape, payload)
                        owner['shape'] = shape
                    owner['sequence'] = request['sequence']
                    with statsLock:
                        stats[2] += byteCount
                    groupKey = (owner['modelKey'], model['nativeId']) if native is not None else owner['modelKey']
                    groups.setdefault(groupKey, []).append((request, owner, model))
                except Exception as error:
                    if nativeAcquired:
                        finishNative(owner, model)
                    with statsLock:
                        stats[10] += 1
                    reply(request, error = type(error).__name__ + ': ' + str(error))
            for group in groups.values():
                try:
                    if native is None:
                        tensors = [item[1]['tensor'] for item in group]
                        inputs = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim = 0)
                        samples = int(inputs.shape[0])
                        started = time.perf_counter()
                        output = group[0][2]['model'].forward(inputs).detach().to(device = 'cpu').contiguous()
                        elapsed = time.perf_counter() - started
                    else:
                        samples = sum(item[1]['shape'][0] for item in group)
                        output, elapsed = native.forward(group[0][2]['nativeId'], [item[1]['nativeId'] for item in group], samples)
                    if queueMode:
                        channel.record_success(group[0][1]['modelKey'], samples)
                    with statsLock:
                        historyIndex = int(stats[0]) % _HISTORY_SIZE
                        historyOffset = historyIndex * _HISTORY_FIELDS
                        history[historyOffset] = elapsed
                        history[historyOffset + 1] = samples
                        history[historyOffset + 2] = 1 if device == 'cuda' else 0
                        if queueMode and queue_history is not None:
                            queueOffset = historyIndex * len(_QUEUE_HISTORY_NAMES)
                            for field, name in enumerate(('q', 'b', 'target_ms', 'deadline_ms', 'wait_ms', 'initial_zero')):
                                queue_history[queueOffset + field] = queueDecision[name]
                        stats[0] += 1
                        stats[1] += samples
                        stats[3] += elapsed
                        stats[4] = elapsed
                        stats[5] = samples
                        stats[6] = max(stats[6], samples)
                    offset = 0
                    for request, owner, model in group:
                        size = owner['shape'][0] if native is not None else owner['tensor'].shape[0]
                        if owner['active']:
                            part = output[offset:offset + size]
                            if native is None:
                                part = part.numpy()
                            reply(request, result = {'shape': part.shape, 'values': part.tobytes()})
                        else:
                            reply(request, error = 'Inference owner was released')
                        offset += size
                    updateMemory()
                except Exception as error:
                    with statsLock:
                        stats[10] += len(group)
                    for request, owner, model in group:
                        reply(request, error = type(error).__name__ + ': ' + str(error))
                finally:
                    if native is not None:
                        for request, owner, model in group:
                            finishNative(owner, model)
            # Do not retain the last model, owner tensor, staging tensors or
            # transfer payload while an execution queue is idle.
            pending.clear()
            groups.clear()
            request = owner = model = group = tensors = inputs = output = part = None
            payload = values = indices = source = positions = changed = None

    threads = [threading.Thread(target = worker, args = (device,), name = 'NNA-' + device, daemon = True)
               for device in execution]
    for thread in threads:
        thread.start()
    updateMemory()
    updateStats(models = 0)
    ready.value = True
    checked = time.monotonic()
    try:
        while active.value and _processAlive(parentPid):
            if native is not None and not native.alive():
                raise InferenceServiceError('Native inference worker exited')
            if time.monotonic() - checked >= 0.1:
                with lock:
                    alivePids = {owner['pid']: None for owner in owners.values()}
                    for pid in alivePids:
                        alivePids[pid] = _processAlive(pid)
                    dead = [key for key, owner in owners.items() if not alivePids[owner['pid']] or not owner['channel']['active']]
                    for key in dead:
                        removeOwner(key)
                updateMemory()
                checked = time.monotonic()
            try:
                request = requests.get(timeout = 0.1)
            except queue.Empty:
                continue
            if request.get('generation') != generation:
                request = None
                continue
            if request['deadline'] <= time.monotonic():
                reply(request, error = 'Inference request expired before dispatch')
                request = None
                continue
            key = (request['client'], request.get('owner'))
            try:
                operation = request['operation']
                if operation == 'load':
                    with lock:
                        ensureLoadActive(request)
                        existing = owners.get(key)
                        if existing is not None:
                            metadata = models[existing['modelKey']]['metadata']
                            if metadata['neuralNetworkCode'] != request['code']:
                                raise ValueError('Owner already refers to another model')
                            if request.get('revision') and request['revision'] != metadata['revision']:
                                raise ValueError('Model revision changed during recovery')
                            # Replace, rather than mutate, an owner whose previous
                            # timed-out request may still be executing.
                            existing['active'] = False
                            if native is not None and not existing.get('nativeBusy', 0):
                                native.release(existing['nativeId'])
                            if queueMode:
                                oldModel = models[existing['modelKey']]
                                device = 'cuda' if oldModel['device'].startswith('cuda') else 'cpu'
                                removed = execution[device].cancel(existing['modelKey'], lambda item: item[1] is existing)
                                for queuedRequest, queuedOwner, queuedModel in removed:
                                    reply(queuedRequest, error = 'Inference owner was resynchronized')
                                oldModel = removed = queuedRequest = queuedOwner = queuedModel = None
                            owners[key] = {'modelKey': existing['modelKey'], 'pid': request['pid'],
                                           'active': True, 'channel': request['_channel'],
                                           'tensor': None, 'sequence': 0}
                            if native is not None:
                                owners[key]['nativeId'] = native.next_identity()
                        else:
                            nativeData = loadNativeData(path_project, request['code']) if native is not None else None
                            data = (nativeData['metadata'] if nativeData is not None else None) if native is not None else loadInferenceData(path_project, request['code'])
                            ensureLoadActive(request)
                            if data is None:
                                raise FileNotFoundError('Inference model not found: ' + request['code'])
                            if request.get('revision') and request['revision'] != data['revision']:
                                raise ValueError('Model revision changed during recovery')
                            if native is None:
                                resolved = _resolveDevice(data.get('device', 'auto'))
                                resolved = 'cuda:0' if resolved == 'cuda' else resolved
                            else:
                                resolved = next((key[1] for key in models if key[0] == data['revision']), None)
                                if resolved is None:
                                    nativeModelId, resolved = native.load(nativeData)
                            modelKey = (data['revision'], resolved)
                            model = models.get(modelKey)
                            if model is None:
                                metadata = {name: value for name, value in data.items() if name != 'stateDict'}
                                metadata['executionDevice'] = resolved
                                model = {'model': createInferenceModel(data, device = resolved) if native is None else None,
                                         'metadata': metadata, 'device': resolved, 'references': 0,
                                         'inputSize': len(data['inputs']) if data['formatVersion'] == 2 else 6}
                                if native is not None:
                                    model['nativeId'] = nativeModelId
                            try:
                                ensureLoadActive(request)
                            except Exception:
                                if native is not None and not model['references']:
                                    native.unload(model['nativeId'])
                                raise
                            models[modelKey] = model
                            metadata = model['metadata']
                            model['references'] += 1
                            owners[key] = {'modelKey': modelKey, 'pid': request['pid'], 'active': True, 'channel': request['_channel'],
                                           'tensor': None, 'sequence': 0}
                            if native is not None:
                                owners[key]['nativeId'] = native.next_identity()
                            updateStats(models = len(models))
                        updateMemory()
                        reply(request, result = metadata)
                elif operation == 'forward':
                    with lock:
                        owner = owners.get(key)
                        if owner is None:
                            reply(request, error = 'Inference owner must be reloaded', resync = True)
                            continue
                        model = models[owner['modelKey']]
                    device = 'cuda' if model['device'].startswith('cuda') else 'cpu'
                    try:
                        execution[device].put_nowait((request, owner, model))
                    except queue.Full:
                        reply(request, error = 'Inference execution queue is full')
                elif operation == 'release':
                    with lock:
                        removeOwner(key)
                    reply(request, result = True)
                elif operation == 'disconnect':
                    with lock:
                        for owned in [item for item in owners if item[0] == request['client']]:
                            removeOwner(owned)
                    reply(request, result = True)
                else:
                    raise ValueError('Unsupported inference operation')
            except Exception as error:
                with statsLock:
                    stats[10] += 1
                reply(request, error = type(error).__name__ + ': ' + str(error))
            finally:
                data = model = owner = existing = metadata = request = nativeData = None
    finally:
        stop.set()
        if queueMode:
            for channel in execution.values():
                channel.close()
        listener.close()
        for thread in threads:
            thread.join(timeout = 1)
        owners.clear()
        models.clear()
        if native is not None:
            native.close()
        if native_pid is not None:
            native_pid.value = 0
