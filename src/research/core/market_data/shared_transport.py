"""Bounded, consumer-owned shared slots for single Research GPU simulations.

The producer only attaches, writes and closes. The consumer copies the completed
slot before closing/unlinking it, so later analysis never references a mapping.
Normal queue responses remain the fallback and require no acknowledgement.
"""
from multiprocessing import shared_memory
from multiprocessing.util import Finalize
import secrets
import sys
import threading
import mmap
import warnings
import os

import numpy as np

from .array_transport import MarketArrays


_FORMAT = 'research-market-shared-v1'
_PREFIX = 'atm_research_'
_MAX_SLOT_BYTES = 32 * 1024 * 1024


def _allocate(name, size):
    """Reserve Linux tmpfs backing before any process touches the mapping.

    ftruncate alone can succeed on a full Docker /dev/shm and SIGBUS on write.
    fallocate reserves backing atomically; a failed/unsupported reservation uses
    the queue instead. Other POSIX layouts are deliberately queue-only.
    """
    if os.name == 'posix':
        if sys.platform != 'linux' or not hasattr(os, 'posix_fallocate'):
            raise OSError('Research shared market transport is unsupported on this POSIX platform')
        capacity = os.statvfs('/dev/shm')
        if capacity.f_bavail * capacity.f_frsize < size + 1024 * 1024:
            raise OSError('Insufficient /dev/shm capacity for Research market slot')
    memory = shared_memory.SharedMemory(name = name, create = True, size = size)
    try:
        if os.name == 'posix':
            descriptor = os.open('/dev/shm/' + memory.name, os.O_RDWR | os.O_NOFOLLOW)
            try:
                os.posix_fallocate(descriptor, 0, size)
            finally:
                os.close(descriptor)
        return memory
    except BaseException:
        _close(memory)
        raise


def _layout(descriptor):
    if not isinstance(descriptor, dict) or set(descriptor) != {'format', 'name', 'count', 'columns', 'size'}:
        raise ValueError('Invalid Research shared market descriptor')
    name = descriptor['name']
    suffix = name[len(_PREFIX):] if isinstance(name, str) and name.startswith(_PREFIX) else ''
    if descriptor['format'] != _FORMAT or len(suffix) != 32 or any(c not in '0123456789abcdef' for c in suffix):
        raise ValueError('Invalid Research shared market name')
    count, columns, size = (descriptor[key] for key in ('count', 'columns', 'size'))
    if any(type(value) is not int for value in (count, columns, size)):
        raise ValueError('Shared market dimensions must be integers')
    expected = count * (columns + 1) * 8
    if count <= 0 or not 4 <= columns <= 32 or size != expected or not 0 < size <= _MAX_SLOT_BYTES:
        raise ValueError('Shared market dimensions exceed slot bounds')
    return count, columns, size


def _close(memory):
    try:
        memory.close()
    finally:
        try:
            memory.unlink()
        except FileNotFoundError:
            pass


def _close_slots(slots, lock):
    with lock:
        memories = [item[0] for item in slots.values()]
        slots.clear()
    for memory in memories:
        try:
            _close(memory)
        except (OSError, BufferError) as error:
            warnings.warn('Research shared market slot cleanup failed: ' + str(error), RuntimeWarning)


def write_shared(payload, descriptor):
    """Write exact arrays; never unlink a slot owned by another process.

    Callers retain the original payload and send it normally on any failure.
    Python 3.13+ avoids consumer attachment tracking; older multiprocessing
    family members share their resource tracker. No private tracker API is used.
    """
    count, columns, size = _layout(descriptor)
    timestamps, values = payload['timestamps'], payload['values']
    if (payload.get('format') != 'research-market-arrays-v1' or
            timestamps.dtype != np.int64 or timestamps.shape != (count,) or
            values.dtype != np.float64 or values.shape != (count, columns)):
        raise ValueError('Shared market payload does not match its reserved slot')
    options = {'track': False} if sys.version_info >= (3, 13) else {}
    memory = shared_memory.SharedMemory(name = descriptor['name'], create = False, **options)
    try:
        # Windows may report the mapped region rounded to an OS allocation
        # boundary when attaching. The array views still cover exactly size.
        maximum = ((size + mmap.ALLOCATIONGRANULARITY - 1) // mmap.ALLOCATIONGRANULARITY * mmap.ALLOCATIONGRANULARITY
                   if sys.platform == 'win32' else size)
        if not size <= memory.size <= maximum:
            raise ValueError('Shared market mapping size mismatch')
        # Views live only inside each assignment, never beyond close().
        np.ndarray((count,), dtype = np.int64, buffer = memory.buf)[:] = timestamps
        np.ndarray((count, columns), dtype = np.float64, buffer = memory.buf, offset = count * 8)[:] = values
    finally:
        memory.close()
    return dict(descriptor)


class SharedMarketSlots:
    """Own at most 16 outstanding slots / 128 MiB, including all symbols."""
    def __init__(self, max_slots = 16, max_bytes = 128 * 1024 * 1024):
        self.max_slots, self.max_bytes = max_slots, max_bytes
        self._slots, self._lock = {}, threading.RLock()
        self._closed = False
        self._stats = dict(shared_responses = 0, queue_responses = 0, allocation_failures = 0,
                           receive_failures = 0, shared_bytes = 0, peak_bytes = 0)
        # Callback arguments do not retain self; GC and multiprocessing's normal
        # process exit both release abandoned requests, even without a reply.
        self._finalizer = Finalize(self, _close_slots, (self._slots, self._lock), exitpriority = 10)

    def reserve(self, count, columns):
        descriptor = dict(format = _FORMAT, name = _PREFIX + secrets.token_hex(16),
                          count = count, columns = columns, size = count * (columns + 1) * 8)
        try:
            _layout(descriptor)
            with self._lock:
                used = sum(item[1]['size'] for item in self._slots.values())
                if self._closed or len(self._slots) >= self.max_slots or used + descriptor['size'] > self.max_bytes:
                    self._stats['allocation_failures'] += 1
                    return None
                memory = _allocate(descriptor['name'], descriptor['size'])
                try:
                    self._slots[memory.name] = (memory, dict(descriptor))
                    self._stats['peak_bytes'] = max(self._stats['peak_bytes'], used + descriptor['size'])
                except BaseException:
                    self._slots.pop(memory.name, None)
                    _close(memory)
                    raise
                return descriptor
        except (OSError, ValueError, TypeError, MemoryError):
            with self._lock:
                self._stats['allocation_failures'] += 1
            return None

    def receive(self, descriptor, payload):
        """Return independent arrays and release the slot, including failures."""
        try:
            if not isinstance(payload, dict) or payload.get('format') != _FORMAT:
                with self._lock:
                    self._stats['queue_responses'] += 1
                return payload
            with self._lock:
                count, columns, size = _layout(payload)
                if descriptor != payload or descriptor['name'] not in self._slots:
                    raise ValueError('Shared market response does not belong to this request')
                memory, reserved = self._slots[descriptor['name']]
                if payload != reserved or memory.size != size:
                    raise ValueError('Shared market response mapping changed')
                timestamps = np.ndarray((count,), dtype = np.int64, buffer = memory.buf).copy()
                values = np.ndarray((count, columns), dtype = np.float64, buffer = memory.buf, offset = count * 8).copy()
                self._stats['shared_responses'] += 1
                self._stats['shared_bytes'] += size
            return MarketArrays(format = 'research-market-arrays-v1', timestamps = timestamps, values = values)
        except Exception:
            with self._lock:
                self._stats['receive_failures'] += 1
            raise
        finally:
            self.release(descriptor)

    def release(self, descriptor):
        if descriptor is None:
            return
        with self._lock:
            item = self._slots.pop(descriptor.get('name'), None)
        if item is not None:
            _close(item[0])

    def close(self):
        with self._lock:
            self._closed = True
        self._finalizer()

    def stats(self):
        with self._lock:
            return dict(self._stats, active_slots = len(self._slots),
                        active_bytes = sum(item[1]['size'] for item in self._slots.values()))


class ArrayFetchHandler:
    """Research-only extension of the existing request's three arguments."""
    def __init__(self, ipcA, executionThread, executorProvider, fetchFunction, onError, canSubmit):
        self.ipc, self.executor, self.fetch = ipcA, executorProvider, fetchFunction
        self.on_error, self.can_submit = onError, canSubmit
        ipcA.addFARHandler('fetchMarketDataArrays', self._request,
                          executionThread = executionThread, immediateResponse = False)

    def _request(self, requester, requestID, symbol, target, fetchRange, shared = None):
        if self.can_submit():
            self.executor().submit(self._execute, requester, requestID, symbol, target, fetchRange, shared)

    def _execute(self, requester, requestID, symbol, target, fetchRange, shared):
        try:
            result = self.fetch(symbol, target, fetchRange, shared = shared)
        except Exception as error:
            self.on_error(error)
            result = {'result': 'UEO', 'data': None}
        self.ipc.sendFARR(targetProcess = requester, functionResult = result, requestID = requestID, complete = True)
