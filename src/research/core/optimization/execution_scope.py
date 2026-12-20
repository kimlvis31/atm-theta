"""Explicit job-owned CUDA streams; no process-wide or cross-thread pool."""
from contextlib import contextmanager
import os
import threading

from ..simulation.gpu.runtime import context_identity


class ExecutionScope:
    """Reuse two streams per role only across sequential calls in this scope.

    A scope binds lazily to one process/thread/device/context. Separate active
    jobs need separate scopes. Preparation may nest inside evaluation, but two
    owners cannot concurrently borrow the same role, including via callbacks.
    Neither this object nor its pools retain candidate or analysis tensors.
    """
    def __init__(self):
        self._identity = None
        self._lock = threading.Lock()
        self._active, self._pools, self._ready = {}, {}, {}

    def _validate(self, device):
        identity = os.getpid(),threading.current_thread(),context_identity(device)
        with self._lock:
            if self._identity is None:
                self._identity = identity
            elif self._identity != identity:
                raise RuntimeError('CUDA execution scope cannot change process, thread, device or context.')

    @contextmanager
    def use(self, role, owner, device):
        import torch
        if role not in ('preparation','evaluation'):
            raise ValueError('Unknown CUDA execution role.')
        self._validate(device)
        with self._lock:
            if role in self._active:
                raise RuntimeError('CUDA execution scope role is already active; use an independent job scope.')
            self._active[role] = owner
        try:
            caller = torch.cuda.current_stream(device)
            ready = self._ready.get(role)
            if ready is not None:
                caller.wait_event(ready)
            try:
                yield self
            except BaseException as error:
                # Workers join the caller on success and drain on failure.
                try:
                    caller.synchronize()
                except Exception as cleanup_error:
                    if hasattr(error,'add_note'):
                        error.add_note('CUDA execution scope cleanup failed: '+str(cleanup_error))
                raise
            if role not in self._ready:
                self._ready[role] = torch.cuda.Event()
            self._ready[role].record(caller)
        finally:
            with self._lock:
                self._active.pop(role,None)

    def streams(self, role, owner, device):
        import torch
        self._validate(device)
        with self._lock:
            if self._active.get(role) is not owner:
                raise RuntimeError('CUDA streams require an active execution scope role.')
            if role not in self._pools:
                self._pools[role] = tuple(torch.cuda.Stream(device=device) for _ in range(2))
            return self._pools[role]
