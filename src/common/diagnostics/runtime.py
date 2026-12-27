"""MAIN-owned spawn collector, bounded shutdown, and observable failure state."""
from dataclasses import dataclass
import multiprocessing
from pathlib import Path
import queue
import sys
import threading
import time

from .settings import normalize


_FINAL_FAILURES = {1: 'final_envelope_not_queued', 2: 'collector_failed',
                   3: 'storage_ack_missing', 4: 'final_ack_timeout', 5: 'final_flush_failed'}


@dataclass
class Channel:
    queue: object
    settings: dict
    state: object
    slots: object
    attachFailures: object
    inUse: object
    received: object
    saved: object
    unsaved: object
    storageDropped: object
    shutdownAck: object
    finalFailures: object = None


class Controller:
    def __init__(self, channel = None, process = None):
        self.channel = channel
        self.process = process
        self.closed = False
        self.complete = channel is None
        self.failure = None
        self._lastPoll = 0
        self._reported = None

    @property
    def status(self):
        channel = self.channel
        codes = getattr(channel, 'finalFailures', None) if channel else None
        return {'enabled': channel is not None, 'alive': bool(self.process and self.process.is_alive()),
                'pid': self.process.pid if self.process else None,
                'exitcode': self.process.exitcode if self.process else None,
                'state': channel.state.value if channel else 0,
                'storageDropped': channel.storageDropped.value if channel else 0,
                'unsavedProducers': sum(channel.unsaved) if channel else 0,
                'finalFailures': {str(index): _FINAL_FAILURES.get(code, 'unconfirmed')
                                  for index, code in enumerate(codes) if code} if codes is not None else {},
                'attachFailures': channel.attachFailures.value if channel else 0,
                'activeProducers': sum(channel.inUse) if channel else 0,
                'shutdownAcknowledged': bool(channel and channel.shutdownAck.is_set()),
                'closed': self.closed, 'complete': self.complete, 'failure': self.failure}

    def poll(self, notify = None):
        if self.channel is None or self.closed or time.monotonic() - self._lastPoll < 1:
            return
        self._lastPoll = time.monotonic()
        if self.process is not None and not self.process.is_alive():
            self.channel.state.value = -1
            self.failure = self.failure or 'collector_exited'
        warning = self.failure
        if self.channel.state.value < 0:
            warning = warning or 'collector_unavailable'
        elif self.channel.storageDropped.value:
            warning = 'storage_records_dropped'
        elif any(self.channel.unsaved):
            warning = 'producer_final_records_unconfirmed'
        if warning and warning != self._reported:
            self._reported = warning
            if notify is not None:
                notify(f'Diagnostics unavailable or incomplete: {warning}; business processing continues.')

    def close(self):
        if self.closed:
            return self.complete
        self.closed = True
        if self.channel is None:
            return self.complete
        from .producer import detach
        producerSaved = detach()
        timeout = self.channel.settings['shutdownTimeout_s']
        deadline = time.monotonic() + timeout
        try:
            if self.process and self.process.is_alive():
                self.channel.queue.put({'kind': 'shutdown'}, timeout = min(.5, timeout))
                self.channel.shutdownAck.wait(max(0, deadline - time.monotonic()))
                self.process.join(max(0, deadline - time.monotonic()))
            if self.process and self.process.is_alive():
                self.failure = 'shutdown_timeout'
                self.process.terminate()
                self.process.join(1)
                if self.process.is_alive() and hasattr(self.process, 'kill'):
                    self.process.kill()
                    self.process.join(1)
            self.complete = bool(producerSaved and self.channel.shutdownAck.is_set()
                                 and self.process and not self.process.is_alive()
                                 and self.process.exitcode == 0
                                 and not any(self.channel.unsaved)
                                 and not any(self.channel.inUse)
                                 and not self.channel.attachFailures.value
                                 and not self.channel.storageDropped.value)
            if not self.complete and self.failure is None:
                self.failure = 'final_records_unconfirmed'
        except (OSError, ValueError, queue.Full):
            self.failure = 'shutdown_transport_failure'
            self.complete = False
        finally:
            if self.process and self.process.is_alive():
                self.failure = self.failure or 'collector_still_alive'
                self.complete = False
                self.process.terminate()
                self.process.join(1)
                if self.process.is_alive() and hasattr(self.process, 'kill'):
                    self.process.kill()
                    self.process.join(1)
            self.channel.state.value = 2 if self.complete else -1
            if not self.complete:
                # Only a failed/aborted shutdown may discard a stuck feeder.
                self.channel.queue.cancel_join_thread()
            self.channel.queue.close()
            if self.complete:
                self.channel.queue.join_thread()
        return self.complete


def start(root, mode, settings = None):
    if mode not in ('live', 'research'):
        raise ValueError('diagnostics mode must be live or research')
    settings = normalize(settings)
    if not settings['enabled']:
        return Controller()
    try:
        context = multiprocessing.get_context('spawn')
        channel = _createChannel(context, settings)
    except Exception as error:
        controller = Controller()
        controller.complete = False
        controller.failure = 'ipc_allocation_' + type(error).__name__
        _notify('start_failed', type(error).__name__)
        return controller
    run = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + f'{time.time_ns() & ((1 << 48) - 1):012x}'
    controller = Controller(channel)
    try:
        process = context.Process(target = _collect, args = (str(Path(root).resolve()), mode, run, channel),
                                  name = 'DIAGNOSTICS', daemon = True)
        controller.process = process
        process.start()
        from .producer import attach
        attach(channel, 'MAIN')
    except Exception as error:
        channel.state.value = -1
        controller.failure = type(error).__name__
        # No exception message: operating system errors can contain private paths.
        _notify('start_failed', type(error).__name__)
    return controller


def _createChannel(context, settings):
    return Channel(context.Queue(maxsize = settings['queueSize']), settings,
                      context.Value('i', 0, lock = False), context.Value('i', 0),
                      context.Value('Q', 0),
                      context.Array('b', 256, lock = False),
                      context.Array('Q', 256, lock = False),
                      context.Array('Q', 256, lock = False),
                      context.Array('Q', 256, lock = False),
                      context.Value('Q', 0, lock = False), context.Event(),
                      context.Array('b', 256, lock = False))


def _notify(kind, error):
    try:
        sys.__stderr__.write(f'Diagnostics {kind}: {error}\n')
        sys.__stderr__.flush()
    except Exception:
        pass


class _ResourceWorker:
    """One bounded daemon scan; expensive OS/GPU calls never hold storage up."""
    def __init__(self, sampler):
        self.sampler = sampler
        self.requested = threading.Event()
        self.stopped = threading.Event()
        self.results = queue.Queue(maxsize=1)
        self.busy = False
        self.thread = threading.Thread(target=self._run, name='DiagnosticsResources', daemon=True)
        self.thread.start()

    def request(self):
        if self.busy or self.stopped.is_set():
            return False
        self.busy = True
        self.requested.set()
        return True

    def poll(self):
        try:
            result = self.results.get_nowait()
        except queue.Empty:
            return None
        self.busy = False
        return result

    def stop(self):
        self.stopped.set()
        self.requested.set()

    def _run(self):
        while True:
            self.requested.wait()
            self.requested.clear()
            if self.stopped.is_set():
                return
            try:
                result = self.sampler.sample()
            except Exception as error:
                result = dict(kind='resource', utc=time.time(), processes=[], system={}, gpus=[],
                    coverage=[dict(metric='resource_sampling', status='unavailable', reason=type(error).__name__)])
            if not self.stopped.is_set():
                self.results.put_nowait(result)


def _collect(root, mode, run, channel):
    from .sampler import ResourceSampler
    from .storage import Storage
    storage = None
    worker = None
    failed = False
    try:
        storage = Storage(root, mode, run, channel.settings)
        sampler = ResourceSampler(Path(root), channel.settings)
        worker = _ResourceWorker(sampler)
        channel.state.value = 1
        nextSample = time.monotonic()
        while True:
            try:
                packet = channel.queue.get(timeout = .25 if worker.busy else min(.25, max(.01, nextSample - time.monotonic())))
            except queue.Empty:
                packet = None
            if packet is not None:
                if packet.get('kind') == 'shutdown':
                    worker.stop()
                    completedResource = worker.poll()
                    if completedResource is not None:
                        if not storage.write(completedResource):
                            channel.storageDropped.value += 1
                    elif worker.busy:
                        if not storage.write(dict(kind='resource', utc=time.time(), processes=[], system={}, gpus=[],
                                coverage=[dict(metric='resource_sampling', status='unavailable', reason='scan_in_flight_at_shutdown')])):
                            channel.storageDropped.value += 1
                    active = [index for index, value in enumerate(channel.inUse) if value]
                    unsaved = [index for index, value in enumerate(channel.unsaved) if value]
                    codes = getattr(channel, 'finalFailures', None)
                    storage.finish(producerStatus = {
                        'confirmed': not active and not unsaved and not channel.attachFailures.value,
                        'activeSlots': active, 'unsavedSlots': unsaved,
                        'attachFailures': channel.attachFailures.value,
                        'finalFailures': {str(index): _FINAL_FAILURES.get(code, 'unconfirmed')
                                          for index, code in enumerate(codes) if code} if codes is not None else {}})
                    channel.storageDropped.value = max(channel.storageDropped.value, storage.dropped)
                    if not storage.dropped:
                        channel.shutdownAck.set()
                    break
                slot, sequence = packet.get('slot'), packet.get('sequence')
                sampler.register(packet)
                if sampler.incident(packet):
                    nextSample = min(nextSample, time.monotonic())
                saved = storage.write(packet)
                if not saved:
                    channel.storageDropped.value += 1
                channel.storageDropped.value = max(channel.storageDropped.value, storage.dropped)
                if type(slot) is int and 0 <= slot < 256 and type(sequence) is int:
                    if saved:
                        channel.saved[slot] = sequence
                    channel.received[slot] = sequence
            resource = worker.poll()
            if resource is not None:
                if not storage.write(resource):
                    channel.storageDropped.value += 1
                nextSample = time.monotonic() + resource.get('sampling', {}).get('nextInterval_s', channel.settings['resourceInterval_s'])
            if time.monotonic() >= nextSample:
                worker.request()
            storage.flush()
        channel.state.value = 2
    except BaseException as error:
        failed = True
        channel.state.value = -1
        _notify('collector_failed', type(error).__name__)
    finally:
        if worker is not None:
            worker.stop()
        if storage is not None:
            try:
                storage.finish(failed = failed)
            except Exception:
                channel.state.value = -1
        if failed:
            raise SystemExit(1)
