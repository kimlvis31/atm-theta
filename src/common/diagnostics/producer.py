"""Process-local bounded aggregation with nonblocking collector delivery."""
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


def _name(value):
    return value if isinstance(value, str) and _NAME.fullmatch(value) else None


def _tags(tags):
    # No arbitrary payloads, exception messages, account/order IDs, or keys.
    result = {key: value for key, value in tags.items() if key in _TAGS
            and ((isinstance(value, str) and _name(value) is not None)
                 or (type(value) in (int, float) and math.isfinite(value))
                 or type(value) is bool)}
    symbol = tags.get('symbol')
    if isinstance(symbol, str) and re.fullmatch(r'[A-Z0-9]{2,20}(?:/[A-Z0-9]{2,12})?(?::[A-Z0-9]{2,12})?', symbol):
        result['symbol'] = symbol
    return result


def _eventKey(name, trace, tags):
    identity = tuple((key, tags[key]) for key in ('symbol', 'worker', 'component', 'stage', 'category', 'device', 'backend')
                     if key in tags)
    return name, trace, identity


class _Aggregate:
    def __init__(self, capacity):
        self.count = 0
        self.total = 0.0
        self.maximum = None
        self.samples = []
        self.capacity = capacity

    def add(self, value):
        self.count += 1
        self.total += value
        self.maximum = value if self.maximum is None else max(self.maximum, value)
        # Deterministic reservoir sampling, independent of global random state.
        if len(self.samples) < self.capacity:
            self.samples.append(value)
        else:
            index = ((self.count * 2654435761) & 0xffffffff) % self.count
            if index < self.capacity:
                self.samples[index] = value

    def summary(self, elapsed):
        values = sorted(self.samples)
        def percentile(fraction):
            return values[max(0, math.ceil(len(values) * fraction) - 1)] if values else None
        return {'count': self.count, 'sum': self.total, 'avg': self.total / self.count,
                'p95': percentile(.95), 'p99': percentile(.99), 'max': self.maximum,
                'throughput_s': self.count / max(elapsed, .000001),
                'sampleCount': len(values), 'percentilesApproximate': self.count > len(values)}


class _Producer:
    def __init__(self, channel, name):
        self.channel = channel
        self.name = _name(name) or 'WORKER'
        self.pid = os.getpid()
        self.instance = uuid.uuid4().hex[:12]
        with channel.slots.get_lock():
            available = [index for index in range(len(channel.received))
                         if not channel.inUse[index] and not channel.unsaved[index]]
            if not available:
                raise RuntimeError('diagnostics producer capacity exceeded')
            self.slot = available[0]
            channel.inUse[self.slot] = 1
            channel.received[self.slot] = channel.saved[self.slot] = 0
            channel.slots.value += 1
        self.sequence = 0
        self.closed = False
        self.settings = channel.settings
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.series = {}
        self.recent = deque(maxlen = self.settings['recentEvents'])
        self.events = {}
        self.dropped = 0
        self.totalDropped = 0
        self.since = time.monotonic()
        self.utcSince = time.time()
        self._send({'kind': 'register'})
        self.thread = threading.Thread(target = self._run, name = 'DiagnosticsProducer', daemon = True)
        self.thread.start()
        # Runs before multiprocessing Queue's normal feeder join finalizer.
        self.finalizer = Finalize(self, self.close, exitpriority = 20)

    def _send(self, packet):
        self.sequence += 1
        packet.update({'pid': self.pid, 'process': self.name, 'instance': self.instance,
                       'utc': time.time(), 'slot': self.slot, 'sequence': self.sequence})
        try:
            if packet.get('final'):
                self.channel.queue.put(packet, timeout = min(.5, self.settings['shutdownTimeout_s']))
            else:
                self.channel.queue.put_nowait(packet)
            return True
        except (queue.Full, OSError, ValueError, EOFError):
            self.dropped += 1
            self.totalDropped += 1
            return False

    def observe(self, name, value, trace, tags):
        if not self.lock.acquire(False):
            self.dropped += 1
            self.totalDropped += 1
            return
        try:
            key = (name, tuple(sorted(tags.items())))
            aggregate = self.series.get(key)
            if aggregate is None:
                if len(self.series) >= self.settings['maxSeries']:
                    self.dropped += 1
                    self.totalDropped += 1
                    return
                aggregate = self.series[key] = _Aggregate(self.settings['samplesPerSeries'])
            aggregate.add(value)
            if self.recent.maxlen:
                self.recent.append({'name': name, 'value': value, 'trace': trace,
                                    'tags': tags, 'utc': time.time()})
        finally:
            self.lock.release()

    def event(self, kind, name, trace, tags):
        if not self.lock.acquire(False):
            self.dropped += 1
            self.totalDropped += 1
            return
        try:
            key = _eventKey(name, trace, tags)
            now = time.monotonic()
            repeated = self.events.get(key)
            repeatCount = 1
            if kind == 'incident':
                if repeated is not None:
                    repeated[1] += 1
                    if now - repeated[0] < self.settings['summaryInterval_s']:
                        return
                    repeatCount = repeated[1]
                    repeated[:] = [now, 0]
                elif len(self.events) < 256:
                    self.events[key] = [now, 0]
            else:
                if repeated is None:
                    return
                repeatCount = repeated[1]
                self.events.pop(key, None)
            self._send({'kind': kind, 'name': name, 'trace': trace, 'tags': tags,
                        'eventId': uuid.uuid4().hex, 'monotonic': time.monotonic(),
                        'repeatCount': repeatCount,
                        'recent': list(self.recent) if kind == 'incident' and self.settings['detailedRecords'] else []})
        finally:
            self.lock.release()

    def flush(self, final = False):
        with self.lock:
            now = time.monotonic()
            elapsed = max(0, now - self.since)
            metrics = [{'name': key[0], 'tags': dict(key[1]), **value.summary(elapsed)}
                       for key, value in self.series.items()]
            dropped = self.dropped
            packet = {'kind': 'summary', 'start': self.utcSince, 'elapsed_s': elapsed,
                      'metrics': metrics, 'dropped': dropped, 'totalDropped': self.totalDropped,
                      'final': final}
            # A full summary is deliberately discarded when the queue is full.
            # Count every affected observation so the next successful window exposes the gap.
            self.series = {}
            self.since, self.utcSince = now, time.time()
            self.dropped = 0
            delivered = self._send(packet)
            if not delivered:
                lost = dropped + sum(item['count'] for item in metrics)
                self.dropped += lost
                self.totalDropped += sum(item['count'] for item in metrics)
            return self.sequence if delivered else None

    def _run(self):
        while not self.stop.wait(self.settings['summaryInterval_s']):
            try:
                self.flush()
            except Exception:
                self.dropped += 1
                self.totalDropped += 1

    def close(self):
        if self.closed:
            return not self.channel.unsaved[self.slot]
        self.closed = True
        self.stop.set()
        self.thread.join(timeout = .2)
        sequence = self.flush(final = True)
        deadline = time.monotonic() + self.settings['shutdownTimeout_s']
        while sequence is not None and time.monotonic() < deadline:
            if self.channel.saved[self.slot] >= sequence:
                self.channel.inUse[self.slot] = 0
                if hasattr(self, 'finalizer'):
                    self.finalizer.cancel()
                return True
            if self.channel.state.value < 0 or self.channel.received[self.slot] >= sequence:
                break
            time.sleep(.01)
        self.channel.unsaved[self.slot] = 1
        # Abnormal only: collector is dead, failed, full, or did not confirm disk flush.
        self.channel.queue.cancel_join_thread()
        if hasattr(self, 'finalizer'):
            self.finalizer.cancel()
        return False


def enabled():
    producer = _producer
    return bool(producer is not None and producer.pid == os.getpid()
                and producer.channel.state.value == 1)


def attach(channel, name):
    global _producer
    detach()
    if channel is None or not channel.settings.get('enabled', True):
        return
    try:
        _producer = _Producer(channel, name)
    except Exception:
        with channel.attachFailures.get_lock():
            channel.attachFailures.value += 1
        _producer = None


def detach():
    global _producer
    producer, _producer = _producer, None
    if producer is not None and producer.pid == os.getpid():
        try:
            return producer.close()
        except Exception:
            return False
    return True


def channel():
    return _producer.channel if _producer is not None and _producer.pid == os.getpid() else None


def option(name, default = False):
    current = channel()
    return bool(current.settings.get(name, default)) if current is not None else bool(default)


def observe(name, value = 1, *, trace = None, **tags):
    if not enabled() or _name(name) is None or type(value) not in (int, float):
        return
    try:
        value = float(value)
        if math.isfinite(value) and abs(value) <= 1e100:
            _producer.observe(name, value, trace if isinstance(trace, str) and _TRACE.fullmatch(trace) else None,
                              _tags(tags))
    except Exception:
        pass


def _event(kind, name, trace, tags):
    if not enabled() or _name(name) is None:
        return
    try:
        _producer.event(kind, name, trace if isinstance(trace, str) and _TRACE.fullmatch(trace) else None,
                        _tags(tags))
    except Exception:
        pass


def incident(name, *, trace = None, **tags):
    _event('incident', name, trace, tags)


def recover(name, *, trace = None, **tags):
    _event('recovery', name, trace, tags)
