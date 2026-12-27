"""Bounded, optional diagnostics; calls are safe before a collector is attached.

Only numeric observations and explicitly allowed categorical metadata are retained.
Elapsed values must be measured with ``time.monotonic()`` / ``perf_counter()`` by
the caller. Names ending in ``_ms`` or ``_s`` identify latency measurements.
"""
import hashlib

from .producer import attach, channel, detach, enabled, evidence, incident, observe, observe_many, option, recover, status
from .runtime import start
from .inspection import inspect
from .settings import defaultSettings


def trace_id(symbol, openTime, analysis = None):
    """Opaque, stable correlation key; the source values are never recorded."""
    source = str(symbol) + '\0' + str(openTime)
    if analysis is not None:
        source += '\0' + str(analysis)
    return hashlib.blake2s(source.encode('utf-8'),
                           digest_size = 12).hexdigest()


__all__ = ['observe', 'observe_many', 'incident', 'recover', 'evidence', 'status', 'enabled', 'trace_id', 'start',
           'attach', 'channel', 'detach', 'option', 'inspect', 'defaultSettings']
