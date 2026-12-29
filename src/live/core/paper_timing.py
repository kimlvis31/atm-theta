"""Diagnostic account checkpoints retained until their owning lifecycle ends."""
from collections import OrderedDict
import math
import time
from common.logs.logger import getLogger
from common import diagnostics

_LOGGER = getLogger(__name__)


def _isolated(function):
    def checkpoint(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception:
            # A diagnostic failure must never change strategy or account handling.
            try:
                _LOGGER.exception("Decision timing checkpoint failed: %s", function.__name__)
            except Exception:
                pass
            return None
    return checkpoint

_received = OrderedDict()
_queued = OrderedDict()
_rounds = {}
_MAX_AGE_NS = 24 * 60 * 60 * 1000000000
_cleanup_due_ns = 0
OMISSION_REASONS = ('missing_configuration', 'expired_missing_close', 'expired_price', 'expired_time',
                    'missing_timing', 'missing_round', 'queued_after_round_start', 'invalid_chronology',
                    'missing_price', 'missing_server_input', 'account_stopped', 'position_stopped',
                    'configuration_mismatch')
OMISSION_FIELDS = ('currentPrice', 'closePrice', 'deviation', 'delay_ms', 'queued_after_start_ms', 'count')


def _expire(now):
    global _cleanup_due_ns
    if now < _cleanup_due_ns:
        return
    _cleanup_due_ns = now + 60000000000
    cutoff = now - _MAX_AGE_NS
    for key, row in tuple(_received.items()):
        if row[2] < cutoff:
            del _received[key]
    for key, row in tuple(_queued.items()):
        if row[-1] < cutoff:
            del _queued[key]
    for account, state in tuple(_rounds.items()):
        if state['started'] < cutoff:
            del _rounds[account]


@_isolated
def skip(account, symbol, opened, reason, **details):
    if reason not in OMISSION_REASONS:
        return
    row = {'symbol': symbol, 'openTime': opened, 'reason': reason}
    for name in OMISSION_FIELDS:
        value = details.get(name)
        if type(value) in (int, float) and math.isfinite(value):
            row[name] = value
    if diagnostics.enabled():
        trace = diagnostics.trace_id(symbol, opened)
        worker = 'a'+diagnostics.trace_id('account', account)
        diagnostics.observe('decision_skipped', trace=trace, worker=worker, symbol=symbol, reason=reason)
        diagnostics.evidence('decision_skipped', trace=trace, worker=worker, **row)


@_isolated
def slow(account, stage, elapsed_ns, before, after, count, symbol=None, max_ns=0):
    if diagnostics.enabled() and elapsed_ns >= 250000000:
        diagnostics.evidence(stage+'_slow', worker='a'+diagnostics.trace_id('account', account),
                             symbol=symbol, elapsed_ms=elapsed_ns/1e6, before=before,
                             after=after, count=count, max_ms=max_ns/1e6)


@_isolated
def receive(analysis, symbol, received_ns, sampled, code=None):
    _expire(received_ns)
    trace = diagnostics.trace_id(symbol, analysis['OPENTIME'], code) if diagnostics.enabled() else None
    _received[id(analysis)] = (symbol, analysis['OPENTIME'], received_ns, sampled, trace)
    return trace


@_isolated
def forget(analysis):
    _received.pop(id(analysis), None)


@_isolated
def enqueue(account, symbol, analysis):
    row = _received.get(id(analysis))
    if row is None or row[:2] != (symbol, analysis['OPENTIME']):
        return
    key = (account, symbol, id(analysis))
    _queued[key] = (*row, time.perf_counter_ns())


@_isolated
def reset(account, symbol=None):
    for key in tuple(_queued):
        if key[0] == account and (symbol is None or key[1] == symbol):
            del _queued[key]
    if symbol is None:
        _rounds.pop(account, None)


@_isolated
def begin(account, deadline, started, snapshot, previous, timer=True):
    _expire(started)
    _rounds[account] = {'deadline': int(deadline), 'started': started,
                        'snapshot': snapshot, 'previous': tuple(previous),
                        'timer': timer}


def has_round(account):
    return account in _rounds


def _worker(account, state):
    worker = state.get('worker')
    if worker is None:
        worker = 'a'+diagnostics.trace_id('account', account)
        state['worker'] = worker
    return worker


@_isolated
def update(account):
    state = _rounds.get(account)
    if state is not None:
        state['update'] = time.perf_counter_ns()


@_isolated
def handling(account):
    state = _rounds.get(account)
    if state is not None:
        state['handling'] = time.perf_counter_ns()


@_isolated
def take(account, symbol, analysis):
    row = _queued.pop((account, symbol, id(analysis)), None)
    state = _rounds.get(account)
    if row is None or state is None or row[:2] != (symbol, analysis['OPENTIME']):
        skip(account, symbol, analysis['OPENTIME'], 'missing_round' if state is None else 'missing_timing')
        return None
    return (row, state, time.perf_counter_ns(), account)


@_isolated
def decision(checkpoint, strategy_start, strategy_end):
    if checkpoint is None:
        return
    row, state, popped, account = checkpoint
    symbol, opened, received, sampled, trace, queued = row
    diagnostic = diagnostics.enabled()
    total = strategy_end-received
    if diagnostic:
        trace = trace or diagnostics.trace_id(symbol, opened)
    tags = {'trace': trace, 'symbol': symbol, 'worker': _worker(account, state)} if diagnostic else {}
    deadline, started = state['deadline'], state['started']
    # The queue may have arrived after this timer round began. Such an event
    # has no valid sequential timer attribution and is deliberately unmeasured.
    ordered = (received <= queued <= popped <= strategy_start <= strategy_end and
               started <= state['snapshot'] <= state['update'] <= state['handling'] <= popped)
    if not ordered or state['timer'] and queued > started:
        if diagnostic and total >= 0:
            diagnostics.observe('tm_to_decision_ms', total/1e6, **tags)
        reason = 'queued_after_round_start' if state['timer'] and queued > started else 'invalid_chronology'
        skip(account, symbol, opened, reason, queued_after_start_ms=max(0, queued-started)/1e6)
        return
    before_due = max(0, min(deadline, started) - queued)
    after_due = started - queued - before_due
    if diagnostic:
        if sampled:
            diagnostics.observe_many(('tm_to_decision_ms', 'tm_to_queue_ms', 'queue_to_decision_ms',
                                      'account_wait_before_processing_ms', 'account_prior_updates_ms',
                                      'account_snapshot_preprocess_ms', 'account_update_to_handling_ms',
                                      'account_handling_to_pop_ms', 'account_pop_to_strategy_ms'),
                                     (total/1e6, (queued-received)/1e6, (strategy_start-queued)/1e6,
                                      max(0, started-queued)/1e6, (state['snapshot']-started)/1e6,
                                      (state['update']-state['snapshot'])/1e6, (state['handling']-state['update'])/1e6,
                                      (popped-state['handling'])/1e6, (strategy_start-popped)/1e6), **tags)
            if state['timer']:
                diagnostics.observe_many(('account_timer_wait_ms', 'account_timer_late_ms'),
                                         (before_due/1e6, after_due/1e6), **tags)
        else:
            diagnostics.observe('tm_to_decision_ms', total/1e6, **tags)


@_isolated
def end(account):
    state = _rounds.pop(account, None)
    if state is None:
        return None
    if diagnostics.enabled():
        diagnostics.observe('account_update_round_ms', (time.perf_counter_ns()-state['snapshot'])/1e6,
                            worker=_worker(account, state))
