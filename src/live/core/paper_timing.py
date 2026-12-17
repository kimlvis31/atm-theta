"""Bounded scalar-only checkpoints for the three virtual paper accounts."""
from collections import OrderedDict
import json
import time
from common.logs.logger import getLogger

_LOGGER = getLogger(__name__)


def _isolated(function):
    def checkpoint(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception:
            # A diagnostic failure must never change strategy or account handling.
            try:
                _LOGGER.exception("PaperDecisionTiming checkpoint failed: %s", function.__name__)
            except Exception:
                pass
            return None
    return checkpoint

ROW_FIELDS = ('symbol', 'openTime', 'sampled', 'tmToQueue_ns', 'timerWait_ns',
              'timerLate_ns', 'priorAccounts_ns', 'snapshot_ns', 'update_ns',
              'handleToPop_ns', 'popToStrategy_ns', 'strategy_ns', 'total_ns')

_LIMIT = 4096
_received = OrderedDict()
_queued = OrderedDict()
_rounds = {}


@_isolated
def receive(analysis, symbol, received_ns, sampled):
    _received[id(analysis)] = (symbol, analysis['OPENTIME'], received_ns, sampled)
    while len(_received) > _LIMIT:
        _received.popitem(last=False)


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
    while len(_queued) > _LIMIT:
        _queued.popitem(last=False)


@_isolated
def reset(account, symbol):
    for key in tuple(_queued):
        if key[:2] == (account, symbol):
            del _queued[key]


@_isolated
def begin(account, deadline, started, snapshot, previous):
    _rounds[account] = {'deadline': int(deadline), 'started': started,
                        'snapshot': snapshot, 'previous': tuple(previous), 'rows': []}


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
        return None
    return (row, state, time.perf_counter_ns())


@_isolated
def decision(checkpoint, strategy_start, strategy_end):
    if checkpoint is None:
        return
    row, state, popped = checkpoint
    symbol, opened, received, sampled, queued = row
    deadline, started = state['deadline'], state['started']
    # The queue may have arrived after this timer round began. Such an event
    # has no valid sequential timer attribution and is deliberately unmeasured.
    if not received <= queued <= started <= state['snapshot'] <= state['update'] <= state['handling'] <= popped <= strategy_start <= strategy_end:
        return
    before_due = max(0, min(deadline, started) - queued)
    after_due = started - queued - before_due
    state['rows'].append((symbol, opened, sampled,
                          queued-received, before_due, after_due, state['snapshot']-started,
                          state['update']-state['snapshot'], state['handling']-state['update'],
                          popped-state['handling'], strategy_start-popped,
                          strategy_end-strategy_start, strategy_end-received))


@_isolated
def end(account):
    state = _rounds.pop(account, None)
    if state is None or not state['rows']:
        return None
    payload = {'version': 1, 'unit': 'ns', 'priorAccount_ns': state['previous'],
               'priorAccountsOther_ns': state['snapshot']-state['started']-
                                        sum(elapsed for _, elapsed in state['previous']),
               'rows': state['rows']}
    return 'PaperDecisionTiming account=' + account + ' data=' + json.dumps(payload, separators=(',', ':'))
