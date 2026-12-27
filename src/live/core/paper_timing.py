"""Bounded account checkpoints, with the historical paper log kept readable."""
from collections import OrderedDict
import math
import json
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
_omissions = {}
OMISSION_REASONS = ('missing_configuration', 'expired_missing_close', 'expired_price', 'expired_time',
                    'missing_timing', 'missing_round', 'queued_after_round_start', 'invalid_chronology',
                    'missing_price', 'missing_server_input', 'account_stopped', 'position_stopped')
OMISSION_FIELDS = ('deviation', 'delay_ms', 'queued_after_start_ms')
_EVIDENCE_LIMIT = 8


@_isolated
def skip(account, symbol, opened, reason, **details):
    if reason not in OMISSION_REASONS:
        return
    if diagnostics.enabled():
        diagnostics.observe('decision_skipped', trace=diagnostics.trace_id(symbol, opened), symbol=symbol, reason=reason)
    if not _rounds.get(account, {}).get('legacy', account in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')):
        return
    state = _omissions.setdefault(account, {'counts': {}, 'evidence': [], 'omitted': 0})
    state['counts'][reason] = state['counts'].get(reason, 0)+1
    if len(state['evidence']) >= _EVIDENCE_LIMIT:
        state['omitted'] += 1
        return
    row = {'symbol': symbol, 'openTime': opened, 'reason': reason}
    for name in OMISSION_FIELDS:
        value = details.get(name)
        if type(value) in (int, float) and math.isfinite(value):
            row[name] = value
    state['evidence'].append(row)


@_isolated
def receive(analysis, symbol, received_ns, sampled, code=None):
    trace = diagnostics.trace_id(symbol, analysis['OPENTIME'], code) if diagnostics.enabled() else None
    _received[id(analysis)] = (symbol, analysis['OPENTIME'], received_ns, sampled, trace)
    while len(_received) > _LIMIT:
        _received.popitem(last=False)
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
    while len(_queued) > _LIMIT:
        _queued.popitem(last=False)


@_isolated
def reset(account, symbol):
    for key in tuple(_queued):
        if key[:2] == (account, symbol):
            del _queued[key]


@_isolated
def begin(account, deadline, started, snapshot, previous, legacy=None):
    if legacy is None:
        legacy = account in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')
    _rounds[account] = {'deadline': int(deadline), 'started': started,
                        'snapshot': snapshot, 'previous': tuple(previous), 'rows': [], 'legacy': legacy}


def has_round(account):
    return account in _rounds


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
    legacy = state.get('legacy', False)
    total = strategy_end-received
    if diagnostic:
        trace = trace or diagnostics.trace_id(symbol, opened)
        # TM receipt and these checkpoints share the process monotonic clock.
        # Real account updates are event-driven: do not invent a timer wait.
        if not sampled and not legacy:
            if total >= 0:
                diagnostics.observe('tm_to_decision_ms', total/1e6, trace=trace, symbol=symbol)
            return
    deadline, started = state['deadline'], state['started']
    # The queue may have arrived after this timer round began. Such an event
    # has no valid sequential timer attribution and is deliberately unmeasured.
    if not received <= queued <= started <= state['snapshot'] <= state['update'] <= state['handling'] <= popped <= strategy_start <= strategy_end:
        if diagnostic and total >= 0:
            diagnostics.observe('tm_to_decision_ms', total/1e6, trace=trace, symbol=symbol)
        reason = 'queued_after_round_start' if queued > started else 'invalid_chronology'
        skip(account, symbol, opened, reason, queued_after_start_ms=max(0, queued-started)/1e6)
        return
    before_due = max(0, min(deadline, started) - queued)
    after_due = started - queued - before_due
    if diagnostic:
        if sampled:
            diagnostics.observe_many(('tm_to_decision_ms', 'tm_to_queue_ms', 'queue_to_decision_ms',
                                      'account_timer_wait_ms', 'account_timer_late_ms', 'account_prior_updates_ms',
                                      'account_snapshot_preprocess_ms', 'account_update_to_handling_ms'),
                                     (total/1e6, (queued-received)/1e6, (strategy_start-queued)/1e6,
                                      before_due/1e6, after_due/1e6, (state['snapshot']-started)/1e6,
                                      (state['update']-state['snapshot'])/1e6, (state['handling']-state['update'])/1e6),
                                     trace=trace, symbol=symbol)
        else:
            diagnostics.observe('tm_to_decision_ms', total/1e6, trace=trace, symbol=symbol)
        if not legacy:
            return
    state['rows'].append((symbol, opened, sampled,
                          queued-received, before_due, after_due, state['snapshot']-started,
                          state['update']-state['snapshot'], state['handling']-state['update'],
                          popped-state['handling'], strategy_start-popped,
                          strategy_end-strategy_start, strategy_end-received))


@_isolated
def end(account):
    state = _rounds.pop(account, None)
    if state is None:
        return None
    omissions = _omissions.pop(account, None)
    if diagnostics.enabled():
        diagnostics.observe('account_update_round_ms', (time.perf_counter_ns()-state['snapshot'])/1e6)
        if not state.get('legacy', False):
            return None
    if not state['rows'] and omissions is None:
        return None
    payload = {'version': 1, 'unit': 'ns', 'priorAccount_ns': state['previous'],
               'priorAccountsOther_ns': state['snapshot']-state['started']-
                                        sum(elapsed for _, elapsed in state['previous']),
               'rows': state['rows']}
    if omissions is not None:
        payload['omissions'] = omissions
    return 'PaperDecisionTiming account=' + account + ' data=' + json.dumps(payload, separators=(',', ':'))
