"""Explicitly selected measurement instructions; loading never enables orders.

The Live account supplies a fresh, account-wide ``_measurement_control`` in
the detached state for each evaluation. Missing control or approval is locked.
Equity, cadence, reconciliation and manual resume belong to that coordinator.
"""
import math
from collections.abc import Mapping

from common.trade_strat.strategy import TradingStrategy, TradeHandler


ANALYSIS_HISTORY_SIZE = 1
STRATEGY_ID = 'two_symbol_measurement'
SYMBOLS = ('XRPUSDT', 'RKLBUSDT')


class Strategy(TradingStrategy):
    contextScope = 'SYMBOL'

    def evaluate(self, context, configuration, state):
        control = state.pop('_measurement_control', None)
        parameters = configuration.get('strategyParams', {})
        if (parameters.get('enabled') is not True or not isinstance(control, Mapping)
                or control.get('enabled') is not True):
            state['lastReason'] = 'locked'
            return ()
        flags = ('state_known', 'risk_halted', 'cleanup_pending',
                 'entry_cancel_confirmed', 'fills_reconciled',
                 'new_entry_allowed', 'entry_due', 'clear_due')
        if (any(type(control.get(key)) is not bool for key in flags)
                or control.get('timestamp') != context.timestamp
                or not isinstance(control.get('session_id'), str)
                or not control['session_id']
                or type(control.get('round_trip_index')) is not int
                or control['round_trip_index'] < 0
                or type(control.get('position_revision')) is not int
                or control['position_revision'] < 0):
            state['lastReason'] = 'invalid_control'
            return ()
        if context.symbol not in SYMBOLS:
            raise ValueError('Measurement supports only XRPUSDT and RKLBUSDT')
        quantity = context.position.get('quantity')
        if type(quantity) not in (int, float) or not math.isfinite(quantity):
            raise ValueError('Measurement requires a finite position quantity')
        session = control['session_id']
        slot = control['round_trip_index']
        key = (session, slot)
        order = context.orders.get(context.symbol)
        closing = control['risk_halted'] or control['cleanup_pending'] or control['clear_due']
        if closing:
            # Cancel only our own non-reducing order, then wait for account-wide
            # cancellation and fill reconciliation before clearing any holdings.
            if order is not None:
                if (order.get('strategyID') == STRATEGY_ID
                        and order.get('reduceOnly') is False
                        and order.get('status') not in ('FILLED', 'CANCELED', 'REJECTED', 'EXPIRED')):
                    if state.get('cancelKey') != key:
                        side = order.get('side')
                        if side not in ('BUY', 'SELL'):
                            return ()
                        state.update(cancelKey = key, lastReason = 'cancel_entry')
                        return (TradeHandler('CANCEL', side, strategyID = STRATEGY_ID),)
                state['lastReason'] = 'await_order_confirmation'
                return ()
            if (not control['state_known'] or not control['entry_cancel_confirmed']
                    or not control['fills_reconciled']):
                state['lastReason'] = 'await_reconciliation'
                return ()
            clearKey = (session, slot, control['position_revision'], quantity)
            if quantity and state.get('clearKey') != clearKey:
                state.update(clearKey = clearKey, lastReason = 'clear_position')
                return (TradeHandler('CLEAR', 'SELL' if quantity > 0 else 'BUY',
                                     orderType = 'MARKET', reduceOnly = True,
                                     strategyID = STRATEGY_ID),)
            state['lastReason'] = 'cleanup_or_clear_wait'
            return ()
        if (not control['state_known'] or not control['fills_reconciled']
                or not control['entry_cancel_confirmed'] or order is not None
                or quantity != 0 or not control['new_entry_allowed']
                or not control['entry_due'] or SYMBOLS[slot % 2] != context.symbol
                or state.get('entryKey') == key):
            state['lastReason'] = 'entry_not_due_or_unconfirmed'
            return ()
        # Validate actual position constraints, not just requested settings.
        if (type(configuration.get('leverage')) not in (int, float)
                or configuration['leverage'] != 1
                or type(context.position.get('leverage')) not in (int, float)
                or context.position['leverage'] != 1
                or type(context.position.get('maxAllocatedBalance')) not in (int, float)
                or context.position['maxAllocatedBalance'] != 10):
            raise ValueError('Measurement requires leverage 1 and allocation cap 10')
        isolated = configuration.get('isolated')
        if (type(isolated) is not bool or type(context.position.get('isolated')) is not bool
                or context.position['isolated'] != isolated):
            raise ValueError('Measurement requires an explicit matching margin mode')
        mode = configuration.get('margin_mode', 'ISOLATED' if isolated else 'CROSSED')
        if mode != ('ISOLATED' if isolated else 'CROSSED'):
            raise ValueError('Measurement margin mode must match the position')
        expected = 'MARKET' if context.symbol == SYMBOLS[0] else 'ADAPTIVE'
        if (configuration.get('orderType') != expected
                or (expected == 'ADAPTIVE' and configuration.get('orderOffset') != 0)):
            raise ValueError('Measurement requires XRP MARKET and RKLB ADAPTIVE offset zero')
        state.update(entryKey = key, lastReason = 'enter_long')
        return (TradeHandler('ENTRY', 'BUY', sizeType = 'AMOUNT', sizeValue = 10.0,
                             orderType = 'MARKET' if expected == 'MARKET' else None,
                             strategyID = STRATEGY_ID),)
