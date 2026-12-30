"""Offline example: enter once on a close-to-close momentum threshold."""
import math
from numbers import Real

from common.trade_strat.strategy import TradingStrategy, TradeHandler


ANALYSIS_HISTORY_SIZE = 1440
REQUIRED_ANALYSIS_INPUTS = {'KLINE_CLOSEPRICE': {'positive': True}}


class Strategy(TradingStrategy):
    """A small stateful strategy for illustrating strategy replacement."""

    contextScope = 'SYMBOL'

    def evaluate(self, context, configuration, state):
        parameters = configuration.strategyParams
        if set(parameters) != {'threshold', 'quantity'}:
            raise ValueError('strategyParams must contain only threshold and quantity')
        threshold = _finiteNumber(parameters['threshold'], 'threshold')
        quantityToEnter = _finiteNumber(parameters['quantity'], 'quantity')
        if threshold <= 0 or quantityToEnter <= 0:
            raise ValueError('threshold and quantity must be positive')

        timestamp = _finiteNumber(context.timestamp, 'timestamp')
        close = _finiteNumber(context.analysis.get('KLINE_CLOSEPRICE'), 'KLINE_CLOSEPRICE')
        if close <= 0:
            raise ValueError('KLINE_CLOSEPRICE must be positive')
        positionQuantity = _finiteNumber(context.position.get('quantity', 0), 'position.quantity')

        previousClose = state.get('previousClose')
        previousTimestamp = state.get('previousTimestamp')
        if previousClose is None or previousTimestamp is None:
            state.update(previousClose = close, previousTimestamp = timestamp,
                         lastDecisionTimestamp = timestamp, lastChange = None,
                         lastSignal = None, lastReason = 'baseline')
            return ()

        previousClose = _finiteNumber(previousClose, 'state.previousClose')
        previousTimestamp = _finiteNumber(previousTimestamp, 'state.previousTimestamp')
        if previousClose <= 0:
            raise ValueError('state.previousClose must be positive')
        if timestamp <= previousTimestamp:
            state.update(lastDecisionTimestamp = timestamp, lastChange = None,
                         lastSignal = None, lastReason = 'duplicate_or_out_of_order_minute')
            return ()

        change = close / previousClose - 1
        state.update(previousClose = close, previousTimestamp = timestamp,
                     lastDecisionTimestamp = timestamp, lastChange = change,
                     lastSignal = None, lastReason = 'below_threshold')

        if context.orders.get(context.symbol) is not None:
            state['lastReason'] = 'open_order_pending'
            return ()

        if positionQuantity:
            opposite = (positionQuantity > 0 and change <= -threshold) or (
                positionQuantity < 0 and change >= threshold)
            if opposite:
                state.update(lastSignal = 'CLEAR', lastReason = 'opposite_threshold')
                return [TradeHandler('CLEAR', 'SELL' if positionQuantity > 0 else 'BUY',
                                     'QUANTITY', abs(positionQuantity), reduceOnly = True)]
            state['lastReason'] = 'position_held'
            return ()

        if change >= threshold:
            state.update(lastSignal = 'LONG', lastReason = 'positive_threshold')
            return [TradeHandler('ENTRY', 'BUY', 'QUANTITY', quantityToEnter)]
        if change <= -threshold:
            state.update(lastSignal = 'SHORT', lastReason = 'negative_threshold')
            return [TradeHandler('ENTRY', 'SELL', 'QUANTITY', quantityToEnter)]
        return ()


def _finiteNumber(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)
