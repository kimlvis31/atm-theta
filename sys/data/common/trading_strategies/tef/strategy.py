"""Default strategy preserving the legacy target-exposure algorithm."""
from common.trade_strat import teffunctions
from common.trade_strat.contracts import TARGET_EXPOSURE_CONTRACT
from common.trade_strat.strategy import TradingStrategy, TradeHandler, _TEFResult, validateTEFSignal


class Strategy(TradingStrategy):
    strategyContract = TARGET_EXPOSURE_CONTRACT

    def evaluate(self, context, configuration, state):
        return self.evaluateTEF(context.analysis, configuration['teff_functionType'],
                                 configuration['teff_functionParams'], state,
                                 context.position.get('quantity', 0))

    def evaluateTEF(self, analysis, functionType, params, state, quantity):
        direction, value = teffunctions.TEFFUNCTIONS_GET_TEF[functionType](
            params = params, linearizedAnalysis = analysis, tcTracker_model = state)
        direction, value = validateTEFSignal(direction, value)
        handlers = []
        if quantity < 0 and direction != 'SHORT':
            handlers.append(TradeHandler('CLEAR', 'BUY', sizeValue = value, reduceOnly = True, priority = 0, strategyID = 'tef'))
        elif 0 < quantity and direction != 'LONG':
            handlers.append(TradeHandler('CLEAR', 'SELL', sizeValue = value, reduceOnly = True, priority = 0, strategyID = 'tef'))
        if direction == 'SHORT':
            handlers.append(TradeHandler('EXIT', 'BUY', sizeValue = value, reduceOnly = True, priority = 1, strategyID = 'tef'))
            handlers.append(TradeHandler('ENTRY', 'SELL', sizeValue = value, priority = 2, strategyID = 'tef'))
        elif direction == 'LONG':
            handlers.append(TradeHandler('EXIT', 'SELL', sizeValue = value, reduceOnly = True, priority = 1, strategyID = 'tef'))
            handlers.append(TradeHandler('ENTRY', 'BUY', sizeValue = value, priority = 2, strategyID = 'tef'))
        elif quantity:
            handlers.append(TradeHandler('EXIT', 'BUY' if quantity < 0 else 'SELL', sizeValue = value, reduceOnly = True, priority = 1, strategyID = 'tef'))
        return _TEFResult(direction = direction, handlers = tuple(handlers))
