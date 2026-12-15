"""Shared strategy contract, validation and trade-control decisions."""
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real

from common.trade_core.trade_handler import TradeHandler


class TradingStrategy(ABC):
    @abstractmethod
    def evaluate(self, context, configuration, state):
        """Return TradeHandlers; only the detached state dictionary is mutable."""
        raise NotImplementedError


@dataclass(frozen = True, slots = True)
class _TEFResult:
    direction: str | None
    handlers: tuple

    def __iter__(self):
        return iter(self.handlers)


def _copyState(value):
    """Copy plain checkpoint data without retaining a strategy-owned reference."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError('Strategy state must contain finite numbers')
        return value
    if type(value) is dict:
        result = value.copy()
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError('Strategy state keys must be strings')
            if item is None or type(item) in (str, bool, int):
                continue
            if type(item) is float:
                if not math.isfinite(item):
                    raise ValueError('Strategy state must contain finite numbers')
            else:
                result[key] = _copyState(item)
        return result
    if isinstance(value, Real):
        numeric = _number(value, 'Strategy state value')
        return int(value) if isinstance(value, Integral) else numeric
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise TypeError('Strategy state keys must be strings')
        return {key: _copyState(item) for key, item in value.items()}
    if type(value) is list:
        return [_copyState(item) for item in value]
    if type(value) is tuple:
        return tuple(_copyState(item) for item in value)
    raise TypeError('Strategy state must contain only plain checkpoint data')


def _number(value, name):
    if type(value) in (int, float):
        if not math.isfinite(value):
            raise ValueError(f'{name} must be a finite number')
        return value
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return value if type(value) in (int, float) else float(value)


def _validateHandler(handler, strategyType, reuseCanonical = False):
    if type(handler) is not TradeHandler:
        raise TypeError('A strategy must return TradeHandler objects')
    if type(handler.action) is not str or handler.action not in ('ENTRY', 'EXIT', 'CLEAR', 'CANCEL'):
        raise ValueError('Invalid trade handler action')
    if type(handler.side) is not str or handler.side not in ('BUY', 'SELL'):
        raise ValueError('Invalid trade handler side')
    if type(handler.sizeType) is not str or handler.sizeType not in ('TARGET_EXPOSURE', 'QUANTITY', 'AMOUNT', 'POSITION_RATIO'):
        raise ValueError('Invalid trade handler sizeType')
    size = _number(handler.sizeValue, 'sizeValue')
    if handler.sizeType == 'TARGET_EXPOSURE':
        if not (-1 <= size <= 1) or (size < 0 and strategyType != 'tef'):
            raise ValueError('Target exposure is out of range')
    elif size < 0 or (handler.sizeType == 'POSITION_RATIO' and size > 1):
        raise ValueError('Trade handler size is out of range')
    if handler.sizeType == 'POSITION_RATIO' and handler.action != 'EXIT':
        raise ValueError('POSITION_RATIO is only valid for EXIT')
    if handler.orderType is not None and (type(handler.orderType) is not str or handler.orderType not in ('MARKET', 'LIMIT')):
        raise ValueError('Invalid trade handler orderType')
    price = None if handler.price is None else _number(handler.price, 'price')
    if price is not None and price <= 0:
        raise ValueError('Trade handler price must be positive')
    if (price is not None and handler.orderType != 'LIMIT') or (handler.orderType == 'LIMIT' and price is None):
        raise ValueError('A price must be paired with the LIMIT orderType')
    if type(handler.reduceOnly) is not bool:
        raise TypeError('reduceOnly must be a boolean')
    if handler.action == 'ENTRY' and handler.reduceOnly:
        raise ValueError('ENTRY cannot be reduceOnly')
    if type(handler.priority) is not int:
        raise TypeError('priority must be an integer')
    expiration = None if handler.expiration is None else _number(handler.expiration, 'expiration')
    if expiration is not None and expiration <= 0:
        raise ValueError('expiration must be an absolute timestamp in seconds')
    if handler.strategyID is not None and (type(handler.strategyID) is not str or handler.strategyID != strategyType):
        raise ValueError('A strategy cannot impersonate another strategyID')
    if handler.action == 'CANCEL' and (handler.sizeType != 'TARGET_EXPOSURE' or size != 0 or
                                      handler.orderType is not None or price is not None or handler.reduceOnly):
        raise ValueError('CANCEL cannot specify order creation fields')
    reduceOnly = handler.action in ('EXIT', 'CLEAR') or handler.reduceOnly
    if (reuseCanonical and handler.strategyID == strategyType and handler.reduceOnly == reduceOnly and
        handler.sizeValue is size and handler.price is price and handler.expiration is expiration):
        return handler
    return TradeHandler(action = handler.action, side = handler.side,
                        sizeType = handler.sizeType, sizeValue = size,
                        orderType = handler.orderType, price = price,
                        reduceOnly = reduceOnly,
                        priority = handler.priority, expiration = expiration,
                        strategyID = strategyType)


def validateTEFSignal(direction, value):
    """Validate the only two values consumed by the default TEF module."""
    if direction not in (None, 'SHORT', 'LONG'):
        raise ValueError('TEF direction must be None, SHORT or LONG')
    value = _number(value, 'TEF value')
    if not (-1 <= value <= 1):
        raise ValueError('TEF value must be in [-1, 1]')
    return direction, value


def _validateControl(configuration):
    direction = configuration.get('direction', 'BOTH')
    if direction not in ('BOTH', 'SHORT', 'LONG'):
        raise ValueError('Invalid trade configuration direction')
    if type(configuration.get('postStopLossReentry', False)) is not bool:
        raise TypeError('postStopLossReentry must be a boolean')
    return direction


def _validateSLExited(slExited):
    if slExited is not None:
        if type(slExited) not in (tuple, list) or len(slExited) != 2 or slExited[0] not in ('SHORT', 'LONG'):
            raise ValueError('Invalid stop loss exit state')
        _number(slExited[1], 'slExited timestamp')
    return slExited


def _freezeTEFAnalysis(analysis):
    from common.trade_strat.trading_context import _mapping, freezeValue

    # Linearized analyses normally contain only scalar cells. Build the same
    # tuple-backed immutable mapping without recursively freezing each scalar.
    if type(analysis) is dict:
        pairs = tuple(analysis.items())
        if all(type(key) is str and (value is None or type(value) in (str, bytes, bool, int, float, complex))
               for key, value in pairs):
            return _mapping(pairs)
    return freezeValue(analysis)


def _freezeTEFParams(params):
    if type(params) is tuple and all(value is None or type(value) in (str, bytes, bool, int, float, complex) for value in params):
        return params
    from common.trade_strat.trading_context import freezeValue
    return freezeValue(params)


def evaluateTradingDecision(symbol, timestamp, analysis, assets, positions, configuration, tracker,
                            expired = False, orders = None, positionDefinitions = None):
    """Evaluate both cores, avoiding account snapshots for the legacy TEF model.

    TEF functions receive a detached immutable analysis and parameters and a
    detached mutable model. They never receive an account or position object.
    Every other strategy receives the complete immutable TradingContext.
    """
    from common.trade_strat.strategy_loader import getStrategy, normalizeStrategyType
    from common.trade_strat.trading_context import createTradingContext, freezeValue

    if not isinstance(configuration, Mapping) or not isinstance(tracker, dict):
        raise TypeError('configuration and tracker must be mappings')
    strategyType = normalizeStrategyType(configuration.get('strategyType', 'tef'))
    if not isinstance(configuration.get('strategyParams', {}), Mapping):
        raise TypeError('strategyParams must be a dictionary')
    strategy = getStrategy(strategyType) if strategyType == 'tef' else None
    evaluateTEF = getattr(strategy, 'evaluateTEF', None)
    if evaluateTEF is None:
        context = createTradingContext(symbol, timestamp, analysis, assets, positions,
                                       orders = orders, positionDefinitions = positionDefinitions,
                                       slExited = tracker.get('slExited'))
        return evaluateStrategy(context, configuration, tracker, expired = expired)
    direction = _validateControl(configuration)
    timestamp = _number(timestamp, 'timestamp')
    position = positions[symbol]
    definition = {} if positionDefinitions is None else positionDefinitions.get(symbol, {})
    quantity = _number(position.get('quantity', definition.get('quantity', 0)), 'position.quantity')
    state = _copyState(tracker.get('teff_model', {}))
    if type(state) is not dict:
        raise TypeError('TEF model must be a dictionary')
    functionType = configuration['teff_functionType']
    if type(functionType) is not str:
        raise TypeError('TEF function type must be a string')
    result = evaluateTEF(_freezeTEFAnalysis(analysis), functionType,
                         _freezeTEFParams(configuration['teff_functionParams']), state, quantity)
    if type(result) is not _TEFResult or result.direction not in (None, 'SHORT', 'LONG'):
        raise TypeError('The TEF strategy must return its direction with the handlers')
    # Validate every returned instruction. Canonical immutable TEF handlers
    # already have normalized fields and can be reused after those checks.
    handlers = tuple(_validateHandler(handler, 'tef', reuseCanonical = True) for handler in result)
    stateToSave = _copyState(state)
    slExited = _validateSLExited(tracker.get('slExited'))
    if not expired and slExited is not None and slExited[1] < timestamp and slExited[0] != result.direction:
        slExited = None
    # Publish only after the complete evaluation and output validation succeed.
    tracker['teff_model'] = stateToSave
    if expired:
        return ()
    tracker['slExited'] = slExited
    if not position.get('tradeStatus', definition.get('tradeStatus', True)):
        return ()
    if (direction == 'BOTH' and (slExited is None or configuration.get('postStopLossReentry', False)) and
        all(handler.expiration is None for handler in handlers) and
        all(handlers[index].priority <= handlers[index+1].priority for index in range(len(handlers)-1))):
        return handlers
    allowed = []
    for handler in handlers:
        if handler.expiration is not None and handler.expiration <= timestamp:
            continue
        if handler.action == 'ENTRY':
            if direction not in ('BOTH', 'LONG' if handler.side == 'BUY' else 'SHORT'):
                continue
            if slExited is not None and not configuration.get('postStopLossReentry', False):
                continue
        allowed.append(handler)
    return tuple(sorted(allowed, key = lambda handler: handler.priority))


def evaluateStrategy(context, configuration, tracker, expired = False):
    from common.trade_strat.strategy_loader import getStrategy, normalizeStrategyType
    from common.trade_strat.trading_context import freezeValue

    if not isinstance(configuration, Mapping) or not isinstance(tracker, dict):
        raise TypeError('configuration and tracker must be mappings')
    strategyType = normalizeStrategyType(configuration.get('strategyType', 'tef'))
    if not isinstance(configuration.get('strategyParams', {}), Mapping):
        raise TypeError('strategyParams must be a dictionary')
    direction = _validateControl(configuration)
    timestamp = _number(context.timestamp, 'context.timestamp')
    quantity = _number(context.position.get('quantity', 0), 'position.quantity')
    states = tracker.get('strategyState', {})
    observations = tracker.get('strategyObservations', {})
    if strategyType != 'tef' and (not isinstance(states, Mapping) or not isinstance(observations, Mapping)):
        raise TypeError('Strategy states and observations must be dictionaries')
    stateSource = tracker.get('teff_model', {}) if strategyType == 'tef' else states.get(strategyType, {})
    if not isinstance(stateSource, Mapping):
        raise TypeError('Strategy state must be a dictionary')
    state = _copyState(stateSource)
    strategy = getStrategy(strategyType)
    frozenConfiguration = freezeValue(configuration)
    observation = None
    if strategyType != 'tef':
        from common.trade_strat.strategy_state import prepareStrategyState
        observation = prepareStrategyState(strategy, context, frozenConfiguration, state,
                                           initialized = strategyType in states,
                                           previous = _copyState(observations.get(strategyType)))
    result = strategy.evaluate(context, frozenConfiguration, state)
    # Materialize and validate the entire output before changing shared state.
    handlers = tuple(_validateHandler(handler, strategyType, reuseCanonical = strategyType == 'tef') for handler in result)
    slExited = _validateSLExited(tracker.get('slExited'))
    active = tuple(sorted((handler for handler in handlers if handler.expiration is None or timestamp < handler.expiration),
                          key = lambda handler: handler.priority))
    entries = {('LONG' if handler.side == 'BUY' else 'SHORT') for handler in active if handler.action == 'ENTRY' and handler.sizeValue > 0}
    if strategyType != 'tef':
        if len(entries) > 1:
            raise ValueError('A strategy cannot enter both directions in one evaluation')
        cleared = False
        for handler in active:
            if handler.action in ('EXIT', 'CLEAR') and quantity and handler.side != ('BUY' if quantity < 0 else 'SELL'):
                raise ValueError('A reducing handler must oppose the current position')
            if handler.action == 'CLEAR':
                cleared = True
            if handler.action == 'ENTRY' and quantity and handler.side == ('BUY' if quantity < 0 else 'SELL') and not cleared:
                raise ValueError('An opposite ENTRY requires an earlier CLEAR handler')
    if strategyType == 'tef' and type(result) is not _TEFResult:
        raise TypeError('The TEF strategy must return its direction with the handlers')
    if strategyType != 'tef':
        from common.trade_strat.strategy_state import finishStrategyState
        state = finishStrategyState(strategy, context, frozenConfiguration, state)
        if observation is not None and not isinstance(observation, Mapping):
            raise TypeError('Strategy observations must be a dictionary')
        observation = _copyState(observation)
    stateToSave = _copyState(state)
    signal = result.direction if strategyType == 'tef' else (next(iter(entries)) if entries else None)
    hasSignal = strategyType == 'tef' or bool(entries)
    if not expired and hasSignal and slExited is not None and slExited[1] < timestamp and slExited[0] != signal:
        # Generic strategies may reset the flag only with an allowed ENTRY signal.
        if strategyType == 'tef' or direction in ('BOTH', signal):
            slExited = None
    if strategyType == 'tef':
        tracker['teff_model'] = stateToSave
    else:
        savedStates = _copyState(states)
        savedStates[strategyType] = stateToSave
        savedObservations = _copyState(observations)
        if observation is not None:
            savedObservations[strategyType] = observation
        tracker['strategyState'] = savedStates
        if observation is not None:
            tracker['strategyObservations'] = savedObservations
    if expired:
        return ()
    tracker['slExited'] = slExited
    if not context.account.get('tradeStatus', True) or not context.position.get('tradeStatus', True):
        return ()
    allowed = []
    for handler in active:
        if handler.action == 'ENTRY':
            entryDirection = 'LONG' if handler.side == 'BUY' else 'SHORT'
            if direction not in ('BOTH', entryDirection):
                continue
            if strategyType != 'tef' and context.position.get('reduceOnly', False):
                continue
            if slExited is not None and not configuration.get('postStopLossReentry', False):
                continue
        allowed.append(handler)
    return tuple(sorted(allowed, key = lambda handler: handler.priority))
