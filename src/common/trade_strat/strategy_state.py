"""Optional lifecycle hooks using only a strategy's detached checkpoint data."""
import math


_POSITION_FIELDS = ('quantity', 'entryPrice', 'leverage', 'isolated')
_ORDER_FIELDS = ('side', 'orderType', 'quantity', 'price', 'executedQuantity',
                 'remainingQuantity', 'status', 'reduceOnly', 'timeInForce', 'recompare',
                 'strategyID', 'tradeConfigurationCode')


def _hook(instance, name):
    hook = getattr(instance, name, None)
    if hook is not None and not callable(hook):
        raise TypeError('Strategy lifecycle hooks must be callable')
    return hook


def _observed(record, fields):
    if record is None:
        return None
    result = {}
    for field in fields:
        value = record.get(field)
        if value is not None and (type(value) not in (str, bool, int, float) or
                                  (type(value) is float and not math.isfinite(value))):
            raise TypeError('Strategy observations require finite scalar values')
        result[field] = value
    return result


def prepareStrategyState(instance, context, configuration, state, initialized, previous):
    """Initialize/restore a detached state and notify observed current changes.

    Callers commit returned observations and state only after evaluation and all
    validation succeed. A first observation establishes a baseline, without
    synthesizing an order or position update. No account/history is retained.
    """
    if type(state) is not dict or (previous is not None and type(previous) is not dict):
        raise TypeError('Strategy checkpoints require dictionaries')
    initialize = _hook(instance, 'initialize')
    loadState = _hook(instance, 'loadState')
    onOrderUpdate = _hook(instance, 'onOrderUpdate')
    onPositionUpdate = _hook(instance, 'onPositionUpdate')
    if not initialized and initialize is not None:
        initialize(context, configuration, state)
    # A loader returns a fresh strategy instance for each evaluation.
    if loadState is not None:
        loadState(context, configuration, state)
    if onOrderUpdate is None and onPositionUpdate is None:
        return None
    observations = {}
    if onOrderUpdate is not None:
        observations['order'] = _observed(context.orders.get(context.symbol), _ORDER_FIELDS)
        if previous is not None and 'order' in previous and previous['order'] != observations['order']:
            onOrderUpdate(context, configuration, state)
    if onPositionUpdate is not None:
        observations['position'] = _observed(context.position, _POSITION_FIELDS)
        if previous is not None and 'position' in previous and previous['position'] != observations['position']:
            onPositionUpdate(context, configuration, state)
    return observations


def finishStrategyState(instance, context, configuration, state):
    """Obtain a strategy checkpoint; the engine validates/copies before commit."""
    getState = _hook(instance, 'getState')
    result = state if getState is None else getState(context, configuration, state)
    if type(result) is not dict:
        raise TypeError('Strategy getState must return a dictionary')
    return result
