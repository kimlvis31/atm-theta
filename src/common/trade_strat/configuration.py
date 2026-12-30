"""Copy and validate the strategy-specific part of a trade configuration."""
from copy import deepcopy
import math
from common.trade_strat.contracts import DEFAULT_STRATEGY_TYPE, getStrategyContract


def _validateParams(value, active):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) not in (dict, list, tuple) or id(value) in active:
        raise ValueError('strategyParams requires finite, plain JSON values')
    active.add(id(value))
    try:
        if type(value) is dict:
            if any(type(key) is not str for key in value):
                raise ValueError('strategyParams requires string dictionary keys')
            children = value.values()
        else:
            children = value
        for item in children:
            _validateParams(item, active)
    finally:
        active.remove(id(value))


def copyStrategySettings(configuration):
    """Keep legacy TEF fields unchanged, or resolve a named strategy."""
    if 'strategyType' not in configuration:
        if 'strategyParams' in configuration:
            raise ValueError('strategyParams requires strategyType')
        contract = getStrategyContract(DEFAULT_STRATEGY_TYPE)
        return {field: deepcopy(configuration[field]) for field in contract.required_settings}
    from common.trade_strat.strategy_loader import getStrategy, normalizeStrategyType
    strategyType = normalizeStrategyType(configuration['strategyType'])
    strategy = getStrategy(strategyType)
    contract = getStrategyContract(strategyType, strategy)
    params = configuration.get('strategyParams', {} if contract.empty_parameters else None)
    if type(params) is not dict:
        raise ValueError('strategyParams must be a dictionary')
    _validateParams(params, set())
    result = {'strategyType': configuration['strategyType'], 'strategyParams': deepcopy(params)}
    legacyFields = getStrategyContract(DEFAULT_STRATEGY_TYPE).required_settings
    for field in dict.fromkeys((*contract.required_settings, *legacyFields)):
        if field in contract.required_settings or field in configuration:
            result[field] = deepcopy(configuration[field])
    return result
