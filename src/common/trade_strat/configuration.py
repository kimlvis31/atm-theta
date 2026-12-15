"""Copy and validate the strategy-specific part of a trade configuration."""
from copy import deepcopy
import math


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
        return {'teff_functionType': configuration['teff_functionType'],
                'teff_functionParams': deepcopy(configuration['teff_functionParams'])}
    from common.trade_strat.strategy_loader import getStrategy, normalizeStrategyType
    strategyType = normalizeStrategyType(configuration['strategyType'])
    getStrategy(strategyType)
    params = configuration.get('strategyParams', {} if strategyType == 'tef' else None)
    if type(params) is not dict:
        raise ValueError('strategyParams must be a dictionary')
    _validateParams(params, set())
    result = {'strategyType': configuration['strategyType'], 'strategyParams': deepcopy(params)}
    for field in ('teff_functionType', 'teff_functionParams'):
        if strategyType == 'tef' or field in configuration:
            result[field] = deepcopy(configuration[field])
    return result
