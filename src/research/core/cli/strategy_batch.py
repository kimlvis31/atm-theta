"""Bounded, independent strategy variants for the existing simulation queue."""
import copy
import itertools
import json

from research.core.cli import simulation_input as inputs


MAX_RUNS = 100
MAX_GRID_AXES = 8


def validate(data):
    """Expand one shared simulation into named strategy/parameter combinations.

    Grid keys are top-level strategyParams names, or zero-based TEF parameter
    indexes. Only the selected trade configuration changes between variants.
    Nothing is submitted until every generated simulation passes validation.
    """
    try:
        return _validate(data)
    except (TypeError, OverflowError, RecursionError):
        raise ValueError('batch: invalid nested field types or excessive JSON depth') from None


def _validate(data):
    inputs._object(data, 'batch', ('batchCode', 'baseSimulation', 'strategies'))
    code = inputs._name(data['batchCode'], 'batchCode')
    base = data['baseSimulation']
    inputs._object(base,'baseSimulation',inputs._FIELDS,optional=inputs._OPTIONAL_FIELDS)
    strategies = data['strategies']
    if type(strategies) is not list or not 1 <= len(strategies) <= MAX_RUNS:
        raise ValueError('strategies: provide 1-100 strategy entries')
    runs, names, seen = [], set(), set()
    for entry in strategies:
        inputs._object(entry, 'strategies entry', ('name', 'tradeConfigurationCode', 'strategyType'),
                       ('strategyParams', 'teff_functionType', 'teff_functionParams', 'parameterGrid'))
        name = inputs._name(entry['name'], 'strategies name')
        if name in names:
            raise ValueError('strategies name: duplicate entry')
        names.add(name)
        target = inputs._name(entry['tradeConfigurationCode'], 'strategies tradeConfigurationCode')
        tcs = inputs._object(base['tradeConfigurations'], 'baseSimulation tradeConfigurations')
        positions = inputs._object(base['positions'], 'baseSimulation positions')
        if target not in tcs or not any(isinstance(pos, dict) and pos.get('tradeConfigurationCode') == target
                                        for pos in positions.values()):
            raise ValueError('strategies tradeConfigurationCode: must reference a configuration used by a position')
        from common.trade_strat.strategy_loader import normalizeStrategyType
        strategyType = normalizeStrategyType(entry['strategyType'])
        tef = strategyType == 'tef'
        if tef:
            if 'strategyParams' in entry or not {'teff_functionType', 'teff_functionParams'} <= entry.keys():
                raise ValueError('strategies TEF: supply teff_functionType and teff_functionParams only')
            params = entry['teff_functionParams']
            if type(params) is not list:
                raise ValueError('strategies teff_functionParams: must be a JSON array')
        else:
            if {'teff_functionType', 'teff_functionParams'} & entry.keys():
                raise ValueError('strategies: TEF fields require the tef strategy')
            params = inputs._object(entry.get('strategyParams'), 'strategies strategyParams')
        inputs._json_tree(params, 'strategies parameters')
        grid = inputs._object(entry.get('parameterGrid', {}), 'strategies parameterGrid')
        if len(grid) > MAX_GRID_AXES:
            raise ValueError('parameterGrid: at most 8 axes are supported')
        size = 1
        for key, values in grid.items():
            if type(key) is not str or (tef and (not key.isascii() or not key.isdigit() or str(int(key)) != key
                                                or int(key) >= len(params))) or (not tef and key not in params):
                raise ValueError('parameterGrid: keys must reference existing strategy parameters or TEF indexes')
            if type(values) is not list or not 1 <= len(values) <= MAX_RUNS:
                raise ValueError('parameterGrid: each axis requires 1-100 values')
            inputs._json_tree(values, 'parameterGrid')
            encoded = [json.dumps(value, sort_keys = True, allow_nan = False) for value in values]
            if len(set(encoded)) != len(encoded):
                raise ValueError('parameterGrid: duplicate axis values')
            size *= len(values)
            if size + len(runs) > MAX_RUNS:
                raise ValueError('batch: the expanded search exceeds 100 simulations')
        if size + len(runs) > MAX_RUNS:
            raise ValueError('batch: the expanded search exceeds 100 simulations')
        for index, combination in enumerate(itertools.product(*grid.values()), 1):
            variant = copy.deepcopy(base)
            variant['simulationCode'] = inputs._name(f'{code}_{name}_{index:03}', 'generated simulationCode')
            tc = variant['tradeConfigurations'][target]
            inputs._object(tc, 'baseSimulation tradeConfigurations settings')
            for field in ('strategyType', 'strategyParams', 'teff_functionType', 'teff_functionParams'):
                tc.pop(field, None)
            parameters = copy.deepcopy(params)
            for key, value in zip(grid, combination):
                parameters[int(key) if tef else key] = copy.deepcopy(value)
            tc['strategyType'] = strategyType
            if tef:
                tc.update(teff_functionType = entry['teff_functionType'], teff_functionParams = parameters)
            else:
                tc['strategyParams'] = parameters
            # Identity ignores the user-facing code; duplicate simulations add no information.
            identity = copy.deepcopy(variant)
            identity.pop('simulationCode')
            encoded = json.dumps(identity, sort_keys = True, allow_nan = False)
            if encoded in seen:
                raise ValueError('batch: duplicate strategy/parameter combinations')
            seen.add(encoded)
            runs.append(inputs.validate(variant))
    return {'batchCode': code, 'runs': runs}
