"""Independent, lazily materialized variants for the existing simulation queue."""
import copy
import json
from common.trade_strat.contracts import usesTargetExposure

from research.core.cli import simulation_input as inputs


def _encoded(value):
    return json.dumps(value, sort_keys = True, allow_nan = False)


def _overlap(left, right, a, b, path = ()):
    """Intersect independent JSON parameter domains without expanding grids."""
    if path in left or path in right:
        first = left.get(path) if path in left else {_encoded(a)}
        second = right.get(path) if path in right else {_encoded(b)}
        return not first.isdisjoint(second)
    if type(a) is dict and type(b) is dict:
        return a.keys() == b.keys() and all(_overlap(left, right, a[key], b[key], path + (key,)) for key in a)
    if type(a) is list and type(b) is list:
        return len(a) == len(b) and all(_overlap(left, right, item, b[index], path + (index,))
                                       for index, item in enumerate(a))
    return _encoded(a) == _encoded(b)


def _variant(plan, index, normalized = False):
    variant = copy.deepcopy(plan['normalized' if normalized else 'template'])
    variant['simulationCode'] = f"{plan['prefix']}{index+1:03}"
    tc = variant['tradeConfigurations'][plan['target']]
    field = 'teff_functionParams' if plan['tef'] else 'strategyParams'
    parameters = list(tc[field]) if plan['tef'] else tc[field]
    # Mixed-radix addressing keeps the original itertools.product order and
    # produces one combination, even when the complete product is very large.
    for key, values in reversed(tuple(plan['grid'].items())):
        index, selected = divmod(index, len(values))
        parameters[int(key) if plan['tef'] else key] = copy.deepcopy(values[selected])
    tc[field] = tuple(parameters) if normalized and plan['tef'] else parameters
    return variant


class _Runs:
    """Read-only plan; every returned run owns its independent containers."""
    def __init__(self, plans):
        self._plans = plans
        self.count = sum(plan['size'] for plan in plans)

    def __len__(self):
        return self.count

    def __iter__(self):
        for plan in self._plans:
            for index in range(plan['size']):
                yield _variant(plan, index, normalized = True)

    def __getitem__(self, index):
        if type(index) is not int:
            raise TypeError('run index must be an integer')
        if index < 0:
            index += self.count
        if index < 0 or index >= self.count:
            raise IndexError('run index out of range')
        for plan in self._plans:
            if index < plan['size']:
                return _variant(plan, index, normalized = True)
            index -= plan['size']
        raise IndexError('run index out of range')

    def codeRanges(self):
        return [{'first': plan['prefix']+'001', 'last': f"{plan['prefix']}{plan['size']:03}",
                 'count': plan['size']} for plan in self._plans]


def validate(data):
    """Validate a compact plan of named strategy/parameter combinations.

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
    base = copy.deepcopy(data['baseSimulation'])
    inputs._object(base,'baseSimulation',inputs._FIELDS,optional=inputs._OPTIONAL_FIELDS)
    strategies = data['strategies']
    if type(strategies) is not list or not strategies:
        raise ValueError('strategies: provide at least one strategy entry')
    plans, names = [], set()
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
        tef = usesTargetExposure(strategyType)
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
        size = 1
        for key, values in grid.items():
            if type(key) is not str or (tef and (not key.isascii() or not key.isdigit() or str(int(key)) != key
                                                or int(key) >= len(params))) or (not tef and key not in params):
                raise ValueError('parameterGrid: keys must reference existing strategy parameters or TEF indexes')
            if type(values) is not list or not values:
                raise ValueError('parameterGrid: each axis requires at least one value')
            inputs._json_tree(values, 'parameterGrid')
            encoded = [json.dumps(value, sort_keys = True, allow_nan = False) for value in values]
            if len(set(encoded)) != len(encoded):
                raise ValueError('parameterGrid: duplicate axis values')
            size *= len(values)
        prefix = f'{code}_{name}_'
        inputs._name(f'{prefix}{size:03}', 'generated simulationCode')
        variant = copy.deepcopy(base)
        variant.pop('simulationCode', None)
        tc = variant['tradeConfigurations'][target]
        inputs._object(tc, 'baseSimulation tradeConfigurations settings')
        for field in ('strategyType', 'strategyParams', 'teff_functionType', 'teff_functionParams'):
            tc.pop(field, None)
        tc['strategyType'] = strategyType
        field = 'teff_functionParams' if tef else 'strategyParams'
        tc[field] = copy.deepcopy(params)
        if tef:
            tc['teff_functionType'] = entry['teff_functionType']
        domains = {('tradeConfigurations', target, field, int(key) if tef else key):
                   {_encoded(value) for value in values} for key, values in grid.items()}
        for previous in plans:
            if _overlap(domains, previous['domains'], variant, previous['template']):
                raise ValueError('batch: duplicate strategy/parameter combinations')
        plans.append({'template': variant, 'grid': copy.deepcopy(grid), 'domains': domains,
                      'target': target, 'tef': tef, 'size': size, 'prefix': prefix})
    # Validate all combinations before confirmation or dispatch, keeping only
    # one normalized template per entry. No run or duplicate-identity list
    # grows with the Cartesian product. Materialization later changes only the
    # already validated parameter values and the generated simulation code.
    for plan in plans:
        for index in range(plan['size']):
            normalized = inputs.validate(_variant(plan, index))
            if index == 0:
                plan['normalized'] = normalized
        plan.pop('domains')
        plan.pop('template')
    return {'batchCode': code, 'runs': _Runs(plans)}
