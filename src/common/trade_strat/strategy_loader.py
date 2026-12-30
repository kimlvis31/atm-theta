"""Load a strategy only from its named directory in the project data tree."""
import importlib.util
import math
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from numbers import Real
from common.trade_strat.contracts import getStrategyType, getStrategyContract


STRATEGY_DIRECTORY = Path(__file__).resolve().parents[3] / 'sys' / 'data' / 'common' / 'trading_strategies'
DEFAULT_ANALYSIS_HISTORY_SIZE = 1440
_STRATEGIES = {}
_ANALYSIS_HISTORY_SIZES = {}
_ANALYSIS_INPUTS = {}
_STRATEGY_TYPE_PATTERN = re.compile(r'[A-Za-z][A-Za-z0-9_]*')
_RESERVED_NAMES = frozenset(('CON', 'PRN', 'AUX', 'NUL',
                            *('COM' + str(i) for i in range(1, 10)),
                            *('LPT' + str(i) for i in range(1, 10))))


class _UnresolvedStrategy(ValueError):
    pass


def normalizeStrategyType(strategyType):
    if type(strategyType) is not str or not _STRATEGY_TYPE_PATTERN.fullmatch(strategyType):
        raise ValueError('strategyType must contain only ASCII letters, digits and underscores')
    normalized = strategyType.lower()
    if normalized.upper() in _RESERVED_NAMES:
        raise ValueError('strategyType is a reserved directory name')
    return normalized


def getStrategy(strategyType):
    normalized = normalizeStrategyType(strategyType)
    key = (str(STRATEGY_DIRECTORY), normalized)
    strategyClass = _STRATEGIES.get(key)
    if strategyClass is not None:
        return strategyClass()
    return _loadStrategy(normalized, key)()


def _loadStrategy(normalized, key):
    from common.trade_strat.strategy import TradingStrategy

    directory = STRATEGY_DIRECTORY.resolve()
    project = Path(__file__).resolve().parents[3]
    path = STRATEGY_DIRECTORY / normalized / 'strategy.py'
    if (not directory.is_relative_to(project) or STRATEGY_DIRECTORY.is_symlink() or
        path.parent.is_symlink() or path.is_symlink() or
        path.resolve().parent != directory / normalized):
        raise _UnresolvedStrategy('Trading strategy path escapes its storage directory')
    if not path.is_file():
        raise _UnresolvedStrategy(f'Trading strategy does not exist: {normalized}')
    name = f'data.common.trading_strategies.{normalized}.strategy'
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise _UnresolvedStrategy(f'Cannot load trading strategy: {normalized}')
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        strategyClass = getattr(module, 'Strategy', None)
        if not isinstance(strategyClass, type) or not issubclass(strategyClass, TradingStrategy) or strategyClass is TradingStrategy:
            raise TypeError('Strategy must inherit TradingStrategy')
        _ANALYSIS_HISTORY_SIZES[key] = getattr(module, 'ANALYSIS_HISTORY_SIZE', None)
        _ANALYSIS_INPUTS[key] = _declaredInputs(getattr(module, 'REQUIRED_ANALYSIS_INPUTS',
                                                     getattr(strategyClass, 'requiredAnalysisInputs', None)))
        _STRATEGIES[key] = strategyClass
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return strategyClass


def _finiteAnalysisValue(value):
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _declaredInputs(inputs):
    if isinstance(inputs, Mapping):
        declared = {}
        for key, rules in inputs.items():
            if (type(key) is not str or not 0 < len(key) <= 128 or not isinstance(rules, Mapping)
                    or set(rules) - {'positive', 'allowedValues'}
                    or ('positive' in rules and type(rules['positive']) is not bool)):
                return None
            rule = dict(rules)
            if 'allowedValues' in rule:
                allowed = rule['allowedValues']
                if (not isinstance(allowed, (tuple, list)) or not allowed
                        or any(not _finiteAnalysisValue(value) for value in allowed)):
                    return None
                rule['allowedValues'] = tuple(allowed)
            declared[key] = rule
        return declared
    if (not isinstance(inputs, (tuple, list))
            or any(type(key) is not str or not 0 < len(key) <= 128 for key in inputs)):
        return None
    return tuple(dict.fromkeys(inputs))


def analysisInputsReady(inputs, analysis):
    """Evaluate declarative input requirements without invoking strategy code.

    Lists/tuples require finite numbers. Mapping rules additionally support
    positive numbers and exact allowed-value membership. Unknown metadata is None.
    """
    declared = _declaredInputs(inputs)
    if declared is None:
        return None
    for key in declared:
        value = analysis.get(key)
        rules = declared[key] if isinstance(declared, Mapping) else {}
        if 'allowedValues' in rules:
            if value not in rules['allowedValues']:
                return False
        if 'allowedValues' not in rules or rules.get('positive'):
            if not _finiteAnalysisValue(value) or (rules.get('positive') and value <= 0):
                return False
    return True


def getDeclaredAnalysisInputs(configuration):
    """Read optional REQUIRED_ANALYSIS_INPUTS from already loaded strategies.

    None means unknown. This observer never loads/reloads strategy code or reads
    files; normal strategy loading owns metadata discovery.
    """
    if not isinstance(configuration, Mapping):
        return None
    try:
        normalized = normalizeStrategyType(getStrategyType(configuration))
    except ValueError:
        return None
    contract = getStrategyContract(normalized)
    if contract.analysis_functions_attribute is not None:
        functionType = configuration.get(contract.selector_field)
        if type(functionType) is not str:
            return None
        functions = sys.modules.get(contract.metadata_module)
        function = getattr(functions, contract.analysis_functions_attribute, {}).get(functionType)
        module = sys.modules.get(getattr(function, '__module__', ''))
        return _declaredInputs(getattr(module, 'REQUIRED_ANALYSIS_INPUTS', None))
    return _ANALYSIS_INPUTS.get((str(STRATEGY_DIRECTORY), normalized))


def getAnalysisHistorySize(configuration):
    """Resolve module metadata without constructing a strategy instance."""
    if not isinstance(configuration, Mapping):
        return DEFAULT_ANALYSIS_HISTORY_SIZE
    try:
        normalized = normalizeStrategyType(getStrategyType(configuration))
    except ValueError:
        return DEFAULT_ANALYSIS_HISTORY_SIZE
    key = (str(STRATEGY_DIRECTORY), normalized)
    if key not in _STRATEGIES:
        try:
            _loadStrategy(normalized, key)
        except _UnresolvedStrategy:
            return DEFAULT_ANALYSIS_HISTORY_SIZE
    contract = getStrategyContract(normalized)
    if contract.history_sizes_attribute is not None:
        functionType = configuration.get(contract.selector_field)
        if type(functionType) is not str:
            return DEFAULT_ANALYSIS_HISTORY_SIZE
        import importlib
        module = importlib.import_module(contract.metadata_module)
        count = getattr(module, contract.history_sizes_attribute, {}).get(functionType)
    else:
        count = _ANALYSIS_HISTORY_SIZES.get(key)
    return count if type(count) is int and 0 <= count else DEFAULT_ANALYSIS_HISTORY_SIZE
