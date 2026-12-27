"""Load a strategy only from its named directory in the project data tree."""
import importlib.util
import re
import sys
from collections.abc import Mapping
from pathlib import Path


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
    if type(strategyType) is str and strategyType == 'tef':
        return strategyType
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


def _declaredInputs(inputs):
    if (not isinstance(inputs, (tuple, list)) or len(inputs) > 256
            or any(type(key) is not str or not 0 < len(key) <= 128 for key in inputs)):
        return None
    return tuple(dict.fromkeys(inputs))


def getDeclaredAnalysisInputs(configuration):
    """Read optional REQUIRED_ANALYSIS_INPUTS from already loaded strategies.

    None means unknown. This observer never loads/reloads strategy code or reads
    files; normal strategy loading owns metadata discovery.
    """
    if not isinstance(configuration, Mapping):
        return None
    try:
        normalized = normalizeStrategyType(configuration.get('strategyType', 'tef'))
    except ValueError:
        return None
    if normalized == 'tef':
        functionType = configuration.get('teff_functionType')
        if type(functionType) is not str:
            return None
        known = {'MMACDDEFAULT': ('0_MMACD_MSDELTAABSMAREL',),
                 'SPDDEFAULT': ('0_SWING_0_LSPRICE', '0_SWING_0_LSTYPE', 'KLINE_CLOSEPRICE')}
        if functionType in known:
            return known[functionType]
        functions = sys.modules.get('common.trade_strat.teffunctions')
        function = getattr(functions, 'TEFFUNCTIONS_GET_TEF', {}).get(functionType)
        module = sys.modules.get(getattr(function, '__module__', ''))
        return _declaredInputs(getattr(module, 'REQUIRED_ANALYSIS_INPUTS', None))
    if normalized == 'example_momentum':
        return ('KLINE_CLOSEPRICE',)
    return _ANALYSIS_INPUTS.get((str(STRATEGY_DIRECTORY), normalized))


def getAnalysisHistorySize(configuration):
    """Resolve module metadata without constructing a strategy instance."""
    if not isinstance(configuration, Mapping):
        return DEFAULT_ANALYSIS_HISTORY_SIZE
    try:
        normalized = normalizeStrategyType(configuration.get('strategyType', 'tef'))
    except ValueError:
        return DEFAULT_ANALYSIS_HISTORY_SIZE
    if normalized == 'tef':
        functionType = configuration.get('teff_functionType')
        if type(functionType) is not str:
            return DEFAULT_ANALYSIS_HISTORY_SIZE
        from common.trade_strat import teffunctions
        count = teffunctions.TEFFUNCTIONS_ANALYSIS_HISTORY_SIZES.get(functionType)
    else:
        key = (str(STRATEGY_DIRECTORY), normalized)
        if key not in _STRATEGIES:
            try:
                _loadStrategy(normalized, key)
            except _UnresolvedStrategy:
                return DEFAULT_ANALYSIS_HISTORY_SIZE
        count = _ANALYSIS_HISTORY_SIZES.get(key)
    return count if type(count) is int and 0 <= count else DEFAULT_ANALYSIS_HISTORY_SIZE
