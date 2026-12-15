"""Load a strategy only from its named directory in the project data tree."""
import importlib.util
import re
import sys
from pathlib import Path


STRATEGY_DIRECTORY = Path(__file__).resolve().parents[3] / 'sys' / 'data' / 'common' / 'trading_strategies'
_STRATEGIES = {}
_STRATEGY_TYPE_PATTERN = re.compile(r'[A-Za-z][A-Za-z0-9_]*')
_RESERVED_NAMES = frozenset(('CON', 'PRN', 'AUX', 'NUL',
                            *('COM' + str(i) for i in range(1, 10)),
                            *('LPT' + str(i) for i in range(1, 10))))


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
    from common.trade_strat.strategy import TradingStrategy

    normalized = normalizeStrategyType(strategyType)
    key = (str(STRATEGY_DIRECTORY), normalized)
    strategyClass = _STRATEGIES.get(key)
    if strategyClass is not None:
        return strategyClass()
    directory = STRATEGY_DIRECTORY.resolve()
    project = Path(__file__).resolve().parents[3]
    path = STRATEGY_DIRECTORY / normalized / 'strategy.py'
    if (not directory.is_relative_to(project) or STRATEGY_DIRECTORY.is_symlink() or
        path.parent.is_symlink() or path.is_symlink() or
        path.resolve().parent != directory / normalized):
        raise ValueError('Trading strategy path escapes its storage directory')
    if not path.is_file():
        raise ValueError(f'Trading strategy does not exist: {normalized}')
    if strategyClass is None:
        name = f'data.common.trading_strategies.{normalized}.strategy'
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ValueError(f'Cannot load trading strategy: {normalized}')
        module = importlib.util.module_from_spec(spec)
        previous = sys.modules.get(name)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            strategyClass = getattr(module, 'Strategy', None)
            if not isinstance(strategyClass, type) or not issubclass(strategyClass, TradingStrategy) or strategyClass is TradingStrategy:
                raise TypeError('Strategy must inherit TradingStrategy')
            _STRATEGIES[key] = strategyClass
        except BaseException:
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
            raise
    return strategyClass()
