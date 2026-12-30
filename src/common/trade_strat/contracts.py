"""Trusted strategy execution and legacy storage contracts.

Contracts come from installed Python strategy classes, never configuration JSON.
Looking up a contract does not load or execute a strategy.
"""
from dataclasses import dataclass
import sys


DEFAULT_STRATEGY_TYPE = 'tef'


@dataclass(frozen=True)
class StrategyContract:
    target_exposure: bool = False
    state_key: str | None = None
    selector_field: str | None = None
    parameters_field: str | None = None
    evaluator_method: str | None = None
    empty_parameters: bool = False
    required_settings: tuple = ()
    metadata_module: str | None = None
    analysis_functions_attribute: str | None = None
    history_sizes_attribute: str | None = None


HANDLER_CONTRACT = StrategyContract()
TARGET_EXPOSURE_CONTRACT = StrategyContract(
    target_exposure=True, state_key='teff_model',
    selector_field='teff_functionType', parameters_field='teff_functionParams',
    evaluator_method='evaluateTEF', empty_parameters=True,
    required_settings=('teff_functionType', 'teff_functionParams'),
    metadata_module='common.trade_strat.teffunctions',
    analysis_functions_attribute='TEFFUNCTIONS_GET_TEF',
    history_sizes_attribute='TEFFUNCTIONS_ANALYSIS_HISTORY_SIZES')
_DEFAULT_CONTRACTS = {DEFAULT_STRATEGY_TYPE: TARGET_EXPOSURE_CONTRACT}


def getStrategyType(configuration):
    return configuration.get('strategyType', DEFAULT_STRATEGY_TYPE)


def getStrategyContract(strategyType, strategy=None):
    normalized = strategyType.lower() if type(strategyType) is str else strategyType
    if strategy is not None:
        contract = getattr(strategy, 'strategyContract', HANDLER_CONTRACT)
        if contract is HANDLER_CONTRACT:
            contract = _DEFAULT_CONTRACTS.get(normalized, contract)
        if not isinstance(contract, StrategyContract):
            raise TypeError('strategyContract must be a trusted StrategyContract')
        return contract
    if type(strategyType) is not str:
        return HANDLER_CONTRACT
    loader = sys.modules.get('common.trade_strat.strategy_loader')
    classes = getattr(loader, '_STRATEGIES', {})
    directory = getattr(loader, 'STRATEGY_DIRECTORY', None)
    strategyClass = classes.get((str(directory), normalized))
    if strategyClass is not None:
        return getStrategyContract(strategyType, strategyClass)
    return _DEFAULT_CONTRACTS.get(normalized, HANDLER_CONTRACT)


def usesTargetExposure(strategyType):
    # Orders saved before strategy IDs existed retain their original semantics.
    return strategyType is None or getStrategyContract(strategyType).target_exposure


def getConfiguredStrategyName(configuration):
    strategyType = getStrategyType(configuration)
    contract = getStrategyContract(strategyType)
    return (configuration.get(contract.selector_field) if contract.selector_field is not None
            else strategyType)
