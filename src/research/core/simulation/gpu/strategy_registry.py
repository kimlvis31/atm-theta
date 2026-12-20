"""Trusted Python registrations shared by simulation and search.

JSON selects names and numeric parameters only. Executable factories must be
registered by locally installed Python code, never supplied by a configuration.
"""
from dataclasses import dataclass
from math import isfinite

from .strategies import CUDAStrategy, momentum_strategy, target_strategy, pathfinder_strategy


@dataclass(frozen = True)
class FeatureSpec:
    """A trusted CUDA input declaration.

    NNA indicators bind nnCode/alpha/beta from the existing analysis settings;
    the saved model metadata supplies each feature's timeframe and window.
    closed=False includes the current forming interval without future rows.
    linearized=True selects the original CPU linearize visibility contract;
    raw analysis/NNA inputs retain the generated indicator fields by default.
    """
    name: str
    interval: int
    source: str
    field: object
    analysis: str = None
    parameters: tuple = ()
    closed: bool = True
    linearized: bool = False


@dataclass(frozen = True)
class StrategySpec:
    name: str
    factory: object
    parameter_names: tuple
    features: tuple
    tef_function_type: str = None

    def build(self, project_path):
        strategy = self.factory(project_path)
        if not isinstance(strategy, CUDAStrategy):
            raise TypeError('Strategy factory must return CUDAStrategy')
        if strategy.contract not in ('target', 'intent', 'orders'):
            raise ValueError('Registered CUDA strategy contract must be target, intent or orders')
        if strategy.contract == 'orders' and (type(strategy.max_handlers) is not int or not 1 <= strategy.max_handlers <= 32):
            raise ValueError('Registered CUDA orders strategy requires max_handlers from 1 to 32')
        if strategy.parameter_count != len(self.parameter_names) or strategy.feature_count != len(self.features):
            raise ValueError('Registered metadata does not match CUDA strategy contract')
        return strategy

    def pack_parameters(self, values):
        if set(values) != set(self.parameter_names):
            raise ValueError('Parameters must match registered names: ' + ', '.join(self.parameter_names))
        result = tuple(float(values[name]) for name in self.parameter_names)
        if not all(isfinite(value) for value in result):
            raise ValueError('Strategy parameters must be finite')
        return result


@dataclass(frozen = True)
class CombinedSpec:
    """Trusted CUDA callback returning declared fields as scalar CUDA tensors.

    The callback receives the established timestamp/dataRaw/dataAggregated/
    dataCombined keyword arguments and configured params. Input histories contain
    immutable GPU rows, indexed like their corresponding CPU market rows.
    """
    name: str
    fields: tuple
    generate: object


class StrategyRegistry:
    def __init__(self):
        self._strategies = {}
        self.combined = {}

    def register_combined(self, spec):
        if not isinstance(spec, CombinedSpec) or not spec.name or not callable(spec.generate):
            raise ValueError('A named CombinedSpec with a trusted CUDA callable is required')
        if not spec.fields or len(set(spec.fields)) != len(spec.fields) or any(not isinstance(field, str) or not field for field in spec.fields):
            raise ValueError('Combined CUDA fields must be unique nonempty strings')
        if spec.name in self.combined:
            raise ValueError('Combined CUDA analysis is already registered: ' + spec.name)
        self.combined[spec.name] = spec
        return spec

    def register(self, spec):
        if not isinstance(spec, StrategySpec) or not spec.name or not callable(spec.factory):
            raise ValueError('A named StrategySpec with a trusted callable is required')
        if spec.name in self._strategies:
            raise ValueError('Strategy is already registered: ' + spec.name)
        if len(set(spec.parameter_names)) != len(spec.parameter_names):
            raise ValueError('Parameter names must be unique')
        if len({feature.name for feature in spec.features}) != len(spec.features):
            raise ValueError('Feature names must be unique')
        self._strategies[spec.name] = spec
        return spec

    def resolve(self, name):
        try:
            return self._strategies[name]
        except KeyError:
            raise ValueError('Unregistered CUDA strategy: ' + str(name)) from None

    def names(self):
        return tuple(self._strategies)


registry = StrategyRegistry()
registry.register(StrategySpec('example_momentum', lambda project_path: momentum_strategy(),
    ('threshold', 'quantity'), (FeatureSpec('timestamp', 0, 'timestamp', 0, closed = False),)))

PATHFINDER_PARAMETERS = ('MST_Deadzone', 'MST_Bias', 'Swap_Ratio_S', 'Swap_Ratio_L',
    'Acc_Threshold_S', 'Acc_Threshold_L', 'TP_Threshold_S', 'TP_Threshold_L',
    'Impulse_Span_S', 'Impulse_Span_L', 'Acc_Step_S', 'Acc_Step_L', 'TP_Step_S', 'TP_Step_L',
    'Acc_MSTGain_S', 'Acc_MSTGain_L', 'TP_MSTGain_S', 'TP_MSTGain_L', 'Consec_Gain_S',
    'Consec_Gain_L', 'Price_Gain_S', 'Price_Gain_L', 'Loss_Threshold_S', 'Loss_Threshold_L')
registry.register(StrategySpec('PATHFINDER', pathfinder_strategy, PATHFINDER_PARAMETERS,
    (FeatureSpec('closed_1h', 5, 'closed', 0), FeatureSpec('closed_1m', 0, 'closed', 0),
     FeatureSpec('close', 0, 'kline', 5), FeatureSpec('MST', 5, 'indicator', 'MST', 'MST'),
     FeatureSpec('STS', 0, 'indicator', 'S', 'STS')), tef_function_type='PATHFINDER'))
for _name in ('target', 'sma'):
    registry.register(StrategySpec(_name, lambda project_path: target_strategy(), ('scale',),
        (FeatureSpec('direction', 0, 'external', 'GPU_DIRECTION'),
         FeatureSpec('target', 0, 'external', 'GPU_TARGET'))))


def bind_analysis_features(features, analysis_parameters):
    """Bind parsed Simulation analysisParams[interval][analysisCode] to features.

    Ambiguous matching indicators must be selected by an explicit analysisCode
    in the feature parameters, instead of silently choosing a configuration.
    """
    from dataclasses import replace
    result = []
    for feature in features:
        if feature.source != 'indicator':
            result.append(feature)
            continue
        requested = dict(feature.parameters).get('analysisCode')
        matches = [(code, params) for code, params in analysis_parameters.get(feature.interval, {}).items()
                   if code.split('_')[0] == feature.analysis and (requested is None or requested == code)]
        if len(matches) != 1:
            raise ValueError('Select exactly one active analysis configuration for ' + feature.name)
        result.append(replace(feature, parameters = tuple(matches[0][1].items())))
    return tuple(result)


def load_registry(project_path):
    """Rebuild trusted local gpu.py registrations in every spawned process."""
    import importlib.util
    from pathlib import Path
    from common.trade_strat.strategy_loader import normalizeStrategyType
    local = StrategyRegistry()
    local._strategies.update(registry._strategies)
    local.combined.update(registry.combined)
    from .tef import register_tefs
    register_tefs(local, project_path)
    root = Path(project_path).resolve() / 'sys/data/common/trading_strategies'
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        path = directory / 'gpu.py'
        if not path.is_file():
            continue
        normalized = normalizeStrategyType(directory.name)
        if directory.is_symlink() or path.is_symlink() or path.resolve().parent != root / directory.name:
            raise ValueError('GPU strategy module escapes its trusted directory')
        spec = importlib.util.spec_from_file_location('_atm_gpu_' + normalized, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        descriptor = module.GPU_STRATEGY
        if descriptor.name == 'example_momentum':
            local._strategies.pop('example_momentum', None)
        local.register(descriptor)
    root = Path(project_path).resolve() / 'sys/data/common/market-analysis'
    for path in sorted(root.glob('*/gpu.py')):
        if path.parent.is_symlink() or path.is_symlink() or path.resolve().parent.parent != root:
            raise ValueError('GPU combined module escapes its trusted directory')
        spec = importlib.util.spec_from_file_location('_atm_gpu_combined_' + path.parent.name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for descriptor in getattr(module, 'GPU_COMBINED', ()):
            local.register_combined(descriptor)
    return local
