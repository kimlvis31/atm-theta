"""Full-indicator fixtures for the existing read-only PATHFINDER replay.

Use the existing test-only model read-only from the original project:

    with fullMarketRegistry():
        configureAll(request, 'ATM_PAPER_FIXTURE_MLP_INTERVAL_CPU')
        # Existing CPU/GPU Simulation(..., path_project=str(PROJECT), ...).

All 50 positions reference the same model code and existing analysis config.
Only the minute analysis map is updated: 16 modules, with MST kept on the
existing hour interval. The original PATHFINDER source, first five inputs and
parameter calculation are retained. Extra fields force CUDA analysis to compute
the same configured modules which the original CPU analyzer already processes.

The existing model is an FP32 8x6 raw-kline MLP with hidden size 32. Model loading
uses the unchanged Simulation loaders. This helper creates no projects, models
or files and does not copy private strategy source.
Run through tests/run_tests.py: it supplies project/src, src/common, sys and the
test directories; no PYTHONPATH changes are made here. The registry context must
be entered in the actual Simulation process (it does not propagate via spawn).
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import re


MODEL_CODE = 'ATM_PAPER_FIXTURE_MLP_INTERVAL_CPU'
MINUTE_MODULES = ('SMA', 'EMA', 'WMA', 'BOL', 'DMIxADX', 'IVP', 'MFI', 'MMACD',
                  'NES', 'NNA', 'PSAR', 'STS', 'SWING', 'TPD', 'VOL', 'WOI')
ALL_MODULES = MINUTE_MODULES + ('MST',)


def _interval(configuration, interval):
    keys = [key for key in (interval, str(interval)) if key in configuration]
    if len(keys) != 1 or not isinstance(configuration[keys[0]], dict):
        raise ValueError('Full-market replay requires exactly one existing interval ' + str(interval))
    return configuration[keys[0]]


def _parameters(configuration):
    """Use the original CPU constructors, including their exact validation."""
    from common.market_analysis.analyzers import constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration
    parameters = {}
    for interval in (0, 5):
        parsed, invalid = constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration(
            currencyAnalysisConfiguration = _interval(configuration, interval))
        if invalid:
            raise ValueError('Full-market CPU analysis configuration is invalid: ' + str(dict(invalid)))
        parameters[interval] = parsed
    if len(parameters[0]) != 16 or {code.split('_')[0] for code in parameters[0]} != set(MINUTE_MODULES):
        raise ValueError('Expected exactly 16 minute analyses with no minute MST')
    if len(parameters[5]) != 1 or {code.split('_')[0] for code in parameters[5]} != {'MST'}:
        raise ValueError('Expected the existing single hour MST analysis')
    return parameters


def configureAll(request, model_code):
    """Update/return the integrated replay request; leave hour MST unchanged.

    One line per ordinary module, one IVP/MMACD/STS instance, and one shared NNA
    model are enabled. Existing STS values are preserved. No positions, trading
    parameters, available market ranges or model files are changed here.
    """
    if not isinstance(model_code, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', model_code):
        raise ValueError('A valid shared NNA model code is required')
    from test_gpu_analysis import STS_PARAMS
    configurations = deepcopy(request['currencyAnalysisConfigurations'])
    for configuration in configurations.values():
        minute = _interval(configuration, 0)
        hour_before = deepcopy(_interval(configuration, 5))
        # Suppress preexisting extra lines, so parsed analysisCode binding stays
        # unambiguous. MMACD's two/three MA declarations are set explicitly below.
        for key in tuple(minute):
            if key.endswith('_LineActive') and key.split('_')[0] in ALL_MODULES:
                minute[key] = False
        minute.update({code + '_Master': code != 'MST' for code in ALL_MODULES})
        for code in ('SMA', 'EMA', 'WMA', 'DMIxADX', 'MFI', 'NES', 'WOI'):
            minute.update({code + '_0_LineActive': True, code + '_0_NSamples': 14})
        minute.update(BOL_0_LineActive = True, BOL_0_NSamples = 14, BOL_0_BandWidth = 2., BOL_MAType = 'SMA',
                      VOL_0_LineActive = True, VOL_0_NSamples = 14, VOL_MAType = 'EMA',
                      IVP_NSamples = 5, IVP_GammaFactor = .1, IVP_DeltaFactor = 1.,
                      IVP_Prominence = .01, IVP_Distance = 2, IVP_Height = 0.,
                      MMACD_SignalNSamples = 4,
                      NNA_0_LineActive = True, NNA_0_NeuralNetworkCode = model_code, NNA_0_Alpha = .5, NNA_0_Beta = 2,
                      SWING_0_LineActive = True, SWING_0_SwingRange = .02,
                      TPD_0_LineActive = True, TPD_0_ViewLength = 4, TPD_0_NSamples = 14, TPD_0_NSamplesMA = 5)
        minute.update({'PSAR_0_LineActive': True, 'PSAR_0_AF0': .02, 'PSAR_0_AF+': .005, 'PSAR_0_AFMax': .2})
        for index, period in enumerate((3, 5, 8)):
            minute.update({'MMACD_MA' + str(index) + '_LineActive': True,
                           'MMACD_MA' + str(index) + '_NSamples': period})
        for key, value in STS_PARAMS.items():
            minute.setdefault('STS_' + key, value)
        _parameters(configuration)
        if _interval(configuration, 5) != hour_before:
            raise RuntimeError('Full-market setup changed the existing hour MST configuration')
    # Commit only after every configuration passes the original CPU validators.
    request['currencyAnalysisConfigurations'] = configurations
    return request


def fullMarketFeatures(base_features = None):
    """Return original PATHFINDER's first five fields plus all analysis outputs.

    Parameters select explicit analysisCode instances and are bound through the
    unchanged bind_analysis_features() against configureAll's CPU-built params.
    """
    from research.core.simulation.gpu.plugins import get_plugin
    from pathlib import Path
    from research.core.simulation.gpu.strategy_registry import FeatureSpec, load_registry
    base = tuple(load_registry(Path(__file__).resolve().parents[2]).resolve('PATHFINDER').features
                 if base_features is None else base_features)
    if len(base) < 5:
        raise ValueError('PATHFINDER must retain its original five leading features')
    result = list(base)
    existing = {(feature.interval, feature.analysis, feature.field) for feature in base if feature.source == 'indicator'}
    for code in ALL_MODULES:
        interval = 5 if code == 'MST' else 0
        analysis_code = code if code in ('IVP', 'MMACD', 'STS') else code + '_0'
        for field in get_plugin(code).FIELDS:
            key = (interval, code, field)
            if key not in existing:
                result.append(FeatureSpec('full_' + code + '_' + field, interval, 'indicator', field, code,
                    (('analysisCode', analysis_code),), closed = code != 'NNA'))
                existing.add(key)
    return tuple(result)


@contextmanager
def fullMarketRegistry():
    """Extend only this process's PATHFINDER declaration; restore it on exit."""
    from research.core.simulation.gpu.strategy_registry import registry
    original = registry._strategies['PATHFINDER']
    features = fullMarketFeatures(original.features)

    def factory(project):
        strategy = original.factory(project)
        # Required ABI metadata only: source and every strategy parameter stay
        # exactly as returned by the original private PATHFINDER factory.
        return replace(strategy, feature_count = len(features))

    registry._strategies['PATHFINDER'] = replace(original, factory = factory, features = features)
    try:
        yield registry._strategies['PATHFINDER']
    finally:
        registry._strategies['PATHFINDER'] = original
