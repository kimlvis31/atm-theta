"""Read-only Research market IPC adapter for CUDA jobs."""
import threading
import time
import math
from copy import deepcopy


def normalize_analysis_settings(settings):
    """Accept the existing parsed settings or canonical analysis configuration."""
    if not isinstance(settings, dict):
        raise ValueError('analysisSettings must map intervals to analysis configurations')
    from common.market_analysis import analyzers
    from common.constants import KLINE_INTERVAL_SECs
    result = {}
    for interval, configuration in settings.items():
        try:
            interval = int(interval)
        except (TypeError, ValueError):
            raise ValueError('Analysis interval must name a registered interval') from None
        if interval not in KLINE_INTERVAL_SECs or not isinstance(configuration, dict):
            raise ValueError('Invalid analysis interval or configuration')
        if interval in result:
            raise ValueError('Duplicate analysis interval')
        if any(key.startswith('NI_') or key.endswith('_Master') for key in configuration):
            configuration, invalid = analyzers.constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration(configuration)
            if invalid:
                raise ValueError('Invalid analysisSettings interval ' + str(interval))
        if any(not isinstance(code, str) or not isinstance(values, dict) for code, values in configuration.items()):
            raise ValueError('Each analysisCode must contain a parameter object')
        result[interval] = deepcopy(configuration)
    return result


class AnalysisParameterBinding:
    """Numeric search fields address interval.analysisCode.parameter exactly."""
    def __init__(self, features, settings):
        self.features = tuple(features)
        self.settings = normalize_analysis_settings(settings)
        self.selected = {}
        for feature in self.features:
            if feature.source != 'indicator':
                continue
            requested = dict(feature.parameters).get('analysisCode')
            matches = [code for code in self.settings.get(feature.interval, {})
                       if code.split('_')[0] == feature.analysis and (requested is None or code == requested)]
            if len(matches) != 1:
                raise ValueError('Select exactly one active analysis configuration for ' + feature.name)
            self.selected[(feature.interval, matches[0])] = feature.analysis

    def _target(self, name):
        pieces = name.split('.')
        if len(pieces) != 3 or not pieces[0].isdigit():
            raise ValueError('Analysis parameter name must be interval.analysisCode.parameter: ' + name)
        interval, code, parameter = int(pieces[0]), pieces[1], pieces[2]
        if (interval, code) not in self.selected or parameter in ('analysisCode', 'lineIndex') or parameter not in self.settings[interval][code]:
            raise ValueError('Analysis search field does not select a registered indicator parameter: ' + name)
        original = self.settings[interval][code][parameter]
        if type(original) not in (int, float):
            raise ValueError('Only numeric scalar analysis parameters can be searched: ' + name)
        from ..simulation.gpu.analysis import _STS_INTS
        integerFields = {'nSamples', 'viewLength', 'nSamplesMA', 'signal_nSamples', 'maxMANSamples', 'beta'}
        integer = parameter in (_STS_INTS if self.selected[(interval, code)] == 'STS' else integerFields)
        return interval, code, parameter, int if integer else float

    def resolve(self, values):
        settings = deepcopy(self.settings)
        for name, value in values.items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('Analysis search values must be finite numbers')
            interval, code, parameter, targetType = self._target(name)
            if targetType is int and value != int(value):
                raise ValueError('Analysis sample counts must remain integers: ' + name)
            settings[interval][code][parameter] = targetType(value)
        return settings

    def bind(self, values):
        from dataclasses import replace
        settings = self.resolve(values)
        result = []
        for feature in self.features:
            if feature.source != 'indicator':
                result.append(feature)
                continue
            requested = dict(feature.parameters).get('analysisCode')
            codes = [code for interval, code in self.selected if interval == feature.interval and
                     code.split('_')[0] == feature.analysis and (requested is None or requested == code)]
            result.append(replace(feature, parameters = tuple(settings[feature.interval][codes[0]].items())))
        return tuple(result)

    def validate_specs(self, specs):
        from ..simulation.gpu.analysis import AnalysisCache, _PACKAGES
        import torch
        validator = object.__new__(AnalysisCache)
        validator.precisions = {'price': 8, 'quantity': 8, 'quote': 8}
        bounds = {}
        for spec in specs:
            if spec.kind != 'analysis':
                continue
            interval, code, parameter, targetType = self._target(spec.name)
            if targetType is int and (spec.decimals != 0 or spec.minimum != int(spec.minimum) or spec.maximum != int(spec.maximum)):
                raise ValueError('Integer analysis parameters require integer bounds and decimals=0')
            bounds.setdefault(spec.scope, {})[spec.name] = (spec.fixed if spec.fixed is not None else spec.minimum,
                                                         spec.fixed if spec.fixed is not None else spec.maximum)
        for scope in bounds:
            active = {**bounds.get('shared', {}), **bounds[scope]}
            changed = {self._target(name)[:2] for name in active}
            for endpoint in (0, 1):
                settings = self.resolve({name: pair[endpoint] for name, pair in active.items()})
                for (interval, code), analysis in self.selected.items():
                    if (interval, code) not in changed:
                        continue
                    if analysis == 'IVP':
                        raise ValueError('IVP parameter search is unavailable in FP32 optimization; exact IVP requires FP64')
                    if analysis == 'NNA':
                        parameters = settings[interval][code]
                        if any(self._target(name)[2] not in ('alpha', 'beta') for name in active
                               if self._target(name)[:2] == (interval, code)):
                            raise ValueError('NNA search supports only alpha and beta; model selection and weights remain fixed')
                        if (type(parameters.get('alpha')) not in (int, float) or not .01 <= parameters['alpha'] <= 1 or
                                type(parameters.get('beta')) is not int or not 2 <= parameters['beta'] <= 20):
                            raise ValueError('NNA alpha must be in [.01,1] and beta an integer in [2,20]')
                        continue
                    if analysis not in _PACKAGES:
                        raise ValueError('Analysis parameter search is unsupported for ' + analysis)
                    _, packed = AnalysisCache._parameters(validator, analysis, settings[interval][code])
                    limits = torch.finfo(torch.float32)
                    if any(abs(value) > limits.max or (value != 0 and abs(value) <= limits.tiny * limits.eps / 2)
                           for value in packed):
                        raise ValueError('Analysis search bounds overflow or underflow FP32 computation')
            for (interval, code), analysis in self.selected.items():
                if (interval, code) not in changed:
                    continue
                def edge(parameter, endpoint):
                    return active.get(f'{interval}.{code}.{parameter}', (self.settings[interval][code][parameter],) * 2)[endpoint]
                if analysis == 'STS' and edge('MMACDFast', 1) >= edge('MMACDSlow', 0):
                    raise ValueError('STS search requires maximum MMACDFast < minimum MMACDSlow')
                if analysis == 'PSAR' and edge('start', 1) >= edge('maximum', 0):
                    raise ValueError('PSAR search requires maximum start < minimum maximum')

def validate_market(data):
    source = data.get('data', {})
    if set(source) != {'market'} or not isinstance(source['market'], dict):
        raise ValueError('data requires only market settings')
    market = source['market']
    if set(market) - {'simulationRange', 'timeoutSeconds', 'analysisSettings'}:
        raise ValueError('Unknown market settings')
    from .simulation_input import _range
    span = list(_range(market.get('simulationRange'), 'data.market.simulationRange'))
    if any((v % 60 for v in span)):
        raise ValueError('simulationRange requires UTC minute seconds with exclusive end')
    timeout = market.get('timeoutSeconds', 60)
    if type(timeout) not in (int, float) or not 0 < timeout <= 600:
        raise ValueError('timeoutSeconds must be positive and <=600')
    if (span[1] - span[0]) // 60 + 1 > data.get('memoryLimitMiB', 1024) * 1024 * 1024 // 4096 // len(data['symbols']):
        raise ValueError('Market range exceeds conservative host/device memory budget')
    if data['strategy'] == 'PATHFINDER' and (not isinstance(market.get('analysisSettings'), dict)):
        raise ValueError('PATHFINDER requires explicit analysisSettings keyed by interval')
    return dict(market, simulationRange=span)

def fetch_rows(ipc, symbol, target, span, timeout, should_stop=None):
    """Console MAIN polling dispatches this callback; worker only waits."""
    ready = threading.Event()
    box = []

    def receive(responder, requestID, functionResult):
        if responder == 'DATAMANAGER':
            box.append(functionResult)
            ready.set()
    request = ipc.sendFAR(targetProcess='DATAMANAGER', functionID='fetchMarketData', functionParams={'symbol': symbol, 'target': target, 'fetchRange': span}, farrHandler=receive, farrHandlerThread=0)
    if request is None:
        raise RuntimeError('Research market request could not be dispatched')
    deadline = time.monotonic() + timeout
    try:
        while not ready.wait(0.05):
            if should_stop is not None and should_stop():
                from ..optimization.parameter_optimizer import OptimizationCancelled
                raise OptimizationCancelled()
            if ready.is_set():
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('Research market request timed out')
        response = box[0]
        if not isinstance(response, dict) or response.get('result') != 'SDF':
            raise ValueError('Research market fetch failed: ' + str(response.get('result') if isinstance(response, dict) else 'invalid response'))
        rows = response.get('data')
        expected = list(range(span[0], span[1] + 1, 60))
        if not isinstance(rows, (list, tuple)) or len(rows) != len(expected) or [row[0] for row in rows] != expected:
            raise ValueError('Market response must cover every requested minute exactly')
        return {row[0]: row for row in rows}
    finally:
        if not ready.is_set():
            ipc.cancelFAR(request)

def load_market(job, ipc, should_stop=None):
    import torch
    from ..simulation.gpu.strategy_registry import load_registry, bind_analysis_features, FeatureSpec
    from ..simulation.gpu.pipeline import build_analysis
    from ..simulation.gpu.precision import resolve_precision
    from ..simulation.gpu.analysis import _REQUIRED
    data = job['input']
    selectedPrecision = resolve_precision(job.get('kind', 'simulation'), data.get('precision', 32))
    dataPrecision = 64 if selectedPrecision == 64 else 32
    market = validate_market(data)
    if ipc is None:
        raise ValueError('Market jobs require the Research console IPC adapter')
    spec = job.get('_strategySpec') or load_registry(job['project']).resolve(data['strategy'])
    features = spec.features
    settings = {}
    if data['strategy'] != 'sma' and any((f.source == 'external' for f in features)):
        raise ValueError('Strategy requires external features unavailable from market data')
    if any((feature.source == 'indicator' for feature in features)):
        if not isinstance(market.get('analysisSettings'), dict):
            raise ValueError('Indicator strategies require explicit market analysisSettings')
        settings = normalize_analysis_settings(market['analysisSettings'])
        features = bind_analysis_features(features, settings)
    models = {}
    modelBytes = 0
    if any(feature.source == 'indicator' and feature.analysis == 'NNA' for feature in features):
        from ..simulation.gpu.nna import load_nna_models, nna_requirements
        allocationStart = torch.cuda.memory_allocated()
        models = load_nna_models(job['project'], features)
        modelBytes = torch.cuda.memory_allocated() - allocationStart
    targets = {'kline'}
    if data.get('considerSlippage', False):
        targets.add('depth')
    if models:
        targets.update(nna_requirements(models)[0])
    for feature in features:
        if feature.source == 'indicator':
            targets.update(_REQUIRED.get(feature.analysis, ('kline',)))
        elif feature.source in ('depth', 'metric', 'aggTrade'):
            targets.add(feature.source)
    raw = {}
    precisions = {}
    for symbol, config in zip(data['symbols'], job['configs']):
        raw[symbol] = {}
        start, end = market['simulationRange']
        for target in sorted(targets):
            rows = {}
            for first in range(start, end, 1440 * 60):
                rows.update(fetch_rows(ipc, symbol, target, [first, min(end, first + 1440 * 60) - 60], market.get('timeoutSeconds', 60), should_stop))
            raw[symbol][target] = rows
        precisions[symbol] = {'price': config.price_precision, 'quantity': config.quantity_precision, 'quote': config.quote_precision}
    limit = data.get('memoryLimitMiB', 1024) * 1024 * 1024
    analysisLimit = limit - modelBytes
    if analysisLimit < limit // 4:
        raise MemoryError('GPU inference model leaves insufficient memory for market analysis')
    analysisParameters = {symbol: settings for symbol in data['symbols']}
    analysisSpecs = [entry for entry in data.get('parameterSpecs', ()) if entry.get('kind', 'strategy') == 'analysis']
    if analysisSpecs and data['strategy'] != 'sma':
        from ..simulation.gpu.pipeline import prepare_market
        binding = AnalysisParameterBinding(spec.features, market['analysisSettings'])
        context = prepare_market(raw, precisions, features, precision = dataPrecision, max_bytes = analysisLimit,
                                 include_depth = data.get('considerSlippage', False),
                                 analysis_parameters = analysisParameters, models = models)
        job['_timestamps'] = torch.tensor(context.timestamps, dtype = torch.int64, device = context.prices.device)
        if context.depth is not None:
            job['_depth'] = context.depth
        def build(parameters, *, should_stop = None):
            context.analysis_parameters = {symbol: binding.resolve(parameters[symbol]) for symbol in context.symbols}
            selected = {symbol: binding.bind(parameters[symbol]) for symbol in context.symbols}
            output = context.build_features(selected, should_stop = should_stop)
            if callable(getattr(build, 'memory_check', None)):
                build.memory_check()
            return output
        build.resolve_settings = lambda parameters: {symbol: binding.resolve(values) for symbol, values in parameters.items()}
        build.close = context.clear
        return context.prices, None, build, job.get('_strategy') or spec.build(job['project'])
    selectedFeatures = (FeatureSpec('timestamp', 0, 'timestamp', 0, closed=False),) if data['strategy'] == 'sma' else features
    if data.get('considerSlippage', False):
        from types import SimpleNamespace
        from ..simulation.gpu.pipeline import prepare_market
        context = prepare_market(raw, precisions, selectedFeatures, precision = dataPrecision, max_bytes = analysisLimit,
                                 include_depth = True, analysis_parameters = analysisParameters, models = models)
        job['_depth'] = context.depth
        result = SimpleNamespace(prices = context.prices, features = context.build_features(
            {symbol: selectedFeatures for symbol in context.symbols}, should_stop = should_stop))
        result.timestamps = context.timestamps
        context.clear()
    else:
        result = build_analysis(raw, precisions, selectedFeatures, precision=dataPrecision, max_bytes=analysisLimit,
                                analysis_parameters = analysisParameters, models = models)
    if hasattr(result, 'timestamps'):
        job['_timestamps'] = torch.tensor(result.timestamps, dtype = torch.int64, device = result.prices.device)
    builder = None
    if data['strategy'] == 'sma':
        symbols = tuple(raw)
        tables = torch.stack([torch.tensor([row[:11] for row in raw[symbol]['kline'].values()], device='cuda', dtype=result.prices.dtype) for symbol in symbols])
        builder = build_sma_analysis(tables, result.prices, job['configs'], symbols, limit)
    return (result.prices, None if builder is not None else result.features, builder, job.get('_strategy') or spec.build(job['project']))

def build_sma_analysis(raw, prices, configs, symbols, memory_limit):
    import torch
    from ..simulation.gpu.analysis import AnalysisCache
    symbols = tuple(symbols)
    dataPrecision = 64 if prices.dtype == torch.float64 else 32
    caches = [AnalysisCache({0: {'kline': raw[index]}}, {'price': config.price_precision, 'quantity': config.quantity_precision, 'quote': config.quote_precision}, precision=dataPrecision, max_bytes=min(128 * 1024 * 1024, memory_limit // 4 // len(symbols))) for index, config in enumerate(configs)]

    def build(parameters, *, should_stop=None):
        columns = []
        for index, symbol in enumerate(symbols):
            if should_stop is not None and should_stop():
                from ..optimization.parameter_optimizer import OptimizationCancelled
                raise OptimizationCancelled()
            values = parameters[symbol]
            if set(values) != {'nSamples'} or int(values['nSamples']) != values['nSamples'] or values['nSamples'] < 2:
                raise ValueError('SMA requires integer nSamples >=2')
            sma = caches[index].get(0, 'SMA', {'nSamples': int(values['nSamples'])})['SMA']
            columns.append(torch.stack((torch.where(prices[index, :, 3] >= sma, 1.0, -1.0), torch.isfinite(sma).to(prices.dtype)), dim=-1))
        return torch.stack(columns)
    build.close = caches.clear
    return build
