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
    def __init__(self, features, settings, combined_settings=None):
        self.features = tuple(features)
        self.settings = normalize_analysis_settings(settings)
        self.combined = normalize_combined_settings(combined_settings or {})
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
        for configuration in self.combined.values():
            for dependency in configuration.get('dependencies', ()):
                if dependency['source'] == 'analysis':
                    interval, code = dependency['intervalID'], dependency['target']
                    if code not in self.settings.get(interval, {}):
                        raise ValueError('Missing combined indicator dependency: ' + code)
                    self.selected[(interval, code)] = code.split('_')[0]
        if ('NNA' in self.selected.values() or
                any(configuration['analysisType'] == 'NNA' for configuration in self.combined.values())):
            for interval, entries in self.settings.items():
                for code in entries:
                    self.selected[(interval, code)] = code.split('_')[0]

    def _combined_target(self, name):
        pieces = name.split('.')
        if (len(pieces) == 3 and pieces[0] == 'combined' and pieces[1] in self.combined and
                self.combined[pieces[1]]['analysisType'] != 'NNA' and pieces[2] == 'minInterval'):
            return pieces[1], pieces[2], float
        if (len(pieces) == 3 and pieces[0] == 'combined' and pieces[1] in self.combined and
                self.combined[pieces[1]]['analysisType'] == 'NNA' and pieces[2] in ('alpha', 'beta')):
            return pieces[1], pieces[2], int if pieces[2] == 'beta' else float
        if (len(pieces) != 4 or pieces[0] != 'combined' or pieces[2] != 'params' or
                pieces[1] not in self.combined or self.combined[pieces[1]]['analysisType'] == 'NNA' or
                pieces[3] not in self.combined[pieces[1]]['params']):
            raise ValueError('Combined search field must be combined.code.params.parameter: ' + name)
        original = self.combined[pieces[1]]['params'][pieces[3]]
        if type(original) not in (int, float):
            raise ValueError('Only numeric combined callback parameters can be searched: ' + name)
        return pieces[1], pieces[3], type(original)

    def resolve_combined(self, values):
        result = deepcopy(self.combined)
        for name, value in values.items():
            if not name.startswith('combined.'):
                continue
            code, parameter, targetType = self._combined_target(name)
            if type(value) not in (int, float) or not math.isfinite(value) or (targetType is int and int(value) != value):
                raise ValueError('Combined search values must be finite and preserve integer parameters: ' + name)
            if name == 'combined.' + code + '.minInterval':
                if value < 0:
                    raise ValueError('Combined minInterval must remain nonnegative seconds')
                result[code][parameter] = value
            elif result[code]['analysisType'] == 'NNA':
                if not (.01 <= value <= 1 if parameter == 'alpha' else 2 <= value <= 20):
                    raise ValueError('Combined NNA alpha/beta are outside their supported range')
                result[code][parameter] = targetType(value)
            else:
                result[code]['params'][parameter] = targetType(value)
        return result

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
        integerFields = {'nSamples', 'viewLength', 'nSamplesMA', 'signal_nSamples', 'maxMANSamples', 'beta', 'distance'}
        integer = parameter in (_STS_INTS if self.selected[(interval, code)] == 'STS' else integerFields)
        return interval, code, parameter, int if integer else float

    def resolve(self, values):
        settings = deepcopy(self.settings)
        for name, value in values.items():
            if name.startswith('combined.'):
                self.resolve_combined({name: value})
                continue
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
            if spec.name.startswith('combined.'):
                _, _, targetType = self._combined_target(spec.name)
                if targetType is int and (spec.decimals != 0 or spec.minimum != int(spec.minimum) or spec.maximum != int(spec.maximum)):
                    raise ValueError('Integer combined parameters require integer bounds and decimals=0')
                for value in (spec.minimum, spec.maximum):
                    self.resolve_combined({spec.name: value})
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

def normalize_combined_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError('combinedSettings must map codes to callback configurations')
    result = deepcopy(settings)
    for code, configuration in result.items():
        if (not isinstance(code, str) or not code or '.' in code or not isinstance(configuration, dict) or
                set(configuration) - {'analysisType', 'minInterval', 'dependencies', 'params', 'nnCode', 'alpha', 'beta'} or
                not isinstance(configuration.get('analysisType'), str) or
                type(configuration.get('minInterval', 0)) not in (int, float) or
                not math.isfinite(configuration.get('minInterval', 0)) or configuration.get('minInterval', 0) < 0 or
                not isinstance(configuration.get('dependencies', []), list) or
                not isinstance(configuration.get('params', {}), dict)):
            raise ValueError('Invalid combinedSettings configuration: ' + str(code))
        if configuration['analysisType'] == 'NNA':
            if (not isinstance(configuration.get('nnCode'), str) or not configuration['nnCode'] or
                    type(configuration.get('alpha', .5)) not in (int, float) or not .01 <= configuration.get('alpha', .5) <= 1 or
                    type(configuration.get('beta', 2)) is not int or not 2 <= configuration.get('beta', 2) <= 20):
                raise ValueError('Combined NNA requires fixed nnCode and valid alpha/beta')
        configuration.setdefault('dependencies', [])
        configuration.setdefault('params', {})
        for dependency in configuration['dependencies']:
            if (not isinstance(dependency, dict) or dependency.get('source') not in ('raw', 'aggregated', 'analysis', 'combined') or
                    not isinstance(dependency.get('target'), str) or
                    type(dependency.get('referenceLength')) is not int or dependency['referenceLength'] < 1 or
                    (dependency['source'] in ('aggregated', 'analysis') and type(dependency.get('intervalID')) is not int)):
                raise ValueError('Invalid combinedSettings dependency: ' + code)
    return result


def validate_market(data, *, streaming=False, strategy_specs=None):
    source = data.get('data', {})
    if set(source) != {'market'} or not isinstance(source['market'], dict):
        raise ValueError('data requires only market settings')
    market = source['market']
    if set(market) - {'simulationRange', 'timeoutSeconds', 'analysisSettings', 'combinedSettings',
                      'analysisSettingsBySymbol', 'combinedSettingsBySymbol', 'externalInputs'}:
        raise ValueError('Unknown market settings')
    for name in ('analysisSettingsBySymbol', 'combinedSettingsBySymbol', 'externalInputs'):
        if name in market and (not isinstance(market[name], dict) or set(market[name]) - set(data['symbols'])):
            raise ValueError(name + ' must map configured symbols to settings')
    for settings in market.get('analysisSettingsBySymbol', {}).values():
        normalize_analysis_settings(settings)
    for settings in market.get('combinedSettingsBySymbol', {}).values():
        normalize_combined_settings(settings)
    normalize_combined_settings(market.get('combinedSettings', {}))
    from .simulation_input import _range
    span = list(_range(market.get('simulationRange'), 'data.market.simulationRange'))
    if any((v % 60 for v in span)):
        raise ValueError('simulationRange requires UTC minute seconds with exclusive end')
    timeout = market.get('timeoutSeconds', 60)
    if type(timeout) not in (int, float) or not 0 < timeout <= 600:
        raise ValueError('timeoutSeconds must be positive and <=600')
    for symbol, spec in (strategy_specs or {}).items():
        if (any(feature.source == 'indicator' for feature in spec.features)
                and not isinstance(market.get('analysisSettingsBySymbol', {}).get(
                    symbol, market.get('analysisSettings')), dict)):
            raise ValueError('Indicator strategies require explicit analysisSettings keyed by interval')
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

def _partial_limit_liquidity(job, raw, symbols, timestamps, prices):
    """Preserve execution-bar volume and provenance in the engine format."""
    if not job['input'].get('partialLimitFills', False):
        return
    import torch
    needed = len(symbols) * len(timestamps) * 3 * prices.element_size()
    from .gpu_jobs import _available_gpu_bytes
    free=_available_gpu_bytes(job,'liquidity',prices.device)
    if needed * 2 > free:
        raise MemoryError('Partial LIMIT liquidity conversion exceeds currently available CUDA memory')
    rows = []
    for symbol in symbols:
        table = raw[symbol]['kline']
        if any(timestamp not in table or len(table[timestamp]) <= 12 for timestamp in timestamps):
            raise ValueError('Partial LIMIT fills require aligned kline volume, taker-buy volume and source metadata')
        rows.append([[float('nan') if table[timestamp][column] is None else table[timestamp][column]
                      for column in (7, 9, 12)] for timestamp in timestamps])
    job['_liquidity'] = torch.tensor(rows, dtype = prices.dtype, device = prices.device)


def load_market(job, ipc, should_stop=None):
    import torch
    from ..simulation.gpu.strategy_registry import load_registry, bind_analysis_features, FeatureSpec
    from ..simulation.gpu.pipeline import build_analysis
    from ..simulation.gpu.precision import resolve_precision
    from ..simulation.gpu.analysis import _REQUIRED
    data = job['input']
    from .gpu_jobs import _available_gpu_bytes
    _available_gpu_bytes(job,'market')
    if (isinstance(data['strategy'], dict) or any(key in data['data']['market'] for key in
            ('analysisSettingsBySymbol', 'combinedSettingsBySymbol', 'externalInputs')) or
            (job.get('kind') == 'optimization' and
             getattr(job.get('_strategy'), 'continuation_safe', False))):
        from .gpu_market_mixed import load_market as load_selected_market
        return load_selected_market(job, ipc, should_stop=should_stop)
    from .gpu_jobs import _job_precision_groups
    groups=_job_precision_groups(data,job.get('kind','simulation'))
    selectedPrecision = groups.analysis
    spec = job.get('_strategySpec') or load_registry(job['project']).resolve(data['strategy'])
    market = validate_market(data, strategy_specs={symbol: spec for symbol in data['symbols']})
    if ipc is None:
        raise ValueError('Market jobs require the Research console IPC adapter')
    features = spec.features
    settings = normalize_analysis_settings(market.get('analysisSettings', {}))
    combined = normalize_combined_settings(market.get('combinedSettings', {}))
    hasCombined = any(feature.source == 'combined' for feature in features)
    if hasCombined and not combined:
        raise ValueError('Combined strategy features require market combinedSettings')
    if combined and not hasCombined:
        raise ValueError('combinedSettings requires a strategy with combined features')
    if spec.input_kind != 'kline_window' and any((f.source == 'external' for f in features)):
        raise ValueError('Strategy requires external features unavailable from market data')
    if any((feature.source == 'indicator' for feature in features)):
        if not isinstance(market.get('analysisSettings'), dict):
            raise ValueError('Indicator strategies require explicit market analysisSettings')
        settings = normalize_analysis_settings(market['analysisSettings'])
        features = bind_analysis_features(features, settings)
    preparationFeatures = list(features)
    if combined:
        from ..simulation.gpu.plugins import get_plugin
        for configuration in combined.values():
            for dependency in configuration['dependencies']:
                source, target = dependency['source'], dependency['target']
                if source == 'combined':
                    continue
                interval = 0 if source == 'raw' else dependency['intervalID']
                if source == 'analysis':
                    parameters = settings.get(interval, {}).get(target)
                    if parameters is None:
                        raise ValueError('Missing combined analysis dependency: ' + target)
                    preparationFeatures.append(FeatureSpec('_dependency_' + str(len(preparationFeatures)), interval,
                        'indicator', get_plugin(target.split('_')[0]).FIELDS[0], target.split('_')[0], tuple(parameters.items()), closed=False))
                else:
                    preparationFeatures.append(FeatureSpec('_dependency_' + str(len(preparationFeatures)), interval, target, 2, closed=False))
    models = {}
    modelFeatures = list(preparationFeatures)
    for configuration in combined.values():
        if configuration['analysisType'] == 'NNA':
            modelFeatures.append(FeatureSpec('_combined_model_' + str(len(modelFeatures)), 0,
                'indicator', 'NNA', 'NNA', (('nnCode', configuration['nnCode']),)))
    if any(feature.source == 'indicator' and feature.analysis == 'NNA' for feature in modelFeatures):
        from ..simulation.gpu.nna import load_nna_models, nna_requirements
        modelOptions = {'analysis_parameters': {symbol: settings for symbol in data['symbols']},
                        'include_configured': True} if hasCombined else {}
        models = load_nna_models(job['project'], modelFeatures,inference_precision=groups.inference, **modelOptions)
        for configuration in combined.values():
            if configuration['analysisType'] != 'NNA':
                continue
            model = models[configuration['nnCode']]
            configuration['dependencies'] = [{**item, 'referenceLength': model.getNKlines()} for item in model.getInputs()]
            configuration['minInterval'] = model.getMinInterval()
            for dependency in configuration['dependencies']:
                if dependency['source'] == 'combined':
                    continue
                interval = 0 if dependency['source'] == 'raw' else dependency['intervalID']
                target = dependency['target']
                if dependency['source'] == 'analysis':
                    parameters = settings.get(interval, {}).get(target)
                    if parameters is None:
                        raise ValueError('Missing combined NNA indicator dependency: ' + target)
                    from ..simulation.gpu.plugins import get_plugin
                    preparationFeatures.append(FeatureSpec('_dependency_' + str(len(preparationFeatures)), interval,
                        'indicator', get_plugin(target.split('_')[0]).FIELDS[0], target.split('_')[0], tuple(parameters.items()), closed=False))
                else:
                    preparationFeatures.append(FeatureSpec('_dependency_' + str(len(preparationFeatures)), interval, target, 2, closed=False))
    targets = {'kline'}
    if data.get('considerSlippage', False):
        targets.add('depth')
    if models:
        ordinaryModels = {code: model for code, model in models.items()
                          if code not in {entry.get('nnCode') for entry in combined.values()}}
        if ordinaryModels:
            targets.update(nna_requirements(ordinaryModels)[0])
    for feature in preparationFeatures:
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
    limit = _available_gpu_bytes(job,'analysis')
    analysisLimit = limit
    analysisParameters = {symbol: settings for symbol in data['symbols']}
    analysisSpecs = [entry for entry in data.get('parameterSpecs', ()) if entry.get('kind', 'strategy') == 'analysis']
    optimizeIndicators = job.get('kind') == 'optimization' and any(
        feature.source == 'indicator' for feature in spec.features)
    if (analysisSpecs or hasCombined or optimizeIndicators) and spec.input_kind != 'kline_window':
        from ..simulation.gpu.pipeline import prepare_market
        from ..optimization.market_analysis import MarketAnalysisBuilder
        binding = AnalysisParameterBinding(spec.features, market.get('analysisSettings', {}), combined)
        context = prepare_market(raw, precisions, preparationFeatures, precision = selectedPrecision,engine_precision=groups.engine,max_bytes = analysisLimit,
                                 include_depth = data.get('considerSlippage', False),
                                 analysis_parameters = analysisParameters, models = models, workload=data.get('gpuWorkload', {}))
        history = MarketAnalysisBuilder(context, raw, registry=load_registry(job['project']),
                                        execution_scope=job.get('_executionScope'))
        job['_timestamps'] = torch.tensor(context.timestamps, dtype = torch.int64, device = context.prices.device)
        _partial_limit_liquidity(job, raw, context.symbols, context.timestamps, context.prices)
        if context.depth is not None:
            job['_depth'] = context.depth
        from threading import Lock
        build_lock = Lock()
        def calculate(parameters, *, should_stop = None):
            context.analysis_parameters = {symbol: binding.resolve(parameters[symbol]) for symbol in context.symbols}
            selected = {symbol: binding.bind(parameters[symbol]) for symbol in context.symbols}
            history.combined = {symbol: binding.resolve_combined(parameters[symbol]) for symbol in context.symbols}
            history.memory_check = getattr(build, 'memory_check', None)
            output = history.build_features(selected, should_stop = should_stop)
            if callable(getattr(build, 'memory_check', None)):
                build.memory_check()
            return output
        def build(parameters, *, should_stop=None):
            if not build_lock.acquire(blocking=False):
                raise RuntimeError('Market builder cannot run concurrent or recursive calls.')
            try:
                return calculate(parameters,should_stop=should_stop)
            finally:
                build_lock.release()
        build.resolve_settings = lambda parameters: {symbol: binding.resolve(values) for symbol, values in parameters.items()}
        build.resolve_combined_settings = lambda parameters: {symbol: binding.resolve_combined(values) for symbol, values in parameters.items()}
        def close():
            history.clear()
            context.clear()
        build.close = close
        build.history = history
        build.execution_scope = history.execution_scope
        def prefetch_many(parameter_groups, *, should_stop=None):
            if not build_lock.acquire(blocking=False):
                raise RuntimeError('Market builder cannot prefetch during an active call.')
            try:
                history.memory_check = getattr(build, 'memory_check', None)
                groups = (({symbol:binding.bind(parameters[symbol]) for symbol in context.symbols},
                           {symbol:binding.resolve(parameters[symbol]) for symbol in context.symbols})
                          for parameters in parameter_groups)
                history.prefetch(groups, should_stop=should_stop)
            finally:
                build_lock.release()
        build.prefetch_many = prefetch_many
        history.combined = {symbol:binding.resolve_combined({}) for symbol in context.symbols}
        build.overlap_safe = history.overlap_safe({symbol:binding.bind({}) for symbol in context.symbols})
        def configure_parallelism(capacity):
            if not build_lock.acquire(blocking=False):
                raise RuntimeError('Market builder cannot change parallelism during an active call.')
            try:
                history.parallelism = min(2,capacity) if context.prices.is_cuda else 1
                build.workspace_bytes = history.workspace_limit * history.parallelism
            finally:
                build_lock.release()
        build.configure_parallelism = configure_parallelism
        configure_parallelism(2)
        if job.get('kind', 'optimization') == 'simulation':
            try:
                output = build({symbol: {} for symbol in context.symbols}, should_stop=should_stop)
            finally:
                close()
            return context.prices, output, None, job.get('_strategy') or spec.build(job['project'])
        return context.prices, None, build, job.get('_strategy') or spec.build(job['project'])
    selectedFeatures = (FeatureSpec('timestamp', 0, 'timestamp', 0, closed=False),) if spec.input_kind == 'kline_window' else features
    if data.get('considerSlippage', False):
        from types import SimpleNamespace
        from ..simulation.gpu.pipeline import prepare_market
        context = prepare_market(raw, precisions, selectedFeatures, precision = selectedPrecision,engine_precision=groups.engine,max_bytes = analysisLimit,
                                 include_depth = True, analysis_parameters = analysisParameters, models = models, workload=data.get('gpuWorkload', {}))
        job['_depth'] = context.depth
        result = SimpleNamespace(prices = context.prices, features = context.build_features(
            {symbol: selectedFeatures for symbol in context.symbols}, should_stop = should_stop))
        result.timestamps = context.timestamps
        context.clear()
    else:
        result = build_analysis(raw, precisions, selectedFeatures, precision=selectedPrecision,engine_precision=groups.engine,max_bytes=analysisLimit,
                                analysis_parameters = analysisParameters, models = models, workload=data.get('gpuWorkload', {}))
    if hasattr(result, 'timestamps'):
        job['_timestamps'] = torch.tensor(result.timestamps, dtype = torch.int64, device = result.prices.device)
    if data.get('partialLimitFills', False):
        if not hasattr(result, 'timestamps'):
            raise ValueError('Partial LIMIT fills require aligned market timestamps')
        _partial_limit_liquidity(job, raw, tuple(raw), result.timestamps, result.prices)
    builder = None
    if spec.input_kind == 'kline_window':
        symbols = tuple(raw)
        tables = torch.stack([torch.tensor([row[:11] for row in raw[symbol]['kline'].values()], device='cuda',
            dtype=torch.float64 if selectedPrecision==64 else torch.float32) for symbol in symbols])
        builder = build_sma_analysis(tables, result.prices, job['configs'], symbols, _available_gpu_bytes(job,'analysis'),
                                     execution_scope=job.get('_executionScope'),analysis_precision=selectedPrecision,input_spec=spec)
    return (result.prices, None if builder is not None else result.features, builder, job.get('_strategy') or spec.build(job['project']))

def build_sma_analysis(raw, prices, configs, symbols, memory_limit, *, execution_scope=None,analysis_precision=None,input_spec=None):
    from ..simulation.gpu.builtin_strategies import window_input_defaults
    indicator, field, transform = (window_input_defaults() if input_spec is None else
        (input_spec.input_indicator, input_spec.input_field, input_spec.input_transform))
    from threading import Lock
    import torch
    from ..simulation.gpu.analysis import AnalysisCache
    from ..simulation.gpu.indicator_batch import get_many
    symbols = tuple(symbols)
    dataPrecision = (64 if prices.dtype == torch.float64 else 32) if analysis_precision is None else analysis_precision
    from ..simulation.gpu.precision import effective_analysis_precision
    dataPrecision = effective_analysis_precision(dataPrecision)
    analysis_dtype=torch.float64 if dataPrecision==64 else torch.float32
    caches = [AnalysisCache({0: {'kline': raw[index]}}, {'price': config.price_precision, 'quantity': config.quantity_precision, 'quote': config.quote_precision}, precision=dataPrecision, max_bytes=min(128 * 1024 * 1024, memory_limit // 4 // len(symbols))) for index, config in enumerate(configs)]
    workspace = memory_limit // 4
    parallelism = min(2,len(symbols)) if prices.is_cuda else 1
    streams = ()
    stream_device = prices.device
    build_lock = Lock()
    build_ready = None
    from ..optimization.execution_scope import ExecutionScope
    scope = execution_scope or ExecutionScope()
    if not isinstance(scope,ExecutionScope):
        raise TypeError('execution_scope must be an optimization ExecutionScope.')

    def sma_parameters(symbol,parameters):
        values = parameters[symbol]
        if set(values) != {'nSamples'} or int(values['nSamples']) != values['nSamples'] or values['nSamples'] < 2:
            raise ValueError(f'{indicator} requires integer nSamples >=2')
        return {'nSamples':int(values['nSamples'])}

    def column(index,symbol,parameters):
        sma = caches[index].get(0,indicator,sma_parameters(symbol,parameters))[field]
        if sma.is_cuda:
            sma.record_stream(torch.cuda.current_stream(prices.device))
        return transform(prices[index], sma, dtype=analysis_dtype)

    def calculate(parameters, *, should_stop=None):
        nonlocal streams
        from contextlib import nullcontext
        columns = []
        caller = torch.cuda.current_stream(prices.device) if prices.is_cuda else None
        if parallelism>1 and not streams:
            streams = scope.streams('preparation',build,stream_device)
        used = streams[:parallelism] if parallelism>1 else ()
        try:
            for symbol in symbols:
                if should_stop is not None and should_stop():
                    from ..optimization.parameter_optimizer import OptimizationCancelled
                    raise OptimizationCancelled()
                sma_parameters(symbol,parameters)
            get_many([(cache,0,indicator,sma_parameters(symbol,parameters)) for cache,symbol in zip(caches,symbols)])
            for stream in used:
                stream.wait_stream(caller)
                raw.record_stream(stream); prices.record_stream(stream)
            for index,symbol in enumerate(symbols):
                if should_stop is not None and should_stop():
                    from ..optimization.parameter_optimizer import OptimizationCancelled
                    raise OptimizationCancelled()
                stream = used[index%len(used)] if used else None
                with torch.cuda.stream(stream) if stream is not None else nullcontext():
                    columns.append(column(index,symbol,parameters))
            for stream in used:
                caller.wait_stream(stream)
            for value in columns:
                if caller is not None:
                    value.record_stream(caller)
            return torch.stack(columns)
        except BaseException as error:
            for stream in used:
                try:
                    stream.synchronize()
                except Exception as cleanup_error:
                    if hasattr(error,'add_note'):
                        error.add_note(f'{indicator} stream cleanup failed: '+str(cleanup_error))
            raise
    def build(parameters, *, should_stop=None):
        nonlocal build_ready
        if not build_lock.acquire(blocking=False):
            raise RuntimeError(f'{indicator} builder cannot run concurrent or recursive calls.')
        try:
            if prices.device != stream_device or raw.device != stream_device:
                raise ValueError(f'{indicator} builder cannot change its price/raw device.')
            caller = torch.cuda.current_stream(stream_device) if prices.is_cuda else None
            if caller is not None and build_ready is not None:
                caller.wait_event(build_ready)
            try:
                from contextlib import nullcontext
                with scope.use('preparation',build,stream_device) if prices.is_cuda else nullcontext():
                    output = calculate(parameters,should_stop=should_stop)
            except BaseException as error:
                if caller is not None:
                    try:
                        caller.synchronize()
                    except Exception as cleanup_error:
                        if hasattr(error,'add_note'):
                            error.add_note(f'{indicator} caller stream cleanup failed: '+str(cleanup_error))
                raise
            if caller is not None:
                if build_ready is None:
                    build_ready = torch.cuda.Event()
                build_ready.record(caller)
            return output
        finally:
            build_lock.release()
    def close():
        for cache in caches:
            cache.clear()
        caches.clear()
    build.close = close
    build.execution_scope = scope
    build.overlap_safe = True
    def prefetch_many(parameter_groups, *, should_stop=None):
        nonlocal build_ready
        if not build_lock.acquire(blocking=False):
            raise RuntimeError(f'{indicator} builder cannot prefetch during an active call.')
        try:
            caller = torch.cuda.current_stream(stream_device)
            if build_ready is not None:
                caller.wait_event(build_ready)
            requests, seen = [], set()
            used = [0]*len(caches)
            counts = [0]*len(caches)
            for parameters in parameter_groups:
                for index,(cache,symbol) in enumerate(zip(caches,symbols)):
                    if should_stop is not None and should_stop():
                        from ..optimization.parameter_optimizer import OptimizationCancelled
                        raise OptimizationCancelled()
                    selected = sma_parameters(symbol,parameters)
                    normalized,_ = cache._parameters(indicator,selected)
                    key = (index,normalized)
                    if key in seen:
                        continue
                    seen.add(key)
                    size = len(raw[index])*(8 if dataPrecision==64 else 4)
                    if used[index]+size>cache.max_bytes or counts[index]>=cache.max_entries:
                        continue
                    requests.append((cache,0,indicator,selected))
                    used[index] += size
                    counts[index] += 1
            with scope.use('preparation',build,stream_device):
                get_many(requests)
            if build_ready is None:
                build_ready = torch.cuda.Event()
            build_ready.record(caller)
        finally:
            build_lock.release()
    build.prefetch_many = prefetch_many
    def configure_parallelism(capacity):
        nonlocal parallelism
        if not build_lock.acquire(blocking=False):
            raise RuntimeError(f'{indicator} builder cannot change parallelism during an active call.')
        try:
            parallelism = min(2,len(symbols),capacity) if prices.is_cuda else 1
            build.workspace_bytes = workspace*parallelism
        finally:
            build_lock.release()
    build.configure_parallelism = configure_parallelism
    configure_parallelism(2)
    return build
