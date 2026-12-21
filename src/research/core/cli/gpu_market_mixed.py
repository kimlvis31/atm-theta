"""Per-symbol trusted search bindings and bounded market preparation."""
from threading import Lock

from .gpu_market import AnalysisParameterBinding, normalize_analysis_settings, normalize_combined_settings


def selected_settings(market, symbols):
    analyses = {symbol: normalize_analysis_settings(market.get('analysisSettingsBySymbol', {}).get(
        symbol, market.get('analysisSettings', {}))) for symbol in symbols}
    combined = {symbol: normalize_combined_settings(market.get('combinedSettingsBySymbol', {}).get(
        symbol, market.get('combinedSettings', {}))) for symbol in symbols}
    return analyses, combined


class SymbolBinding:
    """Apply only the search fields explicitly scoped to this symbol."""
    def __init__(self, name, spec, settings, combined, specs=()):
        self.name, self.spec = name, spec
        self.samples = None
        if name == 'sma':
            if combined:
                raise ValueError('sma does not consume combined configurations')
            if not specs or any(entry.name != 'nSamples' or entry.decimals != 0 or entry.minimum < 2
                                for entry in specs):
                raise ValueError('SMA requires integer analysis nSamples parameter specifications >=2')
            self.samples = int(specs[0].fixed if specs[0].fixed is not None else specs[0].minimum)
            self.binding = None
        else:
            if name == 'target' and (combined or specs):
                raise ValueError('target consumes explicit external inputs, not analysis search fields')
            self.binding = AnalysisParameterBinding(spec.features, settings, combined)
            self.binding.validate_specs(specs)
            self.binding.bind({})
            has_combined = any(feature.source == 'combined' for feature in spec.features)
            if bool(combined) != has_combined:
                raise ValueError('combinedSettings must match the selected strategy combined features')

    def resolve(self, values):
        if self.samples is not None:
            samples = values.get('nSamples', self.samples)
            if set(values) - {'nSamples'} or int(samples) != samples or samples < 2:
                raise ValueError('SMA requires integer nSamples >=2')
            return {'nSamples': int(samples)}
        return self.binding.resolve(values)

    def analysis(self, values):
        return {} if self.samples is not None else self.resolve(values)

    def combined(self, values):
        return {} if self.samples is not None else self.binding.resolve_combined(values)

    def features(self, values, width):
        from ..simulation.gpu.strategy_registry import FeatureSpec
        if self.name == 'sma':
            selected = (FeatureSpec('SMA', 0, 'indicator', 'SMA', 'SMA',
                                   tuple(self.resolve(values).items())),)
        elif self.name == 'target':
            selected = ()
        else:
            selected = self.binding.bind(values)
        return selected + tuple(FeatureSpec('_padding_' + str(index), 0, 'timestamp', 0, closed=False)
                                for index in range(len(selected), width))


def make_bindings(data, specs, parameter_specs, market):
    names = data['strategy'] if isinstance(data['strategy'], dict) else {symbol: data['strategy'] for symbol in specs}
    settings, combined = selected_settings(market, specs)
    return {symbol: SymbolBinding(names[symbol], spec, settings[symbol], combined[symbol],
        tuple(entry for entry in parameter_specs if entry.kind == 'analysis' and entry.scope in ('shared', symbol)))
        for symbol, spec in specs.items()}


def validate_bindings(data, specs, parameter_specs, market):
    analysis = [entry for entry in parameter_specs if entry.kind == 'analysis']
    if market is None:
        names = data['strategy'] if isinstance(data['strategy'], dict) else {symbol:data['strategy'] for symbol in specs}
        for symbol, name in names.items():
            selected = tuple(entry for entry in analysis if entry.scope in ('shared',symbol))
            if name == 'sma':
                SymbolBinding(name, specs[symbol], {}, {}, selected)
            elif selected:
                raise ValueError('Mixed indicator parameter search requires data.market raw histories')
        return
    bindings = make_bindings(data, specs, parameter_specs, market)
    external = market.get('externalInputs', {})
    owners = {symbol for symbol, binding in bindings.items() if binding.name == 'target'}
    if set(external) != owners:
        raise ValueError('market.externalInputs must explicitly provide exactly the target symbols')
    for symbol in owners:
        source = external[symbol]
        if not isinstance(source, dict) or set(source) != {'symbol', 'analysis', 'timestamps'} or source['symbol'] != symbol:
            raise ValueError('externalInputs must provide matching symbol, analysis and timestamps paths')


def build_local_sma(job, prices, analysis, raw_by_symbol):
    """Recalculate only SMA rows; retain the supplied other registered inputs."""
    from .gpu_market import build_sma_analysis
    symbols = tuple(job['input']['symbols'])
    from .gpu_jobs import _job_precision_groups,_available_gpu_bytes
    groups=_job_precision_groups(job['input'],job['kind'])
    children = {}
    limit = _available_gpu_bytes(job,'analysis',prices.device)
    for symbol, raw in raw_by_symbol.items():
        index = symbols.index(symbol)
        children[symbol] = build_sma_analysis(raw.unsqueeze(0), prices[index:index+1],
            [job['configs'][index]], [symbol], limit // len(symbols), execution_scope=job.get('_executionScope'),
            analysis_precision=groups.analysis)
    def build(parameters, *, should_stop=None):
        result = analysis.clone()
        for symbol, child in children.items():
            result[symbols.index(symbol), :, :2] = child({symbol: parameters[symbol]}, should_stop=should_stop)[0]
        return result
    build.close = lambda: [child.close() for child in children.values()]
    build.resolve_settings = lambda parameters: {symbol:dict(values) for symbol, values in parameters.items()}
    build.overlap_safe = False
    def configure_parallelism(capacity):
        for child in children.values():
            child.configure_parallelism(capacity)
        build.workspace_bytes = max(child.workspace_bytes for child in children.values())
    build.configure_parallelism = configure_parallelism
    configure_parallelism(1)
    return build


def _dependencies(features, settings, combined):
    from ..simulation.gpu.strategy_registry import FeatureSpec
    from ..simulation.gpu.plugins import get_plugin
    result = list(features)
    for configuration in combined.values():
        for dependency in configuration['dependencies']:
            source, target = dependency['source'], dependency['target']
            if source == 'combined':
                continue
            interval = 0 if source == 'raw' else dependency['intervalID']
            if source == 'analysis':
                parameters = settings.get(interval, {}).get(target)
                if parameters is None:
                    raise ValueError('Missing combined indicator dependency: ' + target)
                result.append(FeatureSpec('_dependency_' + str(len(result)), interval, 'indicator',
                    get_plugin(target.split('_')[0]).FIELDS[0], target.split('_')[0], tuple(parameters.items()), closed=False))
            else:
                result.append(FeatureSpec('_dependency_' + str(len(result)), interval, target, 2, closed=False))
    return tuple(result)


def _preparation_features(features):
    from ..optimization.market_analysis import freeze
    unique = {}
    for feature in features:
        key = (feature.interval, feature.source, feature.field, feature.analysis,
               freeze(feature.parameters), feature.closed, feature.linearized)
        unique.setdefault(key, feature)
    return tuple(unique.values())


def _host_market_bytes(symbols, bars, targets, feature_count, gpu_limit):
    """Include Dense storage, indexes, one in-flight legacy table and staging."""
    from ..simulation.gpu.market_input import WIDTHS
    widths = [WIDTHS[target] for target in targets]
    dense = symbols * bars * sum(widths) * 8
    grid = bars * (8 + 36)  # int64 array plus shared Python tuple/integers.
    # fetch_rows and compatibility packing can retain both dictionary indexes
    # and Python rows while constructing their final contiguous FP64 matrix.
    conversion = bars * (2 * (72 + 64 + max(widths) * 32) + max(widths) * 16)
    # Bound pinned/transport and output copies by the existing job GPU budget;
    # reserve driver bookkeeping separately from the data-dependent estimate.
    staging = 2 * min(gpu_limit, symbols * min(bars, 43200) * (sum(widths) * 24 + feature_count * 8 + 64))
    return dense + grid + conversion + staging + 256 * 1024 * 1024


class SelectedMarketBuilder:
    """Own fixed host market data; create independent bound analysis sessions."""
    def __init__(self, job, raw, precisions, bindings, models, registry, max_bytes, *, stream):
        import torch
        self.job, self.raw, self.precisions, self.bindings = job, raw, precisions, bindings
        self.models, self.registry, self.max_bytes = models, registry, max_bytes
        from .gpu_jobs import _job_precision_groups
        self.groups=_job_precision_groups(job['input'],job['kind'])
        self.symbols = tuple(raw)
        self.timestamps = tuple(sorted(raw[self.symbols[0]]['kline']))
        self.shape, self.device = (len(self.symbols), len(self.timestamps), 4), torch.device('cuda')
        self.width = job['_strategy'].feature_count
        self.context = self.history = None
        self.memory_check = None
        self.workspace_bytes = max_bytes // 2 if stream else max_bytes // 4
        self.overlap_safe = False
        self.lock = Lock()
        # Optimizer metadata uses getattr_static deliberately; publish the
        # already-bound callable as instance metadata like existing builders.
        self.configure_parallelism = self._configure_parallelism
        self.prefetch_many = self._prefetch_many
        self.external = {}
        from ..simulation.gpu_replay import _load_external_inputs
        market = job['paths']['market']
        for symbol, source in market.get('externalInputs', {}).items():
            self.external[symbol] = _load_external_inputs(job['project'], symbol, {'gpuInputs': source},
                tuple(feature.field for feature in bindings[symbol].spec.features), *market['simulationRange'])
        if not stream:
            from ..simulation.gpu.pipeline import prepare_market
            from ..optimization.market_analysis import MarketAnalysisBuilder
            settings, features, combined = self._resolve({symbol: {} for symbol in self.symbols})
            preparation = _preparation_features(feature for symbol in self.symbols for feature in
                                _dependencies(features[symbol], settings[symbol], combined[symbol]))
            self.context = prepare_market(raw, precisions, preparation, precision=self.groups.analysis,engine_precision=self.groups.engine,
                max_bytes=max_bytes, analysis_parameters=settings, models=models,
                include_depth=job['input'].get('considerSlippage', False))
            self.history = MarketAnalysisBuilder(self.context, raw, registry=registry,
                combined=combined, execution_scope=job.get('_executionScope'))
            self.raw = self.history.raw
            self.timestamps = self.context.timestamps
            self.overlap_safe = self.history.overlap_safe(features)
            self.configure_parallelism(2)

    def _resolve(self, parameters):
        settings = {symbol: self.bindings[symbol].analysis(parameters[symbol]) for symbol in self.symbols}
        features = {symbol: self.bindings[symbol].features(parameters[symbol], self.width) for symbol in self.symbols}
        combined = {symbol: self.bindings[symbol].combined(parameters[symbol]) for symbol in self.symbols}
        # Model-declared dependencies are immutable; searched score parameters
        # change only their existing callback configuration.
        for configurations in combined.values():
            for configuration in configurations.values():
                if configuration['analysisType'] == 'NNA':
                    model = self.models[configuration['nnCode']]
                    configuration['dependencies'] = [{**item, 'referenceLength': model.getNKlines()} for item in model.getInputs()]
                    configuration['minInterval'] = model.getMinInterval()
        return settings, features, combined

    def _transform(self, prices, values, timestamps):
        import numpy as np
        import torch
        for index, symbol in enumerate(self.symbols):
            name = self.bindings[symbol].name
            if name == 'sma':
                sma = values[index, :, 0].clone()
                values[index, :, 0] = torch.where(prices[index, :, 3] >= sma.to(dtype=prices.dtype), 1.0, -1.0)
                values[index, :, 1] = torch.isfinite(sma).to(values.dtype)
            elif name == 'target':
                times, external = self.external[symbol]
                start = int(np.searchsorted(times, timestamps[0]))
                if not np.array_equal(times[start:start + len(timestamps)], np.asarray(timestamps)):
                    raise ValueError('External target inputs must exactly match prepared market timestamps')
                values[index, :, :2] = torch.tensor(np.asarray(external[start:start + len(timestamps)]),
                    dtype=values.dtype, device=values.device)
        return values

    def __call__(self, parameters, *, should_stop=None):
        if self.history is None:
            raise RuntimeError('Long market inputs must be consumed through iter_chunks')
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Market builder cannot run concurrent or recursive calls.')
        try:
            settings, selected, combined = self._resolve(parameters)
            self.context.analysis_parameters, self.history.combined = settings, combined
            self.history.memory_check = self.memory_check
            output = self.history.build_features(selected, should_stop=should_stop)
            return self._transform(self.context.prices, output, self.timestamps)
        finally:
            self.lock.release()

    def _prefetch_many(self, parameter_groups, *, should_stop=None):
        if self.history is None:
            return
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Market builder cannot prefetch during an active call.')
        try:
            self.history.memory_check = self.memory_check
            def groups():
                for parameters in parameter_groups:
                    settings, features, _ = self._resolve(parameters)
                    yield features, settings
            self.history.prefetch(groups(), should_stop=should_stop)
        finally:
            self.lock.release()

    def resolve_settings(self, parameters):
        return {symbol: self.bindings[symbol].resolve(values) for symbol, values in parameters.items()}

    def resolve_combined_settings(self, parameters):
        return {symbol: self.bindings[symbol].combined(values) for symbol, values in parameters.items()}

    def _configure_parallelism(self, capacity):
        if self.history is not None:
            self.history.parallelism = min(2, capacity)
            self.workspace_bytes = self.history.workspace_limit * self.history.parallelism

    def iter_chunks(self, parameters, *, chunk_bars=43200, should_stop=None):
        from ..optimization.streaming_market_analysis import StreamingMarketAnalysis
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Market builder cannot run concurrent or recursive calls.')
        try:
            settings, features, combined = self._resolve(parameters)
            provider = StreamingMarketAnalysis(self.raw, self.precisions, features_by_symbol=features,
                analysis_parameters=settings, models=self.models, registry=self.registry, combined=combined,
                precision=self.groups.analysis,engine_precision=self.groups.engine,device=self.device,max_bytes=self.max_bytes,
                include_depth=self.job['input'].get('considerSlippage', False),
                partial_limit_fills=self.job['input'].get('partialLimitFills', False))
            iterator = provider.iter_chunks(chunk_bars=chunk_bars, should_stop=should_stop)
            try:
                for prepared in iterator:
                    prepared.features = self._transform(prepared.prices, prepared.features, prepared.timestamps)
                    yield prepared
                    prepared = None
            finally:
                iterator.close()
        finally:
            self.lock.release()

    def close(self):
        if self.history is not None:
            self.history.clear()
        if self.context is not None:
            self.context.clear()
        self.raw.clear()
        self.external.clear()


def load_market(job, ipc, should_stop=None):
    import torch
    from .gpu_market import validate_market, fetch_rows, _partial_limit_liquidity
    from .gpu_jobs import _resolve_strategies
    from ..optimization.parameter_optimizer import ParameterSpec
    from ..simulation.gpu.analysis import _REQUIRED
    from ..simulation.gpu.strategy_registry import load_registry, FeatureSpec
    from ..simulation.gpu.nna import load_nna_models, nna_requirements
    if ipc is None:
        raise ValueError('Market jobs require the Research console IPC adapter')
    data = job['input']
    from .gpu_jobs import _job_precision_groups,_available_gpu_bytes
    groups=_job_precision_groups(data,job.get('kind','optimization'))
    market_available=_available_gpu_bytes(job,'market')
    market = validate_market(data, streaming=job.get('kind')=='optimization' and job['_strategy'].continuation_safe)
    specs = job.get('_strategySpecs') or _resolve_strategies(data, job['project'])[1]
    parameter_specs = tuple(ParameterSpec(**entry) for entry in data.get('parameterSpecs', ()))
    validate_bindings(data, specs, parameter_specs, market)
    bindings = make_bindings(data, specs, parameter_specs, market)
    width = job['_strategy'].feature_count
    settings = {symbol: binding.analysis({}) for symbol, binding in bindings.items()}
    combined = {symbol: binding.combined({}) for symbol, binding in bindings.items()}
    features = tuple(feature for symbol, binding in bindings.items() for feature in
        _dependencies(binding.features({}, width), settings[symbol], combined[symbol]))
    model_features = features + tuple(FeatureSpec('_combined_model_' + str(index), 0, 'indicator', 'NNA', 'NNA',
        (('nnCode', configuration['nnCode']),)) for index, configuration in enumerate(configuration
        for entries in combined.values() for configuration in entries.values() if configuration['analysisType'] == 'NNA'))
    models = load_nna_models(job['project'], model_features, analysis_parameters=settings,inference_precision=groups.inference,
                             include_configured=any(combined.values()))
    for configurations in combined.values():
        for configuration in configurations.values():
            if configuration['analysisType'] == 'NNA':
                model = models[configuration['nnCode']]
                configuration['dependencies'] = [{**item, 'referenceLength': model.getNKlines()} for item in model.getInputs()]
                configuration['minInterval'] = model.getMinInterval()
    features = _preparation_features(feature for symbol, binding in bindings.items() for feature in
        _dependencies(binding.features({}, width), settings[symbol], combined[symbol]))
    targets = {'kline'}
    if data.get('considerSlippage', False):
        targets.add('depth')
    if models:
        combined_codes = {configuration.get('nnCode') for configurations in combined.values()
                          for configuration in configurations.values()}
        ordinary_models = {code:model for code, model in models.items() if code not in combined_codes}
        if ordinary_models:
            targets.update(nna_requirements(ordinary_models)[0])
    for feature in features:
        if feature.source == 'indicator':
            targets.update(_REQUIRED.get(feature.analysis, ('kline',)))
        elif feature.source in ('depth', 'metric', 'aggTrade'):
            targets.add(feature.source)
    raw, precisions = {}, {}
    start, end = market['simulationRange']
    from ..simulation.gpu.streaming import supports_streaming
    eligible = supports_streaming({symbol:tuple(feature for feature in _dependencies(
        binding.features({}, width), settings[symbol], combined[symbol]) if feature.source != 'combined')
        for symbol, binding in bindings.items()}, models=models, analysis_parameters=settings, precision=groups.analysis)
    stream = (job.get('kind') == 'optimization' and (end - start) // 60 > 43200 and
              job['_strategy'].continuation_safe and eligible)
    if (end - start) // 60 > 43200 and not stream:
        if (end - start) // 60 + 1 > market_available // 4096 // len(data['symbols']):
            raise ValueError('Market range exceeds conservative host/device memory budget; full history is retained because the strategy or analysis does not declare continuation support')
    canonical = canonical_keys = None
    if stream:
        import numpy as np
        import psutil
        estimate = _host_market_bytes(len(data['symbols']), (end-start)//60, targets, width,
                                      _available_gpu_bytes(job,'analysis'))
        if estimate > int(psutil.virtual_memory().available * .75):
            raise MemoryError('Dense market sources, conversion and staging exceed 75% of available host RAM')
        canonical = np.arange(start, end, 60, dtype=np.int64)
        canonical_keys = tuple(map(int, canonical))
        job['_hostMarketEstimate'] = estimate
    for symbol, config in zip(data['symbols'], job['configs']):
        raw[symbol] = {}
        for target in sorted(targets):
            rows = {}
            for first in range(start, end, 1440 * 60):
                rows.update(fetch_rows(ipc, symbol, target, [first, min(end, first + 1440 * 60) - 60],
                                       market.get('timeoutSeconds', 60), should_stop))
            if stream:
                from ..simulation.gpu.market_input import DenseMarketTable, array_payload
                payload = array_payload(rows.values(), target)
                if not np.array_equal(payload['timestamps'], canonical):
                    raise ValueError('Streaming market tables must exactly match the requested canonical minute grid')
                raw[symbol][target] = DenseMarketTable(canonical_keys, payload['values'], canonical)
                rows = payload = None
            else:
                raw[symbol][target] = rows
        precisions[symbol] = {'price': config.price_precision, 'quantity': config.quantity_precision,
                              'quote': config.quote_precision}
    analysis_limit = _available_gpu_bytes(job,'analysis')
    builder = SelectedMarketBuilder(job, raw, precisions, bindings, models, load_registry(job['project']),
                                    analysis_limit, stream=stream)
    if stream:
        job['_marketStream'] = builder
        return None, None, builder, job['_strategy']
    context = builder.context
    job['_timestamps'] = torch.tensor(context.timestamps, dtype=torch.int64, device=context.prices.device)
    if context.depth is not None:
        job['_depth'] = context.depth
    _partial_limit_liquidity(job, raw, context.symbols, context.timestamps, context.prices)
    return context.prices, None, builder, job['_strategy']
