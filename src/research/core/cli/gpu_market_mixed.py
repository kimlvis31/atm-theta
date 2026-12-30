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
        if spec.input_kind == 'kline_window':
            if combined:
                raise ValueError('sma does not consume combined configurations')
            if not specs or any(entry.name != 'nSamples' or entry.decimals != 0 or entry.minimum < 2
                                for entry in specs):
                raise ValueError(f'{spec.input_indicator} requires integer analysis nSamples parameter specifications >=2')
            self.samples = int(specs[0].fixed if specs[0].fixed is not None else specs[0].minimum)
            self.binding = None
        else:
            if spec.input_kind == 'external_target' and (combined or specs):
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
                raise ValueError(f'{self.spec.input_indicator} requires integer nSamples >=2')
            return {'nSamples': int(samples)}
        return self.binding.resolve(values)

    def analysis(self, values):
        return {} if self.samples is not None else self.resolve(values)

    def combined(self, values):
        return {} if self.samples is not None else self.binding.resolve_combined(values)

    def features(self, values, width):
        from ..simulation.gpu.strategy_registry import FeatureSpec
        if self.spec.input_kind == 'kline_window':
            selected = (FeatureSpec(self.spec.input_indicator, 0, 'indicator', self.spec.input_field, self.spec.input_indicator,
                                   tuple(self.resolve(values).items())),)
        elif self.spec.input_kind == 'external_target':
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
            if specs[symbol].input_kind == 'kline_window':
                SymbolBinding(name, specs[symbol], {}, {}, selected)
            elif selected:
                raise ValueError('Mixed indicator parameter search requires data.market raw histories')
        return
    bindings = make_bindings(data, specs, parameter_specs, market)
    external = market.get('externalInputs', {})
    owners = {symbol for symbol, binding in bindings.items() if binding.spec.input_kind == 'external_target'}
    if set(external) != owners:
        raise ValueError('market.externalInputs must explicitly provide exactly the target symbols')
    for symbol in owners:
        source = external[symbol]
        if not isinstance(source, dict) or set(source) != {'symbol', 'analysis', 'timestamps'} or source['symbol'] != symbol:
            raise ValueError('externalInputs must provide matching symbol, analysis and timestamps paths')


def build_local_sma(job, prices, analysis, raw_by_symbol):
    """Recalculate only declared window-input rows; retain the supplied other registered inputs."""
    from .gpu_market import build_sma_analysis
    symbols = tuple(job['input']['symbols'])
    from .gpu_jobs import _job_precision_groups,_available_gpu_bytes,_resolve_strategies
    groups=_job_precision_groups(job['input'],job['kind'])
    specs = job.get('_strategySpecs') or _resolve_strategies(job['input'], job['project'])[1]
    children = {}
    limit = _available_gpu_bytes(job,'analysis',prices.device)
    for symbol, raw in raw_by_symbol.items():
        index = symbols.index(symbol)
        children[symbol] = build_sma_analysis(raw.unsqueeze(0), prices[index:index+1],
            [job['configs'][index]], [symbol], limit // len(symbols), execution_scope=job.get('_executionScope'),
            analysis_precision=groups.analysis,input_spec=specs[symbol])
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


def score_group_key(resolved):
    """Exclude only stateless NNA score coefficients from resolved inputs."""
    from copy import deepcopy
    from dataclasses import replace
    from ..optimization.market_analysis import freeze
    settings, features, combined = deepcopy(resolved)
    for intervals in settings.values():
        for entries in intervals.values():
            for code, parameters in entries.items():
                if code.split('_')[0] == 'NNA':
                    parameters.pop('alpha', None)
                    parameters.pop('beta', None)
    for configurations in combined.values():
        for configuration in configurations.values():
            if configuration['analysisType'] == 'NNA':
                configuration.pop('alpha', None)
                configuration.pop('beta', None)
    normalized = {}
    for symbol, selected in features.items():
        normalized[symbol] = tuple(replace(feature, parameters=tuple(
            (name, value) for name, value in feature.parameters if name not in ('alpha', 'beta')))
            if feature.source == 'indicator' and feature.analysis == 'NNA' else feature for feature in selected)
    # freeze() handles numeric configuration mappings; FeatureSpec is frozen and
    # may itself contain nested parameters, so represent every field explicitly.
    declaration = {symbol: tuple((f.name, f.interval, f.source, f.field, f.analysis,
        f.parameters, f.closed, f.linearized) for f in selected) for symbol, selected in normalized.items()}
    return freeze((settings, declaration, combined))


def dependency_group_key(resolved, *, models):
    """Share raw-only NNA inputs while retaining each ordinary calculation.

    Combined graphs, legacy models and analysis/aggregate model dependencies
    retain the stricter score-only family. Ordinary feature columns still carry
    their complete original parameters into the merged chronological session.
    """
    from copy import deepcopy
    from dataclasses import replace
    from ..optimization.market_analysis import MarketAnalysisBuilder, freeze
    strict = ('score', score_group_key(resolved))
    settings, features, combined = resolved
    if any(combined.values()):
        return strict
    identities = {}
    for selected in features.values():
        for feature in selected:
            if feature.source != 'indicator' or feature.analysis != 'NNA':
                continue
            code = dict(feature.parameters).get('nnCode')
            model = models.get(code)
            if model is None or not MarketAnalysisBuilder.model_cache_safe(model):
                return strict
            inputs = model.getInputs()
            if not inputs or any(spec['source'] != 'raw' for spec in inputs):
                return strict
            weights = getattr(model, '_InferenceModel__model', None)
            tensors = () if weights is None else tuple(weights.state_dict(keep_vars=True).items())
            if any(value.is_inference() for _, value in tensors):
                return strict
            snapshot = tuple((name, id(value), value._version, str(value.device), str(value.dtype), tuple(value.shape))
                             for name, value in tensors)
            identities[code] = (id(model), snapshot, freeze(inputs), model.getNKlines(), str(model.getDevice()),
                freeze(getattr(model, 'optimization_cache_version', None)),
                tuple(vars(model).get(name) for name in ('inference_precision', 'inference_dtype',
                    '_input_compute_dtype', '_research_input_size')))
    if not identities:
        return strict
    settings = deepcopy(settings)
    for intervals in settings.values():
        for entries in intervals.values():
            for code in entries:
                if code.split('_')[0] != 'NNA':
                    # Preserve configuration identities; numerical ordinary
                    # settings are represented independently by every group's
                    # bound FeatureSpec during preparation.
                    entries[code] = {}
    selected = {symbol: tuple(replace(feature, parameters=tuple((name, value)
        for name, value in feature.parameters if name in ('analysisCode', 'lineIndex')))
        if feature.source == 'indicator' and feature.analysis != 'NNA' else feature
        for feature in columns) for symbol, columns in features.items()}
    return ('raw_nna', score_group_key((settings, selected, combined)), freeze(identities))


def iter_score_group_chunks(raw, precisions, resolved_groups, *, models, registry,
                           precision, engine_precision, device, max_bytes,
                           include_depth=False, partial_limit_fills=False,
                           chunk_bars=43200, should_stop=None, transform=None, workload=None):
    """Advance a memory-budgeted score family, sharing actual inference.

    Inputs are resolved (settings, feature declarations, combined configurations)
    triples. Every yielded tuple retains the original group and feature order.
    Only the current chunk and finite continuation histories remain allocated.
    """
    from copy import deepcopy
    from dataclasses import replace
    from ..optimization.streaming_market_analysis import StreamingMarketAnalysis
    from ..simulation.gpu.pipeline import PreparedAnalysis
    groups = tuple(resolved_groups)
    if not groups:
        raise ValueError('Score families require at least one analysis group')
    key = dependency_group_key(groups[0], models=models)
    if any(dependency_group_key(group, models=models) != key for group in groups[1:]):
        raise ValueError('Analysis families must preserve NNA input dependencies')
    if len(groups) > 1:
        from ..optimization.market_analysis import MarketAnalysisBuilder
        if any(not MarketAnalysisBuilder.model_cache_safe(model) for model in models.values()):
            raise ValueError('Score families require immutable cache-safe inference models')
        for configurations in groups[0][2].values():
            for configuration in configurations.values():
                if configuration['analysisType'] != 'NNA':
                    descriptor = None if registry is None else registry.combined.get(configuration['analysisType'])
                    if descriptor is None or getattr(descriptor.generate, 'optimization_cache_safe', False) is not True:
                        raise ValueError('Score families require cache-safe combined callbacks')
    symbols = tuple(raw)
    if any(tuple(group[1]) != symbols for group in groups):
        raise ValueError('Score family symbol order must match the market')
    widths = {len(features) for _, selected, _ in groups for features in selected.values()}
    if len(widths) != 1:
        raise ValueError('Score families require equal padded feature widths')
    width = next(iter(widths))
    settings, _, combined = deepcopy(groups[0])
    selected = {symbol: [] for symbol in symbols}
    for number, (_, features, configurations) in enumerate(groups):
        for symbol in symbols:
            aliases = {}
            for code, configuration in configurations.get(symbol, {}).items():
                if configuration['analysisType'] != 'NNA' or number == 0:
                    continue
                # Non-NNA dependencies retain their original namespace, which
                # makes scheduler-approved input histories identical. Combined
                # NNA cannot be consumed by another combined node by contract.
                alias = code + '__score_group_' + str(number)
                while alias in combined[symbol]:
                    alias += '_'
                combined[symbol][alias] = deepcopy(configuration)
                aliases[code] = alias
            selected[symbol].extend(replace(feature, analysis=aliases[feature.analysis])
                if feature.source == 'combined' and feature.analysis in aliases else feature
                for feature in features[symbol])
    selected = {symbol: tuple(features) for symbol, features in selected.items()}
    # Reserve space for contiguous per-group output columns alongside the
    # merged source chunk. The provider further bounds expanded NNA workspace.
    provider = StreamingMarketAnalysis(raw, precisions, features_by_symbol=selected,
        analysis_parameters=settings, models=models, registry=registry, combined=combined,
        precision=precision, engine_precision=engine_precision, device=device, max_bytes=max_bytes // 2,
        include_depth=include_depth, partial_limit_fills=partial_limit_fills, workload=workload)
    iterator = provider.iter_chunks(chunk_bars=chunk_bars, should_stop=should_stop)
    try:
        for prepared in iterator:
            outputs = []
            for number in range(len(groups)):
                # A slice has the merged row stride. CUDA strategies require
                # contiguous columns and each transform owns its writable copy.
                values = prepared.features[:, :, number*width:(number+1)*width].contiguous()
                if transform is not None:
                    values = transform(prepared.prices, values, prepared.timestamps)
                output = PreparedAnalysis(prepared.symbols, prepared.timestamps, prepared.prices, values)
                for attribute in ('depth', 'liquidity', 'cuda_timestamps'):
                    setattr(output, attribute, getattr(prepared, attribute, None))
                outputs.append(output)
            yield tuple(outputs)
            outputs = output = prepared = None
    finally:
        iterator.close()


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
        self.group_key = self._group_key
        self.iter_group_chunks = self._iter_group_chunks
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
                max_bytes=max_bytes, analysis_parameters=settings, models=models, workload=job['input'].get('gpuWorkload', {}),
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
            input_kind = self.bindings[symbol].spec.input_kind
            if input_kind == 'kline_window':
                self.bindings[symbol].spec.input_transform(prices[index], values[index, :, 0], output=values[index])
            elif input_kind == 'external_target':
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

    def _group_key(self, parameters):
        from ..optimization.market_analysis import MarketAnalysisBuilder, freeze
        resolved = self._resolve(parameters)
        callbacks = []
        for configurations in resolved[2].values():
            for configuration in configurations.values():
                if configuration['analysisType'] != 'NNA':
                    descriptor = self.registry.combined.get(configuration['analysisType'])
                    if descriptor is None or getattr(descriptor.generate, 'optimization_cache_safe', False) is not True:
                        return None
                    callbacks.append((configuration['analysisType'], id(descriptor.generate), descriptor.fields,
                        freeze(getattr(descriptor.generate, 'optimization_cache_version', None))))
        versions = []
        for code, model in self.models.items():
            if not MarketAnalysisBuilder.model_cache_safe(model):
                return None
            weights = getattr(model, '_InferenceModel__model', None)
            if weights is not None and any(value.is_inference() for value in weights.state_dict(keep_vars=True).values()):
                return None
            tensors = () if weights is None else tuple((name, id(value), value._version,
                str(value.device), str(value.dtype), tuple(value.shape))
                for name, value in weights.state_dict(keep_vars=True).items())
            versions.append((code, id(model), tensors, freeze(getattr(model, 'optimization_cache_version', None)),
                str(model.getDevice()), model.getNKlines(), freeze(model.getInputs()),
                tuple(vars(model).get(name) for name in ('inference_precision', 'inference_dtype',
                    '_input_compute_dtype', '_research_input_size'))))
        return (dependency_group_key(resolved, models=self.models), tuple(versions), tuple(callbacks))

    def _iter_group_chunks(self, parameter_groups, *, chunk_bars=43200, should_stop=None):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Market builder cannot run concurrent or recursive calls.')
        iterator = None
        try:
            resolved = tuple(self._resolve(parameters) for parameters in parameter_groups)
            iterator = iter_score_group_chunks(self.raw, self.precisions, resolved,
                models=self.models, registry=self.registry, precision=self.groups.analysis,
                engine_precision=self.groups.engine, device=self.device, max_bytes=self.max_bytes,
                include_depth=self.job['input'].get('considerSlippage', False),
                partial_limit_fills=self.job['input'].get('partialLimitFills', False),
                chunk_bars=chunk_bars, should_stop=should_stop, transform=self._transform, workload=self.job['input'].get('gpuWorkload', {}))
            yield from iterator
        finally:
            if iterator is not None:
                iterator.close()
            self.lock.release()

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
                partial_limit_fills=self.job['input'].get('partialLimitFills', False), workload=self.job['input'].get('gpuWorkload', {}))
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
    specs = job.get('_strategySpecs') or _resolve_strategies(data, job['project'])[1]
    market = validate_market(data, streaming=job.get('kind')=='optimization' and job['_strategy'].continuation_safe,
                             strategy_specs=specs)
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
    stream = (job.get('kind') == 'optimization' and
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
