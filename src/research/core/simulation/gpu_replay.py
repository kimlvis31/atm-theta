"""CUDA simulation orchestration and result persistence without CPU replay."""
import math
from common.trade_strat.contracts import DEFAULT_STRATEGY_TYPE, usesTargetExposure, getConfiguredStrategyName


def _pack_strategy_parameters(spec, configuration):
    """Preserve the validated legacy TEF descriptor's positional order."""
    if usesTargetExposure(configuration.get('strategyType', DEFAULT_STRATEGY_TYPE)):
        values = configuration['teff_functionParams']
        if not isinstance(values, (tuple, list)) or len(values) != len(spec.parameter_names):
            raise ValueError('TEF parameter count must match registered CUDA descriptor: ' + spec.name)
        values = dict(zip(spec.parameter_names, values))
    else:
        values = dict(configuration.get('strategyParams', {}))
        if spec.input_kind == 'kline_window':
            samples = values.pop('nSamples', None)
            if type(samples) is not int or not 2 <= samples <= 16777215:
                raise ValueError(f'{spec.input_indicator} requires an explicit integer nSamples >=2')
    return spec.pack_parameters(values)


def _load_external_inputs(project, symbol, configuration, fields, start, end):
    """Read trusted local recorded arrays; never synthesize missing controls."""
    import numpy as np
    from ..cli.gpu_jobs import safe_path
    source = configuration.get('gpuInputs')
    if not isinstance(source, dict) or set(source) != {'symbol', 'analysis', 'timestamps'} or source['symbol'] != symbol:
        raise ValueError('gpuInputs must explicitly match this position symbol')
    arrays = {}
    for name in ('analysis', 'timestamps'):
        path = safe_path(project, source[name], '.npy')
        values = np.load(path, allow_pickle=False, mmap_mode='r')
        if values.dtype.kind not in ('f', 'i', 'u') or values.size > 250_000_000:
            raise ValueError('GPU input must be a bounded numeric .npy array')
        arrays[name] = values
    times, values = arrays['timestamps'], arrays['analysis']
    if times.ndim != 1 or times.dtype.kind not in ('i', 'u') or np.any(times < 0) or np.any(times >= 2**63):
        raise ValueError('gpuInputs timestamps require nonnegative int64 UTC seconds')
    count = (end-start)//60
    if (start % 60 or end % 60 or count < 1 or len(times) != count or
            times[0] != start or times[-1] != end-60 or not np.all(np.diff(times.astype(np.int64)) == 60)):
        raise ValueError('gpuInputs timestamps must exactly match the simulation minute grid and order')
    if values.shape != (count, len(fields)) or not np.isfinite(values).all():
        raise ValueError('gpuInputs analysis must contain one finite row per timestamp in registered field order')
    if tuple(fields) == ('GPU_DIRECTION', 'GPU_TARGET'):
        if not np.isin(values[:,0], (-1,0,1)).all() or np.any((values[:,1] < 0) | (values[:,1] > 1)):
            raise ValueError('Target inputs require direction -1/0/1 and exposure in [0,1]')
    return times, values


class Simulation:
    from research.core.simulation.job_diagnostics import job_stage as __jobStage
    def __getGPUWorkload(self):
        from .gpu.precision import resolve_workload
        value=dict(getattr(self,'_Simulation__gpuWorkload',{}) or {})
        if hasattr(self,'_Simulation__gpuBufferCount'):
            value['bufferCount']=self.__gpuBufferCount
        return resolve_workload(value,chunk_bars=getattr(self,'_Simulation__gpuChunkDays',30)*1440)

    def setGPUBufferCount(self, count):
        """Select the GPU buffer count before starting the simulation."""
        if count is not None and (type(count) is not int or count not in (1, 2)):
            raise ValueError('GPU buffer count must be None, 1 or 2')
        if getattr(self, '_Simulation__gpuSettings', None) is not None:
            raise RuntimeError('Select GPU buffers before starting the simulation')
        self.__gpuBufferCount = count

    def getGPUBufferDiagnostics(self):
        return dict(getattr(self, '_Simulation__gpuBufferDiagnostics', {}))

    def __processGPUReplay(self):
        if self.__gpuStreaming:
            self.__processGPUChunk()
            return
        if self.__data_fetchGroups:
            return
        if self.__data_nextFetchPoint is not None:
            self.__sendMarketDataFetchRequests()
            return
        try:
            self.__buildGPUReplay()
            from .gpu.reports import build_reports
            reports = self.__convertGPUReports(self.__gpuReplay, build_reports)
        finally:
            self.__gpuReplay = None
            self.__releaseGPUInputs()
        self.__tradeLogs = reports['tradeLogs']
        self.__periodicReports = reports['periodicReports']
        self.__simulationSummary = reports['simulationSummary']
        self.__updateCompletion(1.0)
        self.__saveGPUCompatibleResults()

    def __processGPUChunk(self):
        if self.__gpuBufferDiagnostics['actual'] == 2:
            self.__processGPUDoubleChunk()
            return
        end = self.__gpuPreparedEnd
        if end is None:
            return
        self.__gpuPreparedEnd = None
        final = end >= self.__lastAnalysisTarget - 1
        # Issue exactly one following time window before CUDA work starts.
        if not final and self.__data_nextFetchPoint is not None:
            self.__sendMarketDataFetchRequests()
        from .gpu.market_input import DenseMarketTable
        dense = isinstance(next(iter(self.__data_raw.values()))['kline'], DenseMarketTable)
        raw = self.__data_raw if dense else {symbol: {target: {ts: row for ts, row in rows.items() if ts <= end}
                        for target, rows in tables.items()} for symbol, tables in self.__data_raw.items()}
        try:
            self.__buildGPUReplay(raw, final = final)
            from .gpu.reports import build_reports
            replay = self.__gpuReplay
            reports = self.__convertGPUReports(replay, build_reports,
                continuation = self.__gpuReportState, start_bar = replay['overlap'],
                timestamp_origin = self.__simulationRange[0])
            self.__gpuReportState = reports['continuation']
            self.__tradeLogs.extend(reports['tradeLogs'])
            self.__periodicReports.update(reports['periodicReports'])
            self.__simulationSummary = reports['simulationSummary']
        finally:
            self.__gpuReplay = None
            replay = None
        if dense:
            self.__data_raw = {symbol: {target: {} for target in tables} for symbol, tables in raw.items()}
        else:
            for tables in self.__data_raw.values():
                for rows in tables.values():
                    for timestamp in tuple(rows):
                        if timestamp <= end:
                            del rows[timestamp]
        # Dense host tables and the completed CUDA trace must not remain alive
        # through final result serialization via this frame's local references.
        raw = None
        self.__nextAnalysisTarget = end + 1
        completion = min(1.0, (end + 1 - self.__simulationRange[0]) /
                         (self.__simulationRange[1] + 1 - self.__simulationRange[0]))
        self.__updateCompletion(1.0 if final else completion)
        if final:
            self.__releaseGPUInputs()
            self.__saveGPUCompatibleResults()

    def __releaseGPUInputs(self):
        self.__closeGPUPipeline()
        # Saved results do not reference market history or CPU analysis caches.
        close_transport = getattr(self, 'closeMarketTransport', None)
        if close_transport is not None:
            close_transport()
        analysis = getattr(self, '_Simulation__gpuAnalysis', None)
        if analysis is not None:
            analysis.clear()
        self.__gpuAnalysis = None
        self.__gpuReplay = None
        self.__gpuTail = None
        self.__gpuContinuation = None
        self.__gpuReportState = None
        self.__gpuPreparedEnd = None
        self.__data_nextFetchPoint = None
        for name in ('data_raw', 'data_agg', 'data_timestamps', 'lastClosedAggregations',
                     'lastClosedAggregations_timestamps', 'analysisKwargs',
                     'neuralNetworkInputCaches', 'neuralNetworks', 'combinedEngines', 'combinedLinearized', 'gpuSettings', 'data_fetchRIDs', 'data_fetchGroups'):
            container = getattr(self, '_Simulation__' + name, None)
            if container is not None:
                container.clear()

    def __closeGPUPipeline(self):
        # A worker never survives process(): its executor is joined in that call.
        # Drain array consumers before releasing continuation/model references.
        stream = getattr(self, '_Simulation__gpuAnalysisStream', None)
        try:
            if stream is not None:
                stream.synchronize()
            for event in getattr(self, '_Simulation__gpuConsumed', ()):
                if event is not None:
                    event.synchronize()
        except Exception as error:
            # Preserve the original processing exception/status path even if a
            # failed CUDA context also rejects cleanup synchronization.
            diagnostics = getattr(self, '_Simulation__gpuBufferDiagnostics', None)
            if diagnostics is not None:
                diagnostics['cleanup_error'] = str(error)
        finally:
            self.__gpuPending = None
            self.__gpuAnalysisStream = None
            self.__gpuConsumed = [None, None]

    def __prepareGPUBuffer(self, raw, slot):
        import torch
        stream = self.__gpuAnalysisStream
        with torch.cuda.stream(stream):
            consumed = self.__gpuConsumed[slot]
            if consumed is not None:
                stream.wait_event(consumed)
            inputs = self.__prepareGPUReplay(raw)
            ready = torch.cuda.Event()
            ready.record(stream)
        return inputs, ready, slot

    def __consumeGPUBuffer(self, buffer, end, final):
        import torch
        from .gpu.reports import build_reports
        inputs, ready, slot = buffer
        torch.cuda.current_stream().wait_event(ready)
        try:
            self.__executeGPUReplay(inputs, final)
            replay = self.__gpuReplay
            reports = self.__convertGPUReports(replay, build_reports,
                continuation=self.__gpuReportState, start_bar=replay['overlap'],
                timestamp_origin=self.__simulationRange[0])
            self.__gpuReportState = reports['continuation']
            self.__tradeLogs.extend(reports['tradeLogs'])
            self.__periodicReports.update(reports['periodicReports'])
            self.__simulationSummary = reports['simulationSummary']
        finally:
            consumed = torch.cuda.Event()
            consumed.record(torch.cuda.current_stream())
            self.__gpuConsumed[slot] = consumed
            self.__gpuReplay = None
        self.__nextAnalysisTarget = end + 1
        completion = min(1.0, (end + 1 - self.__simulationRange[0]) /
                         (self.__simulationRange[1] + 1 - self.__simulationRange[0]))
        self.__updateCompletion(1.0 if final else completion)

    def __processGPUDoubleChunk(self):
        import torch
        from concurrent.futures import ThreadPoolExecutor
        end = self.__gpuPreparedEnd
        if end is None:
            return
        self.__gpuPreparedEnd = None
        final = end >= self.__lastAnalysisTarget - 1
        # Fetch response callbacks and raw decoding stay on the owning thread.
        # No worker waits for IPC serviced by this same thread.
        raw = self.__data_raw
        self.__data_raw = {symbol: {target: {} for target in tables}
                           for symbol, tables in raw.items()}
        if self.__gpuAnalysisStream is None:
            self.__gpuAnalysisStream = torch.cuda.Stream()
            self.__gpuAnalysisStream.wait_stream(torch.cuda.current_stream())
        pending = self.__gpuPending
        if pending is None:
            buffer = self.__prepareGPUBuffer(raw, 0)
        else:
            previous, previous_end = pending
            # Account/model/state allocations are already reflected in free VRAM.
            # Reserve current trace, next trace and measured analysis workspace;
            # scale for an unusually larger following time window.
            inputs = previous[0]
            next_bars = len(next(iter(raw.values()))['kline'])
            ratio = max(1., next_bars / max(1, len(inputs['times'])))
            required = int((inputs['allocated_growth'] + inputs['event_bytes']) * ratio) + inputs['event_bytes']
            free, _ = torch.cuda.mem_get_info()
            if required > free * .8:
                raise MemoryError('GPU replay memory is insufficient for the configured two buffers. Adjust gpuWorkload.bufferCount or chunkBars and run again; settings were not reduced automatically.')
            slot = 1 - previous[2]
            # Only analysis runs on this worker. Account-dependent strategy,
            # fills, reports and their monitoring hooks remain on the main thread.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='gpu-analysis') as worker:
                future = worker.submit(self.__prepareGPUBuffer, raw, slot)
                try:
                    self.__consumeGPUBuffer(previous, previous_end, False)
                    buffer = future.result()
                finally:
                    # Includes cancellation/exception: join before releasing arrays.
                    # Never promote an unconsumed analysis to a completed trade.
                    future.cancel()
            self.__gpuBufferDiagnostics['overlap_count'] += 1
        self.__gpuPending = (buffer, end)
        if final:
            self.__consumeGPUBuffer(buffer, end, True)
            self.__releaseGPUInputs()
            self.__saveGPUCompatibleResults()
        elif self.__data_nextFetchPoint is not None:
            self.__sendMarketDataFetchRequests()

    @__jobStage('simulation_report', device_attr='_Simulation__device')
    def __convertGPUReports(self, replay, build_reports, **kwargs):
        if getattr(self, '_Simulation__stateDiagnosticConsumer', None) is not None:
            self.__recordGPUStates(replay, kwargs.get('start_bar', 0))
        replay.pop('state_trace', None)
        return build_reports(replay['result'], replay['timestamps'],
            symbols = replay['symbols'], quote = replay['quote'],
            initial_balance = self.__assets_def[replay['quote']]['initialWalletBalance'],
            quote_precision = replay['quote_precision'], simulation_end = self.__simulationRange[1],
            configurations = self.__gpuSettings['report_configurations'],
            tracker_decoders = self.__gpuSettings['tracker_decoders'],
            _device_timestamps = replay.get('device_timestamps'), **kwargs)

    def __initializeGPUReplay(self):
        import torch
        from .gpu.precision import resolve_precision_groups
        from .gpu.engine import SymbolConfig
        from .gpu.strategy_registry import load_registry, bind_analysis_features, FeatureSpec
        from common.trade_core import fees
        definitions = self.__positions_def
        precision_groups=resolve_precision_groups('simulation',self.__precision,
            engine_precision=getattr(self,'_Simulation__enginePrecision',None),
            analysis_precision=getattr(self,'_Simulation__analysisPrecision',None),
            strategy_parameter_precision=getattr(self,'_Simulation__strategyParameterPrecision',None),
            inference_precision=self.__inferencePrecision)
        quotes = {definition['quoteAsset'] for definition in definitions.values()}
        if len(quotes) != 1 or len(self.__assets) != 1:
            raise ValueError('GPU Simulation requires one shared quote asset')
        quote = next(iter(quotes))
        ratio = self.__assets_def[quote]['allocationRatio']
        if not math.isclose(sum(d['assumedRatio'] for d in definitions.values()), 1.0):
            raise ValueError('GPU Simulation requires assumedRatio values summing to one')
        registry = load_registry(self.path_project)
        specifications, parameters, configs = [], [], []
        for symbol, definition in definitions.items():
            tc = self.__tradeConfigurations[definition['tradeConfigurationCode']]
            name = getConfiguredStrategyName(tc)
            spec = registry.resolve(name)
            specifications.append(spec)
            parameters.append(_pack_strategy_parameters(spec, tc))
            precision = definition['precisions']
            table = fees.TRADINGFEE[definition['contractType']]
            configs.append(SymbolConfig(symbol=symbol,leverage=definition['leverage'], isolated=definition['isolated'],
                allocation_ratio=ratio * definition['assumedRatio'], max_allocation=definition['maxAllocatedBalance'],
                price_precision=precision['price'], quantity_precision=precision['quantity'], quote_precision=precision['quote'],
                market_fee=table['MARKET'].get(quote, table['MARKET']['DEFAULT']),
                limit_fee=table['LIMIT'].get(quote, table['LIMIT']['DEFAULT']), order_type=tc['orderType'],
                order_offset=tc['orderOffset'] or 0, fsl_immediate=tc['fullStopLossImmediate'],
                fsl_close=tc['fullStopLossClose'], post_stop_loss_reentry=tc['postStopLossReentry'], direction=tc.get('direction', 'BOTH')))
        spec = specifications[0]
        mixed = len({item.name for item in specifications}) != 1
        external_inputs, bound_features = {}, []
        for (symbol, definition), selected in zip(definitions.items(), specifications):
            if selected.input_kind == 'external_target':
                fields = tuple(feature.field for feature in selected.features)
                external_inputs[symbol] = _load_external_inputs(self.path_project, symbol,
                    self.__tradeConfigurations[definition['tradeConfigurationCode']], fields,
                    self.__simulationRange[0], self.__lastAnalysisTarget)
                # Explicit external controls are joined only after canonical
                # market validation; no signal is inferred from the market.
                bound_features.append((FeatureSpec('timestamp', 0, 'timestamp', 0, closed=False),))
            elif selected.input_kind == 'kline_window':
                bound_features.append((FeatureSpec(selected.input_indicator, 0, 'indicator', selected.input_field, selected.input_indicator,
                    (('nSamples', self.__tradeConfigurations[definition['tradeConfigurationCode']]['strategyParams']['nSamples']),)),))
            else:
                bound_features.append(bind_analysis_features(selected.features,
                    self.__analyzers[definition['currencyAnalysisConfigurationCode']]['analysisParams']))
        if mixed:
            from .gpu.mixed_strategies import mixed_strategy
            built = {}
            for item in specifications:
                if item.name not in built:
                    built[item.name] = item.build(self.path_project)
            strategy = mixed_strategy(tuple(built[item.name] for item in specifications), configs)
            parameters = [tuple(row) + (0.,) * (strategy.parameter_count - len(row)) for row in parameters]
            bound_features = [tuple(features) + tuple(FeatureSpec('_mixed_padding_' + str(index), 0,
                'timestamp', 0, closed=False) for index in range(len(features), strategy.feature_count))
                for features in bound_features]
        else:
            strategy = spec.build(self.path_project)
        analysis_parameters = {symbol: self.__analyzers[definition['currencyAnalysisConfigurationCode']]['analysisParams']
                               for symbol, definition in definitions.items()}
        combined = {symbol: getattr(self, '_Simulation__currencyAnalysisConfigurations', {}).get(definition['currencyAnalysisConfigurationCode'], {}).get('combined', {})
                    for symbol, definition in definitions.items()}
        if any(selected.input_kind in ('external_target', 'kline_window') and combined[symbol]
               for symbol, selected in zip(definitions, specifications)):
            raise ValueError('target/sma do not consume combined configurations')
        combined_models = tuple(FeatureSpec('_combined_model_' + str(index), 0, 'indicator', 'NNA', 'NNA',
            (('nnCode', params['nnCode']),)) for index, params in enumerate(
                params for configuration in combined.values() for params in configuration.values()
                if params.get('analysisType') == 'NNA'))
        from .gpu.nna import load_nna_models
        features_by_symbol = dict(zip(definitions, bound_features))
        models = load_nna_models(self.path_project, tuple(feature for features in bound_features for feature in features) + combined_models,
                                 analysis_parameters = analysis_parameters,
                                 include_configured = any(combined.values()),
                                 inference_precision=getattr(self,'_Simulation__inferencePrecision',32), simulation_models=self.__neuralNetworks)
        from .gpu.streaming import supports_streaming
        self.__gpuStreaming = supports_streaming(features_by_symbol, models=models, analysis_parameters=analysis_parameters,
                                                precision=precision_groups.analysis)
        self.__gpuSettings = dict(quote=quote, configs=configs, spec=spec, parameters=parameters,
            tracker_decoders=registry.tracker_decoders,
                                  features=bound_features[0], features_by_symbol=features_by_symbol,
                                  analysis_parameters=analysis_parameters, models=models, combined=combined,
                                  external_inputs=external_inputs, specifications=tuple(specifications), mixed=mixed,
                                  precision_groups=precision_groups)
        # These objects are immutable during a run. Model state remains in the
        # engine continuation, separate from the trusted strategy descriptor.
        self.__gpuSettings.update(strategy=strategy,
            candidates=torch.tensor([parameters], dtype=torch.float64,
                                    device='cuda'),
            report_configurations={symbol:self.__tradeConfigurations[definition['tradeConfigurationCode']]
                                   for symbol,definition in definitions.items()})
        self.__gpuAnalysis = None
        if any(combined.values()) or any(feature.source == 'combined' for features in bound_features for feature in features):
            from .gpu.streaming_combined import CombinedStreamingAnalysis
            self.__gpuAnalysis = CombinedStreamingAnalysis({s:d['precisions'] for s,d in definitions.items()},
                features_by_symbol, configuration=combined, registry=registry, models=models,
                analysis_parameters=analysis_parameters, precision=precision_groups.analysis,
                engine_precision=precision_groups.engine,workload=self.__getGPUWorkload())
            self.__gpuStreaming = True
        self.__gpuContinuation = None
        self.__gpuReportState = None
        self.__gpuTail = None
        self.__gpuPreparedEnd = None
        requested = self.__getGPUWorkload()['bufferCount']
        self.__gpuBufferDiagnostics = dict(requested=requested, actual=1 if requested == 1 else 2,
            fallback_reason=None, prepared_chunks=0, overlap_count=0)
        self.__gpuPending = None
        self.__gpuAnalysisStream = None
        self.__gpuConsumed = [None, None]
        # Cancellation uses the existing transport-close entry point. Install
        # cleanup only on this GPU instance; CPU source and behavior stay intact.
        close_transport = self.closeMarketTransport
        def close_gpu_transport():
            try:
                self.__closeGPUPipeline()
            finally:
                close_transport()
        self.closeMarketTransport = close_gpu_transport
        if not self.__gpuStreaming:
            if requested == 2:
                raise ValueError('gpuWorkload.bufferCount=2 requires streaming analysis; select one buffer for this simulation')
            self.__gpuBufferDiagnostics.update(actual=1, fallback_reason='non-streaming analysis')
        if not self.__gpuStreaming:
            import psutil
            from common import constants
            bars = (self.__simulationRange[1] - self.__simulationRange[0]) // constants.KLINTERVAL_S + 1
            estimated = bars * len(definitions) * 8192
            if estimated > psutil.virtual_memory().available * 0.7:
                raise MemoryError('GPU_REPLAY_MEMORY_BUDGET: full-window analysis exceeds available host memory')

    def __buildGPUReplay(self, replay_raw = None, final = True):
        self.__executeGPUReplay(self.__prepareGPUReplay(replay_raw), final)

    @__jobStage('simulation_gpu_prepare', device_attr='_Simulation__device')
    def __prepareGPUReplay(self, replay_raw = None):
        import torch
        from .gpu.engine import GPUSimulator, event_buffer_bytes
        from .gpu.pipeline import build_analysis, PreparedAnalysis
        definitions = self.__positions_def
        if not math.isclose(sum(d['assumedRatio'] for d in definitions.values()), 1.0):
            raise ValueError('GPU Simulation requires assumedRatio values summing to one')
        settings = self.__gpuSettings
        precision_groups=settings['precision_groups']
        quote, configs, spec, parameters = (settings[key] for key in ('quote', 'configs', 'spec', 'parameters'))
        analysis_parameters, models = settings['analysis_parameters'], settings['models']
        if replay_raw is None:
            replay_raw = {symbol: {table: {ts: row for ts, row in rows.items() if ts < self.__lastAnalysisTarget}
                                  for table, rows in raw.items()} for symbol, raw in self.__data_raw.items()}
        import psutil
        bars = len(next(iter(replay_raw.values()))['kline']) + int(self.__gpuStreaming)
        # Host decoding retains raw history and up to two intent or three target fills per bar.
        host_decode_bytes = bars * len(definitions) * 6144
        host_available = psutil.virtual_memory().available
        if host_decode_bytes > host_available * 0.7:
            raise MemoryError('GPU replay fill decoding exceeds current available host-memory budget')
        if not torch.cuda.is_available():
            raise RuntimeError('GPU Simulation requires an available CUDA device')
        free_device_bytes, _ = torch.cuda.mem_get_info()
        allocated_before_analysis = torch.cuda.memory_allocated()
        strategy = settings['strategy']
        persistent_intent = strategy.contract == 'intent' and (self.__partialLimitFills or any(config.order_type != 'MARKET' for config in configs))
        event_bytes = event_buffer_bytes(bars, len(definitions), strategy.state_size, 'orders' if persistent_intent else strategy.contract,
                                         max_handlers = 1 if persistent_intent else strategy.max_handlers,
                                         account_snapshots = len(definitions) <= 4)
        from .gpu.market_input import DenseMarketTable
        first_table = next(iter(replay_raw.values()))['kline']
        timestamps = first_table.timestamps if isinstance(first_table, DenseMarketTable) else tuple(sorted(first_table))
        report_capacity = min(bars, timestamps[-1] // 3600 - timestamps[0] // 3600 + 1)
        # reports.py allocates hourly rows, a summary, a count and int64 timestamps.
        report_bytes = (report_capacity * 30 + 22 + 1 + bars) * 8
        event_bytes += report_bytes
        device_budget = int(free_device_bytes)
        if event_bytes >= device_budget:
            raise MemoryError('GPU replay event trace exceeds current available CUDA-memory budget')
        # Reserve trace allocation before allowing analysis intermediates to grow.
        analysis_budget = device_budget - event_bytes
        if self.__gpuStreaming:
            from .gpu.streaming import StreamingAnalysis
            if self.__gpuAnalysis is None:
                self.__gpuAnalysis = StreamingAnalysis({s:d['precisions'] for s,d in definitions.items()},
                    settings['features_by_symbol'], precision=precision_groups.analysis,
                    max_bytes=analysis_budget, include_depth=False,
                    models=models, analysis_parameters=analysis_parameters,engine_precision=precision_groups.engine,workload=self.__getGPUWorkload())
            if settings.get('combined') and hasattr(self.__gpuAnalysis, 'inputs'):
                self.__gpuAnalysis.max_bytes = analysis_budget
                self.__gpuAnalysis.inputs.max_bytes = analysis_budget
            prepared = self.__gpuAnalysis.prepare(replay_raw)
        else:
            feature_groups = settings['features_by_symbol']
            if all(features == settings['features'] for features in feature_groups.values()):
                prepared = build_analysis(replay_raw, {s:d['precisions'] for s,d in definitions.items()},
                    settings['features'], precision=precision_groups.analysis, max_bytes=analysis_budget,
                    analysis_parameters=analysis_parameters, models=models,engine_precision=precision_groups.engine,workload=self.__getGPUWorkload())
            else:
                from .gpu.pipeline import prepare_market, PreparedAnalysis
                context = prepare_market(replay_raw, {s:d['precisions'] for s,d in definitions.items()},
                    tuple(feature for features in feature_groups.values() for feature in features),
                    precision=precision_groups.analysis, max_bytes=analysis_budget,
                    analysis_parameters=analysis_parameters, models=models,engine_precision=precision_groups.engine,workload=self.__getGPUWorkload())
                try:
                    prepared = PreparedAnalysis(context.symbols, context.timestamps, context.prices,
                                                context.build_features(feature_groups))
                finally:
                    context.clear()
        if settings.get('mixed') and any(item.input_kind in ('external_target', 'kline_window') for item in settings['specifications']):
            import numpy as np
            # Transform only the declared explicit-input adapters. The original
            # prepared observation stays immutable for observers and model input
            # histories; all other strategy columns keep their declared order.
            transformed = prepared.features.clone()
            for index, (symbol, selected) in enumerate(zip(prepared.symbols, settings['specifications'])):
                if selected.input_kind == 'external_target':
                    external_times, external_values = settings['external_inputs'][symbol]
                    indices = np.searchsorted(external_times, prepared.timestamps)
                    if (np.any(indices >= len(external_times)) or
                            not np.array_equal(external_times[indices], prepared.timestamps)):
                        raise ValueError('Target inputs do not match prepared symbol timestamps')
                    transformed[index, :, :2] = torch.tensor(np.asarray(external_values[indices]),
                        dtype=prepared.features.dtype, device=prepared.prices.device)
                elif selected.input_kind == 'kline_window':
                    selected.input_transform(prepared.prices[index], prepared.features[index, :, 0], output=transformed[index])
            prepared = PreparedAnalysis(prepared.symbols, prepared.timestamps, prepared.prices, transformed)
            transformed = None
        elif spec.input_kind == 'external_target':
            import numpy as np
            needed = len(prepared.symbols) * len(prepared.timestamps) * 2 * prepared.prices.element_size()
            if needed > analysis_budget:
                raise MemoryError('External target inputs exceed the GPU analysis budget')
            columns = []
            for symbol in prepared.symbols:
                external_times, external_values = settings['external_inputs'][symbol]
                indices = np.searchsorted(external_times, prepared.timestamps)
                if (np.any(indices >= len(external_times)) or
                        not np.array_equal(external_times[indices], prepared.timestamps)):
                    raise ValueError('Target inputs do not match prepared symbol timestamps')
                columns.append(torch.tensor(np.asarray(external_values[indices]),
                    dtype=prepared.features.dtype, device=prepared.prices.device))
            prepared.features = torch.stack(columns)
            columns = None
        elif spec.input_kind == 'kline_window':
            prepared.features = spec.input_transform(prepared.prices, prepared.features[:, :, 0])
        depth = None
        if self.__considerSlippage and isinstance(first_table, DenseMarketTable):
            if any(replay_raw[symbol]['depth'].timestamps != prepared.timestamps for symbol in prepared.symbols):
                raise ValueError('Slippage depth must align with prepared market timestamps')
            packed_depth = torch.empty((len(prepared.symbols), len(prepared.timestamps), 13),
                dtype=prepared.prices.dtype, pin_memory=True)
            depth_rows = packed_depth.numpy()
            for index, symbol in enumerate(prepared.symbols):
                rows = replay_raw[symbol]['depth'].rows
                depth_rows[index, :, :12] = rows[:, 2:14]
                depth_rows[index, :, 12] = rows[:, 15]
            depth = packed_depth.to(prepared.prices.device, non_blocking=True)
            # The pinned allocator keeps its pending transfer alive. The local
            # NumPy view must not retain the whole staging matrix through replay.
            depth_rows = packed_depth = None
        else:
            if self.__considerSlippage:
                depth = torch.tensor([[[float('nan') if value is None else value
                                        for value in replay_raw[symbol]['depth'][timestamp][2:14]] +
                                       [replay_raw[symbol]['depth'][timestamp][15]]
                                       for timestamp in prepared.timestamps] for symbol in prepared.symbols],
                                     dtype = prepared.prices.dtype, device = prepared.prices.device)
        prices, features, times, symbols = prepared.prices, prepared.features, prepared.timestamps, prepared.symbols
        # Keep only the actual inputs and immutable metadata. In particular, an
        # observed PreparedAnalysis is never mutated when the overlap is added.
        # Without this release it keeps the previous full arrays alive alongside
        # their concatenated replacements throughout event-buffer allocation.
        prepared = None
        liquidity = None
        if self.__partialLimitFills:
            if isinstance(first_table, DenseMarketTable):
                packed_liquidity = torch.empty((len(symbols), len(times), 3), dtype=prices.dtype)
                liquidity_rows = packed_liquidity.numpy()
                for index, symbol in enumerate(symbols):
                    table = replay_raw[symbol]['kline']
                    if table.timestamps != times:
                        raise ValueError('Partial LIMIT volume must align with prepared market timestamps')
                    liquidity_rows[index] = table.rows[:, (7, 9, 12)]
                liquidity = packed_liquidity.to(prices.device)
                liquidity_rows = packed_liquidity = None
            else:
                liquidity = torch.tensor([[[float('nan') if row[column] is None else row[column]
                    for column in (7, 9, 12)] for row in
                    (replay_raw[symbol]['kline'][timestamp] for timestamp in times)]
                    for symbol in symbols], dtype=prices.dtype, device=prices.device)
        allocated_growth = max(0, torch.cuda.memory_allocated() - allocated_before_analysis)
        self.__gpuBufferDiagnostics['prepared_chunks'] += 1
        return dict(prices=prices, features=features, times=times, symbols=symbols,
            depth=depth, liquidity=liquidity, event_bytes=event_bytes,
            device_budget=device_budget, allocated_growth=allocated_growth)

    @__jobStage('simulation_gpu_execute', device_attr='_Simulation__device')
    def __executeGPUReplay(self, inputs, final):
        import torch
        from .gpu.engine import GPUSimulator
        from .gpu.streaming_work import record_tensors
        record_tensors(inputs, torch.cuda.current_stream())
        settings, definitions = self.__gpuSettings, self.__positions_def
        precision_groups = settings['precision_groups']
        quote, configs, strategy = (settings[key] for key in ('quote', 'configs', 'strategy'))
        prices, features, times, symbols, depth, liquidity = (
            inputs[key] for key in ('prices', 'features', 'times', 'symbols', 'depth', 'liquidity'))
        event_bytes, device_budget, allocated_growth = (
            inputs[key] for key in ('event_bytes', 'device_budget', 'allocated_growth'))
        # Ownership moved into this frame. Release the original arrays before
        # allocating bridge concatenations; observers alone may retain them.
        inputs.clear()
        overlap = 0
        if self.__gpuStreaming:
            if self.__gpuTail is not None:
                old_prices, old_features, old_depth, old_time = self.__gpuTail
                prices = torch.cat((old_prices, prices), dim=1)
                features = torch.cat((old_features, features), dim=1)
                if depth is not None:
                    depth = torch.cat((old_depth, depth), dim=1)
                if liquidity is not None:
                    liquidity = torch.cat((self.__gpuContinuation.last_liquidity[:, None], liquidity), dim=1)
                times = (old_time,) + tuple(times)
                overlap = 1
            self.__gpuTail = None if final else (prices[:, -1:].clone(), features[:, -1:].clone(),
                depth[:, -1:].clone() if depth is not None else None, times[-1])
        options = dict(continuation=self.__gpuContinuation, return_continuation=not final) if self.__gpuStreaming else {}
        if self.__partialLimitFills:
            options.update(partial_limit_fills=True, liquidity=liquidity)
        if len(definitions) > 4:
            # Preserve the original analysis budget. Only optional account
            # snapshots use space left after actual input/analysis allocation;
            # the engine retains serial recording when the full buffer cannot fit.
            free_now, _ = torch.cuda.mem_get_info(prices.device)
            options['_account_snapshot_max_bytes'] = max(0, min(device_budget - allocated_growth, free_now) - event_bytes)
        device_timestamps = torch.tensor(times, dtype=torch.int64, device=prices.device)
        state_trace = None
        if getattr(self, '_Simulation__stateDiagnosticConsumer', None) is not None:
            try:
                free_now, _ = torch.cuda.mem_get_info(prices.device)
                # Preserve the existing analysis/event/report reservation and
                # the engine's 20% headroom. Larger portfolios also require
                # the ordinary split account snapshots at execution time.
                reserved = event_bytes + (prices.shape[1]*(len(symbols)*4+2)*8 if len(symbols)>4 else 0)
                available = max(0, min(device_budget-allocated_growth, free_now))
                trace_bytes = prices.shape[1]*(len(symbols)+2)*8
                if reserved+trace_bytes > available*.8:
                    raise MemoryError('State observation exceeds memory left after ordinary replay reservations')
                state_trace = torch.empty((prices.shape[1], len(symbols)+2),
                                          dtype=torch.float64, device=prices.device)
                options['trace'] = state_trace
            except Exception as error:
                self.__failStateDiagnostics(error, times[0])
        result = GPUSimulator().evaluate(prices, features,
            settings['candidates'], configs,
            initial_balance=self.__assets_def[quote]['initialWalletBalance'], strategy=strategy, precision=self.__precision, operation='simulation',
            record_events=True, depth=depth, consider_slippage=self.__considerSlippage,
            timestamps=device_timestamps,engine_precision=precision_groups.engine,
            analysis_precision=precision_groups.analysis,strategy_parameter_precision=precision_groups.strategy_parameter,inference_precision=precision_groups.inference,**options)
        if self.__gpuStreaming:
            self.__gpuContinuation = result.continuation
        self.__gpuReplay = dict(timestamps = times, symbols = symbols, overlap = overlap,
            result = result, quote = quote, quote_precision = configs[0].quote_precision,
            device_timestamps=device_timestamps, state_trace=state_trace)
