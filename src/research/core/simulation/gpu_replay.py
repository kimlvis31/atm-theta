"""CUDA simulation orchestration and result persistence without CPU replay."""
import math


def _pack_strategy_parameters(spec, configuration):
    """Preserve the validated legacy TEF descriptor's positional order."""
    if configuration.get('strategyType', 'tef') == 'tef':
        values = configuration['teff_functionParams']
        if not isinstance(values, (tuple, list)) or len(values) != len(spec.parameter_names):
            raise ValueError('TEF parameter count must match registered CUDA descriptor: ' + spec.name)
        values = dict(zip(spec.parameter_names, values))
    else:
        values = configuration.get('strategyParams', {})
    return spec.pack_parameters(values)


class Simulation:
    def __processGPUReplay(self):
        if self.__data_fetchGroups:
            return
        if self.__data_nextFetchPoint is not None:
            self.__sendMarketDataFetchRequests()
            return
        replay = None
        try:
            if self.__gpuReplay is None:
                self.__buildGPUReplay()
            from .gpu.reports import build_reports
            replay = self.__gpuReplay
            reports = self.__convertGPUReports(replay, build_reports)
        except Exception:
            for position in (self.__positions or {}).values():
                position['AE']['data'].clear()
            raise
        finally:
            if replay is not None:
                replay['result'] = None
            self.__gpuReplay = None
            self.__releaseGPUInputs()
        self.__tradeLogs = reports['tradeLogs']
        self.__periodicReports = reports['periodicReports']
        self.__simulationSummary = reports['simulationSummary']
        self.__updateCompletion(1.0)
        self.__saveGPUCompatibleResults()

    def __releaseGPUInputs(self):
        # Saved results do not reference market history or CPU analysis caches.
        for name in ('data_raw', 'data_agg', 'data_timestamps', 'lastClosedAggregations',
                     'lastClosedAggregations_timestamps', 'analysisKwargs',
                     'neuralNetworkInputCaches', 'neuralNetworks', 'combinedEngines', 'combinedLinearized'):
            container = getattr(self, '_Simulation__' + name, None)
            if container is not None:
                container.clear()

    def __convertGPUReports(self, replay, build_reports):
        return build_reports(replay['result'], replay['timestamps'],
            symbols = replay['symbols'], quote = replay['quote'],
            initial_balance = self.__assets_def[replay['quote']]['initialWalletBalance'],
            quote_precision = replay['quote_precision'], simulation_end = self.__simulationRange[1],
            configurations = {symbol: self.__tradeConfigurations[definition['tradeConfigurationCode']]
                              for symbol, definition in self.__positions_def.items()})

    def __buildGPUReplay(self):
        import torch
        from .gpu.engine import GPUSimulator, SymbolConfig, event_buffer_bytes
        from .gpu.pipeline import build_analysis
        from .gpu.strategy_registry import load_registry, bind_analysis_features
        from common.trade_core import fees, margin
        definitions = self.__positions_def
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
            name = tc.get('strategyType', 'tef')
            if name == 'tef':
                name = tc['teff_functionType']
            spec = registry.resolve(name)
            specifications.append(spec)
            parameters.append(_pack_strategy_parameters(spec, tc))
            precision = definition['precisions']
            table = fees.TRADINGFEE[definition['contractType']]
            configs.append(SymbolConfig(leverage=definition['leverage'], isolated=definition['isolated'],
                allocation_ratio=ratio * definition['assumedRatio'], max_allocation=definition['maxAllocatedBalance'],
                price_precision=precision['price'], quantity_precision=precision['quantity'], quote_precision=precision['quote'],
                market_fee=table['MARKET'].get(quote, table['MARKET']['DEFAULT']),
                limit_fee=table['LIMIT'].get(quote, table['LIMIT']['DEFAULT']), order_type=tc['orderType'],
                order_offset=tc['orderOffset'] or 0, fsl_immediate=tc['fullStopLossImmediate'],
                fsl_close=tc['fullStopLossClose'], post_stop_loss_reentry=tc['postStopLossReentry'], direction=tc.get('direction', 'BOTH'),
                maintenance_tiers=tuple((r[1],r[2],r[4],r[5]) for r in margin._LEVERAGEMARGINTABLE[symbol])))
        if len({spec.name for spec in specifications}) != 1:
            raise ValueError('GPU Simulation requires the same registered strategy for all symbols')
        spec = specifications[0]
        bound_features = [bind_analysis_features(spec.features, self.__analyzers[d['currencyAnalysisConfigurationCode']]['analysisParams']) for d in definitions.values()]
        if any(features != bound_features[0] for features in bound_features):
            raise ValueError('GPU symbols require identical active analysis parameters')
        replay_raw = {symbol: {table: {ts: row for ts, row in rows.items() if ts < self.__lastAnalysisTarget} for table, rows in raw.items()} for symbol, raw in self.__data_raw.items()}
        import psutil
        bars = len(next(iter(replay_raw.values()))['kline'])
        # Host decoding retains raw history and up to two intent or three target fills per bar.
        host_decode_bytes = bars * len(definitions) * 6144
        host_available = psutil.virtual_memory().available
        if host_decode_bytes > host_available * 0.7:
            raise MemoryError('GPU replay fill decoding exceeds current available host-memory budget')
        if not torch.cuda.is_available():
            raise RuntimeError('GPU Simulation requires an available CUDA device')
        free_device_bytes, _ = torch.cuda.mem_get_info()
        strategy = spec.build(self.path_project)
        event_bytes = event_buffer_bytes(bars, len(definitions), strategy.state_size, strategy.contract,
                                         max_handlers = strategy.max_handlers)
        timestamps = tuple(sorted(next(iter(replay_raw.values()))['kline']))
        report_capacity = min(bars, timestamps[-1] // 3600 - timestamps[0] // 3600 + 1)
        # reports.py allocates hourly rows, a summary, a count and int64 timestamps.
        report_bytes = (report_capacity * 30 + 22 + 1 + bars) * 8
        event_bytes += report_bytes
        device_budget = int(free_device_bytes * 0.7)
        if event_bytes >= device_budget:
            raise MemoryError('GPU replay event trace exceeds current available CUDA-memory budget')
        # Reserve trace allocation before allowing analysis intermediates to grow.
        analysis_budget = device_budget - event_bytes
        analysis_parameters = {symbol: self.__analyzers[definition['currencyAnalysisConfigurationCode']]['analysisParams']
                               for symbol, definition in definitions.items()}
        from .gpu.nna import load_nna_models
        models = load_nna_models(self.path_project, bound_features[0],
                                 analysis_parameters = analysis_parameters,
                                 include_configured = bool(self.__analysisExport))
        prepared = build_analysis(replay_raw, {s:d['precisions'] for s,d in definitions.items()},
            bound_features[0], precision=64 if self.__precision == 64 else 32, max_bytes=analysis_budget,
            analysis_parameters=analysis_parameters, models=models)
        if self.__analysisExport:
            from .gpu.exports import build_exports
            export_configurations = {}
            for symbol, definition in definitions.items():
                analyzer = dict(self.__analyzers[definition['currencyAnalysisConfigurationCode']])
                analyzer['combined'] = self.__currencyAnalysisConfigurations[definition['currencyAnalysisConfigurationCode']].get('combined')
                export_configurations[symbol] = analyzer
            exports = build_exports(replay_raw, {symbol: definition['precisions'] for symbol, definition in definitions.items()},
                                    export_configurations, max_bytes = analysis_budget, models = models)
            for symbol, exported in exports.items():
                self.__positions[symbol]['AE'] = exported
        depth = None
        if self.__considerSlippage:
            depth = torch.tensor([[[float('nan') if value is None else value
                                    for value in replay_raw[symbol]['depth'][timestamp][2:14]] +
                                   [replay_raw[symbol]['depth'][timestamp][15]]
                                   for timestamp in prepared.timestamps] for symbol in prepared.symbols],
                                 dtype = torch.float64, device = prepared.prices.device)
        result = GPUSimulator().evaluate(prepared.prices, prepared.features,
            torch.tensor([parameters], dtype=torch.float64, device=prepared.prices.device), configs,
            initial_balance=self.__assets_def[quote]['initialWalletBalance'], strategy=strategy, precision=self.__precision, operation='simulation',
            record_events=True, depth=depth, consider_slippage=self.__considerSlippage,
            timestamps=torch.tensor(prepared.timestamps, dtype=torch.int64, device=prepared.prices.device))
        self.__gpuReplay = dict(timestamps = prepared.timestamps, symbols = prepared.symbols,
            result = result, quote = quote, quote_precision = configs[0].quote_precision)
