"""Replay only CUDA-produced fills through the original account/report code."""
from collections import defaultdict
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
        if self.__gpuReplay is None:
            self.__buildGPUReplay()
        replay = self.__gpuReplay
        timestamps, grouped = replay['timestamps'], replay['events']
        import time
        started = time.perf_counter()
        while replay['cursor'] < len(timestamps) and time.perf_counter() - started < .05:
            index = replay['cursor']
            timestamp = timestamps[index]
            for event in grouped.get(index, ()):
                symbol = replay['symbols'][event['symbol_index']]
                position = self.__positions[symbol]
                if event['liquidation']:
                    position['liquidationPrice'] = event['price']
                    self.__liquidatePosition(timestamp, symbol)
                else:
                    entering = position['quantity'] == 0 or (position['quantity'] > 0) == (event['side'] == 'BUY')
                    if entering:
                        self.__allocateBalance(symbol, True)
                    logic = event['logic_source']
                    tracker_update = None
                    if event['phase'] == 2:
                        triggered = ('LONG' if position['quantity'] > 0 else 'SHORT', timestamp)
                        tracker_update = {'slExited': dict.fromkeys(('onComplete', 'onPartial', 'onFail'), triggered)}
                    definition = self.__positions_def[symbol]
                    strategy_id = self.__tradeConfigurations[definition['tradeConfigurationCode']].get('strategyType', 'tef')
                    self.__orderCreationRequest_generate(symbol, logic, event['order_type'], event['side'], event['quantity'], event['price'], tcTrackerUpdate=tracker_update, strategyID=strategy_id)
                    order_code = position['_orderCreationRequest']['orderCode']
                    self.__processTrade(timestamp, symbol, event['side'], event['order_type'], event['quantity'], event['price'])
                    self.__removeOrder(order_code)
                self.__updateAccount(timestamp)
            if not grouped.get(index):
                self.__updateAccount(timestamp)
            self.__handleAnalysisResults(timestamp, self.__generateAnalysis(timestamp))
            for position in self.__positions.values():
                position['_tradeHandlers'].clear()
            self.__updateWalletBalanceTrendAnalysis(timestamp)
            self.__updatePeriodicReport(timestamp)
            replay['cursor'] += 1
            self.__nextAnalysisTarget = timestamp
        self.__updateCompletion(round(replay['cursor'] / len(timestamps), 5))
        if replay['cursor'] == len(timestamps):
            result = replay['result']
            asset = self.__assets[replay['quote']]
            expected = result.field('wallet_balance')[0].item()
            if asset['walletBalance'] != expected:
                raise RuntimeError('GPU replay wallet mismatch: CPU ledger=%r GPU=%r' % (asset['walletBalance'], expected))
            if len(self.__tradeLogs) != int(result.field('trade_count')[0].item()):
                raise RuntimeError('GPU replay trade count mismatch')
            for i, symbol in enumerate(replay['symbols']):
                quantity = result.positions[0, i, 0].item()
                if self.__positions[symbol]['quantity'] != quantity:
                    raise RuntimeError('GPU replay quantity mismatch: ' + symbol)
            self.__saveGPUCompatibleResults()

    def __buildGPUReplay(self):
        import torch
        from .gpu.engine import GPUSimulator, SymbolConfig
        from .gpu.pipeline import build_analysis
        from .gpu.strategy_registry import load_registry, bind_analysis_features
        from common.trade_core import fees, margin
        if self.__considerSlippage:
            raise ValueError('GPU Simulation does not support slippage')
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
            if tc.get('direction', 'BOTH') != 'BOTH':
                raise ValueError('GPU Simulation currently requires BOTH trading direction')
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
                fsl_close=tc['fullStopLossClose'], post_stop_loss_reentry=tc['postStopLossReentry'],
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
        # Host decoding retains raw history and may produce four fills per bar.
        host_decode_bytes = bars * len(definitions) * 6144
        host_available = psutil.virtual_memory().available
        if host_decode_bytes > host_available * 0.7:
            raise MemoryError('GPU replay fill decoding exceeds current available host-memory budget')
        if not torch.cuda.is_available():
            raise RuntimeError('GPU Simulation requires an available CUDA device')
        free_device_bytes, _ = torch.cuda.mem_get_info()
        event_bytes = bars * len(definitions) * 4 * 10 * 8
        device_budget = int(free_device_bytes * 0.7)
        if event_bytes >= device_budget:
            raise MemoryError('GPU replay event trace exceeds current available CUDA-memory budget')
        # Reserve trace allocation before allowing analysis intermediates to grow.
        analysis_budget = device_budget - event_bytes
        prepared = build_analysis(replay_raw, {s:d['precisions'] for s,d in definitions.items()},
            bound_features[0], precision=64, max_bytes=analysis_budget)
        result = GPUSimulator().evaluate(prepared.prices, prepared.features,
            torch.tensor([parameters], dtype=torch.float64, device=prepared.prices.device), configs,
            initial_balance=self.__assets_def[quote]['initialWalletBalance'], strategy=spec.build(self.path_project), precision=64,
            record_events=True)
        events = defaultdict(list)
        for event in result.fill_events():
            events[event['index']].append(event)
        result.events = None
        self.__gpuReplay = dict(timestamps=prepared.timestamps, symbols=prepared.symbols, events=events,
            cursor=0, result=result, quote=quote, quote_precision=configs[0].quote_precision)
