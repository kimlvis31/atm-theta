"""Canonical raw aggregation and causal CUDA feature alignment."""
from dataclasses import dataclass
import ctypes

import torch

from .analysis import AnalysisCache, _REQUIRED, select_indicator_field
from .precision import effective_analysis_precision


@dataclass
class PreparedAnalysis:
    symbols: tuple
    timestamps: tuple
    prices: object
    features: object


def _price_dtype(analysis_precision, engine_precision):
    if engine_precision is not None and (type(engine_precision) is not int or engine_precision not in (32,64)):
        raise ValueError('Resolved engine precision must be 32 or 64')
    selected = analysis_precision if engine_precision is None else engine_precision
    return torch.float64 if selected==64 else torch.float32


def prepare_market(raw_by_symbol, precisions, features, *, simulation_interval = 0,
                   precision = 64, device = 'cuda', max_bytes = None,
                   analysis_parameters = None, models = None, include_depth = False, engine_precision = None, workload = None):
    """Build [symbol, decision bar, OHLC/feature] CUDA inputs.

    Decisions occur at the raw simulation bar close. Higher interval indicators
    reference only their completed bars. Missing completed history stays NaN.
    Raw dictionaries must contain identical aligned timestamps for every table.
    """
    from common import auxiliaries, constants
    from .market_memory import resolve_memory_budget
    max_bytes = resolve_memory_budget(max_bytes,device)

    if precision not in (16, 32, 64) or max_bytes <= 0:
        raise ValueError('Invalid arithmetic precision or memory budget')
    precision = effective_analysis_precision(precision)
    price_dtype = _price_dtype(precision,engine_precision)
    if simulation_interval != constants.KLINTERVAL:
        raise NotImplementedError('Simulation currently requires the canonical raw interval')
    if not raw_by_symbol:
        raise ValueError('At least one symbol is required')
    symbols = tuple(raw_by_symbol)
    timestamps = tuple(sorted(raw_by_symbol[symbols[0]]['kline']))
    if not timestamps:
        raise ValueError('Raw history is empty')
    intervals = {feature.interval for feature in features} | {simulation_interval}
    available_widths = {'kline': 11, 'depth': 14, 'metric': 5, 'aggTrade': 8}
    required = {'kline'}
    if include_depth:
        required.add('depth')
    for model in (models or {}).values():
        for spec in model.getInputs() or ():
            if spec['source'] in ('raw', 'aggregated'):
                required.add(spec['target'])
            if spec['source'] != 'raw' and 'intervalID' in spec:
                intervals.add(spec['intervalID'])
            if spec['source'] == 'analysis':
                required.update(_REQUIRED.get(spec['target'].split('_')[0], ('kline',)))
    for feature in features:
        if feature.source == 'indicator':
            required.update(_REQUIRED.get(feature.analysis, ('kline',)))
        elif feature.source in available_widths:
            required.add(feature.source)
    widths = {name: width for name, width in available_widths.items() if name in required}
    # Conservative bound includes aggregate tables, indicator cache and outputs.
    ivp = (any(feature.source == 'indicator' and feature.analysis == 'IVP' for feature in features) or
           any(spec['source'] == 'analysis' and spec['target'].split('_')[0] == 'IVP'
               for model in (models or {}).values() for spec in model.getInputs() or ()))
    tick_inputs = (any(feature.source=='indicator' and feature.analysis in ('MFI','DMIxADX','STS') for feature in features) or
                   any(spec['source']=='analysis' and spec['target'].split('_')[0] in ('MFI','DMIxADX','STS')
                       for model in (models or {}).values() for spec in model.getInputs() or ()))
    tick = auxiliaries.getNextIntervalTickTimestamp
    step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
    if any(type(key) is not int or key < 0 or tick(intervalID=constants.KLINTERVAL,timestamp=key,nTicks=0)!=key for key in timestamps):
        raise ValueError('Raw timestamps must be nonnegative canonical interval openings')
    if any(right-left!=step for left,right in zip(timestamps,timestamps[1:])):
        raise ValueError('Raw history has missing canonical bars; provide explicit dummy rows')
    interval_groups = {}
    for interval in intervals-{simulation_interval}:
        groups = []
        opening = tick(intervalID=interval,timestamp=timestamps[0],nTicks=0)
        while opening<=timestamps[-1]:
            ending = tick(intervalID=interval,timestamp=opening,nTicks=1)
            if opening>=timestamps[0] and ending<=timestamps[-1]+step:groups.append((opening,ending))
            opening = ending
        interval_groups[interval] = groups
    from .market_memory import plan_market_memory
    memory_plan = plan_market_memory(len(symbols),len(timestamps),
        {interval:len(groups) for interval,groups in interval_groups.items()},widths,features,
        precision=precision,price_bytes=8 if price_dtype==torch.float64 else 4,ivp=ivp,
        include_depth=include_depth,max_bytes=max_bytes,models=models,workload=workload)
    if not memory_plan['fits']:
        raise ValueError('Analysis input exceeds the configured memory budget: resident='+str(memory_plan['resident_bytes'])+
            ', preparation_peak='+str(memory_plan['preparation_peak_bytes'])+', feature_output='+str(memory_plan['feature_output_bytes'])+
            ', indicator_cache='+str(memory_plan['indicator_cache_bytes'])+', workspace='+str(memory_plan['workspace_bytes']))
    dtype = torch.float64 if precision == 64 else torch.float32
    price_outputs, states, depth_outputs = [], {}, []
    for symbol in symbols:
        raw = raw_by_symbol[symbol]
        for name in widths:
            if name not in raw or tuple(sorted(raw[name])) != timestamps:
                raise ValueError('Raw tables must have identical aligned timestamps: ' + symbol)
        if any(raw['kline'][key][1] != key + step - 1 or not raw['kline'][key][constants.KLINDEX_CLOSED] for key in timestamps):
            raise ValueError('Simulation decisions require completed canonical raw bars')
        tick_kline = torch.tensor([[float('nan') if value is None else value
                    for value in raw['kline'][key][:widths['kline']]] for key in timestamps],
                    dtype=torch.float64, device=device) if tick_inputs else None
        tensors = {name: torch.tensor([[float('nan') if value is None else value
                    for value in raw[name][key][:width]] for key in timestamps],
                    dtype = price_dtype, device = device) for name, width in widths.items()}
        sources = {name: torch.tensor([raw[name][key][width + 1] for key in timestamps],
                    dtype = torch.int64, device = device) for name, width in widths.items()}
        decision = torch.tensor([raw['kline'][key][1] for key in timestamps], dtype = torch.int64, device = device)
        price_outputs.append(tensors['kline'][:,2:6].to(dtype=price_dtype))
        if price_dtype!=dtype and not ivp:
            price_outputs[-1] = price_outputs[-1].clone(memory_format=torch.contiguous_format)
        if include_depth:
            depth_outputs.append(torch.cat((tensors['depth'][:,2:14].to(dtype=price_dtype),
                                            sources['depth'][:,None].to(price_dtype)),dim=1))
        # IVP converts the engine-rounded kline into its existing grid carrier.
        # Ordinary analysis receives the same engine-rounded market inputs.
        ivp_tensors = {'kline':tensors['kline'].to(dtype=torch.float64)} if ivp and dtype!=torch.float64 else None
        tensors = {name:value.to(dtype=dtype) for name,value in tensors.items()}
        tick_tensors = tensors
        if tick_inputs:
            tick_carrier = tensors['kline'].to(dtype=torch.float64).clone()
            tick_carrier[:,2:6] = tick_kline[:,2:6]
            tick_kline = None
            tick_tensors = dict(tensors, kline=tick_carrier)
        market, closes, opens, ivp_market, tick_market = {}, {}, {}, {}, {}
        for interval in intervals:
            if interval == simulation_interval:
                market[interval] = tensors
                if tick_inputs:
                    tick_market[interval] = tick_carrier
                if ivp_tensors is not None:
                    ivp_market[interval] = ivp_tensors['kline']
                opens[interval] = timestamps
                closes[interval] = decision
                continue
            groups = interval_groups[interval]
            if not groups:
                market[interval] = {name: tensor[:0] for name, tensor in tensors.items()}
                if tick_inputs:
                    tick_market[interval] = tick_carrier[:0]
                opens[interval] = ()
                closes[interval] = decision[:0]
                continue
            opens[interval] = tuple(first for first, _ in groups)
            bounds = torch.tensor([[(first - timestamps[0]) // step,
                                    (last - timestamps[0]) // step, first, last - 1]
                                   for first, last in groups], dtype = torch.int64, device = device)
            market[interval] = {name: _aggregate_cuda(tensor, sources[name], bounds, name,
                                                     precisions[symbol])
                                for name, tensor in tensors.items()}
            if tick_inputs:
                tick_market[interval] = _aggregate_cuda(tick_carrier,sources['kline'],bounds,'kline',precisions[symbol],arithmetic_dtype=dtype)
            if ivp_tensors is not None:
                ivp_market[interval] = _aggregate_cuda(ivp_tensors['kline'],sources['kline'],bounds,'kline',precisions[symbol])
            closes[interval] = bounds[:, 3].contiguous()
        # A valid raw window can end before its first completed higher candle.
        # Keep that interval's empty alignment metadata for closed/forming
        # selection, but never pass it as an invalid empty raw cache input.
        completed_market = {interval: tables for interval,tables in market.items() if len(closes[interval])}
        cache = AnalysisCache(completed_market, precisions[symbol], precision = precision, device = device,
                              max_bytes = memory_plan['ordinary_cache_bytes'] // len(symbols))
        cache.ivp_market.update(ivp_market)
        cache.tick_market.update({interval:value for interval,value in tick_market.items() if len(closes[interval])})
        cache._versions.extend((tensor,tensor._version) for tensor in cache.tick_market.values())
        cache._versions.extend((tensor,tensor._version) for tensor in ivp_market.values())
        states[symbol] = {'tensors': tensors, 'sources': sources, 'decision': decision,
                          'market': market, 'opens': opens, 'closes': closes, 'cache': cache,
                          'ivp_tensors':ivp_tensors if ivp_tensors is not None else tensors}
        states[symbol]['tick_tensors'] = tick_tensors
    prepared = PreparedMarket(symbols, timestamps, torch.stack(price_outputs), states, precisions,
                          precision, max_bytes, analysis_parameters or {}, models or {},
                          torch.stack(depth_outputs) if depth_outputs else None,engine_precision)
    prepared.workload = dict(workload or {})
    prepared.memory_plan = memory_plan
    return prepared


class PreparedMarket:
    def __init__(self, symbols, timestamps, prices, states, precisions, precision, max_bytes,
                 analysis_parameters, models, depth, engine_precision=None):
        precision = effective_analysis_precision(precision)
        self.symbols = symbols
        self.timestamps = timestamps
        self.prices = prices
        self.states = states
        self.precisions = precisions
        self.precision = precision
        self.dtype = torch.float64 if precision==64 else torch.float32
        self.engine_precision = engine_precision
        self.max_bytes = max_bytes
        self.analysis_parameters = analysis_parameters
        self.models = dict(models)
        self.depth = depth

    def prefetch_indicators(self, groups, *, should_stop=None):
        """Collect independent immutable histories within each existing cache cap.

        Groups contain (features_by_symbol, analysis_parameters) pairs. Model
        inputs on the canonical interval share precisely the strategy cache;
        higher-interval NNA windows have a different origin and keep their own
        existing cache and preview path.
        """
        from .indicator_batch import BATCH_CODES, get_many
        from .plugins import get_plugin
        requests, seen, sizes, counts = [], set(), {}, {}
        def add(symbol, interval, code, parameters):
            if code not in BATCH_CODES and code != 'IVP':
                return
            cache = self.states[symbol]['cache']
            if interval not in cache.market:
                return
            normalized, _ = cache._parameters(code, parameters)
            key = (id(cache), interval, code, normalized)
            if key in seen:
                return
            seen.add(key)
            bars = next(iter(cache.market[interval].values())).shape[0]
            size = len(get_plugin(code).FIELDS) * bars * (8 if self.precision==64 or code=='IVP' else 4)
            used = sizes.get(id(cache), 0)
            count = counts.get(id(cache), 0)
            if used+size>cache.max_bytes or count>=cache.max_entries:
                return
            sizes[id(cache)], counts[id(cache)] = used+size, count+1
            requests.append((cache, interval, code, parameters))
        for features_by_symbol, settings in groups:
            for symbol, features in features_by_symbol.items():
                for feature in features:
                    if should_stop is not None and should_stop():
                        from ...optimization.parameter_optimizer import OptimizationCancelled
                        raise OptimizationCancelled()
                    if feature.source != 'indicator':
                        continue
                    if feature.closed or feature.interval==0:
                        add(symbol, feature.interval, feature.analysis, dict(feature.parameters))
                    if feature.analysis=='NNA':
                        model = self.models.get(dict(feature.parameters).get('nnCode'))
                        for spec in model.getInputs() or () if model is not None else ():
                            if spec['source']=='analysis' and spec['intervalID']==0:
                                parameters = settings.get(symbol, {}).get(0, {}).get(spec['target'])
                                if parameters is not None:
                                    add(symbol, 0, spec['target'].split('_')[0], parameters)
        if requests:
            get_many(requests)

    def prefix(self, symbol, interval, index, *, ivp=False, tick=False):
        from common import auxiliaries
        state = self.states[symbol]
        protected = ivp and self.precision!=64
        tensors = state['tick_tensors'] if tick else state['ivp_tensors'] if protected else state['tensors']
        if interval == 0:
            return {name: tensor[:index + 1] for name, tensor in tensors.items()}
        next_tick = auxiliaries.getNextIntervalTickTimestamp
        opening = next_tick(intervalID = interval, timestamp = self.timestamps[0], nTicks = 0)
        prefix_bases = state.setdefault('prefix_bases', {})
        key = (interval,'tick') if tick else (interval,'IVP') if protected else interval
        if key not in prefix_bases:
            groups = []
            while opening <= self.timestamps[-1]:
                ending = next_tick(intervalID = interval, timestamp = opening, nTicks = 1)
                groups.append((max(0, (opening - self.timestamps[0]) // 60),
                               min(len(self.timestamps), (ending - self.timestamps[0]) // 60), opening, ending - 1))
                opening = ending
            bounds = torch.tensor(groups, dtype = torch.int64, device = self.prices.device)
            bases = {name: _aggregate_cuda(tensor, state['sources'][name], bounds, name, self.precisions[symbol],
                                          arithmetic_dtype=self.dtype if tick and name=='kline' else None)
                     for name, tensor in tensors.items()}
            prefix_bases[key] = (tuple(group[2] for group in groups), bases)
        openings, bases = prefix_bases[key]
        from bisect import bisect_right
        current = bisect_right(openings, self.timestamps[index]) - 1
        opening = openings[current]
        ending = next_tick(intervalID = interval, timestamp = opening, nTicks = 1)
        bounds = torch.tensor([[max(0, (opening - self.timestamps[0]) // 60), index + 1, opening, ending - 1]],
                              dtype = torch.int64, device = self.prices.device)
        # Completed history is immutable; only the current forming row is rebuilt.
        return {name: torch.cat((bases[name][:current],
                    _aggregate_cuda(tensor, state['sources'][name], bounds, name, self.precisions[symbol],
                                    arithmetic_dtype=self.dtype if tick and name=='kline' else None)), dim = 0)
                for name, tensor in tensors.items()}

    def _forming_indicators(self, features_by_symbol, should_stop):
        """Batch independent prefixes at the same decision time, never future rows."""
        from .indicator_batch import BATCH_CODES, get_many
        from .plugins import get_plugin
        budget = self.max_bytes//2
        groups, outputs = {}, {}
        itemsize = 8 if self.precision==64 else 4
        for symbol, features in features_by_symbol.items():
            for position, feature in enumerate(features):
                if (feature.source!='indicator' or (feature.analysis not in BATCH_CODES and feature.analysis!='IVP') or
                        feature.closed or feature.interval==0):
                    continue
                key = (symbol,feature.interval,feature.analysis=='IVP',feature.analysis in ('MFI','DMIxADX','STS'))
                groups.setdefault(key,[]).append((position,feature))
        # A partition owns both its prefix inputs and all returned field vectors.
        # Oversized groups retain the existing one-feature prefix path below.
        partitions, pending, size = [], [], 0
        for (symbol,interval,ivp,tick), selected in groups.items():
            state = self.states[symbol]
            rows = len(state['closes'][interval])+2
            unique = {(feature.analysis,state['cache']._parameters(feature.analysis,dict(feature.parameters))[0]):feature
                      for _,feature in selected}
            fields = sum(len(get_plugin(feature.analysis).FIELDS) for feature in unique.values())
            source = state['tick_tensors'] if tick else state['ivp_tensors'] if ivp and self.precision!=64 else state['tensors']
            estimate = rows*(sum(table.shape[1]*table.element_size() for table in source.values())+fields*itemsize)
            if estimate>budget:
                continue
            if pending and size+estimate>budget:
                partitions.append(pending)
                pending, size = [], 0
            pending.append((symbol,interval,ivp,tick,selected))
            size += estimate
            for position,_ in selected:
                outputs[symbol,position] = torch.empty(len(self.timestamps),dtype=self.dtype,device=self.prices.device)
        if pending:
            partitions.append(pending)
        for index in range(len(self.timestamps)) if partitions else ():
            if should_stop is not None and should_stop():
                from ...optimization.parameter_optimizer import OptimizationCancelled
                raise OptimizationCancelled()
            for partition in partitions:
                caches, requests, destinations = [], [], []
                try:
                    for symbol,interval,ivp,tick,selected in partition:
                        tables = self.prefix(symbol,interval,index,ivp=ivp,tick=tick)
                        cache = AnalysisCache({interval:tables},self.precisions[symbol],
                            precision=self.precision,max_bytes=budget)
                        caches.append(cache)
                        for position,feature in selected:
                            requests.append((cache,interval,feature.analysis,dict(feature.parameters)))
                            destinations.append((symbol,position,feature))
                    results = get_many(requests)
                    for (symbol,position,feature), result in zip(destinations,results):
                        outputs[symbol,position][index] = select_indicator_field(feature,result)[-1]
                finally:
                    for cache in caches:
                        cache.clear()
                # Release entire histories before preparing the next partition.
                results = requests = destinations = tables = result = caches = cache = None
        return outputs

    def _nna_features(self, features_by_symbol, should_stop):
        """Predict independent histories together, then score each consumer."""
        from .nna import precompute_market_nna, precompute_market_nna_predictions_many
        from .streaming import _parameter_key
        groups, outputs = {}, {}
        for symbol, features in features_by_symbol.items():
            for position, feature in enumerate(features):
                if feature.source != 'indicator' or feature.analysis != 'NNA':
                    continue
                parameters = dict(feature.parameters)
                model = self.models.get(parameters.get('nnCode'))
                legacy = model is not None and model.getInputs() is None
                if legacy:
                    parameters['_legacy_interval'] = feature.interval
                key = (symbol, parameters.get('nnCode'), id(model), parameters.get('_legacy_interval') if legacy else None)
                group = groups.setdefault(key, [symbol, parameters, {}, 6 if legacy else 5])
                score_key = _parameter_key(parameters)
                group[2].setdefault(score_key, [parameters, []])[1].append((symbol, position))
        remaining = list(groups.values())
        rows = len(self.timestamps)
        retained = rows * sum(len(group[2]) for group in remaining) * self.dtype.itemsize
        budget = self.max_bytes // 2 - retained
        while remaining:
            if should_stop is not None and should_stop():
                from ...optimization.parameter_optimizer import OptimizationCancelled
                raise OptimizationCancelled()
            partition, reserved = [], 0
            for group in remaining:
                # Predictions/masks and score destinations coexist until this
                # partition is consumed; inference owns the other half budget.
                size = rows * group[3]
                if partition and reserved + size > budget:
                    break
                if size > budget:
                    raise MemoryError('NNA predictions and consumer scores exceed the shared memory budget')
                partition.append(group)
                reserved += size
            predicted = precompute_market_nna_predictions_many(self,
                [(symbol, parameters) for symbol, parameters, _, _ in partition], should_stop=should_stop)
            for (symbol, _, consumers, _), predictions in zip(partition, predicted):
                for parameters, destinations in consumers.values():
                    scores = precompute_market_nna(self, symbol, parameters,
                        should_stop=should_stop, predictions=predictions)['NNA']
                    for destination in destinations:
                        outputs[destination] = scores
            predicted = predictions = None
            remaining = remaining[len(partition):]
        return outputs

    def build_features(self, features_by_symbol, *, should_stop = None):
        self.prefetch_indicators(((features_by_symbol,self.analysis_parameters),), should_stop=should_stop)
        forming = self._forming_indicators(features_by_symbol,should_stop)
        nna = self._nna_features(features_by_symbol, should_stop)
        outputs = []
        for symbol in self.symbols:
            state = self.states[symbol]
            columns = []
            for position, feature in enumerate(features_by_symbol[symbol]):
                if should_stop is not None and should_stop():
                    from ...optimization.parameter_optimizer import OptimizationCancelled
                    raise OptimizationCancelled()
                if feature.source == 'timestamp':
                    columns.append((state['decision'] - state['decision'][0]).to(self.dtype))
                    continue
                if (symbol,position) in forming:
                    columns.append(forming[symbol,position])
                    continue
                if feature.source == 'indicator' and feature.analysis == 'NNA':
                    scores = nna[symbol, position]
                    if feature.closed and feature.interval != 0:
                        closes = state['closes'][feature.interval]
                        if not len(closes):
                            scores = torch.full_like(scores, float('nan'))
                        else:
                            completed = torch.searchsorted(closes, state['decision'], right = True) - 1
                            raw_indices = torch.searchsorted(state['decision'], closes)
                            scores = scores[raw_indices[completed.clamp(min = 0)]].masked_fill(completed < 0, float('nan'))
                    columns.append(scores)
                    continue
                if not feature.closed and not (feature.source=='indicator' and feature.interval==0):
                    values = []
                    for index in range(len(self.timestamps)):
                        tables = self.prefix(symbol, feature.interval, index,
                                             ivp=feature.source=='indicator' and feature.analysis=='IVP',
                                             tick=feature.source=='indicator' and feature.analysis in ('MFI','DMIxADX','STS'))
                        if feature.source == 'indicator':
                            cache = AnalysisCache({feature.interval: tables}, self.precisions[symbol],
                                precision = self.precision, max_bytes = self.max_bytes // 2)
                            values.append(select_indicator_field(feature,
                                cache.get(feature.interval, feature.analysis, dict(feature.parameters)))[-1])
                            cache.clear()
                        elif feature.source in tables:
                            values.append(tables[feature.source][-1, feature.field])
                        else:
                            raise ValueError('Unsupported forming feature source: ' + str(feature.source))
                    columns.append(torch.stack(values))
                    continue
                closes = state['closes'][feature.interval]
                if not len(closes):
                    if feature.source == 'closed':
                        columns.append(torch.zeros(len(self.timestamps), dtype = self.dtype, device = self.prices.device))
                        continue
                    columns.append(torch.full((len(self.timestamps),), float('nan'), dtype = self.dtype, device = self.prices.device))
                    continue
                indices = torch.searchsorted(closes, state['decision'], right = True) - 1
                if feature.source == 'indicator':
                    vector = select_indicator_field(feature,
                        state['cache'].get(feature.interval, feature.analysis, dict(feature.parameters)))
                elif feature.source in state['market'][feature.interval]:
                    vector = state['market'][feature.interval][feature.source][:, feature.field]
                elif feature.source == 'closed':
                    columns.append(((indices >= 0) & (closes[indices.clamp(min = 0)] == state['decision'])).to(self.dtype))
                    continue
                else:
                    raise ValueError('Unsupported feature source: ' + str(feature.source))
                columns.append(vector[indices.clamp(min = 0)].masked_fill(indices < 0, float('nan')))
            outputs.append(torch.stack([column.to(dtype=self.dtype) for column in columns], dim = -1) if columns else
                           torch.empty((len(self.timestamps),0),dtype=self.dtype,device=self.prices.device))
        return torch.stack(outputs)

    def clear(self):
        for state in self.states.values():
            state['cache'].clear()
            for cache in state.get('nna_analysis_caches', {}).values():
                cache.clear()
        self.states.clear()
        self.models.clear()


def build_analysis(raw_by_symbol, precisions, features, **kwargs):
    context = prepare_market(raw_by_symbol, precisions, features, **kwargs)
    try:
        values = context.build_features({symbol: features for symbol in context.symbols})
        return PreparedAnalysis(context.symbols, context.timestamps, context.prices, values)
    finally:
        context.clear()


_AGGREGATE = r"""
extern "C" __global__ void aggregate(const real *raw, const long long *sources,
    const long long *bounds, real *out, int width, int groups, int kind,
    int quantity_digits, int quote_digits, int empty_source, int dummy_source) {
    int group=blockIdx.x*blockDim.x+threadIdx.x;
    if(group>=groups) return;
    const long long *b=bounds+group*4;
    real *row=out+group*width;
    for(int c=0;c<width;c++) row[c]=NA;
    row[0]=(real)b[2]; row[1]=(real)b[3];
    bool initialized=false;
    for(long long index=b[0];index<b[1];index++) {
        if(sources[index]==empty_source || sources[index]==dummy_source) continue;
        const real *value=raw+index*width;
        if(!initialized) {
            for(int c=2;c<width;c++) row[c]=value[c];
            initialized=true;
        } else if(kind==0) {
            if(isnan(row[2]) || row[2]==0) row[2]=value[2];
            if(isnan(row[3]) || value[3]>row[3]) row[3]=value[3];
            if(isnan(row[4]) || value[4]<row[4]) row[4]=value[4];
            if(value[5]!=0 && !isnan(value[5])) row[5]=value[5];
            row[6]=(isnan(row[6])?0:row[6])+value[6];
            for(int c=7;c<11;c++) row[c]=rounded((isnan(row[c])?0:row[c])+value[c],c<9?quantity_digits:quote_digits);
        } else if(kind==2) {
            for(int c=2;c<8;c++) {
                real sum=(isnan(row[c])?0:row[c])+value[c];
                row[c]=(c==4 || c==5)?sum:rounded(sum,c<4?quantity_digits:quote_digits);
            }
        } else {
            for(int c=2;c<width;c++) row[c]=value[c];
        }
    }
}
"""


def _aggregate_cuda(raw, sources, bounds, name, precisions, *, arithmetic_dtype=None):
    from common import constants
    from .analysis import _HEADER
    from .runtime import compile_kernel
    precision = 64 if raw.dtype == torch.float64 else 32
    source = 'typedef ' + ('double' if precision == 64 else 'float') + ' real;\n' + _HEADER + _AGGREGATE
    kernel = compile_kernel(source, 'aggregate', device = raw.device)
    groups = bounds.shape[0]
    output = torch.empty((groups, raw.shape[1]), dtype = raw.dtype, device = raw.device)
    kernel(grid = (groups + 127) // 128, block = 128,
           args = (raw, sources, bounds, output, ctypes.c_int(raw.shape[1]), ctypes.c_int(groups),
                   ctypes.c_int(('kline', 'depth', 'aggTrade', 'metric').index(name)),
                   ctypes.c_int(precisions['quantity']), ctypes.c_int(precisions['quote']),
                   ctypes.c_int(constants.FORMATTEDDATATYPE_EMPTY), ctypes.c_int(constants.FORMATTEDDATATYPE_DUMMY)))
    if name=='kline' and arithmetic_dtype is not None and raw.dtype!=arithmetic_dtype:
        ordinary = _aggregate_cuda(raw.to(dtype=arithmetic_dtype),sources,bounds,name,precisions)
        carrier = ordinary.to(dtype=torch.float64)
        carrier[:,2:6] = output[:,2:6]
        return carrier
    return output
