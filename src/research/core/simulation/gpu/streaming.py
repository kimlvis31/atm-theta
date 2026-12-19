"""Research-only bounded, causal indicator continuation between raw chunks.

The established single-run and optimization pipelines deliberately do not use
this module. Unsupported configurations must select that pipeline before raw
history is split; a stream never silently substitutes another indicator.
"""
import ctypes
from pathlib import Path
import re

import torch

from .analysis import AnalysisCache, _HEADER, _PACKAGES, _REQUIRED, _TABLE_COLUMNS
from .pipeline import PreparedAnalysis, _aggregate_cuda
from .runtime import compile_kernel


_STATE = {
    'STS': ('fast slow signal msPrevious msAbsolute plusSum minusSum rangeSum adx '
            'dmiPrevious dmiAbsolute mfiPrevious mfiAbsolute woi woiAbsolute woiBase '
            'fastReady slowReady woiReady').split(),
    'MST': 'oi ls priceMA oiMA lsMA buyMA sellMA priceAbs oiAbs lsAbs takerAbs ready'.split(),
    'NES': 'average absolute ready'.split(),
    'WOI': 'average absolute ready'.split(),
    'MFI': 'previous absolute'.split(),
    'DMIxADX': 'plusSum minusSum rangeSum adx previous absolute'.split(),
    'MMACD': ['signal', 'previous', 'absolute'] + [f'values[{j}]' for j in range(10)] + [f'ready[{j}]' for j in range(10)],
    'PSAR': 'direction af ep psar mode dcc'.split(),
    'SWING': 'maximum minimum maxTime minTime lastTime lastPrice lastType ready lastHigh'.split(),
    'TPD': 'increase decrease value absolute'.split(),
}
_MA = {'SMA', 'EMA', 'WMA', 'VOL', 'BOL'}


def _parameter_key(parameters):
    def freeze(value):
        if isinstance(value, dict):
            return tuple(sorted((key, freeze(item)) for key, item in value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(freeze(item) for item in value)
        return value
    return freeze(dict(parameters))


def supports_streaming(features_by_symbol, *, models = None, analysis_parameters = None, precision = 64):
    """Return eligibility while retaining the established CUDA support checks."""
    ordinary = all(feature.source in (*_TABLE_COLUMNS, 'timestamp', 'closed', 'indicator') and
        (feature.source != 'closed' or feature.closed) and
        (feature.source != 'indicator' or feature.analysis in _STATE or feature.analysis in _MA or
         feature.analysis in ('IVP', 'NNA'))
        for features in features_by_symbol.values() for feature in features)
    if not ordinary or (precision != 64 and any(feature.source == 'indicator' and feature.analysis == 'IVP'
            for features in features_by_symbol.values() for feature in features)):
        return False
    nna = any(feature.source == 'indicator' and feature.analysis == 'NNA'
              for features in features_by_symbol.values() for feature in features)
    if nna:
        from .streaming_nna import supports_nna_streaming
        return supports_nna_streaming(features_by_symbol, models=models,
            analysis_parameters=analysis_parameters, precision=precision)
    return True


def _replace_anchor(source, anchor, replacement, analysis):
    found = source.count(anchor)
    if found != 1:
        raise RuntimeError('Streaming CUDA source anchor mismatch for %s: %r occurs %d times (expected 1)' %
                           (analysis, anchor, found))
    return source.replace(anchor, replacement, 1)


def _continuation_source(analysis):
    """Adapt the canonical CUDA arithmetic, retaining its exact operation order.

    Buffer indices stay local; only warmup comparisons use the global bar index.
    Previous output lookbacks (ADX/MST/TPD) are restored beside input lookbacks.
    This avoids copying arithmetic into a second implementation.
    """
    root = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis'
    source = (root / _PACKAGES[analysis][0] / 'analysis.cu').read_text(encoding = 'utf-8')
    header = _HEADER.replace('int i,int samples)', 'int i,int samples,int offset=0)')
    header = header.replace('real previous,bool *ready)', 'real previous,bool *ready,int offset=0)')
    header = header.replace('if(i<samples)', 'if(i+offset<samples)').replace('if(i<samples-1)', 'if(i+offset<samples-1)')
    # directional only needs its local previous row, retained even after warmup.
    if analysis in _MA:
        start = header.index('__device__ void moving_average(')
        end = header.index('__device__ real typical_price', start)
        moving = header[start:end]
        moving = moving.replace('real width)', 'real width, real *state, int start, int offset)')
        moving = _replace_anchor(moving, 'for (int i=0;i<N;++i)', 'for (int i=start;i<N;++i)', analysis)
        moving = moving.replace('i>=samples-1', 'i+offset>=samples-1')
        names = 'average simple weighted lower upper ready'.split()
        load = '\nif(start+offset) {' + ''.join(f'{name}=state[{j}];' for j, name in enumerate(names)) + '}\n'
        moving = _replace_anchor(moving, '    for (int i=start', load + '    for (int i=start', analysis)
        position = moving.rfind('}')
        moving = moving[:position] + ''.join(f'state[{j}]={name};' for j, name in enumerate(names)) + moving[position:]
        header = header[:start] + moving + header[end:]
        source = _replace_anchor(source, 'INPUTS)', 'INPUTS, real *state, int start, int offset)', analysis)
        # Every call is a complete single-line statement in the canonical files.
        source = re.sub(r'(moving_average\([^;]+)(\);)',
            lambda match: match[1] + ',state' + ('+field*6' if analysis == 'VOL' else '') + ',start,offset' + match[2], source)
        return (header + source).replace('real *state', 'double *state')
    source = _replace_anchor(source, 'INPUTS)', 'INPUTS, real *state, int stream_start, int offset)', analysis)
    source = _replace_anchor(source, 'for(int i=0;i<N;++i)', 'for(int i=stream_start;i<N;++i)', analysis)
    # Conditions refer to the lifetime of the stream, not the retained window.
    source = re.sub(r'\bi\s*(>=|<=|==|>|<)\s*', r'(i+offset)\1', source)
    source = source.replace('for(int i=stream_start;(i+offset)<N;++i)', 'for(int i=stream_start;i<N;++i)')
    source = source.replace('money_flow(k,KS,i,samples)', 'money_flow(k,KS,i,samples,offset)')
    source = source.replace('money_flow(k,KS,i,nm)', 'money_flow(k,KS,i,nm,offset)')
    source = re.sub(r'close_ema\(([^;\n]+?),(&[A-Za-z][A-Za-z0-9_]*(?:\[j\])?)\)', r'close_ema(\1,\2,offset)', source)
    names = _STATE[analysis]
    load = '\nif(stream_start+offset) {' + ''.join(f'{name}=state[{j}];' for j, name in enumerate(names)) + '}\n'
    source = _replace_anchor(source, '    for(int i=stream_start', load + '    for(int i=stream_start', analysis)
    position = source.rfind('}')
    source = source[:position] + ''.join(f'state[{j}]={name};' for j, name in enumerate(names)) + source[position:]
    # MMACD declares ten slots but initializes only the active moving averages.
    source = source.replace('real values[10];bool ready[10];', 'real values[10]={};bool ready[10]={};')
    return (header + source).replace('real *state', 'double *state')


class IndicatorContinuation:
    """GPU recurrence state and finite raw/output lookbacks for one indicator."""
    def __init__(self, analysis, parameters, precisions, *, precision, device, max_bytes):
        if analysis not in _STATE and analysis not in _MA:
            raise NotImplementedError('Streaming CUDA analysis is unsupported: ' + str(analysis))
        self.analysis, self.precision, self.device = analysis, precision, torch.device(device)
        self.dtype = torch.float64 if precision == 64 else torch.float32
        validator = object.__new__(AnalysisCache)
        validator.precisions = precisions
        _, packed = validator._parameters(analysis, parameters)
        limits = torch.finfo(self.dtype)
        if any(abs(value) > limits.max or (value != 0 and abs(value) <= limits.tiny * limits.eps / 2) for value in packed):
            raise ValueError('Streaming indicator parameters exceed the selected precision')
        self.parameters = torch.tensor(packed, dtype = self.dtype, device = device)
        values = dict(parameters)
        # All historical scans are bounded by these calculation periods. Keep
        # one additional predecessor for directional and money-flow inputs.
        if analysis == 'STS':
            self.lookback = max(values[name] for name in ('MMACDFast', 'MMACDSlow', 'DMIxADXNSamples', 'MFINSamples', 'WOINSamples')) + 1
        elif analysis == 'MMACD':
            self.lookback = max(values['activatedMAs']) + 1
        elif analysis == 'TPD':
            self.lookback = max(values['viewLength'], values['nSamples'], values['nSamplesMA']) + 1
        else:
            self.lookback = values.get('nSamples', 2) + 1
        self.names = _PACKAGES[analysis][1]
        self.required = _REQUIRED.get(analysis, ('kline',))
        size = self.lookback * (sum(_TABLE_COLUMNS[name] for name in self.required) + len(self.names)) * (precision // 8)
        if size * 3 > max_bytes:
            raise MemoryError('Streaming indicator lookback exceeds the memory budget')
        source = 'typedef ' + ('double' if precision == 64 else 'float') + ' real;\n' + _continuation_source(analysis)
        self.kernel = compile_kernel(source, 'generate_analysis', device = device)
        # Float64 also stores PSAR's integer counters exactly in float32 mode.
        self.state = torch.empty(24 if analysis == 'VOL' else 6 if analysis in _MA else len(_STATE[analysis]), dtype = torch.float64, device = device)
        self.processed, self.tail, self.output_tail = 0, {}, None
        self.max_bytes = max_bytes

    def advance(self, tables, *, commit = True):
        count = next(iter(tables.values())).shape[0]
        if count < 1:
            raise ValueError('Indicator continuation requires at least one row')
        retained = 0 if self.output_tail is None else self.output_tail.shape[1]
        total = retained + count
        size = total * (sum(_TABLE_COLUMNS[name] for name in self.required) + len(self.names)) * (self.precision // 8)
        if size * 2 > self.max_bytes or total * max(len(self.names), 14) > 2147483647 or self.processed + count > 2147483647:
            raise MemoryError('Streaming indicator chunk exceeds its memory budget or CUDA index limit')
        inputs = {name: torch.cat((self.tail[name], tables[name]), dim = 0) if retained else tables[name].contiguous()
                  for name in self.required}
        output = torch.empty((len(self.names), total), dtype = self.dtype, device = self.device)
        if retained:
            output[:, :retained] = self.output_tail
        state = self.state if commit else self.state.clone()
        empty = output.new_empty(0)
        arguments = tuple(inputs.get(name, empty) for name in ('kline', 'depth', 'aggTrade', 'metric'))
        strides = tuple(ctypes.c_int(inputs[name].shape[1] if name in inputs else 0) for name in ('kline', 'depth', 'aggTrade', 'metric'))
        self.kernel(grid = 1, block = 32, args = (*arguments, output, ctypes.c_int(total), *strides,
            self.parameters, state, ctypes.c_int(retained), ctypes.c_int(self.processed - retained)))
        if commit:
            keep = min(self.lookback, total)
            self.tail = {name: value[-keep:].clone() for name, value in inputs.items()}
            self.output_tail = output[:, -keep:].clone()
            self.processed += count
        return {name: output[index, retained:] for index, name in enumerate(self.names)}


class StreamingAnalysis:
    """Prepare nonoverlapping chronological Research chunks on CUDA only.

    Closed and forming higher-interval recurrences are independent because the
    existing closed path excludes an initial partial bar, while prefix analysis
    includes it. A forming preview never commits the recurrence twice.
    """
    def __init__(self, precisions, features_by_symbol, *, precision = 64, device = 'cuda',
                 max_bytes = 512 * 1024 * 1024, include_depth = False,
                 models = None, analysis_parameters = None):
        if precision not in (32, 64) or max_bytes <= 0:
            raise ValueError('Invalid streaming precision or memory budget')
        if not supports_streaming(features_by_symbol, models=models, analysis_parameters=analysis_parameters, precision=precision):
            raise NotImplementedError('Configuration requires the existing single-run CUDA pipeline')
        if not features_by_symbol:
            raise ValueError('Streaming analysis requires at least one symbol')
        if torch.device(device).type != 'cuda':
            raise ValueError('Streaming analysis requires CUDA; CPU fallback is disabled')
        for symbol in features_by_symbol:
            if any(type(precisions[symbol].get(key)) is not int or not 0 <= precisions[symbol][key] <= 12
                   for key in ('price', 'quantity', 'quote')):
                raise ValueError('Streaming precisions require price, quantity and quote integers from 0 to 12')
        self.precisions, self.features = precisions, features_by_symbol
        self.symbols = tuple(features_by_symbol)
        self.precision, self.device, self.max_bytes = precision, device, max_bytes
        self.dtype = torch.float64 if precision == 64 else torch.float32
        self.include_depth = include_depth
        self.states, self.last_timestamp, self.first_timestamp = {}, None, None
        self.depth = None
        self.nna = None
        if any(feature.source == 'indicator' and feature.analysis == 'NNA'
               for features in features_by_symbol.values() for feature in features):
            from .streaming_nna import StreamingNNA
            self.nna = StreamingNNA(precisions, features_by_symbol, models=models,
                analysis_parameters=analysis_parameters, precision=precision, device=device, max_bytes=max_bytes)

    def _engine(self, state, interval, closed, feature):
        key = (interval, closed, feature.analysis, _parameter_key(feature.parameters))
        if key not in state['engines']:
            if feature.analysis == 'IVP':
                from .ivp import StreamingIVP
                state['engines'][key] = StreamingIVP(dict(feature.parameters), state['precisions'],
                    precision=self.precision, device=self.device,
                    max_bytes=self.max_bytes // max(1, len(self.symbols)))
            else:
                state['engines'][key] = IndicatorContinuation(feature.analysis, dict(feature.parameters),
                    state['precisions'], precision = self.precision, device = self.device,
                    max_bytes = self.max_bytes // max(1, len(self.symbols)))
        return state['engines'][key]

    def prepare(self, raw_by_symbol):
        from common import auxiliaries, constants
        tick = auxiliaries.getNextIntervalTickTimestamp
        step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
        if tuple(raw_by_symbol) != self.symbols:
            raise ValueError('Streaming symbols or their order changed')
        timestamps = tuple(sorted(raw_by_symbol[self.symbols[0]]['kline']))
        if not timestamps:
            raise ValueError('Streaming raw chunk is empty')
        if (self.last_timestamp is not None and timestamps[0] != self.last_timestamp + step) or any(
                right - left != step for left, right in zip(timestamps, timestamps[1:])):
            raise ValueError('Streaming raw chunks must be contiguous and nonoverlapping')
        if any(type(value) is not int or value < 0 or tick(intervalID = constants.KLINTERVAL, timestamp = value, nTicks = 0) != value for value in timestamps):
            raise ValueError('Streaming timestamps must be canonical raw interval openings')
        if self.first_timestamp is None:
            self.first_timestamp = timestamps[0]
        scores = self.nna.prepare(raw_by_symbol) if self.nna is not None else {}
        prices, features, depths = [], [], []
        for symbol in self.symbols:
            raw, specs = raw_by_symbol[symbol], self.features[symbol]
            required = {'kline'} | ({'depth'} if self.include_depth else set())
            for feature in specs:
                required.update(_REQUIRED.get(feature.analysis, ('kline',)) if feature.source == 'indicator' else
                                (feature.source,) if feature.source in _TABLE_COLUMNS else ())
            if any(name not in raw or tuple(sorted(raw[name])) != timestamps for name in required):
                raise ValueError('Streaming market tables must have identical aligned timestamps')
            if any(raw['kline'][stamp][1] != stamp + step - 1 or not raw['kline'][stamp][constants.KLINDEX_CLOSED] for stamp in timestamps):
                raise ValueError('Streaming decisions require completed canonical raw bars')
            estimate = len(timestamps) * (sum(_TABLE_COLUMNS[name] for name in required) * 3 + len(specs) + 4) * (self.precision // 8)
            if estimate > self.max_bytes:
                raise MemoryError('Streaming raw chunk exceeds the configured memory budget')
            tables = {name: torch.tensor([[float('nan') if value is None else value for value in raw[name][stamp][:_TABLE_COLUMNS[name]]]
                for stamp in timestamps], dtype = self.dtype, device = self.device) for name in required}
            if any(bool(torch.isinf(value).any()) for value in tables.values()):
                raise ValueError('Infinite streaming market values are unsupported')
            sources = {name: torch.tensor([raw[name][stamp][_TABLE_COLUMNS[name] + 1] for stamp in timestamps],
                dtype = torch.int64, device = self.device) for name in required}
            state = self.states.setdefault(symbol, {'engines': {}, 'intervals': {}, 'precisions': self.precisions[symbol]})
            columns = [None] * len(specs)
            ordinary_specs = [(index, feature) for index, feature in enumerate(specs)
                              if not (feature.source == 'indicator' and feature.analysis == 'NNA')]
            for index, feature in enumerate(specs):
                if feature.source != 'indicator' or feature.analysis != 'NNA':
                    continue
                params = dict(feature.parameters)
                key = (params['nnCode'], params.get('alpha', .5), params.get('beta', 2))
                vector = scores[symbol][key]
                if feature.closed and feature.interval != constants.KLINTERVAL:
                    held = state.setdefault('nna_closed', {})
                    previous = held.get((feature.interval, key))
                    aligned = torch.full_like(vector, float('nan'))
                    begin = 0
                    for row, timestamp in enumerate(timestamps):
                        opening = tick(intervalID=feature.interval, timestamp=timestamp, nTicks=0)
                        ending = tick(intervalID=feature.interval, timestamp=timestamp, nTicks=1)
                        if timestamp + step == ending and opening >= self.first_timestamp:
                            if previous is not None:
                                aligned[begin:row] = previous
                            previous, begin = vector[row], row
                    if previous is not None:
                        aligned[begin:] = previous
                        held[(feature.interval, key)] = previous.clone()
                    vector = aligned
                columns[index] = vector
            for interval in {feature.interval for _, feature in ordinary_specs}:
                selected = [(index, feature) for index, feature in ordinary_specs if feature.interval == interval]
                if interval == constants.KLINTERVAL:
                    computed = {}
                    for index, feature in selected:
                        if feature.source == 'timestamp':
                            columns[index] = torch.tensor([stamp - self.first_timestamp for stamp in timestamps], dtype = self.dtype, device = self.device)
                        elif feature.source == 'closed':
                            columns[index] = tables['kline'].new_ones(len(timestamps))
                        elif feature.source == 'indicator':
                            engine = self._engine(state, interval, True, feature)
                            if id(engine) not in computed:
                                computed[id(engine)] = engine.advance(tables)
                            columns[index] = computed[id(engine)][feature.field]
                        else:
                            columns[index] = tables[feature.source][:, feature.field]
                else:
                    self._higher(state, interval, selected, timestamps, tables, sources, raw, columns)
            prices.append(tables['kline'][:, 2:6])
            features.append(torch.stack(columns, dim = -1) if columns else tables['kline'].new_empty((len(timestamps), 0)))
            if self.include_depth:
                depths.append(torch.cat((tables['depth'][:, 2:14], sources['depth'][:, None].to(self.dtype)), dim = 1))
        self.last_timestamp = timestamps[-1]
        self.depth = torch.stack(depths) if depths else None
        result = PreparedAnalysis(self.symbols, timestamps, torch.stack(prices), torch.stack(features))
        result.depth = self.depth
        return result

    def _higher(self, state, interval, selected, timestamps, tables, sources, raw, columns):
        from common import auxiliaries, constants
        tick = auxiliaries.getNextIntervalTickTimestamp
        step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
        history = state['intervals'].setdefault(interval, {'carry': None, 'last': {}})
        groups, opening, index = [], tick(intervalID = interval, timestamp = timestamps[0], nTicks = 0), 0
        while index < len(timestamps):
            ending = tick(intervalID = interval, timestamp = opening, nTicks = 1)
            stop = min(len(timestamps), (ending - timestamps[0]) // step)
            groups.append((index, stop, opening, ending))
            index, opening = stop, ending
        carry = history['carry']
        prefix = 1 if carry is not None else 0
        inputs = {name: torch.cat((carry[name], value), dim = 0) if prefix else value for name, value in tables.items()}
        source_inputs = {name: torch.cat((history['sources'][name], value)) if prefix else value for name, value in sources.items()}
        bounds = torch.tensor([[start + (prefix if number else 0), stop + prefix, opening, ending - 1]
            for number, (start, stop, opening, ending) in enumerate(groups)], dtype = torch.int64, device = self.device)
        aggregates = {name: _aggregate_cuda(value, source_inputs[name], bounds, name, state['precisions']) for name, value in inputs.items()}
        complete = [number for number, (_, stop, _, ending) in enumerate(groups) if timestamps[stop - 1] + step == ending]
        closed_numbers = [number for number in complete if groups[number][2] >= self.first_timestamp]
        computed = {}
        previous_values = dict(history['last'])
        for column, feature in selected:
            if feature.source == 'timestamp':
                columns[column] = tables['kline'].new_tensor([stamp - self.first_timestamp for stamp in timestamps])
                continue
            vector = tables['kline'].new_full((len(timestamps),), float('nan'))
            if feature.closed:
                if feature.source == 'closed':
                    vector.zero_()
                    for number in closed_numbers:
                        vector[groups[number][1] - 1] = 1
                else:
                    if feature.source == 'indicator':
                        engine = self._engine(state, interval, True, feature)
                        if id(engine) not in computed and closed_numbers:
                            computed[id(engine)] = engine.advance({name: value[closed_numbers].contiguous() for name, value in aggregates.items()})
                        values = computed.get(id(engine), {}).get(feature.field)
                    else:
                        values = aggregates[feature.source][closed_numbers, feature.field]
                    last_key = (feature.source, feature.analysis, feature.field, _parameter_key(feature.parameters))
                    previous = previous_values.get(last_key)
                    start = 0
                    for position, number in enumerate(closed_numbers):
                        stop = groups[number][1] - 1
                        if previous is not None:
                            vector[start:stop] = previous
                        previous = values[position]
                        start = stop
                    if previous is not None:
                        vector[start:] = previous
                        history['last'][last_key] = previous.clone()
                columns[column] = vector
            else:
                # Prefix previews share a committed recurrence; the current
                # candle is committed once, at its actual closing decision.
                preview_key = (feature.source, feature.analysis, _parameter_key(feature.parameters))
                if preview_key not in computed:
                    per_field = {}
                    engine = self._engine(state, interval, False, feature) if feature.source == 'indicator' else None
                    for number, (start, stop, opening, ending) in enumerate(groups):
                        for index in range(start, stop):
                            one_bound = bounds[number:number + 1].clone()
                            one_bound[0, 1] = index + prefix + 1
                            current = {name: _aggregate_cuda(value, source_inputs[name], one_bound, name, state['precisions']) for name, value in inputs.items()}
                            values = engine.advance(current, commit = timestamps[index] + step == ending) if engine else {
                                field: current[feature.source][:, field] for field in range(current[feature.source].shape[1])}
                            for field, value in values.items():
                                per_field.setdefault(field, []).append(value[0])
                    computed[preview_key] = {field: torch.stack(values) for field, values in per_field.items()}
                columns[column] = computed[preview_key][feature.field]
        if groups[-1][1] - 1 == len(timestamps) - 1 and len(groups) - 1 not in complete:
            history['carry'] = {name: value[-1:].clone() for name, value in aggregates.items()}
            history['sources'] = {}
            start = groups[-1][0]
            for name in tables:
                valid = any(raw[name][stamp][_TABLE_COLUMNS[name] + 1] not in
                    (constants.FORMATTEDDATATYPE_EMPTY, constants.FORMATTEDDATATYPE_DUMMY) for stamp in timestamps[start:])
                if len(groups) == 1 and prefix:
                    valid = valid or history.get('valid', {}).get(name, False)
                history.setdefault('valid', {})[name] = valid
                history['sources'][name] = sources[name].new_tensor([0 if valid else constants.FORMATTEDDATATYPE_EMPTY])
        else:
            history['carry'] = None

    def clear(self):
        if self.nna is not None:
            self.nna.clear()
        self.states.clear()
        self.depth = None
