"""Research-only bounded, causal indicator continuation between raw chunks.

The established single-run and optimization pipelines deliberately do not use
this module. Unsupported configurations must select that pipeline before raw
history is split; a stream never silently substitutes another indicator.
"""
import ctypes
import re
import threading

import torch

from .analysis import AnalysisCache, _HEADER, _PACKAGES, _REQUIRED, _TABLE_COLUMNS, select_indicator_field
from .pipeline import PreparedAnalysis, _aggregate_cuda, _price_dtype
from .plugins import get_plugin, plugins
from .precision import effective_analysis_precision
from .runtime import compile_kernel


_STATE = {code: module.STATE for code, module in plugins().items() if module.STATE}
_MA = {code for code, module in plugins().items() if module.MOVING_AVERAGE}


def _parameter_key(parameters):
    def freeze(value):
        if isinstance(value, dict):
            return tuple(sorted((key, freeze(item)) for key, item in value.items()))
        if isinstance(value, (list, tuple)):
            return (type(value).__name__, tuple(freeze(item) for item in value))
        return (type(value).__name__, value)
    return freeze(dict(parameters))


def supports_streaming(features_by_symbol, *, models = None, analysis_parameters = None, precision = 64):
    """Return eligibility while retaining the established CUDA support checks."""
    ordinary = all(feature.source in (*_TABLE_COLUMNS, 'timestamp', 'closed', 'indicator') and
        (feature.source != 'closed' or feature.closed) and
        (feature.source != 'indicator' or feature.analysis in _STATE or feature.analysis in _MA or
         callable(getattr(plugins().get(feature.analysis), 'build_continuation_source', None)) or
         feature.analysis in ('IVP', 'NNA'))
        for features in features_by_symbol.values() for feature in features)
    if not ordinary:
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
    plugin = get_plugin(analysis)
    builder = getattr(plugin, 'build_continuation_source', None)
    if builder is not None:
        return builder()
    source = (plugin.PATH / 'analysis.cu').read_text(encoding = 'utf-8')
    from .tick_inputs import indicator_header
    header = indicator_header(analysis).replace('int i,int samples)', 'int i,int samples,int offset=0)')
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
    if analysis in ('MFI', 'STS'):
        source = source.replace('money_flow_ticks(k,KS,i,samples,(int)p[2])', 'money_flow_ticks(k,KS,i,samples,(int)p[2],offset)')
        source = source.replace('money_flow_ticks(k,KS,i,nm,(int)p[12])', 'money_flow_ticks(k,KS,i,nm,(int)p[12],offset)')
    if analysis == 'STS':
        source = re.sub(r'close_ema_ticks\(([^;\n]+?),(&[A-Za-z][A-Za-z0-9_]*)\)', r'close_ema_ticks(\1,\2,offset)', source)
    source = re.sub(r'close_ema\(([^;\n]+?),(&[A-Za-z][A-Za-z0-9_]*(?:\[j\])?)\)', r'close_ema(\1,\2,offset)', source)
    names = _STATE[analysis]
    load = '\nif(stream_start+offset) {' + ''.join(f'{name}=state[{j}];' for j, name in enumerate(names)) + '}\n'
    source = _replace_anchor(source, '    for(int i=stream_start', load + '    for(int i=stream_start', analysis)
    position = source.rfind('}')
    source = source[:position] + ''.join(f'state[{j}]={name};' for j, name in enumerate(names)) + source[position:]
    # Module-owned adaptations preserve canonical local initialization.
    for anchor, replacement in plugin.SOURCE_REPLACEMENTS:
        source = _replace_anchor(source, anchor, replacement, analysis)
    return (header + source).replace('real *state', 'double *state')


class IndicatorContinuation:
    """GPU recurrence state and finite raw/output lookbacks for one indicator."""
    def __init__(self, analysis, parameters, precisions, *, precision, device, max_bytes, first_batch_bars=0,
                 defer_serial_compile=False, defer_batch_compile=False):
        precision = effective_analysis_precision(precision)
        if analysis not in _STATE and analysis not in _MA and not callable(getattr(plugins().get(analysis), 'build_continuation_source', None)):
            raise NotImplementedError('Streaming CUDA analysis is unsupported: ' + str(analysis))
        self.analysis, self.precision, self.device = analysis, precision, torch.device(device)
        self.dtype = torch.float64 if precision == 64 else torch.float32
        validator = object.__new__(AnalysisCache)
        validator.precisions = precisions
        _, packed = validator._parameters(analysis, parameters)
        self.packed_parameters = packed
        self.price_digits = precisions['price']
        limits = torch.finfo(self.dtype)
        if any(abs(value) > limits.max or (value != 0 and abs(value) <= limits.tiny * limits.eps / 2) for value in packed):
            raise ValueError('Streaming indicator parameters exceed the selected precision')
        from .streaming_work import stage_values
        self.parameters = stage_values(packed, dtype=self.dtype, device=device)
        values = dict(parameters)
        # All historical scans are bounded by these calculation periods. Keep
        # one additional predecessor for directional and money-flow inputs.
        plugin = get_plugin(analysis)
        self.lookback = plugin.lookback(values)
        self.names = _PACKAGES[analysis][1]
        self.required = _REQUIRED.get(analysis, ('kline',))
        item_bytes = 8 if precision==64 else 4
        from .tick_inputs import TICK_CODES
        input_bytes = sum(_TABLE_COLUMNS[name] * (8 if name == 'kline' and analysis in TICK_CODES else item_bytes) for name in self.required)
        size = self.lookback * (input_bytes + len(self.names) * item_bytes)
        if size * 3 > max_bytes:
            raise MemoryError('Streaming indicator lookback exceeds the memory budget')
        def build_source():
            source = 'typedef ' + ('double' if precision == 64 else 'float') + ' real;\n' + _continuation_source(analysis)
            if precision==16:
                from .analysis_fp16 import apply_fp16_source
                from .precision import require_precision
                require_precision('simulation', precision, device=device)
                source = apply_fp16_source(source,analysis,kind='continuation')
            return source
        from .indicator_batch import BATCH_CODES
        if analysis in BATCH_CODES and defer_batch_compile:
            from .parallel_analysis import ParallelIndicatorKernel
            parallel = ParallelIndicatorKernel(analysis, precision, device, None, packed)
            parallel.serial_source = build_source
            self.kernel = parallel
        else:
            source = build_source()
            if plugin.PARALLEL:
                from .parallel_analysis import ParallelIndicatorKernel
                parallel = ParallelIndicatorKernel(analysis,precision,device,None,packed)
                first_bytes = first_batch_bars*(input_bytes+len(self.names)*item_bytes)
                first_fits = (first_bytes*2+parallel.workspace_bytes(first_batch_bars,first_batch_bars) <= max_bytes and
                              first_batch_bars*max(len(self.names),14) <= 2147483647 and first_batch_bars <= 2147483647)
                if parallel.parallel_available and first_batch_bars >= parallel.minimum_bars and first_fits:
                    if defer_serial_compile:
                        parallel.serial_source = source
                    else:
                        parallel.prepare_required_pair(source)
                else:
                    parallel.serial = compile_kernel(source,'generate_analysis',device=device)
                self.kernel = parallel
            else:
                self.kernel = compile_kernel(source,'generate_analysis',device=device)
        # Float64 also stores PSAR's integer counters exactly in float32 mode.
        self.state = torch.empty(plugin.STATE_SIZE, dtype = torch.float64, device = device)
        self.processed, self.tail, self.output_tail = 0, {}, None
        self.max_bytes = max_bytes

    def input_tables(self, tables):
        from .tick_inputs import TICK_CODES, tick_tables
        tables = tick_tables(self.analysis, tables, self.price_digits, self.packed_parameters)
        return {name: tables[name].to(dtype=torch.float64 if name == 'kline' and self.analysis in TICK_CODES else self.dtype).contiguous()
                for name in self.required}

    def preview(self, tables):
        plugin = get_plugin(self.analysis)
        if callable(getattr(plugin, 'build_continuation_source', None)) and not callable(getattr(plugin, 'build_preview_source', None)):
            pieces = {}
            for index in range(next(iter(tables.values())).shape[0]):
                values = self.advance({name: value[index:index+1] for name, value in tables.items()}, commit=False)
                for name, value in values.items():
                    pieces.setdefault(name, []).append(value)
            return {name: torch.cat(values) for name, values in pieces.items()}
        from .streaming_preview import preview
        return preview(self, tables)

    def advance(self, tables, *, commit = True):
        count = next(iter(tables.values())).shape[0]
        if count < 1:
            raise ValueError('Indicator continuation requires at least one row')
        retained = 0 if self.output_tail is None else self.output_tail.shape[1]
        total = retained + count
        current = self.input_tables(tables)
        size = total * (sum(value.shape[1] * value.element_size() for value in current.values()) + len(self.names) * self.dtype.itemsize)
        workspace = self.kernel.workspace_bytes(total, count) if hasattr(self.kernel, 'workspace_bytes') else 0
        if size * 2 + workspace > self.max_bytes or total * max(len(self.names), 14) > 2147483647 or self.processed + count > 2147483647:
            raise MemoryError('Streaming indicator chunk exceeds its memory budget or CUDA index limit')
        inputs = {name: torch.cat((self.tail[name], current[name]), dim=0) if retained else current[name]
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
        if self.precision==16:
            from .analysis_fp16 import validate_fp16_result
            validate_fp16_result(output[:,retained:],self.analysis)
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
    defer_serial_compile = False

    def __init__(self, precisions, features_by_symbol, *, precision = 64, device = 'cuda',
                 max_bytes = None, include_depth = False,
                 models = None, analysis_parameters = None, engine_precision = None, workload = None):
        from .market_memory import resolve_memory_budget
        max_bytes = resolve_memory_budget(max_bytes,device)
        if precision not in (16, 32, 64) or max_bytes <= 0:
            raise ValueError('Invalid streaming precision or memory budget')
        precision = effective_analysis_precision(precision)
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
        self.workload = dict(workload or {})
        self.engine_precision = engine_precision
        self.price_dtype = _price_dtype(precision,engine_precision)
        self.include_depth = include_depth
        self.states, self.last_timestamp, self.first_timestamp = {}, None, None
        self._prepare_lock = threading.Lock()
        self.depth = None
        self.nna = None
        if any(feature.source == 'indicator' and feature.analysis == 'NNA'
               for features in features_by_symbol.values() for feature in features):
            from .streaming_nna import StreamingNNA
            self.nna = StreamingNNA(precisions, features_by_symbol, models=models,
                analysis_parameters=analysis_parameters, precision=precision, device=device, max_bytes=max_bytes,
                engine_precision=engine_precision, workload=self.workload)
            # One ordinary producer owns both strategy and indirect NNA inputs.
            # Preserve model binding indices and append only the extra consumers.
            from .strategy_registry import FeatureSpec
            merged, self._ordinary_bindings = {}, {}
            for symbol, dependencies in self.nna.dependencies.items():
                selected, bindings = list(dependencies), {}
                for index, feature in enumerate(features_by_symbol[symbol]):
                    if feature.source == 'indicator' and feature.analysis == 'NNA':
                        continue
                    bindings[index] = len(selected)
                    selected.append(feature)
                merged[symbol], self._ordinary_bindings[symbol] = selected, bindings
            width = max(map(len, merged.values()))
            self.nna.inputs.features = {symbol: tuple(selected) + tuple(
                FeatureSpec('_shared_padding_' + str(index), 0, 'timestamp', 0, closed=False)
                for index in range(len(selected), width)) for symbol, selected in merged.items()}
            self.nna.inputs.include_depth = include_depth

    def _engine(self, state, interval, closed, feature, *, first_batch_bars=0):
        from .indicator_batch import BATCH_CODES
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
                    max_bytes = self.max_bytes // max(1, len(self.symbols)),first_batch_bars=first_batch_bars,
                    defer_serial_compile=self.defer_serial_compile,
                    defer_batch_compile=feature.analysis in BATCH_CODES)
        return state['engines'][key]

    def _pack_market(self, raw, specs, timestamps):
        """Validate and pack Python market rows on the host, without CUDA work."""
        import numpy
        from common import constants
        step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
        required = {'kline'} | ({'depth'} if self.include_depth else set())
        for feature in specs:
            required.update(_REQUIRED.get(feature.analysis, ('kline',)) if feature.source == 'indicator' else
                            (feature.source,) if feature.source in _TABLE_COLUMNS else ())
        from .market_input import DenseMarketTable
        dense = all(isinstance(raw.get(name), DenseMarketTable) for name in required)
        if dense:
            if any(len(raw[name]) != len(timestamps) or
                   (raw[name].timestamps is not timestamps and raw[name].timestamps != timestamps) for name in required):
                raise ValueError('Streaming market tables must have identical aligned timestamps')
            rows = raw['kline'].rows
            expected_close = raw['kline'].timestamp_array + step - 1
            if not numpy.array_equal(rows[:, 1], expected_close) or bool(numpy.any(rows[:, -2] == 0)):
                raise ValueError('Streaming decisions require completed canonical raw bars')
        else:
            # Dictionary callers retain their original validation and row ordering.
            if any(name not in raw or len(raw[name]) != len(timestamps) or
                   any(stamp not in raw[name] for stamp in timestamps) for name in required):
                raise ValueError('Streaming market tables must have identical aligned timestamps')
            if any(raw['kline'][stamp][1] != stamp + step - 1 or
                   not raw['kline'][stamp][constants.KLINDEX_CLOSED] for stamp in timestamps):
                raise ValueError('Streaming decisions require completed canonical raw bars')
        ivp = any(feature.source == 'indicator' and feature.analysis == 'IVP' for feature in specs)
        tick = any(feature.source == 'indicator' and feature.analysis in ('MFI','DMIxADX','STS') for feature in specs)
        estimate = len(timestamps) * (sum(_TABLE_COLUMNS[name] for name in required) * (4 if tick else 3) + len(specs) + 4) * (
            8 if self.precision == 64 or ivp or tick or self.price_dtype==torch.float64 else 4)
        if estimate > self.max_bytes:
            raise MemoryError('Streaming raw chunk exceeds the configured memory budget')
        dtype = numpy.float64 if self.price_dtype==torch.float64 else numpy.float32
        tables, sources = {}, {}
        for name in required:
            width = _TABLE_COLUMNS[name]
            table_dtype = torch.float64 if tick and name=='kline' else self.price_dtype
            if dense:
                rows = raw[name].rows
                metadata = rows[:, width + 1]
                if not numpy.isfinite(metadata).all() or numpy.any(metadata < -(2**63)) or numpy.any(metadata >= 2**63):
                    raise ValueError('Research market source must fit int64')
                # Copy directly into the final pinned staging buffers. The
                # transport arrays follow the engine precision.
                tables[name] = torch.empty((len(timestamps), width), dtype=table_dtype, pin_memory=True)
                array = tables[name].numpy()
                array[:] = rows[:, :width]
                sources[name] = torch.empty(len(timestamps), dtype=torch.int64, pin_memory=True)
                sources[name].numpy()[:] = metadata
            else:
                rows = [raw[name][stamp] for stamp in timestamps]
                array = numpy.asarray([row[:width] for row in rows], dtype=numpy.float64 if table_dtype==torch.float64 else dtype)
                source = numpy.fromiter((row[width + 1] for row in rows), dtype=numpy.int64, count=len(rows))
                tables[name] = torch.from_numpy(array).pin_memory()
                sources[name] = torch.from_numpy(source).pin_memory()
            if numpy.isinf(array).any():
                raise ValueError('Infinite streaming market values are unsupported')
        return tables, sources

    def _transfer_market(self, packed):
        """Enqueue pinned market input copies on the selected symbol stream."""
        tables, sources = packed
        return ({name: value.to(self.device, non_blocking=True) for name, value in tables.items()},
                {name: value.to(self.device, non_blocking=True) for name, value in sources.items()})

    def _device_values(self, values, *, dtype):
        """Stage small index/metadata arrays without a blocking CUDA copy."""
        return torch.as_tensor(values, dtype=dtype).pin_memory().to(self.device, non_blocking=True)

    def _align_nna_column(self, state, feature, key, vector, timestamps):
        from common import auxiliaries, constants
        if not feature.closed or feature.interval == constants.KLINTERVAL:
            return vector
        tick = auxiliaries.getNextIntervalTickTimestamp
        step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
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
        return aligned

    def _prepare_symbol(self, symbol, raw, timestamps, tables, sources, scores):
        """Preserve the eager single-symbol adapter used by prepared searches."""
        from .streaming_work import execute_grouped
        output, = execute_grouped(self,
            [self._prepare_symbol_work(symbol, raw, timestamps, tables, sources, scores)],
            {'engines': {}, 'intervals': self.states})
        return output

    def _prepare_symbol_work(self, symbol, raw, timestamps, tables, sources, scores):
        from common import constants
        specs = self.features[symbol]
        tick_tables = tables
        # Execution prices and every ordinary consumer retain engine rounding.
        tables = {name:value.to(dtype=self.price_dtype) for name,value in tables.items()}
        prices = tables['kline'][:,2:6].to(dtype=self.price_dtype)
        depth = torch.cat((tables['depth'][:,2:14].to(dtype=self.price_dtype),
                           sources['depth'][:,None].to(self.price_dtype)),dim=1) if self.include_depth else None
        ivp = any(feature.source=='indicator' and feature.analysis=='IVP' for feature in specs)
        ivp_tables = {name:value.to(dtype=torch.float64 if ivp and name=='kline' else self.dtype)
                      for name,value in tables.items()}
        # IVP receives the engine-rounded kline in its existing FP64 grid
        # carrier. Ordinary aggregation keeps the selected analysis arithmetic.
        tables = {name:value.to(dtype=self.dtype) for name,value in ivp_tables.items()}
        if any(feature.source=='indicator' and feature.analysis in ('MFI','DMIxADX','STS') for feature in specs):
            carrier = tables['kline'].to(dtype=torch.float64).clone()
            carrier[:,2:6] = tick_tables['kline'][:,2:6]
            tick_tables = dict(tables,kline=carrier)
        else:
            tick_tables = tables
        state = self.states.setdefault(symbol, {'engines': {}, 'intervals': {}, 'precisions': self.precisions[symbol]})
        columns = [None] * len(specs)
        ordinary_specs = [(index, feature) for index, feature in enumerate(specs)
                          if not (feature.source == 'indicator' and feature.analysis == 'NNA')]
        for index, feature in enumerate(specs):
            if feature.source != 'indicator' or feature.analysis != 'NNA':
                continue
            key = self.nna.score_key(feature)
            vector = scores[symbol][key]
            vector.record_stream(torch.cuda.current_stream(self.device))
            columns[index] = self._align_nna_column(state, feature, key, vector, timestamps)
        work = []
        for interval in sorted({feature.interval for _, feature in ordinary_specs}):
            selected = [(index, feature) for index, feature in ordinary_specs if feature.interval == interval]
            if interval != constants.KLINTERVAL:
                normal = [(index,feature) for index,feature in selected
                          if feature.analysis not in ('MFI','DMIxADX','STS') and not
                          (feature.analysis=='IVP' and ivp and self.dtype!=torch.float64)]
                protected = [(index,feature) for index,feature in selected
                             if feature.analysis=='IVP' and ivp and self.dtype!=torch.float64]
                ticks = [(index,feature) for index,feature in selected if feature.analysis in ('MFI','DMIxADX','STS')]
                partitions = ((normal,tables,None),(protected,ivp_tables,(interval,'IVP')),
                              (ticks,tick_tables,(interval,'tick')))
                for chosen,inputs,history_key in partitions:
                    if chosen:
                        work.append(self._higher(state,interval,chosen,timestamps,inputs,sources,raw,columns,history_key=history_key))
                continue
            indicator_groups = {}
            for index, feature in selected:
                if feature.source == 'timestamp':
                    columns[index] = self._device_values([stamp - self.first_timestamp for stamp in timestamps], dtype=self.dtype)
                elif feature.source == 'closed':
                    columns[index] = tables['kline'].new_ones(len(timestamps))
                elif feature.source == 'indicator':
                    key = (feature.analysis, _parameter_key(feature.parameters))
                    indicator_groups.setdefault(key, []).append((index, feature))
                else:
                    columns[index] = tables[feature.source][:, feature.field]
            for selected in indicator_groups.values():
                def compute(selected=selected, interval=interval):
                    engine = self._engine(state,interval,True,selected[0][1],first_batch_bars=len(timestamps))
                    inputs = (tick_tables if selected[0][1].analysis in ('MFI','DMIxADX','STS') else
                              ivp_tables if selected[0][1].analysis=='IVP' else tables)
                    values, = yield [('advance', engine, inputs, True)]
                    for index, feature in selected:
                        columns[index] = select_indicator_field(feature, values)
                work.append(compute())
        from .streaming_work import record_tensors, grouped_work
        yield from grouped_work(work)
        record_tensors(columns, torch.cuda.current_stream(self.device))
        features = torch.stack([column.to(dtype=self.dtype) for column in columns], dim=-1) if columns else torch.empty(
            (len(timestamps),0),dtype=self.dtype,device=self.device)
        return prices, features, depth

    def prepare(self, raw_by_symbol):
        if not self._prepare_lock.acquire(blocking=False):
            raise RuntimeError('Streaming analysis cannot prepare concurrent or recursive calls')
        try:
            return self._prepare(raw_by_symbol)
        finally:
            self._prepare_lock.release()

    def _prepare(self, raw_by_symbol):
        from common import auxiliaries, constants
        step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
        if tuple(raw_by_symbol) != self.symbols:
            raise ValueError('Streaming symbols or their order changed')
        feature_count = len(self.features[self.symbols[0]])
        if any(len(self.features[symbol]) != feature_count for symbol in self.symbols):
            raise ValueError('Streaming symbols require identical feature widths')
        from .market_input import DenseMarketTable
        first_table = raw_by_symbol[self.symbols[0]]['kline']
        timestamps = first_table.timestamps if isinstance(first_table, DenseMarketTable) else tuple(sorted(first_table))
        if not timestamps:
            raise ValueError('Streaming raw chunk is empty')
        if any(type(value) is not int or value < 0 for value in timestamps) or auxiliaries.getNextIntervalTickTimestamp(
                intervalID=constants.KLINTERVAL, timestamp=timestamps[0], nTicks=0) != timestamps[0]:
            raise ValueError('Streaming timestamps must be canonical raw interval openings')
        if (self.last_timestamp is not None and timestamps[0] != self.last_timestamp + step) or any(
                right - left != step for left, right in zip(timestamps, timestamps[1:])):
            raise ValueError('Streaming raw chunks must be contiguous and nonoverlapping')
        if self.first_timestamp is None:
            self.first_timestamp = timestamps[0]
        if self.nna is not None:
            prepared = self.nna.inputs.prepare(raw_by_symbol)
            scores = self.nna.prepare(raw_by_symbol, prepared=prepared)
            features = torch.empty((len(self.symbols), len(timestamps), feature_count),
                                   dtype=self.dtype, device=self.device)
            for symbol_index, symbol in enumerate(self.symbols):
                state = self.states.setdefault(symbol, {'engines': {}, 'intervals': {}, 'precisions': self.precisions[symbol]})
                for index, feature in enumerate(self.features[symbol]):
                    if index in self._ordinary_bindings[symbol]:
                        features[symbol_index, :, index] = prepared.features[symbol_index, :, self._ordinary_bindings[symbol][index]]
                        continue
                    key = self.nna.score_key(feature)
                    vector = scores[symbol][key]
                    features[symbol_index, :, index] = self._align_nna_column(state, feature, key, vector, timestamps)
            self.last_timestamp = timestamps[-1]
            self.depth = prepared.depth
            result = PreparedAnalysis(self.symbols, timestamps, prepared.prices, features)
            result.depth = self.depth
            return result
        scores = {}
        if not hasattr(self, '_streams'):
            pool = tuple(torch.cuda.Stream(device=self.device) for _ in range(min(4, len(self.symbols)))) if len(self.symbols) > 1 else ()
            self._streams = {symbol: pool[index % len(pool)] for index, symbol in enumerate(self.symbols)} if pool else {}
        from .indicator_batch import BATCH_CODES
        if not any(feature.source == 'indicator' and (feature.analysis in BATCH_CODES or feature.analysis == 'IVP')
                   for specs in self.features.values() for feature in specs):
            return self._prepare_unbatched_symbols(raw_by_symbol, timestamps, feature_count)
        prices = torch.empty((len(self.symbols), len(timestamps), 4), dtype=self.price_dtype, device=self.device)
        features = torch.empty((len(self.symbols), len(timestamps), feature_count), dtype=self.dtype, device=self.device)
        depth = torch.empty((len(self.symbols), len(timestamps), 13), dtype=self.price_dtype,
                            device=self.device) if self.include_depth else None
        from .streaming_work import execute_grouped
        # Keep raw staging bounded while collecting independent symbol timelines.
        # Engine lookbacks and prefix tiles retain their per-symbol budgets.
        try:
            begin = 0
            while begin < len(self.symbols):
                chosen, staged_bytes = [], 0
                for symbol in self.symbols[begin:]:
                    specs = self.features[symbol]
                    required = {'kline'} | ({'depth'} if self.include_depth else set())
                    for feature in specs:
                        required.update(_REQUIRED.get(feature.analysis, ('kline',)) if feature.source == 'indicator' else
                                        (feature.source,) if feature.source in _TABLE_COLUMNS else ())
                    ivp = any(feature.source == 'indicator' and feature.analysis == 'IVP' for feature in specs)
                    tick = any(feature.source == 'indicator' and feature.analysis in ('MFI','DMIxADX','STS') for feature in specs)
                    estimate = len(timestamps) * (sum(_TABLE_COLUMNS[name] for name in required) * (4 if tick else 3) + len(specs) + 4) * (
                        8 if self.precision == 64 or ivp or tick or self.price_dtype == torch.float64 else 4)
                    if chosen and staged_bytes + estimate > self.max_bytes:
                        break
                    chosen.append(symbol)
                    staged_bytes += estimate
                work = []
                for symbol in chosen:
                    raw = raw_by_symbol[symbol]
                    packed = self._pack_market(raw, self.features[symbol], timestamps)
                    tables, sources = self._transfer_market(packed)
                    work.append(self._prepare_symbol_work(symbol, raw, timestamps, tables, sources, scores))
                engines = { (symbol, key): engine for symbol, item in self.states.items()
                            for key, engine in item['engines'].items() }
                output = execute_grouped(self, work, {'engines': engines, 'intervals': self.states})
                for offset, value in enumerate(output):
                    index = begin + offset
                    if value[0].shape != prices[index].shape or value[1].shape != features[index].shape:
                        raise ValueError('Streaming symbol outputs must match the final price and feature shapes')
                    prices[index].copy_(value[0])
                    features[index].copy_(value[1])
                    if depth is not None:
                        if value[2] is None or value[2].shape != depth[index].shape:
                            raise ValueError('Streaming symbol depth must match the final depth shape')
                        depth[index].copy_(value[2])
                output = work = tables = sources = packed = None
                begin += len(chosen)
            self.last_timestamp = timestamps[-1]
            self.depth = depth
            result = PreparedAnalysis(self.symbols, timestamps, prices, features)
            result.depth = self.depth
            return result
        except BaseException:
            # Worker streams are joined/cleaned by execute_grouped/run_work.
            raise

    def _prepare_unbatched_symbols(self, raw_by_symbol, timestamps, feature_count):
        """Retain symbol-stream overlap for analyses outside the grouped family."""
        caller = torch.cuda.current_stream(self.device)
        prices = torch.empty((len(self.symbols), len(timestamps), 4), dtype=self.price_dtype, device=self.device)
        features = torch.empty((len(self.symbols), len(timestamps), feature_count), dtype=self.dtype, device=self.device)
        depth = torch.empty((len(self.symbols), len(timestamps), 13), dtype=self.price_dtype,
                            device=self.device) if self.include_depth else None
        used = []
        try:
            for index, symbol in enumerate(self.symbols):
                raw = raw_by_symbol[symbol]
                packed = self._pack_market(raw, self.features[symbol], timestamps)
                stream = self._streams.get(symbol, caller)
                if stream != caller:
                    stream.wait_stream(caller)
                    used.append(stream)
                with torch.cuda.stream(stream):
                    tables, sources = self._transfer_market(packed)
                    output = self._prepare_symbol(symbol, raw, timestamps, tables, sources, {})
                    for destination, value in zip((prices, features, depth), output):
                        if destination is not None:
                            if value is None or destination[index].shape != value.shape:
                                raise ValueError('Streaming symbol outputs must match final shapes')
                            destination.record_stream(stream)
                            destination[index].copy_(value)
                    output = tables = sources = packed = None
            for stream in used:
                caller.wait_stream(stream)
            for value in (prices, features, depth):
                if value is not None:
                    value.record_stream(caller)
            self.last_timestamp, self.depth = timestamps[-1], depth
            result = PreparedAnalysis(self.symbols, timestamps, prices, features)
            result.depth = depth
            return result
        except BaseException as error:
            for stream in used:
                try:
                    stream.synchronize()
                except Exception as cleanup_error:
                    if hasattr(error, 'add_note'):
                        error.add_note('Symbol CUDA stream cleanup failed: ' + str(cleanup_error))
            raise

    def _forming_tables(self, groups, prefix, inputs, sources, precisions, *, arithmetic_dtype=None):
        """Batch independent prefixes; leave indicator commits chronological."""
        count = groups[-1][1]
        # The prefix kernel writes directly to its sole output allocation.
        # Its six-int64 bounds per candle are the only additional workspace.
        budget = self.max_bytes // 8 // max(1, len(self.symbols))
        per_row = sum(value.shape[1] * value.element_size() for value in inputs.values())
        staging = 0
        if arithmetic_dtype is not None and inputs['kline'].dtype!=arithmetic_dtype:
            kline = inputs['kline']
            staging = kline.numel()*arithmetic_dtype.itemsize
            per_row += kline.shape[1]*(arithmetic_dtype.itemsize+8)
        if count*per_row+staging+len(groups)*6*8 > budget:
            raise MemoryError('Requested forming candle chunk exceeds memory budget; reduce gpuWorkload.chunkBars and rerun')
        from .streaming_aggregate import forming_tables
        return forming_tables(self, groups, prefix, inputs, sources, precisions,arithmetic_dtype=arithmetic_dtype)

    def _forming_capacity(self, inputs, *, arithmetic_dtype=None):
        budget = self.max_bytes // 8 // max(1, len(self.symbols))
        per_row = sum(value.shape[1]*value.element_size() for value in inputs.values())
        if arithmetic_dtype is not None and inputs['kline'].dtype!=arithmetic_dtype:
            kline = inputs['kline']
            budget -= kline.numel()*arithmetic_dtype.itemsize
            per_row += kline.shape[1]*(arithmetic_dtype.itemsize+8)
        return max(0,(budget-6*8)//per_row)

    def _higher(self, state, interval, selected, timestamps, tables, sources, raw, columns, *, history_key=None):
        from common import auxiliaries, constants
        tick = auxiliaries.getNextIntervalTickTimestamp
        step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
        arithmetic_dtype = self.dtype if history_key==(interval,'tick') else None
        history = state['intervals'].setdefault(interval if history_key is None else history_key, {'carry': None, 'last': {}})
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
        bounds = self._device_values([[start + (prefix if number else 0), stop + prefix, opening, ending - 1]
            for number, (start, stop, opening, ending) in enumerate(groups)], dtype=torch.int64)
        aggregates = {name: _aggregate_cuda(value, source_inputs[name], bounds, name, state['precisions'],
                                          arithmetic_dtype=arithmetic_dtype if name=='kline' else None) for name, value in inputs.items()}
        complete = [number for number, (_, stop, _, ending) in enumerate(groups) if timestamps[stop - 1] + step == ending]
        closed_numbers = [number for number in complete if groups[number][2] >= self.first_timestamp]
        closed_indices = self._device_values(closed_numbers, dtype=torch.int64)
        closing_rows = self._device_values([groups[number][1] - 1 for number in closed_numbers], dtype=torch.int64)
        # Gather held completed values without per-candle Python slice launches.
        latest = torch.searchsorted(closing_rows, torch.arange(len(timestamps), device=self.device), right=True)
        previous_values = dict(history['last'])
        forming = None
        if any(not feature.closed and feature.source != 'timestamp' for _, feature in selected):
            forming = self._forming_tables(groups, prefix, inputs, source_inputs, state['precisions'],arithmetic_dtype=arithmetic_dtype)
        batches = {}
        for column, feature in selected:
            key = (feature.source, feature.analysis, _parameter_key(feature.parameters), feature.closed)
            batches.setdefault(key, []).append((column, feature))
            if feature.source == 'indicator':
                self._engine(state,interval,feature.closed,feature,
                    first_batch_bars=len(closed_numbers) if feature.closed else 0)
        def process(selected, columns, history):
            computed = {}
            for column, feature in selected:
                if feature.source == 'timestamp':
                    columns[column] = self._device_values([stamp - self.first_timestamp for stamp in timestamps], dtype=self.dtype)
                    continue
                vector = torch.full((len(timestamps),),float('nan'),device=self.device,
                                    dtype=self.dtype if arithmetic_dtype is not None else tables['kline'].dtype)
                if feature.closed:
                    if feature.source == 'closed':
                        vector.zero_()
                        vector[closing_rows] = 1
                    else:
                        if feature.source == 'indicator':
                            engine = self._engine(state, interval, True, feature)
                            if id(engine) not in computed and closed_numbers:
                                computed[id(engine)], = yield [('advance', engine,
                                    {name: value.index_select(0, closed_indices) for name, value in aggregates.items()}, True)]
                            generated = computed.get(id(engine), {})
                            values = select_indicator_field(feature, generated) if generated else None
                        else:
                            values = aggregates[feature.source].index_select(0, closed_indices)[:, feature.field]
                        last_key = (feature.source, feature.analysis, feature.field, _parameter_key(feature.parameters), feature.linearized)
                        previous = previous_values.get(last_key)
                        if closed_numbers:
                            if previous is not None:
                                vector = torch.cat((previous.reshape(1), values))[latest]
                            else:
                                vector = values[(latest - 1).clamp(min=0)].masked_fill(latest == 0, float('nan'))
                            history['last'][last_key] = values[-1].clone()
                        elif previous is not None:
                            vector = previous.expand(len(timestamps)).clone()
                    columns[column] = vector
                else:
                    # Prefix previews share a committed recurrence; the current
                    # candle is committed once, at its actual closing decision.
                    preview_key = (feature.source, feature.analysis, _parameter_key(feature.parameters))
                    if preview_key not in computed:
                        per_field = {}
                        engine = self._engine(state, interval, False, feature) if feature.source == 'indicator' else None
                        if engine is None and forming is not None:
                            computed[preview_key] = {field: forming[feature.source][:, field]
                                for field in range(forming[feature.source].shape[1])}
                        elif forming is not None and hasattr(engine, 'preview'):
                            for start, stop, opening, ending in groups:
                                current = {name: value[start:stop] for name, value in forming.items()}
                                values, = yield [('preview', engine, current, False)]
                                for field, value in values.items():
                                    per_field.setdefault(field, []).append(value)
                                if timestamps[stop - 1] + step == ending:
                                    yield [('advance', engine, {name: value[stop - 1:stop] for name, value in forming.items()}, True)]
                            computed[preview_key] = {field: torch.cat(values) for field, values in per_field.items()}
                        elif forming is None and (engine is None or hasattr(engine, 'preview')) and self._forming_capacity(inputs,arithmetic_dtype=arithmetic_dtype):
                            from .streaming_aggregate import forming_tables
                            capacity = self._forming_capacity(inputs,arithmetic_dtype=arithmetic_dtype)
                            for number, (start, stop, opening, ending) in enumerate(groups):
                                for begin in range(start, stop, capacity):
                                    end = min(stop, begin + capacity)
                                    current = forming_tables(self, groups, prefix, inputs, source_inputs,
                                        state['precisions'], row_start=begin, row_stop=end, group_number=number,
                                        arithmetic_dtype=arithmetic_dtype)
                                    if engine:
                                        values, = yield [('preview', engine, current, False)]
                                    else:
                                        values = {field: current[feature.source][:, field].clone()
                                            for field in range(current[feature.source].shape[1])}
                                    for field, value in values.items():
                                        per_field.setdefault(field, []).append(value)
                                    if engine and end == stop and timestamps[stop - 1] + step == ending:
                                        yield [('advance', engine, {name: value[-1:] for name, value in current.items()}, True)]
                                    del current
                            computed[preview_key] = {field: torch.cat(values) for field, values in per_field.items()}
                        else:
                            for number, (start, stop, opening, ending) in enumerate(groups):
                                for index in range(start, stop):
                                    if forming is not None:
                                        current = {name: value[index:index + 1] for name, value in forming.items()}
                                    else:
                                        one_bound = self._device_values([[start + (prefix if number else 0),
                                            index + prefix + 1, opening, ending - 1]], dtype=torch.int64)
                                        current = {name: _aggregate_cuda(value, source_inputs[name], one_bound, name, state['precisions'],
                                            arithmetic_dtype=arithmetic_dtype if name=='kline' else None) for name, value in inputs.items()}
                                    if engine:
                                        values, = yield [('advance', engine, current, timestamps[index] + step == ending)]
                                    else:
                                        values = {field: current[feature.source][:, field]
                                            for field in range(current[feature.source].shape[1])}
                                    for field, value in values.items():
                                        per_field.setdefault(field, []).append(value[0])
                            computed[preview_key] = {field: torch.stack(values) for field, values in per_field.items()}
                    if feature.source == 'indicator':
                        columns[column] = select_indicator_field(feature, computed[preview_key])
                    else:
                        columns[column] = computed[preview_key][feature.field]
        work, results = [], []
        for batch in batches.values():
            local_columns, local_history = {}, {'last': {}}
            results.append((local_columns, local_history))
            work.append(process(batch, local_columns, local_history))
        from .streaming_work import record_tensors, grouped_work
        yield from grouped_work(work)
        caller = torch.cuda.current_stream(self.device)
        for local_columns, local_history in results:
            record_tensors((local_columns, local_history), caller)
            for column, value in local_columns.items():
                columns[column] = value
            history['last'].update(local_history['last'])
        if groups[-1][1] - 1 == len(timestamps) - 1 and len(groups) - 1 not in complete:
            history['carry'] = {name: value[-1:].clone() for name, value in aggregates.items()}
            history['sources'] = {}
            start = groups[-1][0]
            for name in tables:
                from .market_input import DenseMarketTable
                valid = raw[name].has_real_source(start) if isinstance(raw[name], DenseMarketTable) else any(
                    raw[name][stamp][_TABLE_COLUMNS[name] + 1] not in
                    (constants.FORMATTEDDATATYPE_EMPTY, constants.FORMATTEDDATATYPE_DUMMY) for stamp in timestamps[start:])
                if len(groups) == 1 and prefix:
                    valid = valid or history.get('valid', {}).get(name, False)
                history.setdefault('valid', {})[name] = valid
                history['sources'][name] = torch.full((1,), 0 if valid else constants.FORMATTEDDATATYPE_EMPTY, dtype=torch.int64, device=self.device)
        else:
            history['carry'] = None

    def clear(self):
        if self.nna is not None:
            self.nna.clear()
        self.states.clear()
        self.depth = None
