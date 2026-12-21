"""Metadata-driven causal CUDA NNA windows across independent timeframes."""
import ctypes
from pathlib import Path

import torch

from .analysis import AnalysisCache, _HEADER
from .runtime import compile_kernel


def load_nna_models(project, features, *, analysis_parameters = None, include_configured = False,
                    device = 'cuda', inference_precision=None, simulation_models=None):
    """Load only explicitly configured saved models, with CUDA inference enabled."""
    from common.neural_networks.model_store import loadInferenceData
    from ..inference_precision import resolve_inference_precision
    selected_precision = resolve_inference_precision(inference_precision)
    feature_groups = features.values() if isinstance(features, dict) else (features,)
    codes = {dict(feature.parameters)['nnCode'] for group in feature_groups for feature in group
             if feature.source == 'indicator' and feature.analysis == 'NNA'}
    if include_configured:
        codes.update(params['nnCode'] for intervals in (analysis_parameters or {}).values()
                     for entries in intervals.values() for code, params in entries.items()
                     if code.split('_')[0] == 'NNA')
    models = {}
    for code in sorted(codes):
        prepared = (simulation_models or {}).get(code)
        if prepared is not None:
            selected = torch.device(device)
            existing = torch.device(prepared.getDevice())
            if existing.type != 'cuda' or (selected.index is not None and existing != selected):
                raise ValueError('Prepared simulation NNA model must already use the selected CUDA device: ' + code)
            if getattr(prepared, 'inference_precision', None) != selected_precision:
                raise ValueError('Prepared simulation NNA inference precision changed: ' + code)
            models[code] = prepared
            continue
        metadata = loadInferenceData(project, code)
        if metadata is None:
            raise ValueError('GPU NNA model is unavailable: ' + code)
        from ..nna_inference import create_research_inference_model
        models[code] = create_research_inference_model(metadata, device=device, precision=selected_precision)
    return models


def nna_requirements(models):
    """Return raw tables and timeframes required by saved input metadata."""
    from .analysis import _REQUIRED
    targets, intervals = {'kline'}, {0}
    for model in models.values():
        for spec in model.getInputs() or ():
            if spec['source'] in ('raw', 'aggregated'):
                targets.add(spec['target'])
            elif spec['source'] == 'analysis':
                targets.update(_REQUIRED.get(spec['target'].split('_')[0], ('kline',)))
            elif spec['source'] == 'combined':
                raise ValueError('GPU NNA combined result inputs require a supported CUDA scheduler')
            intervals.add(0 if spec['source'] == 'raw' else spec['intervalID'])
    return targets, intervals


def _forming_analysis_windows(context, symbol, interval, analysis_type, parameters, field,
                              indices, current, openings, bases, *, should_stop=None):
    """Preview independent forming rows from one chronological recurrence.

    Completed aggregate rows are committed in their original order, including
    the first partial aggregate used by MarketContext.prefix. Preview rows never
    commit. Engines belong to this call, so changed parameters and arbitrary
    index order cannot reuse stale recurrence state.
    """
    from common import auxiliaries
    from .analysis import _REQUIRED, _TABLE_COLUMNS
    from .pipeline import _aggregate_cuda
    from .plugins import get_plugin
    from .streaming import IndicatorContinuation
    from types import SimpleNamespace
    state = context.states[symbol]
    budget = context.max_bytes // 8 // len(context.symbols) // max(1, len(state['market']))
    device = context.prices.device
    plugin = get_plugin(analysis_type)
    required = _REQUIRED.get(analysis_type, ('kline',))
    if analysis_type != 'IVP' and not (plugin.STATE or plugin.MOVING_AVERAGE or
            callable(getattr(plugin, 'build_continuation_source', None))):
        return None
    try:
        if analysis_type == 'IVP':
            from .ivp import StreamingIVP
            engine = StreamingIVP(parameters, context.precisions[symbol], precision=context.precision,
                                  device=device, max_bytes=budget)
        else:
            engine = IndicatorContinuation(analysis_type, parameters, context.precisions[symbol],
                precision=context.precision, device=device, max_bytes=budget)
    except MemoryError:
        # A large lookback may fit the original single-prefix cache but not a
        # continuation's retained inputs/outputs. Preserve that established path.
        return None
    except ValueError as error:
        if analysis_type == 'IVP' and 'exceeds max_bytes' in str(error):
            return None
        raise
    def check_stop():
        if should_stop is not None and should_stop():
            from ...optimization.parameter_optimizer import OptimizationCancelled
            raise OptimizationCancelled()
    fields = len(plugin.FIELDS)
    item_size = 8 if context.precision == 64 else 4
    width = sum(_TABLE_COLUMNS[name] for name in required)
    # Reserve input/output/state copies and retain finite history. Each engine
    # also checks its own profile/preview workspace before allocating it.
    seed_capacity = budget // max(1, 4 * (width + fields) * item_size) - engine.lookback
    if seed_capacity < 1:
        return None
    seed_capacity = min(4096, seed_capacity)
    capacity = min(128, max(1, budget // max(1, 8 * (width + fields) * 8)))
    result = torch.empty(len(indices),dtype=getattr(context,'dtype',torch.float64 if context.precision==64 else torch.float32),
                         device=context.prices.device)
    groups = {}
    for row, (index, group) in enumerate(zip(indices, current)):
        groups.setdefault(group, []).append((row, index))
    owner = SimpleNamespace(device=device,
        _device_values=lambda values, dtype: torch.tensor(values, dtype=dtype, device=device))
    committed = 0
    for group in sorted(groups):
        while committed < group:
            check_stop()
            stop = min(group, committed + seed_capacity)
            engine.advance({name: bases[name][committed:stop] for name in required})
            committed = stop
        opening = openings[group]
        ending = auxiliaries.getNextIntervalTickTimestamp(interval, opening, nTicks=1)
        raw_start = max(0, (opening - context.timestamps[0]) // 60)
        requested = sorted(groups[group], key=lambda value: value[1])
        for begin in range(0, len(requested), capacity):
            check_stop()
            tile = requested[begin:begin + capacity]
            row_numbers, raw_indices = zip(*tile)
            tick_input = analysis_type in ('MFI','DMIxADX','STS')
            tables = state['tick_tensors'] if tick_input else state['ivp_tensors'] if analysis_type=='IVP' and context.precision!=64 else state['tensors']
            inputs = {name: tables[name] for name in required}
            sources = {name: state['sources'][name] for name in required}
            # Contiguous decisions scan the earlier candle prefix once, in the
            # canonical arithmetic order. Sparse/duplicate indices retain the
            # original independent aggregation without a span-sized allocation.
            if raw_indices == tuple(range(raw_indices[0], raw_indices[-1] + 1)):
                from .streaming_aggregate import forming_tables
                forming = forming_tables(owner, [(raw_start, raw_indices[-1] + 1, opening, ending)],
                    0, inputs, sources, context.precisions[symbol],
                    row_start=raw_indices[0], row_stop=raw_indices[-1] + 1,
                    arithmetic_dtype=context.dtype if tick_input else None)
            else:
                bounds = torch.tensor([(raw_start, index + 1, opening, ending - 1) for index in raw_indices],
                                      dtype=torch.int64, device=device)
                forming = {name: _aggregate_cuda(inputs[name], sources[name], bounds, name,
                    context.precisions[symbol],arithmetic_dtype=context.dtype if tick_input and name=='kline' else None) for name in required}
            if hasattr(engine, 'preview'):
                values = engine.preview(forming)[field]
            else:
                # IVP's profile allocation metadata is data dependent. Reuse its
                # exact independent preview; only the current aggregate changes.
                pieces = []
                for row in range(len(tile)):
                    check_stop()
                    pieces.append(engine.advance({name: value[row:row+1] for name, value in forming.items()},
                                                  commit=False)[field][-1])
                values = torch.stack(pieces)
            # IVP protects its boundary prices with FP64 storage in every mode.
            # Match the original window's assignment cast before index_put,
            # whose advanced-index API requires matching source/destination.
            result[torch.tensor(row_numbers, dtype=torch.int64, device=device)] = values.to(dtype=result.dtype)
    return result


def market_windows(context, symbol, model, indices, *, should_stop = None):
    from common.neural_networks.features import validateInputs, _fieldIndexes
    inputs = model.getInputs()
    if inputs is None:
        raise ValueError('GPU NNA requires formatVersion 2 feature metadata')
    validateInputs(inputs, 'combined')
    count = model.getNKlines()
    output = torch.full((len(indices), count, len(inputs)),float('nan'),
        dtype=getattr(context,'dtype',torch.float64 if context.precision==64 else torch.float32),device=context.prices.device)
    indices = tuple(indices)
    device_indices = torch.tensor(indices, dtype = torch.int64, device = context.prices.device)
    offsets = torch.arange(count - 1, -1, -1, dtype = torch.int64, device = context.prices.device)
    state = context.states[symbol]
    for column, spec in enumerate(inputs):
        if should_stop is not None and should_stop():
            from ...optimization.parameter_optimizer import OptimizationCancelled
            raise OptimizationCancelled()
        source, target = spec['source'], spec['target']
        if source == 'combined':
            raise ValueError('GPU NNA combined result inputs require a supported CUDA scheduler')
        interval = 0 if source == 'raw' else spec['intervalID']
        field = _fieldIndexes(target)[spec['field'].upper()] if source in ('raw', 'aggregated') else spec['field']
        if interval == 0:
            if source in ('raw', 'aggregated'):
                vector = state['tensors'][target][:, field]
            else:
                analysis_type = target.split('_')[0]
                if analysis_type == 'NNA':
                    raise ValueError('Recursive GPU NNA input dependencies are unsupported')
                parameters = context.analysis_parameters.get(symbol, {}).get(interval, {}).get(target)
                if parameters is None:
                    raise ValueError('Missing GPU NNA analysis input configuration: ' + target)
                vector = state['cache'].get(interval, analysis_type, parameters)[field]
            positions = device_indices[:, None] - offsets[None, :]
            output[:, :, column] = vector[positions.clamp(min = 0)].masked_fill(positions < 0, float('nan'))
            continue
        # Keep complete aggregate/indicator history shared. Gather independent
        # timeframe windows directly rather than copying the whole prefix.
        protected = source=='analysis' and target.split('_')[0]=='IVP' and context.precision!=64
        tick_input = source=='analysis' and target.split('_')[0] in ('MFI','DMIxADX','STS')
        context.prefix(symbol, interval, indices[0],ivp=protected,tick=tick_input)
        key = (interval,'tick') if tick_input else (interval,'IVP') if protected else interval
        openings, bases = state['prefix_bases'][key]
        from bisect import bisect_right
        current = [bisect_right(openings, context.timestamps[index]) - 1 for index in indices]
        positions = torch.tensor(current, dtype = torch.int64, device = output.device)[:, None] - offsets[None, :]
        if source == 'aggregated':
            vector = bases[target][:, field]
        else:
            analysis_type = target.split('_')[0]
            if analysis_type == 'NNA':
                raise ValueError('Recursive GPU NNA input dependencies are unsupported')
            parameters = context.analysis_parameters.get(symbol, {}).get(interval, {}).get(target)
            if parameters is None:
                raise ValueError('Missing GPU NNA analysis input configuration: ' + target)
            caches = state.setdefault('nna_analysis_caches', {})
            if interval not in caches:
                ordinary_bases = bases
                if protected or tick_input:
                    context.prefix(symbol,interval,indices[0])
                    ordinary_bases = state['prefix_bases'][interval][1]
                memory_plan = vars(context).get('memory_plan')
                cache_budget = context.max_bytes//8//len(context.symbols)//max(1,len(state['market']))
                if isinstance(memory_plan,dict):
                    cache_budget = min(cache_budget,memory_plan['nna_cache_bytes']//len(context.symbols)//
                                       max(1,len(memory_plan['nna_cache_intervals'])))
                caches[interval] = AnalysisCache({interval: ordinary_bases}, context.precisions[symbol],
                    precision = context.precision, max_bytes = cache_budget)
            cache = caches[interval]
            if protected and cache.ivp_market[interval] is not bases['kline']:
                cache.ivp_market[interval] = bases['kline']
                cache._versions.append((bases['kline'],bases['kline']._version))
            if tick_input and cache.tick_market[interval] is not bases['kline']:
                cache.tick_market[interval] = bases['kline']
                cache._versions.append((bases['kline'],bases['kline']._version))
            vector = cache.get(interval, analysis_type, parameters)[field]
        output[:, :, column] = vector[positions.clamp(min = 0)].masked_fill(positions < 0, float('nan'))
        if source == 'aggregated':
            from common import auxiliaries
            from .pipeline import _aggregate_cuda
            groups = []
            for index, group in zip(indices, current):
                opening = openings[group]
                ending = auxiliaries.getNextIntervalTickTimestamp(interval, opening, nTicks = 1)
                groups.append((max(0, (opening - context.timestamps[0]) // 60), index + 1, opening, ending - 1))
            bounds = torch.tensor(groups, dtype = torch.int64, device = output.device)
            forming = _aggregate_cuda(state['tensors'][target], state['sources'][target], bounds,
                                      target, context.precisions[symbol])
            output[:, -1, column] = forming[:, field]
        else:
            try:
                forming = _forming_analysis_windows(context, symbol, interval, analysis_type, parameters, field,
                    indices, current, openings, bases, should_stop=should_stop)
            except MemoryError:
                # Some long lookbacks fit a single original prefix but not a
                # batched continuation/preview workspace. Its local state has
                # not been published; retain the established bounded path.
                forming = None
            if forming is not None:
                output[:, -1, column] = forming
                continue
            for row, index in enumerate(indices):
                if should_stop is not None and should_stop():
                    from ...optimization.parameter_optimizer import OptimizationCancelled
                    raise OptimizationCancelled()
                tables = context.prefix(symbol, interval, index,ivp=protected,tick=tick_input)
                cache = AnalysisCache({interval: tables}, context.precisions[symbol],
                    precision = context.precision, max_bytes = context.max_bytes // 8 // len(context.symbols) // max(1, len(state['market'])))
                output[row, -1, column] = cache.get(interval, analysis_type, parameters)[field][-1]
                cache.clear()

    return output


def infer_windows(model, windows):
    """Apply the established float64 per-column normalization on CUDA."""
    valid = torch.isfinite(windows).all(dim = (1, 2))
    inputs = model.getInputs()
    grouped = windows.device.type == 'cuda' and getattr(model, '_research_inference', False) is True
    single_kind = grouped and inputs and inputs[0]['normalization'] in ('minmax','maxabs') and all(
        spec['normalization'] == inputs[0]['normalization'] for spec in inputs)
    # A complete grouped normalization produces its own output; no initial full
    # clone is needed. Mixed/unchanged columns retain the original owned clone.
    normalized = windows if single_kind else windows.clone()
    groups = {}
    for index, spec in enumerate(inputs):
        kind = spec['normalization']
        # Min/max and absolute max contain no accumulating reductions. Their
        # exact comparisons and elementwise arithmetic can share one dispatch
        # across columns. Keep zscore's original mean/std reduction layout.
        if grouped and kind in ('minmax', 'maxabs'):
            groups.setdefault(kind, []).append(index)
            continue
        column = windows[:, :, index]
        if kind == 'minmax':
            offset = column.amin(dim = 1, keepdim = True)
            scale = column.amax(dim = 1, keepdim = True) - offset
        elif kind == 'zscore':
            offset = column.mean(dim = 1, keepdim = True)
            scale = column.std(dim = 1, unbiased = False, keepdim = True)
        elif kind == 'maxabs':
            offset = 0
            scale = column.abs().amax(dim = 1, keepdim = True)
        else:
            continue
        normalized[:, :, index] = torch.where(scale == 0, 0, (column - offset) / scale)
    for kind, indices in groups.items():
        all_columns = len(indices) == windows.shape[2]
        consecutive = indices[-1] - indices[0] + 1 == len(indices)
        selected = None
        if all_columns:
            column = windows
        elif consecutive:
            column = windows[:, :, indices[0]:indices[-1]+1]
        else:
            selected = torch.tensor(indices, dtype=torch.int64, device=windows.device)
            column = windows.index_select(2, selected)
        if kind == 'minmax':
            offset = column.amin(dim=1, keepdim=True)
            scale = column.amax(dim=1, keepdim=True) - offset
        else:
            offset = 0
            scale = column.abs().amax(dim=1, keepdim=True)
        values = torch.where(scale == 0, 0, (column - offset) / scale)
        if all_columns:
            normalized = values
        elif consecutive:
            normalized[:, :, indices[0]:indices[-1]+1].copy_(values)
        else:
            normalized.index_copy_(2, selected, values)
        # Grouped FP64 copies must not survive the FP32 boundary and overlap
        # the network's promoted input and activations. Their CUDA consumers
        # have already been queued on the owning stream.
        del column, values, offset, scale, selected
    normalized = normalized.to(torch.float32)
    valid = valid & torch.isfinite(normalized).all(dim = (1, 2))
    normalized = torch.where(valid[:, None, None], normalized, 0)
    with torch.inference_mode():
        predictions = model.forward(inputData = normalized)
    if not isinstance(predictions, torch.Tensor) or predictions.device != windows.device or predictions.shape != (len(windows), 1):
        raise ValueError('GPU NNA must return CUDA [batch,1] predictions')
    return predictions.to(torch.float32).contiguous(), valid.to(torch.uint8)


def inference_batch_capacity(model, window, fields, *, max_bytes, device,
                             batch_size=128, reserved_bytes=0):
    """Budget actual Research network dtype without coupling account precision."""
    research = torch.device(device).type == 'cuda' and getattr(model, '_research_inference', False) is True
    # Grouped normalization can retain a selected-column copy and elementwise
    # temporaries; network input/activations are accounted by model metadata.
    row_bytes = window * fields * (40 if research else 24) + 8 + getattr(model, 'inference_workspace_bytes_per_row', 0)
    budget = min(16 * 1024 * 1024, max_bytes // 8)
    if research:
        free, _ = torch.cuda.mem_get_info(device)
        # Half remains reserved for dependency preparation/continuations. Model
        # weights are already resident and excluded by the free-VRAM check.
        fixed = getattr(model,'inference_workspace_fixed_bytes',0)
        budget = min(max_bytes // 2 - reserved_bytes - fixed, int(free * .75) - fixed)
    capacity = min(batch_size, max(0, budget) // row_bytes)
    if capacity < 1:
        raise MemoryError('GPU NNA window requires ' + str(row_bytes) +
                          ' bytes per row; available batch memory budget is ' + str(max(0, budget)) + ' bytes')
    return capacity


def infer_legacy_windows(model, windows, counts, start):
    """The original v1 six-column interval normalization, entirely on CUDA.

    Warmup remains missing. An incomplete first candle after warmup returns the
    original CPU generator's zero score; subsequent missing cells use the last
    close/zero-volume rules before the established FP32 normalization boundary.
    """
    if model.getInputs() is not None or getattr(model, 'inference_precision', None) not in (8,16,32):
        raise ValueError('Legacy CUDA NNA requires a Research FP8/FP16/FP32 interval model')
    if windows.device.type != 'cuda' or windows.dtype not in (torch.float32,torch.float64) or windows.shape[2] != 6:
        raise ValueError('Legacy CUDA NNA requires floating [batch,window,6] interval rows')
    # The original six-column normalizer uses double source arithmetic before
    # its FP32 boundary, independently of the selected network dtype.
    windows = windows.to(dtype=torch.float64)
    rows, window, _ = windows.shape
    prepared = torch.empty((rows, window, 6), dtype=torch.float32, device=windows.device)
    valid = torch.empty(rows, dtype=torch.uint8, device=windows.device)
    zero = torch.empty_like(valid)
    source = r'''
extern "C" __global__ void prepare_legacy_nna(const double* windows,const long long* counts,
 float* prepared,unsigned char* valid,unsigned char* zero,int rows,int window,int start){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=rows)return;
 const double* raw=windows+(long long)row*window*6;
 float* out=prepared+(long long)row*window*6;
 bool enough=counts[start+row]>=window-1,first=true;
 for(int field=0;field<6;field++)if(isnan(raw[field]))first=false;
 valid[row]=enough&&first;zero[row]=enough&&!first;
 if(!enough||!first){for(int k=0;k<window*6;k++)out[k]=0;return;}
 double previous_close=raw[3],minimum=0,maximum=0,volume_max=0,taker_max=0;
 for(int t=0;t<window;t++){
  const double* input=raw+t*6;double close=input[3];
  if(!isnan(close))previous_close=close;
  double open=isnan(input[0])?previous_close:input[0];
  double high=isnan(input[1])?previous_close:input[1];
  double low=isnan(input[2])?previous_close:input[2];
  if(isnan(close))close=previous_close;
  double volume=isnan(input[4])?0:input[4],taker=isnan(input[5])?0:input[5];
  if(t==0||maximum<high)maximum=high;
  if(t==0||low<minimum)minimum=low;
  if(t==0||volume_max<volume)volume_max=volume;
  if(t==0||taker_max<taker)taker_max=taker;
  out[t*6]=(float)open;out[t*6+1]=(float)high;out[t*6+2]=(float)low;
  out[t*6+3]=(float)close;out[t*6+4]=(float)volume;out[t*6+5]=(float)taker;
 }
 double range=maximum-minimum;
 float low=(float)minimum,span=(float)range,volume=(float)volume_max,taker=(float)taker_max;
 for(int t=0;t<window;t++){
  for(int field=0;field<4;field++)out[t*6+field]=range!=0?__fdiv_rn(__fsub_rn(out[t*6+field],low),span):0.5f;
  out[t*6+4]=volume_max!=0?__fdiv_rn(out[t*6+4],volume):0;
  out[t*6+5]=taker_max!=0?__fdiv_rn(out[t*6+5],taker):0;
 }
}
'''
    kernel = compile_kernel(source, 'prepare_legacy_nna', device=windows.device)
    kernel((rows+127)//128, 128, (windows, counts, prepared, valid, zero,
        ctypes.c_int(rows), ctypes.c_int(window), ctypes.c_int(start)))
    with torch.inference_mode():
        predictions = model.forward(inputData=prepared)
    if (not isinstance(predictions, torch.Tensor) or predictions.device != windows.device or
            predictions.dtype != torch.float32 or predictions.shape != (rows, 1)):
        raise ValueError('Legacy NNA must return CUDA FP32 [batch,1] predictions')
    return predictions.contiguous(), valid, zero


def _market_nna_configuration(context, params, batch_size, max_batch_bytes):
    code = params.get('nnCode')
    model = context.models.get(code)
    if model is None:
        raise ValueError('GPU NNA model is unavailable: ' + str(code))
    if torch.device(model.getDevice()).type != 'cuda':
        raise ValueError('GPU NNA model must be loaded on CUDA')
    alpha, beta = params.get('alpha', .5), params.get('beta', 2)
    if type(alpha) not in (int, float) or not .01 <= alpha <= 1 or type(beta) is not int or not 2 <= beta <= 20:
        raise ValueError('Invalid GPU NNA alpha or beta')
    window = model.getNKlines()
    fields = 6 if model.getInputs() is None else len(model.getInputs())
    if window < 1 or fields < 1:
        raise ValueError('GPU NNA requires positive window and input counts')
    if getattr(model,'_research_inference',False) is True:
        capacity=inference_batch_capacity(model,window,fields,max_bytes=context.max_bytes//2,
            device=context.prices.device,batch_size=batch_size,reserved_bytes=len(context.timestamps)*6)
        return model,capacity
    max_batch_bytes = min(max_batch_bytes, context.max_bytes // 8)
    capacity = min(batch_size, max_batch_bytes // (window * fields * 24 + 8 +
        getattr(model, 'inference_workspace_bytes_per_row', 0)))
    if capacity < 1:
        raise MemoryError('GPU NNA window exceeds batch memory budget')
    return model, capacity


def _legacy_market_windows(context,symbol,model,indices,interval,should_stop):
    from bisect import bisect_right
    inputs=[dict(source='aggregated',target='kline',field=field,intervalID=interval,normalization='none')
            for field in ('OPENPRICE','HIGHPRICE','LOWPRICE','CLOSEPRICE','VOLBASE','VOLBASETAKERBUY')]
    class WindowSpec:
        def getInputs(self):return inputs
        def getNKlines(self):return model.getNKlines()
    indices=tuple(indices)
    windows=market_windows(context,symbol,WindowSpec(),indices,should_stop=should_stop)
    if interval==0:
        counts=indices
    else:
        context.prefix(symbol,interval,indices[0])
        openings=context.states[symbol]['prefix_bases'][interval][0]
        counts=[bisect_right(openings,context.timestamps[index])-1 for index in indices]
    from .streaming_work import stage_values
    return windows,stage_values(counts,dtype=torch.int64,device=windows.device)


def precompute_market_nna_predictions(context, symbol, params, *, should_stop = None,
                                      batch_size = 128, max_batch_bytes = 16 * 1024 * 1024):
    """Retain predictions using the same grouped inference implementation."""
    return precompute_market_nna_predictions_many(context, [(symbol, params)], should_stop=should_stop,
        batch_size=batch_size, max_batch_bytes=max_batch_bytes)[0]


def precompute_market_nna_predictions_many(context, requests, *, should_stop=None,
                                         batch_size=128, max_batch_bytes=16 * 1024 * 1024):
    """Predict compatible symbols together, sharing alpha/beta-only requests.

    Returned tuples follow request order and retain the established FP32
    prediction/uint8 mask ABI. Input histories remain local to each symbol.
    Callers own the normal model/input revision checks of their longer caches.
    """
    from .nna_batch import infer_window_jobs
    results, jobs, shared = [], [], {}
    rows, device = len(context.timestamps), context.prices.device
    reserved = 0
    for symbol, params in requests:
        model, capacity = _market_nna_configuration(context, params, batch_size, max_batch_bytes)
        legacy = model.getInputs() is None
        key = (symbol, id(model), params.get('_legacy_interval', 0) if legacy else None)
        if key in shared:
            results.append(shared[key])
            continue
        reserved += rows * (6 if legacy else 5)
        if reserved > context.max_bytes // 2:
            raise MemoryError('Grouped NNA predictions exceed their retained-result memory budget')
        predictions = torch.empty((rows, 1), dtype=torch.float32, device=device)
        valid = torch.empty(rows, dtype=torch.uint8, device=device)
        result = (predictions, valid, torch.empty_like(valid)) if legacy else (predictions, valid)
        shared[key] = result
        results.append(result)

        def gather(start, stop, symbol=symbol, model=model, legacy=legacy, params=dict(params)):
            if legacy:
                return _legacy_market_windows(context, symbol, model, range(start, stop),
                    params.get('_legacy_interval', 0), should_stop)
            return market_windows(context, symbol, model, range(start, stop), should_stop=should_stop)

        def consume(start, stop, predictions, valid, zero, result=result):
            result[0][start:stop] = predictions
            result[1][start:stop] = valid
            if len(result) == 3:
                result[2][start:stop] = zero

        jobs.append(dict(model=model, count=rows, capacity=capacity, device=device,
            dtype=getattr(context, 'dtype', torch.float64 if context.precision==64 else torch.float32),
            gather=gather, consume=consume))
    for job in jobs:
        model = job['model']
        if getattr(model, '_research_inference', False) is True:
            job['capacity'] = min(job['capacity'], inference_batch_capacity(model, model.getNKlines(),
                6 if model.getInputs() is None else len(model.getInputs()), max_bytes=context.max_bytes//2,
                device=device, batch_size=batch_size, reserved_bytes=reserved))
    infer_window_jobs(jobs, should_stop=should_stop)
    return results


def precompute_market_nna(context, symbol, params, *, should_stop = None,
                          batch_size = 128, max_batch_bytes = 16 * 1024 * 1024,
                          predictions = None):
    model, capacity = _market_nna_configuration(context, params, batch_size, max_batch_bytes)
    legacy=model.getInputs() is None
    alpha, beta = params.get('alpha', .5), params.get('beta', 2)
    if predictions is not None:
        if (not isinstance(predictions, tuple) or len(predictions) != (3 if legacy else 2) or
                any(not isinstance(value, torch.Tensor) for value in predictions) or
                predictions[0].shape != (len(context.timestamps), 1) or
                predictions[1].shape != (len(context.timestamps),) or
                predictions[0].dtype != torch.float32 or predictions[1].dtype != torch.uint8 or
                (legacy and (predictions[2].shape!=(len(context.timestamps),) or predictions[2].dtype!=torch.uint8)) or
                any(value.device != context.prices.device or not value.is_contiguous() for value in predictions)):
            raise ValueError('GPU NNA predictions require aligned contiguous float32 predictions and uint8 validity')
    output = torch.full((len(context.timestamps),),float('nan'),
        dtype=getattr(context,'dtype',torch.float64 if context.precision==64 else torch.float32),device=context.prices.device)
    path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis/neural_network_analysis/analysis.cu'
    source = ('typedef ' + ('double' if context.precision == 64 else 'float') + ' real;\n' +
              'typedef ' + ('double' if context.precision == 64 else 'float') + ' score_type;\n' +
              _HEADER + path.read_text(encoding = 'utf-8'))
    score = compile_kernel(source, 'score_nna', device = output.device)
    for start in range(0, len(context.timestamps), capacity):
        if should_stop is not None and should_stop():
            from ...optimization.parameter_optimizer import OptimizationCancelled
            raise OptimizationCancelled()
        count = min(capacity, len(context.timestamps) - start)
        if predictions is None:
            if legacy:
                windows,counts=_legacy_market_windows(context,symbol,model,range(start,start+count),
                    params.get('_legacy_interval',0),should_stop)
                predicted,valid,zero=infer_legacy_windows(model,windows,counts,0)
            else:
                windows = market_windows(context, symbol, model, range(start, start + count), should_stop = should_stop)
                predicted, valid = infer_windows(model, windows)
        else:
            predicted,valid=(values[start:start+count] for values in predictions[:2])
            if legacy:zero=predictions[2][start:start+count]
        score((count + 127) // 128, 128, (predicted, valid, output, ctypes.c_int(count), ctypes.c_int(start),
              ctypes.c_double(alpha), ctypes.c_int(beta)))
        if legacy:
            output[start:start+count].masked_fill_(zero.to(torch.bool),0.)
    return {'NNA': output}
