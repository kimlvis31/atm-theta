"""Metadata-driven causal CUDA NNA windows across independent timeframes."""
import ctypes
from pathlib import Path

import torch

from .analysis import AnalysisCache, _HEADER
from .runtime import compile_kernel


def load_nna_models(project, features, *, analysis_parameters = None, include_configured = False,
                    device = 'cuda'):
    """Load only explicitly configured saved models, with CUDA inference enabled."""
    from common.neural_networks.model_registry import createInferenceModel
    from common.neural_networks.model_store import loadInferenceData
    feature_groups = features.values() if isinstance(features, dict) else (features,)
    codes = {dict(feature.parameters)['nnCode'] for group in feature_groups for feature in group
             if feature.source == 'indicator' and feature.analysis == 'NNA'}
    if include_configured:
        codes.update(params['nnCode'] for intervals in (analysis_parameters or {}).values()
                     for entries in intervals.values() for code, params in entries.items()
                     if code.split('_')[0] == 'NNA')
    models = {}
    for code in sorted(codes):
        metadata = loadInferenceData(project, code)
        if metadata is None:
            raise ValueError('GPU NNA model is unavailable: ' + code)
        if metadata.get('formatVersion') != 2:
            raise ValueError('GPU NNA requires formatVersion 2 metadata: ' + code)
        models[code] = createInferenceModel(metadata, device = device)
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
                precision=64 if context.precision == 64 else 32, device=device, max_bytes=budget)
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
    result = context.prices.new_empty(len(indices))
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
            inputs = {name: state['tensors'][name] for name in required}
            sources = {name: state['sources'][name] for name in required}
            # Contiguous decisions scan the earlier candle prefix once, in the
            # canonical arithmetic order. Sparse/duplicate indices retain the
            # original independent aggregation without a span-sized allocation.
            if raw_indices == tuple(range(raw_indices[0], raw_indices[-1] + 1)):
                from .streaming_aggregate import forming_tables
                forming = forming_tables(owner, [(raw_start, raw_indices[-1] + 1, opening, ending)],
                    0, inputs, sources, context.precisions[symbol],
                    row_start=raw_indices[0], row_stop=raw_indices[-1] + 1)
            else:
                bounds = torch.tensor([(raw_start, index + 1, opening, ending - 1) for index in raw_indices],
                                      dtype=torch.int64, device=device)
                forming = {name: _aggregate_cuda(inputs[name], sources[name], bounds, name,
                    context.precisions[symbol]) for name in required}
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
    output = context.prices.new_full((len(indices), count, len(inputs)), float('nan'))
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
        context.prefix(symbol, interval, indices[0])
        openings, bases = state['prefix_bases'][interval]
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
                caches[interval] = AnalysisCache({interval: bases}, context.precisions[symbol],
                    precision = context.precision, max_bytes = context.max_bytes // 8 // len(context.symbols) // max(1, len(state['market'])))
            vector = caches[interval].get(interval, analysis_type, parameters)[field]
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
                tables = context.prefix(symbol, interval, index)
                cache = AnalysisCache({interval: tables}, context.precisions[symbol],
                    precision = context.precision, max_bytes = context.max_bytes // 8 // len(context.symbols) // max(1, len(state['market'])))
                output[row, -1, column] = cache.get(interval, analysis_type, parameters)[field][-1]
                cache.clear()

    return output


def infer_windows(model, windows):
    """Apply the established float64 per-column normalization on CUDA."""
    valid = torch.isfinite(windows).all(dim = (1, 2))
    normalized = windows.clone()
    for index, spec in enumerate(model.getInputs()):
        column = windows[:, :, index]
        kind = spec['normalization']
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
    normalized = normalized.to(torch.float32)
    valid = valid & torch.isfinite(normalized).all(dim = (1, 2))
    normalized = torch.where(valid[:, None, None], normalized, 0)
    with torch.inference_mode():
        predictions = model.forward(inputData = normalized)
    if not isinstance(predictions, torch.Tensor) or predictions.device != windows.device or predictions.shape != (len(windows), 1):
        raise ValueError('GPU NNA must return CUDA [batch,1] predictions')
    return predictions.to(torch.float32).contiguous(), valid.to(torch.uint8)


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
    fields = len(model.getInputs() or ())
    if window < 1 or fields < 1:
        raise ValueError('GPU NNA requires positive window and input counts')
    max_batch_bytes = min(max_batch_bytes, context.max_bytes // 8)
    capacity = min(batch_size, max_batch_bytes // (window * fields * 24 + 8))
    if capacity < 1:
        raise MemoryError('GPU NNA window exceeds batch memory budget')
    return model, capacity


def precompute_market_nna_predictions(context, symbol, params, *, should_stop = None,
                                      batch_size = 128, max_batch_bytes = 16 * 1024 * 1024):
    """Retain inference results without changing the canonical inference batches."""
    model, capacity = _market_nna_configuration(context, params, batch_size, max_batch_bytes)
    predictions = torch.empty((len(context.timestamps), 1), dtype=torch.float32, device=context.prices.device)
    valid = torch.empty(len(context.timestamps), dtype=torch.uint8, device=context.prices.device)
    for start in range(0, len(context.timestamps), capacity):
        if should_stop is not None and should_stop():
            from ...optimization.parameter_optimizer import OptimizationCancelled
            raise OptimizationCancelled()
        count = min(capacity, len(context.timestamps) - start)
        windows = market_windows(context, symbol, model, range(start, start + count), should_stop=should_stop)
        predicted, usable = infer_windows(model, windows)
        predictions[start:start+count] = predicted
        valid[start:start+count] = usable
    return predictions, valid


def precompute_market_nna(context, symbol, params, *, should_stop = None,
                          batch_size = 128, max_batch_bytes = 16 * 1024 * 1024,
                          predictions = None):
    model, capacity = _market_nna_configuration(context, params, batch_size, max_batch_bytes)
    alpha, beta = params.get('alpha', .5), params.get('beta', 2)
    if predictions is not None:
        if (not isinstance(predictions, tuple) or len(predictions) != 2 or
                any(not isinstance(value, torch.Tensor) for value in predictions) or
                predictions[0].shape != (len(context.timestamps), 1) or
                predictions[1].shape != (len(context.timestamps),) or
                predictions[0].dtype != torch.float32 or predictions[1].dtype != torch.uint8 or
                any(value.device != context.prices.device or not value.is_contiguous() for value in predictions)):
            raise ValueError('GPU NNA predictions require aligned contiguous float32 predictions and uint8 validity')
    output = context.prices.new_full((len(context.timestamps),), float('nan'))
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
            windows = market_windows(context, symbol, model, range(start, start + count), should_stop = should_stop)
            predicted, valid = infer_windows(model, windows)
        else:
            predicted, valid = (values[start:start+count] for values in predictions)
        score((count + 127) // 128, 128, (predicted, valid, output, ctypes.c_int(count), ctypes.c_int(start),
              ctypes.c_double(alpha), ctypes.c_int(beta)))
    return {'NNA': output}
