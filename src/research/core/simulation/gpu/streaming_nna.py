"""Bounded causal NNA input windows for chronological Research CUDA chunks."""
import ctypes
from pathlib import Path

import torch

from .analysis import _HEADER
from .nna import infer_windows, infer_legacy_windows, inference_batch_capacity
from .runtime import compile_kernel
from .strategy_registry import FeatureSpec


def _dependencies(features_by_symbol, models, analysis_parameters):
    from common.neural_networks.features import validateInputs, _fieldIndexes
    dependencies, bindings, requests = {}, {}, {}
    for symbol, features in features_by_symbol.items():
        selected, columns, scores, shared = [], {}, {}, {}
        for feature in features:
            if feature.source != 'indicator' or feature.analysis != 'NNA':
                continue
            params = dict(feature.parameters)
            code = params.get('nnCode')
            model = models.get(code)
            if model is None:
                raise ValueError('GPU NNA model is unavailable: ' + str(code))
            inputs = model.getInputs()
            model_code = code
            if inputs is None:
                if getattr(model, 'inference_precision', None) not in (8,16,32):
                    raise ValueError('GPU legacy NNA requires Research FP8/FP16/FP32 inference')
                model_code = (code, feature.interval)
                inputs = [dict(source='aggregated', target='kline', field=field,
                               intervalID=feature.interval, normalization='none')
                          for field in ('OPENPRICE', 'HIGHPRICE', 'LOWPRICE', 'CLOSEPRICE', 'VOLBASE', 'VOLBASETAKERBUY')]
            validateInputs(inputs, 'combined')
            if model.getNKlines() < 1 or not inputs:
                raise ValueError('GPU NNA requires positive window and input counts')
            alpha, beta = params.get('alpha', .5), params.get('beta', 2)
            if type(alpha) not in (int, float) or not .01 <= alpha <= 1 or type(beta) is not int or not 2 <= beta <= 20:
                raise ValueError('Invalid GPU NNA alpha or beta')
            scores[(model_code, alpha, beta)] = model
            if model_code in columns:
                continue
            columns[model_code] = []
            for spec in inputs:
                source, target = spec['source'], spec['target']
                if source == 'combined':
                    raise ValueError('GPU NNA combined result inputs require a supported CUDA scheduler')
                interval = 0 if source == 'raw' else spec['intervalID']
                parameters, analysis = (), None
                if source in ('raw', 'aggregated'):
                    source = target
                    field = _fieldIndexes(target)[spec['field'].upper()]
                elif source == 'analysis':
                    analysis = target.split('_')[0]
                    if analysis == 'NNA':
                        raise ValueError('Recursive GPU NNA input dependencies are unsupported')
                    configured = analysis_parameters.get(symbol, {}).get(interval, {}).get(target)
                    if configured is None:
                        raise ValueError('Missing GPU NNA analysis input configuration: ' + target)
                    source, field, parameters = 'indicator', spec['field'], tuple(configured.items())
                else:
                    raise ValueError('GPU NNA combined result inputs require a supported CUDA scheduler')
                from .streaming import _parameter_key
                key = (interval, source, field, analysis, _parameter_key(parameters))
                if key not in shared:
                    shared[key] = len(selected)
                    selected.append(FeatureSpec('nna_' + str(len(selected)), interval, source, field,
                                                analysis, parameters, closed = False))
                columns[model_code].append(shared[key])
        dependencies[symbol], bindings[symbol], requests[symbol] = tuple(selected), columns, scores
    # PreparedAnalysis stacks symbol features; model input counts may differ
    # between symbols even though their strategy output counts are identical.
    width = max((len(features) for features in dependencies.values()), default = 0)
    for symbol, features in dependencies.items():
        dependencies[symbol] = features + tuple(FeatureSpec('nna_padding_' + str(index), 0,
            'timestamp', 0, closed = False) for index in range(len(features), width))
    return dependencies, bindings, requests


def supports_nna_streaming(features_by_symbol, *, models = None, analysis_parameters = None, precision = 64):
    """Check saved-model dependencies before a caller splits raw history."""
    from .streaming import supports_streaming
    try:
        dependencies, _, _ = _dependencies(features_by_symbol, models or {}, analysis_parameters or {})
        return supports_streaming(dependencies, precision = precision)
    except (KeyError, TypeError, ValueError, NotImplementedError):
        return False


class StreamingNNA:
    """Retain N-1 completed inputs per model column and forming recurrences.

    The ordinary CUDA streaming indicator engines supply current prefix values.
    At a higher-bar close that value becomes immutable history exactly once.
    Score conversion itself is stateless in the established score_nna kernel.
    """
    def __init__(self, precisions, features_by_symbol, *, analysis_parameters = None,
                 models = None, precision = 64, device = 'cuda', max_bytes = None, engine_precision = None, workload = None):
        from .streaming import StreamingAnalysis
        from .market_memory import resolve_memory_budget
        from .precision import effective_analysis_precision
        precision = effective_analysis_precision(precision)
        max_bytes = resolve_memory_budget(max_bytes,device)
        if torch.device(device).type != 'cuda':
            raise ValueError('Streaming NNA requires CUDA; CPU fallback is disabled')
        self.dependencies, self.bindings, self.requests = _dependencies(
            features_by_symbol, models or {}, analysis_parameters or {})
        self.workload = dict(workload or {})
        self.models, self.precision, self.max_bytes = models or {}, precision, max_bytes
        for symbol, requests in self.requests.items():
            if any(torch.device(model.getDevice()).type != 'cuda' for model in requests.values()):
                raise ValueError('GPU NNA model must be loaded on CUDA')
        retained = sum((model.getNKlines() - 1) * (len(model.getInputs()) if model.getInputs() is not None else 6) * (8 if precision == 64 else 4)
                       for requests in self.requests.values()
                       for model in {key[0]: model for key, model in requests.items()}.values())
        if retained * 3 > max_bytes // 2:
            raise MemoryError('Streaming NNA retained windows exceed the memory budget')
        self.retained_bytes = retained * 3
        self.inputs = StreamingAnalysis(precisions, self.dependencies, precision = precision,
                                       device = device, max_bytes = max_bytes // 2, engine_precision = engine_precision, workload=self.workload)
        self.history = {}
        self.last_batch_capacity = {}
        path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis/neural_network_analysis/analysis.cu'
        source = ('typedef ' + ('double' if precision == 64 else 'float') + ' real;\n' +
                  'typedef ' + ('double' if precision == 64 else 'float') + ' score_type;\n' +
                  _HEADER + path.read_text(encoding = 'utf-8'))
        source += r'''
extern "C" __global__ void gather_nna_column(const real *current, const real *past,
    const long long *counts, real *out, int start, int rows, int window,
    int fields, int column, int completed) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=rows*window) return;
    int row=index/window, position=index%window;
    real value=NA;
    if(position==window-1) value=current[start+row];
    else if(completed) {
        long long previous=counts[start+row]-(window-1-position);
        if(previous>=0) value=past[previous];
    }
    out[index*fields+column]=value;
}
extern "C" __global__ void gather_nna_windows(const real *current,const real *past,
    const long long *counts,const long long *completed,const long long *offsets,
    const long long *metadata,const long long *columns,real *out,
    int start,int rows,int window,int fields,int bars,int dependencies) {
    long long index=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    long long total=(long long)rows*window*fields;
    if(index>=total)return;
    int column=index%fields,position=(index/fields)%window,row=index/(fields*window);
    const long long *spec=metadata+columns[column]*4;
    long long dependency=spec[0],past_count=spec[1],past_offset=spec[2],group=spec[3];
    real value=NA;
    if(position==window-1)value=current[(long long)(start+row)*dependencies+dependency];
    else {
        long long previous=counts[group*bars+start+row]-(window-1-position);
        if(previous>=0){
            if(previous<past_count)value=past[past_offset+previous];
            else value=current[completed[offsets[group]+previous-past_count]*dependencies+dependency];
        }
    }
    out[index]=value;
}
'''
        self.score = compile_kernel(source, 'score_nna', device=device)
        self.window = compile_kernel(source, 'gather_nna_column', device=device)
        self.batch_window = (compile_kernel(source, 'gather_nna_windows', device=device) if any(
            getattr(model, '_research_inference', False) is True
            for requests in self.requests.values() for model in requests.values()) else None)

    def _research_inputs(self, prepared, symbol_index, symbol, code, window, groups, history):
        """Gather from existing rows and bounded tails, without copying histories."""
        from bisect import bisect_left
        from common import constants
        current = prepared.features[symbol_index]
        timestamps = prepared.timestamps
        unique, columns, updates, group_ids = {}, [], {}, {}
        pasts, metadata, counts, completions, offsets = [], [], [], [], []
        past_offset = completed_offset = 0
        first_counts = None
        for column, dependency in enumerate(self.bindings[symbol][code]):
            if dependency in unique:
                original, index = unique[dependency]
                columns.append(index)
                updates[column] = updates[original]
                continue
            index = len(unique)
            unique[dependency] = column, index
            columns.append(index)
            feature = self.dependencies[symbol][dependency]
            values = current[:,dependency]
            old_openings, old = history.get(column,((),values[:0]))
            openings, complete, indices, segments = groups[feature.interval]
            raw = feature.interval == constants.KLINTERVAL
            completed_openings = old_openings + (openings if raw else tuple(openings[index] for index in complete))
            group_key = feature.interval, old_openings
            if group_key not in group_ids:
                group_ids[group_key] = len(group_ids)
                if raw:
                    selected = torch.arange(len(timestamps),dtype=torch.int64,device=current.device)
                    group_counts = selected + len(old_openings)
                else:
                    selected = indices
                    values_by_row = []
                    for begin,end,opening in segments:
                        values_by_row.extend([bisect_left(completed_openings,opening)]*(end-begin))
                    group_counts = self.inputs._device_values(values_by_row,dtype=torch.int64)
                counts.append(group_counts)
                completions.append(selected)
                offsets.append(completed_offset)
                completed_offset += len(selected)
            group = group_ids[group_key]
            if first_counts is None:
                first_counts = counts[group]
            pasts.append(old)
            metadata.append((dependency,len(old_openings),past_offset,group))
            past_offset += len(old)
            keep = min(window-1,len(completed_openings))
            new_count = min(keep,len(completions[group]))
            tail = (values[-new_count:] if raw else values.index_select(0,completions[group][-new_count:])) if new_count else values[:0]
            remaining = keep-new_count
            retained = torch.cat((old[-remaining:],tail)) if remaining else tail.clone()
            updates[column] = (completed_openings[-keep:] if keep else (),retained)
        packed = (current.contiguous(),torch.cat(pasts),torch.stack(counts),torch.cat(completions),
                  self.inputs._device_values(offsets,dtype=torch.int64),
                  self.inputs._device_values(metadata,dtype=torch.int64),
                  self.inputs._device_values(columns,dtype=torch.int64))
        return packed,updates,first_counts

    def prepare(self, raw_by_symbol, *, should_stop = None, prepared = None):
        from common import auxiliaries, constants
        step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
        prepared = self.inputs.prepare(raw_by_symbol) if prepared is None else prepared
        timestamps, results, pending = prepared.timestamps, {}, {}
        inference_jobs = []
        output_bytes = sum(len(requests) for requests in self.requests.values()) * len(timestamps) * prepared.features.element_size()
        if self.retained_bytes + output_bytes + sum(value.numel()*value.element_size() for value in
                (prepared.prices, prepared.features)) > self.max_bytes // 2:
            raise MemoryError('Streaming NNA grouped inputs and scores exceed their retained memory budget')
        # Group openings and closing decisions are shared across every model.
        intervals = {feature.interval for features in self.dependencies.values() for feature in features}
        groups = {}
        for interval in intervals:
            if interval == constants.KLINTERVAL:
                # StreamingAnalysis already validated contiguous completed raw
                # bars. Their openings and completions are the input timestamps.
                groups[interval] = timestamps, None, None, None
                continue
            opening = auxiliaries.getNextIntervalTickTimestamp(interval, timestamps[0], nTicks=0)
            openings, complete, segments, start = [], [], [], 0
            while start < len(timestamps):
                ending = auxiliaries.getNextIntervalTickTimestamp(interval, opening, nTicks=1)
                stop = min(len(timestamps), (ending - timestamps[0]) // step)
                openings.extend([opening] * (stop - start))
                segments.append((start, stop, opening))
                if timestamps[stop - 1] + step == ending:
                    complete.append(stop - 1)
                start, opening = stop, ending
            openings = tuple(openings)
            indices = self.inputs._device_values(complete, dtype=torch.int64)
            groups[interval] = openings, complete, indices, segments
        for symbol_index, symbol in enumerate(prepared.symbols):
            results[symbol] = {}
            model_requests = {}
            for key, model in self.requests[symbol].items():
                model_requests.setdefault(key[0], (model, []))[1].append(key)
            for code, (model, score_keys) in model_requests.items():
                legacy = model.getInputs() is None
                window, fields = model.getNKlines(), 6 if legacy else len(model.getInputs())
                research = getattr(model, '_research_inference', False) is True
                capacity = (None if research else inference_batch_capacity(model,window,fields,
                    max_bytes=self.max_bytes,device=prepared.prices.device, batch_size=self.workload.get('nnaBatchSize', 128)))
                # Only one retained history per model, even for multiple scores.
                history_key = (symbol, code)
                history = self.history.get(history_key, {})
                vectors, updates, count_cache = [], {}, {}
                packed = first_counts = None
                if research:
                    packed,updates,first_counts = self._research_inputs(prepared,symbol_index,symbol,code,window,groups,history)
                for column, dependency in enumerate(() if research else self.bindings[symbol][code]):
                    feature = self.dependencies[symbol][dependency]
                    current = prepared.features[symbol_index, :, dependency]
                    openings, complete, indices, segments = groups[feature.interval]
                    past_openings, past = history.get(column, ((), current[:0]))
                    raw = feature.interval == constants.KLINTERVAL
                    completed_openings = past_openings + (openings if raw else tuple(openings[index] for index in complete))
                    completed_current = current if raw else current.index_select(0, indices)
                    completed = torch.cat((past, completed_current)) if len(past) else completed_current.contiguous()
                    # Strictly earlier groups exclude today's forming value,
                    # including when the current decision also closes its bar.
                    from bisect import bisect_left
                    count_key = (feature.interval, past_openings)
                    if count_key not in count_cache:
                        if raw:
                            count_cache[count_key] = torch.arange(len(past_openings),
                                len(past_openings) + len(timestamps), dtype=torch.int64, device=current.device)
                        else:
                            counts = []
                            for begin, end, opening in segments:
                                counts.extend([bisect_left(completed_openings, opening)] * (end - begin))
                            count_cache[count_key] = self.inputs._device_values(
                                counts, dtype = torch.int64)
                    counts = count_cache[count_key]
                    vectors.append((current.contiguous(), completed, counts))
                    keep = min(window - 1, len(completed_openings))
                    updates[column] = (completed_openings[-keep:] if keep else (),
                                       completed[-keep:].clone() if keep else completed[:0].clone())
                outputs = {key: torch.full((len(timestamps),),float('nan'),device=prepared.prices.device,
                                          dtype=torch.float64 if self.precision==64 else torch.float32)
                           for key in score_keys}
                def gather(start, stop, packed=packed, vectors=vectors, window=window,
                           fields=fields, legacy=legacy, first_counts=first_counts):
                    windows = prepared.features.new_empty((stop - start, window, fields))
                    if packed is not None:
                        self.batch_window(((stop-start)*window*fields+127)//128,128,
                            (*packed,windows,*(ctypes.c_int(value) for value in
                                (start,stop-start,window,fields,len(timestamps),prepared.features.shape[2]))))
                    else:
                        for column, (current, completed, counts) in enumerate(vectors):
                            self.window(((stop-start)*window + 127)//128, 128,
                                (current, completed, counts, windows,
                                 *(ctypes.c_int(value) for value in (start, stop-start, window,
                                                                   fields, column, len(completed)))))
                    if legacy:
                        counts = first_counts if packed is not None else vectors[0][2]
                        return windows, counts[start:stop]
                    return windows

                def consume(start, stop, predictions, valid, zero, outputs=outputs, legacy=legacy):
                    count = stop - start
                    for key, score_output in outputs.items():
                        _, alpha, beta = key
                        self.score((count + 127) // 128, 128, (predictions, valid, score_output, ctypes.c_int(count),
                            ctypes.c_int(start), ctypes.c_double(alpha), ctypes.c_int(beta)))
                        if legacy:
                            score_output[start:stop].masked_fill_(zero.to(torch.bool), 0.)
                inference_jobs.append(dict(model=model, count=len(timestamps), capacity=capacity,
                    device=prepared.prices.device, dtype=prepared.features.dtype, gather=gather, consume=consume,
                    resources=tuple(packed) if packed is not None else tuple(value for vector in vectors for value in vector),
                    history_key=history_key))
                results[symbol].update(outputs)
                # Advance the shared model history only after every score variant
                # has consumed this chunk using the original retained history.
                pending[history_key] = updates
        # Keep every symbol/model's history unchanged until all independent
        # windows have been gathered and all alpha/beta consumers are scored.
        owned = {value.data_ptr(): value for value in (prepared.prices, prepared.features)}
        for scores in results.values():
            owned.update((value.data_ptr(), value) for value in scores.values())
        for job in inference_jobs:
            owned.update((value.data_ptr(), value) for value in job['resources'])
        reserved = self.retained_bytes + sum(value.numel()*value.element_size() for value in owned.values())
        for job in inference_jobs:
            model = job['model']
            if getattr(model, '_research_inference', False) is True:
                job['capacity'] = inference_batch_capacity(model, model.getNKlines(),
                    6 if model.getInputs() is None else len(model.getInputs()), max_bytes=self.max_bytes,
                    device=prepared.prices.device, reserved_bytes=reserved, batch_size=self.workload.get('nnaBatchSize', 128))
            self.last_batch_capacity[job['history_key']] = job['capacity']
        from .nna_batch import infer_window_jobs
        infer_window_jobs(inference_jobs, should_stop=should_stop, infer=infer_windows,
                          infer_legacy=infer_legacy_windows)
        for history_key, updates in pending.items():
            self.history[history_key] = updates
        return results

    def score_key(self, feature):
        params = dict(feature.parameters)
        code = params['nnCode']
        if self.models[code].getInputs() is None:
            code = (code, feature.interval)
        return code, params.get('alpha', .5), params.get('beta', 2)

    def clear(self):
        self.inputs.clear()
        self.history.clear()
        self.last_batch_capacity.clear()
