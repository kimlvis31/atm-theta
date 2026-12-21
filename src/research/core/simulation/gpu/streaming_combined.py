"""Research CUDA values driven by the established causal combined scheduler."""
from copy import deepcopy
import ctypes
import threading
from pathlib import Path

import torch

from .analysis import _HEADER, _TABLE_COLUMNS
from .nna import infer_windows
from .pipeline import PreparedAnalysis
from .plugins import get_plugin
from .runtime import compile_kernel
from .strategy_registry import FeatureSpec


class GPURow:
    """Immutable CUDA observation; scheduler comparisons transfer only a flag."""
    def __init__(self, fields, values, *, previous = None, equal = None):
        self.fields, self.values = tuple(fields), values
        self._snapshot_values = values
        self._token = object()
        self._version = None if values.is_inference() else values._version
        self._previous = None if previous is None else previous._token
        self._equal = equal

    def __getitem__(self, field):
        return self.values[self.fields.index(field)]

    def __deepcopy__(self, memo):
        return self

    def __eq__(self, other):
        if not isinstance(other, GPURow) or self.fields != other.fields:
            return False
        # Only the exact adjacent pair measured before scheduling may use its
        # cached flag. In-place callback changes invalidate it on either side;
        # arbitrary/nonadjacent comparisons retain the original CUDA reduction.
        if (self._version is not None and other._version is not None and
                self.values is self._snapshot_values and other.values is other._snapshot_values and
                self.values._version == self._version and other.values._version == other._version):
            if self._previous is other._token and self._equal is not None:
                return self._equal
            if other._previous is self._token and other._equal is not None:
                return other._equal
        return bool(((self.values == other.values) | (torch.isnan(self.values) & torch.isnan(other.values))).all())


class CombinedStreamingAnalysis:
    """Use the existing dirty/ready/deadline scheduler with CUDA-only producers.

    Only scheduling metadata and equality flags are evaluated on the host.
    Indicator generation, registered combined callbacks and NNA inference consume
    CUDA tensors. Input snapshots remain immutable through pending deadlines.
    """
    def __init__(self, precisions, features_by_symbol, *, configuration, registry,
                 models=None, analysis_parameters=None, precision=64, device='cuda',
                 max_bytes=None, include_depth=False, prediction_cache=None, callback_cache=None,
                 parallelism=1,streams=None,engine_precision=None):
        from common.market_analysis.combined_analysis import CombinedAnalysis
        from common.neural_networks.features import _fieldIndexes, validateInputs
        from .streaming import StreamingAnalysis
        from .market_memory import resolve_memory_budget
        from .precision import effective_analysis_precision
        precision = effective_analysis_precision(precision)
        max_bytes = resolve_memory_budget(max_bytes,device)
        self.features, self.engines, self.series, self.bindings = features_by_symbol, {}, {}, {}
        self.device, self.precision = torch.device(device), precision
        self.engine_precision = engine_precision
        self.dtype = torch.float64 if precision == 64 else torch.float32
        self.models, self.max_bytes = models or {}, max_bytes
        self.prediction_cache = prediction_cache
        self.parallelism = min(2,parallelism)
        self._streams = tuple(streams) if streams is not None else ()
        if any(stream.device.type != 'cuda' or (self.device.index is not None and stream.device != self.device)
               for stream in self._streams):
            raise ValueError('Combined preparation streams must use its CUDA device.')
        self._prepare_lock = threading.Lock()
        self._prepare_ready = None
        analysis_parameters = analysis_parameters or {}
        selected, self.ordinary = {}, {}
        self._score = None
        for symbol, features in features_by_symbol.items():
            configured = deepcopy(configuration.get(symbol, {}))
            ordinary = [feature for feature in features if feature.source != 'combined']
            self.ordinary[symbol] = len(ordinary)
            modules, fields, original_nna = {}, {}, set()
            for code, settings in configured.items():
                kind = settings.get('analysisType')
                if kind == 'NNA':
                    model = self.models.get(settings.get('nnCode'))
                    if model is None or model.getAnalysisScope() != 'combined' or model.getInputs() is None:
                        raise ValueError('Combined GPU NNA requires a combined version 2 CUDA model: ' + code)
                    if torch.device(model.getDevice()).type != 'cuda':
                        raise ValueError('Combined GPU NNA model must be on CUDA')
                    validateInputs(model.getInputs(), 'combined')
                    settings['dependencies'] = [{**item, 'referenceLength': model.getNKlines()} for item in model.getInputs()]
                    settings['minInterval'] = model.getMinInterval()
                    settings['analysisType'] = '_GPU_NNA_' + code
                    settings['params'] = {}
                    original_nna.add(code)
                    fields[code] = ('NNA',)
                    callback = self._nna_callback(model, configuration[symbol][code], symbol=symbol, code=code)
                else:
                    descriptor = registry.combined.get(kind)
                    if descriptor is None:
                        raise ValueError('No registered GPU combined callback for ' + str(kind))
                    fields[code], callback = descriptor.fields, descriptor.generate
                checked = self._checked(callback, fields[code])
                if callback_cache is not None:
                    checked = self._cached_callback(checked,callback_cache,symbol,code)
                    # Multiple configured codes may use the same producer type;
                    # their dependency/settings namespaces must stay distinct.
                    if kind != 'NNA':
                        settings['analysisType'] = '_GPU_CACHED_' + code
                modules[settings['analysisType']] = {'FN_GENERATE': checked}
            for code, settings in configured.items():
                for dependency in settings.get('dependencies', ()):
                    if dependency.get('source') == 'combined' and dependency.get('target') in original_nna:
                        raise ValueError('Combined analyses cannot depend on another combined NNA')
                if code in original_nna:
                    model = self.models[configuration[symbol][code]['nnCode']]
                    if model.getNKlines() * len(model.getInputs()) * 24 > max_bytes // 8:
                        raise MemoryError('Combined GPU NNA window exceeds its memory budget')
                    for item in model.getInputs():
                        source, target, field = item['source'], item['target'], item['field']
                        if source == 'combined':
                            valid = target in fields and field in fields[target]
                        elif source in ('raw', 'aggregated'):
                            valid = _fieldIndexes(target)[field.upper()] < _TABLE_COLUMNS[target]
                        else:
                            valid = field in get_plugin(target.split('_')[0]).FIELDS
                        if not valid:
                            raise ValueError('Unsupported combined GPU NNA input field: ' + str(field))
            engine = CombinedAnalysis(configured, analysis_parameters.get(symbol, {}), {}, modules)
            self.engines[symbol], self.series[symbol], self.bindings[symbol] = engine, {}, {}
            for feature in features:
                if feature.source == 'combined':
                    if feature.analysis not in fields or feature.field not in fields[feature.analysis]:
                        raise ValueError('Unknown combined CUDA strategy field: ' + str(feature.analysis) + '.' + str(feature.field))
            for key, dependency in engine._dataDependencies.items():
                source, target = dependency['source'], dependency['target']
                interval = 0 if source == 'raw' else dependency['intervalID']
                analysis, parameters = None, ()
                if source == 'analysis':
                    analysis = target.split('_')[0]
                    parameters = tuple(analysis_parameters[symbol][interval][target].items())
                    names = get_plugin(analysis).FIELDS
                    selected_source = 'indicator'
                else:
                    names = tuple(range(_TABLE_COLUMNS[target]))
                    selected_source = target
                columns = []
                for field in names:
                    columns.append(len(ordinary))
                    ordinary.append(FeatureSpec('_combined_' + str(len(ordinary)), interval,
                        selected_source, field, analysis, parameters, closed=False))
                self.bindings[symbol][key] = (dependency, names, tuple(columns))
            retained = sum(dependency['referenceLength'] * len(names) for dependency, names, _ in self.bindings[symbol].values())
            retained += sum(engine._keep[code] * len(fields[code]) for code in fields)
            if retained * (8 if precision == 64 else 4) * 3 > max_bytes // 2:
                raise MemoryError('Combined CUDA retained histories exceed their memory budget')
            selected[symbol] = tuple(ordinary)
        # PreparedAnalysis requires a common width, including dependency-only columns.
        width = max(map(len, selected.values()))
        for symbol, features in selected.items():
            selected[symbol] += tuple(FeatureSpec('_combined_padding_' + str(index), 0,
                'timestamp', 0, closed=False) for index in range(len(features), width))
        self.inputs = StreamingAnalysis(precisions, selected, models=self.models,
            analysis_parameters=analysis_parameters, precision=precision, device=device,
            max_bytes=max_bytes, include_depth=include_depth,engine_precision=engine_precision)

    @staticmethod
    def _cached_callback(callback, cache, symbol, code):
        def generate(**kwargs):
            timestamp = kwargs['timestamp']
            cached = cache(symbol,code,timestamp)
            if cached is not None:
                return cached
            output = callback(**kwargs)
            cache(symbol,code,timestamp,output)
            return output
        return generate

    def _checked(self, callback, fields):
        def generate(**kwargs):
            result = callback(**kwargs)
            if not isinstance(result, dict) or set(result) != set(fields):
                raise ValueError('GPU combined callback must return its declared fields')
            tensors = []
            for field, value in result.items():
                if value is None:
                    continue
                elif not isinstance(value, torch.Tensor) or not value.is_cuda or value.numel() != 1 or value.dtype != self.dtype:
                    raise ValueError('GPU combined output must be a scalar CUDA tensor in the selected precision')
                else:
                    tensors.append((field, value.reshape(())))
            checked = dict.fromkeys(result)
            if len(tensors) == 1:
                missing = [bool(torch.isnan(tensors[0][1]))]
            elif tensors:
                missing = torch.isnan(torch.stack([value for _, value in tensors])).cpu().tolist()
            else:
                missing = ()
            for (field, value), invalid in zip(tensors, missing):
                checked[field] = None if invalid else value.clone()
            return checked
        return generate

    def _prepare_rows(self, prepared):
        """Stage exact adjacent comparisons once, keeping row snapshots owned."""
        values, pending, flags = {}, [], []
        for symbol_index, symbol in enumerate(prepared.symbols):
            values[symbol] = {}
            for key, (dependency, names, columns) in self.bindings[symbol].items():
                # These columns were appended as one consecutive module block.
                block = prepared.features[symbol_index, :, columns[0]:columns[-1] + 1]
                values[symbol][key] = block, None
                interval = 0 if dependency['source'] == 'raw' else dependency['intervalID']
                if interval == 0 or len(prepared.timestamps) < 2 or block.is_inference():
                    continue
                adjacent = ((block[1:] == block[:-1]) |
                    (torch.isnan(block[1:]) & torch.isnan(block[:-1]))).all(dim=1)
                history = self.series[symbol].get(key, {})
                previous = history[max(history)] if history else None
                first = adjacent.new_zeros(1)
                if previous is not None:
                    before = previous.values
                    first = ((block[:1] == before) | (torch.isnan(block[:1]) & torch.isnan(before))).all(dim=1)
                flags.append(torch.cat((first, adjacent)))
                pending.append((symbol, key))
        if flags:
            comparisons = torch.stack(flags).cpu().tolist()
            for (symbol, key), equal in zip(pending, comparisons):
                values[symbol][key] = values[symbol][key][0], equal
        return values

    def _nna_callback(self, model, settings, *, symbol=None, code=None):
        alpha, beta = settings.get('alpha', .5), settings.get('beta', 2)
        if type(alpha) not in (int, float) or not .01 <= alpha <= 1 or type(beta) is not int or not 2 <= beta <= 20:
            raise ValueError('Invalid GPU NNA alpha or beta')
        if self._score is None:
            path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis/neural_network_analysis/analysis.cu'
            kind = 'double' if self.precision == 64 else 'float'
            source = 'typedef ' + kind + ' real;\ntypedef ' + kind + ' score_type;\n' + _HEADER + path.read_text(encoding='utf-8')
            self._score = compile_kernel(source, 'score_nna', device=self.device)
        def generate(timestamp, dataRaw, dataAggregated, dataCombined):
            from common.neural_networks.features import _fieldIndexes
            columns = []
            for spec in model.getInputs():
                source, target, field = spec['source'], spec['target'], spec['field']
                if source == 'combined':
                    history, index = dataCombined[target], field
                elif source == 'raw':
                    history, index = dataRaw[target], _fieldIndexes(target)[field.upper()]
                else:
                    history = dataAggregated[spec['intervalID']][target]
                    index = _fieldIndexes(target)[field.upper()] if source == 'aggregated' else field
                values = [row[index] for row in history.values()]
                if any(value is None for value in values):
                    return {'NNA': None}
                columns.append(torch.stack(values))
            cached = self.prediction_cache(symbol,code,timestamp) if self.prediction_cache is not None else None
            if cached is None:
                windows = torch.stack(columns, dim=-1).unsqueeze(0)
                predictions, valid = infer_windows(model, windows)
                if self.prediction_cache is not None:
                    self.prediction_cache(symbol,code,timestamp,(predictions,valid))
            else:
                predictions, valid = cached
            output = torch.empty(1,dtype=self.dtype,device=self.device)
            self._score(1, 1, (predictions, valid, output, ctypes.c_int(1), ctypes.c_int(0),
                              ctypes.c_double(alpha), ctypes.c_int(beta)))
            return {'NNA': output[0]}
        return generate

    def prepare(self, raw_by_symbol, *, should_stop=None):
        if not self._prepare_lock.acquire(blocking=False):
            raise RuntimeError('Combined preparation cannot run concurrent or recursive calls.')
        try:
            caller = torch.cuda.current_stream(self.device)
            if self._prepare_ready is not None:
                caller.wait_event(self._prepare_ready)
            try:
                output = self._prepare(raw_by_symbol,should_stop=should_stop)
            except BaseException as error:
                try:
                    caller.synchronize()
                except Exception as cleanup_error:
                    if hasattr(error,'add_note'):
                        error.add_note('Combined caller stream cleanup failed: '+str(cleanup_error))
                raise
            if self._prepare_ready is None:
                self._prepare_ready = torch.cuda.Event()
            self._prepare_ready.record(caller)
            return output
        finally:
            self._prepare_lock.release()

    def _prepare(self, raw_by_symbol, *, should_stop=None):
        from common import auxiliaries, constants
        def check_stop():
            if should_stop is not None and should_stop():
                from ...optimization.parameter_optimizer import OptimizationCancelled
                raise OptimizationCancelled()
        check_stop()
        prepared = self.inputs.prepare(raw_by_symbol)
        check_stop()
        step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
        prepared_rows = self._prepare_rows(prepared)
        outputs = []
        caller = torch.cuda.current_stream(self.device)
        if self.parallelism>1 and not self._streams:
            self._streams = tuple(torch.cuda.Stream(device=prepared.prices.device) for _ in range(2))
        if any(stream.device != prepared.prices.device for stream in self._streams):
            raise ValueError('Combined preparation cannot change its CUDA stream device.')
        streams = self._streams[:min(self.parallelism,len(prepared.symbols))] if self.parallelism>1 else ()
        from contextlib import nullcontext
        try:
            for stream in streams:
                stream.wait_stream(caller)
                prepared.features.record_stream(stream)
                prepared.prices.record_stream(stream)
            for symbol_index,symbol in enumerate(prepared.symbols):
                stream = streams[symbol_index%len(streams)] if streams else None
                with torch.cuda.stream(stream) if stream is not None else nullcontext():
                    outputs.append(self._prepare_symbol(prepared,prepared_rows,symbol_index,symbol,step,check_stop))
            for stream in streams:
                caller.wait_stream(stream)
            for output in outputs:
                output.record_stream(caller)
            result = PreparedAnalysis(prepared.symbols,prepared.timestamps,prepared.prices,torch.stack(outputs))
            result.depth = self.inputs.depth
            return result
        except BaseException as error:
            for stream in streams:
                try:
                    stream.synchronize()
                except Exception as cleanup_error:
                    if hasattr(error,'add_note'):
                        error.add_note('Combined symbol stream cleanup failed: '+str(cleanup_error))
            raise

    def _prepare_symbol(self,prepared,prepared_rows,symbol_index,symbol,step,check_stop):
        from common import auxiliaries, constants
        # Preserve the original chronological scheduler within each symbol.
        engine, histories = self.engines[symbol], self.series[symbol]
        combined = {index:[] for index,feature in enumerate(self.features[symbol]) if feature.source == 'combined'}
        for row,timestamp in enumerate(prepared.timestamps):
            check_stop()
            engine.advanceBefore(timestamp+step,returnSnapshot=False)
            if engine.errors:
                raise ValueError('GPU combined analysis failed: '+repr(engine.errors))
            raw,aggregated = {},{}
            for key,(dependency,names,columns) in self.bindings[symbol].items():
                source,target = dependency['source'],dependency['target']
                interval = 0 if source == 'raw' else dependency['intervalID']
                opening = timestamp if interval == constants.KLINTERVAL else auxiliaries.getNextIntervalTickTimestamp(interval,timestamp,nTicks=0)
                history = histories.setdefault(key,{})
                previous = history[max(history)] if history else None
                block,comparisons = prepared_rows[symbol][key]
                equal = None if comparisons is None else comparisons[row]
                if (equal and history.get(opening) is previous and previous is not None and previous._version is not None and
                        previous.values is previous._snapshot_values and previous.values._version == previous._version):
                    # Snapshots are shared only within this same candle opening.
                    value = previous
                else:
                    value = GPURow(names,block[row].clone(),previous=previous,equal=equal)
                history[opening] = value
                while len(history)>dependency['referenceLength']:
                    del history[min(history)]
                if source == 'raw':
                    raw[target] = history
                else:
                    aggregated.setdefault(interval,{})[target] = history
            values = engine.update(timestamp,timestamp+step,raw,aggregated)
            if engine.errors:
                raise ValueError('GPU combined analysis failed: '+repr(engine.errors))
            for index in combined:
                feature = self.features[symbol][index]
                value = values.get('combined_'+feature.analysis+'_'+feature.field)
                combined[index].append(torch.full((),float('nan'),dtype=self.dtype,device=self.device) if value is None else value)
        ordinary_index,columns = 0,[]
        for index,feature in enumerate(self.features[symbol]):
            if feature.source == 'combined':
                columns.append(torch.stack(combined[index]))
            else:
                columns.append(prepared.features[symbol_index,:,ordinary_index])
                ordinary_index += 1
        return torch.stack(columns,dim=-1) if columns else torch.empty((len(prepared.timestamps),0),dtype=self.dtype,device=self.device)

    def clear(self):
        self.inputs.clear()
        self.engines.clear()
        self.series.clear()
