"""Research CUDA values driven by the established causal combined scheduler."""
from copy import deepcopy
import ctypes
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
                 max_bytes=512 * 1024 * 1024, include_depth=False):
        from common.market_analysis.combined_analysis import CombinedAnalysis
        from common.neural_networks.features import _fieldIndexes, validateInputs
        from .streaming import StreamingAnalysis
        self.features, self.engines, self.series, self.bindings = features_by_symbol, {}, {}, {}
        self.device, self.precision = torch.device(device), precision
        self.dtype = torch.float64 if precision == 64 else torch.float32
        self.models, self.max_bytes = models or {}, max_bytes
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
                    callback = self._nna_callback(model, configuration[symbol][code])
                else:
                    descriptor = registry.combined.get(kind)
                    if descriptor is None:
                        raise ValueError('No registered GPU combined callback for ' + str(kind))
                    fields[code], callback = descriptor.fields, descriptor.generate
                modules[settings['analysisType']] = {'FN_GENERATE': self._checked(callback, fields[code])}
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
            max_bytes=max_bytes, include_depth=include_depth)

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

    def _nna_callback(self, model, settings):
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
            windows = torch.stack(columns, dim=-1).unsqueeze(0)
            predictions, valid = infer_windows(model, windows)
            output = windows.new_empty(1)
            self._score(1, 1, (predictions, valid, output, ctypes.c_int(1), ctypes.c_int(0),
                              ctypes.c_double(alpha), ctypes.c_int(beta)))
            return {'NNA': output[0]}
        return generate

    def prepare(self, raw_by_symbol, *, should_stop=None):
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
        for symbol_index, symbol in enumerate(prepared.symbols):
            engine, histories = self.engines[symbol], self.series[symbol]
            combined = {index: [] for index, feature in enumerate(self.features[symbol]) if feature.source == 'combined'}
            for row, timestamp in enumerate(prepared.timestamps):
                check_stop()
                engine.advanceBefore(timestamp + step, returnSnapshot=False)
                if engine.errors:
                    raise ValueError('GPU combined analysis failed: ' + repr(engine.errors))
                raw, aggregated = {}, {}
                for key, (dependency, names, columns) in self.bindings[symbol].items():
                    source, target = dependency['source'], dependency['target']
                    interval = 0 if source == 'raw' else dependency['intervalID']
                    opening = timestamp if interval == constants.KLINTERVAL else auxiliaries.getNextIntervalTickTimestamp(interval, timestamp, nTicks=0)
                    history = histories.setdefault(key, {})
                    previous = history[max(history)] if history else None
                    block, comparisons = prepared_rows[symbol][key]
                    equal = None if comparisons is None else comparisons[row]
                    if (equal and history.get(opening) is previous and previous is not None and previous._version is not None and
                            previous.values is previous._snapshot_values and previous.values._version == previous._version):
                        # Reuse only this opening's unchanged snapshot. Sharing a
                        # row across different openings would change aliasing.
                        value = previous
                    else:
                        value = GPURow(names, block[row].clone(), previous=previous, equal=equal)
                    history[opening] = value
                    while len(history) > dependency['referenceLength']:
                        del history[min(history)]
                    if source == 'raw':
                        raw[target] = history
                    else:
                        aggregated.setdefault(interval, {})[target] = history
                values = engine.update(timestamp, timestamp + step, raw, aggregated)
                if engine.errors:
                    raise ValueError('GPU combined analysis failed: ' + repr(engine.errors))
                for index in combined:
                    feature = self.features[symbol][index]
                    value = values.get('combined_' + feature.analysis + '_' + feature.field)
                    combined[index].append(prepared.prices.new_full((), float('nan')) if value is None else value)
            ordinary_index, columns = 0, []
            for index, feature in enumerate(self.features[symbol]):
                if feature.source == 'combined':
                    columns.append(torch.stack(combined[index]))
                else:
                    columns.append(prepared.features[symbol_index, :, ordinary_index])
                    ordinary_index += 1
            outputs.append(torch.stack(columns, dim=-1) if columns else prepared.prices.new_empty((len(prepared.timestamps), 0)))
        result = PreparedAnalysis(prepared.symbols, prepared.timestamps, prepared.prices, torch.stack(outputs))
        result.depth = self.inputs.depth
        return result

    def clear(self):
        self.inputs.clear()
        self.engines.clear()
        self.series.clear()
