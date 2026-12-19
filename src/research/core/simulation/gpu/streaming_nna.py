"""Bounded causal NNA input windows for chronological Research CUDA chunks."""
import ctypes
from pathlib import Path

import torch

from .analysis import _HEADER
from .nna import infer_windows
from .runtime import compile_kernel
from .strategy_registry import FeatureSpec


def _dependencies(features_by_symbol, models, analysis_parameters):
    from common.neural_networks.features import validateInputs, _fieldIndexes
    dependencies, bindings, requests = {}, {}, {}
    for symbol, features in features_by_symbol.items():
        selected, columns, scores = [], {}, {}
        for feature in features:
            if feature.source != 'indicator' or feature.analysis != 'NNA':
                continue
            params = dict(feature.parameters)
            code = params.get('nnCode')
            model = models.get(code)
            if model is None:
                raise ValueError('GPU NNA model is unavailable: ' + str(code))
            inputs = model.getInputs()
            if inputs is None:
                raise ValueError('GPU NNA requires formatVersion 2 feature metadata')
            validateInputs(inputs, 'combined')
            if model.getNKlines() < 1 or not inputs:
                raise ValueError('GPU NNA requires positive window and input counts')
            alpha, beta = params.get('alpha', .5), params.get('beta', 2)
            if type(alpha) not in (int, float) or not .01 <= alpha <= 1 or type(beta) is not int or not 2 <= beta <= 20:
                raise ValueError('Invalid GPU NNA alpha or beta')
            scores[(code, alpha, beta)] = model
            if code in columns:
                continue
            columns[code] = []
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
                columns[code].append(len(selected))
                selected.append(FeatureSpec('nna_' + str(len(selected)), interval, source, field,
                                            analysis, parameters, closed = False))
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
                 models = None, precision = 64, device = 'cuda', max_bytes = 512 * 1024 * 1024):
        from .streaming import StreamingAnalysis
        if torch.device(device).type != 'cuda':
            raise ValueError('Streaming NNA requires CUDA; CPU fallback is disabled')
        self.dependencies, self.bindings, self.requests = _dependencies(
            features_by_symbol, models or {}, analysis_parameters or {})
        self.models, self.precision, self.max_bytes = models or {}, precision, max_bytes
        for symbol, requests in self.requests.items():
            if any(torch.device(model.getDevice()).type != 'cuda' for model in requests.values()):
                raise ValueError('GPU NNA model must be loaded on CUDA')
        retained = sum((model.getNKlines() - 1) * len(model.getInputs()) * (precision // 8)
                       for requests in self.requests.values()
                       for model in {key[0]: model for key, model in requests.items()}.values())
        if retained * 3 > max_bytes // 2:
            raise MemoryError('Streaming NNA retained windows exceed the memory budget')
        self.inputs = StreamingAnalysis(precisions, self.dependencies, precision = precision,
                                       device = device, max_bytes = max_bytes // 2)
        self.history = {}
        path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis/neural_network_analysis/analysis.cu'
        source = ('typedef ' + ('double' if precision == 64 else 'float') + ' real;\n' +
                  'typedef ' + ('double' if precision == 64 else 'float') + ' score_type;\n' +
                  _HEADER + path.read_text(encoding = 'utf-8'))
        self.score = compile_kernel(source, 'score_nna', device = device)

    def prepare(self, raw_by_symbol, *, should_stop = None):
        from common import auxiliaries
        prepared = self.inputs.prepare(raw_by_symbol)
        timestamps, results, pending = prepared.timestamps, {}, {}
        # Group openings and closing decisions are shared across every model.
        intervals = {feature.interval for features in self.dependencies.values() for feature in features}
        groups = {}
        for interval in intervals:
            openings = tuple(auxiliaries.getNextIntervalTickTimestamp(interval, stamp, nTicks = 0)
                             for stamp in timestamps)
            complete = [index for index, (stamp, opening) in enumerate(zip(timestamps, openings))
                        if stamp + 60 == auxiliaries.getNextIntervalTickTimestamp(interval, opening, nTicks = 1)]
            groups[interval] = openings, complete
        for symbol_index, symbol in enumerate(prepared.symbols):
            results[symbol] = {}
            model_requests = {}
            for key, model in self.requests[symbol].items():
                model_requests.setdefault(key[0], (model, []))[1].append(key)
            for code, (model, score_keys) in model_requests.items():
                window, fields = model.getNKlines(), len(model.getInputs())
                capacity = min(128, min(16 * 1024 * 1024, self.max_bytes // 8) // (window * fields * 24 + 8))
                if capacity < 1:
                    raise MemoryError('GPU NNA window exceeds batch memory budget')
                # Only one retained history per model, even for multiple scores.
                history_key = (symbol, code)
                history = self.history.get(history_key, {})
                vectors, updates, count_cache = [], {}, {}
                for column, dependency in enumerate(self.bindings[symbol][code]):
                    feature = self.dependencies[symbol][dependency]
                    current = prepared.features[symbol_index, :, dependency]
                    openings, complete = groups[feature.interval]
                    past_openings, past = history.get(column, ((), current[:0]))
                    completed_openings = past_openings + tuple(openings[index] for index in complete)
                    completed = torch.cat((past, current[complete]))
                    # Strictly earlier groups exclude today's forming value,
                    # including when the current decision also closes its bar.
                    from bisect import bisect_left
                    count_key = (feature.interval, past_openings)
                    if count_key not in count_cache:
                        count_cache[count_key] = current.new_tensor(
                            [bisect_left(completed_openings, opening) for opening in openings], dtype = torch.int64)
                    counts = count_cache[count_key]
                    vectors.append((current, completed, counts))
                    keep = min(window - 1, len(completed_openings))
                    updates[column] = (completed_openings[-keep:] if keep else (),
                                       completed[-keep:].clone() if keep else completed[:0].clone())
                outputs = {key: prepared.prices.new_full((len(timestamps),), float('nan'))
                           for key in score_keys}
                output = outputs[score_keys[0]]
                offsets = torch.arange(window - 1, 0, -1, device = output.device)
                for start in range(0, len(timestamps), capacity):
                    if should_stop is not None and should_stop():
                        from ...optimization.parameter_optimizer import OptimizationCancelled
                        raise OptimizationCancelled()
                    stop = min(len(timestamps), start + capacity)
                    windows = output.new_full((stop - start, window, fields), float('nan'))
                    for column, (current, completed, counts) in enumerate(vectors):
                        if window > 1 and len(completed):
                            positions = counts[start:stop, None] - offsets[None, :]
                            windows[:, :-1, column] = completed[positions.clamp(min = 0)].masked_fill(positions < 0, float('nan'))
                        windows[:, -1, column] = current[start:stop]
                    predictions, valid = infer_windows(model, windows)
                    count = stop - start
                    for key, score_output in outputs.items():
                        _, alpha, beta = key
                        self.score((count + 127) // 128, 128, (predictions, valid, score_output, ctypes.c_int(count),
                            ctypes.c_int(start), ctypes.c_double(alpha), ctypes.c_int(beta)))
                results[symbol].update(outputs)
                # Advance the shared model history only after every score variant
                # has consumed this chunk using the original retained history.
                pending[history_key] = updates
        for history_key, updates in pending.items():
            self.history[history_key] = updates
        return results

    def clear(self):
        self.inputs.clear()
        self.history.clear()
