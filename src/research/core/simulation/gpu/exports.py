"""Export CUDA analysis results using the existing on-disk column schema.

The CPU only formats returned scalar results. Forming higher intervals are
computed from prefix histories so later raw rows never enter an earlier export.
"""
import math

import torch

from .analysis import AnalysisCache, _PACKAGES
from .pipeline import _aggregate_cuda


def build_exports(raw_by_symbol, precisions, configurations, *, max_bytes, models = None):
    from common import auxiliaries, constants
    from common.market_analysis import analyzers

    widths = {'kline': 11, 'depth': 14, 'aggTrade': 8, 'metric': 5}
    tick = auxiliaries.getNextIntervalTickTimestamp
    exports = {}
    for symbol, raw in raw_by_symbol.items():
        configuration = configurations[symbol]
        if configuration.get('combined'):
            raise ValueError('CUDA analysis export does not support combined analysis; use CPU mode')
        parameters = configuration['analysisParams']
        pairs = configuration['analysisToProcess_sorted']
        for interval, entries in pairs.items():
            for analysis_type, code in entries:
                if analysis_type not in _PACKAGES and analysis_type != 'NNA':
                    raise ValueError('CUDA analysis export does not support ' + analysis_type + '; use CPU mode')
        timestamps = tuple(sorted(raw['kline']))
        estimate = len(timestamps) * (sum(widths.values()) + 64) * 8
        if estimate > max_bytes // 2:
            raise MemoryError('CUDA analysis export exceeds the available memory budget')
        tables = {name: torch.tensor([[float('nan') if value is None else value
                    for value in raw[name][timestamp][:width]] for timestamp in timestamps],
                    dtype = torch.float64, device = 'cuda') for name, width in widths.items()}
        sources = {name: torch.tensor([raw[name][timestamp][width + 1] for timestamp in timestamps],
                    dtype = torch.int64, device = 'cuda') for name, width in widths.items()}
        base_cache = AnalysisCache({constants.KLINTERVAL: tables}, precisions[symbol],
                                  precision = 64, max_bytes = max_bytes // 4)
        nna_values = {}
        nna_context = None
        if any(analysis_type == 'NNA' for entries in pairs.values() for analysis_type, _ in entries):
            from .pipeline import prepare_market
            from .strategy_registry import FeatureSpec
            from .nna import precompute_market_nna
            nna_context = prepare_market({symbol: raw}, {symbol: precisions[symbol]},
                (FeatureSpec('timestamp', 0, 'timestamp', 0, closed = False),), precision = 64,
                max_bytes = max_bytes, analysis_parameters = {symbol: parameters}, models = models)
            try:
                for interval, entries in pairs.items():
                    for analysis_type, code in entries:
                        if analysis_type == 'NNA':
                            nna_values[(interval, code)] = precompute_market_nna(nna_context, symbol, parameters[interval][code])['NNA'].cpu().tolist()
            finally:
                nna_context.clear()
        base_values = {}
        for analysis_type, code in pairs.get(constants.KLINTERVAL, ()):
            if analysis_type == 'NNA':
                base_values[code] = {'NNA': nna_values[(constants.KLINTERVAL, code)]}
                continue
            result = base_cache.get(constants.KLINTERVAL, analysis_type, parameters[constants.KLINTERVAL][code])
            base_values[code] = {field: vector.detach().cpu().tolist() for field, vector in result.items()}
        rows = []
        keys = None
        for index, timestamp in enumerate(timestamps):
            aggregated_results = {}
            for interval, entries in pairs.items():
                aggregated_results[interval] = {}
                if not entries:
                    continue
                opening = tick(intervalID = interval, timestamp = timestamp, nTicks = 0)
                aggregated_results[interval] = {}
                if interval == constants.KLINTERVAL:
                    current = {code: {field: values[index] for field, values in fields.items()}
                               for code, fields in base_values.items()}
                else:
                    groups = []
                    first = tick(intervalID = interval, timestamp = timestamps[0], nTicks = 0)
                    while first <= opening:
                        ending = tick(intervalID = interval, timestamp = first, nTicks = 1)
                        groups.append((max(0, (first - timestamps[0]) // 60),
                                       min(index + 1, (ending - timestamps[0]) // 60), first, ending - 1))
                        first = ending
                    bounds = torch.tensor(groups, dtype = torch.int64, device = 'cuda')
                    market = {name: _aggregate_cuda(table, sources[name], bounds, name, precisions[symbol])
                              for name, table in tables.items()}
                    cache = AnalysisCache({interval: market}, precisions[symbol], precision = 64,
                                          max_bytes = max_bytes // 4)
                    current = {}
                    for analysis_type, code in entries:
                        if analysis_type == 'NNA':
                            current[code] = {'NNA': nna_values[(interval, code)][index]}
                            continue
                        values = cache.get(interval, analysis_type, parameters[interval][code])
                        current[code] = {field: vector[-1].item() for field, vector in values.items()}
                    cache.clear()
                for analysis_type, code in entries:
                    values = {field: None if isinstance(value, float) and math.isnan(value) else value
                              for field, value in current[code].items()}
                    if analysis_type == 'IVP':
                        values['volumePriceLevelProfile_NearBoundaries'] = [values[f'NB{index}'] for index in range(10)]
                    if analysis_type == 'SWING':
                        values['SWINGS'] = [] if values['LSTIMESTAMP'] is None else [
                            (values['LSTIMESTAMP'], values['LSPRICE'], values['LSTYPE'])]
                    aggregated_results[interval][code] = {opening: values}
            linearized = analyzers.linearizeAnalysis(raw, aggregated_results, pairs, timestamp)
            if keys is None:
                keys = tuple(sorted(linearized))
            rows.append(tuple(linearized[key] for key in keys))
        exports[symbol] = {'indexIdentifier': {key: index for index, key in enumerate(keys or ())},
                           'linearizedAnalysisKeys': keys or (), 'data': rows}
        base_cache.clear()
        del tables, sources, base_values
    return exports
