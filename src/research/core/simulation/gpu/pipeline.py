"""Canonical raw aggregation and causal CUDA feature alignment."""
from dataclasses import dataclass

import torch

from .analysis import AnalysisCache, _REQUIRED


@dataclass
class PreparedAnalysis:
    symbols: tuple
    timestamps: tuple
    prices: object
    features: object


def build_analysis(raw_by_symbol, precisions, features, *, simulation_interval = 0,
                   precision = 64, device = 'cuda', max_bytes = 512 * 1024 * 1024):
    """Build [symbol, decision bar, OHLC/feature] CUDA inputs.

    Decisions occur at the raw simulation bar close. Higher interval indicators
    reference only their completed bars. Missing completed history stays NaN.
    Raw dictionaries must contain identical aligned timestamps for every table.
    """
    from common import auxiliaries, constants
    from common.market_data import aggregators

    if precision not in (32, 64) or max_bytes <= 0:
        raise ValueError('Invalid arithmetic precision or memory budget')
    if simulation_interval != constants.KLINTERVAL:
        raise NotImplementedError('Simulation currently requires the canonical raw interval')
    if not raw_by_symbol:
        raise ValueError('At least one symbol is required')
    if any(feature.source == 'indicator' and not feature.closed for feature in features):
        raise NotImplementedError('Forming interval indicators require prefix histories and are unsupported')
    symbols = tuple(raw_by_symbol)
    timestamps = tuple(sorted(raw_by_symbol[symbols[0]]['kline']))
    if not timestamps:
        raise ValueError('Raw history is empty')
    intervals = {feature.interval for feature in features} | {simulation_interval}
    available_widths = {'kline': 11, 'depth': 14, 'metric': 5, 'aggTrade': 8}
    required = {'kline'}
    for feature in features:
        if feature.source == 'indicator':
            required.update(_REQUIRED.get(feature.analysis, ('kline',)))
        elif feature.source in available_widths:
            required.add(feature.source)
    widths = {name: width for name, width in available_widths.items() if name in required}
    # Conservative bound includes aggregate tables, indicator cache and outputs.
    estimate = len(symbols) * len(timestamps) * (sum(widths.values()) * len(intervals) + 4 + len(features)) * (precision // 8)
    if estimate + max_bytes // 2 > max_bytes:
        raise ValueError('Analysis input exceeds the configured memory budget')
    dtype = torch.float64 if precision == 64 else torch.float32
    price_outputs, feature_outputs = [], []
    tick = auxiliaries.getNextIntervalTickTimestamp
    for symbol in symbols:
        raw = raw_by_symbol[symbol]
        step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
        if any(type(key) is not int or key < 0 or tick(intervalID = constants.KLINTERVAL, timestamp = key, nTicks = 0) != key for key in timestamps):
            raise ValueError('Raw timestamps must be nonnegative canonical interval openings')
        if any(right - left != step for left, right in zip(timestamps, timestamps[1:])):
            raise ValueError('Raw history has missing canonical bars; provide explicit dummy rows')
        for name in widths:
            if name not in raw or tuple(sorted(raw[name])) != timestamps:
                raise ValueError('Raw tables must have identical aligned timestamps: ' + symbol)
        if any(raw['kline'][key][1] != key + step - 1 or not raw['kline'][key][constants.KLINDEX_CLOSED] for key in timestamps):
            raise ValueError('Simulation decisions require completed canonical raw bars')
        market, closes, opens = {}, {}, {}
        for interval in intervals:
            aggregated, closed = {name: {} for name in widths}, {name: {} for name in widths}
            for timestamp in timestamps:
                opening = tick(intervalID = interval, timestamp = timestamp, nTicks = 0)
                for name in widths:
                    getattr(aggregators, 'aggregator_' + name)(raw[name], aggregated[name], closed[name],
                        timestamp, opening, interval, precisions[symbol])
            keys = tuple(sorted(aggregated['kline']))
            # Only fully closed aggregate rows may enter indicator histories.
            keys = tuple(key for key in keys if key >= timestamps[0] and aggregated['kline'][key][constants.KLINDEX_CLOSED])
            if not keys:
                raise ValueError('No completed history for interval ' + str(interval))
            market[interval] = {name: torch.tensor([[float('nan') if value is None else value
                for value in aggregated[name][key][:width]] for key in keys], dtype = dtype, device = device)
                for name, width in widths.items()}
            opens[interval] = keys
            closes[interval] = torch.tensor([aggregated['kline'][key][1] for key in keys], dtype = torch.int64, device = device)
        cache = AnalysisCache(market, precisions[symbol], precision = precision, device = device,
                              max_bytes = max_bytes // 2)
        decision = torch.tensor([raw['kline'][key][1] for key in timestamps], dtype = torch.int64, device = device)
        columns = []
        for feature in features:
            if feature.source == 'timestamp':
                columns.append(torch.tensor([key - timestamps[0] for key in timestamps], dtype = dtype, device = device))
                continue
            if not feature.closed:
                raise NotImplementedError('Forming raw aggregate features are unsupported')
            indices = torch.searchsorted(closes[feature.interval], decision, right = True) - 1
            if feature.source == 'indicator':
                vector = cache.get(feature.interval, feature.analysis, dict(feature.parameters))[feature.field]
            elif feature.source in widths:
                vector = market[feature.interval][feature.source][:, feature.field]
            elif feature.source == 'closed':
                vector = torch.ones(len(opens[feature.interval]), dtype = dtype, device = device)
            else:
                raise ValueError('Unsupported feature source: ' + str(feature.source))
            aligned = vector[indices.clamp(min = 0)]
            if feature.source == 'closed':
                aligned = ((indices >= 0) & (closes[feature.interval][indices.clamp(min = 0)] == decision)).to(dtype)
            else:
                aligned = aligned.masked_fill(indices < 0, float('nan'))
            columns.append(aligned)
        price_outputs.append(torch.tensor([[raw['kline'][key][index] for index in (2, 3, 4, 5)]
                                           for key in timestamps], dtype = dtype, device = device))
        feature_outputs.append(torch.stack(columns, dim = -1))
        cache.clear()
    return PreparedAnalysis(symbols, timestamps, torch.stack(price_outputs), torch.stack(feature_outputs))
