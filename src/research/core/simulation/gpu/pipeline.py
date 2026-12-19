"""Canonical raw aggregation and causal CUDA feature alignment."""
from dataclasses import dataclass
import ctypes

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
        tensors = {name: torch.tensor([[float('nan') if value is None else value
                    for value in raw[name][key][:width]] for key in timestamps],
                    dtype = dtype, device = device) for name, width in widths.items()}
        sources = {name: torch.tensor([raw[name][key][width + 1] for key in timestamps],
                    dtype = torch.int64, device = device) for name, width in widths.items()}
        decision = torch.tensor([raw['kline'][key][1] for key in timestamps], dtype = torch.int64, device = device)
        market, closes, opens = {}, {}, {}
        for interval in intervals:
            if interval == simulation_interval:
                market[interval] = tensors
                opens[interval] = timestamps
                closes[interval] = decision
                continue
            groups = []
            opening = tick(intervalID = interval, timestamp = timestamps[0], nTicks = 0)
            while opening <= timestamps[-1]:
                ending = tick(intervalID = interval, timestamp = opening, nTicks = 1)
                if opening >= timestamps[0] and ending <= timestamps[-1] + step:
                    groups.append((opening, ending))
                opening = ending
            if not groups:
                raise ValueError('No completed history for interval ' + str(interval))
            opens[interval] = tuple(first for first, _ in groups)
            bounds = torch.tensor([[(first - timestamps[0]) // step,
                                    (last - timestamps[0]) // step, first, last - 1]
                                   for first, last in groups], dtype = torch.int64, device = device)
            market[interval] = {name: _aggregate_cuda(tensor, sources[name], bounds, name,
                                                     precisions[symbol])
                                for name, tensor in tensors.items()}
            closes[interval] = bounds[:, 3].contiguous()
        cache = AnalysisCache(market, precisions[symbol], precision = precision, device = device,
                              max_bytes = max_bytes // 2)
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
        price_outputs.append(tensors['kline'][:, 2:6])
        feature_outputs.append(torch.stack(columns, dim = -1))
        cache.clear()
    return PreparedAnalysis(symbols, timestamps, torch.stack(price_outputs), torch.stack(feature_outputs))


_AGGREGATE = r"""
extern "C" __global__ void aggregate(const real *raw, const long long *sources,
    const long long *bounds, real *out, int width, int groups, int kind,
    int quantity_digits, int quote_digits, int empty_source, int dummy_source) {
    int group=blockIdx.x*blockDim.x+threadIdx.x;
    if(group>=groups) return;
    const long long *b=bounds+group*4;
    real *row=out+group*width;
    for(int c=0;c<width;c++) row[c]=NA;
    row[0]=(real)b[2]; row[1]=(real)b[3];
    bool initialized=false;
    for(long long index=b[0];index<b[1];index++) {
        if(sources[index]==empty_source || sources[index]==dummy_source) continue;
        const real *value=raw+index*width;
        if(!initialized) {
            for(int c=2;c<width;c++) row[c]=value[c];
            initialized=true;
        } else if(kind==0) {
            if(isnan(row[2]) || row[2]==0) row[2]=value[2];
            if(isnan(row[3]) || value[3]>row[3]) row[3]=value[3];
            if(isnan(row[4]) || value[4]<row[4]) row[4]=value[4];
            if(value[5]!=0 && !isnan(value[5])) row[5]=value[5];
            row[6]=(isnan(row[6])?0:row[6])+value[6];
            for(int c=7;c<11;c++) row[c]=rounded((isnan(row[c])?0:row[c])+value[c],c<9?quantity_digits:quote_digits);
        } else if(kind==2) {
            for(int c=2;c<8;c++) {
                real sum=(isnan(row[c])?0:row[c])+value[c];
                row[c]=(c==4 || c==5)?sum:rounded(sum,c<4?quantity_digits:quote_digits);
            }
        } else {
            for(int c=2;c<width;c++) row[c]=value[c];
        }
    }
}
"""


def _aggregate_cuda(raw, sources, bounds, name, precisions):
    from common import constants
    from .analysis import _HEADER
    from .runtime import compile_kernel
    precision = 64 if raw.dtype == torch.float64 else 32
    source = 'typedef ' + ('double' if precision == 64 else 'float') + ' real;\n' + _HEADER + _AGGREGATE
    kernel = compile_kernel(source, 'aggregate', device = raw.device)
    groups = bounds.shape[0]
    output = torch.empty((groups, raw.shape[1]), dtype = raw.dtype, device = raw.device)
    kernel(grid = (groups + 127) // 128, block = 128,
           args = (raw, sources, bounds, output, ctypes.c_int(raw.shape[1]), ctypes.c_int(groups),
                   ctypes.c_int(('kline', 'depth', 'aggTrade', 'metric').index(name)),
                   ctypes.c_int(precisions['quantity']), ctypes.c_int(precisions['quote']),
                   ctypes.c_int(constants.FORMATTEDDATATYPE_EMPTY), ctypes.c_int(constants.FORMATTEDDATATYPE_DUMMY)))
    return output
