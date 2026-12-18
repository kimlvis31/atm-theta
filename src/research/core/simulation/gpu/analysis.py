"""Shared CUDA indicator histories, indexed by interval and indicator parameters.

Tables use the CPU constants' column order, are dense in interval order, and use
NaN for None. They must remain unchanged for the lifetime of the cache. History
start is the CPU generator's first call (including its warmup), not the scoring
start. Returned fields are contiguous vectors and are shared across candidates.
"""
from collections import OrderedDict
import ctypes
import math
from pathlib import Path

import torch

from .runtime import compile_kernel


_PACKAGES = {
    'SMA': ('moving_average_simple', ('SMA',)),
    'EMA': ('moving_average_exponential', ('EMA',)),
    'WMA': ('moving_average_weighted', ('WMA',)),
    'VOL': ('volume', ('MA_BASE', 'MA_QUOTE', 'MA_BASETB', 'MA_QUOTETB')),
    'BOL': ('bollinger_band', ('MA', 'BOLLOW', 'BOLHIGH')),
    'MST': ('market_sentiment', ('OI', 'LS', 'PRICE_STR', 'OI_STR', 'LS_STR', 'TAKER_STR', 'MST_BASE', 'MST')),
    'STS': ('short_term_scalar', ('M', 'F', 'D', 'W', 'S', 'DMI_DX')),
    'NES': ('net_execution_strength', ('NETNOTIONAL', 'NES', 'NES_ABSMA', 'NES_ABSMAREL')),
    'WOI': ('weighted_order_imbalance', ('IMBALANCE', 'WOI', 'WOI_ABSMA', 'WOI_ABSMAREL')),
    'MFI': ('money_flow_index', ('TP', 'MF', 'MFI', 'MFI_DEVABSMA', 'MFI_DEVABSMAREL')),
    'DMIxADX': ('directional_movement_index_average_directional_index', ('DX', 'ADX', 'DMIxADX', 'DMIxADX_ABSMA', 'DMIxADX_ABSMAREL')),
    'MMACD': ('multi_moving_average_convergence_divergence', ('MMACD', 'SIGNAL', 'MSDELTA', 'MSDELTA_ABSMA', 'MSDELTA_ABSMAREL')),
    'PSAR': ('parabolic_stop_and_reverse', ('PD', 'PDReversed', 'AF', 'EP', 'PSAR', 'DCC')),
    'SWING': ('swing', ('LSTIMESTAMP', 'LSPRICE', 'LSTYPE')),
    'TPD': ('temporal_probability_distribution', ('LASTERM_PD', 'TERMSUM_INCREMENTAL', 'TERMSUM_DECREMENTAL', 'BIAS', 'TPD', 'TPD_ABSMA', 'TPD_ABSMAREL')),
}
_STS_INTS = ('MMACDFast', 'MMACDSlow', 'MMACDSignal', 'DMIxADXNSamples', 'MFINSamples', 'WOINSamples', 'WOIBaseNSamples')
_STS_FLOATS = ('OSCScale', 'WMMACD', 'WMFI', 'WDMIxADX', 'WWOI')
_TABLE_COLUMNS = {'kline': 11, 'depth': 14, 'aggTrade': 8, 'metric': 5}
_REQUIRED = {'MST': ('kline', 'metric', 'aggTrade'), 'STS': ('kline', 'depth'),
             'NES': ('aggTrade',), 'WOI': ('depth',)}


_HEADER = r'''
#define NA ((real)nan(""))
#define INPUTS const real *k, const real *d, const real *a, const real *m, real *out, int N, int KS, int DS, int AS, int MS, const real *p
// Python's round uses the exact binary value, including decimal half-way cases.
// fma recovers the multiplication residual rather than losing it at x*scale.
__device__ double decimal_round(double x, int digits) {
    if (isnan(x) || isinf(x)) return x;
    double scale = 1.0;
    for (int j=0; j<digits; ++j) scale *= 10.0;
    double value = (double)x;
    double product = value*scale;
    if (fabs(product) >= 4503599627370496.0) return x;
    double lo = floor(product), fraction = product-lo;
    double error = fma(value, scale, -product);
    double delta = (fraction-0.5)+error;
    double integer = delta < 0 ? lo : (delta > 0 ? lo+1 : (fmod(lo,2.0)==0 ? lo : lo+1));
    return integer/scale;
}
__device__ real rounded(real x, int digits) { return (real)decimal_round((double)x,digits); }
__device__ real absolute_ma(real value, real previous, real average, real alpha) {
    if (isnan(value) || isnan(previous)) return NA;
    return fabs(value)*alpha + (isnan(average) ? fabs(previous) : average)*((real)1-alpha);
}
__device__ real relative(real value, real average) {
    return isnan(value) || isnan(average) ? NA : (average==0 ? (real)0 : rounded(value/average,5));
}
__device__ real imbalance(const real *data, int stride, int i, bool ascendingAsks) {
    const real distances[6] = {(real)4.5,(real)3.5,(real)2.5,(real)1.5,(real)0.6,(real)0.1};
    real bids=0, asks=0;
    for (int j=0;j<6;++j) {
        real value=data[i*stride+2+j];
        if (isnan(value)) return NA;
        bids += value/distances[j];
    }
    for (int j=0;j<6;++j) {
        int column=ascendingAsks ? 8+j : 13-j;
        real distance=ascendingAsks ? distances[5-j] : distances[j];
        real value=data[i*stride+column];
        if (isnan(value)) return NA;
        asks += value/distance;
    }
    return bids-asks;
}
__device__ void moving_average(const real *data, int N, int stride, int column,
                               int samples, int kind, int digits, bool resetMissing,
                               real *output, real *low, real *high, real width) {
    real average=NA, simple=NA, weighted=NA, lower=NA, upper=NA;
    real alpha=(real)2/(samples+1);
    bool ready=false;
    for (int i=0;i<N;++i) {
        real current=data[i*stride+column];
        if (!ready) {
            bool complete=i>=samples-1;
            real sum=0, wsum=0;
            if (complete) for (int j=0;j<samples;++j) {
                real value=data[(i-j)*stride+column];
                if (isnan(value)) { complete=false; break; }
                sum+=value; wsum+=value*(samples-j);
            }
            if (complete) {
                simple=sum; weighted=wsum;
                average=rounded(kind==1 ? weighted/((real)samples*(samples+1)/2) : simple/samples,digits);
                ready=true;
            }
        } else if (kind==2) {
            if (isnan(current)) { if(resetMissing) ready=false; }
            else average=rounded(current*alpha+average*((real)1-alpha),digits);
        } else {
            real expired=data[(i-samples)*stride+column];
            if (isnan(current) || isnan(expired)) { simple=NA; weighted=NA; ready=false; }
            else {
                real oldSimple=simple;
                simple=simple-expired+current;
                if (kind==1) weighted=weighted-oldSimple+samples*current;
                average=rounded(kind==1 ? weighted/((real)samples*(samples+1)/2) : simple/samples,digits);
            }
        }
        output[i]=average;
        if (low!=0) {
            if(ready) {
                real squares=0;
                for(int j=0;j<samples;++j) { real delta=data[(i-j)*stride+column]-average; squares+=pow(delta,(real)2); }
                real deviation=sqrt(squares/samples);
                lower=rounded(average-deviation*width,digits); upper=rounded(average+deviation*width,digits);
            }
            low[i]=lower; high[i]=upper;
        }
    }
}
__device__ real typical_price(const real *data,int stride,int i) {
    real high=data[i*stride+3],low=data[i*stride+4],close=data[i*stride+5],volume=data[i*stride+7];
    return isnan(high)||isnan(low)||isnan(close)||isnan(volume) ? NA : (high+low+close)/3;
}
__device__ real money_flow(const real *data,int stride,int i,int samples) {
    if(i<samples) return NA;
    real plus=0,minus=0;
    int valid=0;
    for(int t=i-samples+1;t<=i;++t) {
        real tp=typical_price(data,stride,t),before=typical_price(data,stride,t-1);
        real flow=tp*data[t*stride+7];
        if(!isnan(tp)&&!isnan(before)&&!isnan(flow)) {
            if(tp-before<0) minus+=flow; else if(tp-before>0) plus+=flow;
            ++valid;
        }
    }
    real value=valid==0 ? (real)0.5 : (minus==0 ? (real)1 : (real)1-(real)1/((real)1+plus/minus));
    return (real)0.5+(value-(real)0.5)*((real)valid/samples);
}
__device__ real close_ema(const real *data,int stride,int i,int samples,int digits,real previous,bool *ready) {
    if(!*ready) {
        if(i<samples-1) return previous;
        real sum=0;
        for(int j=0;j<samples;++j) {
            real value=data[(i-j)*stride+5];
            if(isnan(value)) return previous;
            sum+=value;
        }
        *ready=true;
        return rounded(sum/samples,digits);
    }
    real value=data[i*stride+5],alpha=(real)2/(samples+1);
    return isnan(value) ? previous : rounded(value*alpha+previous*((real)1-alpha),digits);
}
__device__ void directional(const real *data,int stride,int i,real *plus,real *minus,real *range) {
    *plus=NA;*minus=NA;*range=NA;
    if(i==0) return;
    real hp=data[(i-1)*stride+3],lp=data[(i-1)*stride+4],cp=data[(i-1)*stride+5];
    real high=data[i*stride+3],low=data[i*stride+4];
    if(isnan(hp)||isnan(lp)||isnan(cp)||isnan(high)||isnan(low)) return;
    real up=high-hp,down=lp-low;
    *plus=down<up&&up>0 ? up : (real)0;
    *minus=up<down&&down>0 ? down : (real)0;
    *range=fmax(high-low,fmax(fabs(high-cp),fabs(low-cp)));
}
'''


class AnalysisCache:
    def __init__(self, market_by_interval, precisions, *, precision = None, device = None,
                 max_bytes = 512 * 1024 * 1024, max_entries = 128):
        if precision is None:
            from .precision import get_precision
            precision = get_precision()
        if type(precision) is not int or precision not in (32, 64):
            raise ValueError('precision must be 32 or 64')
        if type(max_bytes) is not int or max_bytes <= 0 or type(max_entries) is not int or max_entries <= 0:
            raise ValueError('Cache limits must be positive integer byte/entry counts')
        if not market_by_interval:
            raise ValueError('At least one dense interval is required')
        self.precision = precision
        self.dtype = torch.float32 if precision == 32 else torch.float64
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.precisions = dict(precisions)
        for key in ('price', 'quantity', 'quote'):
            if type(self.precisions.get(key)) is not int or not 0 <= self.precisions[key] <= 12:
                raise ValueError('precisions requires price, quantity and quote integers from 0 to 12')
        self.market = {}
        self._versions = []
        self.device = None if device is None else torch.device('cuda', device) if type(device) is int else torch.device(device)
        self._entries = OrderedDict()
        self.nbytes = 0
        for interval, tables in market_by_interval.items():
            if type(interval) is not int or interval < 0:
                raise ValueError('Interval IDs must be nonnegative integers')
            selected, lengths = {}, set()
            for name, table in tables.items():
                if name not in _TABLE_COLUMNS:
                    raise ValueError('Unsupported market table: ' + str(name))
                if not isinstance(table, torch.Tensor) or table.device.type != 'cuda' or not table.is_floating_point():
                    raise ValueError('Market tables must be floating point CUDA tensors; no CPU fallback is performed')
                if table.ndim != 2 or table.shape[1] < _TABLE_COLUMNS[name] or table.shape[0] < 1:
                    raise ValueError(name + ' must be [bars >= 1, CPU market columns]')
                if table.numel() > 2147483647:
                    raise ValueError(name + ' exceeds the CUDA index limit')
                if self.device is None:
                    self.device = table.device
                if self.device.index is None and self.device.type == 'cuda':
                    self.device = torch.device('cuda', torch.cuda.current_device())
                if table.device != self.device:
                    raise ValueError('All market tables must be on the selected CUDA device')
                if bool(torch.isinf(table).any()):
                    raise ValueError('Infinite market values are unsupported; use NaN for missing data')
                converted = table.to(dtype = self.dtype).contiguous()
                if converted.dtype != table.dtype and bool(torch.isinf(converted).any()):
                    raise ValueError('Market values overflow the selected arithmetic precision')
                self._versions.extend(((table, table._version), (converted, converted._version)))
                selected[name] = converted
                lengths.add(table.shape[0])
            if not selected or len(lengths) != 1:
                raise ValueError('Each interval needs aligned tables with the same number of bars')
            if next(iter(lengths)) > 2147483647:
                raise ValueError('An interval exceeds the CUDA index limit')
            self.market[interval] = selected
        self._empty = torch.empty(0, dtype = self.dtype, device = self.device)

    def clear(self):
        self._entries.clear()
        self.nbytes = 0

    def __len__(self):
        return len(self._entries)

    def _parameters(self, analysisType, params):
        values = dict(params)
        values.pop('analysisCode', None)
        values.pop('lineIndex', None)
        if analysisType == 'TPD':
            names = ('viewLength', 'nSamples', 'nSamplesMA')
            if set(values) != set(names) or any(type(values[name]) is not int or not 1 < values[name] < 16777216 for name in names):
                raise ValueError('TPD requires viewLength, nSamples and nSamplesMA integers from 2 to 16777215')
            return tuple(sorted(values.items())), [values[name] for name in names]
        if analysisType == 'MMACD':
            if set(values) != {'signal_nSamples', 'activatedMAs', 'activatedMAPairs', 'maxMANSamples'}:
                raise ValueError('MMACD requires signal_nSamples, activatedMAs, activatedMAPairs and maxMANSamples')
            mas, pairs = values['activatedMAs'], values['activatedMAPairs']
            if not isinstance(mas, (list, tuple)) or not 2 <= len(mas) <= 10:
                raise ValueError('MMACD requires 2 to 10 moving averages')
            if any(type(n) is not int or not 1 < n < 16777216 for n in (*mas, values['signal_nSamples'])):
                raise ValueError('MMACD sample counts must be integers from 2 to 16777215')
            if type(values['maxMANSamples']) is not int or values['maxMANSamples'] != max(mas):
                raise ValueError('maxMANSamples must equal the largest activated MA period')
            if not isinstance(pairs, (list, tuple)) or not 1 <= len(pairs) <= 45:
                raise ValueError('MMACD requires 1 to 45 activated MA pairs')
            if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                   any(type(n) is not int or n not in mas for n in pair) for pair in pairs):
                raise ValueError('Every MMACD pair must reference activated MA periods')
            # Production may contain repeated periods; its dict makes them the
            # same MA, while repeated pairs still contribute repeatedly.
            unique = list(dict.fromkeys(mas))
            packed = [values['signal_nSamples'], len(unique), len(pairs), max(mas), self.precisions['price']]
            packed += unique + [0] * (10 - len(unique))
            packed += [unique.index(n) for pair in pairs for n in pair]
            values['activatedMAs'] = tuple(mas)
            values['activatedMAPairs'] = tuple(tuple(pair) for pair in pairs)
            return tuple(sorted(values.items())), packed
        if analysisType in ('PSAR', 'SWING'):
            required = {'start', 'acceleration', 'maximum'} if analysisType == 'PSAR' else {'swingRange'}
            if set(values) != required or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values.values()):
                raise ValueError(analysisType + ' requires positive finite ' + ', '.join(sorted(required)))
            if analysisType == 'PSAR':
                if values['start'] >= values['maximum']:
                    raise ValueError('PSAR start must be smaller than maximum')
                packed = [values['start'], values['acceleration'], values['maximum'], self.precisions['price']]
            else:
                packed = [values['swingRange']]
            return tuple(sorted(values.items())), packed
        if analysisType == 'STS':
            allowed = set(_STS_INTS + _STS_FLOATS)
        else:
            allowed = {'nSamples'} | ({'MAType'} if analysisType in ('VOL', 'BOL') else set())
            if analysisType == 'BOL':
                allowed.add('bandWidth')
        if set(values) != allowed:
            raise ValueError(f'{analysisType} requires exactly these calculation parameters: {sorted(allowed)}')
        for name in _STS_INTS if analysisType == 'STS' else ('nSamples',):
            if type(values[name]) is not int or not 1 < values[name] < 16777216:
                raise ValueError(name + ' must be an integer greater than 1 and less than 16777216')
        if analysisType == 'STS':
            if values['MMACDFast'] >= values['MMACDSlow']:
                raise ValueError('MMACDFast must be smaller than MMACDSlow')
            for name in _STS_FLOATS:
                if type(values[name]) not in (int, float) or not math.isfinite(values[name]) or values[name] < 0:
                    raise ValueError(name + ' must be finite and nonnegative')
            if not values['OSCScale'] or not sum(values[name] for name in _STS_FLOATS[1:]):
                raise ValueError('OSCScale and the sum of STS weights must be positive')
            packed = [values[name] for name in _STS_INTS + _STS_FLOATS]
            packed += [self.precisions['price'], self.precisions['quote']]
        else:
            kind = values.get('MAType', analysisType if analysisType in ('SMA', 'WMA', 'EMA') else 'SMA')
            if kind not in ('SMA', 'WMA', 'EMA'):
                raise ValueError('MAType must be SMA, WMA or EMA')
            width = values.get('bandWidth', 0.)
            if type(width) not in (int, float) or not math.isfinite(width) or (width <= 0 if analysisType == 'BOL' else width < 0):
                raise ValueError('bandWidth must be finite and positive')
            packed = [values['nSamples'], ('SMA', 'WMA', 'EMA').index(kind), self.precisions['price'],
                      self.precisions['quantity'], self.precisions['quote'], width]
        return tuple(sorted(values.items())), packed

    def get(self, intervalID, analysisType, params):
        """Return CPU result field names mapped to shared CUDA vectors.

        Candidate scoring periods are deliberately absent from the key. Callers
        slice a shared history when scoring a shorter period. Holding a returned
        tensor keeps it alive after LRU eviction; max_bytes bounds cache ownership.
        float32 follows the selected arithmetic precision, not CPU bitwise results.
        """
        if analysisType not in _PACKAGES:
            raise NotImplementedError('CUDA analysis is not supported: ' + str(analysisType))
        if intervalID not in self.market:
            raise ValueError('Unknown market interval: ' + str(intervalID))
        if any(table._version != version for table, version in self._versions):
            raise ValueError('Market inputs changed; create a new AnalysisCache for corrected data')
        keyParams, packed = self._parameters(analysisType, params)
        limits = torch.finfo(self.dtype)
        smallest = limits.tiny * limits.eps
        if any(abs(value) > limits.max or (value != 0 and abs(value) <= smallest / 2) for value in packed):
            raise ValueError('Analysis parameters overflow or underflow the selected arithmetic precision')
        key = (intervalID, analysisType, keyParams)
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key][0]
        tables = self.market[intervalID]
        for name in _REQUIRED.get(analysisType, ('kline',)):
            if name not in tables:
                raise ValueError(analysisType + ' requires the ' + name + ' table')
        if analysisType == 'TPD' and bool((tables['kline'][:, 5] == 0).any()):
            raise ValueError('TPD cannot divide by a zero closing price')
        bars = next(iter(tables.values())).shape[0]
        package, fields = _PACKAGES[analysisType]
        size = len(fields) * bars * (self.precision // 8)
        if len(fields) * bars > 2147483647:
            raise ValueError('Analysis history exceeds the CUDA index limit')
        if size > self.max_bytes:
            raise ValueError(f'{analysisType} history requires {size} bytes, exceeding max_bytes={self.max_bytes}')
        while self._entries and (self.nbytes + size > self.max_bytes or len(self._entries) >= self.max_entries):
            _, (_, removed) = self._entries.popitem(last = False)
            self.nbytes -= removed
        path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis' / package / 'analysis.cu'
        if not path.is_file():
            raise NotImplementedError('CUDA source is unavailable for ' + analysisType + ': ' + str(path))
        source = 'typedef ' + ('float' if self.precision == 32 else 'double') + ' real;\n' + _HEADER + path.read_text(encoding = 'utf-8')
        kernel = compile_kernel(source, 'generate_analysis', device = self.device)
        output = torch.empty((len(fields), bars), dtype = self.dtype, device = self.device)
        parameters = torch.tensor(packed, dtype = self.dtype, device = self.device)
        arguments = tuple(tables.get(name, self._empty) for name in ('kline', 'depth', 'aggTrade', 'metric'))
        strides = tuple(ctypes.c_int(tables[name].shape[1] if name in tables else 0)
                        for name in ('kline', 'depth', 'aggTrade', 'metric'))
        kernel(grid = 1, block = 32, args = (*arguments, output, ctypes.c_int(bars), *strides, parameters))
        result = {name: output[index] for index, name in enumerate(fields)}
        self._entries[key] = (result, size)
        self.nbytes += size
        return result


def precompute_nna(model, features, *, alpha = .5, beta = 2, precision = None,
                   batch_size = 256, max_batch_bytes = 16 * 1024 * 1024,
                   max_output_bytes = 512 * 1024 * 1024):
    """Run an existing CUDA inference model over bounded feature-window batches.

    ``features[T,F]`` contains unnormalized numbers in model.getInputs() order.
    Every column must have the same dense sampling cadence. The caller resolves
    source/field selection and interval alignment before this function. Missing
    windows become NaN as in evaluateNNA. Only the current batch [B,K,F] is
    materialized; pretrained model weights and inference remain float32, matching
    the established inference model. ``precision`` controls returned score dtype.

    max_batch_bytes bounds prepared inputs, validity flags and prediction values;
    the model's own architecture-dependent workspace is managed by PyTorch.
    This function performs no model loading, market fetches or CPU inference.
    """
    if precision is None:
        from .precision import get_precision
        precision = get_precision()
    if type(precision) is not int or precision not in (32, 64):
        raise ValueError('precision must be 32 or 64')
    for name, value in (('batch_size', batch_size), ('max_batch_bytes', max_batch_bytes), ('max_output_bytes', max_output_bytes)):
        if type(value) is not int or value <= 0:
            raise ValueError(name + ' must be a positive integer')
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or not .01 <= alpha <= 1:
        raise ValueError('NNA alpha must be finite and in [.01, 1]')
    if type(beta) is not int or not 2 <= beta <= 20:
        raise ValueError('NNA beta must be an integer from 2 to 20')
    if (not isinstance(features, torch.Tensor) or features.device.type != 'cuda' or
        features.dtype not in (torch.float32, torch.float64) or features.ndim != 2 or
        features.shape[0] < 1 or features.shape[1] < 1):
        raise ValueError('NNA features must be a CUDA float32/float64 [bars, features] tensor')
    if not all(callable(getattr(model, name, None)) for name in
               ('forward', 'getDevice', 'getInputs', 'getAnalysisScope', 'getNKlines')):
        raise ValueError('NNA requires an existing CUDA inference model')
    modelDevice = torch.device(model.getDevice())
    if modelDevice.type != 'cuda':
        raise ValueError('NNA model must already be on CUDA; CPU fallback is disabled')
    if modelDevice.index is None:
        modelDevice = torch.device('cuda', torch.cuda.current_device())
    if modelDevice != features.device:
        raise ValueError('NNA model and features must use the same CUDA device')
    inputs = model.getInputs()
    if inputs is None:
        raise NotImplementedError('Legacy NNA normalization is not supported by GPU precomputation')
    if model.getAnalysisScope() != 'interval':
        raise NotImplementedError('Irregular combined NNA sampling is not supported by GPU precomputation')
    from common.neural_networks.features import validateInputs
    validateInputs(inputs)
    if len(inputs) != features.shape[1]:
        raise ValueError('NNA feature count must match the model input specification')
    cadences = {0 if item['source'] == 'raw' else item['intervalID'] for item in inputs}
    if len(cadences) != 1:
        raise NotImplementedError('Mixed-interval NNA windows require explicit resampling and are unsupported')
    window = model.getNKlines()
    if type(window) is not int or window < 1:
        raise ValueError('NNA model window must be a positive integer')
    bars, fields = features.shape
    if features.numel() > 2147483647 or window * fields > 2147483647:
        raise ValueError('NNA features exceed the CUDA index limit')
    if bars * (precision // 8) > max_output_bytes:
        raise ValueError('NNA score history exceeds max_output_bytes')
    perWindow = window * fields * 4 + 1 + 4
    capacity = min(batch_size, max_batch_bytes // perWindow)
    if capacity < 1:
        raise ValueError('One NNA feature window exceeds max_batch_bytes')
    dtype = torch.float32 if precision == 32 else torch.float64
    output = torch.full((bars,), float('nan'), dtype = dtype, device = features.device)
    if bars < window:
        return {'NNA': output}
    path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis/neural_network_analysis/analysis.cu'
    source = ('typedef ' + ('float' if features.dtype == torch.float32 else 'double') + ' real;\n' +
              'typedef ' + ('float' if precision == 32 else 'double') + ' score_type;\n' +
              _HEADER + path.read_text(encoding = 'utf-8'))
    prepare = compile_kernel(source, 'prepare_nna', device = features.device)
    score = compile_kernel(source, 'score_nna', device = features.device)
    features = features.contiguous()
    normalizations = torch.tensor([('none', 'minmax', 'zscore', 'maxabs').index(item['normalization'])
                                   for item in inputs], dtype = torch.int32, device = features.device)
    for start in range(window - 1, bars, capacity):
        count = min(capacity, bars - start)
        prepared = torch.empty((count, window, fields), dtype = torch.float32, device = features.device)
        valid = torch.empty(count, dtype = torch.uint8, device = features.device)
        integers = tuple(ctypes.c_int(value) for value in (count, fields, window, start))
        prepare(grid = (count + 127) // 128, block = 128,
                args = (features, prepared, valid, *integers, normalizations))
        predictions = model.forward(inputData = prepared)
        if (not isinstance(predictions, torch.Tensor) or predictions.device != features.device or
            predictions.dtype != torch.float32 or predictions.shape != (count, 1)):
            raise ValueError('NNA inference must return CUDA float32 [batch,1] predictions')
        score(grid = (count + 127) // 128, block = 128,
              args = (predictions.contiguous(), valid, output, ctypes.c_int(count), ctypes.c_int(start),
                      ctypes.c_double(alpha), ctypes.c_int(beta)))
        del prepared, valid, predictions
    return {'NNA': output}


def precompute_ivp_hybrid(klines, precisions, params, *, precision = None,
                          max_profile_bytes = 64 * 1024 * 1024,
                          max_output_bytes = 512 * 1024 * 1024):
    """Exact float64 CUDA profiles with the original CPU SciPy filter/peaks.

    This is explicitly a hybrid path: Python determines the original decimal
    bin layout, CUDA accumulates/rebins each profile, and that single profile is
    copied to CPU for the identical gaussian_filter1d/find_peaks processing.
    Only previous/current GPU profiles are retained, never [bars,bins] history.
    The byte limits bound GPU profile ownership and the returned [10,bars]
    float64 result. CPU metadata, one profile and SciPy workspace are additional.
    """
    import numpy as np
    import scipy.ndimage
    import scipy.signal
    if precision is None:
        from .precision import get_precision
        precision = get_precision()
    if type(precision) is not int or precision != 64:
        raise NotImplementedError('Exact IVP hybrid profiles support precision=64 only')
    if (not isinstance(klines, torch.Tensor) or klines.device.type != 'cuda' or
        klines.dtype != torch.float64 or klines.ndim != 2 or klines.shape[0] < 1 or klines.shape[1] < 11):
        raise ValueError('IVP hybrid klines must be CUDA float64 [bars, CPU market columns]')
    for name, limit in (('max_profile_bytes', max_profile_bytes), ('max_output_bytes', max_output_bytes)):
        if type(limit) is not int or limit <= 0:
            raise ValueError(name + ' must be a positive integer')
    digits = precisions.get('price')
    if type(digits) is not int or not 0 <= digits <= 12:
        raise ValueError('IVP price precision must be an integer from 0 to 12')
    values = dict(params)
    values.pop('analysisCode', None)
    required = {'nSamples', 'gammaFactor', 'deltaFactor', 'prominence', 'distance', 'height'}
    if set(values) != required:
        raise ValueError('IVP requires exactly ' + ', '.join(sorted(required)))
    samples, gamma, delta, prominence, distance, height = (values[key] for key in
        ('nSamples', 'gammaFactor', 'deltaFactor', 'prominence', 'distance', 'height'))
    if type(samples) is not int or not 1 < samples < 16777216:
        raise ValueError('IVP nSamples must be an integer from 2 to 16777215')
    if type(distance) is not int or not 1 <= distance <= 100:
        raise ValueError('IVP distance must be an integer from 1 to 100')
    for name, value, lower, upper in (('gammaFactor', gamma, .005, .1), ('deltaFactor', delta, .1, 10.),
                                      ('prominence', prominence, .01, 1.), ('height', height, 0., 1.)):
        if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f'IVP {name} must be finite and in [{lower}, {upper}]')
    bars, stride = klines.shape
    if klines.numel() > 2147483647:
        raise ValueError('IVP klines exceed the CUDA index limit')
    if bars * 10 * 8 > max_output_bytes:
        raise ValueError('IVP boundary history exceeds max_output_bytes')
    klines = klines.contiguous()
    metadata = klines.detach().cpu().numpy()
    if np.isinf(metadata).any():
        raise ValueError('IVP infinite market values are unsupported; use NaN for missing data')
    prices = metadata[:, 2:6]
    if np.any(prices < 0) or np.any(metadata[:, 4] > metadata[:, 3]):
        raise ValueError('IVP requires nonnegative prices and low <= high')
    path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis/interpreted_volume_profile/analysis.cu'
    source = 'typedef double real;\n' + _HEADER + path.read_text(encoding = 'utf-8')
    kernel = compile_kernel(source, 'update_ivp_profile', device = klines.device)
    result = np.full((10, bars), np.nan, dtype = np.float64)
    previous = None
    previousHeight = None
    priceMax = lastOpen = lastClose = None
    baseUnit = 10 ** -digits
    empty = torch.empty(0, dtype = torch.float64, device = klines.device)
    for index in range(bars):
        row = metadata[index]
        opened, high, close = (None if math.isnan(float(row[column])) else float(row[column]) for column in (2, 3, 5))
        if opened is not None:
            lastOpen = opened
        if close is not None:
            lastClose = close
        if high is not None and (priceMax is None or priceMax < high):
            priceMax = high
        if index < samples - 1 or priceMax is None or lastClose is None:
            previous = None
            continue
        beta = round(lastClose * gamma, digits)
        maxOOM = math.floor(math.log(priceMax, 10))
        maxMSD = int(priceMax / 10 ** maxOOM)
        if maxMSD == 10:
            maxMSD, maxOOM = 1, maxOOM + 1
        ceilingMSD, ceilingOOM = (int(maxMSD / 1) + 1) * 1, maxOOM
        if ceilingMSD == 10:
            ceilingMSD, ceilingOOM = 1, ceilingOOM + 1
        ceiling = ceilingMSD * 10 ** ceilingOOM
        minimum = beta / 10
        minimumOOM = math.floor(math.log(minimum, 10))
        minimumMSD = int(minimum / 10 ** minimumOOM)
        if minimumMSD == 10:
            minimumMSD, minimumOOM = 1, minimumOOM + 1
        divisionMSD = int(minimumMSD)
        if divisionMSD == 0:
            divisionMSD = 1
        rawHeight = divisionMSD * 10 ** minimumOOM
        units = int(rawHeight / baseUnit)
        division = round(baseUnit if units == 0 else baseUnit * units, digits)
        bins = math.ceil(ceiling / division)
        if previous is None and np.isnan(metadata[index - samples + 1:index + 1][:, [7, 4, 3]]).any():
            continue
        oldBins = 0 if previous is None else previous.numel()
        if bins > 2147483647 or (bins + oldBins) * 8 > max_profile_bytes:
            raise ValueError('IVP previous/current profiles exceed max_profile_bytes')
        current = torch.empty(bins, dtype = torch.float64, device = klines.device)
        mode = 0 if previous is None else 1 if previousHeight == division and oldBins == bins else 2
        integers = tuple(ctypes.c_int(value) for value in (index, stride, samples, bins, oldBins))
        kernel(grid = (bins + 127) // 128, block = 128,
               args = (klines, empty if previous is None else previous, current, *integers,
                       ctypes.c_double(division), ctypes.c_double(previousHeight or 0), ctypes.c_int(digits),
                       ctypes.c_int(mode), ctypes.c_double(1 - 1 / samples)))
        profile = current.cpu().numpy()
        if np.sum(profile) != 0:
            filtered = scipy.ndimage.gaussian_filter1d(input = profile, sigma = delta)
            maximum = np.max(filtered)
            peaks, _ = scipy.signal.find_peaks(filtered, prominence = maximum * prominence,
                                                distance = distance, height = maximum * height)
            valleys, _ = scipy.signal.find_peaks(-filtered, prominence = maximum * prominence * .5,
                                                  distance = distance, height = -maximum * (1. - height))
            boundaries = sorted(peaks.tolist() + valleys.tolist())
            openingBin = lastOpen // division
            nearest = next((position for position, boundary in enumerate(boundaries) if openingBin <= boundary), None)
            upper = len(boundaries) if nearest is None else nearest
            lower = len(boundaries) - 5 if nearest is None else nearest - 5
            for offset in range(5):
                if 0 <= lower + offset < len(boundaries):
                    result[offset, index] = round((boundaries[lower + offset] + .5) * division, digits)
                if 0 <= upper + offset < len(boundaries):
                    result[offset + 5, index] = round((boundaries[upper + offset] + .5) * division, digits)
        previous = current
        previousHeight = division
        del current, profile
    output = torch.from_numpy(result).to(device = klines.device)
    return {f'NB{index}': output[index] for index in range(10)}
