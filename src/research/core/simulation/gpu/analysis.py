"""Shared CUDA indicator histories, indexed by interval and indicator parameters.

Tables use the CPU constants' column order, are dense in interval order, and use
NaN for None. They must remain unchanged for the lifetime of the cache. History
start is the CPU generator's first call (including its warmup), not the scoring
start. Returned fields are contiguous vectors and are shared across candidates.
"""
from collections import OrderedDict
import ctypes
import math
import sys
from pathlib import Path

import torch

from .runtime import compile_kernel


from .plugins import plugins, effective_analysis_precision


_PACKAGES = {code: (module.PACKAGE, module.FIELDS) for code, module in plugins().items() if code != 'NNA'}
_STS_INTS = ('MMACDFast', 'MMACDSlow', 'MMACDSignal', 'DMIxADXNSamples', 'MFINSamples', 'WOINSamples', 'WOIBaseNSamples')
_STS_FLOATS = ('OSCScale', 'WMMACD', 'WMFI', 'WDMIxADX', 'WWOI')
_TABLE_COLUMNS = {'kline': 11, 'depth': 14, 'aggTrade': 8, 'metric': 5}
_REQUIRED = {code: module.REQUIRED for code, module in plugins().items()}


def select_indicator_field(feature, values):
    """Select a raw field or its declared CPU-linearized visibility.

    Indicator output/state is immutable. Missing-data gates belong only to the
    consumer's view; NNA raw-analysis inputs keep the original numeric counters.
    """
    vector = values[feature.field]
    if type(feature.linearized) is not bool:
        raise ValueError('Feature linearized must be a boolean')
    if not feature.linearized:
        return vector
    required = getattr(plugins()[feature.analysis], 'LINEARIZED_VALIDITY', {}).get(feature.field, ())
    if not required:
        return vector
    missing = torch.isnan(values[required[0]])
    for field in required[1:]:
        missing = missing | torch.isnan(values[field])
    return vector.masked_fill(missing, float('nan'))


_HEADER = ('#define RESEARCH_PYTHON_SUM_312 %d\n' % (sys.version_info >= (3, 12))) + r'''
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
    if (isinf(product)) return x;
    if (fabs(product) >= 4503599627370496.0) {
        // The product is integral, but the exact decimal integer can differ
        // by a unit smaller than its ULP. Preserve that unit through division.
        double residual=fma(value,scale,-product);
        double integer=nearbyint(residual);
        if(fabs(residual-integer)==0.5 && fmod(product,2.0)!=0.0)
            integer=residual>integer ? integer+1.0 : integer-1.0;
        double quotient=product/scale;
        double correction=(fma(-quotient,scale,product)+integer)/scale;
        return quotient+correction;
    }
    double lo = floor(product), fraction = product-lo;
    double error = fma(value, scale, -product);
    double delta = (fraction-0.5)+error;
    double integer = delta < 0 ? lo : (delta > 0 ? lo+1 : (fmod(lo,2.0)==0 ? lo : lo+1));
    return integer/scale;
}
__device__ real rounded(real x, int digits) { return (real)decimal_round((double)x,digits); }
// CPython 3.12+ sum(float) uses this ordered Neumaier correction. Match only
// explicitly selected reductions in every arithmetic precision.
__device__ __forceinline__ void python_sum_add(real *sum, real *correction, real value, bool enabled=true) {
    if(RESEARCH_PYTHON_SUM_312 && enabled) {
        real previous=*sum,x=value,total=previous+x;
        real error=fabs(previous)>=fabs(x) ? (previous-total)+x : (x-total)+previous;
        *correction=*correction+error;
        *sum=total;
    } else *sum+=value;
}
__device__ __forceinline__ real python_sum_result(real sum, real correction) {
    // CPython skips a zero/nonfinite correction, preserving zero sign and Inf.
    return RESEARCH_PYTHON_SUM_312 && correction!=0 && isfinite(correction)
        ? sum+correction : sum;
}
__device__ real absolute_ma(real value, real previous, real average, real alpha) {
    if (isnan(value) || isnan(previous)) return NA;
    return fabs(value)*alpha + (isnan(average) ? fabs(previous) : average)*((real)1-alpha);
}
__device__ real relative(real value, real average) {
    return isnan(value) || isnan(average) ? NA : (average==0 ? (real)0 : rounded(value/average,5));
}
__device__ real imbalance(const real *data, int stride, int i, bool ascendingAsks) {
    const real distances[6] = {(real)4.5,(real)3.5,(real)2.5,(real)1.5,(real)0.6,(real)0.1};
    real bids=0, asks=0,bidCorrection=0,askCorrection=0;
    for (int j=0;j<6;++j) {
        real value=data[i*stride+2+j];
        if (isnan(value)) return NA;
        python_sum_add(&bids,&bidCorrection,value/distances[j],!ascendingAsks);
    }
    for (int j=0;j<6;++j) {
        int column=ascendingAsks ? 8+j : 13-j;
        real distance=ascendingAsks ? distances[5-j] : distances[j];
        real value=data[i*stride+column];
        if (isnan(value)) return NA;
        python_sum_add(&asks,&askCorrection,value/distance,!ascendingAsks);
    }
    return python_sum_result(bids,bidCorrection)-python_sum_result(asks,askCorrection);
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
            real sumCorrection=0,weightedCorrection=0;
            bool complete=i>=samples-1;
            real sum=0, wsum=0;
            if (complete) for (int j=0;j<samples;++j) {
                real value=data[(i-j)*stride+column];
                if (isnan(value)) { complete=false; break; }
                bool compensate=kind==0 || low!=0 || resetMissing;
                // Standalone EMA seeds also use Python sum(prices). Keep the
                // unused weighted accumulator's existing arithmetic unchanged.
                python_sum_add(&sum,&sumCorrection,value,compensate || kind==2);
                python_sum_add(&wsum,&weightedCorrection,value*(samples-j),compensate);
            }
            if (complete) {
                simple=python_sum_result(sum,sumCorrection); weighted=python_sum_result(wsum,weightedCorrection);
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
                real squares=0,squareCorrection=0;
                for(int j=0;j<samples;++j) { real delta=data[(i-j)*stride+column]-average; python_sum_add(&squares,&squareCorrection,pow(delta,(real)2)); }
                squares=python_sum_result(squares,squareCorrection);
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
__device__ real close_ema(const real *data,int stride,int i,int samples,int digits,real previous,bool *ready,int offset=0) {
    if(!*ready) {
        if(i+offset<samples-1) return previous;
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
// MMACD alone selects this seed; other close_ema callers retain their existing
// arithmetic. Rounded feedback still calls the original EMA implementation.
__device__ real close_ema_python_sum(const real *data,int stride,int i,int samples,int digits,real previous,bool *ready,int offset=0) {
    if(*ready) return close_ema(data,stride,i,samples,digits,previous,ready,offset);
    if(i+offset<samples-1) return previous;
    real sum=0,correction=0;
    for(int j=0;j<samples;++j) {
        real value=data[(i-j)*stride+5];
        if(isnan(value)) return previous;
        python_sum_add(&sum,&correction,value);
    }
    *ready=true;
    return rounded(python_sum_result(sum,correction)/samples,digits);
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
        if type(precision) is not int or precision not in (16, 32, 64):
            raise ValueError('precision must be 16, 32 or 64')
        if type(max_bytes) is not int or max_bytes <= 0 or type(max_entries) is not int or max_entries <= 0:
            raise ValueError('Cache limits must be positive integer byte/entry counts')
        if not market_by_interval:
            raise ValueError('At least one dense interval is required')
        self.precision = precision
        self.dtype = torch.float64 if precision == 64 else torch.float32
        self.ivp_market = {}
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
                if name == 'kline':
                    self.ivp_market[interval] = table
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
        plugin = plugins().get(analysisType)
        pack = getattr(plugin, 'pack_parameters', None)
        if pack is not None:
            # Module callback follows the established (cache key, packed CUDA
            # values) contract. Legacy indicators keep their validators below.
            return pack(values, dict(self.precisions))
        if analysisType == 'IVP':
            validated = validate_ivp_parameters(values)
            return tuple(sorted(validated.items())), []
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
        precision = effective_analysis_precision(analysisType, self.precision)
        if intervalID not in self.market:
            raise ValueError('Unknown market interval: ' + str(intervalID))
        if any(table._version != version for table, version in self._versions):
            raise ValueError('Market inputs changed; create a new AnalysisCache for corrected data')
        if analysisType == 'IVP':
            normalized = dict(params)
            normalized.pop('analysisCode', None)
            key = (intervalID, analysisType, precision, tuple(sorted(normalized.items())))
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key][0]
            result = precompute_ivp_hybrid(self.ivp_market[intervalID].to(dtype = torch.float64), self.precisions, normalized,
                precision = precision, max_profile_bytes = self.max_bytes // 2,
                max_output_bytes = self.max_bytes // 2)
            size = sum(value.numel() * value.element_size() for value in result.values())
            while self._entries and (self.nbytes + size > self.max_bytes or len(self._entries) >= self.max_entries):
                _, (_, removed) = self._entries.popitem(last = False)
                self.nbytes -= removed
            self._entries[key] = (result, size)
            self.nbytes += size
            return result
        keyParams, packed = self._parameters(analysisType, params)
        limits = torch.finfo(self.dtype)
        smallest = limits.tiny * limits.eps
        if any(abs(value) > limits.max or (value != 0 and abs(value) <= smallest / 2) for value in packed):
            raise ValueError('Analysis parameters overflow or underflow the selected arithmetic precision')
        key = (intervalID, analysisType, precision, keyParams)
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
        size = len(fields) * bars * (8 if self.precision == 64 else 4)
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
        source = 'typedef ' + ('double' if precision == 64 else 'float') + ' real;\n' + _HEADER + path.read_text(encoding = 'utf-8')
        if precision==16:
            from .analysis_fp16 import apply_fp16_source
            from .precision import require_precision
            require_precision('simulation', precision, device=self.device)
            source = apply_fp16_source(source,analysisType,kind='scalar')
        kernel = compile_kernel(source, 'generate_analysis', device = self.device)
        output = torch.empty((len(fields), bars), dtype = self.dtype, device = self.device)
        from .streaming_work import stage_values
        parameters = stage_values(packed, dtype=self.dtype, device=self.device)
        arguments = tuple(tables.get(name, self._empty) for name in ('kline', 'depth', 'aggTrade', 'metric'))
        strides = tuple(ctypes.c_int(tables[name].shape[1] if name in tables else 0)
                        for name in ('kline', 'depth', 'aggTrade', 'metric'))
        kernel(grid = 1, block = 32, args = (*arguments, output, ctypes.c_int(bars), *strides, parameters))
        if precision==16:
            from .analysis_fp16 import validate_fp16_result
            validate_fp16_result(output,analysisType)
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
    # Score storage follows analysis transport; model inference is independent.
    if precision == 16:
        precision = 32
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


def validate_ivp_parameters(params):
    values = dict(params)
    values.pop('analysisCode', None)
    values.pop('lineIndex', None)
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
    return values


def precompute_ivp_hybrid(klines, precisions, params, *, precision = None,
                          max_profile_bytes = 64 * 1024 * 1024,
                          max_output_bytes = 512 * 1024 * 1024):
    """CUDA-only IVP profiles, Gaussian filtering and boundary selection.

    The historical function name remains compatible with existing callers.
    Only profile allocation metadata is returned to the host.
    FP32 profiles accumulate in float32. FP16 quantizes distribution/decay
    coefficients and uses native half Gaussian products with float32 volume
    accumulation, allowing volumes above 65504. Price metadata and returned
    boundary prices remain float64 in every mode. Lower precision can change
    peak identity, plateau ties and prominence decisions; it is approximate.
    """
    if precision is None:
        from .precision import get_precision
        precision = get_precision()
    if type(precision) is not int or precision not in (16, 32, 64):
        raise ValueError('IVP precision must be 16, 32 or 64')
    precision = effective_analysis_precision('IVP', precision)
    if (not isinstance(klines, torch.Tensor) or klines.device.type != 'cuda' or
        klines.dtype != torch.float64 or klines.ndim != 2 or klines.shape[0] < 1 or klines.shape[1] < 11):
        raise ValueError('IVP klines must be CUDA float64 [bars, CPU market columns]')
    for name, limit in (('max_profile_bytes', max_profile_bytes), ('max_output_bytes', max_output_bytes)):
        if type(limit) is not int or limit <= 0:
            raise ValueError(name + ' must be a positive integer')
    digits = precisions.get('price')
    if type(digits) is not int or not 0 <= digits <= 12:
        raise ValueError('IVP price precision must be an integer from 0 to 12')
    values = validate_ivp_parameters(params)
    bars, stride = klines.shape
    if klines.numel() > 2147483647:
        raise ValueError('IVP klines exceed the CUDA index limit')
    if bars * 10 * 8 > max_output_bytes:
        raise ValueError('IVP boundary history exceeds max_output_bytes')
    klines = klines.contiguous()
    if bool(torch.isinf(klines).any()):
        raise ValueError('IVP infinite market values are unsupported; use NaN for missing data')
    if bool((klines[:, 2:6] < 0).any()) or bool((klines[:, 4] > klines[:, 3]).any()):
        raise ValueError('IVP requires nonnegative prices and low <= high')
    from .ivp import compute_ivp
    return compute_ivp(klines, precisions, values, precision = precision, max_profile_bytes = max_profile_bytes,
                       max_output_bytes = max_output_bytes)
