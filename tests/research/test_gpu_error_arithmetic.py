"""Stage 8 opt-in arithmetic research; never changes production calculations.

Run only via tests/run_tests.py test_gpu_error_arithmetic with
ATM_STAGE8_ARITHMETIC=confirm. Uses the preserved DEFAULT_ARCHIVE, no DB or
network. JSON is created exclusively beside that archive and never replaced.
Diagnostic CUDA kernels below are independent experiments, not benchmarks of
an implemented production improvement. No optimizer, orders or trading run.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import unittest


SAMPLES = 14
REPEATS = 3

# Deliberately shared formulas/modes for both FP32 and FP64. Window preparation
# is parallel across symbol/minute; recurrence preserves chronological gates.
# Modes: 0 original, 1 direct each eligible step, 2 Kahan sums, 3 periodic reset.
_DIAGNOSTIC = r'''
__device__ void kahan(real *s,real *c,real x) {
    real y=x-*c, t=*s+y; *c=(t-*s)-y; *s=t;
}
extern "C" __global__ void windows(const real *x,real *sums,real *weights,
        int N,int S,int n,int kind,int mode) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=N*S) return;
    int i=t%N;
    real s=0,w=0,sc=0,wc=0;
    bool complete=i>=n-1;
    if(complete) for(int j=0;j<n;++j) {
        real v=x[t-j];
        if(isnan(v)) {complete=false;break;}
        if(mode==2) {kahan(&s,&sc,v);kahan(&w,&wc,v*(n-j));}
        else {python_sum_add(&s,&sc,v,kind==0);
              python_sum_add(&w,&wc,v*(n-j),kind==0);}
    }
    sums[t]=complete?(mode==2?s:python_sum_result(s,sc)):NA;
    weights[t]=complete?(mode==2?w:python_sum_result(w,wc)):NA;
}
extern "C" __global__ void recurrence(const real *x,const real *seeds,
        const real *wseeds,const int *digits,real *raw,real *out,
        int N,int S,int n,int kind,int mode,int refresh) {
    int symbol=blockIdx.x*blockDim.x+threadIdx.x;
    if(symbol>=S)return;
    int base=symbol*N;
    real s=NA,w=NA,sc=0,wc=0,average=NA,unrounded=NA;
    real divisor=kind==1?(real)n*(n+1)/2:(real)n;
    bool ready=false;
    for(int i=0;i<N;++i) {
        int t=base+i;
        if(!ready) {
            if(!isnan(seeds[t])) {
                s=seeds[t];w=wseeds[t];sc=wc=0;
                unrounded=(kind==1?w:s)/divisor;
                average=rounded(unrounded,digits[symbol]);ready=true;
            }
        } else {
            real current=x[t],expired=x[t-n];
            if(isnan(current)||isnan(expired)) {
                s=w=NA;sc=wc=0;ready=false;
            } else {
                if(mode==1 || (mode==3 && i%refresh==0)) {
                    s=seeds[t];w=wseeds[t];sc=wc=0;
                } else {
                    real previous=s;
                    if(mode==2) {
                        kahan(&s,&sc,-expired);kahan(&s,&sc,current);
                        if(kind==1) {kahan(&w,&wc,-previous);kahan(&w,&wc,n*current);}
                    } else {s=s-expired+current;if(kind==1)w=w-previous+n*current;}
                }
                unrounded=(kind==1?w:s)/divisor;
                average=rounded(unrounded,digits[symbol]);
            }
        }
        raw[t]=unrounded;out[t]=average;
    }
}
'''


def _metrics(reference, actual, symbols, start):
    """No tolerance: missing, infinities, sign and decimal outputs separately."""
    import numpy as np
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(actual, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError('Arithmetic comparison shapes differ')
    valid_a, valid_b = np.isfinite(a), np.isfinite(b)
    valid = valid_a & valid_b
    delta = b[valid]-a[valid]
    norm = float(np.linalg.norm(a[valid]))
    unequal = (valid_a != valid_b) | (valid & (a != b))
    # NaN pairs are equal; nonfinite non-NaN results remain explicit failures.
    unequal |= (~valid_a & ~valid_b & ~(np.isnan(a)&np.isnan(b)) & (a != b))
    first = np.argwhere(unequal)
    position = first[0].tolist() if len(first) else None
    return dict(valid_pairs=int(valid.sum()), relative_l2_percent=(
        float(np.linalg.norm(delta))/norm*100 if norm else None),
        absolute_l2=float(np.linalg.norm(delta)), max_absolute=float(np.max(np.abs(delta))) if len(delta) else None,
        unequal_values=int((valid & (a != b)).sum()), missing_mismatches=int((np.isnan(a)!=np.isnan(b)).sum()),
        nonfinite_actual=int((~valid_b & ~np.isnan(b)).sum()),
        reference_only_valid=int((valid_a & ~valid_b).sum()), actual_only_valid=int((~valid_a & valid_b).sum()),
        sign_mismatches=int((np.sign(a[valid])!=np.sign(b[valid])).sum()),
        zero_reference_divergences=int((valid & (a==0) & (b!=0)).sum()),
        exact_including_missing=not bool(unequal.any()), first_divergence=(None if position is None else dict(
            symbol=symbols[position[0]], bar=position[1], timestamp=start+60*position[1],
            reference=None if not np.isfinite(a[tuple(position)]) else float(a[tuple(position)]),
            actual=None if not np.isfinite(b[tuple(position)]) else float(b[tuple(position)]))))


def _memory():
    import psutil
    memory = psutil.Process().memory_info()
    peak = getattr(memory, 'peak_wset', None)
    if peak is None and os.name != 'nt':
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    return dict(rss_mib=memory.rss/2**20, process_lifetime_peak_rss_mib=None if peak is None else peak/2**20)


def _production(rows, precisions, symbols, bars, chunk, bits):
    import torch
    from research.core.simulation.gpu.streaming import StreamingAnalysis
    from research.core.simulation.gpu.strategy_registry import FeatureSpec
    features = tuple(FeatureSpec(code, 0, 'indicator', code, code, (('nSamples',SAMPLES),))
                     for code in ('WMA','SMA'))
    engine = StreamingAnalysis(precisions, dict.fromkeys(symbols,features), precision=bits)
    output, inputs = [], []
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    try:
        for first in range(0,bars,chunk):
            piece = {symbol:dict(kline=dict(rows[symbol][first:first+chunk])) for symbol in symbols}
            prepared = engine.prepare(piece)
            output.append(prepared.features)
            inputs.append(prepared.prices[:,:,3])
        torch.cuda.synchronize()
        seconds = time.perf_counter()-begin
        memory = dict(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      additional_peak_allocated_mib=(torch.cuda.max_memory_allocated()-base)/2**20, **_memory())
        values = torch.cat(output,dim=1).double().cpu().numpy()
        close = torch.cat(inputs,dim=1).double().cpu().numpy()
    finally:
        engine.clear()
    if values.shape != (len(symbols), bars, 2):
        raise ValueError('Unexpected production output shape')
    return values, close, dict(seconds=seconds, symbol_minute_kips=bars*len(symbols)/seconds/1000, **memory)


def _diagnostic(close, digits, bits, kind, mode, refresh=0, samples=SAMPLES):
    import torch
    from research.core.simulation.gpu.analysis import _HEADER
    from research.core.simulation.gpu.runtime import compile_kernel
    dtype = torch.float64 if bits==64 else torch.float32
    x = torch.as_tensor(close, dtype=dtype,device='cuda').contiguous()
    digits = torch.tensor(digits,dtype=torch.int32,device='cuda')
    symbols,bars=x.shape
    source = ('typedef double real;\n' if bits==64 else 'typedef float real;\n')+_HEADER+_DIAGNOSTIC
    windows=compile_kernel(source,'windows',device=x.device)
    recurrence=compile_kernel(source,'recurrence',device=x.device)
    seeds,weights,raw,out=(torch.empty_like(x) for _ in range(4))
    scalars=tuple(ctypes.c_int(i) for i in (bars,symbols,samples,kind,mode))
    def invoke():
        windows((bars*symbols+255)//256,256,(x,seeds,weights,*scalars))
        recurrence((symbols+31)//32,32,(x,seeds,weights,digits,raw,out,*scalars,ctypes.c_int(refresh)))
    invoke()  # Compilation, staging and first launch excluded.
    torch.cuda.synchronize()
    timings=[]
    base=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(REPEATS):
        begin=time.perf_counter();invoke();torch.cuda.synchronize()
        timings.append(time.perf_counter()-begin)
    seconds=statistics.median(timings)
    timing=dict(seconds_median=seconds, seconds_samples=timings,
        symbol_minute_kips=bars*symbols/seconds/1000,
        resident_diagnostic_tensor_mib=(x.numel()*x.element_size()*5+digits.numel()*digits.element_size())/2**20,
        additional_launch_peak_mib=(torch.cuda.max_memory_allocated()-base)/2**20, **_memory())
    return raw.double().cpu().numpy(),out.double().cpu().numpy(),timing


@unittest.skipUnless(os.environ.get('ATM_STAGE8_ARITHMETIC')=='confirm', 'Opt-in Stage 8 arithmetic study')
class ArithmeticErrorStudyTests(unittest.TestCase):
    def test_sts_m_close_ema_delta_on_seven_day_archive(self):
        """One change: both price EMAs use old+(price-old)*alpha.

        Select independently with --case
        ArithmeticErrorStudyTests.test_sts_m_close_ema_delta_on_seven_day_archive.
        No standalone MMACD or whole STS S improvement is claimed.
        """
        import torch
        from gpu_regression_market import DEFAULT_ARCHIVE
        from test_optimizer_scale import PublicMarketReplayTests, _ARCHIVE
        from test_gpu_indicator_profile import settings
        from research.core.simulation.gpu.analysis import _HEADER
        from research.core.simulation.gpu.runtime import compile_kernel
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        if not torch.cuda.is_available():
            self.fail('Opted-in STS arithmetic research requires CUDA')
        diagnostic_path=Path(__file__).with_name('gpu_error_sts.cu')
        if not diagnostic_path.is_file():
            self.fail('Private STS diagnostic support file is missing: '+str(diagnostic_path)+
                      '. Restore the authorized local gpu_error_sts.cu support file to run this case.')
        sts_diagnostic=diagnostic_path.read_text(encoding='utf-8')
        symbols,raw,precisions=PublicMarketReplayTests()._markets()
        self.assertEqual(symbols,('BTCUSDT','ADAUSDT','XRPUSDT'))
        bars=10080
        self.assertTrue(all(len(raw[s]['kline'])==bars for s in symbols))
        start=min(raw[symbols[0]]['kline'])
        params=dict(settings()['STS'])
        specs=(FeatureSpec('M',0,'indicator','M','STS',tuple(params.items())),)
        def production(bits):
            engine=StreamingAnalysis(precisions,dict.fromkeys(symbols,specs),precision=bits)
            torch.cuda.synchronize();begin=time.perf_counter()
            try:
                prepared=engine.prepare(raw)
                torch.cuda.synchronize()
                seconds=time.perf_counter()-begin
                values=prepared.features[:,:,0].double().cpu().numpy()
                close=prepared.prices[:,:,3].clone()
            finally:engine.clear()
            return values,close,seconds
        baseline={}
        report=dict(study='stage8-sts-m-close-ema-delta-v1',symbols=symbols,bars=bars,start=start,
            params=params,precisions=precisions,python=sys.version,torch=torch.__version__,
            cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),platform=platform.platform(),
            production=[],diagnostics=[],
            change='Only fast/slow close EMA update: rounded(old+(price-old)*alpha, priceDigits). '
                'All seeds, signal EMA, delta, absolute EMA, normalization and missing gates unchanged.',
            limitations=['Isolated CUDA STS M trace is diagnostic, not a production implementation or performance forecast.',
                'A more accurate expression can still violate exact FP64 identity; no candidate is adopted here.',
                'Production seconds include unchanged StreamingAnalysis preparation; diagnostic seconds exclude staging and compilation.',
                'STS S, trading, account, NNA and standalone MMACD are outside this focused case.'])
        with Path(_ARCHIVE).open('rb') as source:
            report['market_archive_sha256']=hashlib.file_digest(source,'sha256').hexdigest()
        report['diagnostic_sha256']=hashlib.sha256((_HEADER+sts_diagnostic).encode()).hexdigest()
        for bits in (64,32):
            production(bits)  # Fresh-engine compilation/launch warmup.
            values,close,seconds=production(bits)
            baseline[bits]=(values,close)
            report['production'].append(dict(bits=bits,seconds=seconds,
                symbol_minute_kips=len(symbols)*bars/seconds/1000,**_memory()))
        failures=[]
        traces={}
        fields=('fast','slow','mmacd','signal','delta','absolute','M')
        for bits in (64,32):
            dtype=torch.float64 if bits==64 else torch.float32
            close=baseline[bits][1]
            data=torch.zeros((len(symbols),bars,6),dtype=dtype,device='cuda')
            data[:,:,5]=close
            digits=torch.tensor([precisions[s]['price'] for s in symbols],dtype=torch.int32,device='cuda')
            output=torch.empty((len(symbols),bars,7),dtype=dtype,device='cuda')
            source=('typedef double real;\n' if bits==64 else 'typedef float real;\n')+_HEADER+sts_diagnostic
            kernel=compile_kernel(source,'sts_trace',device=data.device)
            integers=tuple(ctypes.c_int(v) for v in (bars,len(symbols),params['MMACDFast'],
                params['MMACDSlow'],params['MMACDSignal']))
            scale=(ctypes.c_double if bits==64 else ctypes.c_float)(params['OSCScale'])
            for candidate in (0,1):
                args=(data,digits,output,*integers,scale,ctypes.c_int(candidate))
                kernel(1,32,args);torch.cuda.synchronize()
                timings=[]
                for _ in range(REPEATS):
                    begin=time.perf_counter();kernel(1,32,args);torch.cuda.synchronize()
                    timings.append(time.perf_counter()-begin)
                trace=output.double().cpu().numpy()
                traces[bits,candidate]=trace
                item=dict(bits=bits,candidate='delta_close_ema' if candidate else 'original_weighted_close_ema',
                    seconds_median=statistics.median(timings),seconds_samples=timings,
                    rounded_M_vs_production_fp64=_metrics(baseline[64][0],trace[:,:,6],symbols,start),
                    rounded_M_vs_same_precision_production=_metrics(baseline[bits][0],trace[:,:,6],symbols,start),
                    stages_vs_original_fp64={field:_metrics(traces[64,0][:,:,i],trace[:,:,i],symbols,start)
                        for i,field in enumerate(fields)}, **_memory())
                if not candidate and not item['rounded_M_vs_same_precision_production']['exact_including_missing']:
                    failures.append(f'STS M diagnostic FP{bits} control differs from production')
                report['diagnostics'].append(item)
                print('STAGE8_STS_M_DIAGNOSTIC',json.dumps(item,sort_keys=True),flush=True)
        values,_,_=production(64)
        report['production_fp64_after_diagnostics']=_metrics(baseline[64][0],values,symbols,start)
        if not report['production_fp64_after_diagnostics']['exact_including_missing']:
            failures.append('Unchanged production FP64 replay is not repeatable')
        report['candidate_preserves_production_fp64']=report['diagnostics'][1]['rounded_M_vs_production_fp64']['exact_including_missing']
        report['control_failures']=failures
        path=DEFAULT_ARCHIVE.parent/('stage8_arithmetic_sts_m_'+str(time.time_ns())+'.json')
        with path.open('x',encoding='utf-8') as output:
            json.dump(report,output,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)
        print('STAGE8_STS_M_REPORT',str(path),flush=True)
        self.assertFalse(failures,'; '.join(failures))

    def test_archived_wma_rolling_arithmetic(self):
        import torch
        from research.core.simulation.gpu.analysis import _HEADER
        from gpu_regression_market import Market, DEFAULT_ARCHIVE
        if not torch.cuda.is_available():
            self.fail('Opted-in arithmetic research requires CUDA; no CPU substitute')
        if not DEFAULT_ARCHIVE.is_file():
            self.fail('Preserved DEFAULT_ARCHIVE is missing; no fetch or replacement is permitted')
        started=time.perf_counter()
        report=dict(study='stage8-arithmetic-v1', python=sys.version, platform=platform.platform(),
            torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
            samples=SAMPLES, interval_seconds=60, repeats=REPEATS, production=[],diagnostics=[],
            scope='WMA and SMA raw indicator outputs only; no NNA, strategy, account or search claims',
            timing_scope='Production: unchanged StreamingAnalysis prepare including host piece assembly, staging and retained GPU outputs; '
                'one fence after all chunks; first fresh-engine warmup excluded. Diagnostics: resident tensors, two CUDA launches plus fence; '
                'compile, input staging and CPU output copy excluded. Timings are not interchangeable.',
            limitations=['Independent diagnostic changes must pass exact FP64 comparison before any adoption.',
                'Direct/current-window sums may improve mathematical accuracy yet differ from the original FP64 recurrence.',
                'Representation-only comparisons still include FP64 arithmetic error; they are controlled contrasts, not an additive error decomposition.',
                'Window scratch precomputes all windows for every diagnostic mode, including the baseline; diagnostic timing is not a production speed forecast.',
                'RAM peak is process lifetime high-water mark; CUDA peaks describe tensor allocations, not driver/context memory.'])
        failures=[]
        project=Path(__file__).resolve().parents[2]
        sources=('src/research/core/simulation/gpu/analysis.py',
            'src/research/core/simulation/gpu/streaming.py',
            'src/research/core/simulation/gpu/parallel_remaining.py',
            'sys/data/common/market-analysis/moving_average_weighted/analysis.py',
            'sys/data/common/market-analysis/moving_average_weighted/analysis.cu',
            'sys/data/common/market-analysis/moving_average_weighted/simulation_parallel.cu',
            'sys/data/common/market-analysis/moving_average_simple/simulation_parallel.cu')
        report['source_sha256']={name:hashlib.sha256((project/name).read_bytes()).hexdigest() for name in sources}
        report['header_sha256']=hashlib.sha256(_HEADER.encode()).hexdigest()
        report['diagnostic_sha256']=hashlib.sha256(_DIAGNOSTIC.encode()).hexdigest()
        with Market(DEFAULT_ARCHIVE) as market:
            symbols=tuple(market.markets)
            bars,start=market.bars,market.start
            report.update(symbols=symbols,bars=bars,start=start,last=market.last, archive_sha256=market.archive_id,
                          precisions=market.markets,history_policy='start cold at archive START, no pre-start warmup')
            rows={symbol:list(market.rows(symbol,'kline',start,market.last).items()) for symbol in symbols}
            report['input_missing_close']={s:sum(row[5] is None for _,row in rows[s]) for s in symbols}
            references={}
            for bits in (64,32):
                for chunk in (bars,1440,10080):
                    _production(rows,market.markets,symbols,bars,chunk,bits)  # fresh-engine warmup
                    runs=[]
                    for _ in range(REPEATS):
                        values,close,timing=_production(rows,market.markets,symbols,bars,chunk,bits)
                        runs.append(timing)
                    if chunk==bars:references[bits]=(values,close)
                    item=dict(bits=bits,chunk_bars=chunk,chunk_sizes=[min(chunk,bars-i) for i in range(0,bars,chunk)],
                        seconds_median=statistics.median(r['seconds'] for r in runs),runs=runs,fields={})
                    for column,code in enumerate(('WMA','SMA')):
                        item['fields'][code]=dict(vs_fp64=_metrics(references[64][0][:,:,column],values[:,:,column],symbols,start),
                            vs_same_precision_full=_metrics(references[bits][0][:,:,column],values[:,:,column],symbols,start),
                            first_7d_vs_fp64=_metrics(references[64][0][:,:10080,column],values[:,:10080,column],symbols,start))
                        if not item['fields'][code]['vs_same_precision_full']['exact_including_missing']:
                            failures.append(f'{code} production FP{bits} chunk {chunk} differs from full')
                    report['production'].append(item)
                    print('STAGE8_PRODUCTION',json.dumps(item,sort_keys=True),flush=True)
            digits=[market.markets[s]['price'] for s in symbols]
            report['representation_input']=_metrics(references[64][1],references[32][1],symbols,start)
            for column,code in enumerate(('WMA','SMA')):
                kind=1 if code=='WMA' else 0
                original_raw,original_out,_=_diagnostic(references[64][1],digits,64,kind,0)
                for bits in (64,32):
                    fixed_raw,fixed_out,_=_diagnostic(references[bits][1],digits,64,kind,0)
                    for name,mode,refresh in (('original_recurrence',0,0),('direct_window',1,0),
                            ('compensated_sums',2,0),('refresh_14',3,14),('refresh_1440',3,1440)):
                        raw,out,timing=_diagnostic(references[bits][1],digits,bits,kind,mode,refresh)
                        item=dict(code=code,bits=bits,candidate=name,timing=timing,
                            rounded_vs_production_fp64=_metrics(references[64][0][:,:,column],out,symbols,start),
                            rounded_vs_same_precision_production=_metrics(references[bits][0][:,:,column],out,symbols,start),
                            raw_vs_original_fp64=_metrics(original_raw,raw,symbols,start),
                            arithmetic_same_input_raw=_metrics(fixed_raw,raw,symbols,start),
                            arithmetic_same_input_rounded=_metrics(fixed_out,out,symbols,start),
                            input_representation_fp64_raw=_metrics(original_raw,fixed_raw,symbols,start),
                            input_representation_fp64_rounded=_metrics(original_out,fixed_out,symbols,start),
                            rounding_effect=_metrics(raw,out,symbols,start),
                            first_7d_vs_fp64=_metrics(references[64][0][:,:10080,column],out[:,:10080],symbols,start))
                        if mode==0 and not item['rounded_vs_same_precision_production']['exact_including_missing']:
                            failures.append(f'{code} diagnostic FP{bits} baseline differs from unchanged production')
                        report['diagnostics'].append(item)
                        print('STAGE8_DIAGNOSTIC',json.dumps(item,sort_keys=True),flush=True)
        report['control_failures']=failures
        report['total_seconds']=time.perf_counter()-started
        report['tradeoffs']=dict(original_recurrence='O(T+n) recurrence work; accumulated cancellation can persist indefinitely',
            direct_window='O(T*n) arithmetic, parallel window scratch, prevents long recurrence drift; can violate FP64 identity',
            compensated_sums='extra correction state and arithmetic at each add/subtract; does not eliminate product or input error',
            refresh_14='O(T+T*n/14) recurrence/refresh work, bounds recurrence age to 14 bars; operation order changes',
            refresh_1440='O(T+T*n/1440), less refresh cost and longer possible drift')
        path=DEFAULT_ARCHIVE.parent/('stage8_arithmetic_'+str(time.time_ns())+'.json')
        with path.open('x',encoding='utf-8') as output:
            json.dump(report,output,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)
        print('STAGE8_ARITHMETIC_REPORT',str(path),flush=True)
        self.assertFalse(failures,'; '.join(failures))
