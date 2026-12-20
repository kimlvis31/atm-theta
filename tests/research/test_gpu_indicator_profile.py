"""Opt-in fixed-data benchmarks. No DB, account or model files are used."""
import hashlib
import json
import os
import statistics
import time
import unittest

import psutil
import torch

from research.core.simulation.gpu.analysis import _PACKAGES
from research.core.simulation.gpu.ivp import StreamingIVP
from research.core.simulation.gpu.strategy_registry import FeatureSpec
from research.core.simulation.gpu.streaming import IndicatorContinuation, StreamingAnalysis
from test_gpu_analysis import PRECISIONS, STS_PARAMS, cudaTables, marketRows


def precision_range(value):
    """Observe a snapshot; half conversions never feed the production run."""
    value = value.detach().cpu()
    finite = value[torch.isfinite(value)].double()
    nonzero = finite[finite!=0].abs()
    half = finite.half().double()
    return dict(dtype=str(value.dtype),count=value.numel(),finite=finite.numel(),
        nan=int(torch.isnan(value).sum()),infinite=int(torch.isinf(value).sum()),
        minimum=float(finite.min()) if finite.numel() else None,
        maximum=float(finite.max()) if finite.numel() else None,
        minimum_nonzero_absolute=float(nonzero.min()) if nonzero.numel() else None,
        half_overflow=int((~torch.isfinite(half)).sum()),
        half_zeroed=int(((finite!=0)&(half==0)).sum()),half_changed=int((half!=finite).sum()))


def precision_error(actual, reference):
    if actual.shape!=reference.shape:
        raise ValueError('Precision comparison requires identical observation shapes')
    actual,reference = actual.detach().cpu().double(),reference.detach().cpu().double()
    both = torch.isfinite(actual)&torch.isfinite(reference)
    error = (actual[both]-reference[both]).abs()
    nonzero = both&(reference!=0)
    relative = ((actual[nonzero]-reference[nonzero])/reference[nonzero]).abs()
    equal = (actual==reference)|(torch.isnan(actual)&torch.isnan(reference))
    return dict(checked=actual.numel(),finite_pairs=int(both.sum()),exact_mismatch=int((~equal).sum()),
        nan_mismatch=int((torch.isnan(actual)^torch.isnan(reference)).sum()),
        nonfinite_mismatch=int((torch.isfinite(actual)^torch.isfinite(reference)).sum()),
        sign_mismatch=int(((actual.sign()!=reference.sign())&both).sum()),
        maximum_absolute=float(error.max()) if error.numel() else None,
        mean_absolute=float(error.mean()) if error.numel() else None,
        maximum_relative_nonzero_reference=float(relative.max()) if relative.numel() else None,
        reference_zero_changed=int(((reference==0)&(actual!=0)&both).sum()))


def settings():
    result = {code: {'nSamples': 14} for code in ('SMA', 'EMA', 'WMA', 'MST', 'NES', 'WOI', 'MFI', 'DMIxADX')}
    result.update(VOL = dict(nSamples = 14, MAType = 'EMA'),
                  BOL = dict(nSamples = 14, MAType = 'SMA', bandWidth = 2.),
                  STS = STS_PARAMS, PSAR = dict(start = .02, acceleration = .005, maximum = .2),
                  SWING = dict(swingRange = .02), TPD = dict(viewLength = 4, nSamples = 14, nSamplesMA = 5),
                  MMACD = dict(signal_nSamples = 4, activatedMAs = [3, 5, 8], maxMANSamples = 8,
                               activatedMAPairs = [(3, 5), (3, 8), (5, 8)]),
                  IVP = dict(nSamples = 5, gammaFactor = .1, deltaFactor = 1., prominence = .01, distance = 2, height = 0.),
                  NNA = dict(nnCode = 'profile'))
    return result


class ProfileModel:
    def __init__(self):
        with torch.random.fork_rng(devices = []):
            torch.random.default_generator.manual_seed(419)
            self.model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(16, 32),
                torch.nn.ReLU(), torch.nn.Linear(32, 1), torch.nn.Sigmoid()).eval().cuda()

    def getInputs(self):
        return [dict(source = 'raw', target = 'metric', field = 'OPENINTEREST', normalization = 'minmax')]

    def getNKlines(self):
        return 16

    def getDevice(self):
        return 'cuda'

    def forward(self, inputData):
        with torch.no_grad():
            return self.model(inputData.float())


class PrecisionProfileStatistics(unittest.TestCase):
    def test_fp16_source_policy_covers_all_ordinary_modules_without_changing_fp32_fp64(self):
        from research.core.simulation.gpu.analysis_precision import (
            apply_analysis_precision,HALF_PARAMETERS,HALF_SMOOTHING,NO_HALF_REASON)
        from research.core.simulation.gpu.parallel_analysis import ParallelIndicatorKernel
        from research.core.simulation.gpu.streaming import _continuation_source
        ordinary = set(settings())-{'IVP','NNA'}
        self.assertEqual(set(HALF_PARAMETERS)|HALF_SMOOTHING|set(NO_HALF_REASON),ordinary)
        for code in ordinary:
            source = 'typedef float real;\n'+_continuation_source(code)
            for bits in (32,64):
                self.assertIs(apply_analysis_precision(source,code,bits),source)
            actual = apply_analysis_precision(source,code,16)
            if code in NO_HALF_REASON:self.assertIs(actual,source)
            else:
                self.assertIn('cvt.rn.f16.f32',actual)
                self.assertIn('fabsf(x)>=0.00006103515625f',actual)
                self.assertIn('fabsf(x)<=65504.0f',actual)
                if code in HALF_SMOOTHING:self.assertIn('=research_half_coefficient((real)2/',actual)
            kernel = ParallelIndicatorKernel(code,16,'cuda',None)
            if kernel.parallel_available:
                parallel = kernel._source()
                self.assertEqual('cvt.rn.f16.f32' in parallel,code not in NO_HALF_REASON)

    def test_ranges_distinguish_missing_overflow_and_nonzero_values_rounded_to_zero(self):
        report = precision_range(torch.tensor([0.,1.,65504.,70000.,2.**-26,float('nan'),float('inf'),-1.],dtype=torch.float64))
        self.assertEqual((report['finite'],report['nan'],report['infinite']),(6,1,1))
        self.assertEqual((report['half_overflow'],report['half_zeroed'],report['half_changed']),(1,1,2))
        self.assertEqual((report['minimum'],report['maximum']),(-1.,70000.))
        self.assertEqual(report['minimum_nonzero_absolute'],2.**-26)

    def test_errors_count_missing_sign_and_zero_changes_without_relative_epsilon(self):
        report = precision_error(torch.tensor([1.25,0.,-1.,float('nan'),5.]),
                                 torch.tensor([1.,0.,1.,float('nan'),float('nan')]))
        self.assertEqual((report['checked'],report['finite_pairs'],report['exact_mismatch']),(5,3,3))
        self.assertEqual((report['nan_mismatch'],report['nonfinite_mismatch'],report['sign_mismatch']),(1,1,1))
        self.assertEqual((report['maximum_absolute'],report['mean_absolute']),(2.,.75))
        self.assertEqual(report['maximum_relative_nonzero_reference'],2.)
        with self.assertRaises(ValueError):precision_error(torch.zeros(2),torch.zeros(3))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class IndicatorCoverage(unittest.TestCase):
    def test_native_half_coefficients_preserve_unsafe_values_and_psar_order(self):
        import ctypes
        from research.core.simulation.gpu.analysis_precision import apply_analysis_precision
        from research.core.simulation.gpu.runtime import compile_kernel
        source = apply_analysis_precision(r'''
extern "C" __global__ void coefficients(const float *input,float *out,int N) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N){float alpha=research_half_coefficient(input[i]);out[i]=alpha;out[N+i]=research_half_complement(alpha);}
}
extern "C" __global__ void psar_parameters(const float *input,float *out) {
    int i=threadIdx.x;if(i<3)out[i]=research_psar_parameter(input,i);
}
''','EMA',16)
        values = torch.tensor([2/15,.02,0.,2.**-14,2.**-20,70000.,float('nan'),float('inf')],device='cuda')
        out = torch.empty((2,len(values)),device='cuda')
        compile_kernel(source,'coefficients',device='cuda')(1,32,(values,out,ctypes.c_int(len(values))))
        expected = values.clone()
        expected[:4] = values[:4].half().float()
        complement = 1-expected
        proposed = (torch.ones_like(values[:4],dtype=torch.float16)-expected[:4].half()).float()
        complement[:4] = torch.where(expected[:4]+proposed==1,proposed,complement[:4])
        torch.testing.assert_close(out[0],expected,rtol=0,atol=0,equal_nan=True)
        torch.testing.assert_close(out[1],complement,rtol=0,atol=0,equal_nan=True)
        self.assertEqual((out[0,3]+out[1,3]).item(),1.)
        # The two valid FP32 bounds collapse to one half number. Preserve their
        # ordering while the independent acceleration still uses native half.
        params = torch.tensor([.200001,.005,.200002],device='cuda')
        self.assertEqual(params[0].half().item(),params[2].half().item())
        actual = torch.empty_like(params)
        compile_kernel(source,'psar_parameters',device='cuda')(1,32,(params,actual))
        torch.testing.assert_close(actual[[0,2]],params[[0,2]],rtol=0,atol=0)
        self.assertEqual(actual[1].item(),params[1].half().float().item())

    def test_all_registered_indicators_across_modes(self):
        """Small coverage check. No benchmark, retries, DB or model files."""
        from research.core.simulation.gpu.plugins import plugins
        cases = settings()
        self.assertEqual(set(cases), set(_PACKAGES) | {'NNA'})
        ordinary = set(cases) - {'IVP','NNA'}
        self.assertEqual({name for name in ordinary if plugins()[name].PARALLEL}, ordinary)
        rows = marketRows(96)
        specs = tuple(FeatureSpec(code,0,'indicator','NNA' if code=='NNA' else _PACKAGES[code][1][-1],
                        code,tuple(params.items()),closed=code!='NNA') for code,params in cases.items())
        model = ProfileModel()
        for precision in (16,32,64):
            with self.subTest(precision=precision):
                engine = StreamingAnalysis({'TEST':PRECISIONS},{'TEST':specs},precision=precision,
                                           models={'profile':model})
                try:
                    result = engine.prepare({'TEST':rows})
                    self.assertEqual(tuple(result.features.shape),(1,96,len(cases)))
                    self.assertEqual(result.features.dtype,torch.float64 if precision==64 else torch.float32)
                    valid = torch.isfinite(result.features[0]).any(dim=0).tolist()
                    self.assertFalse([name for name,ok in zip(cases,valid) if not ok and name!='IVP'])
                    self.assertTrue(any(isinstance(item, StreamingIVP) and item.processed==96
                        for item in engine.states['TEST']['engines'].values()))
                    print('MODULE_COVERAGE',precision,len(cases),','.join(cases),flush=True)
                finally:
                    engine.clear()


@unittest.skipUnless(os.environ.get('ATM_PROFILE_INDICATORS') == 'confirm' and torch.cuda.is_available(),
                     'Opt-in offline CUDA indicator profile')
class IndicatorProfile(unittest.TestCase):
    def measure(self, name, precision, bars, execute):
        process = psutil.Process()
        times, peaks, rss = [], [], []
        reference = None
        cold_seconds = None
        for run in range(4):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            used = torch.cuda.memory_allocated()
            start = time.perf_counter()
            output = execute()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not run: cold_seconds = elapsed
            if run:
                times.append(elapsed)
                peaks.append(torch.cuda.max_memory_allocated() - used)
                rss.append(process.memory_info().rss)
            digest = hashlib.sha256()
            for key, vector in sorted(output.items()):
                self.assertEqual(vector.size(0), bars)
                digest.update(key.encode())
                digest.update(vector.contiguous().cpu().numpy().tobytes())
            if reference is None:
                reference = digest.hexdigest()
            self.assertEqual(reference, digest.hexdigest(), name)
            del output
        seconds = statistics.median(times)
        print('PROFILE', name, precision, bars, round(seconds * 1000, 4), round(bars / seconds / 1000, 3),
              max(peaks), max(rss), reference, flush = True)
        return dict(cold_seconds=cold_seconds,warm_seconds=times,median_seconds=seconds,
                    median_kips=bars/seconds/1000,peak_additional_cuda_bytes=max(peaks),rss_bytes=max(rss),sha256=reference)

    def test_profiles(self):
        if os.environ.get('ATM_PROFILE_PRECISION') == 'confirm':
            return self.precision_profiles()
        if os.environ.get('ATM_PROFILE_MA') == 'confirm':
            return self.moving_averages()
        if os.environ.get('ATM_PROFILE_ACCOUNT') == 'confirm':
            return self.account_history()
        if os.environ.get('ATM_PROFILE_IVP_LAYOUT') == 'confirm':
            return self.ivp_layout()
        if os.environ.get('ATM_PROFILE_LONG') == 'confirm':
            return self.long_profiles()
        if os.environ.get('ATM_PROFILE_PAIRED') in ('confirm', 'ivp'):
            return self.paired_profiles()
        cases = settings()
        self.assertEqual(set(cases), set(_PACKAGES) | {'NNA'})
        count = int(os.environ.get('ATM_PROFILE_BARS', 43200))
        self.assertIn(count, (1440, 4320, 43200))
        only = os.environ.get('ATM_PROFILE_MODULE')
        if only:
            self.assertIn(only, (*cases, 'ALL'))
        rows = marketRows(count)
        model = ProfileModel()
        for precision in (16, 32, 64):
            carrier = 64 if precision == 64 else 32
            tables = cudaTables(rows, carrier)
            ivp_tables = cudaTables(rows, 64) if carrier != 64 else tables
            for code, params in cases.items():
                if only and only != code:
                    continue
                with self.subTest(code = code, precision = precision):
                    if code == 'NNA':
                        self.multi('NNA', precision, {'NNA': params}, rows, model)
                        continue
                    def run():
                        options = dict(precision = precision if code == 'IVP' else carrier, device = 'cuda', max_bytes = 128 * 1024 * 1024)
                        engine = (StreamingIVP(params, PRECISIONS, **options) if code == 'IVP' else
                                  IndicatorContinuation(code, params, PRECISIONS, **options))
                        return engine.advance(ivp_tables if code == 'IVP' else tables)
                    self.measure(code, precision, count, run)
            if not only or only == 'ALL':
                self.multi('ALL', precision, cases, rows, model)

    def precision_profiles(self):
        """Measure unchanged streaming calls; inspect endpoint state separately.

        ATM_PROFILE_INDICATORS=confirm ATM_PROFILE_PRECISION=confirm enables
        this report. ATM_PROFILE_BARS and ATM_PROFILE_MODULE retain their usual
        meanings. FP64 GPU is the reference, not a replacement CPU oracle.
        Register/local scratch is not exposed by the production kernels: state
        ranges describe the completed-run checkpoint, not every hidden operand.
        """
        from research.core.simulation.gpu.analysis import _TABLE_COLUMNS
        from research.core.simulation.gpu.market_input import array_payload
        cases = settings()
        self.assertEqual(len(cases),17)
        count = int(os.environ.get('ATM_PROFILE_BARS','4320'))
        self.assertIn(count,(1440,4320,43200))
        only = os.environ.get('ATM_PROFILE_MODULE')
        self.assertIn(only,(None,'ALL',*cases))
        rows,model = marketRows(count,missing=True),ProfileModel()
        raw_ranges = {}
        for target,table in rows.items():
            values = torch.from_numpy(array_payload(table.values(),target)['values'])
            raw_ranges[target] = {str(column):precision_range(values[:,column]) for column in range(_TABLE_COLUMNS[target])}
        print('PRECISION_INPUT_RANGE',json.dumps(raw_ranges,sort_keys=True,allow_nan=False),flush=True)
        print('PRECISION_SCOPE','unchanged production StreamingAnalysis.prepare; timing includes preparation and cleanup; '
              'checkpoint copies/casts/errors excluded from timing; half probes are observations only; '
              'ordinary requested16 uses guarded native half coefficients with protected FP32 market arithmetic; '
              'SMA/WMA retain32 (no independent safe floating coefficient); IVP half coefficients/FP32 accumulation/FP64 grid; '
              'NNA ProfileModel inference remains FP32 in every mode; no hidden-register range claim',flush=True)
        for code,parameters in cases.items():
            if only not in (None,'ALL',code): continue
            from research.core.simulation.gpu.analysis_precision import HALF_PARAMETERS,HALF_SMOOTHING,NO_HALF_REASON
            half_policy = dict(smoothing_coefficients=code in HALF_SMOOTHING,
                parameter_slots=HALF_PARAMETERS.get(code,()),
                non_application_reason=NO_HALF_REASON.get(code),
                protected='market values, time, integer counts, accumulations and rounded feedback use selected FP32/FP64 carrier',
                guards='finite normal half range; unit-sum smoothing complement; PSAR start<maximum')
            fields = ('NNA',) if code=='NNA' else _PACKAGES[code][1]
            specs = tuple(FeatureSpec(code+'_'+field,0,'indicator',field,code,tuple(parameters.items()),
                                      closed=code!='NNA') for field in fields)
            references = {}
            for bits in (64,32,16):
                def execute(capture=False):
                    stream = StreamingAnalysis({'TEST':PRECISIONS},{'TEST':specs},precision=bits,
                        models={'profile':model},max_bytes=128*1024*1024)
                    checkpoint = {}
                    try:
                        prepared = stream.prepare({'TEST':rows})
                        output = {field:prepared.features[0,:,index] for index,field in enumerate(fields)}
                        if capture:
                            engines = stream.states['TEST']['engines'].values()
                            for engine in engines:
                                for name in ('state','parameters','metadata_state','profile_metadata'):
                                    value = getattr(engine,name,None)
                                    if value is not None:
                                        for slot in range(value.numel()):
                                            checkpoint[name+'['+str(slot)+']'] = value.reshape(-1)[slot:slot+1].detach().cpu().clone()
                                profile = getattr(engine,'previous_profile',None)
                                if profile is not None:checkpoint['previous_profile'] = profile.detach().cpu().clone()
                                tail = engine.tail
                                if isinstance(tail,torch.Tensor):tail = {'kline':tail}
                                for target,value in tail.items():
                                    for column in range(value.shape[1]):
                                        checkpoint['tail.'+target+'['+str(column)+']'] = value[:,column].detach().cpu().clone()
                                tail = getattr(engine,'output_tail',None)
                                if tail is not None:
                                    for index,field in enumerate(engine.names):
                                        checkpoint['output_tail.'+field] = tail[index].detach().cpu().clone()
                        return (output,checkpoint) if capture else output
                    finally:
                        stream.clear()
                timing = self.measure('PRECISION_'+code,bits,count,execute)
                output,checkpoint = execute(capture=True)
                output = {name:value.detach().cpu().clone() for name,value in output.items()}
                observation = dict(output=output,checkpoint=checkpoint)
                errors = {str(reference_bits):{kind:{name:precision_error(value,references[reference_bits][kind][name])
                    for name,value in values.items()} for kind,values in observation.items()} for reference_bits in references}
                print('PRECISION_REPORT',json.dumps(dict(module=code,requested_bits=bits,bars=count,
                    ordinary_half_policy=half_policy if code not in ('IVP','NNA') else None,
                    timing=timing,reference='FP64 GPU / FP32 GPU',checkpoint_scope='completed run only',
                    output_ranges={name:precision_range(value) for name,value in output.items()},
                    checkpoint_ranges={name:precision_range(value) for name,value in checkpoint.items()},
                    errors=errors),sort_keys=True,allow_nan=False),flush=True)
                if bits!=16:references[bits] = observation

    def moving_averages(self):
        """Benchmark both unedited adapter revisions in alternating order on identical inputs."""
        from pathlib import Path
        import subprocess
        import sys
        import types
        from research.core.simulation.gpu import parallel_remaining
        root = Path(__file__).resolve().parents[2]
        filename = Path(parallel_remaining.__file__)
        revision = '689a44dffef6f9af9228c9b0e10882101aceee8d'
        source = subprocess.check_output(['git', 'show', revision + ':' + filename.relative_to(root).as_posix()],
                                         cwd = root)
        name = parallel_remaining.__name__
        prior = types.ModuleType(name)
        prior.__package__, prior.__file__ = parallel_remaining.__package__, str(filename)
        exec(compile(source, prior.__file__, 'exec'), vars(prior))
        cases, rows = settings(), marketRows(43200)
        for bits in (32, 64):
            tables = cudaTables(rows, bits)
            for code in ('SMA', 'EMA', 'WMA', 'VOL'):
                timings = {prior: [], parallel_remaining: []}
                for trial in range(7):
                    outputs = {}
                    for module in (tuple(timings) if trial % 2 else tuple(reversed(timings))):
                        sys.modules[name] = module
                        try:
                            indicator = IndicatorContinuation(code, cases[code], PRECISIONS, precision = bits,
                                device = 'cuda', max_bytes = 128 * 1024 * 1024)
                            torch.cuda.synchronize()
                            start = time.perf_counter()
                            outputs[module] = indicator.advance(tables)
                            torch.cuda.synchronize()
                            if trial:
                                timings[module].append((time.perf_counter() - start) * 1000)
                        finally:
                            sys.modules[name] = parallel_remaining
                    torch.testing.assert_close(outputs[prior], outputs[parallel_remaining], rtol = 0, atol = 0, equal_nan = True)
                print('MA_PAIRED', code, bits, *(round(statistics.median(v), 4) for v in timings.values()), flush = True)

    def account_history(self):
        """Compare the snapshot dispatch with the previous inline ledger on the same GPU."""
        from pathlib import Path
        import subprocess
        import types
        from research.core.simulation.gpu import engine
        root = Path(__file__).resolve().parents[2]
        filename = Path(engine.__file__)
        revision = '689a44dffef6f9af9228c9b0e10882101aceee8d'
        source = subprocess.check_output(['git', 'show', revision + ':' + filename.relative_to(root).as_posix()],
                                         cwd = root)
        prior = types.ModuleType(engine.__name__ + '_prior')
        prior.__package__, prior.__file__ = engine.__package__, str(filename)
        exec(compile(source, prior.__file__, 'exec'), vars(prior))
        bars, symbols = 4320, 5
        times = torch.arange(bars, device = 'cuda', dtype = torch.float64)
        base = 100 + (times % 17 - 8) / 8
        prices = torch.stack((base, base+2, base-2, base), -1).expand(symbols,-1,-1).contiguous()
        signals = torch.stack((torch.where(times % 73 < 38, 1., -1.), (times % 9) / 10), -1)
        signals = signals.expand(symbols,-1,-1).contiguous()
        configs = [engine.SymbolConfig(allocation_ratio = 1/symbols, isolated = index % 2 == 0,
                                       leverage = 2) for index in range(symbols)]
        for bits in (32, 64):
            timings = {prior: [], engine: []}
            peaks = dict.fromkeys(timings, 0)
            for trial in range(5):
                results = {}
                for module in ((prior, engine) if trial % 2 else (engine, prior)):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    used = torch.cuda.memory_allocated()
                    start = time.perf_counter()
                    results[module] = module.GPUSimulator().evaluate(prices, signals, [[1.]], configs,
                        precision = bits, record_events = True, initial_balance = 100000.)
                    torch.cuda.synchronize()
                    if trial:
                        timings[module].append((time.perf_counter() - start) * 1000)
                        peaks[module] = max(peaks[module], torch.cuda.max_memory_allocated() - used)
                for field in ('account_history', 'stats', 'positions', 'events'):
                    torch.testing.assert_close(getattr(results[prior], field), getattr(results[engine], field),
                                               rtol = 0, atol = 0, equal_nan = True)
                self.assertGreater(results[engine].field('trade_count').item(), 0)
                del results
            print('ACCOUNT', bits, bars, symbols, *(round(statistics.median(v), 4) for v in timings.values()),
                  *peaks.values(), flush = True)

    def ivp_layout(self):
        """Inspect the production metadata pass without changing any input or kernel."""
        import ctypes
        rows = marketRows(43200)
        candles = cudaTables(rows, 64)['kline'].contiguous()
        engine = StreamingIVP(settings()['IVP'], PRECISIONS, precision = 64,
                              device = 'cuda', max_bytes = 128 * 1024 * 1024)
        bars, stride = candles.shape
        metadata = candles.new_empty((bars, 3))
        engine._metadata(1, 1, (candles, metadata, engine.metadata_state.clone(),
            *(ctypes.c_int(i) for i in (bars, stride, engine.samples, engine.digits)), ctypes.c_double(engine.gamma)))
        layout = metadata.cpu().tolist()
        counts = [int(bins) for _, bins, _ in layout]
        self.assertGreater(max(counts), 0)
        print('IVP_LAYOUT', bars, min(counts), statistics.median(counts), max(counts),
              'resizes', sum(a[:2] != b[:2] for a, b in zip(layout, layout[1:])), flush = True)

    def paired_profiles(self):
        """Alternate the prior dispatcher and current one on identical resident inputs."""
        import subprocess
        import types
        from pathlib import Path
        from research.core.simulation.gpu import streaming
        root = Path(__file__).resolve().parents[2]
        ivp_only = os.environ.get('ATM_PROFILE_PAIRED') == 'ivp'
        if ivp_only:
            from research.core.simulation.gpu import ivp as streaming
        filename = Path(streaming.__file__)
        revision = 'c08cb394947e8f5e22cbd26325f21d00dcdfc26a'
        source = subprocess.check_output(['git', 'show', revision + ':' + filename.relative_to(root).as_posix()],
                                         cwd = root)
        prior = types.ModuleType(streaming.__name__ + '_prior')
        prior.__package__, prior.__file__ = streaming.__package__, str(filename)
        exec(compile(source, prior.__file__, 'exec'), vars(prior))
        cases = settings()
        rows = marketRows(43200)
        for bits in ((64,) if ivp_only else (32, 64)):
            tables = cudaTables(rows, bits)
            for code in (('IVP',) if ivp_only else ('SMA', 'EMA', 'WMA', 'MST', 'VOL', 'PSAR', 'SWING', 'TPD')):
                timings = {prior: [], streaming: []}
                for trial in range(5):
                    results = {}
                    for module in ((prior, streaming) if trial % 2 else (streaming, prior)):
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        options = dict(precision = bits, device = 'cuda', max_bytes = 128 * 1024 * 1024)
                        engine = (module.StreamingIVP(cases[code], PRECISIONS, **options) if ivp_only else
                                  module.IndicatorContinuation(code, cases[code], PRECISIONS, **options))
                        results[module] = engine.advance(tables)
                        torch.cuda.synchronize()
                        if trial:
                            timings[module].append((time.perf_counter() - start) * 1000)
                    torch.testing.assert_close(results[prior], results[streaming], rtol = 0, atol = 0, equal_nan = True)
                print('PAIRED', code, bits, *(round(statistics.median(values), 4) for values in timings.values()), flush = True)

    def long_profiles(self):
        """Run two whole 30-day groups plus one bar using the production streaming API."""
        cases = settings()
        model = ProfileModel()
        specs = tuple(FeatureSpec(code, 0, 'indicator', 'NNA' if code == 'NNA' else _PACKAGES[code][1][-1],
                                  code, tuple(params.items()), closed = code != 'NNA') for code, params in cases.items())
        specs += (FeatureSpec('closed60', 5, 'indicator', 'MST', 'MST', (('nSamples', 5),)),
                  FeatureSpec('forming60', 5, 'indicator', 'EMA', 'EMA', (('nSamples', 7),), closed = False),
                  FeatureSpec('forming60b', 5, 'indicator', 'SMA', 'SMA', (('nSamples', 13),), closed = False))
        days = 30 * 1440
        count = days * 2 + 1
        rows = marketRows(count, missing = True)
        symbols = ('BTCUSDT', 'ETHUSDT', 'XRPUSDT')
        reference = []
        for width in (1, 3):
            selected = symbols[:width]
            stream = StreamingAnalysis(dict.fromkeys(selected, PRECISIONS), dict.fromkeys(selected, specs),
                                       precision = 64, models = {'profile': model})
            elapsed, begin = 0., 0
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            try:
                for index, end in enumerate((days, days * 2, count)):
                    chunk = {name: {stamp: records[stamp] for stamp in range(begin * 60, end * 60, 60)}
                             for name, records in rows.items()}
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    result = stream.prepare(dict.fromkeys(selected, chunk))
                    torch.cuda.synchronize()
                    elapsed += time.perf_counter() - start
                    self.assertEqual(result.features.shape, (width, end - begin, len(specs)))
                    if width == 1:
                        reference.append(result.features[0].cpu())
                    for output in result.features:
                        torch.testing.assert_close(output.cpu(), reference[index], rtol = 0, atol = 0, equal_nan = True)
                    print('LONG_CHUNK', width, end, elapsed, flush = True)
                    del result, chunk
                    begin = end
                print('LONG_PROFILE', width, count, round(elapsed, 4), round(count / elapsed / 1000, 3),
                      torch.cuda.max_memory_allocated() - base, psutil.Process().memory_info().rss, flush = True)
            finally:
                stream.clear()

    def multi(self, name, precision, cases, rows, model):
        specs = tuple(FeatureSpec(code, 0, 'indicator', 'NNA' if code == 'NNA' else _PACKAGES[code][1][-1],
                                  code, tuple(params.items()), closed = code != 'NNA') for code, params in cases.items())
        def run():
            stream = StreamingAnalysis({'BTCUSDT': PRECISIONS}, {'BTCUSDT': specs},
                precision = precision, models = {'profile': model})
            result = stream.prepare({'BTCUSDT': rows})
            return {name: result.features[0]}
        self.measure(name, precision, len(rows['kline']), run)
