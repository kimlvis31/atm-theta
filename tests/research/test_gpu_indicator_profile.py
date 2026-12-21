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
    def test_all_modules_use_shared_fp32_floor_without_module_overrides(self):
        from research.core.simulation.gpu.plugins import plugins
        from research.core.simulation.gpu.precision import effective_analysis_precision
        expected=set(settings())
        self.assertEqual(expected,set(_PACKAGES)|{'NNA'})
        for code in expected:
            with self.subTest(module=code):
                self.assertFalse(hasattr(plugins()[code],'MIN_PRECISION'))
        for requested,effective in ((16,32),(32,32),(64,64)):
            with self.subTest(requested=requested):
                self.assertEqual(effective_analysis_precision(requested),effective)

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
                    # NNA and strategy fields share one ordinary producer.
                    self.assertEqual(set(engine.states), {'TEST'})
                    self.assertEqual(engine.states['TEST']['engines'], {})
                    shared = engine.nna.inputs.states['TEST']['engines']
                    self.assertEqual(len(shared), len(cases) - 1)
                    self.assertEqual({key[2] for key in shared}, set(cases) - {'NNA'})
                    profiles = [item for item in shared.values() if isinstance(item, StreamingIVP)]
                    self.assertEqual(len(profiles), 1)
                    self.assertEqual(profiles[0].processed, 96)
                    self.assertTrue(all(item.processed == 96 for item in shared.values()))
                    print('MODULE_COVERAGE',precision,len(cases),','.join(cases),flush=True)
                finally:
                    engine.clear()


def ordinary_scalar_reference(code,parameters,rows,precision,*,tag='scalar',inspect_ptx=False,precisions=None):
    """Compile the module's canonical scalar body without a cache/stream adapter."""
    if precision not in (32,64):
        raise ValueError('Independent production reference requires explicit FP32 or FP64')
    import ctypes
    from unittest import mock
    from research.core.simulation.gpu.analysis import AnalysisCache,_HEADER
    from research.core.simulation.gpu.plugins import get_plugin
    from research.core.simulation.gpu import runtime
    carrier=64 if precision==64 else 32
    tables=cudaTables(rows,carrier)
    validator=object.__new__(AnalysisCache)
    validator.precisions=PRECISIONS if precisions is None else precisions
    _,packed=validator._parameters(code,parameters)
    fields=_PACKAGES[code][1]
    count=len(rows['kline'])
    dtype=torch.float64 if precision==64 else torch.float32
    output=torch.empty((len(fields),count),device='cuda',dtype=dtype)
    values=torch.tensor(packed,device='cuda',dtype=dtype)
    path=get_plugin(code).PATH/'analysis.cu'
    source='typedef '+('double' if precision==64 else 'float')+' real;\n'+_HEADER+path.read_text(encoding='utf-8')
    # A comment distinguishes this independent scalar witness from modules
    # already compiled by production; it changes no operands or instructions.
    source+='\n// independent ordinary indicator witness '+str(tag)+' '+code+' '+str(precision)+'\n'
    assembly=[]
    if inspect_ptx:
        selected,_=runtime._runtime_device('cuda')
        compile_ptx=selected._compile_ptx
        def capture(*args,**kwargs):
            result=compile_ptx(*args,**kwargs)
            assembly.append(result.decode('utf-8'))
            return result
        with mock.patch.object(selected,'_compile_ptx',side_effect=capture):
            kernel=runtime.compile_kernel(source,'generate_analysis',device='cuda')
    else:
        kernel=runtime.compile_kernel(source,'generate_analysis',device='cuda')
    empty=output.new_empty(0)
    arguments=tuple(tables.get(name,empty) for name in ('kline','depth','aggTrade','metric'))
    strides=tuple(ctypes.c_int(tables[name].shape[1] if name in tables else 0)
        for name in ('kline','depth','aggTrade','metric'))
    kernel(1,32,(*arguments,output,ctypes.c_int(count),*strides,values))
    return {name:output[index] for index,name in enumerate(fields)},assembly


def ordinary_protected_rows(bars=256,*,scale=4096.):
    """Large finite market values plus missing data and absolute minute clocks."""
    rows=marketRows(bars,missing=True)
    origin=1719792000
    for name,table in rows.items():
        for row in table.values():
            row[0]+=origin;row[1]+=origin
            columns=range(2,6) if name=='kline' else (
                range(2,14) if name=='depth' else range(2,len(row)-1))
            for column in columns:
                if row[column] is not None:
                    row[column]*=scale
        rows[name]={stamp+origin:row for stamp,row in table.items()}
    return rows


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required; no CPU fallback')
class NativeFP16PrimitiveTests(unittest.TestCase):
    def _primitive_outputs(self,values):
        import ctypes
        from research.core.simulation.gpu.analysis_fp16 import half_source
        from research.core.simulation.gpu.runtime import compile_kernel
        source=half_source()
        source+='''
extern "C" __global__ void native_half_primitive_witness(const float* input,float* output,int count) {
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=count)return;
 float a=input[row*2],b=input[row*2+1];
 output[row*5]=ah_add(a,b);output[row*5+1]=ah_sub(a,b);
 output[row*5+2]=ah_mul(a,b);output[row*5+3]=ah_div(a,b);
 output[row*5+4]=ah_sqrt(ah_abs(a));
}
'''
        kernel=compile_kernel(source,'native_half_primitive_witness',device='cuda')
        actual=torch.empty((len(values),5),device='cuda',dtype=torch.float32)
        kernel(1,32,(values,actual,ctypes.c_int(len(values))))
        return actual

    def test_half_primitives_match_independent_float16_scalar_arithmetic(self):
        values=torch.tensor([[.25,.125],[.33325,.5011],[1.001,.125],[-.731,-.231],
            [.03,.04]],device='cuda',dtype=torch.float32)
        actual=self._primitive_outputs(values)
        # Independent CPU binary16 operations, with no product CUDA helpers.
        operands=values.cpu().half()
        a,b=operands[:,0],operands[:,1]
        expected=torch.stack((a+b,a-b,a*b,a/b,a.abs().sqrt()),dim=1).float()
        torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0,equal_nan=True)

    def test_half_uses_ieee_range_and_subnormal_rounding(self):
        values=torch.tensor([[70000.,1.],[.003,.004],[2.**-25,1.]],device='cuda',dtype=torch.float32)
        actual=self._primitive_outputs(values).cpu()
        operands=values.cpu().half()
        a,b=operands[:,0],operands[:,1]
        expected=torch.stack((a+b,a-b,a*b,a/b,a.abs().sqrt()),dim=1).float()
        torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
        self.assertTrue(bool(torch.isinf(actual[0,:4]).all()))
        self.assertEqual(actual[2,2].item(),0.)

    def test_half_primitives_propagate_missing_and_report_ieee_overflow(self):
        from research.core.simulation.gpu.analysis_fp16 import validate_fp16_result
        values=torch.tensor([[float('nan'),.125],[0.,0.],[-0.,1.]],device='cuda',dtype=torch.float32)
        actual=self._primitive_outputs(values)
        self.assertTrue(bool(torch.isnan(actual[0]).all()))
        self.assertTrue(torch.equal(torch.isnan(actual[1]),torch.tensor([False,False,False,True,False],device='cuda')))
        self.assertTrue(bool(torch.signbit(actual[2,2])))
        self.assertTrue(bool(torch.signbit(actual[2,3])))
        validate_fp16_result(actual,'primitive missing witness')
        maximum=torch.finfo(torch.float32).max
        overflow=self._primitive_outputs(torch.tensor([[maximum,maximum]],device='cuda',dtype=torch.float32))
        self.assertTrue(bool(torch.isinf(overflow).any()))
        with self.assertRaisesRegex(OverflowError,'IEEE FP16'):
            validate_fp16_result(overflow,'primitive overflow witness')

@unittest.skipUnless(torch.cuda.is_available(),'CUDA required; no CPU fallback')
class IndicatorMinimumPrecisionTests(unittest.TestCase):
    def test_fp16_requests_all_15_modules_match_fp32_scalar_cache_parallel_chunks_and_previews(self):
        from research.core.simulation.gpu.analysis import AnalysisCache
        from research.core.simulation.gpu.parallel_analysis import ParallelIndicatorKernel
        cases={code:parameters for code,parameters in settings().items() if code not in ('IVP','NNA')}
        self.assertEqual(len(cases),15)
        rows=marketRows(256,missing=True)
        tables=cudaTables(rows,32)
        for code,parameters in cases.items():
            with self.subTest(module=code):
                expected,_=ordinary_scalar_reference(code,parameters,rows,32,tag=self.id())
                cache=AnalysisCache({0:tables},PRECISIONS,precision=16)
                try:
                    cached=cache.get(0,code,parameters)
                    for field in expected:
                        torch.testing.assert_close(cached[field],expected[field],rtol=0,atol=0,equal_nan=True)
                finally:cache.clear()
                actual=IndicatorContinuation(code,parameters,PRECISIONS,precision=16,device='cuda',max_bytes=64*2**20)
                self.assertEqual(actual.precision,32)
                self.assertIsInstance(actual.kernel,ParallelIndicatorKernel)
                chunks={field:[] for field in expected}
                begin=0
                for end in (1,3,16,40,200,256):
                    piece={name:values[begin:end] for name,values in tables.items()}
                    before=actual.state.clone()
                    forming=actual.preview({name:values[:1] for name,values in piece.items()})
                    torch.testing.assert_close(actual.state,before,rtol=0,atol=0,equal_nan=True)
                    preview=actual.advance(piece,commit=False)
                    torch.testing.assert_close(actual.state,before,rtol=0,atol=0,equal_nan=True)
                    observed=actual.advance(piece)
                    for field in expected:
                        torch.testing.assert_close(forming[field],expected[field][begin:begin+1],rtol=0,atol=0,equal_nan=True)
                        torch.testing.assert_close(preview[field],expected[field][begin:end],rtol=0,atol=0,equal_nan=True)
                        torch.testing.assert_close(observed[field],expected[field][begin:end],rtol=0,atol=0,equal_nan=True)
                        chunks[field].append(observed[field])
                    begin=end
                self.assertIsNotNone(actual.kernel.stages,'Fixture must execute the parallel stages')
                for field in expected:
                    torch.testing.assert_close(torch.cat(chunks[field]),expected[field],rtol=0,atol=0,equal_nan=True)
                print('MINIMUM_PRECISION_INDICATOR',json.dumps(dict(module=code,bars=256,requested=16,effective=32,
                    scalar_cache_exact=True,parallel_chunk_preview_exact=True,output_dtype='torch.float32')),
                    flush=True)

    def test_fp32_fp64_scalar_sources_and_outputs_remain_exact(self):
        from research.core.simulation.gpu.analysis import AnalysisCache
        cases={code:parameters for code,parameters in settings().items() if code not in ('IVP','NNA')}
        rows=marketRows(160,missing=True)
        for precision in (32,64):
            tables=cudaTables(rows,precision)
            cache=AnalysisCache({0:tables},PRECISIONS,precision=precision)
            try:
                for code,parameters in cases.items():
                    with self.subTest(module=code,precision=precision):
                        # The reference deliberately never calls the half source adapter.
                        expected,_=ordinary_scalar_reference(code,parameters,rows,precision,tag=self.id())
                        actual=cache.get(0,code,parameters)
                        for field in expected:
                            torch.testing.assert_close(actual[field],expected[field],rtol=0,atol=0,equal_nan=True)
            finally:cache.clear()

    def test_fp16_request_preserves_timestamps_and_large_prices_at_fp32(self):
        from research.core.simulation.gpu.analysis import AnalysisCache
        rows=ordinary_protected_rows(48,scale=1.)
        tables=cudaTables(rows,32)
        cache=AnalysisCache({0:tables},PRECISIONS,precision=16)
        try:
            output=cache.get(0,'SWING',{'swingRange':.02})
            reference,_=ordinary_scalar_reference('SWING',{'swingRange':.02},rows,32,tag=self.id())
            for field in reference:
                torch.testing.assert_close(output[field],reference[field],rtol=0,atol=0,equal_nan=True)
            times=output['LSTIMESTAMP']
            times=times[torch.isfinite(times)]
            self.assertGreater(len(times),0)
            self.assertTrue(bool(torch.isin(times,tables['kline'][:,0]).all()))
            self.assertTrue(bool((times>65504).all()))
        finally:cache.clear()
        large_rows=ordinary_protected_rows(16)
        large=cudaTables(large_rows,32)
        cache=AnalysisCache({0:large},PRECISIONS,precision=16)
        try:
            parameters=dict(start=.02,acceleration=.005,maximum=.2)
            output=cache.get(0,'PSAR',parameters)
            expected,_=ordinary_scalar_reference('PSAR',parameters,large_rows,32,tag=self.id())
            for field in expected:
                torch.testing.assert_close(output[field],expected[field],rtol=0,atol=0,equal_nan=True)
                self.assertFalse(bool(torch.isinf(output[field]).any()))
        finally:cache.clear()

    def test_fp16_request_keeps_engine_market_precision_independent(self):
        from research.core.simulation.gpu.pipeline import prepare_market
        rows=ordinary_protected_rows(8)
        specs=(FeatureSpec('close',0,'kline',5),)
        for engine,bits in ((32,torch.float32),(64,torch.float64)):
            with self.subTest(engine=engine):
                context=prepare_market({'BTC':rows},{'BTC':PRECISIONS},specs,
                    precision=16,engine_precision=engine,include_depth=True)
                try:
                    self.assertEqual(context.prices.dtype,bits)
                    self.assertEqual(context.depth.dtype,bits)
                    expected=torch.tensor([[[float('nan') if value is None else value for value in row[2:6]]
                        for row in rows['kline'].values()]],
                        device='cuda',dtype=bits)
                    torch.testing.assert_close(context.prices,expected,rtol=0,atol=0,equal_nan=True)
                finally:context.clear()


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required; no CPU fallback')
class WMARecurrenceTests(unittest.TestCase):
    def test_fp16_request_wma_uses_original_fp32_ordered_moving_sums(self):
        rows=marketRows(48)
        samples=3
        prices=[torch.tensor(row[5],dtype=torch.float32) for row in rows['kline'].values()]
        denominator=torch.tensor(float(samples),dtype=torch.float32)*(samples+1)/2
        expected=[float('nan')]*(samples-1)
        simple=torch.tensor(0.,dtype=torch.float32)
        weighted=torch.tensor(0.,dtype=torch.float32)
        for j in range(samples):
            simple=simple+prices[samples-1-j]
            weighted=weighted+prices[samples-1-j]*(samples-j)
        for index in range(samples-1,len(prices)):
            if index>=samples:
                previous=simple
                simple=(simple-prices[index-samples])+prices[index]
                weighted=(weighted-previous)+samples*prices[index]
            average=weighted/denominator
            expected.append(float(torch.tensor(round(float(average),PRECISIONS['price']),dtype=torch.float32)))
        reference=torch.tensor(expected,device='cuda',dtype=torch.float32)
        tables=cudaTables(rows,32)
        engine=IndicatorContinuation('WMA',{'nSamples':samples},PRECISIONS,
            precision=16,device='cuda',max_bytes=64*2**20)
        observed=engine.advance(tables)['WMA']
        torch.testing.assert_close(observed,reference,rtol=0,atol=0,equal_nan=True)
        split=IndicatorContinuation('WMA',{'nSamples':samples},PRECISIONS,
            precision=16,device='cuda',max_bytes=64*2**20)
        pieces=[]
        begin=0
        for end in (2,3,17,48):
            chunk={name:table[begin:end] for name,table in tables.items()}
            before=split.state.clone()
            preview=split.advance(chunk,commit=False)['WMA']
            torch.testing.assert_close(split.state,before,rtol=0,atol=0,equal_nan=True)
            values=split.advance(chunk)['WMA']
            torch.testing.assert_close(preview,reference[begin:end],rtol=0,atol=0,equal_nan=True)
            pieces.append(values)
            begin=end
        torch.testing.assert_close(torch.cat(pieces),reference,rtol=0,atol=0,equal_nan=True)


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
                        options = dict(precision = precision, device = 'cuda', max_bytes = 128 * 1024 * 1024)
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
              'ordinary and IVP requested16 compute32; IVP retains FP64 price grid; '
              'NNA ProfileModel inference remains FP32 in every mode; no hidden-register range claim',flush=True)
        for code,parameters in cases.items():
            if only not in (None,'ALL',code): continue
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
