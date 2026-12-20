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
                    self.assertTrue(any(isinstance(item, StreamingIVP) and item.processed==96
                        for item in engine.states['TEST']['engines'].values()))
                    print('MODULE_COVERAGE',precision,len(cases),','.join(cases),flush=True)
                finally:
                    engine.clear()


def ordinary_scalar_reference(code,parameters,rows,precision,*,tag='scalar',inspect_ptx=False,precisions=None):
    """Compile the module's canonical scalar body without a cache/stream adapter."""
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
    if precision==16:
        from research.core.simulation.gpu.analysis_fp16 import apply_fp16_source
        source=apply_fp16_source(source,code,kind='scalar')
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


def ordinary_protected_rows(bars=256):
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
                    row[column]*=4096.
        rows[name]={stamp+origin:row for stamp,row in table.items()}
    return rows


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required; no CPU fallback')
class NativeOrdinaryFP16Tests(unittest.TestCase):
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

    def test_scaled_half_primitives_match_independent_power_of_two_oracle(self):
        import math
        values=torch.tensor([[.003,.004],[70000.125,88888.75],[1e20,1e10],[1e-20,1e-10],[-1e25,1e5],
            [1e-30,1e-6]],device='cuda',dtype=torch.float32)
        def half(value):return float(torch.tensor(value,dtype=torch.float32).half())
        def single(value):return float(torch.tensor(value,dtype=torch.float32))
        expected=[]
        for a,b in values.cpu().tolist():
            # Independent frexp/ldexp and CPU binary16 operations implement
            # the declared mantissa/exponent contract, never a product helper.
            common=math.frexp(max(abs(a),abs(b)))[1]
            left,right=half(math.ldexp(a,-common)),half(math.ldexp(b,-common))
            added=single(math.ldexp(half(left+right),common))
            subtracted=single(math.ldexp(half(left-right),common))
            ma,ea=math.frexp(a);mb,eb=math.frexp(b)
            multiplied=single(math.ldexp(half(half(ma)*half(mb)),ea+eb))
            divided=single(math.ldexp(half(half(ma)/half(mb)),ea-eb))
            mantissa,exponent=math.frexp(abs(a))
            if exponent%2:mantissa*=2;exponent-=1
            root=half(float(torch.tensor(half(mantissa),dtype=torch.float32).sqrt()))
            rooted=single(math.ldexp(root,exponent//2))
            expected.append([added,subtracted,multiplied,divided,rooted])
        actual=self._primitive_outputs(values)
        self.assertTrue(bool(torch.isfinite(actual).all()))
        torch.testing.assert_close(actual.cpu(),torch.tensor(expected,dtype=torch.float32),rtol=0,atol=0)
        # Keep the former failing sample: protecting its exponent is supposed
        # to avoid binary16's subnormal product rounding, not reproduce it.
        pure_half=(values[0,0].cpu().half()*values[0,1].cpu().half()).float()
        self.assertNotEqual(actual[0,2].item(),pure_half.item())

    def test_half_primitives_propagate_missing_and_reject_protected_carrier_overflow(self):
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
        with self.assertRaisesRegex(OverflowError,'protected FP32 carrier'):
            validate_fp16_result(overflow,'primitive overflow witness')

    def test_all_15_modules_emit_real_half_arithmetic_and_match_scalar_streams(self):
        import re
        from research.core.simulation.gpu.analysis import AnalysisCache
        from research.core.simulation.gpu.parallel_analysis import ParallelIndicatorKernel
        cases={code:parameters for code,parameters in settings().items() if code not in ('IVP','NNA')}
        self.assertEqual(len(cases),15)
        rows=marketRows(256,missing=True)
        tables=cudaTables(rows,32)
        for code,parameters in cases.items():
            with self.subTest(module=code):
                expected,assembly=ordinary_scalar_reference(code,parameters,rows,16,tag=self.id(),inspect_ptx=True)
                self.assertEqual(len(assembly),1,'The independent native witness must compile on this device')
                # Conversion alone cannot satisfy this: inspect arithmetic PTX
                # emitted for the actual module's scalar kernel.
                half_operations=re.findall(r'\b(?:add|sub|mul|fma|min|max)(?:\.[A-Za-z0-9_]+)*\.f16(?:x2)?\b',assembly[0])
                self.assertGreater(len(half_operations),0,'No native FP16 arithmetic emitted for '+code)
                cache=AnalysisCache({0:tables},PRECISIONS,precision=16)
                try:
                    cached=cache.get(0,code,parameters)
                    for field in expected:
                        torch.testing.assert_close(cached[field],expected[field],rtol=0,atol=0,equal_nan=True)
                finally:cache.clear()
                actual=IndicatorContinuation(code,parameters,PRECISIONS,precision=16,device='cuda',max_bytes=64*2**20)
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
                print('NATIVE_HALF_INDICATOR',json.dumps(dict(module=code,bars=256,native_arithmetic_instructions=len(half_operations),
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

    def test_half_preserves_missing_timestamps_and_large_market_values(self):
        from research.core.simulation.gpu.analysis import AnalysisCache
        cases={code:parameters for code,parameters in settings().items() if code not in ('IVP','NNA')}
        rows=ordinary_protected_rows(256)
        tables=cudaTables(rows,32)
        cache=AnalysisCache({0:tables},PRECISIONS,precision=16)
        normal=AnalysisCache({0:tables},PRECISIONS,precision=32)
        try:
            for code,parameters in cases.items():
                with self.subTest(module=code):
                    expected,_=ordinary_scalar_reference(code,parameters,rows,16,tag=self.id())
                    actual=cache.get(0,code,parameters)
                    full=normal.get(0,code,parameters)
                    for field,value in actual.items():
                        torch.testing.assert_close(value,expected[field],rtol=0,atol=0,equal_nan=True)
                        self.assertFalse(bool(torch.isinf(value).any()),(code,field))
                        self.assertTrue(torch.equal(torch.isnan(value),torch.isnan(full[field])),(code,field))
                        if 'TIMESTAMP' in field:
                            finite=value[torch.isfinite(value)]
                            self.assertGreater(len(finite),0)
                            self.assertTrue(bool(torch.isin(finite,tables['kline'][:,0]).all()),field)
                            self.assertTrue(bool((finite>65504).all()),field)
        finally:cache.clear();normal.clear()

    def test_half_indicator_signals_keep_engine32_financial_execution_identical_to_engine64(self):
        from research.core.simulation.gpu.engine import GPUSimulator,SymbolConfig
        from research.core.simulation.gpu.pipeline import build_analysis
        from research.core.simulation.gpu.strategies import target_strategy
        rows=marketRows(16)
        for row in rows['kline'].values():
            for column in range(2,6):row[column]+=100000000.13
        specs=(FeatureSpec('average',0,'indicator','SMA','SMA',(('nSamples',3),)),)
        prepared=build_analysis({'BTCUSDT':rows},{'BTCUSDT':PRECISIONS},specs,
            precision=16,engine_precision=32)
        self.assertEqual(prepared.prices.dtype,torch.float64)
        self.assertEqual(prepared.features.dtype,torch.float32)
        expected_prices=torch.tensor([[row[2:6] for row in rows['kline'].values()]],device='cuda',dtype=torch.float64)
        torch.testing.assert_close(prepared.prices,expected_prices,rtol=0,atol=0)
        self.assertFalse(torch.equal(prepared.prices,prepared.prices.float().double()))
        average=prepared.features[0,:,0]
        direction=torch.where(prepared.prices[0,:,3].float()>=average,1.,-1.)
        direction=direction.masked_fill(~torch.isfinite(average),0.)
        controls=torch.stack((direction,torch.full_like(direction,.375)),dim=-1).unsqueeze(0)
        config=SymbolConfig(symbol='BTCUSDT',leverage=3,price_precision=8,quantity_precision=8,
            max_allocation=123456789.12345678,market_fee=.000500000013,limit_fee=.000200000007)
        simulator=GPUSimulator()
        def execute(engine):
            return simulator.evaluate(prepared.prices,controls,[[.5]],[config],strategy=target_strategy(),
                engine_precision=engine,analysis_precision=16,inference_precision=16,
                initial_balance=1000000000.1234567,record_events=True)
        actual,expected=execute(32),execute(64)
        for name in ('stats','positions','events','account_history'):
            self.assertEqual(getattr(actual,name).dtype,torch.float64)
            torch.testing.assert_close(getattr(actual,name),getattr(expected,name),rtol=0,atol=0,equal_nan=True)
        logs=actual.fill_events()
        self.assertGreater(len(logs),0)
        self.assertEqual(logs,expected.fill_events())
        self.assertTrue(any(log['price']!=float(torch.tensor(log['price'],dtype=torch.float32)) for log in logs))
        self.assertTrue(any(log['quantity']!=float(torch.tensor(log['quantity'],dtype=torch.float32)) for log in logs))


def _independent_half_wma(prices,samples,digits):
    """Direct newest-first windows using CPU binary16 mantissas and FP32 exponents."""
    def add(left,right):
        exponent=torch.frexp(torch.maximum(left.abs(),right.abs()))[1]
        result=(torch.ldexp(left,-exponent).half()+torch.ldexp(right,-exponent).half()).float()
        return torch.ldexp(result,exponent)
    def multiply(left,right):
        lm,le=torch.frexp(left);rm,re=torch.frexp(right)
        return torch.ldexp((lm.half()*rm.half()).float(),le+re)
    def divide(left,right):
        lm,le=torch.frexp(left);rm,re=torch.frexp(right)
        return torch.ldexp((lm.half()/rm.half()).float(),le-re)
    values=prices.detach().cpu().float()
    windows=values.unfold(0,samples,1)
    weighted=torch.zeros(len(windows),dtype=torch.float32)
    for j in range(samples):
        weight=torch.tensor(float(samples-j),dtype=torch.float32)
        weighted=add(weighted,multiply(windows[:,samples-1-j],weight))
    denominator=divide(multiply(torch.tensor(float(samples),dtype=torch.float32),
        torch.tensor(float(samples+1),dtype=torch.float32)),torch.tensor(2.,dtype=torch.float32))
    average=divide(weighted,denominator)
    output=torch.full((len(values),),float('nan'),dtype=torch.float32)
    output[samples-1:]=torch.tensor([round(value,digits) for value in average.tolist()],dtype=torch.float32)
    return output


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required; no CPU fallback')
class WMAWindowStabilityTests(unittest.TestCase):
    def test_half_wma_positive_price_windows_are_bounded_and_chunk_exact(self):
        """Regression for seven-day rolling-half cancellation producing negative WMA."""
        samples,bars=14,10080
        index=torch.arange(bars,dtype=torch.float64)
        cases={
            'rising':(100.+index*.004,8),
            'falling':(200.-index*.004,8),
            'large':(1e20*(1.+.1*torch.sin(index*.013)),5),
            'small':(1e-8*(1.+.1*torch.sin(index*.017)),12),
            'constant_positive':(torch.full_like(index,123.456789123),8),
            'long_positive':(100.+index*.04+3.*torch.sin(index/3.),8),
        }
        parameters={'nSamples':samples}
        for name,(prices,digits) in cases.items():
            with self.subTest(pattern=name):
                rows={'kline':{i*60:[i*60,i*60+59,float(value),float(value),float(value),float(value),
                    1.,1.,1.,.5,.5,1.,0.] for i,value in enumerate(prices.tolist())}}
                precisions=dict(PRECISIONS,price=digits)
                tables=cudaTables(rows,32)
                expected=_independent_half_wma(prices,samples,digits)
                canonical,_=ordinary_scalar_reference('WMA',parameters,rows,16,tag=self.id()+name,precisions=precisions)
                torch.testing.assert_close(canonical['WMA'].cpu(),expected,rtol=0,atol=0,equal_nan=True)
                engine=IndicatorContinuation('WMA',parameters,precisions,precision=16,device='cuda',max_bytes=64*2**20)
                full=engine.advance(tables)['WMA']
                torch.testing.assert_close(full.cpu(),expected,rtol=0,atol=0,equal_nan=True)
                self.assertTrue(bool(torch.isnan(full[:samples-1]).all()))
                values=full[samples-1:].cpu().double()
                self.assertTrue(bool(torch.isfinite(values).all()))
                self.assertTrue(bool((values>0).all()),'Positive price windows must never produce negative/zero WMA')
                windows=prices.unfold(0,samples,1)
                low,high=windows.amin(dim=1),windows.amax(dim=1)
                # A positive weighted mean is in [min,max]. For binary16
                # mantissas, u=2^-11; at most 4*n+8 rounding steps cover both
                # operand conversions, every multiply/add, and the divisor.
                # gamma_k=k*u/(1-k*u), plus FP32 input and decimal formatting,
                # gives an explicit forward-error bound, independent of run length.
                unit=2.**-11
                steps=4*samples+8
                gamma=steps*unit/(1-steps*unit)
                budget=high.abs()*(gamma+2.**-24)+.5*10.**(-digits)
                self.assertTrue(bool((values>=low-budget).all()),name+' fell below the half-rounding price bound')
                self.assertTrue(bool((values<=high+budget).all()),name+' exceeded the half-rounding price bound')
                weights=torch.arange(1,samples+1,dtype=torch.float64)
                mathematical=(windows*weights).sum(dim=1)/weights.sum()
                self.assertTrue(bool(((values-mathematical).abs()<=budget).all()))
                split=IndicatorContinuation('WMA',parameters,precisions,precision=16,device='cuda',max_bytes=64*2**20)
                chunks=[];begin=0
                for end in (1,13,14,15,128,129,153,513,1024,4096,8192,bars):
                    piece={target:table[begin:end] for target,table in tables.items()}
                    state=split.state.clone()
                    preview=split.advance(piece,commit=False)['WMA']
                    torch.testing.assert_close(split.state,state,rtol=0,atol=0,equal_nan=True)
                    observed=split.advance(piece)['WMA']
                    torch.testing.assert_close(preview,full[begin:end],rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(observed,full[begin:end],rtol=0,atol=0,equal_nan=True)
                    chunks.append(observed);begin=end
                torch.testing.assert_close(torch.cat(chunks),full,rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(split.state,engine.state,rtol=0,atol=0,equal_nan=True)
                relative=(values-mathematical).abs()/mathematical
                print('WMA_HALF_BOUNDS',json.dumps(dict(pattern=name,bars=bars,nSamples=samples,price_digits=digits,
                    minimum_price=float(prices.min()),maximum_price=float(prices.max()),
                    minimum_wma=float(values.min()),maximum_wma=float(values.max()),
                    maximum_relative_error_percent=float(relative.max()*100),
                    gamma_bound_percent=gamma*100,rounding_steps=steps,
                    independent_window_oracle_exact=True,scalar_stream_chunk_preview_exact=True)),flush=True)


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
              'ordinary requested16 executes native half indicator arithmetic with protected market/time values; '
              'IVP half coefficients/FP32 accumulation/FP64 grid; '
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
                    requested_arithmetic=('native FP16 per-operation' if bits==16 and code not in ('IVP','NNA') else
                        ('IVP hybrid' if code=='IVP' else 'independent FP32 inference' if code=='NNA' else 'FP'+str(bits))),
                    nonlinear_primitives=('FP32 primitives with half-valued operands and rounded results'
                        if bits==16 and code not in ('IVP','NNA') else None),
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
