"""Installed TEF CPU references versus CUDA callbacks and execution.

Run only through tests/run_tests.py. Private Python/CUDA is never copied into
test fixtures; the reference is the actual installed original module.
"""
import ctypes
import importlib.util
import math
import os
from pathlib import Path
import unittest

import torch

from research.core.simulation.gpu.tef import ScalarTEF, _feature
from research.core.simulation.gpu.strategy_registry import load_registry
from research.core.simulation.gpu.strategy_precision import require_strategy_precision
from research.core.simulation.gpu.runtime import compile_kernel


_PROJECT = Path(__file__).resolve().parents[2]
_ROOT = _PROJECT / 'sys/data/common/trading_strategies/tef/functions'


def _installed_tef_names():
    path = _ROOT.parent / 'gpu.py'
    if not path.is_file():
        return ()
    spec = importlib.util.spec_from_file_location('_tef_gpu_declarations_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TEF_NAMES


TEF_NAMES = _installed_tef_names()


def _load(name):
    spec = importlib.util.spec_from_file_location('_tef_cpu_reference_' + name, _ROOT / ('teff_' + name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(model, count=72):
    result = []
    for index in range(count):
        close = 100 + math.sin(index * .35) * 3
        row = {}
        for key in model.inputs:
            if key.startswith('CLOSED_'):
                value = index % 3 == 0
            elif key.startswith('KLINE_'):
                value = close + (1.5 if key.endswith('HIGHPRICE') else -1.5 if key.endswith('LOWPRICE') else 0)
            elif 'NB' in key:
                value = close + (int(key[-1]) - 4.5) * 2
            elif key.endswith('LSTYPE'):
                value = 1 if index % 12 < 6 else -1
            elif key.endswith('LSPRICE') or key.endswith('_EMA') or key.endswith('_PSAR'):
                value = 100.
            elif key.endswith('_DCC'):
                value = float(index % 9)
            else:
                value = math.sin(index * .41) * 1.7
            row[key] = value
        # Exercise missing signals without converting arbitrary NaN into valid
        # input. CUDA NaN is the transport representation of Python None.
        if index in (0, 1, 17, 44):
            for key in model.inputs:
                if not key.startswith(('CLOSED_', 'KLINE_')):
                    row[key] = None
        result.append(row)
    return result


def _common_transition_rows(model, count=192):
    """One public, metadata-driven stimulus; no model-specific expectations."""
    result = []
    for index in range(count):
        close = 100 + math.sin(index*.4)*3
        row = {}
        for column,key in enumerate(model.inputs):
            feature = _feature(key)
            if feature.source=='closed':
                value = True
            elif feature.source=='kline':
                value = close + (2 if feature.field==3 else -2 if feature.field==4 else 0)
            elif feature.field in ('EMA','PSAR','LSPRICE'):
                value = 100.
            elif feature.field=='LSTYPE':
                value = 1 if index%12<6 else -1
            elif feature.analysis=='IVP':
                value = 100 + (int(feature.field[2:])-4.5)*2
            elif feature.field=='DCC':
                value = float(index%13)
            else:
                value = math.sin(index*.37+column*.61)*4
            row[key] = value
        result.append(row)
    return result


class TEFRegistrationTests(unittest.TestCase):
    def test_installed_models_preserve_descriptors_features_and_private_boundaries(self):
        registry = load_registry(_PROJECT)
        for name in TEF_NAMES:
            path = _ROOT / ('teff_' + name + '.py')
            if not path.is_file():
                continue
            with self.subTest(strategy=name):
                cpu, spec = _load(name), registry.resolve(name)
                self.assertEqual(spec.tef_function_type, name)
                self.assertEqual(spec.parameter_names, tuple(entry['name'] for entry in cpu.DESCRIPTOR))
                strategy = spec.build(_PROJECT)
                self.assertEqual(strategy.contract, 'target')
                self.assertTrue(strategy.independent_targets)
                for bits in (32,64):
                    self.assertEqual(require_strategy_precision(strategy,bits),strategy.source)
                self.assertNotIn('theta_half',strategy.source)
                self.assertEqual(set(strategy.strategy_parameter_indices)|set(strategy.integer_parameter_indices),
                    set(range(strategy.parameter_count)))
                for feature in spec.features:
                    self.assertEqual(feature, _feature(feature.name))
                    if feature.source == 'indicator':
                        self.assertFalse(feature.closed)
                        self.assertTrue(feature.linearized)

    def test_installed_indicator_bindings_use_exact_cpu_codes_and_gpu_fields(self):
        from research.core.simulation.gpu.strategy_registry import bind_analysis_features
        from research.core.simulation.gpu.plugins import plugins
        for name in TEF_NAMES:
            if not (_ROOT / ('teff_' + name + '.py')).is_file():
                continue
            spec = load_registry(_PROJECT).resolve(name)
            configuration = {}
            for feature in spec.features:
                if feature.source == 'indicator':
                    configuration.setdefault(feature.interval, {})[dict(feature.parameters)['analysisCode']] = {'sentinel': feature.interval}
            with self.subTest(strategy=name):
                bound = bind_analysis_features(spec.features, configuration)
                self.assertEqual(len(bound), len(spec.features))
                for original, feature in zip(spec.features, bound):
                    if feature.source == 'indicator':
                        self.assertIn(feature.field, plugins()[feature.analysis].FIELDS)
                        self.assertEqual(dict(feature.parameters), {'sentinel':feature.interval})
                        self.assertEqual(feature.name, original.name)
                        self.assertTrue(feature.linearized)

    def test_installed_tracker_decoder_reaches_reports_and_saved_result_envelope(self):
        import io
        from research.core.simulation.gpu.reports import _tracker
        from research.core.simulation.results.result_store import writeResult, readResult
        registry = load_registry(_PROJECT)
        for name in TEF_NAMES:
            if not (_ROOT / ('teff_' + name + '.py')).is_file():
                continue
            with self.subTest(strategy=name):
                cpu = _load(name)
                model = ScalarTEF(_ROOT / ('teff_' + name + '.py'))
                original = {}
                cpu.getTEF(tuple(entry['defaultValue'] for entry in cpu.DESCRIPTOR), _rows(model)[2], original)
                values = [0.] * (len(model.state) + 1)
                values[-1] = 1 if original else 0
                for key, index in model.state.items():
                    value = original.get(key)
                    values[index] = float('nan') if value is None else (
                        1. if value == 'LONG' else -1. if value == 'SHORT' else float(value))
                event = [0.] * 17
                event[1] = 1
                tracker = _tracker(event, values, None, (60, 120),
                                   {'strategyType':'tef', 'teff_functionType':name})
                self.assertEqual(tracker['teff_model'], original)
                explicit = _tracker(event, values, None, (60, 120),
                    {'strategyType':'tef', 'teff_functionType':name},
                    tracker_decoders=registry.tracker_decoders)
                self.assertEqual(explicit, tracker)
                stream = io.BytesIO()
                writeResult(stream, 'tef_tracker_offline', {'tradeLogs':[{'tradeControlTracker':tracker}]})
                stream.seek(0)
                saved = readResult(stream)['result']['tradeLogs'][0]['tradeControlTracker']
                self.assertEqual(saved['teff_model'], original)

    def test_unsupported_scalar_constructs_fail_explicitly(self):
        # No temporary module/file is required to exercise fail-closed lowering.
        import ast
        model = ScalarTEF(_ROOT / 'teff_MMACDDEFAULT.py')
        for source in ('[x for x in values]', 'unknown(1)', 'values[index]'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                model.expression(ast.parse(source, mode='eval').body)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
class TEFCUDAParityTests(unittest.TestCase):
    def test_all_installed_common_transition_sequence_and_direction_coverage(self):
        import json
        for name in self._installed():
            with self.subTest(strategy=name):
                cpu,model = _load(name),ScalarTEF(_ROOT/('teff_'+name+'.py'))
                params = tuple(entry['defaultValue'] for entry in cpu.DESCRIPTOR)
                rows = _common_transition_rows(model)
                actual = self._callback(model,rows,params,64)
                state,counts = {},dict(long_exposure=0,short_exposure=0,zero_exposure=0)
                expected = []
                import copy
                for row in rows:
                    direction,value = cpu.getTEF(params,row,state)
                    counts['long_exposure'] += direction=='LONG' and value!=0
                    counts['short_exposure'] += direction=='SHORT' and value!=0
                    counts['zero_exposure'] += value==0
                    expected.append((direction,value,copy.deepcopy(state)))
                gpu_counts = dict(long_exposure=sum(row[0]>0 and row[1]!=0 for row in actual),
                    short_exposure=sum(row[0]<0 and row[1]!=0 for row in actual),
                    zero_exposure=sum(row[1]==0 for row in actual))
                print('TEF_COMMON_SEQUENCE',json.dumps(dict(strategy=name,bars=len(rows),gpu=gpu_counts,**counts),sort_keys=True),flush=True)
                for index,((direction,value,state),output) in enumerate(zip(expected,actual)):
                    self.assertEqual(output[0],0 if direction is None else 1 if direction=='LONG' else -1,(name,index))
                    self.assertAlmostEqual(output[1],value,places=12,msg=(name,index))
                    decoded = model.decode(output[2:],None,index)['teff_model']
                    self.assertEqual(set(decoded),set(state))
                    for key,expected in state.items():
                        if isinstance(expected,(int,float)):
                            self.assertAlmostEqual(decoded[key],expected,places=11,msg=(name,index,key))
                        else:
                            self.assertEqual(decoded[key],expected,(name,index,key))
    def _installed(self):
        return [name for name in TEF_NAMES if (_ROOT / ('teff_' + name + '.py')).is_file()]

    def _callback(self, model, rows, parameters, bits, resets=None, parameter_bits=None):
        dtype = torch.float64 if bits == 64 else torch.float32
        analysis = torch.tensor([[float('nan') if row[key] is None else float(row[key]) for key in model.inputs]
                                 for row in rows], dtype=dtype, device='cuda')
        from research.core.simulation.gpu.strategies import CUDAStrategy
        from research.core.simulation.gpu.strategy_precision import quantize_strategy_parameters
        descriptor=CUDAStrategy('tef_callback',model.source,len(parameters),len(model.inputs),len(model.state)+1,
            strategy_parameter_indices=tuple(model.strategy_parameter_indices),
            integer_parameter_indices=tuple(model.integer_parameter_indices))
        params=quantize_strategy_parameters(descriptor,[parameters],bits if parameter_bits is None else parameter_bits,
            device='cuda').to(dtype).flatten()
        reset = torch.tensor([0]*len(rows) if resets is None else resets, dtype=torch.int32, device='cuda')
        output = torch.empty((len(rows), 2 + len(model.state) + 1), dtype=dtype, device='cuda')
        source = ('typedef ' + ('double' if bits == 64 else 'float') + ' real;\n#define THETA_NAN ((real)(0.0/0.0))\n'
                  + model.cuda() + '''
extern "C" __global__ void drive_tef(const real* analysis,const real* parameters,real* output,const int* resets,int bars){
 real state[TEF_STATE_SIZE]={};
 for(int t=0;t<bars;t++){
  if(resets[t])for(int k=0;k<TEF_STATE_SIZE;k++)state[k]=0;
  real direction=0,target=0;
  strategy_step(analysis,analysis,parameters,state,0,t,bars,TEF_FEATURES,&direction,&target);
  real* row=output+(long long)t*(TEF_STATE_SIZE+2);
  row[0]=direction;row[1]=target;
  for(int k=0;k<TEF_STATE_SIZE;k++)row[k+2]=state[k];
 }
}
'''.replace('TEF_STATE_SIZE', str(len(model.state) + 1)).replace('TEF_FEATURES', str(len(model.inputs))))
        compile_kernel(source, 'drive_tef', device=analysis.device)(1, 1, (analysis, params, output, reset, ctypes.c_int(len(rows))))
        return output.cpu().tolist()

    def test_all_installed_fp64_decisions_and_trackers_match_original_cpu(self):
        for name in self._installed():
            with self.subTest(strategy=name):
                cpu = _load(name)
                model = ScalarTEF(_ROOT / ('teff_' + name + '.py'))
                rows = _rows(model)
                params = tuple(entry['defaultValue'] for entry in cpu.DESCRIPTOR)
                actual = self._callback(model, rows, params, 64)
                state = {}
                for index, (row, output) in enumerate(zip(rows, actual)):
                    direction, target = cpu.getTEF(params, row, state)
                    expected_direction = 0 if direction is None else 1 if direction == 'LONG' else -1
                    self.assertEqual(output[0], expected_direction, (name, index))
                    self.assertAlmostEqual(output[1], target, places=12, msg=(name, index))
                    decoded = model.decode(output[2:], None, index)['teff_model']
                    self.assertEqual(set(decoded), set(state), (name, index))
                    for key, expected in state.items():
                        if isinstance(expected, (bool, str)) or expected is None:
                            self.assertEqual(decoded[key], expected, (name, index, key))
                        else:
                            self.assertAlmostEqual(decoded[key], expected, places=11, msg=(name, index, key))

    def test_all_installed_fp16_fp32_parameters_use_common_fp32_callbacks_without_overflow(self):
        for name in self._installed():
            cpu = _load(name)
            model = ScalarTEF(_ROOT / ('teff_' + name + '.py'))
            params = tuple(entry['defaultValue'] for entry in cpu.DESCRIPTOR)
            rows = _rows(model)
            for bits in (16, 32):
                with self.subTest(strategy=name, precision=bits):
                    actual = self._callback(model, rows, params, 32, parameter_bits=bits)
                    for index, output in enumerate(actual):
                        self.assertTrue(math.isfinite(output[1]), (name, bits, index))
                        self.assertLessEqual(abs(output[1]), 1.001)

    def test_registered_models_share_market_limit_adaptive_and_partial_execution(self):
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        from research.core.simulation.gpu.strategies import target_strategy
        registry = load_registry(_PROJECT)
        for name in self._installed():
            cpu = _load(name)
            model = ScalarTEF(_ROOT / ('teff_' + name + '.py'))
            # Complete bars only here; missing-input/initialization semantics are
            # checked in the direct callback test above.
            rows = _rows(model)[2:]
            for row in rows:
                for key in model.inputs:
                    if row[key] is None:
                        row[key] = 100. if key.endswith(('LSPRICE', '_EMA', '_PSAR')) or 'NB' in key else 0.
            params = tuple(entry['defaultValue'] for entry in cpu.DESCRIPTOR)
            state, targets = {}, []
            for row in rows:
                direction, value = cpu.getTEF(params, row, state)
                targets.append([0 if direction is None else 1 if direction == 'LONG' else -1, abs(value)])
            analysis = torch.tensor([[[float(value) for value in row.values()] for row in rows]], dtype=torch.float64, device='cuda')
            prices = torch.tensor([[[100., 104., 96., 100.]] * len(rows)], dtype=torch.float64, device='cuda')
            target = torch.tensor([targets], dtype=torch.float64, device='cuda')
            strategy = registry.resolve(name).build(_PROJECT)
            volumes = torch.tensor([[[10000., 5000., 0.]] * len(rows)], dtype=torch.float64, device='cuda')
            for order_type in ('MARKET', 'LIMIT', 'ADAPTIVE'):
                for partial in (False, True):
                    with self.subTest(strategy=name, order=order_type, partial=partial):
                        config = [SymbolConfig(leverage=1, order_type=order_type, order_offset=0)]
                        options = {'precision':64, 'partial_limit_fills':partial,
                                   'liquidity':volumes if partial else None}
                        actual = GPUSimulator().evaluate(prices, analysis, torch.tensor([params], dtype=torch.float64, device='cuda'),
                                                         config, strategy=strategy, **options)
                        expected = GPUSimulator().evaluate(prices, target, torch.ones((1,1), dtype=torch.float64, device='cuda'),
                                                           config, strategy=target_strategy(), **options)
                        torch.testing.assert_close(actual.stats, expected.stats, rtol=0, atol=1e-10)


class _TEFMarketObservation:
    """Observe actual Python returns/engine inputs without replacing methods."""
    def __init__(self, simulation, function, device):
        self.simulation,self.function,self.device = simulation,function,device
        self.cpu,self.analysis,self.accounts,self.positions = [],{},{},None
        self.pending = None

    @staticmethod
    def _frame(code):
        import sys
        frame = sys._getframe(1)
        while frame is not None and frame.f_code is not code:
            frame = frame.f_back
        if frame is None:
            raise RuntimeError('Cannot find the observed TEF replay frame')
        return frame

    def _start(self, code, offset):
        import copy
        frame = self._frame(code)
        if self.device == 'CPU':
            values = frame.f_locals
            asset = self.simulation._Simulation__assets['USDT']
            self.pending = dict(timestamp=int(values['linearizedAnalysis']['OPENTIME']),
                analysis=dict(values['linearizedAnalysis']),reset=not bool(values['tcTracker_model']),
                account=[asset[key] for key in ('walletBalance','marginBalance','commitmentRate','riskLevel')])
        else:
            values = frame.f_locals
            self.times = tuple(values['timestamps'].detach().cpu().tolist())
            self.overlap = int(values['continuation'] is not None)
            rows = values['analysis'][0].detach().cpu().tolist()
            for timestamp,row in zip(self.times,rows):
                self.analysis[int(timestamp)] = row

    def _return(self, code, offset, result):
        import copy
        if self.device == 'CPU':
            record = self.pending
            record.update(decision=result,state=copy.deepcopy(self._frame(code).f_locals['tcTracker_model']))
            self.cpu.append(record)
            self.pending = None
        else:
            history = result.account_history.detach().cpu().tolist()
            for timestamp,row in zip(self.times[self.overlap:],history[self.overlap:]):
                self.accounts[int(timestamp)] = row
            self.positions = result.positions[0].detach().cpu().tolist()

    def __enter__(self):
        import sys
        from research.core.simulation.gpu.engine import GPUSimulator
        monitor = getattr(sys,'monitoring',None)
        if monitor is None:
            raise RuntimeError('Real TEF observation requires Python sys.monitoring')
        self.slot = next((slot for slot in range(5,-1,-1) if monitor.get_tool(slot) is None),None)
        if self.slot is None:
            raise RuntimeError('No free Python observation slot')
        self.code = self.function.__code__ if self.device=='CPU' else GPUSimulator.evaluate.__code__
        monitor.use_tool_id(self.slot,'Offline TEF market parity')
        try:
            monitor.register_callback(self.slot,monitor.events.PY_START,self._start)
            monitor.register_callback(self.slot,monitor.events.PY_RETURN,self._return)
            monitor.set_local_events(self.slot,self.code,monitor.events.PY_START|monitor.events.PY_RETURN)
        except BaseException:
            self.__exit__(None,None,None)
            raise
        return self

    def __exit__(self,*args):
        import sys
        monitor = sys.monitoring
        monitor.set_local_events(self.slot,self.code,0)
        monitor.register_callback(self.slot,monitor.events.PY_START,None)
        monitor.register_callback(self.slot,monitor.events.PY_RETURN,None)
        monitor.free_tool_id(self.slot)


@unittest.skipUnless(os.environ.get('ATM_TEF_MARKET_PARITY')=='confirm',
                     'Opt-in actual-DB TEF CPU/GPU replay')
class TEFRealMarketParityTests(unittest.TestCase):
    @staticmethod
    def _configuration(spec,bars,start,precision,contract,order_type,partial):
        import copy
        from common.market_analysis import analyzers
        from common.trade_strat.teffunctions import TEFFUNCTIONS_DESCRIPTORS
        from test_simulation_paths import _configuration,_SYMBOL
        from test_gpu_indicator_profile import settings
        from test_gpu_portfolio_parity import INITIAL_BALANCE
        request = _configuration(ticks=bars,orderType=order_type)
        request.update(simulationRange=(start,start+bars*60),considerSlippage=False)
        if partial:
            request['partialLimitFills'] = True
        definition = request['positions'][_SYMBOL]
        definition.update(isolated=True,leverage=1,assumedRatio=1,weightedAssumedRatio=1,
                          precisions=precision,contractType=contract)
        definition['dataRanges'] = {name:[(start,start+bars*60-1)] for name in ('kline','depth','aggTrade','metric')}
        definition['firstOpenTSs'] = dict.fromkeys(definition['dataRanges'],start)
        request['assets']['USDT'].update(initialWalletBalance=INITIAL_BALANCE,allocationRatio=1,
            assumedRatio=1,weightedAssumedRatio=1,_positionSymbols=[_SYMBOL],
            _positionSymbols_isolated=[_SYMBOL],_positionSymbols_crossed=[])
        trade = request['tradeConfigurations'][definition['tradeConfigurationCode']]
        trade.update(strategyType='tef',teff_functionType=spec.name,
            teff_functionParams=tuple(entry['defaultValue'] for entry in TEFFUNCTIONS_DESCRIPTORS[spec.name]),
            isolated=True,leverage=1)
        defaults = {}
        for module in analyzers.ANALYSES.values():
            defaults.update(module['FN_PG_AUTOTRADE_GDAC']())
        configured = {}
        public = settings()
        for feature in spec.features:
            if feature.source!='indicator':
                continue
            code = feature.analysis
            values = public[code]
            settings_for_interval = configured.setdefault(feature.interval,copy.deepcopy(defaults))
            settings_for_interval[code+'_Master'] = True
            analysis_code = dict(feature.parameters)['analysisCode']
            if code=='IVP':
                for key,source in (('NSamples','nSamples'),('GammaFactor','gammaFactor'),('DeltaFactor','deltaFactor'),
                                   ('Prominence','prominence'),('Distance','distance'),('Height','height')):
                    settings_for_interval['IVP_'+key] = values[source]
            elif 'nSamples' in values:
                settings_for_interval[analysis_code+'_LineActive'] = True
                settings_for_interval[analysis_code+'_NSamples'] = values['nSamples']
            elif code=='MMACD':
                settings_for_interval['MMACD_SignalNSamples'] = values['signal_nSamples']
                for index,period in enumerate(values['activatedMAs']):
                    settings_for_interval['MMACD_MA'+str(index)+'_LineActive'] = True
                    settings_for_interval['MMACD_MA'+str(index)+'_NSamples'] = period
            elif code=='PSAR':
                settings_for_interval[analysis_code+'_LineActive'] = True
                for key,source in (('AF0','start'),('AF+','acceleration'),('AFMax','maximum')):
                    settings_for_interval[analysis_code+'_'+key] = values[source]
            elif code=='SWING':
                settings_for_interval[analysis_code+'_LineActive'] = True
                settings_for_interval[analysis_code+'_SwingRange'] = values['swingRange']
        request['currencyAnalysisConfigurations'] = {definition['currencyAnalysisConfigurationCode']:configured}
        return request

    @staticmethod
    def _difference(left,right):
        """Count actual value/structure errors; never round observations."""
        from numbers import Real
        result = dict(errors=0,maximum=0.,first=None,equivalent_missing=0,examples=[])
        def missing(value):
            return value is None or isinstance(value,Real) and math.isnan(value)
        def example(a,b,path,kind):
            if len(result['examples'])<3:
                result['examples'].append(dict(path=path,kind=kind,cpu_type=type(a).__name__,gpu_type=type(b).__name__,
                    cpu=repr(a),gpu=repr(b)))
        def compare(a,b,path):
            if missing(a) or missing(b):
                if missing(a) and missing(b):
                    if (a is None)!=(b is None):
                        result['equivalent_missing'] += 1
                        example(a,b,path,'None/NaN')
                else:
                    example(a,b,path,'missing/value')
                    error(path,0.)
            elif isinstance(a,dict) and isinstance(b,dict):
                if a.keys()!=b.keys():
                    error(path,0.)
                for key in a.keys() & b.keys():
                    compare(a[key],b[key],path+'/'+str(key))
            elif isinstance(a,(tuple,list)) and isinstance(b,(tuple,list)):
                if len(a)!=len(b):
                    error(path+'/length',abs(len(a)-len(b)))
                for index,(first,second) in enumerate(zip(a,b)):
                    compare(first,second,path+'/'+str(index))
            elif isinstance(a,Real) and isinstance(b,Real):
                delta = abs(a-b)
                result['maximum'] = max(result['maximum'],delta)
                if a!=b:
                    example(a,b,path,'exact numeric difference')
                    error(path,delta)
            elif a!=b:
                example(a,b,path,'value/structure')
                error(path,0.)
        def error(path,delta):
            result['errors'] += 1
            if result['first'] is None:
                result['first'] = path
        compare(left,right,'root')
        return result

    def test_all_six_installed_tefs_real_db_fp64_decisions_fills_accounts_and_state(self):
        import copy
        import json
        import time
        from datetime import datetime,timezone
        from common.trade_strat.teffunctions import TEFFUNCTIONS_GET_TEF
        from gpu_portfolio_data import _history
        from research.core.simulation.simulation import Simulation
        from test_simulation_paths import _MemoryIPC,_complete,_SYMBOL
        if not torch.cuda.is_available():
            self.skipTest('Actual CUDA is required')
        self.assertEqual(os.environ.get('ATM_PORTFOLIO_TEST'),'confirm','Existing read-only market fixture requires explicit opt-in')
        bars = int(os.environ.get('ATM_TEF_MARKET_BARS',str(3*1440+1)))
        self.assertGreaterEqual(bars,2)
        self.assertLessEqual(bars,44640)
        start = int(datetime.strptime(os.environ.get('ATM_TEF_MARKET_START','2024-07-01'),'%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp())
        order_types = tuple(os.environ.get('ATM_TEF_MARKET_ORDERS','MARKET').split(','))
        self.assertTrue(order_types and len(set(order_types))==len(order_types))
        self.assertTrue(set(order_types)<= {'MARKET','LIMIT','ADAPTIVE'})
        partial_option = os.environ.get('ATM_TEF_MARKET_PARTIAL','off')
        self.assertIn(partial_option,('off','on','both'))
        partial_modes = (False,True) if partial_option=='both' else (partial_option=='on',)
        selected = tuple(os.environ.get('ATM_TEF_MARKET_STRATEGIES',','.join(TEF_NAMES)).split(','))
        self.assertTrue(selected and len(set(selected))==len(selected))
        self.assertTrue(set(selected)<=set(TEF_NAMES))
        prices,config,precision,raw = _history(_SYMBOL,start,bars)
        registry = load_registry(_PROJECT)
        self.assertTrue(set(selected)<=set(registry.names()),'Install the selected original TEF modules before this regression')
        market = {name:list(table.values()) for name,table in raw.items()}
        for name in selected:
            spec,model = registry.resolve(name),ScalarTEF(_ROOT/('teff_'+name+'.py'))
            function = TEFFUNCTIONS_GET_TEF[name]
            for order_type in order_types:
                for partial in partial_modes:
                    with self.subTest(strategy=name,order=order_type,partial=partial):
                        request = self._configuration(spec,bars,start,precision,'PERPETUAL',order_type,partial)
                        saved,observations,simulations,elapsed = {},{},{},{}
                        try:
                            for device in ('CPU','GPU'):
                                params = dict(copy.deepcopy(request),device=device,simulationCode='offline_tef_market_'+name+'_'+device)
                                if device=='GPU':
                                    params['precision'] = 64
                                transport = _MemoryIPC(market)
                                simulation = Simulation(str(_PROJECT),0,transport,creationTime=start,**params)
                                simulations[device] = simulation
                                begin = time.perf_counter()
                                simulation.start()
                                self.assertEqual(simulation.getStatus(),'PROCESSING',simulation._Simulation__errorMsg)
                                with _TEFMarketObservation(simulation,function,device) as observation:
                                    _complete(simulation,transport)
                                elapsed[device] = time.perf_counter()-begin
                                observations[device] = observation
                                saved[device] = next(payload for _,code,payload in transport.requests if code=='saveSimulationData')
                            cpu,gpu = observations['CPU'],observations['GPU']
                            self.assertEqual(len(cpu.cpu),bars)
                            self.assertEqual(set(gpu.analysis),{row['timestamp'] for row in cpu.cpu})
                            decision_rows = [dict(zip(model.inputs,(None if math.isnan(value) else value
                                for value in gpu.analysis[row['timestamp']]))) for row in cpu.cpu]
                            parameters = request['tradeConfigurations']['PASSIVE']['teff_functionParams']
                            decisions = TEFCUDAParityTests._callback(self,model,decision_rows,parameters,64,
                                resets=[record['reset'] for record in cpu.cpu])
                            errors = dict(direction=0,exposure=0,state=0,inputs=0,account=0)
                            maximum = dict(exposure=0.,state=0.,inputs=0.,account=0.)
                            equivalent_missing = dict(inputs=0,account=0)
                            diagnostics = dict(inputs=[],account=[])
                            coverage = {key:dict(finite=0,first_finite=None) for key in model.inputs}
                            finite_rows = nonzero = 0
                            for record,actual in zip(cpu.cpu,decisions):
                                direction,value = record['decision']
                                errors['direction'] += actual[0] != (0 if direction is None else 1 if direction=='LONG' else -1)
                                delta = abs(actual[1]-value)
                                maximum['exposure'] = max(maximum['exposure'],delta)
                                errors['exposure'] += actual[1]!=value
                                nonzero += value!=0
                                state = self._difference(record['state'],model.decode(actual[2:],None,record['timestamp'])['teff_model'])
                                errors['state'] += state['errors']
                                maximum['state'] = max(maximum['state'],state['maximum'])
                                expected_inputs = {key:record['analysis'].get(key) for key in model.inputs}
                                actual_inputs = dict(zip(model.inputs,(None if math.isnan(value) else value for value in gpu.analysis[record['timestamp']])))
                                finite_rows += all(value is not None and math.isfinite(value) for value in expected_inputs.values())
                                for key,value in expected_inputs.items():
                                    if value is not None and math.isfinite(value):
                                        coverage[key]['finite'] += 1
                                        if coverage[key]['first_finite'] is None:
                                            coverage[key]['first_finite'] = record['timestamp']
                                for field,first,second in (('inputs',expected_inputs,actual_inputs),
                                                          ('account',record['account'],gpu.accounts[record['timestamp']])):
                                    difference = self._difference(first,second)
                                    errors[field] += difference['errors']
                                    maximum[field] = max(maximum[field],difference['maximum'])
                                    equivalent_missing[field] += difference['equivalent_missing']
                                    if len(diagnostics[field])<3:
                                        for item in difference['examples']:
                                            if len(diagnostics[field])<3:
                                                observed = dict(item,timestamp=record['timestamp'])
                                                if field=='account':
                                                    observed['field'] = ('walletBalance','marginBalance','commitmentRate','riskLevel')[int(item['path'].rsplit('/',1)[-1])]
                                                diagnostics[field].append(observed)
                            payload = {field:self._difference(saved['CPU'][field],saved['GPU'][field])
                                       for field in ('tradeLogs','periodicReports','simulationSummary')}
                            position = simulations['CPU']._Simulation__positions[_SYMBOL]
                            final = self._difference([position[key] or 0. for key in
                                ('quantity','entryPrice','isolatedWalletBalance','allocatedBalance')],gpu.positions[0][:4])
                            counts = {device:len(saved[device]['tradeLogs']) for device in saved}
                            classification = ('traded' if counts['CPU'] else 'no_trade_nonzero_decisions' if nonzero else
                                'no_trade_zero_exposure_with_finite_inputs' if finite_rows else 'no_trade_no_fully_finite_input_rows')
                            print('TEF_REAL_MARKET',json.dumps(dict(strategy=name,order=order_type,partial=partial,bars=bars,
                                observed_replay_seconds=elapsed,
                                cpu_trades=counts['CPU'],gpu_trades=counts['GPU'],classification=classification,
                                fully_finite_input_rows=finite_rows,nonzero_decisions=nonzero,
                                input_coverage=coverage,equivalent_missing=equivalent_missing,diagnostics=diagnostics,
                                errors=errors,maximum=maximum,payload=payload,final_position=final),sort_keys=True),flush=True)
                            self.assertEqual(sum(errors.values()),0)
                            self.assertEqual(sum(value['errors'] for value in payload.values())+final['errors'],0)
                        finally:
                            for simulation in simulations.values():
                                simulation._Simulation__releaseGPUInputs()


class IndicatorLinearizationContractTests(unittest.TestCase):
    @staticmethod
    def _raw_values(code, module, record, fields):
        values = {}
        for field in fields:
            if field in ('BOLLOW', 'BOLHIGH'):
                band = record['BOL']
                value = None if band is None else band[0 if field == 'BOLLOW' else 1]
            elif code == 'IVP':
                value = record['volumePriceLevelProfile_NearBoundaries'][int(field[2:])]
            elif code == 'SWING':
                value = module.linearize(0, 'SWING_0', record)['0_SWING_0_' + field]
            else:
                value = record[field]
            values[field] = float('nan') if value is None else value
        return values

    def test_all_seventeen_original_linearizers_match_declared_visibility(self):
        import importlib
        from research.core.simulation.gpu.analysis import select_indicator_field
        from research.core.simulation.gpu.plugins import get_plugin, plugins
        from test_gpu_analysis import PRECISIONS, marketRows
        from test_gpu_indicator_profile import settings

        class Model:
            def getInputs(self):
                return [dict(source='raw', target='metric', field='OPENINTEREST', normalization='minmax')]
            def getNKlines(self): return 4
            def getDevice(self): return 'cpu'
            def forward(self, inputData): return inputData.mean().sigmoid().reshape(1)

        cases = settings()
        self.assertEqual(len(cases), 17)
        self.assertEqual(set(cases), set(plugins()))
        for code in cases:
            if not (get_plugin(code).PATH / 'analysis.py').is_file():
                self.skipTest('All original installed CPU modules are required: ' + code)
        for missing in (False, True):
            rows = marketRows(96, missing=missing)
            for code, parameters in cases.items():
                plugin = get_plugin(code)
                module = importlib.import_module('data.common.market-analysis.' + plugin.PACKAGE + '.analysis')
                records, expected, raw = {}, {}, {field: [] for field in plugin.FIELDS}
                parameters = dict(parameters)
                if code == 'NNA':
                    parameters.update(alpha=.5, beta=2)
                for timestamp in rows['kline']:
                    module.generate(intervalID=0, precisions=PRECISIONS, timestamp=timestamp,
                        klines=rows['kline'], depths=rows['depth'], aggTrades=rows['aggTrade'],
                        metrics=rows['metric'], analysisResults=records, neuralNetworks={'profile': Model()},
                        rawTimestamp=timestamp, dataRaw=rows, dataAggregated={}, **parameters)
                    record = records[timestamp]
                    for field, value in self._raw_values(code, module, record, plugin.FIELDS).items():
                        raw[field].append(value)
                    for key, value in module.linearize(0, code + '_0', record).items():
                        expected.setdefault(key, []).append(float('nan') if value is None else value)
                tensors = {field: torch.tensor(values, dtype=torch.float64) for field, values in raw.items()}
                original = {field: value.clone() for field, value in tensors.items()}
                for key, values in expected.items():
                    with self.subTest(module=code, field=key, missing=missing):
                        feature = _feature(key)
                        actual = select_indicator_field(feature, tensors)
                        torch.testing.assert_close(actual, torch.tensor(values, dtype=torch.float64),
                                                   rtol=0, atol=0, equal_nan=True)
                for field in tensors:
                    torch.testing.assert_close(tensors[field], original[field], rtol=0, atol=0, equal_nan=True)

    def test_visibility_gates_match_original_linearizers_without_mutating_raw_counters(self):
        import importlib
        from dataclasses import replace
        from research.core.simulation.gpu.analysis import select_indicator_field
        from research.core.simulation.gpu.plugins import get_plugin
        cases = (('PSAR', 'DCC', {'PSAR': None, 'DCC': 0.}, {'PSAR': 100., 'DCC': 3.}),
                 ('BOL', 'MA', {'BOL': None, 'MA': 100.}, {'BOL': (98., 102.), 'MA': 100.}))
        for code, field, missing, valid in cases:
            module = importlib.import_module('data.common.market-analysis.' + get_plugin(code).PACKAGE + '.analysis')
            feature = _feature('0_' + code + '_0_' + field)
            fields = ('PSAR', 'DCC') if code == 'PSAR' else ('MA', 'BOLLOW', 'BOLHIGH')
            raw = [self._raw_values(code, module, record, fields) for record in (missing, valid)]
            expected = [module.linearize(0, code + '_0', record)[feature.name] for record in (missing, valid)]
            for dtype in (torch.float32, torch.float64):
                with self.subTest(module=code, dtype=dtype):
                    values = {name: torch.tensor([row[name] for row in raw], dtype=dtype) for name in fields}
                    original = values[field].clone()
                    self.assertIs(select_indicator_field(replace(feature, linearized=False), values), values[field])
                    torch.testing.assert_close(select_indicator_field(feature, values),
                        torch.tensor([float('nan') if value is None else value for value in expected], dtype=dtype),
                        rtol=0, atol=0, equal_nan=True)
                    torch.testing.assert_close(values[field], original, rtol=0, atol=0, equal_nan=True)
                    with self.assertRaisesRegex(ValueError, 'linearized'):
                        select_indicator_field(replace(feature, linearized=1), values)

    def test_nna_analysis_dependencies_preserve_raw_visibility(self):
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.streaming_nna import _dependencies
        class Model:
            def getInputs(self):
                return [dict(source='analysis', target='PSAR_0', field='DCC', intervalID=1, normalization='none')]
            def getNKlines(self): return 3
        score = FeatureSpec('score', 0, 'indicator', 'NNA', 'NNA', (('nnCode', 'test'),), closed=False)
        parameters = {'start': .02, 'acceleration': .005, 'maximum': .2}
        dependencies, bindings, _ = _dependencies({'TEST': (score,)}, {'test': Model()},
                                                 {'TEST': {1: {'PSAR_0': parameters}}})
        self.assertEqual(bindings, {'TEST': {'test': [0]}})
        self.assertEqual(len(dependencies['TEST']), 1)
        self.assertEqual(dependencies['TEST'][0].field, 'DCC')
        self.assertFalse(dependencies['TEST'][0].linearized)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class IndicatorLinearizationCUDAPathsTests(unittest.TestCase):
    def test_raw_and_linearized_psar_share_recurrence_but_keep_distinct_held_and_optimizer_values(self):
        from dataclasses import replace
        from unittest import mock
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from test_gpu_analysis import PRECISIONS, marketRows
        parameters = (('start', .02), ('acceleration', .005), ('maximum', .2))
        raw = {'TEST': marketRows(38, missing=True)}
        specs = []
        for interval, closed in ((0, False), (1, False), (1, True)):
            base = FeatureSpec(str(len(specs)), interval, 'indicator', 'DCC', 'PSAR', parameters, closed=closed)
            specs.extend((base, replace(base, name=base.name + '_linearized', linearized=True),
                          replace(base, name=base.name + '_psar', field='PSAR')))
        for precision in (16, 32, 64):
            for reverse in (False, True):
                features = tuple(reversed(specs)) if reverse else tuple(specs)
                requested = {'TEST': features}
                with self.subTest(precision=precision, reverse=reverse):
                    context = prepare_market(raw, {'TEST': PRECISIONS}, features, precision=precision,
                                             max_bytes=128 * 1024 * 1024)
                    stream = StreamingAnalysis({'TEST': PRECISIONS}, requested, precision=precision,
                                               max_bytes=128 * 1024 * 1024)
                    builder = MarketAnalysisBuilder(context, raw)
                    try:
                        expected = context.build_features(requested)
                        pieces, begin = [], 0
                        for end in (1, 2, 3, 4, 5, 7, 13, 17, 29, 38):
                            chunk = {name: {stamp: row for stamp, row in table.items() if begin * 60 <= stamp < end * 60}
                                     for name, table in raw['TEST'].items()}
                            pieces.append(stream.prepare({'TEST': chunk}).features)
                            begin = end
                        actual = torch.cat(pieces, dim=1)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
                        self.assertEqual(len(stream.states['TEST']['engines']), 3)
                        for interval, closed in ((0, False), (1, False), (1, True)):
                            columns = [index for index, feature in enumerate(features)
                                       if feature.interval == interval and feature.closed == closed]
                            fields = {('linearized' if features[index].linearized else features[index].field): index
                                      for index in columns}
                            source = actual[0, :, fields['DCC']]
                            masked = actual[0, :, fields['linearized']]
                            psar = actual[0, :, fields['PSAR']]
                            torch.testing.assert_close(masked, source.masked_fill(torch.isnan(psar), float('nan')),
                                                       rtol=0, atol=0, equal_nan=True)
                            self.assertTrue(bool((torch.isfinite(source) & torch.isnan(masked)).any()))
                        optimized = builder.build_features(requested)
                        torch.testing.assert_close(optimized, expected, rtol=0, atol=0, equal_nan=True)
                        # Two forming keys are populated by grouped prefetch;
                        # the other four keys are populated by ordinary misses.
                        keys = {builder._key('TEST', feature) for feature in features}
                        self.assertEqual(len(keys), 6)
                        self.assertEqual(set(builder.entries), keys)
                        self.assertEqual((builder.misses, builder.hits), (4, 2))
                        for column, feature in enumerate(features):
                            key = builder._key('TEST', feature)
                            fields = builder.entry_fields[key]
                            torch.testing.assert_close(builder.entries[key][:, fields.index(feature.field)],
                                expected[0, :, column], rtol=0, atol=0, equal_nan=True)
                        cached = {key: value.data_ptr() for key, value in builder.entries.items()}
                        misses, hits = builder.misses, builder.hits
                        with mock.patch.object(context, 'build_features',
                                side_effect=AssertionError('Cached PSAR history was recomputed')), \
                             mock.patch('research.core.optimization.market_analysis.PreparedStreamingAnalysis.prepare',
                                side_effect=AssertionError('Cached PSAR recurrence was recomputed')), \
                             mock.patch('research.core.simulation.gpu.indicator_batch.launch_batch_kernel',
                                side_effect=AssertionError('Cached PSAR batch was recomputed')):
                            again = builder.build_features(requested)
                        torch.testing.assert_close(again, expected, rtol=0, atol=0, equal_nan=True)
                        self.assertEqual({key: value.data_ptr() for key, value in builder.entries.items()}, cached)
                        self.assertEqual(builder.misses, misses)
                        self.assertEqual(builder.hits - hits, 6)
                    finally:
                        builder.clear()
                        stream.clear()
                        context.clear()
