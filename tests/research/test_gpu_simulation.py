"""Offline GPU checks, invoked only by tests/run_tests.py.

The CPU comparison calls the existing order, fill and account methods unchanged.
The local private strategy check is skipped when its source is not installed.
"""
import importlib.util
import ctypes
import math
import os
from pathlib import Path
import unittest

import torch

from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig, STAT_FIELDS
from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
from research.core.simulation.gpu.strategies import (CUDAStrategy, INTENT_CONTRACT,
    target_strategy)
from research.core.simulation.gpu.runtime import compile_kernel


_PROJECT = Path(__file__).resolve().parents[2]


def pathfinder_strategy(project_path):
    from research.core.simulation.gpu.strategy_registry import load_registry
    return load_registry(project_path).resolve('PATHFINDER').build(project_path)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GPUSettingsTests(unittest.TestCase):
    def test_independent_precision_groups_keep_legacy_and_cap_subsystems(self):
        from research.core.simulation.gpu.precision import resolve_precision_groups
        with self.assertRaisesRegex(ValueError,'precision|Precision'):
            resolve_precision_groups('simulation',16)
        selected16=resolve_precision_groups('simulation',engine_precision=32,analysis_precision=16,
            strategy_parameter_precision=16)
        self.assertEqual((selected16.engine,selected16.analysis,selected16.strategy_parameter),(32,32,16))
        selected=resolve_precision_groups('simulation',engine_precision=64,analysis_precision=32,inference_precision=16)
        self.assertEqual((selected.engine_carrier,selected.analysis_carrier,selected.inference),(64,32,16))
        capped=resolve_precision_groups('simulation',engine_precision=32,analysis_precision=64,
            strategy_parameter_precision=64,inference_precision=32)
        self.assertEqual((capped.engine,capped.analysis,capped.strategy_parameter),(32,32,32))
        self.assertEqual(capped.engine_carrier,32)
        self.assertEqual(len(capped.adjustments),2)
        for kind in ('simulation','optimization'):
            selected32=resolve_precision_groups(kind,engine_precision=32,analysis_precision=32,inference_precision=32)
            self.assertEqual(selected32.engine_carrier,32)
            self.assertEqual(selected32.analysis_carrier,32)
        self.assertEqual(resolve_precision_groups('simulation',inference_precision=8).inference,8)
        for kind,options in (('simulation',{'engine_precision':16}),('optimization',{'engine_precision':16}),('optimization',{'engine_precision':64}),
                             ('simulation',{'inference_precision':64})):
            with self.subTest(kind=kind,options=options),self.assertRaises(ValueError):
                resolve_precision_groups(kind,**options)

    def test_legacy_tef_tuple_preserves_pathfinder_descriptor_order(self):
        from research.core.simulation.gpu.strategy_registry import load_registry
        plugin = _load(_PROJECT/'sys/data/common/trading_strategies/tef/gpu.py', '_gpu_tef_registration_reference')
        PATHFINDER_PARAMETERS = plugin.PATHFINDER_PARAMETERS
        from research.core.simulation.gpu_replay import _pack_strategy_parameters
        path = _PROJECT/'sys/data/common/trading_strategies/tef/functions/teff_PATHFINDER.py'
        if not path.is_file():
            self.skipTest('Local private PATHFINDER is not installed')
        model = _load(path, '_gpu_tef_descriptor_reference')
        names = tuple(entry['name'] for entry in model.DESCRIPTOR)
        self.assertEqual(len(names), 24)
        self.assertEqual(names, PATHFINDER_PARAMETERS)
        values = tuple(float(index + 1) for index in range(24))
        spec = load_registry(_PROJECT).resolve('PATHFINDER')
        configuration = {'strategyType':'tef', 'teff_functionType':'PATHFINDER',
                         'teff_functionParams':values}
        self.assertEqual(_pack_strategy_parameters(spec, configuration), values)
        configuration['teff_functionParams'] = values[:-1]
        with self.assertRaisesRegex(ValueError, 'parameter count'):
            _pack_strategy_parameters(spec, configuration)

    def test_strategy_arithmetic_uses_common_source_and_engine_precision(self):
        from research.core.simulation.gpu.strategy_precision import require_strategy_precision
        custom=CUDAStrategy('custom',target_strategy().source,1,2,1)
        for strategy in (custom,target_strategy(),momentum_strategy()):
            for bits in (32,64):
                self.assertEqual(require_strategy_precision(strategy,bits),strategy.source)
            with self.assertRaisesRegex(ValueError,'engine precision'):
                require_strategy_precision(strategy,16)

    def test_reject_invalid_settings(self):
        for kwargs in ({'leverage': 0}, {'allocation_ratio': 2}, {'quantity_precision': -1},
                       {'market_fee': -1}, {'fsl_close': float('nan')}, {'order_type': 'STOP'}):
            with self.subTest(kwargs = kwargs), self.assertRaises(ValueError):
                SymbolConfig(**kwargs).values()

    def test_strategy_plugin_declarations_reject_invalid_columns_and_callbacks(self):
        from dataclasses import replace
        base = target_strategy()
        invalid = ({'positive_parameter_indices': (0, 0)}, {'positive_parameter_indices': (1,)},
            {'positive_parameter_indices': (True,)}, {'relative_time_feature_indices': (-1,)},
            {'relative_time_feature_indices': (2,)}, {'relative_time_feature_indices': (0, 0)},
            {'representative_intent_actions': (0,)}, {'representative_intent_actions': (1, 1)},
            {'representative_intent_actions': (5,)}, {'target_tracker_callback': 'invalid;callback'},
            {'intent_tracker_callback': 'track_intent'})
        for declaration in invalid:
            with self.subTest(declaration=declaration), self.assertRaises(ValueError):
                replace(base, **declaration)
        declared = replace(base, positive_parameter_indices=(0,),relative_time_feature_indices=(0,))
        self.assertEqual(declared.positive_parameter_indices, (0,))
        self.assertEqual(declared.relative_time_feature_indices, (0,))

    def test_no_cpu_fallback(self):
        with self.assertRaisesRegex(ValueError, 'CUDA tensor'):
            GPUSimulator().evaluate(torch.ones((1,2,4)), [], [], [SymbolConfig()], precision = 32)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required; no CPU fallback')
class GPUSimulationTests(unittest.TestCase):
    def _run_state_diagnostic_simulation(self, device, consumer=None, buffer_count=1):
        import copy
        import test_simulation_paths as fixture
        from research.core.simulation.simulation import Simulation
        params = fixture._configuration(ticks=32)
        first = params['positions']['BTCUSDT']
        first.update(assumedRatio=.5, weightedAssumedRatio=1)
        params['positions']['ETHUSDT'] = copy.deepcopy(first)
        params['assets']['USDT'].update(_positionSymbols=['BTCUSDT','ETHUSDT'],
            _positionSymbols_isolated=['BTCUSDT','ETHUSDT'])
        for config in params['tradeConfigurations'].values():
            config.update(strategyType='example_momentum',
                          strategyParams={'threshold':.0001,'quantity':.001})
        if device == 'GPU':
            params.update(precision=64, gpuWorkload=dict(chunkBars=7, bufferCount=buffer_count))
        ipc = fixture._MemoryIPC(fixture._rows(32))
        sim = Simulation(str(_PROJECT), 0, ipc, creationTime=fixture._BEGIN, device=device, **params)
        if consumer is not None:
            sim.setStateDiagnostics(consumer)
        sim.start()
        self.assertEqual(sim.getStatus(), 'PROCESSING', sim._Simulation__errorMsg)
        ipc.respond()
        fixture._complete(sim, ipc)
        saved = [payload for _, name, payload in ipc.requests if name == 'saveSimulationData']
        self.assertEqual(len(saved), 1)
        self.assertTrue(saved[0]['tradeLogs'])
        if device == 'GPU':
            buffers = sim.getGPUBufferDiagnostics()
            self.assertEqual(buffers['actual'], buffer_count)
            self.assertEqual(buffers['prepared_chunks'], 5)
            if buffer_count == 2:
                self.assertGreater(buffers['overlap_count'], 0)
        return sim, saved[0]

    def test_state_diagnostics_match_cpu_minutes_and_preserve_both_gpu_buffer_results(self):
        from research.core.simulation.state_diagnostics import SimulationState, first_state_mismatch
        import test_simulation_paths as fixture
        cpu_rows = []
        cpu, cpu_saved = self._run_state_diagnostic_simulation('CPU', cpu_rows.append)
        expected_times = list(range(fixture._BEGIN, fixture._BEGIN+32*60, 60))
        self.assertEqual([row.timestamp for row in cpu_rows], expected_times)
        initial = cpu_saved['assets']['USDT']['initialWalletBalance']
        self.assertEqual(cpu_rows[0], SimulationState(fixture._BEGIN, 0,
            (('BTCUSDT', 0), ('ETHUSDT', 0)), (('USDT', initial),)))
        for buffer_count in (1, 2):
            with self.subTest(buffer_count=buffer_count):
                plain, plain_saved = self._run_state_diagnostic_simulation('GPU', buffer_count=buffer_count)
                gpu_rows = []
                traced, traced_saved = self._run_state_diagnostic_simulation('GPU', gpu_rows.append, buffer_count)
                # A 7-bar workload crosses four actual production continuation
                # boundaries, including a final shorter window. No hooks or
                # simulation/strategy/account methods are replaced.
                self.assertEqual([row.timestamp for row in gpu_rows], expected_times)
                self.assertEqual(len({row.timestamp for row in gpu_rows}), 32)
                self.assertEqual(traced.getStateDiagnosticsStatus(),
                                 dict(active=True, delivered_rows=32, error=None))
                self.assertEqual(plain.getStateDiagnosticsStatus(),
                                 dict(active=False, delivered_rows=0, error=None))
                self.assertIsNone(first_state_mismatch(cpu_rows, gpu_rows))
                for field in ('tradeLogs', 'periodicReports', 'simulationSummary'):
                    self.assertEqual(plain_saved[field], traced_saved[field], field)
                    self.assertEqual(cpu_saved[field], traced_saved[field], field)
                last = gpu_rows[-1]
                self.assertEqual(last.trade_count, len(traced_saved['tradeLogs']))
                self.assertEqual(dict(last.wallet_balances)['USDT'],
                    traced_saved['simulationSummary']['USDT']['walletBalance_final'])
                for symbol, quantity in last.positions:
                    fills = [log for log in traced_saved['tradeLogs'] if log['positionSymbol'] == symbol]
                    self.assertTrue(fills)
                    self.assertEqual(quantity, fills[-1]['totalQuantity'])

    def test_state_diagnostic_consumer_failure_preserves_gpu_trade_results(self):
        from contextlib import redirect_stderr
        import io
        import test_simulation_paths as fixture
        _, plain_saved = self._run_state_diagnostic_simulation('GPU')
        delivered = []
        def fail_after_three(row):
            if len(delivered) == 3:
                raise RuntimeError('Expected GPU diagnostic consumer failure')
            delivered.append(row)
        errors = io.StringIO()
        with redirect_stderr(errors):
            failed, failed_saved = self._run_state_diagnostic_simulation('GPU', fail_after_three)
        self.assertEqual(failed.getStatus(), 'COMPLETED')
        self.assertEqual(len(delivered), 3)
        self.assertEqual(failed.getStateDiagnosticsStatus(), dict(active=False, delivered_rows=3,
            error=dict(type='RuntimeError', message='Expected GPU diagnostic consumer failure',
                       timestamp=fixture._BEGIN+180)))
        self.assertIn('Observation stopped', errors.getvalue())
        self.assertIn('state history is incomplete', errors.getvalue())
        for field in ('tradeLogs', 'periodicReports', 'simulationSummary'):
            self.assertEqual(plain_saved[field], failed_saved[field], field)

    def test_state_diagnostic_decoder_matches_trace_through_continuation_boundaries(self):
        from research.core.simulation.state_diagnostics import SimulationState, iter_gpu_states, first_state_mismatch
        times = tuple(1767225600+i*60 for i in range(8))
        symbols = ('BTCUSDT', 'ETHUSDT')
        values = (100., 102., 99., 103., 98., 104., 101., 100.)
        prices = torch.tensor([[[value+n*20, value+n*20+1, value+n*20-1, value+n*20]
                                for value in values] for n in range(2)], device='cuda', dtype=torch.float64)
        analysis = torch.tensor([[[1., .2], [1., .4], [-1., .3], [-1., .1],
                                  [1., .2], [1., 0.], [1., .3], [1., .3]]]*2,
                                device='cuda', dtype=torch.float64)
        configs = [SymbolConfig(symbol=symbol, allocation_ratio=.5) for symbol in symbols]
        engine = GPUSimulator()
        def run(begin, end, trace=None, continuation=None):
            return engine.evaluate(prices[:,begin:end], analysis[:,begin:end], [[1.]], configs,
                strategy=target_strategy(), precision=64, record_events=True, trace=trace,
                continuation=continuation, return_continuation=end != len(times))
        full_trace = torch.empty((8, 4), device='cuda', dtype=torch.float64)
        full = run(0, 8, full_trace)
        plain = run(0, 8)
        torch.testing.assert_close(full.stats, plain.stats, rtol=0, atol=0)
        torch.testing.assert_close(full.positions, plain.positions, rtol=0, atol=0)
        decoded = list(iter_gpu_states(full_trace, times, symbols, 'USDT'))
        self.assertEqual(decoded[0], SimulationState(times[0], 0,
            (('BTCUSDT', 0), ('ETHUSDT', 0)), (('USDT', 1000.),)))
        split_rows, continuation = [], None
        for begin, end in ((0, 4), (3, 6), (5, 8)):
            trace = torch.empty((end-begin, 4), device='cuda', dtype=torch.float64)
            result = run(begin, end, trace, continuation)
            split_rows.extend(iter_gpu_states(trace, times[begin:end], symbols, 'USDT', start_bar=int(begin != 0)))
            continuation = result.continuation
        self.assertEqual([row.timestamp for row in split_rows], list(times))
        self.assertEqual(len(split_rows), 8)
        self.assertIsNone(first_state_mismatch(decoded, split_rows))
        torch.testing.assert_close(result.stats, full.stats, rtol=0, atol=0)
        torch.testing.assert_close(result.positions, full.positions, rtol=0, atol=0)
        self.assertEqual(decoded[-1].trade_count, int(full.field('trade_count').item()))
        self.assertEqual(dict(decoded[-1].wallet_balances)['USDT'], full.field('wallet_balance').item())
        for index, symbol in enumerate(symbols):
            self.assertEqual(dict(decoded[-1].positions)[symbol], full.positions[0,index,0].item())
        for options in (dict(start_bar=2), dict(start_bar=-1)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                list(iter_gpu_states(full_trace, times, symbols, 'USDT', **options))
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            list(iter_gpu_states(full_trace, tuple(reversed(times)), symbols, 'USDT'))

    def test_strategy_parameters_quantize_every_symbol_and_protect_shared_mixed_columns(self):
        from dataclasses import replace
        from research.core.simulation.gpu.strategy_precision import quantize_strategy_parameters
        target=target_strategy()
        values=torch.tensor([[[.3001],[.7001]]],device='cuda',dtype=torch.float64)
        rounded=quantize_strategy_parameters(target,values,16,device='cuda')
        torch.testing.assert_close(rounded,values.half().double(),rtol=0,atol=0)
        self.assertFalse(torch.equal(rounded,values))
        prices=torch.full((2,3,4),100.,device='cuda',dtype=torch.float64)
        features=torch.ones((2,3,2),device='cuda',dtype=torch.float32)
        configs=[SymbolConfig(allocation_ratio=.5)]*2
        simulator=GPUSimulator()
        low=simulator.evaluate(prices,features,values,configs,engine_precision=32,
            analysis_precision=32,strategy_parameter_precision=16)
        expected=simulator.evaluate(prices,features,rounded,configs,engine_precision=32,
            analysis_precision=32,strategy_parameter_precision=32)
        for name in ('positions','stats'):
            torch.testing.assert_close(getattr(low,name),getattr(expected,name),rtol=0,atol=0)
        # The same shared slot is a real coefficient for symbol 0 and an integer
        # for symbol 1. Only symbol 0 may receive the half-rounded value.
        integer=replace(target,strategy_parameter_indices=(),integer_parameter_indices=(0,))
        mixed=replace(target,symbol_strategies=(target,integer))
        shared=torch.tensor([[2049.]],device='cuda',dtype=torch.float64)
        result=quantize_strategy_parameters(mixed,shared,16,device='cuda')
        self.assertEqual(result.shape,(1,2,1))
        self.assertEqual(result[0,:,0].tolist(),[2048.,2049.])
        self.assertEqual(shared.item(),2049.)
        integer_input=torch.tensor([[2049]],device='cuda',dtype=torch.int64)
        self.assertEqual(quantize_strategy_parameters(target,integer_input,16,device='cuda').item(),2048.)
        # Identical coefficient declarations still require independent rows when
        # another symbol protects a quantity in the same shared input row.
        from research.core.simulation.gpu.mixed_strategies import mixed_strategy
        component=replace(target,parameter_count=2)
        configs=[SymbolConfig(allocation_ratio=.5)]*2
        mixed=mixed_strategy((component,momentum_strategy()),configs)
        shared=torch.tensor([[.3001,.1234567891]],device='cuda',dtype=torch.float64)
        features=torch.zeros((2,3,2),device='cuda',dtype=torch.float64)
        features[1,:,0]=torch.arange(3,device='cuda',dtype=torch.float64)*60
        result=simulator.evaluate(prices,features,shared,configs,strategy=mixed,
            engine_precision=64,analysis_precision=64,strategy_parameter_precision=64,
            record_events=True,return_continuation=True)
        self.assertEqual(result.continuation.candidates.shape,(1,2,2))
        self.assertEqual(result.continuation.candidates[0,0,1].item(),shared[0,1].item())
        self.assertEqual(result.continuation.candidates[0,1,1].item(),1.)
        self.assertEqual(result.continuation.financial_parameters[0,0].item(),shared[0,1].item())


    def test_engine_precision_controls_actual_financial_inputs_and_execution(self):
        from research.core.simulation.gpu.strategies import order_batch_strategy
        price=100000001.
        prices=torch.tensor([[[price,price+1,price-1,price]]*4],device='cuda',dtype=torch.float64)
        features=torch.zeros((1,4,8),device='cuda',dtype=torch.float64)
        features[0,0]=torch.tensor([1,1,.125,0,0,0,0,0],device='cuda',dtype=torch.float64)
        config=[SymbolConfig(market_fee=0,limit_fee=0,quantity_precision=3)]
        for bits,dtype in ((32,torch.float32),(64,torch.float64)):
            with self.subTest(engine=bits):
                result=GPUSimulator().evaluate(prices,features,[[1.]],config,
                    strategy=order_batch_strategy(1),engine_precision=bits,analysis_precision=32,
                    initial_balance=100000001.,record_events=True)
                logs=result.fill_events()
                self.assertEqual(len(logs),1)
                expected=float(torch.tensor(price,dtype=dtype))
                self.assertEqual(logs[0]['price'],expected)
                self.assertEqual(logs[0]['quantity'],.125)
                self.assertEqual(result.positions.dtype,dtype)
                self.assertEqual(result.positions[0,0,1].item(),expected)
                self.assertEqual(result.field('wallet_balance').item(),expected)
                self.assertEqual(result.stats.dtype,torch.float64)

    def test_engine32_wallet_addition_runs_in_fp32(self):
        from research.core.simulation.gpu.strategies import order_batch_strategy
        prices=torch.tensor([[[100.,100.,100.,100.],[100.,101.,100.,101.],
            [101.,101.,101.,101.],[101.,101.,101.,101.]]],device='cuda',dtype=torch.float64)
        handlers=torch.zeros((1,4,8),device='cuda',dtype=torch.float64)
        handlers[0,0]=torch.tensor([1,1,1,0,0,0,0,0],device='cuda',dtype=torch.float64)
        handlers[0,1]=torch.tensor([2,-1,0,0,0,0,0,1],device='cuda',dtype=torch.float64)
        config=[SymbolConfig(isolated=False,market_fee=0,limit_fee=0,quantity_precision=0)]
        for bits,wallet in ((32,16777216.),(64,16777217.)):
            with self.subTest(engine=bits):
                result=GPUSimulator().evaluate(prices,handlers,[[1.]],config,
                    strategy=order_batch_strategy(1),engine_precision=bits,analysis_precision=32,
                    initial_balance=16777216.,record_events=True)
                self.assertEqual(result.field('trade_count').item(),2)
                self.assertEqual(result.positions[0,0,0].item(),0)
                self.assertEqual(result.field('wallet_balance').item(),wallet)

    def test_engine_financial_sidecar_uses_engine_dtype(self):
        from research.core.simulation.gpu.financial_inputs import financial_input_layout,pack_financial_inputs
        from research.core.simulation.gpu.strategies import order_batch_strategy
        parameters=torch.tensor([[.001,.1234567891]],device='cuda',dtype=torch.float64)
        analysis=torch.zeros((1,3,1),device='cuda',dtype=torch.float64)
        layout=financial_input_layout(momentum_strategy(),1)
        for dtype in (torch.float32,torch.float64):
            with self.subTest(dtype=dtype):
                values,_=pack_financial_inputs(layout,parameters,analysis,device='cuda',dtype=dtype)
                self.assertEqual(values.dtype,dtype)
                self.assertEqual(values[0,0].item(),parameters[0,1].to(dtype).item())
        strategy=order_batch_strategy(1)
        handlers=torch.zeros((1,3,8),device='cuda',dtype=torch.float64)
        handlers[0,0,2]=.1234567891;handlers[0,0,4]=100.1234567891
        layout=financial_input_layout(strategy,1)
        _,values=pack_financial_inputs(layout,[[1.]],handlers,device='cuda',dtype=torch.float32)
        self.assertEqual(values.dtype,torch.float32)
        self.assertEqual(values[:2].tolist(),handlers[0,0,[2,4]].float().tolist())

    def test_engine_precision_checkpoints_preserve_own_state_and_fp64_statistics(self):
        prices=torch.tensor([[[v,v+1,v-1,v] for v in (100.123456789,101.1,102.2,101.3,100.4,103.5)]],
            device='cuda',dtype=torch.float64)
        analysis=torch.tensor([[[1.,.25],[1.,.5],[-1.,.5],[-1.,.25],[1.,.25],[1.,.5]]],
            device='cuda',dtype=torch.float32)
        for bits,dtype in ((32,torch.float32),(64,torch.float64)):
            with self.subTest(engine=bits):
                options=dict(engine_precision=bits,analysis_precision=32,record_events=True,initial_balance=1000.123456789)
                simulator=GPUSimulator();config=[SymbolConfig(quantity_precision=3)]
                full=simulator.evaluate(prices,analysis,[[.5]],config,**options)
                first=simulator.evaluate(prices[:,:4],analysis[:,:4],[[.5]],config,
                    return_continuation=True,**options)
                resumed=simulator.evaluate(prices[:,3:],analysis[:,3:],[[.5]],config,
                    continuation=first.continuation,**options)
                self.assertEqual(first.continuation.last_prices.dtype,dtype)
                self.assertEqual(first.continuation.buffer.dtype,torch.uint8)
                self.assertEqual(resumed.positions.dtype,dtype)
                self.assertEqual(resumed.stats.dtype,torch.float64)
                for name in ('stats','positions'):
                    torch.testing.assert_close(getattr(resumed,name),getattr(full,name),rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(torch.cat((first.account_history,resumed.account_history[1:])),
                    full.account_history,rtol=0,atol=0,equal_nan=True)

    def test_fp64_strategy_parameter_survives_fp32_analysis_carrier(self):
        value=.123456789123
        source=target_strategy().source.replace('*direction = a[0];','state[0]=p[0]; *direction = a[0];')
        strategy=CUDAStrategy('parameter64_fixture',source,1,2,1,strategy_parameter_indices=(0,))
        prices=torch.full((1,3,4),100.,device='cuda',dtype=torch.float64)
        analysis=torch.ones((1,3,2),device='cuda',dtype=torch.float32)
        for parameter_bits,expected in ((64,value),(32,float(torch.tensor(value,dtype=torch.float32)))):
            with self.subTest(parameter=parameter_bits):
                result=GPUSimulator().evaluate(prices,analysis,[[value]],[SymbolConfig()],
                    strategy=strategy,engine_precision=64,analysis_precision=32,
                    strategy_parameter_precision=parameter_bits,record_events=True)
                active=result.events[...,0].ne(0).any(-1)
                self.assertGreater(int(active.sum()),0)
                self.assertEqual(result.event_states[active][0,0].item(),expected)

    def test_fp64_engine_uses_fp64_callback_state_with_fp32_analysis_and_protects_prices(self):
        # FP32 indicator storage must not lower the FP64 engine callback recurrence.
        source='''
__device__ void strategy_step(const real* prices,const real* analysis,const real* p,real* state,
 int symbol,int t,int bars,int features,real* direction,real* target) {
 if(state[1]==0){state[0]=p[1];state[1]=1;}
 state[0]=state[0]+p[0];*direction=1;*target=state[0]-p[1];
}'''
        strategy=CUDAStrategy('typed_recurrence_fixture',source,2,1,2)
        prices=torch.full((1,4,4),100.,device='cuda',dtype=torch.float64)
        analysis=torch.zeros((1,4,1),device='cuda',dtype=torch.float32)
        simulator=GPUSimulator()
        common=dict(strategy=strategy,record_events=True,engine_precision=64,inference_precision=16)
        low=simulator.evaluate(prices,analysis,[[1.,16777216.]],[SymbolConfig()],analysis_precision=32,**common)
        high=simulator.evaluate(prices,analysis.double(),[[1.,16777216.]],[SymbolConfig()],analysis_precision=64,**common)
        self.assertGreater(low.field('trade_count').item(),0)
        self.assertEqual(low.field('trade_count').item(),high.field('trade_count').item())
        self.assertEqual(low.positions.dtype,torch.float64)
        from research.core.simulation.gpu.strategies import order_batch_strategy
        precise=torch.full((1,4,4),100000000.13,device='cuda',dtype=torch.float64)
        handlers=torch.zeros((1,4,8),device='cuda',dtype=torch.float32)
        handlers[0,0]=torch.tensor((1,1,.125,0,0,0,0,0),device='cuda')
        result=simulator.evaluate(precise,handlers,[[1.]],[SymbolConfig(quantity_precision=8)],
            strategy=order_batch_strategy(1),engine_precision=64,analysis_precision=32,
            inference_precision=16,initial_balance=1e9,record_events=True)
        self.assertEqual(result.fill_events()[0]['price'],100000000.13)
        self.assertEqual(result.fill_events()[0]['quantity'],.125)
        self.assertEqual(result.positions.dtype,torch.float64)
        first=simulator.evaluate(precise[:,:3],handlers[:,:3],[[1.]],[SymbolConfig(quantity_precision=8)],
            strategy=order_batch_strategy(1),engine_precision=64,analysis_precision=32,
            inference_precision=16,initial_balance=1e9,record_events=True,return_continuation=True)
        with self.assertRaisesRegex(ValueError,'Continuation strategy, precision'):
            simulator.evaluate(precise[:,2:],handlers[:,2:],[[1.]],[SymbolConfig(quantity_precision=8)],
                strategy=order_batch_strategy(1),engine_precision=64,analysis_precision=32,
                inference_precision=32,initial_balance=1e9,record_events=True,continuation=first.continuation)

    def test_recorded_multisymbol_stop_options_match_unrecorded_execution(self):
        """Disabled, one-sided and zero-distance stops keep every execution field."""
        from research.core.simulation.gpu.strategies import order_batch_strategy
        symbols,bars=5,10
        levels=(100.,100.,104.,101.,97.,95.,100.,103.,98.,100.)
        prices=torch.tensor([[[v,v+2,v-2,v] for v in levels]]*symbols,device='cuda',dtype=torch.float64)
        target=torch.tensor([[[1. if t<5 else -1.,(.4,.6,.5,.7,.3)[t%5]]
            for t in range(bars)]]*symbols,device='cuda',dtype=torch.float64)
        clock=torch.arange(bars,device='cuda',dtype=torch.float64).view(1,bars,1).expand(symbols,-1,-1).contiguous()*60
        orders=torch.zeros((symbols,bars,16),device='cuda',dtype=torch.float64)
        for t,record in {0:(1,1,1.,0,0.,0,0,0),2:(3,-1,.5,0,0.,2,0,1),
                4:(2,-1,0.,0,0.,0,0,1),6:(1,-1,1.,0,0.,0,0,0)}.items():
            orders[:,t,:8]=torch.tensor(record,device='cuda',dtype=torch.float64)
        settings=((None,None),(.03,None),(None,.02),(.03,.02),(0.,None))
        configs=[SymbolConfig(leverage=5,isolated=bool(s%2),allocation_ratio=.2,
            fsl_immediate=immediate,fsl_close=close,post_stop_loss_reentry=True)
            for s,(immediate,close) in enumerate(settings)]
        depth=torch.full((symbols,bars,13),10000.,device='cuda',dtype=torch.float64);depth[:,:,12]=0
        times=torch.arange(bars,device='cuda',dtype=torch.int64)*60+1767225600
        cases=((target_strategy(),target,[[1.]],(16,32,64)),
            (momentum_strategy(),clock,[[.001,.3]],(16,32,64)),
            (order_batch_strategy(2),orders,[[1.]],(32,64)))
        for strategy,analysis,candidates,precisions in cases:
            for bits in precisions:
                with self.subTest(strategy=strategy.name,bits=bits):
                    simulator=GPUSimulator()
                    options=dict(strategy=strategy,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,initial_balance=10000.,
                        timestamps=times,consider_slippage=True,depth=depth)
                    reference=simulator.evaluate(prices,analysis,candidates,configs,record_events=False,**options)
                    actual=simulator.evaluate(prices,analysis,candidates,configs,record_events=True,**options)
                    self.assertGreater(actual.field('trade_count').item(),0)
                    events=actual.fill_events()
                    self.assertTrue(any(event['logic_source'] in ('FSLIMMED','FSLCLOSE') for event in events))
                    torch.testing.assert_close(actual.stats,reference.stats,rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(actual.positions,reference.positions,rtol=0,atol=0,equal_nan=True)
                    # Both production account recorders must see the same data.
                    serial=simulator.evaluate(prices,analysis,candidates,configs,record_events=True,
                        _account_snapshot_max_bytes=0,**options)
                    for field in ('stats','positions','events','account_history'):
                        torch.testing.assert_close(getattr(actual,field),getattr(serial,field),
                            rtol=0,atol=0,equal_nan=True)

    def test_market_recording_preserves_unrecorded_allocation_refreshes_and_resume(self):
        """Keep sums through existing entries/exits and rescan after every boundary."""
        bars,symbols=11,5
        levels=(100.,101.,102.,103.,100.,98.,97.,2.,100.,101.,99.)
        prices=torch.tensor([[[v,v+1,max(.5,v-1),v] for v in levels]]*symbols,
            device='cuda',dtype=torch.float64)
        weights=(.3,.6,.4,.5,.9,.7,.8,.6,.4,.2,0.)
        signals=torch.tensor([[[1. if t<7 else -1.,
            0. if (s>=3 and t<3) or (s==0 and t==5) else weights[t]]
            for t in range(bars)] for s in range(symbols)],device='cuda',dtype=torch.float64)
        configs=[SymbolConfig(leverage=10,isolated=bool(s%2),allocation_ratio=.2,
            fsl_immediate=.03 if s%2 else None,fsl_close=.02 if s%2 else None,
            post_stop_loss_reentry=bool(s%2)) for s in range(symbols)]
        depth=torch.full((symbols,bars,13),10000.,device='cuda',dtype=torch.float64)
        depth[:,:,12]=0
        times=torch.arange(bars,device='cuda',dtype=torch.int64)*60+1767225600
        for bits in (16,32,64):
            with self.subTest(bits=bits):
                simulator=GPUSimulator()
                options=dict(engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,initial_balance=10000.,consider_slippage=True,
                    depth=depth,timestamps=times)
                reference=simulator.evaluate(prices,signals,[[1.]],configs,record_events=False,**options)
                actual=simulator.evaluate(prices,signals,[[1.]],configs,record_events=True,**options)
                self.assertGreater(actual.field('trade_count').item(),0)
                self.assertGreater(actual.field('liquidation_count').item(),0)
                torch.testing.assert_close(actual.stats,reference.stats,rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(actual.positions,reference.positions,rtol=0,atol=0,equal_nan=True)
                # The checkpoint follows the first partial EXIT while some
                # symbols are still flat, then crosses fresh entries, reduction,
                # a full close, FSL and forced liquidation in the second window.
                first=simulator.evaluate(prices[:,:4],signals[:,:4],[[1.]],configs,
                    record_events=True,return_continuation=True,**dict(options,depth=depth[:,:4],timestamps=times[:4]))
                resumed=simulator.evaluate(prices[:,3:],signals[:,3:],[[1.]],configs,
                    record_events=True,continuation=first.continuation,
                    **dict(options,depth=depth[:,3:],timestamps=times[3:]))
                resumed.fill_events()
                for field in ('stats','positions'):
                    torch.testing.assert_close(getattr(resumed,field),getattr(actual,field),rtol=0,atol=0,equal_nan=True)
                observed=resumed.events.clone();active=observed[...,0]!=0
                observed[...,1][active]+=3
                torch.testing.assert_close(torch.cat((first.events,observed[1:])),actual.events,
                    rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(torch.cat((first.account_history,resumed.account_history[1:])),
                    actual.account_history,rtol=0,atol=0,equal_nan=True)

    def test_generic_unfilled_late_entry_reservation_matches_cpu_next_symbol_size(self):
        """Native persistent handlers reserve allocation before a LIMIT fills."""
        from test_gpu_portfolio_parity import create_cpu, advance_cpu
        from research.core.simulation.gpu.strategies import order_batch_strategy
        symbols=('BTCUSDT','ETHUSDT','BNBUSDT')
        times=[1767225600+60*t for t in range(3)]
        configs=[SymbolConfig(leverage=2,allocation_ratio=1/3,quantity_precision=6) for _ in symbols]
        prices=torch.tensor([[[100.,101.,99.,100.]]*3]*3,device='cuda',dtype=torch.float64)
        analysis=torch.zeros((3,3,8),device='cuda',dtype=torch.float64)
        # First decision: middle MARKET fills, last LIMIT waits. The next
        # first-symbol order must see the last symbol's reserved allocation.
        batches={0:((1,1.,0,100.,0),(2,1.,1,95.,0)),1:((0,1.,0,100.,3),)}
        cpu=create_cpu(symbols,times,configs,strategy_type='example_momentum',
            strategy_params=[{'threshold':.01,'quantity':.1} for _ in symbols],initial_balance=1000.)
        for t,stamp in enumerate(times):
            advance_cpu(cpu,symbols,stamp,prices[:,t].cpu().tolist())
            if t==1:
                self.assertEqual(cpu._Simulation__positions[symbols[-1]]['quantity'],0)
                self.assertGreater(cpu._Simulation__positions[symbols[-1]]['allocatedBalance'],0)
            for s,size,kind,price,size_type in batches.get(t,()):
                analysis[s,t]=torch.tensor((1,1,size,kind,price,size_type,0,0),device='cuda',dtype=torch.float64)
                cpu._Simulation__positions[symbols[s]]['_tradeHandlers'].append(dict(
                    type='ENTRY',side='BUY',orderType='LIMIT' if kind else 'MARKET',tefVal=size,
                    sizeType='TARGET_EXPOSURE' if size_type==3 else 'QUANTITY',sizeValue=size,price=price,
                    expiration=None,reduceOnly=False,strategyID='example_momentum',
                    tradeConfigurationCode=cpu._Simulation__positions_def[symbols[s]]['tradeConfigurationCode'],timestamp=stamp))
        self.assertEqual(len(cpu._Simulation__tradeLogs),2)
        for recorded in (False,True):
            result=GPUSimulator().evaluate(prices,analysis,[[1.]],configs,strategy=order_batch_strategy(1),
                initial_balance=1000.,precision=64,record_events=recorded,
                timestamps=torch.tensor(times,device='cuda',dtype=torch.int64))
            self.assertEqual(result.positions[0,0,0].item(),cpu._Simulation__positions[symbols[0]]['quantity'])
            self.assertEqual(result.field('wallet_balance').item(),cpu._Simulation__assets['USDT']['walletBalance'])
            self.assertEqual(result.field('trade_count').item(),len(cpu._Simulation__tradeLogs))
            if recorded:
                self.assertEqual([event['quantity'] for event in result.fill_events()],
                    [log['quantity'] for log in cpu._Simulation__tradeLogs])

    def test_unfilled_late_target_entry_reserves_allocation_until_account_update(self):
        """A later unfilled LIMIT must constrain an earlier symbol next minute."""
        from dataclasses import replace
        from test_gpu_portfolio_parity import create_cpu
        symbols = ('BTCUSDT','ETHUSDT','XRPUSDT','BNBUSDT','ADAUSDT',
                   'DOGEUSDT','DOTUSDT','LTCUSDT','LINKUSDT','ATOMUSDT')
        times = [1767225600+60*t for t in range(4)]
        prices = torch.tensor([[[100.,101.,99.,100.]]*4]*10,device='cuda',dtype=torch.float64)
        prices[-1,1,2] = 100.  # Last symbol's first LIMIT does not touch.
        signals = torch.ones((10,4,2),device='cuda',dtype=torch.float64)
        signals[:,:,1] = .5
        signals[0,0,1] = 0.  # First symbol enters only on the following minute.
        signals[-1,1:,1] = 0.
        configs = [SymbolConfig(leverage=2,isolated=bool(s%2),allocation_ratio=.1,
            order_type='LIMIT',order_offset=.0005,quantity_precision=2) for s in range(10)]
        liquidity = torch.tensor([[[1000.,500.,0.]]*4]*10,device='cuda',dtype=torch.float64)
        for partial in (False,True):
            cpu = create_cpu(symbols,times,[replace(c,isolated=True,order_type='MARKET') for c in configs])
            cpu._Simulation__partialLimitFills = partial
            asset = cpu._Simulation__assets_def['USDT']
            asset['_positionSymbols_crossed'] = list(symbols[::2])
            asset['_positionSymbols_isolated'] = list(symbols[1::2])
            for symbol,config in zip(symbols,configs):
                definition = cpu._Simulation__positions_def[symbol]
                definition['isolated'] = config.isolated
                cpu._Simulation__tradeConfigurations[definition['tradeConfigurationCode']].update(
                    isolated=config.isolated,orderType='LIMIT',orderOffset=.0005)
            for t,stamp in enumerate(times):
                for s,symbol in enumerate(symbols):
                    cpu._Simulation__data_raw[symbol]['kline'][stamp] = (
                        stamp,stamp+59,*prices[s,t].cpu().tolist(),0,1000.,100000.,500.,50000.,True,0)
                # Same production loop as Simulation.__processSimulation, using
                # actual fills, account refreshes, and minute-end TEF cleanup.
                cpu._Simulation__handleKlines(stamp)
                idle = True
                for symbol in symbols:
                    while True:
                        cpu._Simulation__processTradeHandlers(symbol,stamp)
                        if not cpu._Simulation__processTrades(symbol,stamp): break
                        cpu._Simulation__updateAccount(stamp)
                        idle = False
                if idle: cpu._Simulation__updateAccount(stamp)
                for symbol in symbols:
                    position = cpu._Simulation__positions[symbol]
                    order = position['_orderCreationRequest']
                    if order is not None and order['result'] is None:
                        cpu._Simulation__removeOrder(order['orderCode'])
                        position['_orderCreationRequest'] = None
                    position['_tradeHandlers'].clear()
                if t == 1:
                    self.assertEqual(cpu._Simulation__positions[symbols[-1]]['quantity'],0)
                    self.assertGreater(cpu._Simulation__positions[symbols[-1]]['allocatedBalance'],0)
                # Supply real LIMIT handlers at creation, with the same
                # side-dependent decision-close prices as the production path.
                for s,symbol in enumerate(symbols):
                    position = cpu._Simulation__positions[symbol]
                    for action,side,offset in (('EXIT','SELL',1.),('ENTRY','BUY',-1.)):
                        position['_tradeHandlers'].append(dict(type=action,side=side,orderType='LIMIT',
                            tefVal=float(signals[s,t,1]),
                            price=round(position['currentPrice']*(1+offset*configs[s].order_offset),configs[s].price_precision),
                            strategyID='tef',timestamp=stamp))
            for recorded in (False,True):
                result = GPUSimulator().evaluate(prices,signals,[[1.]],configs,
                    initial_balance=100000.,precision=64,operation='simulation',record_events=recorded,
                    partial_limit_fills=partial,liquidity=liquidity if partial else None)
                self.assertEqual(float(result.field('wallet_balance')[0]),cpu._Simulation__assets['USDT']['walletBalance'])
                self.assertEqual(int(result.field('trade_count')[0]),len(cpu._Simulation__tradeLogs))
                if recorded:
                    events = result.events[result.events[...,0]!=0].cpu().tolist()
                    for event,log in zip(events,cpu._Simulation__tradeLogs):
                        self.assertEqual((event[5],event[6],event[10],event[11],event[12],event[14]),
                            (log['price'],log['quantity'],log['profit'],log['tradingFee'],log['totalQuantity'],log['walletBalance']))

    def test_ten_symbol_partial_limit_ledger_matches_every_chunk_boundary(self):
        """Mixed-margin recorded execution keeps exact continuation outputs."""
        bars, symbols = 12, 10
        levels = (100.,101.,102.,103.,98.,97.,104.,103.,95.,100.,102.,99.)
        prices = torch.tensor([[[v+s*4,v+s*4+2,v+s*4-2,v+s*4] for v in levels]
            for s in range(symbols)], device='cuda', dtype=torch.float64)
        analysis = torch.tensor([[[0. if t<2 else (1. if (t+s)%5<3 else -1.),
            (0.,.2,.2,.7,.7,.2,0.,.4)[t%8]] for t in range(bars)] for s in range(symbols)],
            device='cuda', dtype=torch.float64)
        depth = torch.full((symbols,bars,13),10000.,device='cuda',dtype=torch.float64)
        depth[:,:,12] = 0
        liquidity = torch.tensor([[[.3,.2,0.]]*bars]*symbols,device='cuda',dtype=torch.float64)
        configs = [SymbolConfig(leverage=2,isolated=bool(s%2),allocation_ratio=.1,
            order_type='LIMIT',order_offset=.0005,quantity_precision=2,
            fsl_immediate=.03,fsl_close=.02) for s in range(symbols)]
        for bits in (32,64):
            self._assert_streaming_splits(prices,analysis,[[1.]],configs,target_strategy(),bits,
                initial_balance=10000.,consider_slippage=True,depth=depth,
                partial_limit_fills=True,liquidity=liquidity)

    def test_cross_liquidation_snapshot_reuse_refreshes_after_each_fill(self):
        """Idle CROSS checks, a late fill, mark refresh and liquidation use native CPU orders."""
        from dataclasses import replace
        from common.trade_core import margin
        from test_gpu_portfolio_parity import create_cpu, advance_cpu, _queue_target
        symbols=('BTCUSDT','ETHUSDT','XRPUSDT','BNBUSDT')
        levels=(100.,100.,100.,100.,101.,100.,2.,100.)
        rows=[[[v,v+1,v-1,v] for v in levels] for _ in symbols]
        prices=torch.tensor(rows,device='cuda',dtype=torch.float64)
        signals=[[[1.,.5 if t==0 else .499999] for t in range(len(levels))] for _ in symbols]
        # The last symbol changes exposure after earlier symbols checked the
        # unchanged CROSS portfolio. A following price move refreshes all marks.
        signals[-1][3][1]=.7
        analysis=torch.tensor(signals,device='cuda',dtype=torch.float64)
        times=[1767225600+60*t for t in range(len(levels))]
        for mixed in (False,True):
            configs=[SymbolConfig(leverage=10,isolated=mixed and s==1,
                allocation_ratio=.25,quantity_precision=2,
                maintenance_tiers=tuple((row[1],row[2],row[4],row[5])
                    for row in margin._LEVERAGEMARGINTABLE[symbol])) for s,symbol in enumerate(symbols)]
            cpu=create_cpu(symbols,times,[replace(c,isolated=True) for c in configs])
            asset=cpu._Simulation__assets_def['USDT']
            asset['_positionSymbols_crossed']=[s for s,c in zip(symbols,configs) if not c.isolated]
            asset['_positionSymbols_isolated']=[s for s,c in zip(symbols,configs) if c.isolated]
            for symbol,config in zip(symbols,configs):
                cpu._Simulation__positions_def[symbol]['isolated']=config.isolated
            for t,stamp in enumerate(times):
                advance_cpu(cpu,symbols,stamp,[row[t] for row in rows])
                _queue_target(cpu,symbols,stamp,analysis[:,t].cpu().numpy(),torch.ones((4,1)).numpy())
            reference=GPUSimulator().evaluate(prices,analysis,[[1.]],configs,
                initial_balance=100000.,precision=64,record_events=True)
            self.assertGreater(reference.field('liquidation_count').item(),0)
            self.assertEqual(reference.field('wallet_balance').item(),cpu._Simulation__assets['USDT']['walletBalance'])
            self.assertEqual(reference.field('trade_count').item(),len(cpu._Simulation__tradeLogs))
            events=reference.events[reference.events[...,0]!=0].cpu().tolist()
            for event,log in zip(events,cpu._Simulation__tradeLogs):
                self.assertEqual((event[5],event[6],event[10],event[11],event[12],event[14]),
                    (log['price'],log['quantity'],log['profit'],log['tradingFee'],log['totalQuantity'],log['walletBalance']))
            for bits in (16,32,64):
                self._assert_streaming_splits(prices,analysis,[[1.]],configs,target_strategy(),bits,
                    initial_balance=100000.,_expect_liquidation=True)

    def test_mixed_target_intent_reuses_native_execution_and_checkpoints(self):
        """One mixed input covers target fills, stops, reservations and resume."""
        from research.core.simulation.gpu.mixed_strategies import mixed_strategy
        levels=(100.,100.,100.,104.,100.,98.,101.,100.,2.,100.,102.,99.)
        bars=len(levels)
        prices=torch.tensor([[[v,v+2,max(.5,v-2),v] for v in levels]]*3+
            [[[100.,102.,98.,100.]]*bars],device='cuda',dtype=torch.float64)
        prices[2,1,2]=100.  # Last target's ADAPTIVE entry does not touch.
        target=torch.tensor([[[1.,weight] for weight in
            (.6,.9,.6,.3,1.,.4,.7,.6,.5,.5,.2,0.)]]*3+
            [[[0.,0.]]*bars],device='cuda',dtype=torch.float64)
        features=target.clone()
        features[3,:,0]=torch.arange(bars,device='cuda',dtype=torch.float64)*60
        depth=torch.full((4,bars,13),10000.,device='cuda',dtype=torch.float64)
        depth[:,:,12]=0
        liquidity=torch.tensor([[[10.,5.,0.]]*bars]*4,device='cuda',dtype=torch.float64)
        times=torch.arange(bars,device='cuda',dtype=torch.int64)*60+1767225600
        configs=[SymbolConfig(leverage=10,isolated=False,allocation_ratio=.25),
            SymbolConfig(leverage=10,allocation_ratio=.25,order_type='LIMIT',order_offset=.0005,
                fsl_immediate=.03,fsl_close=.02,post_stop_loss_reentry=False),
            SymbolConfig(leverage=10,allocation_ratio=.25,order_type='ADAPTIVE',order_offset=0,
                fsl_immediate=.03,fsl_close=.02,post_stop_loss_reentry=True),
            SymbolConfig(allocation_ratio=.25)]
        strategy=mixed_strategy((target_strategy(),)*3+(momentum_strategy(),),configs)
        simulator=GPUSimulator()
        def evaluate(selected,analysis,parameters,begin=0,end=bars,continuation=None):
            # Keep the continuation ABI for every call, including the full
            # reference: each descriptor compiles once, independent of splits.
            return simulator.evaluate(prices[:,begin:end],analysis[:,begin:end],parameters,configs,
                strategy=selected,precision=64,initial_balance=1000.,record_events=True,
                consider_slippage=True,depth=depth[:,begin:end],partial_limit_fills=True,
                liquidity=liquidity[:,begin:end],timestamps=times[begin:end],
                continuation=continuation,return_continuation=True)
        reference=evaluate(target_strategy(),target,[[[1.]]*4])
        parameters=[[[1.,0.]]*3+[[1.,.1]]]
        full=evaluate(strategy,features,parameters)
        self.assertGreater(full.field('liquidation_count').item(),0)
        native_events=reference.fill_events()
        self.assertEqual(next(event['quantity'] for event in native_events if event['symbol_index']==1),5.)
        self.assertEqual(next(event['index'] for event in native_events if event['symbol_index']==2),2)
        stop_bar=reference.events[5,1]
        self.assertEqual(stop_bar[stop_bar[:,0]!=0,9].tolist(),[0.,3.])
        for field in ('stats','positions','events','account_history'):
            torch.testing.assert_close(getattr(full,field),getattr(reference,field),rtol=0,atol=0,equal_nan=True)
        begin=0;continuation=None;events=[];accounts=[];states=[];trackers=[]
        for end in (6,9,bars):
            result=evaluate(strategy,features,parameters,begin,end,continuation)
            result.fill_events()
            observed=result.events.clone()
            active=observed[...,0]!=0
            observed[...,1][active]+=begin
            skip=int(begin!=0)
            events.append(observed[skip:]);accounts.append(result.account_history[skip:])
            states.append(result.event_states[skip:]);trackers.append(result.event_tracker[skip:])
            continuation=result.continuation;begin=end-1
        for field in ('stats','positions'):
            torch.testing.assert_close(getattr(result,field),getattr(full,field),rtol=0,atol=0,equal_nan=True)
        torch.testing.assert_close(torch.cat(events),full.events,rtol=0,atol=0,equal_nan=True)
        torch.testing.assert_close(torch.cat(accounts),full.account_history,rtol=0,atol=0,equal_nan=True)
        active=(full.events[...,0]!=0).any(-1)
        torch.testing.assert_close(torch.cat(states)[active],full.event_states[active],rtol=0,atol=0,equal_nan=True)
        torch.testing.assert_close(torch.cat(trackers)[active],full.event_tracker[active],rtol=0,atol=0,equal_nan=True)

    def test_partial_limit_generic_intent_inheritance_and_explicit_type(self):
        prices = torch.tensor([[[100.,101.,99.,100.]]*4],device='cuda',dtype=torch.float64)
        analysis = torch.zeros((1,4,1),device='cuda',dtype=torch.float64)
        volumes = torch.tensor([[[.3,.2,0.]]*4],device='cuda',dtype=torch.float64)
        for configured,explicit,expected in (('LIMIT',None,[.1,.1,.1]),('LIMIT',0,[.3]),
                ('MARKET',1,[.1,.1,.1]),('ADAPTIVE',None,[.1,.1,.1])):
            source = '''
__device__ void strategy_intent(const real* prices,const real* analysis,const real* parameters,
 real* state,int symbol,int t,int bars,int features,const AccountSnapshot* account,OrderIntent* order) {
 if(state[0]!=0) return;
 state[0]=1;order->action=1;order->direction=1;order->quantity=parameters[0];
 EXPLICIT_TYPE
}'''.replace('EXPLICIT_TYPE','' if explicit is None else 'order->order_type='+str(explicit)+';order->price=100;')
            strategy = CUDAStrategy('partial_intent_fixture',source,1,1,1,contract='intent')
            for bits in (32,64):
                with self.subTest(configured=configured,explicit=explicit,bits=bits):
                    result = GPUSimulator().evaluate(prices,analysis,[[.3]],
                        [SymbolConfig(order_type=configured,quantity_precision=2)],strategy=strategy,
                        engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,record_events=True,partial_limit_fills=True,liquidity=volumes)
                    quantities = [event['quantity'] for event in result.fill_events()]
                    self.assertEqual(len(quantities),len(expected))
                    for actual,reference in zip(quantities,expected):
                        self.assertAlmostEqual(actual,reference,places=6)

    def test_renamed_intent_keeps_partial_clear_and_tracker_snapshots(self):
        from dataclasses import replace
        strategy = momentum_strategy()
        renamed = replace(strategy, name='renamed_intent_plugin')
        prices = torch.tensor([[[100.,101.,99.,100.],[102.,103.,101.,102.],
            [102.,103.,101.,102.],[98.,103.,97.,98.],[98.,99.,97.,98.],
            [102.,103.,97.,102.],[102.,103.,101.,102.]]],device='cuda',dtype=torch.float64)
        analysis = torch.arange(7,device='cuda',dtype=torch.float64).view(1,7,1)*60
        liquidity = torch.tensor([[[.3,.2,0.]]*7],device='cuda',dtype=torch.float64)
        simulator = GPUSimulator()
        for order_type in ('MARKET','LIMIT','ADAPTIVE'):
            for partial in (False, True):
                options = dict(strategy=strategy,engine_precision=64,record_events=True,
                    partial_limit_fills=partial,liquidity=liquidity if partial else None)
                configs = [SymbolConfig(order_type=order_type,quantity_precision=2)]
                with self.subTest(order_type=order_type,partial=partial):
                    expected = simulator.evaluate(prices,analysis,[[.01,.3]],configs,**options)
                    options['strategy'] = renamed
                    actual = simulator.evaluate(prices,analysis,[[.01,.3]],configs,**options)
                    self.assertGreater(expected.field('trade_count')[0].item(), 0)
                    for field in ('stats','positions','events','account_history'):
                        torch.testing.assert_close(getattr(actual,field),getattr(expected,field),
                            rtol=0,atol=0,equal_nan=True)
                    active=(expected.events[...,0]!=0).any(-1)
                    self.assertTrue(torch.equal(active,(actual.events[...,0]!=0).any(-1)))
                    for field in ('event_states','event_tracker'):
                        torch.testing.assert_close(getattr(actual,field)[active],getattr(expected,field)[active],
                            rtol=0,atol=0,equal_nan=True)
                    with self.assertRaisesRegex(ValueError,'positive'):
                        simulator.evaluate(prices,analysis,[[.01,0]],configs,**options)

    def test_partial_limit_target_keeps_legacy_one_bar_order_lifetime(self):
        prices = torch.tensor([[[100.,101.,99.,100.]]*4],device='cuda',dtype=torch.float64)
        analysis = torch.tensor([[[1.,.5],[1.,.5],[1.,0.],[1.,0.]]],device='cuda',dtype=torch.float64)
        volumes = torch.tensor([[[.3,.2,0.]]*4],device='cuda',dtype=torch.float64)
        for bits in (32,64):
            result = GPUSimulator().evaluate(prices,analysis,[[1.]],
                [SymbolConfig(order_type='LIMIT',quantity_precision=2)],engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,
                record_events=True,partial_limit_fills=True,liquidity=volumes)
            events = result.fill_events()
            self.assertEqual([event['side'] for event in events],['BUY','BUY','SELL'])
            for event,expected in zip(events,(.1,.1,.2)):
                self.assertAlmostEqual(event['quantity'],expected,places=6)

    def _assert_streaming_splits(self, prices, analysis, candidates, configs, strategy, bits,
                                 _expect_liquidation=False, **kwargs):
        """Compare every boundary and repeated two-bar windows with one launch."""
        simulator=GPUSimulator()
        bars=prices.shape[1]
        def evaluate(begin,end,continuation=None,nonfinal=False):
            arguments=dict(kwargs)
            if 'timestamps' in arguments:
                arguments['timestamps']=arguments['timestamps'][begin:end]
            if 'depth' in arguments:
                arguments['depth']=arguments['depth'][:,begin:end]
            if 'liquidity' in arguments:
                arguments['liquidity']=arguments['liquidity'][:,begin:end]
            return simulator.evaluate(prices[:,begin:end],analysis[:,begin:end],candidates,configs,
                strategy=strategy,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,record_events=True,continuation=continuation,
                return_continuation=nonfinal,**arguments)
        full=evaluate(0,bars)
        if _expect_liquidation:
            self.assertGreater(full.field('liquidation_count').item(),0)
        for endpoints in [*( (split,bars) for split in range(2,bars)),tuple(range(2,bars+1))]:
            with self.subTest(bits=bits,symbols=len(configs),strategy=strategy.name,endpoints=endpoints):
                continuation=None;begin=0;event_rows=[];accounts=[];states=[];trackers=[]
                for part,end in enumerate(endpoints):
                    result=evaluate(begin,end,continuation,end!=bars)
                    # fill_events checks each segment against its incremental count.
                    result.fill_events()
                    events=result.events.clone()
                    active=events[...,0]!=0
                    events[...,1][active]+=begin
                    skip=0 if part==0 else 1
                    event_rows.append(events[skip:]);accounts.append(result.account_history[skip:])
                    states.append(result.event_states[skip:]);trackers.append(result.event_tracker[skip:])
                    continuation=result.continuation
                    if end!=bars:
                        self.assertEqual(continuation.bar_offset,end-1)
                    begin=end-1
                torch.testing.assert_close(result.stats,full.stats,rtol=0,atol=0,equal_nan=True)
                self.assertIsNone(result.continuation)
                torch.testing.assert_close(result.positions,full.positions,rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(torch.cat(event_rows),full.events,rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(torch.cat(accounts),full.account_history,rtol=0,atol=0,equal_nan=True)
                active=(full.events[...,0]!=0).any(-1)
                torch.testing.assert_close(torch.cat(states)[active],full.event_states[active],rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(torch.cat(trackers)[active],full.event_tracker[active],rtol=0,atol=0,equal_nan=True)

    def test_streaming_target_momentum_all_precisions_and_symbol_paths(self):
        closes=(100.,104.,101.,95.,103.,98.,105.,94.,102.)
        for symbols in (1,3,5):
            prices=torch.tensor([[[v,v+2,v-2,v] for v in closes] for _ in range(symbols)],
                                device='cuda',dtype=torch.float64)
            configs=[SymbolConfig(allocation_ratio=1/symbols,isolated=s%2==0,
                leverage=3,fsl_immediate=.04,fsl_close=.02,post_stop_loss_reentry=False)
                for s in range(symbols)]
            target=torch.tensor([[[1 if t<4 else -1,(.4,.8,.2,0.,.7,.3,.9,.1,.5)[t]]
                                  for t in range(9)] for _ in range(symbols)],device='cuda',dtype=torch.float64)
            times=torch.arange(9,device='cuda',dtype=torch.float64).view(1,9,1).expand(symbols,-1,-1)
            for bits in (16,32,64):
                self._assert_streaming_splits(prices,target,[[1.]],configs,target_strategy(),bits)
                self._assert_streaming_splits(prices,times,[[.015,.15]],configs,momentum_strategy(),bits)

    def test_streaming_persistent_order_wait_cancel_expiry_and_partial_exit(self):
        from research.core.simulation.gpu.strategies import order_batch_strategy
        prices=torch.tensor([[[100.,101.,99.,100.],[100.,101.,99.,100.],
            [100.,101.,99.,100.],[100.,101.,97.,100.],[100.,101.,99.,100.],
            [100.,101.,99.,100.],[100.,101.,99.,100.],[100.,101.,99.,100.],
            [100.,101.,99.,100.]]],device='cuda',dtype=torch.float64)
        analysis=torch.zeros((1,9,32),device='cuda',dtype=torch.float64)
        batches={0:[[1,1,.2,1,95,0,0,0]],
                 1:[[4,1,0,0,0,0,0,0],[1,1,.29,1,98,0,0,0]],
                 3:[[3,-1,.5,0,0,2,0,1]],4:[[1,1,.9,0,0,0,1,0]],
                 5:[[2,-1,0,0,0,0,0,1]]}
        for t,handlers in batches.items():
            for k,handler in enumerate(handlers):
                analysis[0,t,k*8:(k+1)*8]=torch.tensor(handler,device='cuda',dtype=torch.float64)
        timestamps=torch.arange(9,device='cuda',dtype=torch.int64)*60+1767225600
        for bits in (32,64):
            self._assert_streaming_splits(prices,analysis,[[1.]],[SymbolConfig(quantity_precision=2)],
                order_batch_strategy(),bits,timestamps=timestamps,initial_balance=100000)

    @staticmethod
    def _ivp_legacy_reference(market, parameters, *, previous=None, division=0., state=None, tail=None,
            digits=2, precision=64):
        """Independent pre-grouping kernels preserve the original per-bar path."""
        from research.core.simulation.gpu.ivp import _source
        from research.core.simulation.gpu.precision import effective_analysis_precision
        dtype=torch.float64 if effective_analysis_precision(precision)==64 else torch.float32
        source=_source(precision)
        kernels={name:compile_kernel(source,name,device=market.device) for name in
            ('ivp_stream_metadata','update_ivp_profile','ivp_filter','ivp_boundaries')}
        samples=parameters['nSamples']
        metadata=torch.empty((len(market),3),device=market.device,dtype=torch.float64)
        state=(torch.tensor([float('nan')]*3+[0.],device=market.device,dtype=torch.float64)
            if state is None else state.clone())
        history=market if tail is None else torch.cat((tail,market))
        retained=0 if tail is None else len(tail)
        kernels['ivp_stream_metadata'](1,1,(market.contiguous(),metadata,state,
            *(ctypes.c_int(v) for v in (len(market),market.shape[1],samples,digits)),ctypes.c_double(parameters['gammaFactor'])))
        output=torch.full((10,len(market)),float('nan'),device=market.device,dtype=torch.float64)
        empty=torch.empty(0,device=market.device,dtype=dtype)
        for index,(height,count,opened) in enumerate(metadata.cpu().tolist()):
            bins=int(count)
            if bins<0:
                raise ValueError('math domain error')
            if not bins:
                previous=None
                continue
            row=retained+index
            if previous is None and bool(torch.isnan(history[row-samples+1:row+1][:,[7,4,3]]).any()):
                continue
            mode=0 if previous is None else 1 if previous.numel()==bins and division==height else 2
            current=torch.empty(bins,device=market.device,dtype=dtype)
            kernels['update_ivp_profile']((bins+127)//128,128,(history,empty if previous is None else previous,current,
                *(ctypes.c_int(v) for v in (row,market.shape[1],samples,bins,0 if previous is None else previous.numel())),
                ctypes.c_double(height),ctypes.c_double(division),ctypes.c_int(digits),ctypes.c_int(mode),ctypes.c_double(1-1/samples)))
            if math.isnan(opened) and bool(current.sum()!=0):
                raise TypeError('IVP opening price is missing')
            smooth=torch.empty_like(current)
            candidates=torch.empty(bins,device=market.device,dtype=torch.int32)
            selected=torch.empty(bins,device=market.device,dtype=torch.uint8)
            kernels['ivp_filter']((bins+127)//128,128,(current,smooth,ctypes.c_int(bins),ctypes.c_double(parameters['deltaFactor'])))
            kernels['ivp_boundaries'](1,1,(smooth,candidates,selected,output,
                *(ctypes.c_int(v) for v in (len(market),index,bins)),ctypes.c_double(height),ctypes.c_double(opened),
                ctypes.c_int(digits),ctypes.c_double(parameters['prominence']),ctypes.c_int(parameters['distance']),ctypes.c_double(parameters['height'])))
            previous,division=current,height
        return {f'NB{i}':output[i] for i in range(10)},previous,division,state

    def test_grouped_ivp_matches_legacy_chunks_profiles_and_independent_previews(self):
        from unittest.mock import patch
        from research.core.simulation.gpu.ivp import StreamingIVP
        from research.core.simulation.gpu import streaming_ivp
        parameters=dict(nSamples=3,gammaFactor=.1,deltaFactor=1.,prominence=.1,distance=2,height=.1)
        market=torch.zeros((129,11),device='cuda',dtype=torch.float64)
        for index in range(len(market)):
            price=(100.,105.,90.,140.,95.)[index%5]
            market[index,2:6]=torch.tensor([price,price+3,price-3,price],device='cuda',dtype=torch.float64)
            market[index,7]=index+1
        market[0,7]=float('nan')
        market[9,4]=float('nan')
        markets=[market,market.clone()]
        markets[1][:,7]*=3
        engines=[StreamingIVP(parameters,{'price':2},precision=64,device='cuda',max_bytes=1<<20) for _ in markets]
        begin=0
        for end in (1,3,8,10,127,128,129):
            requests=[(engine,{'kline':rows[begin:end]},True) for engine,rows in zip(engines,markets)]
            before=[engine.metadata_state.clone() for engine in engines]
            previews=streaming_ivp.advance_ivp_many(requests,preview=True)
            for engine,rows,actual,old in zip(engines,markets,previews,before):
                torch.testing.assert_close(engine.metadata_state,old,rtol=0,atol=0,equal_nan=True)
                for offset,row in enumerate(rows[begin:end]):
                    expected=self._ivp_legacy_reference(row[None],parameters,previous=engine.previous_profile,
                        division=engine._division,state=engine.metadata_state,tail=engine.tail)[0]
                    for field in actual:
                        torch.testing.assert_close(actual[field][offset],expected[field][-1],rtol=0,atol=0,equal_nan=True)
            result=streaming_ivp.advance_ivp_many(requests)
            for engine,rows,actual in zip(engines,markets,result):
                expected,profile,division,state=self._ivp_legacy_reference(rows[:end],parameters)
                for field in actual:
                    torch.testing.assert_close(actual[field],expected[field][begin:end],rtol=0,atol=0,equal_nan=True)
                self.assertEqual(engine.processed,end)
                self.assertEqual(engine._division,division)
                if profile is None:
                    self.assertIsNone(engine.previous_profile)
                else:
                    torch.testing.assert_close(engine.previous_profile,profile,rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(engine.metadata_state,state,rtol=0,atol=0,equal_nan=True)
            begin=end
        # Prove a single producer launch receives multiple independent jobs.
        observed=[]
        original=streaming_ivp.compile_kernel
        def observe(source,name,**kwargs):
            kernel=original(source,name,**kwargs)
            def launch(grid,block,args):
                if name=='ivp_group_prepare':
                    observed.append((grid,args[-3].value))
                return kernel(grid,block,args)
            return launch
        fresh=[StreamingIVP(parameters,{'price':2},precision=64,device='cuda',max_bytes=1<<20) for _ in markets]
        with patch.object(streaming_ivp,'compile_kernel',side_effect=observe):
            streaming_ivp.advance_ivp_many([(engine,{'kline':rows}) for engine,rows in zip(fresh,markets)])
        self.assertTrue(any(grid==2 and jobs==2 for grid,jobs in observed))
        self.assertLess(len(observed),len(market))

    def test_grouped_ivp_large_distributions_and_ties_match_independent_legacy(self):
        from research.core.simulation.gpu.ivp import StreamingIVP
        from research.core.simulation.gpu.streaming_ivp import advance_ivp_many
        parameters=dict(nSamples=3,gammaFactor=.01,deltaFactor=.1,prominence=.01,distance=4,height=0.)
        markets=[]
        for highest in (190.,210.,390.,410.):
            rows=torch.zeros((9,11),device='cuda',dtype=torch.float64)
            rows[:,2:6]=torch.tensor([100.,highest,99.,100.],device='cuda',dtype=torch.float64)
            rows[:,7]=torch.arange(1,10,device='cuda',dtype=torch.float64)
            rows[5:,5]=110.  # Redistribute on the changed grid, preserving source order.
            markets.append(rows)
        engines=[StreamingIVP(parameters,{'price':2},precision=64,device='cuda',max_bytes=8<<20) for _ in markets]
        result=advance_ivp_many([(engine,{'kline':rows}) for engine,rows in zip(engines,markets)])
        bins=[]
        for engine,rows,actual in zip(engines,markets,result):
            expected,profile,_,_=self._ivp_legacy_reference(rows,parameters)
            bins.append(profile.numel())
            torch.testing.assert_close(engine.previous_profile,profile,rtol=0,atol=0,equal_nan=True)
            for field in actual:
                torch.testing.assert_close(actual[field],expected[field],rtol=0,atol=0,equal_nan=True)
        self.assertLessEqual(bins[0],2048)
        self.assertGreater(bins[1],2048)
        self.assertLessEqual(bins[2],4096)
        self.assertGreater(bins[3],4096)
        # Equal plateaus and equidistant conflicting peaks use canonical ties.
        engine=StreamingIVP(parameters,{'price':2},precision=64,device='cuda',max_bytes=8<<20)
        rows=markets[0][:1].clone();rows[:,7]=0
        profile=torch.zeros(2000,device='cuda',dtype=torch.float64)
        for location in (980,983,990,994,1000,1003,1010,1013):
            profile[location:location+2]=1.
        engine.previous_profile=profile.clone();engine._division=.1;engine.processed=3
        engine.metadata_state=torch.tensor([190.,100.,100.,3.],device='cuda',dtype=torch.float64)
        expected=self._ivp_legacy_reference(rows,parameters,previous=profile,division=.1,state=engine.metadata_state)[0]
        actual=advance_ivp_many([(engine,{'kline':rows},False)])[0]
        for field in actual:
            torch.testing.assert_close(actual[field],expected[field],rtol=0,atol=0,equal_nan=True)

    def test_grouped_ivp_minimum_memory_and_atomic_opening_error(self):
        from research.core.simulation.gpu.ivp import StreamingIVP
        from research.core.simulation.gpu.streaming_ivp import advance_ivp_many
        parameters=dict(nSamples=3,gammaFactor=.1,deltaFactor=1.,prominence=.1,distance=2,height=.1)
        market=torch.zeros((7,11),device='cuda',dtype=torch.float64)
        market[:,2:6]=torch.tensor([100.,101.,99.,100.],device='cuda',dtype=torch.float64)
        market[:,7]=1
        limited=StreamingIVP(parameters,{'price':2},precision=64,device='cuda',max_bytes=14000)
        result=advance_ivp_many([(limited,{'kline':market})])[0]
        expected=self._ivp_legacy_reference(market,parameters)[0]
        for field in result:
            torch.testing.assert_close(result[field],expected[field],rtol=0,atol=0,equal_nan=True)
        valid=StreamingIVP(parameters,{'price':2},precision=64,device='cuda',max_bytes=1<<20)
        broken=StreamingIVP(parameters,{'price':2},precision=64,device='cuda',max_bytes=1<<20)
        absent=market.clone();absent[:,2]=float('nan')
        with self.assertRaisesRegex(TypeError,'opening price is missing'):
            advance_ivp_many([(valid,{'kline':market}),(broken,{'kline':absent})])
        for engine in (valid,broken):
            self.assertEqual(engine.processed,0)
            self.assertIsNone(engine.previous_profile)

    def test_account_history_split_matches_original_timing_all_precisions(self):
        from research.core.simulation.gpu import engine
        closes=(100.,103.,90.,110.,70.,95.,105.,85.,100.)
        for symbols in (1,3,5):
            prices=torch.tensor([[[v,v+2,v-2,v] for v in closes]]*symbols,
                                device='cuda',dtype=torch.float64)
            configs=[SymbolConfig(allocation_ratio=1/symbols,isolated=s%2==0,leverage=10,
                fsl_immediate=.05,fsl_close=.03) for s in range(symbols)]
            target=torch.tensor([[[1 if t<4 else -1,(.4,.8,.2,0.,.7,.3,.9,.1,.5)[t]]
                for t in range(9)]]*symbols,device='cuda',dtype=torch.float64)
            times=torch.arange(9,device='cuda',dtype=torch.float64).view(1,9,1).expand(symbols,-1,-1)
            cases=[(target_strategy(),target,[[1.]]),(momentum_strategy(),times,[[.015,.15]])]
            directory=_PROJECT/'sys/data/common/trading_strategies/tef/functions'
            if (directory/'teff_PATHFINDER.py').is_file() and (directory/'pathfinder_gpu.cuh').is_file():
                model=_load(directory/'teff_PATHFINDER.py','_gpu_account_pathfinder_reference')
                parameters=[entry['defaultValue'] for entry in model.DESCRIPTOR]
                features=torch.tensor([[[1,1,v,.8 if t<4 else -.8,(-.9,-.6,.3,.8,.1)[t%5]]
                    for t,v in enumerate(closes)]]*symbols,device='cuda',dtype=torch.float64)
                cases.append((pathfinder_strategy(_PROJECT),features,[[parameters for _ in range(symbols)]]))
            for bits in (16,32,64):
                for strategy,analysis,parameters in cases:
                    def evaluate(**options):
                        return engine.GPUSimulator().evaluate(prices,analysis,parameters,configs,
                            strategy=strategy,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,record_events=True,**options)
                    expected=evaluate(_account_snapshot_max_bytes=0)
                    actual=evaluate()
                    if strategy.name!='PATHFINDER':
                        self.assertGreater(actual.field('trade_count').item(),0)
                    for field in ('stats','positions','events','account_history'):
                        torch.testing.assert_close(getattr(actual,field),getattr(expected,field),
                                                   rtol=0,atol=0,equal_nan=True)

    def test_mixed_partial_orders_and_liquidation_snapshot_matches_serial_across_resume(self):
        """Exercise real account recorders through their existing memory budget API."""
        from research.core.simulation.gpu.strategies import order_batch_strategy
        bars,symbols=8,5
        values=(100.,100.,100.,2.,100.,100.,100.,100.)
        prices=torch.tensor([[[v,v+1,v-1,v] for v in values]]*symbols,device='cuda',dtype=torch.float64)
        analysis=torch.zeros((symbols,bars,32),device='cuda',dtype=torch.float64)
        handlers={0:((1,1,1.,0,0,0,0,0),),1:((1,1,.5,1,100.,0,0,0),),
                  3:((1,1,1.,0,0,0,0,0),),4:((3,-1,.5,1,100.,2,0,1),),
                  5:((4,-1,0.,0,0,0,0,0),(2,-1,0.,0,0,0,0,1))}
        for stamp,orders in handlers.items():
            for slot,order in enumerate(orders):
                analysis[:,stamp,slot*8:(slot+1)*8]=torch.tensor(order,device='cuda',dtype=torch.float64)
        depth=torch.full((symbols,bars,13),1000.,device='cuda',dtype=torch.float64)
        depth[:,:,12]=0
        liquidity=torch.tensor([[[.3,.2,0.]]*bars]*symbols,device='cuda',dtype=torch.float64)
        times=torch.arange(bars,device='cuda',dtype=torch.int64)*60+1767225600
        configs=[SymbolConfig(leverage=10,isolated=s%2==0,allocation_ratio=1/symbols,
            quantity_precision=2,maintenance_tiers=((0.,1000.,.005,0.),(1000.,1e30,.01,5.))) for s in range(symbols)]
        for bits in (32,64):
            options=dict(strategy=order_batch_strategy(),engine_precision=bits,analysis_precision=bits,
                strategy_parameter_precision=bits,operation='simulation',record_events=True,
                initial_balance=1000.,consider_slippage=True,partial_limit_fills=True)
            with self.assertRaisesRegex(MemoryError,'account snapshots'):
                GPUSimulator().evaluate(prices,analysis,[[1.]],configs,depth=depth,
                    liquidity=liquidity,timestamps=times,_account_snapshot_max_bytes=0,**options)
            full=GPUSimulator().evaluate(prices,analysis,[[1.]],configs,depth=depth,
                liquidity=liquidity,timestamps=times,**options)
            self.assertGreater(float(full.field('liquidation_count')[0]),0)
            begin=0;continuation=None;observed=[]
            for end in (4,bars):
                result=GPUSimulator().evaluate(prices[:,begin:end],analysis[:,begin:end],[[1.]],configs,
                    depth=depth[:,begin:end],liquidity=liquidity[:,begin:end],timestamps=times[begin:end],
                    continuation=continuation,return_continuation=end!=bars,**options)
                result.fill_events()
                start=0 if begin==0 else 1
                observed.append({field:getattr(result,field)[start:].clone() for field in
                    ('events','account_history','event_states','event_tracker')})
                # Event column 1 uses the current chunk's bar index (kernel t+1).
                events=observed[-1]['events']
                events[...,1].add_((events[...,0]!=0)*begin)
                continuation=result.continuation;begin=end-1
            for field in ('stats','positions'):
                torch.testing.assert_close(getattr(result,field),getattr(full,field),rtol=0,atol=0,equal_nan=True)
            for field in ('events','account_history'):
                torch.testing.assert_close(torch.cat([chunk[field] for chunk in observed]),getattr(full,field),
                    rtol=0,atol=0,equal_nan=True)
            active=(full.events[...,0]!=0).any(-1)
            for field in ('event_states','event_tracker'):
                torch.testing.assert_close(torch.cat([chunk[field] for chunk in observed])[active],getattr(full,field)[active],
                    rtol=0,atol=0,equal_nan=True)

    def test_recorded_order_decimal_operands_match_unoptimized_kernel(self):
        from unittest.mock import patch
        from research.core.simulation.gpu import engine
        from research.core.simulation.gpu.strategies import order_batch_strategy
        prices=torch.tensor([[[100+t,102+t,98+t,100+t] for t in range(9)]]*2,
                            device='cuda',dtype=torch.float64)
        analysis=torch.zeros((2,9,32),device='cuda',dtype=torch.float64)
        handlers=((1,1,.2,0,0,0,0,0),(3,-1,.25,0,0,2,0,1),
                  (1,1,25,0,0,1,0,0),(3,-1,.1,0,0,3,0,1),
                  (1,1,.7,0,0,3,0,0),(3,-1,.1,0,0,0,0,1),
                  (2,-1,0,0,0,0,0,1))
        for t,handler in enumerate(handlers):
            analysis[:,t,:8]=torch.tensor(handler,device='cuda',dtype=torch.float64)
        timestamps=torch.arange(9,device='cuda',dtype=torch.int64)*60+1767225600
        configurations=[SymbolConfig(allocation_ratio=.5,isolated=True,leverage=3),
                        SymbolConfig(allocation_ratio=.5,isolated=False,leverage=3)]
        original_compile=engine.compile_kernel
        def unoptimized(source,name,**kwargs):
            return original_compile(source.replace('#if THETA_SIMULATION_LEDGER\n    // Construct only pure decimal',
                                                   '#if 0\n    // Construct only pure decimal'),name,**kwargs)
        for bits in (32,64):
            def evaluate():
                return engine.GPUSimulator().evaluate(prices,analysis,[[1.]],configurations,
                    strategy=order_batch_strategy(),engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,record_events=True,
                    timestamps=timestamps,initial_balance=100000)
            with patch.object(engine,'compile_kernel',side_effect=unoptimized):
                expected=evaluate()
            actual=evaluate()
            self.assertGreater(actual.field('trade_count').item(),0)
            for field in ('stats','positions','events','account_history'):
                torch.testing.assert_close(getattr(actual,field),getattr(expected,field),
                                           rtol=0,atol=0,equal_nan=True)
            active=(actual.events[...,0]!=0).any(-1)
            for field in ('event_states','event_tracker'):
                torch.testing.assert_close(getattr(actual,field)[active],getattr(expected,field)[active],
                                           rtol=0,atol=0,equal_nan=True)

    def test_streaming_liquidation_and_depth_boundary(self):
        prices=torch.tensor([[[100.,100.,100.,100.],[100.,100.,100.,100.],
                              [100.,101.,40.,50.],[50.,55.,45.,50.],
                              [50.,100.,45.,95.]]],device='cuda',dtype=torch.float64)
        analysis=torch.tensor([[[1.,.9]]*5],device='cuda',dtype=torch.float64)
        depth=torch.full((1,5,13),1000000.,device='cuda',dtype=torch.float64)
        depth[...,12]=0
        configs=[SymbolConfig(leverage=20)]
        for bits in (16,32,64):
            self._assert_streaming_splits(prices,analysis,[[1.]],configs,target_strategy(),bits,
                                         consider_slippage=True,depth=depth,_expect_liquidation=True)

    def test_streaming_rejects_changed_overlap_parameters_and_operation(self):
        simulator=GPUSimulator()
        prices=torch.full((1,4,4),100.,device='cuda',dtype=torch.float64)
        analysis=torch.tensor([[[1.,.5]]*4],device='cuda',dtype=torch.float64)
        config=[SymbolConfig()]
        first=simulator.evaluate(prices[:,:3],analysis[:,:3],[[1.]],config,precision=64,
                                 record_events=True,return_continuation=True)
        def resume(p=prices[:,2:],a=analysis[:,2:],candidates=((1.,),),**kwargs):
            return simulator.evaluate(p,a,candidates,config,precision=64,record_events=True,
                                      continuation=first.continuation,**kwargs)
        with self.assertRaisesRegex(ValueError,'overlap'):
            resume(p=prices[:,2:]+1)
        with self.assertRaisesRegex(ValueError,'overlap'):
            resume(a=analysis[:,2:]+1)
        with self.assertRaisesRegex(ValueError,'parameters changed'):
            resume(candidates=((.5,),))
        with self.assertRaisesRegex(ValueError,'^Continuation requires recorded simulation or unrecorded optimization$'):
            resume(operation='optimization')

    def test_streaming_local_pathfinder_all_precisions(self):
        directory=_PROJECT/'sys/data/common/trading_strategies/tef/functions'
        if not (directory/'teff_PATHFINDER.py').is_file() or not (directory/'pathfinder_gpu.cuh').is_file():
            self.skipTest('Local private PATHFINDER is not installed')
        model=_load(directory/'teff_PATHFINDER.py','_gpu_streaming_pathfinder_reference')
        params=[entry['defaultValue'] for entry in model.DESCRIPTOR]
        strategy=pathfinder_strategy(_PROJECT)
        for symbols in (1,3):
            analysis=torch.tensor([[[1,1,100+t*.1, .8 if t<4 else -.8,
                                    (-.9,-.6,.3,.8,.1)[t%5]] for t in range(9)]
                                   for _ in range(symbols)],device='cuda',dtype=torch.float64)
            prices=analysis[:,:,2:3].expand(-1,-1,4).contiguous()
            configs=[SymbolConfig(allocation_ratio=1/symbols) for _ in range(symbols)]
            for bits in (16,32,64):
                self._assert_streaming_splits(prices,analysis,[[params for _ in range(symbols)]],
                                              configs,strategy,bits)

    def test_report_parity_without_cpu_replay(self):
        """Observe real execution. Only the incoming data and outgoing file IO are in memory."""
        import copy
        import sys
        import types
        import numpy as np
        from unittest import mock
        import test_simulation_paths as fixture
        from research.core.simulation import simulation as module
        from common.market_data import aggregators
        from common.trade_strat import strategy

        forbidden = {getattr(module.Simulation, '_Simulation__' + method).__code__
                     for method in ('generateAnalysis', 'handleAnalysisResults', 'processTradeHandlers',
                                    'processTrade', 'processTrades', 'updateAccount', 'liquidatePosition',
                                    'updatePeriodicReport', 'generateSimulationSummary',
                                    'updateWalletBalanceTrendAnalysis')}
        forbidden.add(strategy.evaluateTradingDecision.__code__)
        forbidden.update(getattr(aggregators, 'aggregator_' + name).__code__
                         for name in ('kline', 'depth', 'aggTrade', 'metric'))
        cases = ('empty', 'stop', 'liquidation', 'export', 'higher_export', 'partial_market',
                 'partial_limit', 'partial_adaptive', 'partial_stop', 'partial_liquidation')
        for case in cases:
            with self.subTest(case = case):
                ticks = 67
                params = fixture._configuration(ticks = ticks, stop = .002 if case in ('stop','partial_stop') else None,
                                                export = case.endswith('export'),
                                                orderType = 'LIMIT' if case in ('partial_limit','partial_stop','partial_liquidation') else 'MARKET')
                data = fixture._rows(ticks)
                if case.startswith('partial_'):
                    params['partialLimitFills'] = True
                if case == 'partial_market':
                    data['kline'] = [tuple(None if column in (7, 9) else value for column,value in enumerate(row))
                                     for row in data['kline']]
                elif case.startswith('partial_'):
                    data['kline'] = [row[:7] + (.3,row[8],.2) + row[10:] for row in data['kline']]
                if case in ('stop', 'liquidation', 'partial_stop', 'partial_liquidation'):
                    kline = list(data['kline'][6])
                    kline[4] = 1. if case.endswith('liquidation') else 99.
                    data['kline'][6] = tuple(kline)
                if case == 'higher_export':
                    configs = params['currencyAnalysisConfigurations']['SMA20']
                    configs[2] = dict(configs[0], SWING_Master = False)
                for tc in params['tradeConfigurations'].values():
                    tc.update(strategyType = 'example_momentum',
                              strategyParams = {'threshold': .5 if case == 'empty' else .0001,
                                                'quantity': .3 if case.startswith('partial_') and case != 'partial_market' else .001})
                    if case == 'partial_adaptive':
                        tc.update(orderType='ADAPTIVE',orderOffset=.0005)
                outputs, exports = [], []
                for device in ('CPU', 'GPU'):
                    ipc = fixture._MemoryIPC(data)
                    sim = module.Simulation(path_project = str(_PROJECT), simulatorIndex = 0,
                        creationTime = fixture._BEGIN, ipcA = ipc, device = device, **copy.deepcopy(params))
                    calls = set()
                    def observe(frame, event, arg):
                        if event == 'call' and frame.f_code in forbidden:
                            calls.add(frame.f_code.co_name)
                    storage = types.SimpleNamespace(path = types.SimpleNamespace(join = os.path.join,
                                                    exists = lambda path: False), makedirs = mock.Mock())
                    arrays = types.SimpleNamespace(array = np.array, float64 = np.float64,
                                                   save = lambda file, arr: exports.append(arr))
                    previous = sys.getprofile()
                    with mock.patch.dict(module.__dict__, os = storage, numpy = arrays, open = mock.mock_open()):
                        try:
                            sys.setprofile(observe)
                            sim.start()
                            ipc.respond()
                            fixture._complete(sim, ipc)
                        except AssertionError:
                            raise AssertionError((case, device, sim._Simulation__errorMsg)) from None
                        finally:
                            sys.setprofile(previous)
                    if device == 'GPU':
                        self.assertFalse(calls)
                    else:
                        self.assertIn('__updateAccount', calls)
                    saved = [p for _, name, p in ipc.requests if name == 'saveSimulationData']
                    self.assertEqual(len(saved), 1)
                    if case.startswith('partial_'):
                        self.assertIs(saved[0]['partialLimitFills'], True)
                        self.assertTrue(saved[0]['tradeLogs'])
                    else:
                        self.assertNotIn('partialLimitFills', saved[0])
                    outputs.append(saved[0])
                if case == 'empty':
                    self.assertEqual(outputs[0]['tradeLogs'], [])
                if case in ('liquidation', 'stop', 'partial_stop', 'partial_liquidation'):
                    self.assertIn('LIQUIDATION' if case.endswith('liquidation') else 'FSLIMMED',
                                  [log['logicSource'] for log in outputs[0]['tradeLogs']])
                for field in ('tradeLogs', 'periodicReports', 'simulationSummary'):
                    self.assertEqual(outputs[0][field], outputs[1][field], (case, field))
                if case.endswith('export'):
                    self.assertEqual(exports, [])

    def test_fill_event_trace_matches_actual_quantities(self):
        prices = torch.tensor([[[100.,101.,99.,100.], [102.,103.,101.,102.],
                                [99.,100.,98.,99.], [101.,102.,100.,101.]]],
                              device='cuda', dtype=torch.float64)
        analysis = torch.arange(4, device='cuda', dtype=torch.float64).reshape(1,4,1)
        result = GPUSimulator().evaluate(prices, analysis, [[.001,.1]], [SymbolConfig()],
            strategy=momentum_strategy(), precision=64, record_events=True)
        events = result.fill_events()
        self.assertTrue(events)
        self.assertEqual(len(events), int(result.field('trade_count').item()))
        quantity = sum((1 if event['side']=='BUY' else -1)*event['quantity'] for event in events)
        self.assertEqual(quantity, result.positions[0,0,0].item())
        self.assertTrue(all(event['quantity'] > 0 and event['price'] > 0 for event in events))
        valid = result.events[...,0].bool()
        result.events[...,6][valid] = -1
        with self.assertRaisesRegex(ValueError, 'invalid event'):
            result.fill_events()
        result.events.zero_()
        with self.assertRaisesRegex(ValueError, 'count'):
            result.fill_events()

    def test_ordinary_multisymbol_simulation_matches_cpu_saved_fields(self):
        import copy
        from research.core.simulation.simulation import Simulation
        fixture = _load(Path(__file__).with_name('test_simulation_paths.py'), '_gpu_ordinary_fixture')
        params = fixture._configuration(ticks=40)
        first = params['positions']['BTCUSDT']
        first.update(assumedRatio=.5, weightedAssumedRatio=1)
        params['positions']['ETHUSDT'] = copy.deepcopy(first)
        asset = params['assets']['USDT']
        asset.update(_positionSymbols=['BTCUSDT','ETHUSDT'],
                     _positionSymbols_isolated=['BTCUSDT','ETHUSDT'])
        for config in params['tradeConfigurations'].values():
            config.update(strategyType='example_momentum', strategyParams={'threshold':.0001,'quantity':.001})
        outputs = []
        for device in ('CPU','GPU'):
            ipc = fixture._MemoryIPC(fixture._rows(40))
            sim = Simulation(path_project=str(_PROJECT), simulatorIndex=0, creationTime=fixture._BEGIN,
                             ipcA=ipc, device=device, **copy.deepcopy(params))
            sim.start()
            for _ in range(10000):
                ipc.respond()
                sim.process()
                if sim.getStatus() in ('ERROR','FINISHED'):
                    break
                saves = [request[2] for request in ipc.requests if request[1]=='saveSimulationData']
                if saves:
                    break
            self.assertNotEqual(sim.getStatus(), 'ERROR', sim._Simulation__errorMsg)
            saved = [request[2] for request in ipc.requests if request[1]=='saveSimulationData']
            self.assertEqual(len(saved), 1)
            outputs.append(saved[0])
        self.assertTrue(outputs[0]['tradeLogs'])
        self.assertNotIn('enginePrecision',outputs[0])
        self.assertNotIn('analysisPrecision',outputs[0])
        self.assertEqual(outputs[0]['inferencePrecision'],32)
        self.assertEqual(dict(outputs[0],enginePrecision=64,analysisPrecision=64),outputs[1])
        sim._Simulation__positions_def['BTCUSDT']['assumedRatio'] = .1
        with self.assertRaisesRegex(ValueError, 'assumedRatio'):
            sim._Simulation__buildGPUReplay()

    def test_cross_and_mixed_margin_depth_slippage_match_cpu(self):
        from dataclasses import replace
        from test_gpu_portfolio_parity import create_cpu, advance_cpu, _queue_target
        symbols=('BTCUSDT','ETHUSDT')
        times=[1767225600+t*60 for t in range(10)]
        values=[100.,101.,102.,99.,98.,103.,101.,100.,104.,102.]
        rows=[[[value+20*n,value+20*n+2,value+20*n-2,value+20*n] for value in values] for n in range(2)]
        prices=torch.tensor(rows,device='cuda',dtype=torch.float64)
        signals=[[[1.,(.1,.4,.7,.2,0.)[(t+n)%5]] for t in range(10)] for n in range(2)]
        analysis=torch.tensor(signals,device='cuda',dtype=torch.float64)
        for mixed in (False,True):
            for slipped in (False,True):
                with self.subTest(mixed=mixed,slipped=slipped):
                    configs=[SymbolConfig(leverage=3+n,isolated=bool(mixed and n),allocation_ratio=.5) for n in range(2)]
                    sim=create_cpu(symbols,times,[replace(c,isolated=True) for c in configs])
                    asset=sim._Simulation__assets_def['USDT']
                    asset['_positionSymbols_crossed']=[s for s,c in zip(symbols,configs) if not c.isolated]
                    asset['_positionSymbols_isolated']=[s for s,c in zip(symbols,configs) if c.isolated]
                    for symbol,config in zip(symbols,configs):
                        sim._Simulation__positions_def[symbol]['isolated']=config.isolated
                    sim._Simulation__considerSlippage=slipped
                    depth=torch.zeros((2,10,13),device='cuda',dtype=torch.float64)
                    depth[:,:,:12]=5000
                    for t,ts in enumerate(times):
                        for symbol in symbols:
                            sim._Simulation__data_raw[symbol]['depth'][ts]=(ts,ts+59,*([5000.]*12),True,0)
                        advance_cpu(sim,symbols,ts,[row[t] for row in rows])
                        _queue_target(sim,symbols,ts,analysis[:,t].cpu().numpy(),torch.ones((2,1)).numpy())
                    result=GPUSimulator().evaluate(prices,analysis,[[1.]],[*configs],precision=64,
                        initial_balance=100000,record_events=True,consider_slippage=slipped,depth=depth)
                    self.assertEqual(result.field('wallet_balance').item(),sim._Simulation__assets['USDT']['walletBalance'])
                    self.assertEqual(result.field('trade_count').item(),len(sim._Simulation__tradeLogs))
                    events=result.events[result.events[...,0]!=0].cpu().tolist()
                    for event,log in zip(events,sim._Simulation__tradeLogs):
                        self.assertEqual((event[5],event[6],event[10],event[11],event[12],event[14]),
                            (log['price'],log['quantity'],log['profit'],log['tradingFee'],log['totalQuantity'],log['walletBalance']))
                    for n,symbol in enumerate(symbols):
                        self.assertEqual(result.positions[0,n,0].item(),sim._Simulation__positions[symbol]['quantity'])

    def test_depth_slippage_missing_and_exhausted_bins_match_cpu(self):
        from common.trade_core.slippage import getSlippedPrice
        strategy=CUDAStrategy('slippage_once',r'''
__device__ void strategy_intent(const real* prices,const real* analysis,const real* p,
 real* state,int symbol,int t,int bars,int features,const AccountSnapshot* account,OrderIntent* order) {
 if(t==0) {order->action=1;order->direction=(int)p[1];order->quantity=p[0];}
}
''',2,1,1,contract='intent')
        prices=torch.full((1,2,4),100.,device='cuda',dtype=torch.float64)
        for side in (-1,1):
            for source in (0,1,2):
                with self.subTest(side=side,source=source):
                    bins=[.01]*12
                    depth=torch.tensor([[[*bins,source]]*2],device='cuda',dtype=torch.float64)
                    raw=(0,59,*bins,True,source)
                    expected=getSlippedPrice('BUY' if side>0 else 'SELL',.5,100.,raw,2)
                    result=GPUSimulator().evaluate(prices,torch.zeros((1,2,1),device='cuda'),[[.5,side]],
                        [SymbolConfig(market_fee=0)],strategy=strategy,precision=64,
                        initial_balance=100000,consider_slippage=True,depth=depth,record_events=True)
                    events=result.fill_events()
                    self.assertEqual(len(events),1)
                    self.assertEqual(events[0]['price'],expected)

    def test_persistent_orders_wait_cancel_expire_partial_exit_match_cpu(self):
        from test_gpu_portfolio_parity import create_cpu, advance_cpu
        from research.core.simulation.gpu.strategies import order_batch_strategy
        symbols=('BTCUSDT',)
        times=[1767225600+t*60 for t in range(9)]
        prices=torch.tensor([[[100.,101.,99.,100.],[100.,101.,99.,100.],
            [100.,101.,99.,100.],[100.,101.,97.,100.],[100.,101.,99.,100.],
            [100.,101.,99.,100.],[100.,101.,99.,100.],[100.,101.,99.,100.],
            [100.,101.,99.,100.]]],device='cuda',dtype=torch.float64)
        config=SymbolConfig(leverage=1,quantity_precision=2)
        sim=create_cpu(symbols,times,[config],strategy_type='example_momentum',
                       strategy_params=[{'threshold':.01,'quantity':.1}])
        # First limit waits across a bar, then is canceled and replaced. A later
        # expired handler is ignored; EXIT consumes half, CLEAR closes the rest.
        batches={0:[[1,1,.2,1,95,0,0,0]],
                 1:[[4,1,0,0,0,0,0,0],[1,1,.29,1,98,0,0,0]],
                 3:[[3,-1,.5,0,0,2,0,1]],
                 4:[[1,1,.9,0,0,0,times[5],0]],
                 5:[[2,-1,0,0,0,0,0,1]]}
        features=torch.zeros((1,9,4*8),device='cuda',dtype=torch.float64)
        types={1:'ENTRY',2:'CLEAR',3:'EXIT',4:'CANCEL'}
        sizes={0:'QUANTITY',1:'AMOUNT',2:'POSITION_RATIO',3:'TARGET_EXPOSURE'}
        for t,ts in enumerate(times):
            advance_cpu(sim,symbols,ts,prices[:,t].cpu().tolist())
            for k,record in enumerate(batches.get(t,())):
                feature_record=list(record)
                if feature_record[6]: feature_record[6]-=ts
                features[0,t,k*8:(k+1)*8]=torch.tensor(feature_record,device='cuda',dtype=torch.float64)
                action,direction,size,kind,price,size_type,expiration,reduce_only=record
                sim._Simulation__positions[symbols[0]]['_tradeHandlers'].append(dict(
                    type=types[action],side='BUY' if direction>0 else 'SELL',orderType='LIMIT' if kind==1 else 'MARKET',
                    tefVal=size,sizeType=sizes[size_type],sizeValue=size,price=price or 100.,
                    expiration=expiration or None,reduceOnly=bool(reduce_only),strategyID='example_momentum',
                    tradeConfigurationCode=sim._Simulation__positions_def[symbols[0]]['tradeConfigurationCode'],timestamp=ts))
        for precision in (32,64):
            with self.subTest(precision=precision):
                result=GPUSimulator().evaluate(prices,features,[[1.]],[config],strategy=order_batch_strategy(),
                    timestamps=torch.tensor(times,device='cuda',dtype=torch.int64),precision=precision,
                    initial_balance=100000,record_events=precision==64)
                self.assertEqual(result.field('trade_count').item(),len(sim._Simulation__tradeLogs))
                self.assertEqual(result.positions[0,0,0].item(),sim._Simulation__positions[symbols[0]]['quantity'])
                if precision==64:
                    self.assertEqual(result.field('wallet_balance').item(),sim._Simulation__assets['USDT']['walletBalance'])
                    events=result.events[result.events[...,0]!=0].cpu().tolist()
                    self.assertEqual([row[9] for row in events],[0,1,2])
                    self.assertEqual([row[6] for row in events],[log['quantity'] for log in sim._Simulation__tradeLogs])

    def test_explicit_amount_and_target_decimal_lot_boundaries_match_cpu(self):
        from test_gpu_portfolio_parity import create_cpu, advance_cpu
        from research.core.simulation.gpu.strategies import order_batch_strategy
        symbols=('BTCUSDT',)
        times=[1767225600+t*60 for t in range(5)]
        for mode,price,entry_value,exit_type,exit_value in ((1,.1,.3,2,.5),(3,.095,.0001,3,.00005)):
            config=SymbolConfig(leverage=1,price_precision=3,quantity_precision=1)
            sim=create_cpu(symbols,times,[config],strategy_type='example_momentum',
                strategy_params=[{'threshold':.01,'quantity':.1}],initial_balance=1000)
            prices=torch.tensor([[[price,price+.01,price-.01,price]]*5],device='cuda',dtype=torch.float64)
            batches={0:[1,1,entry_value,0,0,mode,0,0],
                     1:[3,-1,exit_value,0,0,exit_type,0,1],2:[2,-1,0,0,0,0,0,1]}
            features=torch.zeros((1,5,32),device='cuda',dtype=torch.float64)
            for t,ts in enumerate(times):
                advance_cpu(sim,symbols,ts,prices[:,t].cpu().tolist())
                if t not in batches: continue
                record=batches[t]
                features[0,t,:8]=torch.tensor(record,device='cuda',dtype=torch.float64)
                action,direction,size,kind,limit,size_type,expiration,reduce_only=record
                sim._Simulation__positions[symbols[0]]['_tradeHandlers'].append(dict(
                    type={1:'ENTRY',2:'CLEAR',3:'EXIT'}[action],side='BUY' if direction>0 else 'SELL',
                    orderType='MARKET',tefVal=size,sizeType={1:'AMOUNT',2:'POSITION_RATIO',3:'TARGET_EXPOSURE',0:'QUANTITY'}[size_type],
                    sizeValue=size,price=price,expiration=None,reduceOnly=bool(reduce_only),strategyID='example_momentum',
                    tradeConfigurationCode=sim._Simulation__positions_def[symbols[0]]['tradeConfigurationCode'],timestamp=ts))
            cpu_logs=sim._Simulation__tradeLogs
            self.assertEqual(len(cpu_logs),3)
            self.assertEqual(cpu_logs[0]['quantity'],3. if mode==1 else 1.)
            for precision in (32,64):
                with self.subTest(mode=mode,precision=precision):
                    result=GPUSimulator().evaluate(prices,features,[[1.]],[config],strategy=order_batch_strategy(),
                        timestamps=torch.tensor(times,device='cuda',dtype=torch.int64),precision=precision,
                        initial_balance=1000,record_events=precision==64)
                    self.assertEqual(result.field('trade_count').item(),3)
                    self.assertEqual(result.positions[0,0,0].item(),0)
                    if precision==64:
                        self.assertEqual(result.field('wallet_balance').item(),sim._Simulation__assets['USDT']['walletBalance'])
                        events=result.events[result.events[...,0]!=0].cpu().tolist()
                        self.assertEqual([event[6] for event in events],[log['quantity'] for log in cpu_logs])

    def test_fp16_parameters_keep_engine_arithmetic_and_analysis_values(self):
        prices=torch.full((1,2,4),100.,device='cuda',dtype=torch.float32)
        analysis=torch.tensor([[[1.,.3333],[1.,.3333]]],device='cuda')
        config=SymbolConfig(quantity_precision=6)
        native=GPUSimulator().evaluate(prices,analysis,[[.3]],[config],engine_precision=32,
            analysis_precision=32,strategy_parameter_precision=16,operation='optimization')
        weight=torch.tensor(.3,device='cuda',dtype=torch.float16).float().item()
        expected=GPUSimulator().evaluate(prices,analysis,[[weight]],[config],engine_precision=32,
            analysis_precision=32,strategy_parameter_precision=32,operation='optimization')
        self.assertTrue(torch.equal(native.positions,expected.positions))
        self.assertTrue(torch.equal(native.stats,expected.stats))
        self.assertEqual(native.stats.dtype,torch.float64)
        self.assertEqual(native.positions.dtype,torch.float32)
        for options in ({'precision':16},{'engine_precision':16}):
            with self.assertRaisesRegex(ValueError,'precision|Precision'):
                GPUSimulator().evaluate(prices,analysis,[[.3]],[config],operation='optimization',**options)

    def test_low_precision_simulation_events_and_protected_price_quantity(self):
        prices=torch.tensor([[[100000.,100000.,100000.,100000.],
                              [101000.,101000.,101000.,101000.],
                              [101000.,101000.,101000.,101000.]]],device='cuda',dtype=torch.float32)
        analysis=torch.tensor([[[0.],[60.],[120.]]],device='cuda')
        for bits in (16,32):
            with self.subTest(engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits):
                result=GPUSimulator().evaluate(prices,analysis,[[.001,70000.]],[SymbolConfig(leverage=125)],
                    initial_balance=1e9,strategy=momentum_strategy(),engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,
                    operation='simulation',record_events=True)
                events=result.fill_events()
                self.assertEqual(len(events),1)
                self.assertEqual(events[0]['quantity'],70000.)
                self.assertEqual(events[0]['price'],101000.)
                self.assertEqual(result.events.dtype,torch.float64)
                self.assertEqual(result.account_history.dtype,torch.float64)
                self.assertEqual(result.stats.dtype,torch.float64)
                self.assertTrue(bool(torch.isfinite(result.account_history[:,:2]).all().item()))
        small=torch.full((1,2,4),100.,device='cuda')
        with self.assertRaisesRegex(ValueError,'overflows FP16'):
            GPUSimulator().evaluate(small,torch.ones((1,2,2),device='cuda'),[[70000.]],
                [SymbolConfig()],engine_precision=32,analysis_precision=32,strategy_parameter_precision=16,operation='optimization')
        with self.assertRaisesRegex(ValueError,'underflows FP16'):
            GPUSimulator().evaluate(small,torch.ones((1,2,1),device='cuda'),[[1e-12,.1]],
                [SymbolConfig()],strategy=momentum_strategy(),engine_precision=32,analysis_precision=32,strategy_parameter_precision=16,operation='optimization')

    def _assert_candidate_batch_isolation(self, strategy, symbols):
        """Same real evaluator/source for a batch and each independent job."""
        fixture = _load(Path(__file__).with_name('test_simulation_paths.py'), '_gpu_isolation_fixture')
        rows = fixture._rows(24)['kline']
        bars = len(rows)
        prices = torch.tensor([[[value+17*s for value in row[2:6]] for row in rows]
                               for s in range(symbols)], device='cuda', dtype=torch.float64)
        configs = [SymbolConfig(leverage=1+s%3, allocation_ratio=1/symbols,
            max_allocation=1200+100*s, price_precision=2+s%2,
            quantity_precision=3+s%2, quote_precision=8,
            market_fee=.0003+s*.00002, limit_fee=.0001+s*.00001,
            order_type=('MARKET','LIMIT','ADAPTIVE')[s%3], order_offset=.0005*(s+1),
            fsl_immediate=.015+s*.001 if s%2 else None,
            fsl_close=.012+s*.001 if s%2==0 else None,
            post_stop_loss_reentry=bool(s%2)) for s in range(symbols)]
        if strategy.contract == 'intent':
            analysis = torch.tensor([[[t*60] for t in range(bars)] for _ in range(symbols)],
                                    device='cuda', dtype=torch.float64)
        else:
            analysis = torch.tensor([[[1 if (t//5+s)%2==0 else -1,
                (0., .25, .55, .8)[(t+s)%4]] for t in range(bars)] for s in range(symbols)],
                                    device='cuda', dtype=torch.float64)
        if strategy.name == 'example_momentum':
            candidates = [[[.001+.0001*c+.00002*s, .4+.1*c+.03*s]
                           for s in range(symbols)] for c in range(5)]
        elif strategy.name == 'target':
            candidates = [[[.3+.12*c+.01*s] for s in range(symbols)] for c in range(5)]
        else:
            candidates = [[[10+20*c+3*s, .3+.1*c+.01*s]
                           for s in range(symbols)] for c in range(5)]
        engine = GPUSimulator()
        for bits in (32,64):
            with self.subTest(strategy=strategy.name, symbols=symbols, bits=bits,
                              total_state=symbols*(strategy.state_size+(3 if strategy.contract=='intent' else 0))):
                batch = engine.evaluate(prices,analysis,candidates,configs,
                    initial_balance=10000,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,strategy=strategy)
                individual = [engine.evaluate(prices,analysis,[candidate],configs,
                    initial_balance=10000,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,strategy=strategy)
                    for candidate in candidates]
                self.assertTrue(torch.equal(batch.stats,torch.cat([r.stats for r in individual])),
                                'Batch must exactly preserve every candidate statistic')
                self.assertTrue(torch.equal(batch.positions,torch.cat([r.positions for r in individual])),
                                'Batch must exactly preserve every candidate/symbol position field')
                self.assertTrue(torch.isfinite(batch.stats).all().item())
                self.assertGreater(batch.field('trade_count').sum().item(),0)
                if strategy.name.startswith('state_slots_'):
                    self.assertFalse((batch.positions[:,:,6]==7).any().item(),
                                     'Every strategy state slot must retain its own exact recurrence')

    def test_real_strategies_candidate_batch_isolation(self):
        # Exercise both production contracts without changing their strategies.
        self._assert_candidate_batch_isolation(target_strategy(),2)
        self._assert_candidate_batch_isolation(momentum_strategy(),3)

    def test_all_state_slots_candidate_batch_isolation_at_local_array_boundary(self):
        # Include six symbols to protect the existing general/global path.
        # Intent's three engine-owned request slots count toward the boundary.
        for contract in ('target','intent'):
            for symbols, total in ((2,62),(3,63),(4,64),(4,68),(5,60),(5,65),(6,66)):
                state_size=total//symbols-(3 if contract=='intent' else 0)
                common='''
    bool bad=false;
    for(int j=0;j<STATE_SLOTS;j++) {
        real increment=p[0]+(real)(symbol*3+j+1);
        if(state[j]!=(real)t*increment) bad=true;
        state[j]+=increment;
    }
'''.replace('STATE_SLOTS',str(state_size))
                if contract=='target':
                    source='''
__device__ void strategy_step(const real* prices,const real* analysis,const real* p,
 real* state,int symbol,int t,int bars,int features,real* direction,real* target) {
'''+common+'''
    const real* a=analysis+((long long)symbol*bars+t)*features;
    *direction=bad?(real)7:a[0];
    *target=a[1]*p[1];
}'''
                    features=2
                else:
                    source='''
__device__ void strategy_intent(const real* prices,const real* analysis,const real* p,
 real* state,int symbol,int t,int bars,int features,const AccountSnapshot* account,OrderIntent* order) {
'''+common+'''
    order->direction=bad?7:((t/5+symbol)%2==0?1:-1);
    if(t%5==0 && account->quantity!=0) order->action=2;
    else if(t%5==1 && account->quantity==0) {
        order->action=1;order->quantity=p[1];
    }
}'''
                    features=1
                strategy=CUDAStrategy('state_slots_'+contract,source,2,features,state_size,
                                      contract=contract)
                self._assert_candidate_batch_isolation(strategy,symbols)

    def test_compact_and_padded_general_state_match_real_momentum(self):
        # Identical production strategy/contract and data: only unused state
        # capacity changes. Three symbols use 15 versus 66 effective slots.
        fixture = _load(Path(__file__).with_name('test_simulation_paths.py'), '_gpu_padding_fixture')
        rows = fixture._rows(24)['kline'][:24]
        compact = momentum_strategy()
        general = CUDAStrategy(compact.name,compact.source,compact.parameter_count,
            compact.feature_count,19,contract=compact.contract)
        prices = torch.tensor([[[value+17*s for value in row[2:6]] for row in rows]
                               for s in range(3)],device='cuda',dtype=torch.float64)
        analysis = torch.tensor([[[t*60] for t in range(24)] for _ in range(3)],
                                device='cuda',dtype=torch.float64)
        candidates = [[[.001+.0001*c+.00002*s,.4+.1*c+.03*s]
                       for s in range(3)] for c in range(3)]
        market = [SymbolConfig(allocation_ratio=1/3,leverage=1,order_type='MARKET',
                               fsl_immediate=None,fsl_close=None) for _ in range(3)]
        mixed = [SymbolConfig(allocation_ratio=1/3,leverage=1+s,
            max_allocation=1000+100*s,price_precision=2+s%2,quantity_precision=3+s%2,
            market_fee=.0003+s*.00002,limit_fee=.0001+s*.00001,
            order_type=('MARKET','LIMIT','ADAPTIVE')[s],order_offset=.0005*(s+1),
            fsl_immediate=.015 if s==1 else None,fsl_close=.012 if s!=1 else None,
            post_stop_loss_reentry=bool(s%2)) for s in range(3)]
        engine = GPUSimulator()
        for label,configs in (('market_1x_no_stops',market),('mixed',mixed)):
            for bits in (32,64):
                with self.subTest(settings=label,bits=bits):
                    local = engine.evaluate(prices,analysis,candidates,configs,
                        initial_balance=10000,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,strategy=compact)
                    padded = engine.evaluate(prices,analysis,candidates,configs,
                        initial_balance=10000,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,strategy=general)
                    self.assertTrue(torch.equal(local.stats,padded.stats),
                                    'Unused state padding must preserve every statistic')
                    self.assertTrue(torch.equal(local.positions,padded.positions),
                                    'Unused state padding must preserve every position field')
                    self.assertTrue(torch.isfinite(local.stats).all().item())
                    self.assertGreater(local.field('trade_count').sum().item(),0)

    def test_small_reduction_preserves_input_validation(self):
        cases=(('price_nan',[[[100,101,99,float('nan')],[100,101,99,100]]],[[1]],'Missing or nonpositive'),
               ('price_zero',[[[0,101,0,100],[100,101,99,100]]],[[1]],'Missing or nonpositive'),
               ('bounds',[[[100,99,98,100],[100,101,99,100]]],[[1]],'Inconsistent OHLC'),
               ('candidate_nan',[[[100,101,99,100]]*2],[[float('nan')]],'Candidate parameters'))
        for name,rows,params,message in cases:
            with self.subTest(case=name),self.assertRaisesRegex(ValueError,message):
                GPUSimulator().evaluate(torch.tensor(rows,device='cuda',dtype=torch.float32),
                    torch.ones((1,2,2),device='cuda'),params,[SymbolConfig()],precision=32)

    def test_padded_parameter_rows_match_dense_and_validate_only_selected_columns(self):
        engine = GPUSimulator()
        for bits,dtype in ((32,torch.float32),(64,torch.float64)):
            prices = torch.full((1,7,4),100.,device='cuda',dtype=dtype)
            analysis = torch.ones((1,7,2),device='cuda',dtype=dtype)
            def run(params):
                return engine.evaluate(prices,analysis,params,[SymbolConfig()],engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits)
            padded = torch.full((66,6),float('nan'),device='cuda',dtype=dtype)
            selected = padded[1:,2:3]
            selected[:,0] = torch.linspace(0.1,1.,65,device='cuda',dtype=dtype)
            dense = run(selected.contiguous())
            for params in (selected,selected[::2],selected[:1].expand(65,-1)):
                actual = run(params)
                expected = run(params.contiguous())
                self.assertTrue(torch.equal(actual.stats,expected.stats))
                self.assertTrue(torch.equal(actual.positions,expected.positions))
            self.assertGreater(dense.field('trade_count').sum().item(),0)
            selected[-1,0] = float('nan')
            with self.assertRaisesRegex(ValueError,'Candidate parameters'):
                run(selected)

    def test_public_momentum_decisions_match_existing_python_example(self):
        from types import SimpleNamespace
        cpu=_load(_PROJECT/'sys/data/common/trading_strategies/example_momentum/strategy.py','_gpu_momentum_cpu').Strategy()
        prices=[100,102,103,100,99,96,98,99]
        timestamps=[0,60,60,180,240,300,360,420]
        quantities=[0,0,2,2,0,0,-2,0]
        expected=[];tracker={}
        for price,stamp,quantity in zip(prices,timestamps,quantities):
            context=SimpleNamespace(timestamp=stamp,analysis={'KLINE_CLOSEPRICE':price},
                position={'quantity':quantity},orders={},symbol='BTCUSDT')
            handlers=cpu.evaluate(context,SimpleNamespace(strategyParams={'threshold':.015,'quantity':2}),tracker)
            if not handlers:expected.append([0,0,0])
            elif handlers[0].action=='CLEAR':expected.append([2,0,0])
            else:expected.append([1,1 if handlers[0].side=='BUY' else -1,2])
        strategy=momentum_strategy()
        source='typedef float real;\ntypedef real engine_real;\n'+INTENT_CONTRACT+strategy.source+'''
extern "C" __global__ void check_momentum(const real* prices,const real* analysis,
 const real* quantities,const real* parameters,real* result) {
 real state[2]={0};
 for(int t=0;t<8;t++) {
  AccountSnapshot account={};account.quantity=quantities[t];OrderIntent order={0,0,0,0,0};
  strategy_intent(prices,analysis,parameters,state,0,t,8,1,&account,&order);
  result[t*3]=order.action;result[t*3+1]=order.direction;result[t*3+2]=order.quantity;
 }
}'''
        market=torch.tensor([[p,p,p,p] for p in prices],device='cuda',dtype=torch.float32)
        analysis=torch.tensor(timestamps,device='cuda',dtype=torch.float32)
        positions=torch.tensor(quantities,device='cuda',dtype=torch.float32)
        parameters=torch.tensor([.015,2],device='cuda',dtype=torch.float32)
        output=torch.empty((8,3),device='cuda')
        compile_kernel(source,'check_momentum',device=market.device)(1,1,(market,analysis,positions,parameters,output))
        self.assertEqual(output.cpu().tolist(),expected)

    @unittest.skipUnless(os.environ.get('ATM_VERIFY_BULK')=='confirm', 'requires the pre-optimization Git revision')
    def test_single_symbol_lot_and_liquidation_boundaries(self):
        from test_gpu_portfolio_speed import previous_engine
        before,after=previous_engine(aligned=True),GPUSimulator()
        # At a price of 100, an allocation of 100 and whole lots, target 0.5
        # at 2x opens one lot. Exercise both sides of the next lot boundary.
        rows=[[100,101,99,100]]*3+[[100,150,50,100],[100,150.01,49.99,100],
                                   [100,250,1,100],[100,101,99,100]]
        prices=torch.tensor([rows],device='cuda',dtype=torch.float64)
        for bits in (32,64):
            for leverage in (1,2):
                config=SymbolConfig(leverage=leverage,quantity_precision=0,max_allocation=100,
                                    price_precision=2,market_fee=0,limit_fee=0)
                for direction in (-1,1):
                    with self.subTest(engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,side=direction,leverage=leverage):
                        signals=[[[direction,x] for x in (1/leverage,.999,1,1,1,0,0)]]
                        # FP64 runs individual examples only, never parameter search.
                        for weight in (1.,.999999,.999,.5):
                            def run(engine):
                                trace=torch.empty((len(rows),3),device='cuda',dtype=torch.float64)
                                result=engine.evaluate(prices,signals,[[weight]],[config],engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,trace=trace)
                                return result.stats,result.positions,trace
                            expected,actual=run(before),run(after)
                            if direction<0 and expected[0][0,STAT_FIELDS.index('liquidation_count')].item()>0:
                                # This original fixture leaves positive short
                                # liquidation proceeds. The old engine counted
                                # them twice; retain every unrelated comparison.
                                for left,right in ((expected[1],actual[1]),
                                        (expected[2][:,:2],actual[2][:,:2]),
                                        (expected[0][:,[2,3,4,9]],actual[0][:,[2,3,4,9]])):
                                    self.assertEqual(left.cpu().numpy().tobytes(),
                                                     right.cpu().numpy().tobytes())
                                isolated=round(100*(1/leverage+.0015),8)
                                liquidation_price=round((isolated+100)/1.005,2)
                                profit=round(100-liquidation_price-100*.005,8)
                                remainder=max(isolated+profit,0)
                                self.assertGreater(remainder,0)
                                for bar,old_wallet in enumerate(expected[2][:,2].tolist()):
                                    # With zero fees and every fill at 100,
                                    # only liquidation changes wallet balance.
                                    # Recover whole liquidated lots from the
                                    # old ledger, then count proceeds once.
                                    lots=round((1000-old_wallet)/(isolated-2*remainder))
                                    self.assertGreaterEqual(lots,0)
                                    self.assertAlmostEqual(old_wallet,
                                        1000-lots*(isolated-2*remainder),delta=.0002)
                                    wallet=round(1000-lots*(isolated-remainder),8)
                                    if bits==64:self.assertEqual(actual[2][bar,2].item(),wallet)
                                    else:self.assertAlmostEqual(actual[2][bar,2].item(),wallet,delta=.0002)
                                for index in (0,1):
                                    if bits==64:self.assertEqual(actual[0][0,index].item(),wallet)
                                    else:self.assertAlmostEqual(actual[0][0,index].item(),wallet,delta=.0002)
                            else:
                                for left,right in zip(expected,actual):
                                    self.assertEqual(left.cpu().numpy().tobytes(),right.cpu().numpy().tobytes())
                            if weight==1. and (direction<0 or leverage==2):
                                self.assertGreater(actual[0][0,STAT_FIELDS.index('liquidation_count')].item(),0)

    def test_stop_and_liquidation_balances_against_cpu(self):
        from test_gpu_portfolio_parity import create_cpu,advance_cpu
        from common.trade_core import margin
        symbol='XRPUSDT'
        tiers=tuple((lo,hi,r,a) for _,lo,hi,_,r,a in margin._LEVERAGEMARGINTABLE[symbol])
        times=(1719792000,1719792060,1719792120)
        for side,stop,final in ((1,{'fsl_close':.4},[100,101,40,49]),
                                (1,{'fsl_immediate':.6},[100,101,40,49]),
                                (1,{'fsl_immediate':.6},[30,101,20,30]),
                                (-1,{},[100,250,99,100])):
            with self.subTest(side=side,stop=stop,final=final):
                cfg=SymbolConfig(leverage=2,maintenance_tiers=tiers,**stop)
                sim=create_cpu([symbol],times,[cfg],initial_balance=1000.)
                rows=[[100,101,99,100],[100,101,99,100],final]
                expected=[]
                for ts,row in zip(times,rows):
                    advance_cpu(sim,[symbol],ts,[row])
                    pos=sim._Simulation__positions[symbol]
                    asset=sim._Simulation__assets['USDT']
                    expected.append([len(sim._Simulation__tradeLogs),pos['quantity'],asset['walletBalance']])
                    for action,direction in (('EXIT',-side),('ENTRY',side)):
                        pos['_tradeHandlers'].append(dict(type=action,side='BUY' if direction>0 else 'SELL',
                            orderType='MARKET',tefVal=.1,price=pos['currentPrice'],strategyID='tef',timestamp=ts))
                self.assertEqual(expected[1][1],side*1.899)
                self.assertEqual(expected[2][0],2)
                trace=torch.empty((3,3),device='cuda',dtype=torch.float64)
                prices=torch.tensor([rows],device='cuda',dtype=torch.float64)
                out=GPUSimulator().evaluate(prices,[[[side,.1]]*3],[[1.]],[cfg],precision=64,trace=trace)
                self.assertEqual(trace.tolist(),expected)
                self.assertEqual(out.field('wallet_balance').item(),expected[-1][-1])

    def test_isolated_liquidation_releases_remainder_once_and_preserves_other_position(self):
        from test_gpu_portfolio_parity import create_cpu, advance_cpu
        from common.trade_core import margin
        symbols=('XRPUSDT','ETHUSDT')
        times=(1719792000,1719792060,1719792120)
        configs=[SymbolConfig(leverage=2,allocation_ratio=.5,
            maintenance_tiers=tuple((lo,hi,r,a) for _,lo,hi,_,r,a
                                    in margin._LEVERAGEMARGINTABLE[symbol]))
                 for symbol in symbols]
        for side in (-1,1):
            with self.subTest(side=side):
                rows=[[[100,101,99,100],[100,101,99,100],
                       [100,200,1,100]],[[100,101,99,100]]*3]
                sim=create_cpu(symbols,times,configs,initial_balance=1000.)
                for t in range(2):
                    advance_cpu(sim,symbols,times[t],[row[t] for row in rows])
                    for index,symbol in enumerate(symbols):
                        direction=side if index==0 else 1
                        pos=sim._Simulation__positions[symbol]
                        for action,d in (('EXIT',-direction),('ENTRY',direction)):
                            pos['_tradeHandlers'].append(dict(type=action,
                                side='BUY' if d>0 else 'SELL',orderType='MARKET',
                                tefVal=.1,price=pos['currentPrice'],strategyID='tef',
                                timestamp=times[t]))
                asset=sim._Simulation__assets['USDT']
                liquidated=sim._Simulation__positions[symbols[0]]
                survivor=sim._Simulation__positions[symbols[1]]
                fields=('quantity','entryPrice','isolatedWalletBalance','allocatedBalance')
                preserved=tuple(survivor[key] for key in fields)
                quantity=abs(liquidated['quantity'])
                price=liquidated['liquidationPrice']
                # Independent ledger: remove the old isolated wallet and return
                # its nonnegative remainder to cross exactly once.
                profit=round(quantity*side*(price-liquidated['entryPrice'])
                             -liquidated['maintenanceMargin'],8)
                fee=round(quantity*price*configs[0].market_fee,8)
                remainder=max(liquidated['isolatedWalletBalance']+profit-fee,0)
                if side<0:self.assertGreater(remainder,0)
                else:self.assertEqual(remainder,0)
                expected_cross=round(asset['crossWalletBalance']+remainder,8)
                expected_isolated=survivor['isolatedWalletBalance']
                expected_wallet=expected_cross+expected_isolated
                with self.subTest(engine='cpu'):
                    advance_cpu(sim,symbols,times[2],[row[2] for row in rows])
                    self.assertEqual(liquidated['quantity'],0)
                    self.assertEqual(liquidated['isolatedWalletBalance'],0)
                    self.assertEqual(tuple(survivor[key] for key in fields),preserved)
                    self.assertEqual(asset['crossWalletBalance'],expected_cross)
                    self.assertEqual(asset['isolatedWalletBalance'],expected_isolated)
                    self.assertEqual(asset['walletBalance'],expected_wallet)
                for bits,dtype in ((32,torch.float32),(64,torch.float64)):
                    with self.subTest(engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits):
                        signals=[[[side,.1]]*3,[[1,.1]]*3]
                        result=GPUSimulator().evaluate(
                            torch.tensor(rows,device='cuda',dtype=dtype),signals,[[1.]],
                            configs,initial_balance=1000.,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits)
                        self.assertEqual(result.field('liquidation_count').item(),1)
                        self.assertEqual(result.positions[0,0,0].item(),0)
                        self.assertEqual(result.positions[0,0,2].item(),0)
                        if bits==64:
                            self.assertEqual(result.field('wallet_balance').item(),expected_wallet)
                        else:
                            self.assertAlmostEqual(result.field('wallet_balance').item(),
                                                   expected_wallet,delta=.0001)
                        for index,value in enumerate(preserved):
                            if bits==64:
                                self.assertEqual(result.positions[0,1,index].item(),value)
                            else:
                                self.assertAlmostEqual(result.positions[0,1,index].item(),
                                                       value,delta=.0001)

    def test_fsl_close_market_and_immediate_distances_against_liquidation(self):
        rows=[[[100,101,99,100],[100,101,99,100],[100,101,40,49]]]
        signals=[[[1,.1],[1,.1],[1,.1]]]
        for bits in (32,64):
            dtype=torch.float32 if bits==32 else torch.float64
            prices=torch.tensor(rows,device='cuda',dtype=dtype)
            analysis=torch.tensor(signals,device='cuda',dtype=dtype)
            with self.subTest(engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,order='FSLCLOSE'):
                # FSLCLOSE is an unrecompared MARKET: distance zero wins
                # against the positive distance from open to liquidation.
                config=SymbolConfig(leverage=2,market_fee=0,limit_fee=0,fsl_close=.4)
                result=GPUSimulator().evaluate(prices,analysis,[[1]],[config],engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits)
                self.assertEqual(result.field('liquidation_count').item(),0)
                self.assertEqual(result.field('trade_count').item(),2)
                # Original TEF truncates (95/100*2)/0.001 to 1899 lots.
                self.assertAlmostEqual(result.field('wallet_balance').item(),1000-1.899*(100-49),delta=.001)
            with self.subTest(engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,order='FSLIMMED'):
                # CPU's sell recompare distance is max(0, stop-open), not
                # abs(stop-open). With open=100 and stop=40 it is zero.
                config=SymbolConfig(leverage=2,market_fee=0,limit_fee=0,fsl_immediate=.6)
                result=GPUSimulator().evaluate(prices,analysis,[[1]],[config],engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits)
                self.assertEqual(result.field('liquidation_count').item(),0)
                self.assertEqual(result.field('trade_count').item(),2)
                self.assertAlmostEqual(result.field('wallet_balance').item(),1000-1.899*(100-40),delta=.001)
            with self.subTest(engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,order='FSLIMMED_GAP'):
                # A gap below both prices gives liquidation a negative
                # open-liquidation distance, which wins against max(0,40-30).
                gap=torch.tensor([[[100,101,99,100],[100,101,99,100],[30,101,20,30]]],device='cuda',dtype=dtype)
                result=GPUSimulator().evaluate(gap,analysis,[[1]],[config],engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits)
                self.assertEqual(result.field('liquidation_count').item(),1)
                self.assertEqual(result.field('trade_count').item(),2)
    def test_independent_intent_entry_hold_clear_and_account_snapshot(self):
        source='''
__device__ void strategy_intent(const real* prices,const real* analysis,const real* params,
 real* state,int symbol,int t,int bars,int features,const AccountSnapshot* account,OrderIntent* order) {
 if(t==0 && account->quantity==0 && account->available_balance>100) {
  order->action=1;order->direction=1;order->quantity=params[0];
 } else if(t==3 && account->quantity>0) order->action=2;
 // Other bars leave the initialized HOLD intent intact, regardless of target exposure.
}'''
        strategy=CUDAStrategy('independent',source,1,1,1,contract='intent')
        prices=torch.tensor([[[100+i,101+i,99+i,100+i] for i in range(6)]],device='cuda',dtype=torch.float32)
        analysis=torch.zeros((1,6,1),device='cuda')
        config=SymbolConfig(market_fee=0,limit_fee=0)
        for bits in (32,64):
            with self.subTest(engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits):
                result=GPUSimulator().evaluate(prices,analysis,[[2]],[config],strategy=strategy,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits)
                self.assertEqual(result.field('wallet_balance').item(),1006)
                self.assertEqual(result.field('trade_count').item(),2)
                self.assertEqual(result.field('trade_volume').item(),4)
                self.assertEqual(result.positions[0,0,0].item(),0)
    def test_fp64_decimal_rounding_zero_through_eight_digits(self):
        source='typedef double real;\n#define STRATEGY_INTENT 0\n#define FIXED_SYMBOLS 1\n#define FIXED_STATE_SIZE 1\n#define FIXED_TIERS 1\n'
        source+=target_strategy().source
        source+=(_PROJECT/'src/research/core/simulation/gpu/simulation.cu').read_text(encoding='utf-8')
        source+='''
extern "C" __global__ void check_round(const double* values,double* output,int count) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<count) for(int d=0;d<=8;d++) output[i*9+d]=rnd(values[i],pow(10.0,(double)d));
}'''
        values=[2.675,1.005,-2.675,-1.005,93232.568914545]
        for digits in range(9):
            for sign in (-1,1):
                tie=sign*12345.5/(10**digits)
                values.extend((math.nextafter(tie,-math.inf),tie,math.nextafter(tie,math.inf)))
        data=torch.tensor(values,device='cuda',dtype=torch.float64)
        output=torch.empty((len(values),9),device='cuda',dtype=torch.float64)
        compile_kernel(source,'check_round',device=data.device)((len(values)+31)//32,32,(data,output,ctypes.c_int(len(values))))
        expected=[[round(value,digits) for digits in range(9)] for value in values]
        self.assertEqual(output.cpu().tolist(),expected)
    def test_shared_wallet_symbol_specific_parameters(self):
        prices = torch.tensor([[[100,101,99,100]]*4]*2, device = 'cuda', dtype = torch.float32)
        analysis = torch.tensor([[[1,1]]*4]*2, device = 'cuda', dtype = torch.float32)
        params = torch.tensor([[[0.5],[0.25]],[[0.25],[0.5]]], device = 'cuda')
        config = SymbolConfig(allocation_ratio = 0.5, market_fee = 0, limit_fee = 0,
                              quantity_precision = 4)
        result = GPUSimulator().evaluate(prices, analysis, params, [config, config], precision = 32)
        torch.cuda.synchronize()
        self.assertEqual(result.stats.dtype, torch.float64)
        self.assertEqual(tuple(result.positions.shape), (2,2,8))
        self.assertTrue(torch.allclose(result.field('wallet_balance'), torch.full((2,),1000.,device='cuda',dtype=torch.float64)))
        expected = torch.tensor([[2.375,1.1875],[1.1875,2.375]], device = 'cuda')
        self.assertTrue(torch.allclose(result.positions[:,:,0], expected, atol = 0.00011, rtol = 0))
        self.assertTrue(torch.equal(result.field('trade_count'), torch.tensor([2.,2.],device='cuda',dtype=torch.float64)))

    def test_target_lot_boundary_matches_original_cpu_handlers(self):
        from test_gpu_portfolio_parity import (INITIAL_BALANCE, _queue_target,
                                               create_cpu, advance_cpu)
        symbols=('XRPUSDT',)
        times=(1719792000,1719792060)
        config=SymbolConfig(quantity_precision=1,max_allocation=30.)
        sim=create_cpu(symbols,times,[config])
        prices=torch.full((1,2,4),100.,dtype=torch.float64,device='cuda')
        analysis=torch.ones((1,2,2),dtype=torch.float64,device='cuda')
        advance_cpu(sim,symbols,times[0],prices[:,0].tolist())
        _queue_target(sim,symbols,times[0],analysis[:,0].cpu().numpy(),torch.ones(1,1).numpy())
        advance_cpu(sim,symbols,times[1],prices[:,1].tolist())
        # CPU divides 0.3 by the binary floating-point unit 0.1 before truncation.
        actual=GPUSimulator().evaluate(prices,analysis,[[1.]],[config],
                                       initial_balance=INITIAL_BALANCE,precision=64)
        quantity=sim._Simulation__positions[symbols[0]]['quantity']
        self.assertEqual(quantity,.2)
        self.assertEqual(actual.positions[0,0,0].item(),quantity)
        self.assertEqual(actual.field('wallet_balance').item(),
                         sim._Simulation__assets['USDT']['walletBalance'])

    def test_two_symbol_wallet_matches_cpu_after_every_bar(self):
        import copy
        from common.trade_core import fees, margin
        from research.core.simulation.simulation import Simulation
        fixture = _load(Path(__file__).with_name('test_simulation_paths.py'), '_gpu_multi_fixture')
        symbols = (fixture._SYMBOL, 'ETHUSDT')
        params = fixture._configuration(ticks = 8)
        asset = params['assets']['USDT']
        asset.update(_positionSymbols=list(symbols), _positionSymbols_isolated=list(symbols))
        first = params['positions'][symbols[0]]
        first.update(assumedRatio=.5, weightedAssumedRatio=1)
        params['positions'][symbols[1]] = copy.deepcopy(first)
        sim = Simulation(path_project=str(_PROJECT), simulatorIndex=0, creationTime=fixture._BEGIN,
                         ipcA=fixture._MemoryIPC({}), **params)
        sim.start()
        self.assertEqual(sim.getStatus(), 'PROCESSING')
        rows = fixture._rows(8)['kline']
        targets = [[.4,.4,.7,.7,0.,0.,.1,0.,0.], [.2,.6,.6,.8,.2,.2,0.,0.,0.]]
        configs, prices = [], []
        for n,symbol in enumerate(symbols):
            d = sim._Simulation__positions_def[symbol]
            rates = fees.TRADINGFEE[d['contractType']]
            configs.append(SymbolConfig(leverage=d['leverage'], allocation_ratio=asset['allocationRatio']*.5,
                price_precision=d['precisions']['price'], quantity_precision=d['precisions']['quantity'],
                market_fee=rates['MARKET']['USDT'], limit_fee=rates['LIMIT']['USDT'],
                maintenance_tiers=tuple((r[1],r[2],r[4],r[5]) for r in margin._LEVERAGEMARGINTABLE[symbol])))
            prices.append([[v + 20*n for v in row[2:6]] for row in rows])
        price_tensor = torch.tensor(prices, device='cuda', dtype=torch.float64)
        signals = torch.tensor([[[1,v] for v in seq] for seq in targets], device='cuda', dtype=torch.float64)
        for i,row in enumerate(rows):
            ts = row[0]
            for n,symbol in enumerate(symbols):
                sim._Simulation__data_raw[symbol]['kline'][ts] = (*row[:2], *prices[n][i], *row[6:])
            sim._Simulation__handleKlines(ts)
            update = True
            for symbol in symbols:
                while True:
                    sim._Simulation__processTradeHandlers(symbol, ts)
                    if not sim._Simulation__processTrades(symbol, ts):
                        break
                    sim._Simulation__updateAccount(ts)
                    update = False
            if update:
                sim._Simulation__updateAccount(ts)
            if i:
                gpu = GPUSimulator().evaluate(price_tensor[:,:i+1],signals[:,:i+1],[[1]],configs,
                    initial_balance=asset['initialWalletBalance'],precision=64)
                with self.subTest(bar=i):
                    self.assertEqual(int(gpu.field('trade_count').item()),len(sim._Simulation__tradeLogs))
                    for field,key in (('wallet_balance','walletBalance'),('margin_balance','marginBalance')):
                        self.assertEqual(gpu.field(field).item(),sim._Simulation__assets['USDT'][key])
                    for n,symbol in enumerate(symbols):
                        for j,key in enumerate(('quantity','entryPrice','isolatedWalletBalance','allocatedBalance')):
                            self.assertEqual(gpu.positions[0,n,j].item(),
                                             sim._Simulation__positions[symbol][key] or 0.)
            for n,symbol in enumerate(symbols):
                pos = sim._Simulation__positions[symbol]
                pos['_tradeHandlers'].clear()
                for action,side in (('EXIT','SELL'),('ENTRY','BUY')):
                    pos['_tradeHandlers'].append(dict(type=action,side=side,orderType='MARKET',
                        tefVal=targets[n][i],price=pos['currentPrice'],strategyID='tef',timestamp=ts))
        self.assertGreater(len(sim._Simulation__tradeLogs), 4)

    def test_trade_trace_matches_uninstrumented_result_and_every_prefix(self):
        # A reduction, a reversal, a no-op and a flat bar check that the
        # optional history uses execution time rather than decision time.
        for bits,dtype in ((32,torch.float32),(64,torch.float64)):
            with self.subTest(bits=bits):
                close=torch.tensor([2.3848,2.4101,2.4101,2.4010,2.4104,2.5069],device='cuda',dtype=dtype)
                prices=torch.stack([close,close+.01,close-.01,close],dim=1)[None]
                analysis=torch.tensor([[[1,.4],[1,.2],[-1,.3],[-1,.3],[-1,0],[-1,0]]],
                                      device='cuda',dtype=dtype)
                cfg=SymbolConfig(price_precision=4,quantity_precision=1,quote_precision=8)
                engine=GPUSimulator()
                trace=torch.full((len(close),3),float('nan'),device='cuda',dtype=torch.float64)
                def run(n,**options):
                    return engine.evaluate(prices[:,:n],analysis[:,:n],[[1]],[cfg],
                        engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,initial_balance=100000,**options)
                traced=run(len(close),trace=trace)
                plain=run(len(close))
                self.assertTrue(torch.equal(plain.stats,traced.stats))
                self.assertTrue(torch.equal(plain.positions,traced.positions))
                self.assertEqual(trace[0].tolist(),[0.,0.,100000.])
                self.assertGreater(trace[-1,0].item(),3)
                for n in range(2,len(close)+1):
                    prefix=run(n)
                    self.assertEqual(trace[n-1,0].item(),prefix.field('trade_count').item())
                    self.assertAlmostEqual(trace[n-1,1].item(),prefix.positions[0,0,0].item(),
                                           delta=.001 if bits==32 else 1e-9)
                    self.assertEqual(trace[n-1,2].item(),prefix.field('wallet_balance').item())
                with self.assertRaisesRegex(ValueError,'trace'):
                    run(len(close),trace=trace[:2])

    def test_limit_touch_is_not_fill(self):
        prices = torch.tensor([[[100,101,100,100]]*3], device = 'cuda', dtype = torch.float32)
        analysis = torch.tensor([[[1,1]]*3], device = 'cuda', dtype = torch.float32)
        result = GPUSimulator().evaluate(prices,analysis,[[1]],[SymbolConfig(order_type='LIMIT')],precision=32)
        self.assertEqual(result.field('trade_count').item(),0)

    def test_constant_target_can_still_trade_after_an_idle_bar(self):
        # A constant target leaves a small unspent allocation. A sufficiently
        # lower price turns that remainder into one more whole lot.
        for bits,dtype in ((32,torch.float32),(64,torch.float64)):
            values=torch.tensor([100.,100.,100.,50.,50.,50.],device='cuda',dtype=dtype)
            prices=torch.stack([values,values+1,values-1,values],dim=1)[None]
            flags=torch.tensor([[[1,1.]]*len(values)],device='cuda',dtype=dtype)
            trace=torch.empty((len(values),3),device='cuda',dtype=torch.float64)
            config=SymbolConfig(quantity_precision=0,market_fee=0,limit_fee=0)
            result=GPUSimulator().evaluate(prices,flags,[[1]],[config],trace=trace,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits)
            self.assertEqual(trace[:,0].tolist(),[0,1,1,1,2,2])
            self.assertEqual(trace[:,1].tolist(),[0,9,9,9,10,10])
            self.assertEqual(result.field('trade_count').item(),2)

    def test_execution_block_size_does_not_change_outputs(self):
        values=torch.tensor([100.,100.,110.,70.,120.,121.,100.,101.],device='cuda')
        prices=torch.stack([values,values+2,values-2,values],dim=1)[None]
        signals=torch.tensor([[[1,.5],[1,.5],[1,.5],[-1,.8],[-1,.8],[-1,.8],[1,0],[1,0]]],
                             device='cuda')
        candidates=torch.linspace(.01,1,257,device='cuda')[:,None]
        config=SymbolConfig(order_type='ADAPTIVE',fsl_close=.12,fsl_immediate=.16)
        def execute(size):
            return GPUSimulator().evaluate(prices,signals,candidates,[config],precision=32,block_size=size)
        reference=execute(None)
        for size in (32,64,96,128,160,192,256):
            result=execute(size)
            self.assertTrue(torch.equal(reference.positions,result.positions))
            self.assertTrue(torch.equal(reference.stats,result.stats))
        for invalid in (-32,0,True,33,64.0,2048):
            with self.assertRaises(ValueError):
                execute(invalid)

    def test_multi_cross_rejects_invalid_allocation(self):
        prices = torch.ones((2,2,4), device = 'cuda')
        with self.assertRaisesRegex(ValueError, 'allocation ratios'):
            GPUSimulator().evaluate(prices, torch.ones((2,2,2),device='cuda'), [[1]],
                                    [SymbolConfig(isolated=False)]*2,precision=32)

    def test_existing_cpu_order_fill_account(self):
        fixture = _load(Path(__file__).with_name('test_simulation_paths.py'), '_gpu_cpu_fixture')
        from research.core.simulation import simulation
        from common.trade_core import fees, margin
        sim, ipc, params, before = fixture._fixture(simulation, ticks = 8)
        sim._Simulation__prepareData(fixture._BEGIN, fixture._BEGIN+8*60)
        sim._Simulation__updateAccount(fixture._BEGIN)
        symbol = fixture._SYMBOL
        definition = sim._Simulation__positions_def[symbol]
        asset = sim._Simulation__assets_def[definition['quoteAsset']]
        position = sim._Simulation__positions[symbol]
        tc = sim._Simulation__tradeConfigurations[definition['tradeConfigurationCode']]
        rows = fixture._rows(8)['kline']
        signals = [0.4,0.4,0.7,0.7,0.,0.,0.,0.,0.]
        for t in range(8):
            timestamp = fixture._BEGIN+(t+1)*60
            price = position['currentPrice']
            for action, order_side in (('EXIT','SELL'),('ENTRY','BUY')):
                position['_tradeHandlers'].append(dict(type=action,side=order_side,
                    orderType='MARKET',tefVal=signals[t],price=price,strategyID='tef',
                    timestamp=timestamp-60))
            sim._Simulation__handleKlines(timestamp)
            while True:
                sim._Simulation__processTradeHandlers(symbol,timestamp)
                if not sim._Simulation__processTrades(symbol,timestamp):
                    break
                sim._Simulation__updateAccount(timestamp)
            sim._Simulation__updateAccount(timestamp)
            ocr=position['_orderCreationRequest']
            if ocr is not None and ocr['result'] is None:
                sim._Simulation__removeOrder(ocr['orderCode'])
                position['_orderCreationRequest']=None
            position['_tradeHandlers'].clear()
        precision = definition['precisions']
        rates = fees.TRADINGFEE[definition['contractType']]
        quote = definition['quoteAsset']
        config = SymbolConfig(leverage=definition['leverage'],isolated=definition['isolated'],
            allocation_ratio=asset['allocationRatio']*definition['assumedRatio'],
            max_allocation=definition['maxAllocatedBalance'] or 1e30,price_precision=precision['price'],
            quantity_precision=precision['quantity'],quote_precision=precision['quote'],
            market_fee=rates['MARKET'][quote],limit_fee=rates['LIMIT'][quote],
            maintenance_tiers=tuple((r[1],r[2],r[4],r[5]) for r in margin._LEVERAGEMARGINTABLE[symbol]))
        prices = torch.tensor([[[r[2],r[3],r[4],r[5]] for r in rows]], device='cuda',dtype=torch.float32)
        analysis = torch.tensor([[[1,v] for v in signals]],device='cuda',dtype=torch.float32)
        initial = params['assets'][quote]['initialWalletBalance']
        for bits in (32,64):
            with self.subTest(engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits):
                dtype=torch.float32 if bits==32 else torch.float64
                prices=torch.tensor([[[r[2],r[3],r[4],r[5]] for r in rows]],device='cuda',dtype=dtype)
                analysis=torch.tensor([[[1,v] for v in signals]],device='cuda',dtype=dtype)
                result=GPUSimulator().evaluate(prices,analysis,[[1]],[config],initial_balance=initial,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits)
                self.assertAlmostEqual(result.field('wallet_balance').item(),sim._Simulation__assets[quote]['walletBalance'],delta=0.05 if bits==32 else 1e-7)
                self.assertAlmostEqual(result.positions[0,0,0].item(),position['quantity'],delta=10**-precision['quantity'])
                self.assertEqual(result.field('trade_count').item(),len(sim._Simulation__tradeLogs))
        self.assertEqual(params,before)

    def test_pathfinder_single_candidate_matches_batch_at_chunk_boundaries(self):
        directory = _PROJECT/'sys/data/common/trading_strategies/tef/functions'
        if not (directory/'teff_PATHFINDER.py').is_file() or not (directory/'pathfinder_gpu.cuh').is_file():
            self.skipTest('Local private PATHFINDER is not installed')
        model = _load(directory/'teff_PATHFINDER.py','_gpu_pathfinder_reference')
        strategy = pathfinder_strategy(_PROJECT)
        engine = GPUSimulator()
        params = [entry['defaultValue'] for entry in model.DESCRIPTOR]
        data = torch.tensor([[[int(t%13==0),1,100+10*s+(t%7)*0.1,
                               (-1 if (t//65+s)%2 else 1)*0.8,
                               (-0.9,-0.6,0.3,0.8,0.1)[(t+s)%5]]
                              for t in range(1025)] for s in range(4)],device='cuda',dtype=torch.float64)
        prices = data[:,:,2:3].expand(-1,-1,4).contiguous()
        for n in (2,3,4):
            configs = [SymbolConfig(allocation_ratio=1/n,quantity_precision=3+s%2) for s in range(n)]
            for bits in (32,64):
                for bars in (2,63,64,65,127,128,129,255,256,257,1024,1025):
                    with self.subTest(symbols=n,bits=bits,bars=bars):
                        candidate = [[*params] for _ in range(n)]
                        for s,row in enumerate(candidate):
                            row[1] = s*0.01
                        def run(candidates):
                            return engine.evaluate(prices[:n,:bars],data[:n,:bars],candidates,configs,
                                                   strategy=strategy,engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits)
                        one = run([candidate])
                        batch = run([candidate,candidate])
                        self.assertTrue(torch.equal(one.stats,batch.stats[:1]))
                        self.assertTrue(torch.equal(one.positions,batch.positions[:1]))
                        if bars==1025:
                            self.assertGreater(one.field('trade_count').item(),0)

    def test_local_pathfinder_matches_existing_cpu_function(self):
        directory = _PROJECT/'sys/data/common/trading_strategies/tef/functions'
        if not (directory/'teff_PATHFINDER.py').is_file() or not (directory/'pathfinder_gpu.cuh').is_file():
            self.skipTest('Local private PATHFINDER is not installed')
        cpu = _load(directory/'teff_PATHFINDER.py','_gpu_pathfinder_reference')
        strategy = pathfinder_strategy(_PROJECT)
        params = [entry['defaultValue'] for entry in cpu.DESCRIPTOR]
        params[2:4] = [0.5,0.5]
        rows = [[1,1,100+i*.1,0.7 if i<20 else (-0.7 if i<40 else 0.),
                 [-0.35,-0.5,-0.9,0.4,0.8,0.0][i%6]] for i in range(60)]
        tracker={}
        expected=[]
        for a in rows:
            direction,value=cpu.getTEF(tuple(params),dict(zip(
                (cpu.LAKEY_CLOSED_MST,cpu.LAKEY_CLOSED_OSC,cpu.LAKEY_CLOSEPRICE,cpu.LAKEY_MST,cpu.LAKEY_STS),a)),tracker)
            expected.append([1 if direction=='LONG' else -1,value])
        source='typedef float real;\n'+strategy.source+'''
extern "C" __global__ void check_strategy(const real* a,const real* p,real* output) {
 real state[16]={0}; real direction,target;
 for(int t=0;t<60;t++) {
  strategy_step(a,a,p,state,0,t,60,5,&direction,&target);
  output[t*2]=direction;output[t*2+1]=target;
 }
}'''
        data=torch.tensor(rows,device='cuda',dtype=torch.float32)
        parameter=torch.tensor(params,device='cuda',dtype=torch.float32)
        output=torch.empty((60,2),device='cuda',dtype=torch.float32)
        compile_kernel(source,'check_strategy',device=data.device)(1,1,(data,parameter,output))
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(output,torch.tensor(expected,device='cuda'),atol=0.00011,rtol=0))
