"""Opt-in FP32 portfolio timings through the unchanged GPUSimulator API.

Run with ATM_PORTFOLIO_TEST=confirm. ATM_PORTFOLIO_STRATEGIES is a comma-separated
selection of target,momentum,pathfinder. Input preparation and one full warmup
call precede all measured calls. Only evaluate plus its final synchronization is
timed; no strategy, account function or kernel is wrapped or replaced.
ATM_PORTFOLIO_COMPARE=confirm alternates the previous and current engines
on identical inputs, including single-candidate FP32/64 PATHFINDER.
Set ATM_VERIFY_BULK=confirm to use the baseline immediately before bulk optimization.
ATM_COMPARE_PARITY=confirm times the reference before CPU alignment and checks
each version's reproducibility separately, since their rounding rules differ.
"""
from dataclasses import replace
import ctypes
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
import unittest


PROJECT = Path(__file__).resolve().parents[2]
INITIAL_BALANCE = 100000.0
MIB = 1024 * 1024


def previous_engine(*, before_bulk=False, before_parity=False, aligned=False, before_reports=False):
    """Load the pinned engine and its adjacent CUDA file without changing the checkout."""
    revision = ('a636f2ce9ffaf85bcc868c660dd4ae8fb018573f' if before_reports else
                '592a1767b8ec3a442c885d8bc0f2808bcd2e431a' if aligned else
                'd8d44151ed19e3d82e0b78c2eb98933126c38457' if before_parity else
                '8df352dc0c6622c70d9d5cc5ef4b5014b3779b3a' if before_bulk else
                'a3d7b305aac4ec7fba47d29ef6529e94aaa43d6b')
    folder = 'src/research/core/simulation/gpu/'
    def read(name):
        return subprocess.check_output(['git', '--no-replace-objects', 'show', revision+':'+folder+name],
                                       cwd=PROJECT).decode('utf-8')
    source = read('simulation.cu')
    class SnapshotPath(type(PROJECT)):
        def read_text(self, *args, **kwargs):
            if self.name != 'simulation.cu':
                raise ValueError(self.name)
            return source
    namespace = dict(__file__=folder+'engine.py', __name__='portfolio_baseline',
                     __package__='research.core.simulation.gpu')
    exec(compile(read('engine.py'), revision+':'+folder+'engine.py', 'exec'), namespace)
    namespace['Path'] = SnapshotPath
    return namespace['GPUSimulator']()


def compare_engines(test, before, after, strategy, configs, tensors, bits, repeats):
    import torch
    from research.core.simulation.gpu import runtime
    prices, _, params = tensors
    timings = [[], []]
    resources = []
    references = []
    def run(engine):
        return engine.evaluate(*tensors, configs, initial_balance=INITIAL_BALANCE,
                               strategy=strategy, precision=bits)
    for engine in (before,after):
        driver = runtime._runtime
        known = set(driver.kernels) if driver else set()
        result = run(engine)
        torch.cuda.synchronize()
        driver = runtime._runtime
        for key in driver.kernels.keys()-known:
            if key[2]=='simulate_candidates':
                kernel = driver.kernels[key]
                with driver.context(kernel.device):
                    values = []
                    for code in (4,3):
                        value = ctypes.c_int()
                        driver.checkDriver(driver.driver.cuFuncGetAttribute(ctypes.byref(value),code,kernel.function),
                                           'cuFuncGetAttribute')
                        values.append(value.value)
                    resources.append(values)
        output = result.stats.cpu().numpy().tobytes(),result.positions.cpu().numpy().tobytes()
        references.append(output)
        test.assertTrue(torch.isfinite(result.stats).all().item())
        test.assertTrue(torch.isfinite(result.positions).all().item())
        del result
    identical = references[0]==references[1]
    # Historical timings use pre-correction rules. Check correctness separately
    # against the CPU-aligned revision for all outputs, including FP32.
    reference=run(previous_engine(aligned=True))
    test.assertTrue(references[1]==(reference.stats.cpu().numpy().tobytes(),
                                   reference.positions.cpu().numpy().tobytes()),
                    'Performance optimization changed aligned account results')
    del reference
    for i in range(repeats):
        for index in ((1,0) if i%2 else (0,1)):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = run((before,after)[index])
            torch.cuda.synchronize()
            timings[index].append((time.perf_counter_ns()-start)/1e6)
            output = result.stats.cpu().numpy().tobytes(),result.positions.cpu().numpy().tobytes()
            test.assertTrue(output==references[index],'Statistics or positions changed')
            del result
    _emit(stage='paired',strategy=strategy.name,precision=bits,symbols=len(configs),bars=prices.shape[1],
          candidates=params.shape[0],registers_and_local_bytes=resources,ms=timings,
          means=[statistics.mean(values) for values in timings],identical=identical)


def _positive_setting(name, default, minimum = 1):
    value = int(os.environ.get(name, str(default)))
    if value < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return value


def _emit(**record):
    print(json.dumps(dict(test = 'gpu_portfolio_speed', **record), allow_nan = False, sort_keys = True), flush = True)


def _kernel_resources(strategy, configurations, device, launch_block):
    """Identify the warmed simulation program before reading its CUDA metadata."""
    from research.core.simulation.gpu import runtime
    driver = runtime._runtime
    if driver is None:
        raise RuntimeError('The simulation runtime was not initialized by warmup')
    expected = {'FIXED_SYMBOLS': str(len(configurations)),
                'FIXED_STATE_SIZE': str(strategy.state_size + (3 if strategy.contract == 'intent' else 0)),
                'FIXED_TIERS': str(max(len(config.maintenance_tiers) for config in configurations)),
                'STRATEGY_INTENT': str(int(strategy.contract == 'intent')), 'WRITE_TRACE': '0'}
    if len(configurations) == 1:
        def literal(value):
            value = float(value)
            return '((real)__int_as_float(0x7f800000))' if math.isinf(value) else '((real)' + repr(value) + ')'
        expected['THETA_SPECIALIZED'] = '1'
        expected.update({'THETA_CONFIG_' + str(index): literal(value)
                         for index, value in enumerate(configurations[0].values())})
        expected['THETA_TIER_VALUES'] = ','.join(literal(value)
                                                for row in configurations[0].maintenance_tiers for value in row)
    matching = []
    for key, kernel in driver.kernels.items():
        index, source, name = key
        if (name != 'simulate_candidates' or kernel.name != name or index != device.index or
            kernel.device != device.index or not source.startswith('typedef float real;\n') or strategy.source not in source):
            continue
        defines = dict(re.findall(r'^#define\s+(\w+)\s+([^\n]+)$', source, flags = re.M))
        if all(defines.get(name) == value for name, value in expected.items()):
            matching.append(kernel)
    if len(matching) != 1:
        raise RuntimeError(f'Expected one warmed simulate_candidates kernel for this case, found {len(matching)}')
    kernel = matching[0]
    with driver.context(kernel.device):
        def attribute(key):
            result = ctypes.c_int()
            driver.checkDriver(driver.driver.cuFuncGetAttribute(ctypes.byref(result), key, kernel.function),
                               'cuFuncGetAttribute')
            return result.value
        resources = dict(kernel_name = kernel.name, registers_per_thread = attribute(4),
                         local_bytes_per_thread = attribute(3), max_threads = attribute(0),
                         static_shared_bytes = attribute(1), launch_block_size = launch_block)
    if launch_block > resources['max_threads']:
        raise RuntimeError('Measured block size exceeds the warmed kernel maximum')
    return resources


@unittest.skipUnless(os.environ.get('ATM_PORTFOLIO_TEST') == 'confirm', 'Opt-in offline portfolio performance test')
class GPUPortfolioSpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch
        from gpu_portfolio_data import load_portfolio
        if not torch.cuda.is_available():
            raise unittest.SkipTest('CUDA hardware is unavailable; no CPU fallback')
        cls.bars = _positive_setting('ATM_PORTFOLIO_BARS', 10080, 2)
        cls.candidate_count = _positive_setting('ATM_PORTFOLIO_CANDIDATES', 52000)
        cls.repeats = _positive_setting('ATM_PORTFOLIO_REPEATS', 5)
        cls.multi_block = _positive_setting('ATM_PORTFOLIO_BLOCK', 128, 32)
        if cls.multi_block % 32:
            raise ValueError('ATM_PORTFOLIO_BLOCK must be a multiple of 32')
        cls.counts = tuple(int(value.strip()) for value in
                           os.environ.get('ATM_PORTFOLIO_COUNTS', '1,2,3').split(',') if value.strip())
        if not cls.counts or len(set(cls.counts)) != len(cls.counts) or set(cls.counts) - {1, 2, 3}:
            raise ValueError('ATM_PORTFOLIO_COUNTS must select 1,2,3 without duplicates')
        cls.selected = tuple(value.strip().lower() for value in
                             os.environ.get('ATM_PORTFOLIO_STRATEGIES', 'target,momentum,pathfinder').split(',')
                             if value.strip())
        if (not cls.selected or len(set(cls.selected)) != len(cls.selected) or
            set(cls.selected) - {'target', 'momentum', 'pathfinder'}):
            raise ValueError('ATM_PORTFOLIO_STRATEGIES must select target,momentum,pathfinder without duplicates')
        cls.symbols, cls.times, cls.prices, cls.configs = load_portfolio(cls.bars)
        if cls.symbols != ('BTCUSDT', 'ETHUSDT', 'XRPUSDT'):
            raise ValueError('Portfolio symbol order must be BTCUSDT,ETHUSDT,XRPUSDT')
        if cls.times.dtype != np.int64 or cls.times.shape != (cls.bars,):
            raise ValueError('Portfolio times must be numpy int64 [bars]')
        if cls.prices.dtype != np.float64 or cls.prices.shape != (3, cls.bars, 4):
            raise ValueError('Portfolio prices must be numpy float64 [3,bars,OHLC]')
        if len(cls.configs) != 3:
            raise ValueError('One SymbolConfig per portfolio symbol is required')
        if not bool((np.diff(cls.times) == 60).all()):
            raise ValueError('Portfolio inputs must have aligned consecutive minute bars')

    def _candidates(self, name, base):
        import torch
        count = self.candidate_count
        candidates = base.unsqueeze(0).repeat(count, 1, 1)
        if name == 'target':
            varied = torch.linspace(.1, 1., count, dtype = torch.float32, device = base.device)
            candidates[:, :, 0] = varied[:, None]
            columns = [0]
        elif name == 'momentum':
            varied = torch.linspace(.5, 1.5, count, dtype = torch.float32, device = base.device)
            candidates[:, :, 0] = varied[:, None] * base[None, :, 0]
            self.assertTrue(bool((candidates[:, :, 0] > 0).all()))
            self.assertTrue(torch.equal(candidates[:, :, 1], base[None, :, 1].expand(count, -1)))
            columns = [0]
        else:
            # Theta PATHFINDER's descriptor defines deadzone [0,1], bias [-1,1]
            # and four decimal places. Only these two parameters are varied.
            model = importlib.import_module('data.common.trading_strategies.tef.functions.teff_PATHFINDER')
            self.assertTrue(all(model.DESCRIPTOR[0]['isAcceptable'](value) for value in (0., 1.)))
            self.assertTrue(all(model.DESCRIPTOR[1]['isAcceptable'](value) for value in (-1., 1.)))
            width = math.ceil(math.sqrt(count))
            height = math.ceil(count / width)
            index = torch.arange(count, dtype = torch.int64, device = base.device)
            deadzone = (index % width).float() / max(width - 1, 1)
            bias = -1. + 2. * (index // width).float() / max(height - 1, 1)
            candidates[:, :, 0] = (torch.round(deadzone * 1e4) / 1e4)[:, None]
            candidates[:, :, 1] = (torch.round(bias * 1e4) / 1e4)[:, None]
            columns = [0, 1]
        varied_rows = candidates[:, :, columns].reshape(count, -1)
        distinct = torch.unique(varied_rows, dim = 0).shape[0]
        self.assertEqual(distinct, count, 'Performance candidates must have distinct parameter values')
        self.assertEqual(candidates.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(candidates).all()))
        return candidates.contiguous(), distinct

    def _measure(self, name):
        import numpy as np
        import torch
        from gpu_portfolio_data import inputs
        from research.core.simulation.gpu.engine import GPUSimulator
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        from data.common.trading_strategies.tef.gpu import pathfinder_strategy
        from research.core.simulation.gpu.strategies import target_strategy
        if name not in self.selected:
            self.skipTest('Strategy excluded by ATM_PORTFOLIO_STRATEGIES: ' + name)
        if name == 'pathfinder':
            directory = PROJECT / 'sys/data/common/trading_strategies/tef/functions'
            if not all((directory / filename).is_file() for filename in ('teff_PATHFINDER.py', 'pathfinder_gpu.cuh')):
                self.skipTest('Local private PATHFINDER is not installed')
            strategy = pathfinder_strategy(PROJECT)
        else:
            strategy = target_strategy() if name == 'target' else momentum_strategy()
        simulator = GPUSimulator()
        for symbols_count in self.counts:
            symbols = self.symbols[:symbols_count]
            prices = self.prices[:symbols_count]
            configurations = [replace(config, allocation_ratio = 1. / symbols_count)
                              for config in self.configs[:symbols_count]]
            for config in configurations:
                self.assertTrue(config.isolated)
                self.assertEqual(config.leverage, 1)
                self.assertEqual(config.order_type, 'MARKET')
                self.assertIsNone(config.fsl_immediate)
                self.assertIsNone(config.fsl_close)
            analysis, parameters = inputs(name, symbols, self.times, prices)
            self.assertEqual(analysis.dtype, np.float64)
            self.assertEqual(parameters.dtype, np.float64)
            self.assertEqual(analysis.shape, (symbols_count, self.bars, strategy.feature_count))
            self.assertEqual(parameters.shape, (symbols_count, strategy.parameter_count))
            gpu_prices = torch.as_tensor(prices, device = 'cuda', dtype = torch.float32).contiguous()
            gpu_analysis = torch.as_tensor(analysis, device = 'cuda', dtype = torch.float32).contiguous()
            base = torch.as_tensor(parameters, device = 'cuda', dtype = torch.float32)
            if os.getenv('ATM_PORTFOLIO_COMPARE')=='confirm':
                before = previous_engine(before_bulk=os.getenv('ATM_VERIFY_BULK')=='confirm',
                                         before_parity=os.getenv('ATM_COMPARE_PARITY')=='confirm')
                if name=='pathfinder':
                    for bits,dtype in ((32,torch.float32),(64,torch.float64)):
                        tensors = [torch.as_tensor(a,device='cuda',dtype=dtype).contiguous()
                                   for a in (prices,analysis,parameters[None])]
                        compare_engines(self,before,simulator,strategy,configurations,tensors,bits,self.repeats)
                if self.candidate_count>1:
                    batch,_ = self._candidates(name,base)
                    compare_engines(self,before,simulator,strategy,configurations,
                                    (gpu_prices,gpu_analysis,batch),32,self.repeats)
                    del batch
                continue
            candidates, distinct = self._candidates(name, base)
            launch_block = 64 if symbols_count == 1 else self.multi_block
            def evaluate():
                return simulator.evaluate(gpu_prices, gpu_analysis, candidates, configurations,
                                          initial_balance = INITIAL_BALANCE, strategy = strategy, precision = 32,
                                          block_size = launch_block)
            # Full-size warmup includes compilation, validation and allocation.
            # Its output stays on CPU so it does not inflate the CUDA baseline.
            prepared = evaluate()
            torch.cuda.synchronize(gpu_prices.device)
            resources = _kernel_resources(strategy, configurations, gpu_prices.device, launch_block)
            reference_stats = prepared.stats.cpu()
            reference_positions = prepared.positions.cpu()
            stats_sha256 = hashlib.sha256(reference_stats.contiguous().numpy().tobytes()).hexdigest()
            positions_sha256 = hashlib.sha256(reference_positions.contiguous().numpy().tobytes()).hexdigest()
            self.assertTrue(bool(torch.isfinite(reference_stats).all()))
            self.assertTrue(bool(torch.isfinite(reference_positions).all()))
            trades = reference_stats[:, 2]
            self.assertTrue(torch.equal(trades, trades.round()))
            trade_count = int(trades.sum())
            active_candidates = int((trades > 0).sum())
            del prepared
            durations, peaks = [], []
            common = dict(strategy = name, precision = 32, symbols = list(symbols), bars = self.bars,
                          candidates = self.candidate_count, distinct_candidates = distinct,
                          initial_balance = INITIAL_BALANCE, trade_count = trade_count,
                          active_candidates = active_candidates)
            for repetition in range(1, self.repeats + 1):
                torch.cuda.synchronize(gpu_prices.device)
                torch.cuda.reset_peak_memory_stats(gpu_prices.device)
                initial = torch.cuda.memory_allocated(gpu_prices.device)
                started = time.perf_counter_ns()
                result = evaluate()
                torch.cuda.synchronize(gpu_prices.device)
                elapsed = (time.perf_counter_ns() - started) / 1e6
                additional = torch.cuda.max_memory_allocated(gpu_prices.device) - initial
                observed_stats, observed_positions = result.stats.cpu(), result.positions.cpu()
                self.assertTrue(torch.equal(reference_stats, observed_stats), 'Repeated simulation stats changed')
                self.assertTrue(torch.equal(reference_positions, observed_positions), 'Repeated simulation positions changed')
                durations.append(elapsed)
                peaks.append(additional / MIB)
                _emit(stage = 'sample', repetition = repetition, wall_ms = elapsed,
                      additional_peak_mib = additional / MIB,
                      candidates_per_second = self.candidate_count * 1000 / elapsed,
                      candidate_symbol_bars_per_second = self.candidate_count * symbols_count * self.bars * 1000 / elapsed,
                      reproducible = True, **common)
                del result, observed_stats, observed_positions
            mean = statistics.mean(durations)
            _emit(stage = 'summary', repetitions = self.repeats, mean_ms = mean,
                  median_ms = statistics.median(durations), additional_peak_mib = max(peaks),
                  candidates_per_second = self.candidate_count * 1000 / mean,
                  candidate_symbol_bars_per_second = self.candidate_count * symbols_count * self.bars * 1000 / mean,
                  first_timestamp = int(self.times[0]), last_timestamp = int(self.times[-1]),
                  gpu = torch.cuda.get_device_name(gpu_prices.device), torch = str(torch.__version__),
                  cuda = torch.version.cuda, reproducible = True,
                  stats_sha256 = stats_sha256, positions_sha256 = positions_sha256, **resources, **common)
            del gpu_prices, gpu_analysis, candidates, base

    def testTarget(self):
        self._measure('target')

    def testMomentum(self):
        self._measure('momentum')

    def testLocalPathfinder(self):
        self._measure('pathfinder')
