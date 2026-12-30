"""Exact report-kernel parity against the unchanged pre-optimization Git source."""
import ctypes
import math
from pathlib import Path
import subprocess
import unittest

import torch

from research.core.simulation.gpu.runtime import compile_kernel


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required; no CPU fallback')
class GPUReportTileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        project = Path(__file__).resolve().parents[2]
        baseline = subprocess.check_output(
            ['git', 'show', '93ec55e:src/research/core/simulation/gpu/reports.cu'],
            cwd = project, encoding = 'utf-8')
        current = (project / 'src/research/core/simulation/gpu/reports.cu').read_text(encoding = 'utf-8')
        cls.baseline = compile_kernel(baseline, 'theta_reports', device = 'cuda')
        cls.current = compile_kernel(current, 'theta_reports', device = 'cuda')

    def _run(self, kernel, threads, events, history, times, previous = None, start_bar = 0):
        bars, symbols, slots, columns = events.shape
        reports = torch.empty((bars + 1, 30), device = 'cuda', dtype = torch.float64)
        summary = torch.empty(22, device = 'cuda', dtype = torch.float64)
        count = torch.empty(1, device = 'cuda', dtype = torch.int64)
        carry = previous[2].clone() if previous is not None else torch.empty(75, device = 'cuda', dtype = torch.float64)
        carry_times = previous[3].clone() if previous is not None else torch.empty(3, device = 'cuda', dtype = torch.int64)
        kernel(1, threads, (events.contiguous(), history.contiguous(), times.contiguous(), reports,
            summary, count, ctypes.c_int(bars), ctypes.c_int(symbols), ctypes.c_int(slots),
            ctypes.c_int(columns), ctypes.c_double(1000), ctypes.c_double(1e8),
            ctypes.c_longlong(int(times[-1].item()) + 60), carry, carry_times,
            ctypes.c_int(previous is not None), ctypes.c_int(start_bar)))
        return reports[:int(count.item())], summary, carry, carry_times

    def _equal(self, actual, expected):
        for found, reference in zip(actual, expected):
            torch.testing.assert_close(found, reference, rtol = 0, atol = 0, equal_nan = True)

    def test_tile_edges_sparse_slots_and_continuation_match_original(self):
        for bars, symbols, slots, empty in ((1, 1, 1, True), (255, 3, 34, False),
                (256, 3, 34, True), (257, 3, 34, False), (777, 70, 2, False)):
            with self.subTest(bars = bars, symbols = symbols, slots = slots, empty = empty):
                times = torch.arange(bars, device = 'cuda', dtype = torch.int64) * 60 + 3540
                index = torch.arange(bars, device = 'cuda', dtype = torch.float64)
                history = torch.stack((1000 + index * .003, 1000 + index * .007,
                                       index.remainder(7) * .01, index.remainder(11) * .001), dim = 1)
                events = torch.zeros((bars, symbols, slots, 17), device = 'cuda', dtype = torch.float64)
                if not empty:
                    for t in sorted({0, bars - 1, *[i for i in (253, 254, 255, 256, 511, 512) if i < bars]}):
                        for symbol, slot in sorted({(0, 0), (symbols // 2, slots // 2), (symbols - 1, slots - 1)}):
                            event = events[t, symbol, slot]
                            event[0] = 1
                            event[4] = 1 if slot % 2 else -1
                            event[9] = slot % 6
                            event[10] = .005 if symbol % 2 else -.003
                            event[11] = .000000015
                            event[14] = history[t, 0] + slot * .0001
                expected = self._run(self.baseline, 1, events, history, times)
                self._equal(self._run(self.current, 128, events, history, times), expected)
                self._equal(self._run(self.current, 1, events, history, times), expected)
                if bars > 256:
                    split = 256
                    old_first = self._run(self.baseline, 1, events[:split], history[:split], times[:split])
                    new_first = self._run(self.current, 128, events[:split], history[:split], times[:split])
                    self._equal(new_first, old_first)
                    old_last = self._run(self.baseline, 1, events[split - 1:], history[split - 1:],
                                         times[split - 1:], old_first, 1)
                    new_last = self._run(self.current, 128, events[split - 1:], history[split - 1:],
                                         times[split - 1:], new_first, 1)
                    self._equal(new_last, old_last)

    def test_packed_report_conversion_matches_original_for_snapshot_layouts(self):
        from unittest import mock
        from research.core.simulation.gpu.engine import GPUResult
        from research.core.simulation.gpu.reports import build_reports
        project = Path(__file__).resolve().parents[2]
        baseline = subprocess.check_output(
            ['git', 'show', '93ec55e:src/research/core/simulation/gpu/reports.py'],
            cwd = project, encoding = 'utf-8')
        namespace = {'__package__': 'research.core.simulation.gpu',
                     '__file__': str(project / 'src/research/core/simulation/gpu/reports.py')}
        exec(compile(baseline, namespace['__file__'], 'exec'), namespace)
        for layout in (None, 3, 4):
            for empty in (True, False):
                with self.subTest(layout = layout, empty = empty):
                    # Cross the bounded Python decoding batch without changing
                    # the baseline reference or the snapshot layout coverage.
                    bars, symbols, slots = 1031, 2, 3
                    times = tuple(3540 + t * 60 for t in range(bars))
                    history = torch.tensor([[1000., 1000., float('nan'), float('nan')]] * bars,
                                           device = 'cuda', dtype = torch.float64)
                    events = torch.zeros((bars, symbols, slots, 17), device = 'cuda', dtype = torch.float64)
                    if not empty:
                        active_slots = [(t, t % symbols, t % slots) for t in range(1, bars)]
                        active_slots.extend(((1, 0, 0), (1, 0, 2), (255, 1, 1), (256, 1, 2)))
                        for t, symbol, slot in active_slots:
                            events[t, symbol, slot] = torch.tensor(
                                [1,t,symbol,slot,1,100,.1,0,0,0,0,0,.1,100,1000,0,float('nan')],
                                device = 'cuda', dtype = torch.float64)
                    count = int(torch.count_nonzero(events[..., 0]).item())
                    stats = torch.tensor([[1000,1000,count,0,0,0,0,0,0,0]], device = 'cuda', dtype = torch.float64)
                    shape = (bars, symbols) if layout == 3 else (bars, symbols, slots)
                    states = torch.arange(math.prod(shape) * 2, device = 'cuda', dtype = torch.float64).reshape(*shape, 2) if layout else None
                    trackers = torch.zeros((*shape, 3), device = 'cuda', dtype = torch.float64) if layout else None
                    result = GPUResult(stats, None, events, states, trackers, history)
                    kwargs = dict(symbols = ('A', 'B'), quote = 'Q', initial_balance = 1000,
                                  quote_precision = 8, simulation_end = times[-1] + 60)
                    actual = build_reports(result, times, **kwargs)
                    # Force only the packing-budget branch; account/report
                    # arithmetic and the reference outputs remain unchanged.
                    with mock.patch.object(torch.cuda, 'mem_get_info', return_value = (0, 0)):
                        host_packed = build_reports(result, times, **kwargs)
                    # Bound only the host transfer layout. Cross both complete
                    # batches and a final remainder without changing CUDA math.
                    bounded = build_reports(result,times,**kwargs,
                        _host_trace_batch_bytes=(17+(5 if layout else 0))*8*257)
                    expected = namespace['build_reports'](result, times, **kwargs)
                    for converted in (actual, host_packed, bounded):
                        for key in ('tradeLogs', 'periodicReports', 'simulationSummary'):
                            self.assertEqual(converted[key], expected[key])
                        self._equal((converted['continuation']['values'], converted['continuation']['times']),
                                    (expected['continuation']['values'], expected['continuation']['times']))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required; no CPU fallback')
class GPUStreamingIVPExactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import types
        from research.core.simulation.gpu.analysis import _HEADER
        project = Path(__file__).resolve().parents[2]
        path = 'src/research/core/simulation/gpu/ivp.py'
        source = subprocess.check_output(['git', 'show', '689a44d:' + path], cwd = project, encoding = 'utf-8')
        cuda = subprocess.check_output(['git', 'show',
            '689a44d:sys/data/common/market-analysis/interpreted_volume_profile/analysis.cu'],
            cwd = project, encoding = 'utf-8')
        module = types.ModuleType('research.core.simulation.gpu._ivp_exact_baseline')
        module.__package__ = 'research.core.simulation.gpu'
        module.__file__ = str(project / path)
        exec(compile(source, module.__file__, 'exec'), vars(module))
        def baseline_kernel(source, name, **kwargs):
            return compile_kernel('typedef double real;\n' + _HEADER + cuda, name, **kwargs)
        module.compile_kernel = baseline_kernel
        cls.reference = module.StreamingIVP

    def _equal_state(self, actual, expected):
        self.assertEqual(actual.processed, expected.processed)
        self.assertEqual(actual._division, expected._division)
        for name in ('previous_profile', 'profile_metadata', 'metadata_state', 'tail'):
            left, right = getattr(actual, name), getattr(expected, name)
            if right is None:
                self.assertIsNone(left)
            else:
                torch.testing.assert_close(left, right, rtol = 0, atol = 0, equal_nan = True)

    def test_gaussian_cache_and_tiled_peaks_preserve_original_fp64(self):
        from research.core.simulation.gpu.ivp import StreamingIVP
        rows = []
        for index in range(273):
            close = (100., 140., 82., 250., 95.)[(index // 17) % 5] + math.sin(index / 3.) * 2
            rows.append([index * 60, index * 60 + 59, close - .2, close + 1, close - 1,
                         close, 10., 7. + index % 9, 700. + index * 2, 3., 300. + index, 1., 0.])
        market = torch.tensor(rows, device = 'cuda', dtype = torch.float64)
        market[0, 7] = float('nan')
        market[51, 4] = float('nan')
        for sigma in (.1, 1., 10.):
            with self.subTest(sigma = sigma):
                parameters = dict(nSamples = 5, gammaFactor = .1, deltaFactor = sigma,
                                  prominence = .01, distance = 2, height = 0.)
                options = dict(precision = 64, device = 'cuda', max_bytes = 8 * 1024 * 1024)
                actual = StreamingIVP(parameters, {'price': 5}, **options)
                expected = self.reference(parameters, {'price': 5}, **options)
                begin = 0
                for end in (1, 4, 13, 149, 273):
                    tables = {'kline': market[begin:end]}
                    preview = actual.advance(tables, commit = False)
                    prior_preview = expected.advance(tables, commit = False)
                    torch.testing.assert_close(preview, prior_preview, rtol = 0, atol = 0, equal_nan = True)
                    self._equal_state(actual, expected)
                    result = actual.advance(tables)
                    prior = expected.advance(tables)
                    torch.testing.assert_close(result, prior, rtol = 0, atol = 0, equal_nan = True)
                    self._equal_state(actual, expected)
                    begin = end


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required; no CPU fallback')
class GPUAccountHistorySplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys
        import types
        from unittest.mock import patch
        project = Path(__file__).resolve().parents[2]
        cls.references = {}
        for revision in ('689a44d','1cdaa0c'):
            # Match gpu's original package depth so ..inference_precision keeps
            # resolving to research.core.simulation.inference_precision.
            package_name = 'research.core.simulation._gpu_revision_' + revision
            package = types.ModuleType(package_name)
            package.__path__ = []
            package.__package__ = package_name
            installed = {package_name:package}
            sys.modules[package_name] = package
            def cleanup(installed=installed):
                for name,module in installed.items():
                    if sys.modules.get(name) is module:
                        del sys.modules[name]
            cls.addClassCleanup(cleanup)
            leaves = ['runtime','precision','strategy_precision','strategies','capability']
            if revision == '1cdaa0c':
                leaves += ['financial_inputs','mixed_strategies']
            for leaf in leaves + ['engine']:
                path = 'src/research/core/simulation/gpu/' + leaf + '.py'
                name = package_name + '.' + leaf
                module = types.ModuleType(name)
                module.__package__ = package_name
                module.__file__ = str(project/path)
                installed[name] = module
                sys.modules[name] = module
                setattr(package,leaf,module)
                source = subprocess.check_output(['git','show',revision+':'+path],cwd=project,encoding='utf-8')
                exec(compile(source,module.__file__,'exec'),vars(module))
            historical = installed[package_name+'.strategies']
            module = installed[package_name+'.engine']
            class PinnedPath(type(Path())):
                def read_text(self,*args,_revision=revision,**kwargs):
                    relative = self.relative_to(project).as_posix()
                    return subprocess.check_output(['git','show',_revision+':'+relative],cwd=project,encoding='utf-8')
            module.Path = PinnedPath
            cls.references[revision] = (module,historical)

    def test_five_symbol_split_and_memory_fallback_match_prior_engine(self):
        from unittest.mock import patch
        from research.core.simulation.gpu import engine
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        from research.core.simulation.gpu.strategies import target_strategy
        closes = (100., 104., 90., 110., 70., 95., 105., 85., 100.)
        symbols, bars = 5, len(closes)
        prices = torch.tensor([[[v,v+2,v-2,v] for v in closes]] * symbols,
                              device = 'cuda', dtype = torch.float64)
        configuration_inputs = [dict(allocation_ratio=1/symbols,isolated=index%2==0,
            leverage=10,fsl_immediate=.05,fsl_close=.03) for index in range(symbols)]
        configurations = [engine.SymbolConfig(**values) for values in configuration_inputs]
        targets = torch.tensor([[[1 if index < 4 else -1, (.4,.8,.2,0.,.7,.3,.9,.1,.5)[index]]
            for index in range(bars)]] * symbols, device = 'cuda', dtype = torch.float64)
        timestamps = torch.arange(bars, device = 'cuda', dtype = torch.float64).view(1,bars,1).expand(symbols,-1,-1)
        compile_current = engine.compile_kernel
        for bits in (32, 64):
            for strategy, analysis, parameters in ((target_strategy(), targets, [[1.]]),
                    (momentum_strategy(), timestamps, [[.015,.15]])):
                options = dict(strategy = strategy, precision = bits, record_events = True)
                baselines = {}
                for revision,(reference_engine,strategies) in self.references.items():
                    reference_strategy = (strategies.target_strategy() if strategy.contract=='target'
                                          else strategies.momentum_strategy())
                    reference_configs = [reference_engine.SymbolConfig(**values) for values in configuration_inputs]
                    baselines[revision] = reference_engine.GPUSimulator().evaluate(prices,analysis,parameters,reference_configs,
                        **dict(options,strategy=reference_strategy))
                expected = baselines['1cdaa0c']
                old = baselines['689a44d']
                # fe6f3a7 changed trade volume accumulation from double to real.
                # Every other observable must still be exactly identical.
                for field in ('positions','events','account_history'):
                    torch.testing.assert_close(getattr(expected,field),getattr(old,field),rtol=0,atol=0,equal_nan=True)
                active=(old.events[...,0]!=0).any(-1)
                for field in ('event_states','event_tracker'):
                    torch.testing.assert_close(getattr(expected,field)[active],getattr(old,field)[active],rtol=0,atol=0,equal_nan=True)
                if bits == 64:
                    torch.testing.assert_close(expected.stats,old.stats,rtol=0,atol=0,equal_nan=True)
                else:
                    import ctypes
                    keep=[index for index in range(len(engine.STAT_FIELDS)) if index!=3]
                    torch.testing.assert_close(expected.stats[:,keep],old.stats[:,keep],rtol=0,atol=0,equal_nan=True)
                    fills=old.fill_events()
                    quantities=[fill['quantity'] for fill in fills]
                    double_volume=0.;float_volume=0.
                    for quantity in quantities:
                        double_volume+=quantity
                        float_volume=ctypes.c_float(float_volume+quantity).value
                    self.assertEqual(old.stats[0,3].item(),double_volume)
                    self.assertEqual(expected.stats[0,3].item(),float_volume)
                    print('FP32 baseline audit',strategy.name,
                        {'689a44d_trade_volume':double_volume,'1cdaa0c_trade_volume':float_volume,
                         'delta':float_volume-double_volume,
                         'liquidation_fill_count':sum(fill['liquidation'] for fill in fills),
                         'accumulation_order':'fill_events chronological symbol/phase order, including liquidations',
                         'existing_change':'fe6f3a7 double -> real accumulation',
                         'positions_prices_quantities_balances_fills_history':'exact',
                         'other_statistics_and_active_trackers':'exact'},flush=True)
                base = engine.event_buffer_bytes(bars, symbols, strategy.state_size, strategy.contract,
                                                 account_snapshots = False)
                complete = engine.event_buffer_bytes(bars, symbols, strategy.state_size, strategy.contract,account_snapshots=True)
                self.assertEqual(complete - base, bars * (symbols * 4 + 2) * 8)
                for mode in ('enabled', 'caller_budget', 'free_memory'):
                    with self.subTest(bits = bits, strategy = strategy.name, mode = mode):
                        names = []
                        def observe(source, name, **kwargs):
                            names.append(name)
                            return compile_current(source, name, **kwargs)
                        arguments = dict(options)
                        if mode == 'caller_budget':
                            arguments['_account_snapshot_max_bytes'] = 0
                        with patch.object(engine, 'compile_kernel', side_effect = observe):
                            if mode == 'free_memory':
                                # Event trace fits; required account snapshots do not.
                                with patch.object(torch.cuda,'mem_get_info',return_value=(int(base/.8)+1,1<<30)):
                                    with self.assertRaisesRegex(MemoryError,'account snapshots'):
                                        engine.GPUSimulator().evaluate(prices,analysis,parameters,configurations,**arguments)
                                continue
                            if mode == 'caller_budget':
                                with self.assertRaisesRegex(MemoryError,'account snapshots'):
                                    engine.GPUSimulator().evaluate(prices,analysis,parameters,configurations,**arguments)
                                continue
                            actual=engine.GPUSimulator().evaluate(prices,analysis,parameters,configurations,**arguments)
                        self.assertIn('finish_account_history',names)
                        for field in ('stats', 'positions', 'events', 'account_history'):
                            torch.testing.assert_close(getattr(actual, field), getattr(expected, field),
                                                       rtol = 0, atol = 0, equal_nan = True)
                        active = (actual.events[...,0] != 0).any(-1)
                        for field in ('event_states', 'event_tracker'):
                            torch.testing.assert_close(getattr(actual, field)[active], getattr(expected, field)[active],
                                                       rtol = 0, atol = 0, equal_nan = True)
