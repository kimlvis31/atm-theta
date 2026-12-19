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
                    bars, symbols, slots = 257, 2, 3
                    times = tuple(3540 + t * 60 for t in range(bars))
                    history = torch.tensor([[1000., 1000., float('nan'), float('nan')]] * bars,
                                           device = 'cuda', dtype = torch.float64)
                    events = torch.zeros((bars, symbols, slots, 17), device = 'cuda', dtype = torch.float64)
                    if not empty:
                        for t, symbol, slot in ((1, 0, 0), (1, 0, 2), (255, 1, 1), (256, 1, 2)):
                            events[t, symbol, slot] = torch.tensor(
                                [1,t,symbol,slot,1,100,.1,0,0,0,0,0,.1,100,1000,0,float('nan')],
                                device = 'cuda', dtype = torch.float64)
                    count = 0 if empty else 4
                    stats = torch.tensor([[1000,1000,count,0,0,0,0,0,0,0]], device = 'cuda', dtype = torch.float64)
                    shape = (bars, symbols) if layout == 3 else (bars, symbols, slots)
                    states = torch.arange(math.prod(shape) * 2, device = 'cuda', dtype = torch.float64).reshape(*shape, 2) if layout else None
                    trackers = torch.zeros((*shape, 3), device = 'cuda', dtype = torch.float64) if layout else None
                    result = GPUResult(stats, None, events, states, trackers, history)
                    kwargs = dict(symbols = ('A', 'B'), quote = 'Q', initial_balance = 1000,
                                  quote_precision = 8, simulation_end = times[-1] + 60)
                    actual = build_reports(result, times, **kwargs)
                    expected = namespace['build_reports'](result, times, **kwargs)
                    for key in ('tradeLogs', 'periodicReports', 'simulationSummary'):
                        self.assertEqual(actual[key], expected[key])
                    self._equal((actual['continuation']['values'], actual['continuation']['times']),
                                (expected['continuation']['values'], expected['continuation']['times']))
