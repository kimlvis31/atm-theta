"""Opt-in offline PATHFINDER shared-wallet replay; run via tests/run_tests.py.

CPU decisions and execution use the existing Theta implementation. GPU checks
restart the actual FP64 evaluator at each prefix; no reference signals replace
either strategy. The shared data helper queries the configured market-data DB
through a read-only connection. Simulation transport stays in memory; this test
does not place live orders, export or save market/account data.
Set ATM_PORTFOLIO_PATH_REPEATS to time paired FP32 and FP64 three-symbol
runs of the same single parameter set after the final parity checkpoint.
"""
from collections import deque
from dataclasses import replace
import os
from pathlib import Path
import statistics
import time
import unittest


_PROJECT = Path(__file__).resolve().parents[2]
_KEYS = ('CLOSED_5', 'CLOSED_0', 'KLINE_CLOSEPRICE', '5_MST_0_MST', '0_STS_S')
_INITIAL = 100000.0


@unittest.skipUnless(os.environ.get('ATM_PORTFOLIO_TEST') == 'confirm',
                     'Set ATM_PORTFOLIO_TEST=confirm for offline portfolio replay')
class GPUPortfolioPathfinder(unittest.TestCase):
    def _time_replays(self, engine, strategy, symbols, configs, prices, analysis,
                      params, repeats, fp64_result):
        import torch
        self.assertEqual(params.shape[0], 1)
        device = prices.device
        inputs = {32: (prices.float(), analysis.float(), params.float()),
                  64: (prices, analysis, params)}

        def replay(precision):
            return engine.evaluate(*inputs[precision], configs, initial_balance=_INITIAL,
                                   strategy=strategy, precision=precision)

        # Prepare both kernels before timing and alternate which precision goes first.
        reference = {precision: replay(precision) for precision in inputs}
        self.assertTrue(torch.equal(reference[64].stats, fp64_result.stats))
        self.assertTrue(torch.equal(reference[64].positions, fp64_result.positions))
        samples = {32: [], 64: []}
        for index in range(repeats):
            for precision in ((64, 32) if index % 2 else (32, 64)):
                torch.cuda.synchronize(device)
                started = time.perf_counter_ns()
                result = replay(precision)
                torch.cuda.synchronize(device)
                samples[precision].append((time.perf_counter_ns()-started)/1e6)
                self.assertTrue(torch.equal(result.stats, reference[precision].stats))
                self.assertTrue(torch.equal(result.positions, reference[precision].positions))
                del result
        for precision, durations in samples.items():
            result = reference[precision]
            print('THETA_PORTFOLIO_PATHFINDER_TIMING', dict(
                symbols=symbols, bars=prices.shape[1], precision=precision, candidates=1,
                repeats=repeats, mean_ms=statistics.mean(durations),
                median_ms=statistics.median(durations), samples_ms=durations,
                trade_count=int(result.field('trade_count').item()),
                wallet_balance=result.field('wallet_balance').item()), flush=True)

    def test_fp64_pathfinder_shared_wallet_prefixes(self):
        import numpy as np
        import torch
        from gpu_portfolio_data import inputs, load_portfolio
        from test_gpu_portfolio_parity import (advance_cpu, create_cpu, compare_trace,
                                                evaluate_cpu, snapshot_cpu)
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.strategies import pathfinder_strategy

        if not torch.cuda.is_available():
            self.skipTest('Actual CUDA evaluation is required; no CPU fallback')
        bars = int(os.environ.get('ATM_PORTFOLIO_PATH_BARS', '10080'))
        repeats = int(os.environ.get('ATM_PORTFOLIO_PATH_REPEATS', '0'))
        self.assertGreaterEqual(repeats, 0)
        self.assertGreaterEqual(bars, 2)
        symbols, times, prices, configs = load_portfolio(bars)
        self.assertEqual(tuple(symbols), ('BTCUSDT', 'ETHUSDT', 'XRPUSDT'))
        self.assertEqual(times.shape, (bars,))
        self.assertEqual(prices.shape, (3, bars, 4))
        self.assertEqual(times.dtype, np.dtype('int64'))
        self.assertEqual(prices.dtype, np.dtype('float64'))
        self.assertTrue(np.all(np.diff(times) == 60), 'One-minute aligned data required')
        self.assertEqual(len(configs), 3)

        # The public evaluator requires at least two bars. The first CPU bar
        # is checked against its initial state, then prefixes 2..128 are run.
        checkpoints = set(range(2, min(128, bars) + 1))
        checkpoints.update(range(60, bars + 1, 60))
        checkpoints.add(bars)
        engine = GPUSimulator()
        strategy = pathfinder_strategy(_PROJECT)
        failures = []
        for count in (1, 2, 3):
            selected = tuple(symbols[:count])
            selected_prices = np.ascontiguousarray(prices[:count])
            selected_configs = [replace(c, allocation_ratio=1.0/count)
                                for c in configs[:count]]
            for config in selected_configs:
                self.assertTrue(config.isolated)
                self.assertEqual(config.leverage, 1)
                self.assertEqual(config.order_type, 'MARKET')
                self.assertIsNone(config.fsl_immediate)
                self.assertIsNone(config.fsl_close)
            analysis, params = inputs('pathfinder', selected, times, selected_prices)
            self.assertEqual(analysis.shape, (count, bars, 5))
            self.assertEqual(params.shape, (count, 24))
            self.assertEqual(analysis.dtype, np.dtype('float64'))
            self.assertEqual(params.dtype, np.dtype('float64'))
            sim = create_cpu(selected, times, selected_configs,
                             tef_function='PATHFINDER', tef_params=params)
            self.assertEqual(sim.getStatus(), 'PROCESSING')
            self.assertEqual(sim._Simulation__assets['USDT']['walletBalance'], _INITIAL)
            device_prices = torch.as_tensor(selected_prices, device='cuda', dtype=torch.float64)
            device_analysis = torch.as_tensor(analysis, device='cuda', dtype=torch.float64)
            device_params = torch.as_tensor(params[None], device='cuda', dtype=torch.float64)
            fields = ('trade_count', 'wallet_balance', *selected)
            mismatch_counts = np.zeros(count+2, dtype=np.int64)
            path = np.empty((bars,count+2),dtype=np.float64)
            maximum = np.zeros(count+2, dtype=np.float64)
            mismatch_checkpoints = 0
            checked = 0
            first_mismatch = None
            final_cpu = final_gpu = None
            recent_cpu = deque(maxlen=61)
            previous_checkpoint = 1
            diagnostic_done = False
            diagnostic_after = None

            def run_prefix(length):
                return engine.evaluate(device_prices[:, :length],
                    device_analysis[:, :length], device_params, selected_configs,
                    initial_balance=_INITIAL, strategy=strategy, precision=64)

            def gpu_summary(result):
                return np.asarray([result.field('trade_count').item(),
                    result.field('wallet_balance').item(),
                    *result.positions[0, :, 0].cpu().tolist()], dtype=np.float64)

            def significant(expected, actual):
                return (expected[0] != actual[0] or
                    not np.isfinite(expected[1]-actual[1]) or
                    abs(expected[1]-actual[1]) > 1e-8 or
                    np.any(expected[2:] != actual[2:]))

            def print_detail(index, label, result=None):
                record = next(record for record in recent_cpu if record['bar'] == index)
                if result is None and index >= 1:
                    result = run_prefix(index+1)
                gpu = (dict(summary=[0, _INITIAL, *([0.0]*count)],
                            note='Initial bar; public GPU evaluator requires two bars')
                       if result is None else dict(summary=gpu_summary(result).tolist(),
                            position_fields=('quantity', 'entry_price', 'isolated_wallet',
                                'allocated_balance', 'stop_side', 'stop_hold', 'direction', 'target'),
                            positions=result.positions[0].cpu().tolist(),
                            stats=result.stats[0].cpu().tolist()))
                print('THETA_PORTFOLIO_PATHFINDER_DETAIL', dict(symbols=selected,
                    label=label, bar=index, prefix=index+1, timestamp=int(times[index]),
                    cpu=record, gpu=gpu,
                    previous_ohlc=selected_prices[:, index-1].tolist() if index else None,
                    current_ohlc=selected_prices[:, index].tolist()), flush=True)

            for i, timestamp in enumerate(times):
                timestamp = int(timestamp)
                advance_cpu(sim, selected, timestamp, selected_prices[:, i])
                expected = np.asarray(snapshot_cpu(sim, selected), dtype=np.float64)
                path[i] = expected
                recent_cpu.append(dict(bar=i, timestamp=timestamp, summary=expected.tolist(),
                    wallet=float(sim._Simulation__assets['USDT']['walletBalance']),
                    positions={symbol: {key: sim._Simulation__positions[symbol][key]
                        for key in ('quantity', 'entryPrice', 'allocatedBalance',
                                    'isolatedWalletBalance')}
                        for symbol in selected}))
                self.assertEqual(expected.shape, (count+2,))
                if i == 0:
                    np.testing.assert_array_equal(expected, [0, _INITIAL, *([0.0]*count)])
                prefix = i+1
                if diagnostic_after == i:
                    print_detail(i, 'after_first_significant_difference')
                    diagnostic_after = None
                if prefix in checkpoints:
                    result = run_prefix(prefix)
                    actual = gpu_summary(result)
                    unequal = expected != actual
                    difference = np.abs(expected-actual)
                    difference[~np.isfinite(difference)] = np.inf
                    maximum = np.maximum(maximum, difference)
                    mismatch_counts += unequal
                    checked += 1
                    if unequal.any():
                        mismatch_checkpoints += 1
                        if first_mismatch is None:
                            first_mismatch = dict(prefix=prefix, timestamp=timestamp,
                                fields=[fields[j] for j in np.flatnonzero(unequal)],
                                cpu=expected.tolist(), gpu=actual.tolist())
                    if prefix == bars:
                        final_cpu, final_gpu = expected.tolist(), actual.tolist()
                        if count == 3 and repeats:
                            self._time_replays(engine, strategy, selected, selected_configs,
                                               device_prices, device_analysis, device_params,
                                               repeats, result)
                    if not diagnostic_done and significant(expected, actual):
                        diagnostic_done = True
                        records = {record['bar']: record for record in recent_cpu}
                        for length in range(max(2, previous_checkpoint+1), prefix+1):
                            detail_result = result if length == prefix else run_prefix(length)
                            detail_expected = np.asarray(records[length-1]['summary'], dtype=np.float64)
                            detail_actual = gpu_summary(detail_result)
                            if significant(detail_expected, detail_actual):
                                index = length-1
                                print('THETA_PORTFOLIO_PATHFINDER_REFINED_FIRST',
                                    dict(symbols=selected, previous_checkpoint=previous_checkpoint,
                                         checkpoint=prefix, first_prefix=length,
                                         timestamp=int(times[index]),
                                         cpu=detail_expected.tolist(), gpu=detail_actual.tolist()),
                                    flush=True)
                                if index > 0:
                                    print_detail(index-1, 'before_first_significant_difference')
                                print_detail(index, 'first_significant_difference', detail_result)
                                if index+1 <= i:
                                    print_detail(index+1, 'after_first_significant_difference')
                                elif index+1 < bars:
                                    diagnostic_after = index+1
                                else:
                                    print('THETA_PORTFOLIO_PATHFINDER_DETAIL',
                                        dict(symbols=selected, label='after_unavailable_at_final_bar'),
                                        flush=True)
                                break
                    previous_checkpoint = prefix
                # Use the actual Python TEF strategy after executing this bar,
                # just as the production CPU queues orders for the next bar.
                values = {symbol: dict(zip(_KEYS,
                    (None if np.isnan(value) else float(value)
                     for value in analysis[j, i])))
                    for j, symbol in enumerate(selected)}
                evaluate_cpu(sim, timestamp, values)
            print('THETA_PORTFOLIO_PATHFINDER', dict(symbols=selected, bars=bars,
                precision=64, checkpoints=checked,
                mismatch_checkpoints=mismatch_checkpoints,
                mismatch_counts=dict(zip(fields, mismatch_counts.tolist())),
                maximum_absolute_difference=dict(zip(fields, maximum.tolist())),
                first_mismatch=first_mismatch, final_cpu=final_cpu, final_gpu=final_gpu),
                flush=True)
            with self.subTest(symbols=selected):
                compare_trace(self,engine,(device_prices,device_analysis,device_params),
                              selected_configs,strategy,path,sim,selected)
            if mismatch_checkpoints:
                failures.append(dict(symbols=selected, mismatches=mismatch_checkpoints,
                                     first=first_mismatch))
        self.assertFalse(failures, f'FP64 portfolio PATHFINDER mismatches: {failures}')
