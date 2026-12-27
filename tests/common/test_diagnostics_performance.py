"""Run the existing offline AB/BA workloads with the real collector on or off.

Set ATM_DIAGNOSTICS_PERF=ON or OFF and ATM_NO_TRADE_BENCHMARK,
ATM_MEASUREMENT_BENCHMARK, ATM_TM_CHECKPOINT_COMPARE to 1.
Run this module alone using tests/run_tests.py. No live subscription or order.
"""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
import psutil
import shutil
import subprocess

from common import diagnostics


def _usage(process):
    with process.oneshot():
        cpu = process.cpu_times()
        return {'cpu_s': cpu.user + cpu.system, 'rss_MiB': process.memory_info().rss / 1048576}


def _device():
    tool = shutil.which('nvidia-smi')
    if tool:
        try:
            row = subprocess.check_output([tool, '--query-gpu=utilization.gpu,memory.used',
                                           '--format=csv,noheader,nounits'], text=True, timeout=3)
            return [list(map(int, line.split(','))) for line in row.splitlines()]
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return None


class DiagnosticsComparison(unittest.TestSuite):
    def run(self, result, debug = False):
        mode = os.environ['ATM_DIAGNOSTICS_PERF']
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='diagnostics-perf-') as directory:
            root = Path(directory)
            controller = diagnostics.start(root, 'live', {'enabled': mode == 'ON'})
            try:
                deadline = time.monotonic() + 12
                while mode == 'ON' and not diagnostics.enabled() and time.monotonic() < deadline:
                    time.sleep(.025)
                if diagnostics.enabled() != (mode == 'ON'):
                    raise RuntimeError('Collector state does not match requested mode')
                # Outside the timed pairs. GPU counters include unrelated work on the host.
                worker = psutil.Process()
                collector = psutil.Process(controller.process.pid) if controller.process else None
                gpu = _device()
                initial = _usage(worker)
                child = _usage(collector) if collector else None
                started = time.perf_counter()
                super().run(result, debug)
                elapsed = time.perf_counter() - started
                usage = dict(elapsed_s=elapsed, worker=[initial, _usage(worker)],
                             collector=[child, _usage(collector)] if collector else None,
                             devicePercentAndMiB=[gpu, _device()])
            finally:
                if not controller.close():
                    raise RuntimeError('Final records were not confirmed saved')
            report = diagnostics.inspect(root, 'live')
            print(json.dumps({'diagnostics': mode, 'health': report['health'],
                              'usage': usage,
                              'producerPackets': sum(controller.channel.received) if controller.channel else 0,
                              'series': len(report['metrics']), 'resources': len(report['resources']),
                              'bytes': sum(p.stat().st_size for p in root.rglob('*') if p.is_file())}))
            if mode == 'ON' and not report['metrics']:
                raise AssertionError('No diagnostic data collected')
        return result


class DiagnosticsProfile(unittest.TestCase):
    def test_pipeline_profile(self):
        """Locate overhead separately from the non-profiled acceptance runs."""
        import cProfile
        import pstats
        from test_live_no_trade_speed import CURRENT, baseline_modules, full_workload
        for name, modules in (('baseline', baseline_modules()), ('current', CURRENT)):
            profile = cProfile.Profile()
            profile.runcall(full_workload, modules)
            rows = sorted(((round(stats[2]*1000, 2), round(stats[3]*1000, 2), stats[1],
                            Path(filename).name, method)
                           for (filename, _, method), stats in pstats.Stats(profile).stats.items()
                           if stats[2] > .0003), reverse=True)
            print(json.dumps({'profile': name, 'rows': rows[:200]}))


def load_tests(loader, tests, pattern):
    if os.environ.get('ATM_DIAGNOSTICS_PERF') not in ('OFF', 'ON'):
        return unittest.TestSuite()
    if os.environ.get('ATM_DIAGNOSTICS_PROFILE') == '1':
        return unittest.TestSuite([DiagnosticsComparison([DiagnosticsProfile('test_pipeline_profile')])])
    if any(os.environ.get(name) != '1' for name in
           ('ATM_NO_TRADE_BENCHMARK', 'ATM_MEASUREMENT_BENCHMARK', 'ATM_TM_CHECKPOINT_COMPARE')):
        raise ValueError('Enable all three offline benchmark workloads')
    from test_live_no_trade_speed import NoTradeSpeedTests
    from test_live_two_symbol_measurement import MeasurementPairedTimingTests
    from test_strategy_integration import StrategyIntegrationTests
    # run_tests.py adds each child of the loaded suite to its common suite.
    # Keep the collector lifetime around all three cases, even after that step.
    return unittest.TestSuite([DiagnosticsComparison([
        NoTradeSpeedTests('test_paired_real_functions_50_symbols'),
        MeasurementPairedTimingTests('test_paired_measurement_timing'),
        StrategyIntegrationTests('testOfflineTMCheckpointComparison')])])
