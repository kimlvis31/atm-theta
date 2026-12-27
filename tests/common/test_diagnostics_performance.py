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


class StorageWorkload(unittest.TestCase):
    """One minute of synthetic Live traffic replayed without sleeping.

    Exercise the real writer, collector storage, rotation and shutdown. CPU
    includes constructing the input, writing, closing and verifying archives.
    Neither the wall time nor the traffic rate measures business latency.
    """
    def test_storage_cost(self):
        import datetime
        from common.logs.writer import CoreLogRuntime
        from common.diagnostics.storage import Storage
        from common.diagnostics.settings import defaultSettings

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='storage-perf-') as directory:
            root = Path(directory)
            process = psutil.Process()
            initial = _usage(process)
            io = process.io_counters()
            started = time.perf_counter()
            utc = time.time() - 60
            run = datetime.datetime.fromtimestamp(utc, datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ-abcdef012345')
            store = Storage(root, 'live', run, defaultSettings())
            runtime = CoreLogRuntime(root, 'live', {'maxFileSize_MB': 1, 'queueSize': 10000}).start()
            peak = initial['rss_MiB']
            try:
                for index in range(6000):
                    stamp = datetime.datetime.fromtimestamp(utc + index / 100, datetime.timezone.utc).isoformat()
                    message = f'Order result for synthetic symbol {index % 51}, sequence {index}, elapsed {index % 80} ms.'
                    runtime.queue.put({'level': 'WARNING' if index % 18 == 0 else 'INFO',
                                       'message': message, 'styled': message + '\n', 'timestamp': stamp,
                                       'process': 'TRADEMANAGER', 'pid': 1, 'module': 'synthetic.accounts'})
                for index in range(15):
                    rows = [{'name': f'work_{j//51}_ms', 'tags': {'symbol': f'TEST{j%51}USDT'},
                             'count': 10, 'sum': 50., 'avg': 5., 'min': 1., 'max': 9., 'first': 1., 'last': 3.,
                             'p95': 9., 'p99': 9., 'maxUtc': utc + 20, 'sampleCount': 10}
                            for j in range(75)]
                    self.assertTrue(store.write({'kind': 'summary', 'process': 'P' + str(index), 'utc': utc + 60,
                                                  'start': utc, 'elapsed_s': 60., 'instance': str(index),
                                                  'metrics': rows, 'events': [], 'dropped': 0}))
                    peak = max(peak, _usage(process)['rss_MiB'])
                for i in (30, 60):
                    self.assertTrue(store.write({'kind': 'resource', 'utc': utc + i, 'system': {'cpuPercent': 10.},
                                                  'gpus': [], 'processes': [{'process': 'P' + str(j),
                                                   'rssBytes': 1024000, 'cpuPercent': 3.} for j in range(15)]}))
            finally:
                store.finish()
                drained = runtime.shutdown()
            self.assertTrue(drained)
            self.assertIsNone(runtime.writer.failure)
            self.assertEqual((store.dropped, runtime.dropped.value), (0, 0))
            usage = _usage(process)
            data = {'storageSeconds': time.perf_counter() - started,
                    'cpuSeconds': usage['cpu_s'] - initial['cpu_s'],
                    'sampledRssDeltaMiB': max(peak, usage['rss_MiB']) - initial['rss_MiB'],
                    'writeBytes': process.io_counters().write_bytes - io.write_bytes,
                    'fileBytes': sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
                    'compressedFiles': len(list(root.rglob('*.zst'))),
                    'warnings': sorted(store.warnings), 'loggerWarning': runtime.writer.warning}
            print(json.dumps(data))


def load_tests(loader, tests, pattern):
    if os.environ.get('ATM_DIAGNOSTICS_PERF') == 'STORAGE':
        return loader.loadTestsFromTestCase(StorageWorkload)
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
