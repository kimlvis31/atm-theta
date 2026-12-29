"""Run the existing offline AB/BA workloads with the real collector on or off.

Set ATM_DIAGNOSTICS_PERF=ON or OFF and ATM_NO_TRADE_BENCHMARK,
ATM_TM_CHECKPOINT_COMPARE to 1.
Run this module alone using tests/run_tests.py. No live subscription or order.

ATM_DIAGNOSTICS_PERF=KEY runs a fixed, offline producer and storage/read
workload. Run the same file in each revision; JSON rows identify the workload,
API, repetition, observation count, capacity loss and timing. No timing threshold
is asserted. The pipeline uses an acknowledged memory transport, not collector
IPC or hardware sampling; its timings include real producer flush, Storage,
archive finalization, inspect, indexed series reads and functional verification.
"""
import json
from contextlib import closing
import os
from pathlib import Path
import tempfile
import time
import unittest
import psutil
import shutil
import subprocess
import queue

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
        from common.logs.archive import Archive, open_text, paths_for
        import sqlite3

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
            self.assertFalse(store.warnings, data)
            self.assertFalse(store.series.warnings, data)
            self.assertIsNone(runtime.writer.warning, data)
            self.assertIsNone(store.archive.warning, data)
            self.assertIsNone(runtime.archive.warning, data)

            # Shutdown can intentionally defer compression. Resume the real
            # archive outside the workload measurements and require its sealed
            # backlog to finish before validating persisted records.
            resumed = Archive(root, 'live')
            try:
                deadline = time.monotonic() + 20
                pending = None
                while time.monotonic() < deadline:
                    self.assertIsNone(resumed.warning)
                    self.assertTrue(resumed.status()['running'])
                    with closing(sqlite3.connect(resumed.database)) as db:
                        pending = db.execute('SELECT COUNT(*) FROM files WHERE state IN (?,?)',
                                             ('sealed', 'working')).fetchone()[0]
                    if resumed.status()['ready'] and pending == 0:
                        break
                    time.sleep(.01)
                self.assertEqual(pending, 0, resumed.status())
                self.assertTrue(resumed.status()['ready'], resumed.status())
            finally:
                stopped = resumed.close(timeout_s=5)
            self.assertTrue(stopped, resumed.warning)
            self.assertIsNone(resumed.warning)
            core = root/'logs/live/core'
            compressedCore = list(core.glob('*.log.zst'))
            compressedDiagnostics = list(store.directory.glob('*.jsonl.zst'))
            self.assertTrue(compressedCore, 'No core log was actually compressed')
            self.assertTrue(compressedDiagnostics, 'No diagnostic log was actually compressed')
            records = []
            for path in paths_for(core, '*.log'):
                with open_text(path) as stream:
                    records.extend(json.loads(line) for line in stream)
            self.assertEqual(len(records), 6000)
            self.assertEqual(sorted(row['writerOrder'] for row in records), list(range(1, 6001)))
            self.assertEqual(sum(row['level'] == 'WARNING' for row in records), 334)
            report = diagnostics.inspect(root, 'live')
            self.assertFalse(report['errors'], report['errors'])
            self.assertEqual(report['health']['storageDropped'], 0)
            self.assertTrue(report['runs'])
            self.assertTrue(all(not run.get('warnings') for run in report['runs']), report['runs'])
            print(json.dumps({'archiveVerification': 'complete',
                              'compressedCoreFiles': len(compressedCore),
                              'compressedDiagnosticFiles': len(compressedDiagnostics),
                              'coreRecordsRead': len(records),
                              'nativeIdentityBits': {'device': compressedCore[0].stat().st_dev.bit_length(),
                                                     'inode': compressedCore[0].stat().st_ino.bit_length()}}))


class KeyWorkload(unittest.TestCase):
    """Repeatable high-cardinality TM instrumentation; no business work changes."""

    rounds = 40
    names = tuple('tm.synthetic_stage_' + str(index) + '_ms' for index in range(48))

    @staticmethod
    def canonical(rows):
        return {(row['name'], tuple(sorted(row['tags'].items()))):
                tuple(row[key] for key in ('count', 'sum', 'min', 'max', 'first', 'last'))
                for row in rows}

    @staticmethod
    def merge(packets):
        metrics = {}
        for packet in packets:
            for row in packet.get('metrics', []):
                key = row['name'], tuple(sorted(row['tags'].items()))
                if key not in metrics:
                    metrics[key] = dict(row)
                else:
                    target = metrics[key]
                    target['count'] += row['count']
                    target['sum'] += row['sum']
                    target['min'] = min(target['min'], row['min'])
                    target['max'] = max(target['max'], row['max'])
                    target['last'] = row['last']
        return list(metrics.values())

    def workload(self, api, symbols):
        from common.diagnostics import producer
        # Alternate tag insertion order while preserving exactly the same
        # public identity and declared TM tag schema.
        contexts = [[dict(symbol='TEST' + str(index) + 'USDT', stage='strategy',
                          worker=index % 3) for index in range(symbols)]]
        contexts.append([dict(reversed(tuple(tags.items()))) for tags in contexts[0]])
        values = tuple(float(index % 7 + 1) for index in range(len(self.names)))
        batches = [(self.names[index:index+8], values[index:index+8])
                   for index in range(0, len(self.names), 8)]
        for repeat in range(self.rounds):
            for tags in contexts[repeat % 2]:
                if api == 'observe':
                    for name, value in zip(self.names, values):
                        producer.observe(name, value, **tags)
                else:
                    for names, batch in batches:
                        producer.observe_many(names, batch, **tags)

    def capture(self, api, symbols):
        from common.diagnostics import producer
        from test_diagnostics import _channel
        channel = _channel()
        # Same bounded queue contract as the collector transport. Only final
        # packets receive an in-memory ACK; actual disk persistence is measured
        # separately by the pipeline phase below.
        pending = queue.Queue(maxsize=channel.settings['queueSize'])

        class Transport:
            def put_nowait(self, packet):
                pending.put_nowait(packet)

            def put(self, packet, timeout=None):
                pending.put(packet, timeout=timeout)
                if packet.get('final'):
                    channel.saved[packet['slot']] = packet['sequence']
                    channel.received[packet['slot']] = packet['sequence']

            def cancel_join_thread(self):
                pass

        channel.queue = Transport()
        current = producer._Producer(channel, 'TRADEMANAGER')
        previous, producer._producer = producer._producer, current
        try:
            started, cpu = time.perf_counter(), time.process_time()
            self.workload(api, symbols)
            measured = {'producerSeconds': time.perf_counter() - started,
                        'producerCpuSeconds': time.process_time() - cpu}
            self.assertTrue(current.close())
        finally:
            producer._producer = previous
            if not current.closed:
                current.close()
        packets = []
        while not pending.empty():
            packets.append(pending.get_nowait())
        summaries = [packet for packet in packets if packet['kind'] == 'summary']
        rows = self.merge(summaries)
        expected = {}
        for symbol in range(symbols):
            for index, name in enumerate(self.names):
                tags = {'symbol': 'TEST' + str(symbol) + 'USDT', 'stage': 'strategy', 'worker': symbol % 3}
                value = float(index % 7 + 1)
                expected[(name, tuple(sorted(tags.items())))] = (
                    self.rounds, value * self.rounds, value, value, value, value)
        observations = symbols * len(self.names) * self.rounds
        actual = self.canonical(rows)
        loss = sum(packet['dropped'] for packet in summaries)
        reasons = {reason: sum(packet['dropReasons'][reason] for packet in summaries)
                   for reason in summaries[-1]['dropReasons']}
        self.assertEqual(sum(reasons.values()), loss)
        self.assertEqual(reasons['transport'], 0)
        self.assertEqual(actual, expected)
        self.assertEqual(loss, 0)
        self.assertEqual(sum(row['count'] for row in rows), observations)
        measured.update(observations=observations, retainedSeries=len(rows),
                        summaryPackets=len(summaries), dropped=loss, dropReasons=reasons,
                        producerNsPerObservation=measured['producerSeconds'] * 1e9 / observations)
        return packets, rows, measured

    def test_key_producer_and_pipeline(self):
        import datetime
        from common.diagnostics import series
        from common.diagnostics.storage import Storage
        from common.diagnostics.settings import defaultSettings

        for symbols in (25, 51):
            for api in ('observe', 'observe_many'):
                # Warm up code paths without including it in the reported pairs.
                self.capture(api, symbols)
                for repeat in range(2):
                    packets, rows, measured = self.capture(api, symbols)
                    print(json.dumps({'benchmark': 'diagnostics_key', 'phase': 'producer',
                                      'symbols': symbols, 'api': api, 'repeat': repeat,
                                      **measured}, sort_keys=True))
                with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='diagnostics-perf-') as directory:
                    root = Path(directory)
                    started, cpu = time.perf_counter(), time.process_time()
                    packets, rows, measured = self.capture(api, symbols)
                    run = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ-abcdef012345')
                    store = Storage(root, 'live', run, defaultSettings())
                    try:
                        for packet in packets:
                            self.assertTrue(store.write(packet))
                    finally:
                        store.finish()
                    writeSeconds = time.perf_counter() - started
                    readStarted = time.perf_counter()
                    report = diagnostics.inspect(root, 'live')
                    numeric = series.query(root, 'live', min(packet.get('start', packet['utc']) for packet in packets) - 60,
                                           max(packet['utc'] for packet in packets) + 60, process='TRADEMANAGER')
                    summary = lambda metrics: {(row['name'], tuple(sorted(row['tags'].items()))):
                                               (row['count'], row['sum'], row['max']) for row in metrics}
                    self.assertEqual(summary(report['metrics']), summary(rows))
                    self.assertEqual(numeric['status'], 'available')
                    self.assertEqual(len(numeric['series']), len(rows))
                    self.assertEqual(sum(point['count'] for row in numeric['series'] for point in row['points']),
                                     measured['observations'] - measured['dropped'])
                    self.assertEqual(store.dropped, 0)
                    self.assertFalse(store.warnings)
                    print(json.dumps({'benchmark': 'diagnostics_key', 'phase': 'pipeline',
                                      'symbols': symbols, 'api': api, **measured,
                                      'writeIncludingProducerSeconds': writeSeconds,
                                      'readSeconds': time.perf_counter() - readStarted,
                                      'pipelineSeconds': time.perf_counter() - started,
                                      'pipelineCpuSeconds': time.process_time() - cpu,
                                      'fileBytes': sum(path.stat().st_size for path in root.rglob('*') if path.is_file()),
                                      'storageDropped': store.dropped,
                                      'seriesRead': len(numeric['series'])}, sort_keys=True))


def load_tests(loader, tests, pattern):
    if os.environ.get('ATM_DIAGNOSTICS_PERF') == 'KEY':
        return loader.loadTestsFromTestCase(KeyWorkload)
    if os.environ.get('ATM_DIAGNOSTICS_PERF') == 'STORAGE':
        return loader.loadTestsFromTestCase(StorageWorkload)
    if os.environ.get('ATM_DIAGNOSTICS_PERF') not in ('OFF', 'ON'):
        return unittest.TestSuite()
    if os.environ.get('ATM_DIAGNOSTICS_PROFILE') == '1':
        return unittest.TestSuite([DiagnosticsComparison([DiagnosticsProfile('test_pipeline_profile')])])
    if any(os.environ.get(name) != '1' for name in
           ('ATM_NO_TRADE_BENCHMARK', 'ATM_TM_CHECKPOINT_COMPARE')):
        raise ValueError('Enable all three offline benchmark workloads')
    from test_live_no_trade_speed import NoTradeSpeedTests
    from test_strategy_integration import StrategyIntegrationTests
    # run_tests.py adds each child of the loaded suite to its common suite.
    # Keep the collector lifetime around both cases, even after that step.
    return unittest.TestSuite([DiagnosticsComparison([
        NoTradeSpeedTests('test_paired_real_functions_50_symbols'),
        StrategyIntegrationTests('testOfflineTMCheckpointComparison')])])
