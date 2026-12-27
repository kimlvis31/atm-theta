"""Diagnostics isolation, bounds, storage ownership, and real spawn lifecycle.

All filesystem fixtures use the user-approved test-only temporary directory
under tests/common; no project configuration, account, or network is touched.
"""
from contextlib import nullcontext
import io
import json
import multiprocessing
from pathlib import Path
import queue
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from common import diagnostics, program_config
from common.diagnostics import producer, runtime, sampler, storage
from common.diagnostics.settings import defaultSettings, normalize


def _childObserve(channel):
    from common import diagnostics
    diagnostics.attach(channel, 'SPAWN_TEST')
    for value in (2, 4, 6):
        diagnostics.observe('analysis.elapsed_ms', value, trace = diagnostics.trace_id('BTCUSDT', 1),
                            symbol = 'BTCUSDT', account = 'must_not_record')
    if not diagnostics.detach():
        raise RuntimeError('final diagnostics not confirmed')


class _Value:
    def __init__(self, value = 0):
        self.value = value

    def get_lock(self):
        return nullcontext()


class _MemoryQueue:
    def __init__(self):
        self.packets = []
        self.full = False
        self.cancelled = False
        self.channel = None

    def put_nowait(self, packet):
        if self.full:
            raise queue.Full
        self.packets.append(packet)

    def put(self, packet, timeout = None):
        self.put_nowait(packet)
        if packet.get('final'):
            self.channel.saved[packet['slot']] = packet['sequence']
            self.channel.received[packet['slot']] = packet['sequence']

    def cancel_join_thread(self):
        self.cancelled = True


def _channel(settings = None):
    value = SimpleNamespace(settings = normalize(settings), queue = _MemoryQueue(),
                            slots = _Value(), attachFailures = _Value(), state = _Value(1),
                            inUse = [0] * 256, received = [0] * 256,
                            saved = [0] * 256, unsaved = [0] * 256)
    value.queue.channel = value
    return value


class DiagnosticsUnitTests(unittest.TestCase):
    def setUp(self):
        self.oldProducer = producer._producer
        producer._producer = None
        self.addCleanup(setattr, producer, '_producer', self.oldProducer)
        self.threadPatch = mock.patch.object(producer.threading, 'Thread')
        self.threadPatch.start()
        self.addCleanup(self.threadPatch.stop)
        self.finalizerPatch = mock.patch.object(producer, 'Finalize')
        self.finalizerPatch.start()
        self.addCleanup(self.finalizerPatch.stop)

    def testUnattachedCallsAreSafeAndUnavailableIsExplicit(self):
        diagnostics.observe('work_ms', 1)
        diagnostics.incident('failure')
        diagnostics.recover('failure')
        self.assertFalse(diagnostics.enabled())
        self.assertIsNone(diagnostics.channel())
        self.assertFalse(diagnostics.option('accountDetails'))
        with mock.patch.object(Path, 'exists', return_value = False):
            result = diagnostics.inspect('unused', 'live')
        self.assertEqual(result['status'], 'unavailable')
        self.assertEqual(result['coverage'][0]['reason'], 'no_diagnostics_records')

    def testSettingsAreFreshBoundedAndPreserveExtensions(self):
        first, second = defaultSettings(), defaultSettings()
        first['enabled'] = False
        self.assertTrue(second['enabled'])
        result = normalize({'queueSize': 10 ** 9, 'resourceInterval_s': float('nan'),
                            'future': {'keep': [1]}, 'accountDetails': True})
        self.assertEqual(result['queueSize'], 4096)
        self.assertEqual(result['resourceInterval_s'], 30)
        self.assertEqual(result['future'], {'keep': [1]})
        self.assertTrue(result['accountDetails'])

    def testTraceIsOpaqueStableAndAnalysisSpecific(self):
        trace = diagnostics.trace_id('BTCUSDT', 123)
        self.assertEqual(trace, diagnostics.trace_id('BTCUSDT', 123))
        self.assertNotIn('BTC', trace)
        self.assertNotEqual(trace, diagnostics.trace_id('BTCUSDT', 124))
        self.assertNotEqual(diagnostics.trace_id('BTCUSDT', 123, 'a'),
                            diagnostics.trace_id('BTCUSDT', 123, 'b'))

    def testAggregationPercentilesThroughputAndBoundedMemory(self):
        channel = _channel({'maxSeries': 8, 'samplesPerSeries': 16, 'recentEvents': 4})
        value = producer._Producer(channel, 'UNIT')
        for item in range(10000):
            value.observe('latency_ms', item, None, {})
        for item in range(20):
            value.observe('series' + str(item), 1, None, {})
        self.assertEqual(len(value.series), 8)
        self.assertLessEqual(sum(len(item.samples) for item in value.series.values()), 8 * 16)
        self.assertEqual(len(value.recent), 4)
        self.assertGreater(value.totalDropped, 0)
        value.flush()
        record = channel.queue.packets[-1]
        metric = next(item for item in record['metrics'] if item['name'] == 'latency_ms')
        self.assertEqual(metric['count'], 10000)
        self.assertEqual(metric['avg'], 4999.5)
        self.assertEqual(metric['max'], 9999)
        self.assertEqual(metric['sampleCount'], 16)
        self.assertTrue(metric['percentilesApproximate'])
        self.assertGreater(metric['throughput_s'], 0)

    def testNormal51SymbolsTimes10StagesFitDefaultBound(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        for symbol in range(51):
            for stage in range(10):
                value.observe('stage' + str(stage) + '_ms', 1, None, {'symbol': 'X' + str(symbol)})
        self.assertEqual(len(value.series), 510)
        self.assertEqual(value.totalDropped, 0)

    def testFullQueueDropsAreCountedAndDoNotEscape(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        channel.queue.full = True
        for _ in range(100):
            value.observe('work_ms', 1, None, {})
        value.flush()
        self.assertEqual(value.dropped, 101)
        channel.queue.full = False
        value.flush()
        self.assertEqual(channel.queue.packets[-1]['dropped'], 101)
        self.assertEqual(channel.queue.packets[-1]['totalDropped'], 101)

    def testBusyProducerLockDoesNotWait(self):
        value = producer._Producer(_channel(), 'UNIT')
        value.lock.acquire()
        try:
            value.observe('work_ms', 1, None, {})
            value.event('incident', 'fault', None, {})
        finally:
            value.lock.release()
        self.assertEqual(value.dropped, 2)

    def testUnsafePayloadsAndNonFiniteValuesAreDiscarded(self):
        channel = _channel()
        producer._producer = producer._Producer(channel, 'UNIT')
        diagnostics.observe('work_ms', float('nan'))
        diagnostics.observe('work_ms', float('inf'))
        diagnostics.observe('work_ms', 2, trace = 'private-account', symbol = 'BTCUSDT',
                            account = 'secret', apiKey = 'secret', message = 'private exception', code = -1121)
        producer._producer.flush()
        record = channel.queue.packets[-1]
        self.assertEqual(record['metrics'][0]['count'], 1)
        self.assertEqual(record['metrics'][0]['tags'], {'symbol': 'BTCUSDT', 'code': -1121})
        self.assertNotIn('secret', json.dumps(record))
        self.assertIsNone(producer._producer.recent[-1]['trace'])

    def testRepeatedIncidentsAreCoalescedAndRecoveryIncludesCount(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        for _ in range(1000):
            value.event('incident', 'fault', None, {})
        self.assertEqual(len(channel.queue.packets), 2)
        value.event('recovery', 'fault', None, {})
        self.assertEqual(channel.queue.packets[-1]['repeatCount'], 999)

    def testNormalRecoveriesDoNotSendIpcAndSymbolsAreIndependent(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        for _ in range(1000):
            value.event('recovery', 'fault', None, {'symbol': 'BTCUSDT'})
        self.assertEqual(len(channel.queue.packets), 1)
        value.event('incident', 'fault', None, {'symbol': 'BTCUSDT'})
        value.event('recovery', 'fault', None, {'symbol': 'ETHUSDT'})
        self.assertEqual(len(channel.queue.packets), 2)
        value.event('recovery', 'fault', None, {'symbol': 'BTCUSDT'})
        self.assertEqual(len(channel.queue.packets), 3)

    def testSuccessfulDetachAcknowledgesAndReusesSlotWithoutCancellingFeeder(self):
        channel = _channel()
        for _ in range(300):
            value = producer._Producer(channel, 'UNIT')
            self.assertEqual(value.slot, 0)
            self.assertTrue(value.close())
        self.assertFalse(channel.queue.cancelled)
        self.assertEqual(sum(channel.inUse), 0)

    def testFailedCollectorDetachesWithoutFeederHangAndExposesLoss(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        channel.state.value = -1
        channel.queue.full = True
        self.assertFalse(value.close())
        self.assertEqual(channel.unsaved[value.slot], 1)
        self.assertTrue(channel.queue.cancelled)

    def testUnsupportedGpuIsAGapNotInventedZero(self):
        resource = sampler.ResourceSampler.__new__(sampler.ResourceSampler)
        resource.gpuTool = None
        result = {'gpus': [], 'coverage': []}
        resource._gpu(result)
        self.assertEqual(result['gpus'], [])
        self.assertEqual(result['coverage'][0]['status'], 'unsupported')

    def testWindowRejectsInvalidRange(self):
        with self.assertRaises(ValueError):
            diagnostics.inspect('unused', 'live', 2, 1)
        with self.assertRaises(ValueError):
            diagnostics.inspect('unused', 'live', float('nan'), 1)


class DiagnosticsStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix = 'diagnostics-test-', dir = Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def makeStorage(self, run = '20200101T000000Z-000000000001', settings = None):
        return storage.Storage(self.root, 'live', run, normalize(settings))

    def summary(self, value = 4, utc = None):
        return {'kind': 'summary', 'utc': time.time() if utc is None else utc,
                'process': 'MAIN', 'elapsed_s': 2, 'dropped': 0,
                'metrics': [{'name': 'analysis.elapsed_ms', 'tags': {}, 'count': 2,
                             'sum': value * 2, 'avg': value, 'p95': value, 'p99': value,
                             'max': value, 'sampleCount': 2, 'percentilesApproximate': False}]}

    def testStorageFailureIsContainedAndCounted(self):
        value = self.makeStorage()
        with mock.patch.object(value, '_append', side_effect = OSError('private path must not be recorded')):
            self.assertFalse(value.write(self.summary()))
        self.assertEqual(value.dropped, 1)
        self.assertIn('storage_write_failed', value.warnings)

    def testFaultRepeatRecoveryLinksAndMonotonicDuration(self):
        value = self.makeStorage()
        event = {'kind': 'incident', 'name': 'fault', 'process': 'MAIN', 'instance': 'x',
                 'trace': None, 'eventId': 'a', 'monotonic': 10, 'utc': time.time(), 'recent': []}
        self.assertTrue(value.write(event))
        self.assertTrue(value.write({**event, 'eventId': 'b', 'monotonic': 12, 'repeatCount': 2}))
        self.assertTrue(value.write({**event, 'kind': 'recovery', 'eventId': 'c', 'monotonic': 15, 'repeatCount': 1}))
        records = [json.loads(line) for path in value.directory.glob('*.records.*.jsonl')
                   for line in path.read_text(encoding = 'utf-8').splitlines()]
        self.assertEqual(records[-1]['incidentId'], 'a')
        self.assertEqual(records[-1]['duration_s'], 5)
        self.assertEqual(records[-1]['occurrences'], 4)

    def testHourlyDailyRollupAndPreviousRunComparison(self):
        first = self.makeStorage()
        first.write(self.summary(4))
        first.finish()
        second = self.makeStorage('20200101T000001Z-000000000002')
        second.write(self.summary(8))
        second.finish()
        result = diagnostics.inspect(self.root, 'live', time.time() - 60, time.time() + 1)
        self.assertEqual(result['status'], 'available')
        self.assertEqual(result['comparison']['status'], 'available')
        self.assertEqual(result['comparison']['metrics'][0]['changePercent'], 100)
        self.assertTrue(list(second.directory.glob('*.hourly.*.jsonl')))
        self.assertTrue(list(second.directory.glob('*.daily.*.jsonl')))

    def testRetentionRemovesOnlyOwnedExpiredRecordsAndProtectsUnresolvedEvidence(self):
        first = self.makeStorage()
        stamp = 1577836800
        first.write(self.summary(4, stamp))
        first.finish()
        owned = next(first.directory.glob('*.records.*.jsonl'))
        userFile = first.directory / 'user-notes.jsonl'
        userFile.write_text('keep', encoding = 'utf-8')
        unrelated = self.root / 'logs' / 'manual.log'
        unrelated.write_text('keep', encoding = 'utf-8')
        second = self.makeStorage('20200102T000000Z-000000000002')
        self.assertFalse(owned.exists())
        self.assertTrue(userFile.exists())
        self.assertTrue(unrelated.exists())
        event = {'kind': 'incident', 'name': 'fault', 'process': 'MAIN', 'instance': 'x',
                 'trace': None, 'eventId': 'protected', 'monotonic': 10, 'utc': stamp, 'recent': []}
        second.write(event)
        second.finish()
        protected = next(second.directory.glob('*.records.*.jsonl'))
        self.makeStorage('20200103T000000Z-000000000003')
        self.assertTrue(protected.exists())

    def testOverallBudgetIsDecimalAndNeverDeletesOtherOwners(self):
        value = self.makeStorage()
        value.totalBytes = 20_000_000_000
        self.assertFalse(value.write(self.summary()))
        self.assertIn('storage_budget_exhausted', value.warnings)

    def testActualSharedConfigurationPreservesExistingAndUnknownValues(self):
        common = self.root / 'sys' / 'configs' / 'common' / 'system.config'
        common.parent.mkdir(parents = True)
        common.write_text(json.dumps({'custom': {'keep': 1},
                                     'diagnostics': {'enabled': False, 'accountDetails': True,
                                                     'extension': {'keep': [1, 2]}}}), encoding = 'utf-8')
        result = program_config.loadProgramConfig(self.root, 'live-core')
        saved = json.loads(common.read_text(encoding = 'utf-8'))
        self.assertEqual(saved['custom'], {'keep': 1})
        self.assertFalse(result['diagnostics']['enabled'])
        self.assertTrue(saved['diagnostics']['accountDetails'])
        self.assertEqual(saved['diagnostics']['extension'], {'keep': [1, 2]})
        research = program_config.loadProgramConfig(self.root, 'research-core')
        self.assertEqual(result['diagnostics'], research['diagnostics'])


class DiagnosticsSpawnTests(unittest.TestCase):
    def setUp(self):
        diagnostics.detach()
        self.temporary = tempfile.TemporaryDirectory(prefix = 'diagnostics-spawn-', dir = Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.controllers = []
        self.addCleanup(self.closeControllers)

    def closeControllers(self):
        for controller in self.controllers:
            controller.close()

    def startController(self):
        controller = diagnostics.start(self.root, 'research', {'shutdownTimeout_s': 5})
        self.controllers.append(controller)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and controller.channel.state.value == 0:
            time.sleep(.02)
        self.assertEqual(controller.channel.state.value, 1, controller.status)
        return controller

    def testSpawnChildFinalPartialWindowIsSavedAndCollectorIsJoined(self):
        controller = self.startController()
        diagnostics.observe('main.elapsed_ms', 7)
        child = multiprocessing.get_context('spawn').Process(target = _childObserve,
                                                             args = (controller.channel,))
        child.start()
        child.join(15)
        if child.is_alive():
            child.terminate()
            child.join(5)
            self.fail('producer did not exit')
        self.assertEqual(child.exitcode, 0)
        self.assertTrue(controller.close(), controller.status)
        self.assertFalse(controller.process.is_alive())
        self.assertEqual(controller.process.exitcode, 0)
        self.assertTrue(controller.channel.shutdownAck.is_set())
        result = diagnostics.inspect(self.root, 'research', time.time() - 120, time.time() + 1)
        metric = next(item for item in result['metrics'] if item['name'] == 'analysis.elapsed_ms')
        self.assertEqual(metric['count'], 3)
        self.assertEqual(metric['avg'], 4)
        self.assertEqual(metric['max'], 6)
        self.assertNotIn('must_not_record', json.dumps(result))

    def testCollectorEarlyDeathCannotReportSuccessfulShutdown(self):
        controller = self.startController()
        controller.process.terminate()
        controller.process.join(5)
        controller.channel.state.value = -1
        diagnostics.observe('work_ms', 1)
        self.assertFalse(controller.close())
        self.assertFalse(controller.process.is_alive())
        self.assertNotEqual(controller.process.exitcode, 0)
        self.assertFalse(controller.status['complete'])

    def testDisabledStartCreatesNoProcessOrDirectory(self):
        controller = diagnostics.start(self.root, 'live', {'enabled': False})
        self.assertIsNone(controller.process)
        self.assertIsNone(controller.channel)
        self.assertTrue(controller.close())
        self.assertFalse((self.root / 'logs').exists())
