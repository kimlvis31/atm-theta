"""Collector shutdown confirmation and producer lifecycle without business work."""
from contextlib import ExitStack
import importlib
import queue
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from common import diagnostics
from common.diagnostics.runtime import Controller
from common.diagnostics.runtime import _ResourceWorker
from common.diagnostics.sampler import ResourceSampler
from common.neural_networks import inference_service


class _Process:
    def __init__(self, finish = True):
        self.pid = 12345
        self.exitcode = None
        self.alive = True
        self.finish = finish
        self.joins = []
        self.terminated = False

    def is_alive(self):
        return self.alive

    def join(self, timeout = None):
        self.joins.append(timeout)
        if self.finish:
            self.alive = False
            self.exitcode = 0

    def terminate(self):
        self.terminated = True
        self.alive = False
        self.exitcode = -15


def _controller(ack = True, finish = True):
    channel = SimpleNamespace(settings = {'shutdownTimeout_s': .01}, queue = mock.Mock(),
                              state = SimpleNamespace(value = 1),
                              storageDropped = SimpleNamespace(value = 0),
                              attachFailures = SimpleNamespace(value = 0),
                              unsaved = [0] * 256, inUse = [0] * 256,
                              finalFailures = [0] * 256,
                              shutdownAck = threading.Event())
    if ack:
        channel.shutdownAck.set()
    return Controller(channel, _Process(finish))


class DiagnosticsShutdownTests(unittest.TestCase):
    def testIpcAllocationFailureIsFailOpenAndExplicit(self):
        with mock.patch('common.diagnostics.runtime.multiprocessing.get_context', side_effect = OSError('private')):
            controller = diagnostics.start('unused', 'live')
        self.assertIsNone(controller.channel)
        self.assertFalse(controller.close())
        self.assertEqual(controller.failure, 'ipc_allocation_OSError')

    def testSuccessfulShutdownRequiresSaveAckJoinAndZeroExit(self):
        controller = _controller()
        with mock.patch('common.diagnostics.producer.detach', return_value = True):
            self.assertTrue(controller.close())
        self.assertTrue(controller.channel.shutdownAck.is_set())
        self.assertFalse(controller.process.is_alive())
        self.assertEqual(controller.process.exitcode, 0)
        self.assertTrue(controller.process.joins)
        controller.channel.queue.join_thread.assert_called_once()
        controller.channel.queue.cancel_join_thread.assert_not_called()
        self.assertTrue(controller.close())

    def testMissingSaveAckCannotReportSuccessEvenAfterZeroExit(self):
        controller = _controller(ack = False)
        with mock.patch('common.diagnostics.producer.detach', return_value = True):
            self.assertFalse(controller.close())
        self.assertEqual(controller.process.exitcode, 0)
        self.assertFalse(controller.status['complete'])
        controller.channel.queue.cancel_join_thread.assert_called_once()

    def testAcknowledgedButUnresponsiveProcessIsTerminatedAndJoined(self):
        controller = _controller(finish = False)
        with mock.patch('common.diagnostics.producer.detach', return_value = True):
            self.assertFalse(controller.close())
        self.assertTrue(controller.process.terminated)
        self.assertFalse(controller.process.is_alive())
        self.assertEqual(controller.process.exitcode, -15)
        self.assertGreaterEqual(len(controller.process.joins), 2)

    def testShutdownQueueFailureStillReapsCollector(self):
        controller = _controller(finish = False)
        controller.channel.queue.put.side_effect = queue.Full
        with mock.patch('common.diagnostics.producer.detach', return_value = True):
            self.assertFalse(controller.close())
        self.assertTrue(controller.process.terminated)
        self.assertFalse(controller.process.is_alive())
        self.assertEqual(controller.failure, 'shutdown_transport_failure')

    def testUnconfirmedExitedProducerCannotBeIgnored(self):
        controller = _controller()
        controller.channel.inUse[3] = 1
        with mock.patch('common.diagnostics.producer.detach', return_value = True):
            self.assertFalse(controller.close())
        self.assertEqual(controller.status['activeProducers'], 1)

    def testFinalAckFailureReasonIsVisibleDuringBusinessProcessing(self):
        controller = _controller()
        controller.channel.unsaved[3] = 1
        controller.channel.finalFailures[3] = 3
        messages = []
        controller.poll(messages.append)
        self.assertEqual(controller.status['finalFailures'], {'3': 'storage_ack_missing'})
        self.assertEqual(controller.status['unsavedProducers'], 1)
        self.assertTrue(any('producer_final_records_unconfirmed' in message for message in messages))

    def testStorageLossAndAttachFailureRemainVisible(self):
        for field in ('storageDropped', 'attachFailures'):
            with self.subTest(field = field):
                controller = _controller()
                getattr(controller.channel, field).value = 1
                with mock.patch('common.diagnostics.producer.detach', return_value = True):
                    self.assertFalse(controller.close())

    def testEarlyDeathPollNotifiesOnceAndDisablesHotPath(self):
        controller = _controller()
        controller.process.alive = False
        controller.process.exitcode = 7
        messages = []
        controller.poll(messages.append)
        controller._lastPoll = 0
        controller.poll(messages.append)
        self.assertEqual(controller.channel.state.value, -1)
        self.assertEqual(controller.status['exitcode'], 7)
        self.assertEqual(len(messages), 1)


class DiagnosticsEntrypointTests(unittest.TestCase):
    def testInferenceEntrypointAlwaysDetachesIncludingInitializationError(self):
        channel = object()
        with mock.patch.object(diagnostics, 'attach') as attach, \
             mock.patch.object(diagnostics, 'detach') as detach, \
             mock.patch.object(inference_service, '_serveBody', side_effect = RuntimeError('startup')):
            with self.assertRaises(RuntimeError):
                inference_service._serve('unused', 100, False, None, None, 1, None, None,
                                         None, None, 1, diagnosticsChannel = channel)
        attach.assert_called_once_with(channel, 'NNA_INFERENCE')
        detach.assert_called_once()

    def testLiveAndResearchManagerFailuresFlushBeforeClosingLogProducer(self):
        for name in ('live.core.main', 'research.core.main'):
            with self.subTest(module = name):
                module = importlib.import_module(name)
                channel = object()
                calls = []
                manager = mock.Mock()
                manager.start.side_effect = RuntimeError('fixture manager stopped')
                ipc = mock.Mock()
                ipc.getPRD.return_value = True
                ipc.terminate.return_value = True
                with ExitStack() as stack:
                    stack.enter_context(mock.patch.object(module, 'CoreIPC', return_value = ipc))
                    stack.enter_context(mock.patch.object(module.ipc, 'IPCAssistant'))
                    stack.enter_context(mock.patch.object(module, 'loadTradeManager', return_value = mock.Mock(return_value = manager)))
                    stack.enter_context(mock.patch.object(module, 'getLogger', return_value = mock.Mock()))
                    stack.enter_context(mock.patch.object(module, 'configureProducer'))
                    stack.enter_context(mock.patch.object(module, 'closeProducer', side_effect = lambda: calls.append('log')))
                    attach = stack.enter_context(mock.patch.object(module.diagnostics, 'attach'))
                    stack.enter_context(mock.patch.object(module.diagnostics, 'detach', side_effect = lambda: calls.append('diagnostics') or True))
                    if name.startswith('live'):
                        stack.enter_context(mock.patch.object(module, 'loadProgramConfig', return_value = {
                            'nnaBatchPeriod_ms': 100, 'nnaBatchMode': 'FIXED', 'nnaBatchSettings': {}}))
                        stack.enter_context(mock.patch.object(module, 'AnalyzerPool'))
                    with self.assertRaises(RuntimeError):
                        module.managerProcess('TRADEMANAGER', {}, {}, [], logQueue = object(),
                                              diagnosticsChannel = channel)
                attach.assert_called_once_with(channel, 'TRADEMANAGER')
                self.assertEqual(calls, ['diagnostics', 'log'])

    def testEveryAnalyzerTargetReceivesTheDiagnosticsChannelIncludingNone(self):
        from live.core.market_analysis.analyzer_pool import AnalyzerMailbox, AnalyzerPool, analyzerProcess
        def customTarget(name, queues, socket, ready, stop, generation, diagnosticsChannel = None):
            pass
        channel = SimpleNamespace(settings = {'shutdownTimeout_s': 3})
        for target in (analyzerProcess, customTarget):
            for supplied in (channel, None):
                with self.subTest(target = target.__name__, enabled = supplied is not None):
                    context = mock.Mock()
                    child = context.Process.return_value
                    child.pid = 123
                    mailbox = mock.Mock(spec = AnalyzerMailbox)
                    mailbox.activate.return_value = 1
                    with mock.patch('common.diagnostics.channel', return_value = supplied):
                        pool = AnalyzerPool({'ANALYZER0': mailbox}, {}, processTarget = target)
                    pool.context = context
                    pool._spawn('ANALYZER0')
                    parameters = context.Process.call_args.kwargs
                    self.assertIs(parameters['target'], target)
                    self.assertEqual(parameters['kwargs'], {'diagnosticsChannel': supplied})
                    child.start.assert_called_once()


class AdaptiveResourceTests(unittest.TestCase):
    def sampler(self):
        resource = ResourceSampler.__new__(ResourceSampler)
        resource.settings = {'resourceInterval_s': 30}
        resource.burstUntil = resource.cooldownUntil = 0
        resource.lock = threading.Lock()
        resource.registry = {7: {'final': False}}
        resource.threadPrevious = {}
        resource.tcpPending, resource.tcpTimes = {}, {}
        resource.processes = {7: mock.Mock()}
        return resource

    def testBurstHasFixedDurationCooldownAndNormalCadence(self):
        resource = self.sampler()
        quiet = dict(system={}, processes=[], gpus=[])
        resource._cadence(quiet, 100)
        self.assertEqual(quiet['sampling']['nextInterval_s'], 30)
        busy = dict(system={'cpuPercent': 99}, processes=[], gpus=[])
        for now, mode, interval in ((100, 'burst', 5), (159, 'burst', 5),
                                    (160, 'cooldown', 30), (459, 'cooldown', 30),
                                    (460, 'burst', 5)):
            resource._cadence(busy, now)
            self.assertEqual(busy['sampling']['mode'], mode)
            self.assertEqual(busy['sampling']['nextInterval_s'], interval)
        self.assertEqual(busy['sampling']['reasons'], ['system_cpu'])

    def testRamGpuVramAndProcessPressureAreSeparateTriggers(self):
        for fields, reason in ((dict(system={'ramTotalBytes': 100, 'ramAvailableBytes': 5}), 'ram_pressure'),
                (dict(gpus=[{'utilizationPercent': 99}]), 'gpu_busy'),
                (dict(gpus=[{'vramTotalMiB': 100, 'vramUsedMiB': 95}]), 'vram_pressure'),
                (dict(processes=[{'cpuPercent': 85}]), 'process_cpu')):
            resource = self.sampler()
            result = dict(system={}, processes=[], gpus=[])
            result.update(fields)
            resource._cadence(result, 100)
            self.assertIn(reason, result['sampling']['reasons'])
            self.assertEqual(result['sampling']['mode'], 'burst')

    def testHighPidCpuGetsBoundedThreadDeltasAndNoQuietScans(self):
        resource = self.sampler()
        process = resource.processes[7]
        item, result = {'pid': 7, 'cpuPercent': 10}, {'coverage': []}
        resource._threadCPU(process, item, 100, result)
        process.threads.assert_not_called()
        item['cpuPercent'] = 90
        process.threads.return_value = [SimpleNamespace(id=11, user_time=2, system_time=1)]
        resource._threadCPU(process, item, 100, result)
        self.assertEqual(item['threadCPUStatus'], 'warmup')
        process.threads.return_value = [SimpleNamespace(id=11, user_time=4, system_time=1)]
        resource._threadCPU(process, item, 110, result)
        self.assertEqual(item['threadCPU'][0]['cpuPercent'], 20)
        process.threads.side_effect = PermissionError('private details')
        resource._threadCPU(process, item, 120, result)
        self.assertEqual(item['threadCPUStatus'], 'unavailable')
        self.assertNotIn('private details', str(result))

    def testTcpScansOnlyIncidentPidCountsStatesAndRateLimitsWithoutAddresses(self):
        resource = self.sampler()
        process = resource.processes[7]
        class Connection:
            status = 'ESTABLISHED'
            @property
            def laddr(self):
                raise AssertionError('Address must never be read')
            @property
            def raddr(self):
                raise AssertionError('Address must never be read')
        process.net_connections.return_value = [Connection(), Connection()]
        self.assertFalse(resource.incident(dict(kind='incident', name='ordinary_problem', pid=7)))
        process.net_connections.assert_not_called()
        with mock.patch('common.diagnostics.sampler.time.monotonic', return_value=100):
            self.assertTrue(resource.incident(dict(kind='incident', name='ipc_pipe_eof', pid=7)))
            self.assertFalse(resource.incident(dict(kind='incident', name='ipc_pipe_eof', pid=7)))
        result = {'coverage': [], 'processes': [{'pid': 7}]}
        resource._tcp(result, 100)
        self.assertEqual(result['processes'][0]['tcpStateCounts'], {'ESTABLISHED': 2})
        process.net_connections.assert_called_once_with(kind='tcp')
        with mock.patch('common.diagnostics.sampler.time.monotonic', return_value=399):
            self.assertFalse(resource.incident(dict(kind='incident', name='connection_failed', pid=7)))
        with mock.patch('common.diagnostics.sampler.time.monotonic', return_value=400):
            self.assertTrue(resource.incident(dict(kind='incident', name='connection_failed', pid=7)))

    def testActualExchangeIncidentNamesTriggerOnlyTransportOrStreamFailures(self):
        for name, reason, expected in (('stream_manager_failure', '', True),
                ('api_request_failure', 'ConnectionError', True),
                ('api_request_failure', 'EOFError', True),
                ('api_request_failure', 'BinanceAPIException', False),
                ('api_request_failure', '', False)):
            resource = self.sampler()
            self.assertEqual(resource.incident(dict(kind='incident', name=name, pid=7,
                                                    tags={'reason': reason})), expected)

    def testStaleTcpRequestsExpireWithoutScanning(self):
        resource = self.sampler()
        resource.tcpPending[7] = 100
        result = {'coverage': [], 'processes': [{'pid': 7}]}
        resource._tcp(result, 161)
        resource.processes[7].net_connections.assert_not_called()
        self.assertEqual(result['coverage'][0]['reason'], 'incident_request_expired')

    def testCompletedResourceRemainsAvailableWhenWorkerStops(self):
        worker = _ResourceWorker(SimpleNamespace(sample=lambda: {'kind': 'resource', 'completed': True}))
        self.addCleanup(worker.stop)
        worker.request()
        completed = worker.results.get(timeout=.5)
        worker.results.put_nowait(completed)
        worker.stop()
        self.assertTrue(worker.poll()['completed'])

    def testGpuMemoryBusyAndOptionalMemoryTemperatureAreNumericOnly(self):
        resource = self.sampler()
        resource.gpuTool = 'nvidia-smi'
        resource.memoryTemperatureSupported = None
        result = {'gpus': [], 'coverage': []}
        responses = [SimpleNamespace(returncode=0, stdout='0, 99, 950, 1000, 70, 100, 85'),
                     SimpleNamespace(returncode=0, stdout='0, 82')]
        with mock.patch('common.diagnostics.sampler.subprocess.run', side_effect=responses):
            resource._gpu(result)
        self.assertEqual(result['gpus'][0]['memoryBusyPercent'], 85)
        self.assertEqual(result['gpus'][0]['vramTemperatureC'], 82)
        resource.memoryTemperatureSupported = False
        result = {'gpus': [], 'coverage': []}
        with mock.patch('common.diagnostics.sampler.subprocess.run', return_value=responses[0]) as run:
            resource._gpu(result)
        self.assertEqual(run.call_count, 1)
        self.assertIn({'metric': 'gpu.vramTemperatureC', 'status': 'unsupported'}, result['coverage'])

    def testSlowResourceScanDoesNotBlockPollingOrShutdown(self):
        entered, release = threading.Event(), threading.Event()
        def sample():
            entered.set()
            release.wait(1)
            return {'kind': 'resource'}
        worker = _ResourceWorker(SimpleNamespace(sample=sample))
        self.addCleanup(release.set)
        self.addCleanup(worker.stop)
        self.assertTrue(worker.request())
        self.assertTrue(entered.wait(.5))
        self.assertFalse(worker.request())
        self.assertIsNone(worker.poll())
        worker.stop()
        self.assertTrue(worker.stopped.is_set())
        release.set()
        worker.thread.join(.5)
        self.assertFalse(worker.thread.is_alive())
