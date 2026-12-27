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

    def testCustomAnalyzerTargetKeepsItsExistingSignature(self):
        from live.core.market_analysis.analyzer_pool import AnalyzerMailbox, AnalyzerPool
        def customTarget(name, queues, socket, ready, stop, generation):
            pass
        context = mock.Mock()
        child = context.Process.return_value
        child.pid = 123
        mailbox = mock.Mock(spec = AnalyzerMailbox)
        mailbox.activate.return_value = 1
        with mock.patch('common.diagnostics.channel', return_value = SimpleNamespace(settings = {'shutdownTimeout_s': 3})):
            pool = AnalyzerPool({'ANALYZER0': mailbox}, {}, processTarget = customTarget)
        pool.context = context
        pool._spawn('ANALYZER0')
        self.assertEqual(context.Process.call_args.kwargs['kwargs'], {})
        child.start.assert_called_once()
