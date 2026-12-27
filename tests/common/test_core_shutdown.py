"""Offline shutdown regressions; execute real entrypoint bodies with inert dependencies."""
import ast
import io
import multiprocessing
import queue
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from common.comm.ipc import IPCAssistant, _MESSAGETYPE_FAR
from common.runtime.core_startup import (SaveProgress, SaveShutdownMonitor, SAVE_STATE_SIZE,
                                         SAVE_ACCEPTED, SAVE_COMPLETED, SAVE_CLOSING, SAVE_ACCEPTING,
                                         TRANSFER_DRAINING, TRANSFER_FLUSHED, TRANSFER_FAILED,
                                         cleanupResearchProcesses, waitForProcessExit)


def finishSharedSave(state, accepted, release):
    progress = SaveProgress(state)
    progress.accept()
    accepted.set()
    success = release.wait(5)
    progress.finish(success)
    if not success:
        progress.failWorker()


class CoreShutdownTests(unittest.TestCase):
    def runCore(self, role, remoteFailure = False, duplicate = False, ipcStops = (True,), writerStops = True,
                nSimulators = 1, diagnosticsStops = True):
        events, messages, children = [], [], []
        source = Path(__file__).resolve().parents[2] / 'src' / role / 'core' / 'main.py'
        tree = ast.parse(source.read_text(encoding = 'utf-8'))
        body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in ('far_terminateProgram', 'reportResearchShutdown')]
        body.append(next(node for node in tree.body if isinstance(node, ast.If)
                         and isinstance(node.test, ast.Compare)))
        marker = mock.Mock()
        marker.close.side_effect = lambda: events.append('singleton.close')
        marker.unlink.side_effect = lambda: events.append('singleton.unlink')

        def acquire(**kwargs):
            events.append('singleton.acquire')
            if duplicate:
                raise FileExistsError()
            return marker

        class Mailbox:
            def cancel_join_thread(self):
                pass

            def close(self):
                events.append('queue.close')

        class Process:
            def __init__(self, *, name, **kwargs):
                self.name, self.pid, self.exitcode, self.alive = name, None, None, False
                children.append(self)

            def start(self):
                self.pid, self.alive = 100 + len(children), True

            def is_alive(self):
                return self.alive

            def join(self, timeout):
                events.append(('join', self.name, timeout))
                self.alive, self.exitcode = False, 0

            def terminate(self):
                events.append(('terminate', self.name))
                self.alive, self.exitcode = False, -15

            def kill(self):
                events.append(('kill', self.name))
                self.alive, self.exitcode = False, -9

        assistant = mock.Mock()
        assistant.terminate.side_effect = list(ipcStops)
        assistant.stopRemote.side_effect = lambda: events.append('remote.stop')
        assistant.sendFAR.side_effect = lambda **kwargs: events.append(('request', kwargs['targetProcess']))
        if remoteFailure:
            assistant.startRemote.side_effect = RuntimeError('listener unavailable')
        runtime = mock.Mock(queue = Mailbox(), dropped = None)
        runtime.start.side_effect = lambda: events.append('writer.start')
        runtime.shutdown.side_effect = lambda: events.append('writer.stop') or writerStops
        runtime.consoleMessage.side_effect = messages.append
        diagnosticRuntime = mock.Mock(channel = None, process = None)
        diagnosticRuntime.close.side_effect = lambda: events.append('diagnostics.stop') or diagnosticsStops
        diagnosticRuntime.status = {'complete': diagnosticsStops}

        def startDiagnostics(*args):
            events.append('diagnostics.start')
            return diagnosticRuntime

        def makeRuntime(*args):
            events.append('writer.construct')
            return runtime

        console = mock.Mock()
        console.stopInput.side_effect = lambda: events.append('input.stop')
        console.close.side_effect = lambda: events.append('viewer.close')
        namespace = {'__name__': '__main__', 'path_PROJECT': 'unused', 'path_DRIVE': 'C:',
                     '_PROGRAM_ID': role + '-core', '_PROCESSES_SUBS': ['DATAMANAGER', 'TRADEMANAGER'] +
                     (['BINANCEAPI'] if role == 'live' else ['SIMULATIONMANAGER']),
                     '_SYSREQ_MINPROCESSORTHREADS': 1, '_SYSREQ_MINTOTALMEMORY_GB': 0,
                     '_SYSREQ_MINTOTALDISKSPACE_GB': 0, '_SYSREQ_MINFREEDISKSPACE_GB': 0,
                     '_IPC_THREADTYPE_MT': 0, 'MAX_ANALYZERS': 2,
                     'loadProgramConfig': lambda *args: {'nAnalyzers': 1, 'nSimulators': nSimulators, 'SACMaxAttempts': 1,
                                                          'SACInterval_s': 0, 'IPC': {}},
                     'CoreLogRuntime': makeRuntime, 'CoreIPC': lambda value: value,
                     'diagnostics': SimpleNamespace(start = startDiagnostics),
                     'CoreConsole': lambda *args: console, 'getLogger': lambda *args: mock.Mock(),
                     'ipc': SimpleNamespace(IPCAssistant = lambda *args, **kwargs: assistant),
                     'multiprocessing': SimpleNamespace(set_start_method = lambda *args: None,
                         shared_memory = SimpleNamespace(SharedMemory = acquire), Queue = Mailbox,
                         Process = Process, Array = lambda kind, size, **kwargs: [0] * size,
                         Value = lambda kind, value, **kwargs: SimpleNamespace(value = value),
                         freeze_support = lambda: None),
                     'AnalyzerMailbox': Mailbox, 'managerProcess': lambda: None,
                     'waitForManager': lambda *args: None, 'cleanupProcesses': lambda *args: None,
                     'SaveShutdownMonitor': SaveShutdownMonitor, 'SAVE_STATE_SIZE': SAVE_STATE_SIZE,
                     'TRANSFER_DRAINING': TRANSFER_DRAINING, 'TRANSFER_FLUSHED': TRANSFER_FLUSHED,
                     'TRANSFER_FAILED': TRANSFER_FAILED,
                     'waitForProcessExit': waitForProcessExit, 'cleanupResearchProcesses': cleanupResearchProcesses,
                     'os': SimpleNamespace(cpu_count = lambda: 8),
                     'psutil': SimpleNamespace(virtual_memory = lambda: SimpleNamespace(total = 2 ** 36)),
                     'shutil': SimpleNamespace(disk_usage = lambda path: SimpleNamespace(total = 2 ** 40,
                                                                                       used = 0, free = 2 ** 40)),
                     'time': SimpleNamespace(time = lambda: 0, monotonic = time.monotonic, sleep = lambda value: None),
                     'termcolor': SimpleNamespace(colored = lambda value, color: value),
                     'colorama': SimpleNamespace(init = lambda **kwargs: None),
                     'signal': SimpleNamespace(SIGINT = 2, SIG_IGN = 1, signal = lambda *args: None),
                     'datetime': datetime, 'timezone': timezone, 'sys': SimpleNamespace(__stderr__ = io.StringIO())}
        namespace['print'] = lambda *args, **kwargs: messages.append(' '.join(map(str, args)))
        console.process.side_effect = lambda: namespace['far_terminateProgram']()
        code = None
        try:
            exec(compile(ast.Module(body = body, type_ignores = []), str(source), 'exec'), namespace)
        except SystemExit as error:
            code = error.code
        return events, messages, assistant, marker, code

    def testListenerFailureStillReapsStartedWorkersAndPrintsFinalCheckpoint(self):
        for role in ('live', 'research'):
            with self.subTest(role = role):
                events, messages, assistant, marker, code = self.runCore(role, remoteFailure = True)
                self.assertEqual(code, 1)
                self.assertIn('<Program Terminated!>', messages)
                self.assertTrue(any(event[0] == 'join' and event[2] > 0 for event in events if isinstance(event, tuple)))
                self.assertLess(events.index('singleton.acquire'), events.index('writer.construct'))
                self.assertLess(events.index('writer.stop'), events.index('singleton.close'))

    def testDuplicateKeepsOriginalBannerWithoutOpeningAWriter(self):
        for role in ('live', 'research'):
            with self.subTest(role = role):
                events, messages, *_ = self.runCore(role, duplicate = True)
                self.assertEqual(messages.count('<AUTO TRADE MACHINE - THETA>'), 1)
                self.assertTrue(any('Program Start Time:' in text for text in messages))
                self.assertEqual(sum('Already Running' in text for text in messages), 1)
                self.assertFalse(any('See logs' in text for text in messages))
                self.assertNotIn('writer.construct', events)

    def testWriterStopsBeforeViewerAndSingletonRelease(self):
        for role in ('live', 'research'):
            with self.subTest(role = role):
                events, *_ = self.runCore(role)
                self.assertLess(events.index('input.stop'), events.index('writer.stop'))
                joins = [index for index, event in enumerate(events) if isinstance(event, tuple) and event[0] == 'join']
                self.assertTrue(joins)
                self.assertLess(max(joins), events.index('diagnostics.stop'))
                self.assertLess(events.index('diagnostics.stop'), events.index('writer.stop'))
                self.assertLess(events.index('writer.stop'), events.index('viewer.close'))
                self.assertLess(events.index('writer.stop'), events.index('singleton.close'))

    def testIncompleteDiagnosticsNeverPrintsNormalTermination(self):
        for role in ('live', 'research'):
            with self.subTest(role = role):
                events, messages, _, marker, _ = self.runCore(role, diagnosticsStops = False)
                self.assertNotIn('<Program Terminated!>', messages)
                self.assertTrue(any('Diagnostics shutdown incomplete' in message for message in messages))
                self.assertLess(events.index('diagnostics.stop'), events.index('writer.stop'))
                marker.close.assert_not_called()

    def testIncompleteIPCOrWriterRetainsSingleton(self):
        events, messages, assistant, marker, _ = self.runCore('live', ipcStops = (False, False))
        self.assertEqual(assistant.terminate.call_count, 2)
        marker.close.assert_not_called()
        self.assertNotIn('queue.close', events)
        for role in ('live', 'research'):
            with self.subTest(role = role):
                _, _, _, marker, _ = self.runCore(role, writerStops = False)
                marker.close.assert_not_called()

    def testResearchUsesOneSimulatorWithLegacyParallelSetting(self):
        events, messages, *_ = self.runCore('research', nSimulators = 8)
        generated = [message for message in messages
                     if message.startswith(" * Simulator Process '") and 'Generated' in message]
        self.assertEqual(len(generated), 1)
        self.assertIn("Simulator Process 'SIMULATOR0' Generated", generated[0])
        simulatorRequests = [event[1] for event in events if isinstance(event, tuple)
                             and event[0] == 'request' and event[1].startswith('SIMULATOR')]
        self.assertEqual(simulatorRequests, ['SIMULATOR0'])
        simulatorJoins = [event[1] for event in events if isinstance(event, tuple)
                          and event[0] == 'join' and event[1].startswith('SIMULATOR')]
        self.assertEqual(set(simulatorJoins), {'SIMULATOR0'})

    def testResearchStopsSimulatorTransportBeforeItsManager(self):
        events, *_ = self.runCore('research')
        simulatorJoin = next(index for index, event in enumerate(events)
                             if isinstance(event, tuple) and event[:2] == ('join', 'SIMULATOR0'))
        managerRequest = events.index(('request', 'SIMULATIONMANAGER'))
        self.assertLess(events.index('remote.stop'), simulatorJoin)
        self.assertLess(simulatorJoin, managerRequest)

    def testAcceptedSaveFinishesBeforeForceAndNewWritesAreRejected(self):
        state = [0] * SAVE_STATE_SIZE
        progress = SaveProgress(state)
        progress.accept()
        child = mock.Mock(pid = 1)
        child.is_alive.return_value = True
        outcomes = []
        child.join.side_effect = lambda timeout: progress.finish(True) if not state[SAVE_COMPLETED] else None

        def terminate():
            outcomes.append((state[SAVE_ACCEPTED], state[SAVE_COMPLETED]))
            child.is_alive.return_value = False
        child.terminate.side_effect = terminate
        monitor = SaveShutdownMonitor({'TRADEMANAGER': child}, {'TRADEMANAGER': state}, mock.Mock())
        cleanupResearchProcesses({'TRADEMANAGER': child}, monitor, timeout_s = 0)
        self.assertEqual(outcomes, [(1, 1)])
        self.assertTrue(state[SAVE_CLOSING])
        with self.assertRaisesRegex(RuntimeError, 'no longer accepted'):
            progress.accept()
        self.assertEqual(state[SAVE_ACCEPTED], 1)

    def testSaveFailureAndChildCrashNeverReportSuccessOrHang(self):
        for crashed in (False, True):
            with self.subTest(crashed = crashed):
                state = [0] * SAVE_STATE_SIZE
                progress = SaveProgress(state)
                progress.accept()
                child = mock.Mock(pid = 1)
                child.is_alive.return_value = not crashed
                notices = []
                monitor = SaveShutdownMonitor({'SIMULATIONMANAGER': child}, {'SIMULATIONMANAGER': state}, notices.append)
                monitor.poll()
                if not crashed:
                    progress.finish(False)
                self.assertEqual(monitor.poll(), set())
                monitor.summarize()
                self.assertTrue(any('failed' in text for text in notices))
                self.assertFalse(any('completed successfully' in text for text in notices))

    def testInFlightAcceptanceCannotDisappearAcrossSnapshot(self):
        class RacingState(list):
            def __getitem__(self, index):
                value = super().__getitem__(index)
                if isinstance(index, slice):
                    self[SAVE_ACCEPTED] = 1
                    self[SAVE_ACCEPTING] = 0
                return value
        state = RacingState([0] * SAVE_STATE_SIZE)
        state[SAVE_ACCEPTING] = 1
        child = mock.Mock(pid = 1)
        child.is_alive.return_value = True
        monitor = SaveShutdownMonitor({'TRADEMANAGER': child}, {'TRADEMANAGER': state}, mock.Mock())
        monitor.freeze('TRADEMANAGER')
        self.assertEqual(monitor.poll(), {'TRADEMANAGER'})

    def testSimulatorStageDoesNotWaitForUnrelatedManagerWrites(self):
        state = [0] * SAVE_STATE_SIZE
        SaveProgress(state).accept()
        manager = mock.Mock(pid = 1)
        manager.is_alive.return_value = True
        simulator = mock.Mock(pid = 2)
        simulator.is_alive.return_value = True
        simulator.join.side_effect = lambda timeout: setattr(simulator.is_alive, 'return_value', False)
        monitor = SaveShutdownMonitor({'TRADEMANAGER': manager, 'SIMULATOR0': simulator},
                                      {'TRADEMANAGER': state}, mock.Mock())
        waitForProcessExit({'SIMULATOR0': simulator}, time.monotonic() + 1, monitor)
        self.assertEqual(state[SAVE_COMPLETED], 0)
        manager.join.assert_not_called()

    def testStoppingRemoteAdmissionPreservesLocalQueues(self):
        import pickle
        queues = {'WORKER': queue.Queue(), 'MAIN': queue.Queue()}
        settings = {'host': '127.0.0.1', 'port': 39702,
                    'peers': {'research-gui': {'host': '127.0.0.1', 'port': 39703}},
                    'authKey': 'offline-shutdown-test-key-32-bytes'}
        assistant = IPCAssistant('WORKER', queues, programID = 'research-core',
                                 socketConfig = settings, remoteReady = False)
        try:
            # WORKER has no listener. This exercises actual readiness without
            # binding a socket or connecting to any external application.
            self.assertTrue(assistant.startRemote())
            payload = pickle.dumps(('GUI', 'MAIN', _MESSAGETYPE_FAR, ('newWork', {}, None), time.monotonic() + 10))
            assistant._IPCAssistant__receiveRemote('research-gui', payload)
            self.assertEqual(queues['MAIN'].get(timeout = 1)[0], 'research-gui/GUI')
            assistant.stopRemote()
            assistant.sendPRDEDIT('MAIN', 'shutdown', True)
            self.assertEqual(queues['MAIN'].get(timeout = 1)[0], 'WORKER')
            with self.assertRaises(TimeoutError):
                assistant._IPCAssistant__receiveRemote('research-gui', payload)
        finally:
            self.assertTrue(assistant.terminate())

    def testSpawnedAcceptedWriteIsProtectedPastDeadline(self):
        context = multiprocessing.get_context('spawn')
        state = context.Array('q', SAVE_STATE_SIZE, lock = False)
        accepted, release = context.Event(), context.Event()
        process = context.Process(target = finishSharedSave, args = (state, accepted, release))
        frozen = threading.Event()
        notices = []
        monitor = SaveShutdownMonitor({'TRADEMANAGER': process}, {'TRADEMANAGER': state}, notices.append)
        originalFreeze = monitor.freeze
        def freeze(name):
            originalFreeze(name)
            frozen.set()
        monitor.freeze = freeze
        cleanup = threading.Thread(target = cleanupResearchProcesses,
                                   args = ({'TRADEMANAGER': process}, monitor, 0))
        process.start()
        try:
            self.assertTrue(accepted.wait(3))
            cleanup.start()
            self.assertTrue(frozen.wait(3))
            self.assertTrue(process.is_alive())
            self.assertEqual(state[SAVE_COMPLETED], 0)
            release.set()
            cleanup.join(5)
            self.assertFalse(cleanup.is_alive())
            self.assertEqual((state[SAVE_ACCEPTED], state[SAVE_COMPLETED]), (1, 1))
            self.assertTrue(any('Waiting for Research saves' in notice for notice in notices))
        finally:
            release.set()
            if cleanup.ident is not None:
                cleanup.join(5)
            if process.is_alive():
                process.terminate()
            process.join(3)
            process.close()

    def testResultTransferTailIsProtectedOnlyWhileReceiverIsHealthy(self):
        sender, receiver = mock.Mock(pid = 1), mock.Mock(pid = 2)
        sender.is_alive.return_value = receiver.is_alive.return_value = True
        transfer = SimpleNamespace(value = TRANSFER_DRAINING)
        notices = []
        monitor = SaveShutdownMonitor({'SIMULATOR0': sender, 'SIMULATIONMANAGER': receiver},
                                      {}, notices.append, transfers = {'SIMULATOR0': transfer})
        self.assertEqual(monitor.poll(), {'SIMULATOR0'})
        transfer.value = TRANSFER_FLUSHED
        self.assertEqual(monitor.poll(), set())
        self.assertTrue(any('transfer completed successfully' in text for text in notices))
        transfer.value = TRANSFER_DRAINING
        receiver.is_alive.return_value = False
        self.assertEqual(monitor.poll(), set())
        self.assertTrue(any('transfer failed/incomplete' in text for text in notices))

    def testFailedTransferIsReportedOnceWithoutAnEarlierDrainingObservation(self):
        sender, receiver = mock.Mock(pid = 1), mock.Mock(pid = 2)
        sender.is_alive.return_value = receiver.is_alive.return_value = True
        notices = []
        monitor = SaveShutdownMonitor({'SIMULATOR0': sender, 'SIMULATIONMANAGER': receiver},
                                      {}, notices.append,
                                      transfers = {'SIMULATOR0': SimpleNamespace(value = TRANSFER_FAILED)})
        self.assertEqual(monitor.poll(), set())
        self.assertEqual(monitor.poll(), set())
        self.assertEqual(len(notices), 1)
        self.assertIn('transfer failed/incomplete', notices[0])


if __name__ == '__main__':
    unittest.main()
