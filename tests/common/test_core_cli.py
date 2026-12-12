"""In-memory CLI regressions. No application startup, filesystem or network use."""
import asyncio
import io
import unittest
from unittest import mock

from common.cli.console import CoreConsole, safeConfig


class FakeIPC:
    processName = 'MAIN'

    def __init__(self):
        self.requests = []
        self.callbacks = {}
        self.canceled = []

    def sendFAR(self, **request):
        rid = len(self.requests)
        self.requests.append(request)
        self.callbacks[rid] = request['farrHandler']
        return rid

    def cancelFAR(self, rid):
        self.canceled.append(rid)
        self.callbacks.pop(rid, None)

    def reply(self, rid, result):
        callback = self.callbacks.pop(rid)
        callback(self.requests[rid]['targetProcess'], rid, result)


class CoreCLITests(unittest.TestCase):
    def console(self, program = 'live-core', config = None):
        output = io.StringIO()
        ipc = FakeIPC()
        viewer = mock.Mock()
        viewer.command.return_value = 'Viewer updated'
        stop = mock.Mock()
        clock = mock.Mock(return_value = 0.0)
        console = CoreConsole('.', program, config or {}, ipc, {}, stop,
                              output = output, input = io.StringIO(), logViewer = viewer, clock = clock)
        self.addCleanup(console.close)
        return console, ipc, output, viewer, stop, clock

    def command(self, console, text):
        self.assertTrue(console.submit(text))
        console.process()

    def testCommandQueueDefersIPCToMainLoop(self):
        console, ipc, output, *_ = self.console()
        console.submit('analyzer set 3')
        self.assertEqual(ipc.requests, [])
        console.process()
        self.assertEqual(ipc.requests[0]['functionID'], 'setAnalyzerCount')
        self.assertEqual(ipc.requests[0]['functionParams'], {'nAnalyzers': 3})
        self.assertIn('awaiting manager reply', output.getvalue())

    def testAnalyzerCompletionMatchesOperationWithoutMutationRetry(self):
        console, ipc, output, _, _, clock = self.console()
        self.command(console, 'analyzer set 2')
        ipc.reply(0, {'result': True, 'operationID': 17})
        console.process()
        ipc.reply(1, {'result': True, 'operationID': 17, 'busy': True, 'lastResult': None})
        clock.return_value = 1.0
        console.process()
        ipc.reply(2, {'result': True, 'operationID': 17, 'busy': False,
                      'lastResult': {'operationID': 17, 'result': True}})
        self.assertIsNone(console.role.operation)
        self.assertIn('operation 17 completed', output.getvalue())
        self.assertEqual([request['functionID'] for request in ipc.requests],
                         ['setAnalyzerCount', 'getAnalyzerStatus', 'getAnalyzerStatus'])
        self.assertEqual(output.getvalue().count('request accepted locally'), 1)

    def testTimeoutCancelsCallbackAndDoesNotReplayMutation(self):
        console, ipc, output, _, _, clock = self.console()
        self.command(console, 'analyzer rebalance')
        lateCallback = ipc.callbacks[0]
        clock.return_value = 11.0
        console.process()
        lateCallback('TRADEMANAGER', 0, {'result': True, 'operationID': 4})
        console.process()
        self.assertEqual(ipc.canceled, [0])
        self.assertEqual(len(ipc.requests), 1)
        self.assertIsNone(console.role.operation)
        self.assertIn('timed out', output.getvalue())

    def testInvalidAnalyzerCountAndUnknownIPCDoNotDispatch(self):
        console, ipc, output, *_ = self.console()
        for command in ('analyzer set 0', 'analyzer set 21', 'analyzer set 1.5', 'ipc send placeOrder'):
            self.command(console, command)
        with self.assertRaises(ValueError):
            console.request('Unsafe', 'placeOrder', {}, lambda result: None)
        self.assertEqual(ipc.requests, [])
        self.assertIn('Command error', output.getvalue())

    def testConfigUsesLeafAllowlistWithoutSecrets(self):
        config = {'nAnalyzers': 3, 'password': 'secret-root', 'marketDB': {'password': 'secret-db'},
                  'IPC': {'host': 'localhost', 'authKey': 'secret-ipc', 'port': 48100,
                          'peers': {'secret-peer': {'token': 'secret-token'}},
                          'ports': {'live-core': 48100, 'password': 'secret-map'}},
                  'CLI': {'historySize': 10, 'autoComplete': True, 'authKey': 'secret-cli'},
                  'Logging': {'level': 'INFO', 'queueSize': 50, 'token': 'secret-log'}}
        console, _, output, *_ = self.console(config = config)
        self.command(console, 'config show')
        self.assertNotIn('secret', output.getvalue())
        self.assertNotIn('authKey', output.getvalue())
        self.assertEqual(safeConfig(config)['Logging']['level'], 'INFO')
        self.assertEqual(safeConfig({'nAnalyzers': {'password': 'hidden'}})['IPC'], {'ports': {}})

    def testLogsUseSingleViewerAndQuotedOptions(self):
        console, _, _, viewer, *_ = self.console()
        self.command(console, 'log open --process ANALYZER --level ERROR --search "two words" --lines 30')
        viewer.command.assert_called_with('open', process = 'ANALYZER', level = 'ERROR', search = 'two words', lines = 30)
        self.command(console, 'logs filter process MAIN search ""')
        viewer.command.assert_called_with('filter', process = 'MAIN', search = '')
        self.command(console, 'log close')
        viewer.command.assert_called_with('close')

    def testCloseCancelsWaitsAndExitOccursOnlyOnce(self):
        console, ipc, _, viewer, stop, _ = self.console()
        self.command(console, 'analyzer status')
        self.command(console, 'exit')
        console.submit('exit')
        console.process()
        stop.assert_called_once_with()
        console.close()
        console.close()
        self.assertEqual(ipc.canceled, [0])
        viewer.close.assert_called_once_with(final = True)
        self.assertFalse(console.submit('help'))

    def testExitBypassesFullQueueAndDoesNotDispatchQueuedMutation(self):
        console, ipc, output, viewer, stop, _ = self.console()
        for _ in range(console._commands.maxsize):
            self.assertTrue(console.submit('analyzer set 3'))
        self.assertTrue(console.submit('exit'))
        self.assertFalse(console.submit('analyzer status'))
        console.process()
        console.process()
        stop.assert_called_once_with()
        self.assertEqual(ipc.requests, [])
        self.assertTrue(console._commands.empty())
        viewer.close.assert_not_called()
        self.assertIn('Graceful shutdown requested', output.getvalue())

    def testTerminateFailurePropagatesToMainCleanupWithoutRetry(self):
        console, ipc, output, _, stop, _ = self.console()
        stop.side_effect = RuntimeError('stop failed')
        console.submit('exit')
        with self.assertRaisesRegex(RuntimeError, 'stop failed'):
            console.process()
        console.process()
        stop.assert_called_once_with()
        self.assertFalse(console.submit('help'))
        self.assertIn('core cleanup must continue', output.getvalue())

    def testStopInputCancelsPendingMutationAndDefersViewerClose(self):
        console, ipc, output, viewer, *_ = self.console()
        self.command(console, 'analyzer set 3')
        lateReply = ipc.callbacks[0]
        console.stopInput()
        lateReply('TRADEMANAGER', 0, {'result': True, 'operationID': 7})
        console.process()
        self.assertEqual(ipc.canceled, [0])
        self.assertEqual(len(ipc.requests), 1)
        self.assertIsNone(console.role.operation)
        self.assertIn('outcome may be unknown', output.getvalue())
        viewer.close.assert_not_called()
        console.close()
        console.close()
        viewer.close.assert_called_once_with(final = True)

    def testShutdownPreservesAcceptedOperationWarningWithoutPolling(self):
        console, ipc, output, *_ = self.console()
        self.command(console, 'analyzer set 3')
        ipc.reply(0, {'result': True, 'operationID': 7})
        console.submit('exit')
        console.role.process(0)
        console.process()
        self.assertEqual(len(ipc.requests), 1)
        self.assertIn('Analyzer operation 7: shutdown stopped waiting; outcome may be unknown', output.getvalue())

    def testFinalViewerCloseFailureIsVisible(self):
        console, _, output, viewer, *_ = self.console()
        viewer.close.return_value = 'Log viewer final display may be incomplete.'
        console.close()
        self.assertIn('final display may be incomplete', output.getvalue())

    def testLateAnalyzerPollCannotClearNewOperation(self):
        console, ipc, _, _, _, clock = self.console(config = {'IPC': {'requestTimeout_s': 30}})
        self.command(console, 'analyzer set 2')
        ipc.reply(0, {'result': True, 'operationID': 1})
        clock.return_value = 119
        console.process()
        oldPoll = ipc.callbacks[1]
        clock.return_value = 120
        console.process()
        self.command(console, 'analyzer set 3')
        ipc.reply(2, {'result': True, 'operationID': 2})
        newOperation = console.role.operation
        oldPoll('TRADEMANAGER', 1, {'result': True, 'operationID': 1, 'busy': False,
                                     'lastResult': {'operationID': 1, 'result': True}})
        self.assertIs(console.role.operation, newOperation)
        clock.return_value = 150
        console.process()
        self.assertIs(console.role.operation, newOperation)

    def testNonTTYDoesNotReadOrStartThread(self):
        console, _, output, *_ = self.console()
        console.input.read = mock.Mock(side_effect = AssertionError('Must not consume non-TTY input'))
        console.start()
        self.assertIsNone(console._thread)
        self.assertIn('disabled', output.getvalue())

    def testChildExitNotificationIsThrottledAndRespectsSetting(self):
        console, _, output, _, _, clock = self.console()
        child = mock.Mock()
        child.is_alive.return_value = False
        console.processes['TRADEMANAGER'] = child
        console.process()
        console.process()
        child.is_alive.assert_called_once_with()
        clock.return_value = 2
        console.process()
        self.assertEqual(output.getvalue().count('exited unexpectedly'), 1)
        console.settings['showCriticalErrors'] = False
        console.processes['DATAMANAGER'] = mock.Mock()
        clock.return_value = 4
        console.process()
        console.processes['DATAMANAGER'].is_alive.assert_not_called()

    def testLiveQueriesNeverPrintUnexpectedAccountFields(self):
        console, ipc, output, *_ = self.console()
        self.command(console, 'account status account-1')
        self.assertEqual(ipc.requests[0]['functionParams'], {'section': 'account', 'code': 'account-1'})
        ipc.reply(0, {'result': True, 'items': [{'id': 'account-1', 'virtual': True, 'status': 'READY',
                                               'apiKey': 'secret', 'nested': {'password': 'hidden'}}]})
        self.assertIn('account-1', output.getvalue())
        self.assertNotIn('secret', output.getvalue())
        self.assertNotIn('apiKey', output.getvalue())

    def testResearchJobsHideLogsAndConnectionWeights(self):
        console, ipc, output, *_ = self.console('research-core')
        self.command(console, 'model info model-a')
        ipc.reply(0, {'result': True, 'neuralNetworks': {'model-a': {'status': 'READY', 'type': 'MLP',
                       'connections': [1, 2], 'trainingLogs': 'hidden', 'hashedControlKey': 'secret'}},
                      'lastError': {'traceback': 'hidden-error'}, 'storageError': None})
        self.assertIn('model-a', output.getvalue())
        self.assertNotIn('hidden', output.getvalue())
        self.assertNotIn('secret', output.getvalue())
        self.assertNotIn('connections', output.getvalue())

    def testSimulatorDisableFalseMeansConfirmedInactive(self):
        console, ipc, output, *_ = self.console('research-core')
        self.command(console, 'simulator disable all')
        self.assertEqual(ipc.requests[0]['targetProcess'], 'SIMULATIONMANAGER')
        self.assertEqual(ipc.requests[0]['functionParams'], {'targetSimulatorIndex': 'all', 'activation': False})
        ipc.reply(0, {'responseOn': 'SIMULATORACTIVATION', 'result': False, 'message': 'All inactive'})
        self.assertIn('activation confirmed', output.getvalue())
        self.assertNotIn('not confirmed', output.getvalue())

    def testSimulatorStatusIncludesManagerActivation(self):
        console, ipc, output, *_ = self.console('research-core')
        self.command(console, 'simulator status SIMULATOR0')
        ipc.reply(0, {'result': True, 'simulators': [{'name': 'SIMULATOR0', 'active': False,
                                                    'simulations': ['sim-a']}], 'simulations': {}})
        self.assertIn('"active": false', output.getvalue())
        self.assertIn('sim-a', output.getvalue())

    def testRealPromptToolkitInputCompletionCtrlCAndEOF(self):
        from prompt_toolkit import PromptSession
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        console, _, output, *_ = self.console(config = {'CLI': {'historySize': 2}})
        sessions = []

        def createSession(**kwargs):
            session = PromptSession(**kwargs)
            sessions.append(session)
            return session

        async def exercise(pipe):
            task = asyncio.create_task(console._readCommands())
            try:
                for _ in range(200):
                    if sessions and sessions[0].app.is_running:
                        break
                    await asyncio.sleep(0.01)
                self.assertTrue(sessions[0].app.is_running)
                console.notify('A diagnostic above the prompt')
                pipe.send_text('discard this\x03help\n')
                for _ in range(200):
                    if not console._commands.empty():
                        break
                    await asyncio.sleep(0.01)
                self.assertFalse(console._commands.empty())
                pipe.send_text('\x04')
                await asyncio.wait_for(task, 3)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions = True)

        with create_pipe_input() as pipe, \
             mock.patch('prompt_toolkit.input.create_input', return_value = pipe), \
             mock.patch('prompt_toolkit.output.create_output', return_value = DummyOutput()), \
             mock.patch('prompt_toolkit.PromptSession', side_effect = createSession):
            asyncio.run(exercise(pipe))
        queued = []
        while not console._commands.empty():
            queued.append(console._commands.get_nowait()[1])
        self.assertEqual(queued, ['help'])
        self.assertTrue(console._shutdownRequested.is_set())
        self.assertIn('A diagnostic above the prompt', output.getvalue())
        self.assertIsNotNone(sessions[0].completer)
        self.assertIn('help', sessions[0].history.get_strings())

    def testRealPromptToolkitEOFBypassesFullQueue(self):
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        console, ipc, _, _, stop, _ = self.console()
        for _ in range(console._commands.maxsize):
            console.submit('analyzer rebalance')

        async def exercise(pipe):
            task = asyncio.create_task(console._readCommands())
            try:
                for _ in range(200):
                    if console._inputTask is not None:
                        break
                    await asyncio.sleep(0.01)
                pipe.send_text('\x04')
                await asyncio.wait_for(task, 3)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions = True)

        with create_pipe_input() as pipe, \
             mock.patch('prompt_toolkit.input.create_input', return_value = pipe), \
             mock.patch('prompt_toolkit.output.create_output', return_value = DummyOutput()):
            asyncio.run(exercise(pipe))
        console.process()
        stop.assert_called_once_with()
        self.assertEqual(ipc.requests, [])

    def testRealPromptToolkitCancellationClosesInput(self):
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        console, *_ = self.console()

        async def exercise():
            task = asyncio.create_task(console._readCommands())
            for _ in range(200):
                if console._inputTask is not None:
                    break
                await asyncio.sleep(0.01)
            self.assertIsNotNone(console._inputTask)
            console.close()
            await asyncio.wait_for(task, 3)

        with create_pipe_input() as pipe, \
             mock.patch('prompt_toolkit.input.create_input', return_value = pipe), \
             mock.patch('prompt_toolkit.output.create_output', return_value = DummyOutput()), \
             mock.patch.object(pipe, 'close', wraps = pipe.close) as closeInput:
            asyncio.run(exercise())
            closeInput.assert_called_once_with()
