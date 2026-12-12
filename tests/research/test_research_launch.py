"""Offline research-launch regressions using permanent examples and real pipe input."""
import asyncio
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from common.cli.console import CoreConsole
from research.core.cli.launch import MAX_INPUT_BYTES, parseStart, readInput


PROJECT = Path(__file__).resolve().parents[2]


class FakeIPC:
    def __init__(self):
        self.requests = []
        self.canceled = []

    def sendFAR(self, **kwargs):
        self.requests.append(kwargs)
        return len(self.requests)

    def cancelFAR(self, requestID):
        self.canceled.append(requestID)

    def reply(self, result, responder = None):
        item = self.requests[-1]
        item['farrHandler'](responder or item['targetProcess'], len(self.requests), result)


class ResearchLaunchTests(unittest.TestCase):
    def console(self, program = 'research-core'):
        output = io.StringIO()
        ipc = FakeIPC()
        clock = mock.Mock(return_value = 0)
        console = CoreConsole(PROJECT, program, {}, ipc, {}, mock.Mock(), output = output,
                              input = io.StringIO(), logViewer = mock.Mock(), clock = clock)
        self.addCleanup(console.close)
        return console, ipc, output, clock

    def pipeExercise(self, console, exercise):
        from prompt_toolkit import PromptSession
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        sessions = []

        def createSession(**kwargs):
            result = PromptSession(**kwargs)
            sessions.append(result)
            return result

        async def waitFor(predicate):
            for _ in range(300):
                if predicate():
                    return
                await asyncio.sleep(0.01)
            self.fail('The expected prompt or bounded MAIN queue item did not appear.')

        async def run(pipe):
            task = asyncio.create_task(console._readCommands())
            try:
                await waitFor(lambda: sessions and sessions[0].app.is_running)
                await exercise(pipe, sessions, waitFor)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions = True)

        with create_pipe_input() as pipe, \
             mock.patch('prompt_toolkit.input.create_input', return_value = pipe), \
             mock.patch('prompt_toolkit.output.create_output', return_value = DummyOutput()), \
             mock.patch('prompt_toolkit.PromptSession', side_effect = createSession):
            asyncio.run(run(pipe))
        return sessions

    def testExamplePathsAndWindowsQuoting(self):
        for kind in ('simulation', 'training'):
            expected = readInput(PROJECT, kind, 'example.json')
            self.assertEqual(expected, readInput(PROJECT, kind, f'scripts/research/{kind}/example.json'))
            self.assertEqual(expected, readInput(PROJECT, kind, str(PROJECT / 'scripts' / 'research' / kind / 'example.json')))
        self.assertEqual(parseStart('training start --file "C:\\Project Files\\scripts\\research\\training\\example.json"'),
                         ('training', 'C:\\Project Files\\scripts\\research\\training\\example.json'))
        self.assertEqual(parseStart('simulation start'), ('simulation', None))
        self.assertIsNone(parseStart('training list'))
        for text in ('simulation start --file', 'training start --unknown', 'training start a.json b.json'):
            with self.subTest(text = text), self.assertRaises(ValueError):
                parseStart(text)

    def testInvalidFilesAreBoundedUTF8ObjectsWithoutTemporaryFiles(self):
        for name in ('../training/example.json', '../../../tests/run_tests.py', 'missing.json'):
            with self.subTest(name = name), self.assertRaises((ValueError, OSError)):
                readInput(PROJECT, 'simulation', name)
        badInputs = (b'[]', b'\xff', b'{', b'{"x":NaN}', b'{"x":1,"x":2}',
                     b'{"x":' + b'9' * 5000 + b'}', b' ' * (MAX_INPUT_BYTES + 1))
        for raw in badInputs:
            with self.subTest(length = len(raw)), \
                 mock.patch.object(Path, 'open', return_value = io.BytesIO(raw)), \
                 self.assertRaises(ValueError):
                readInput(PROJECT, 'simulation', 'example.json')
        with mock.patch.object(Path, 'is_symlink', return_value = True), self.assertRaises(ValueError):
            readInput(PROJECT, 'simulation', 'example.json')

    def testSimulationFileConfirmationQueuesOnlyOnMainAndDoesNotReplay(self):
        console, ipc, output, clock = self.console()

        async def exercise(pipe, sessions, waitFor):
            pipe.send_text('simulation start --file example.json\n')
            await waitFor(lambda: len(sessions) == 2 and sessions[1].app.is_running)
            self.assertEqual(ipc.requests, [])
            pipe.send_text('yes\n')
            await waitFor(lambda: not console._commands.empty())
            self.assertEqual(ipc.requests, [])
            console.process()
            self.assertEqual(ipc.requests[0]['functionID'], 'addSimulation')
            self.assertEqual(ipc.requests[0]['targetProcess'], 'SIMULATIONMANAGER')
            ipc.reply({'responseOn': 'ADDREQUEST', 'result': True, 'message': 'untrusted secret'})
            await waitFor(lambda: 'accepted into the manager queue' in output.getvalue())
            clock.return_value = 40
            console.process()
            self.assertEqual(len(ipc.requests), 1)

        self.pipeExercise(console, exercise)
        self.assertNotIn('untrusted secret', output.getvalue())

    def testTrainingKeyIsMaskedHistoryFreeAndReplyIsSanitized(self):
        console, ipc, output, _ = self.console()
        secret = 'private-control-key-777'

        async def exercise(pipe, sessions, waitFor):
            pipe.send_text('training start example.json\n')
            await waitFor(lambda: len(sessions) == 2 and sessions[1].app.is_running)
            self.assertTrue(sessions[1].is_password)
            self.assertEqual(ipc.requests, [])
            pipe.send_text(secret)
            await waitFor(lambda: sessions[1].default_buffer.text == secret)
            console.notify('A manager diagnostic while entering the hidden key')
            await waitFor(lambda: 'A manager diagnostic' in output.getvalue())
            self.assertEqual(sessions[1].default_buffer.text, secret)
            pipe.send_text('\n')
            await waitFor(lambda: sessions[1].app.is_running and not sessions[1].is_password)
            pipe.send_text('y\n')
            await waitFor(lambda: not console._commands.empty())
            console.process()
            self.assertEqual(ipc.requests[0]['functionID'], 'runTraining')
            self.assertEqual(ipc.requests[0]['functionParams']['controlKey'], secret)
            ipc.reply({'responseOn': 'RUNTRAININGREQUEST', 'result': False, 'message': secret})
            await waitFor(lambda: 'rejected by manager' in output.getvalue())
            for session in sessions:
                self.assertNotIn(secret, session.history.get_strings())
                self.assertNotIn(secret, session.default_buffer.text)

        self.pipeExercise(console, exercise)
        self.assertNotIn(secret, output.getvalue())

    def testTrainingStepByStepUsesRealPromptAndExistingWorkerParameters(self):
        console, ipc, output, _ = self.console()
        answers = ['BTCUSDT_MLP', 'BTCUSDT', '2024/01/01 00:00', '2024/02/01 00:00',
                   'Adam', '', '', '', '', '', 'MSE', '', '10', '64', '0.001', '0.01']

        async def exercise(pipe, sessions, waitFor):
            pipe.send_text('training start\n')
            await waitFor(lambda: len(sessions) == 2 and sessions[1].app.is_running)
            for answer in answers:
                previous = sessions[1].message
                self.assertFalse(sessions[1].is_password)
                pipe.send_text(answer + '\n')
                await waitFor(lambda: sessions[1].app.is_running and sessions[1].message != previous)
            self.assertTrue(sessions[1].is_password)
            pipe.send_text('interactive-private-key\n')
            await waitFor(lambda: sessions[1].app.is_running and not sessions[1].is_password)
            pipe.send_text('yes\n')
            await waitFor(lambda: not console._commands.empty())
            self.assertEqual(ipc.requests, [])
            console.process()
            params = ipc.requests[0]['functionParams']
            self.assertEqual(params['neuralNetworkCode'], 'BTCUSDT_MLP')
            self.assertEqual(params['optimizer']['type'], 'Adam')
            self.assertEqual(params['optimizer']['params']['betas'], (0.9, 0.999))
            self.assertEqual(params['controlKey'], 'interactive-private-key')
            self.assertEqual(params['nEpochs'], 10)
            ipc.reply({'responseOn': 'RUNTRAININGREQUEST', 'result': True})
            await waitFor(lambda: 'accepted into the manager queue' in output.getvalue())

        sessions = self.pipeExercise(console, exercise)
        self.assertNotIn('interactive-private-key', output.getvalue())
        self.assertEqual(sessions[1].history.get_strings(), [])

    def testSimulationStepByStepConvertsJSONFieldsIntoWorkerTypes(self):
        console, ipc, output, _ = self.console()

        async def exercise(pipe, sessions, waitFor):
            pipe.send_text('simulation start\n')
            await waitFor(lambda: len(sessions) == 2 and sessions[1].app.is_running)
            for _ in range(100):
                label = sessions[1].message
                if label == 'Start simulation? [y/N]: ':
                    break
                answer = ''
                if label.startswith('Simulation start '):
                    answer = '2026-01-01T00:00:00Z'
                elif label.startswith('Simulation end '):
                    answer = '2026-01-02T00:00:00Z'
                pipe.send_text(answer + '\n')
                await waitFor(lambda: sessions[1].app.is_running and sessions[1].message != label)
            else:
                self.fail('Simulation prompts did not reach confirmation.')
            pipe.send_text('yes\n')
            await waitFor(lambda: not console._commands.empty())
            self.assertEqual(ipc.requests, [])
            console.process()
            params = ipc.requests[0]['functionParams']
            self.assertIsNone(params['simulationCode'])
            self.assertIsInstance(params['assets']['USDT']['_positionSymbols'], set)
            self.assertIn(0, params['currencyAnalysisConfigurations']['SMA20'])
            ipc.reply({'responseOn': 'ADDREQUEST', 'result': True, 'simulationCode': 'USC0',
                       'simulator': 'SIMULATOR2', 'active': False})
            await waitFor(lambda: 'simulator enable 2' in output.getvalue())
            self.assertIn('USC0', output.getvalue())
            self.assertIn('SIMULATOR2', output.getvalue())

        self.pipeExercise(console, exercise)

    def testQueueSaturationDiscardsPreparedInputWithoutRetry(self):
        console, ipc, output, _ = self.console()
        for _ in range(console._commands.maxsize):
            self.assertTrue(console.submit('help'))

        async def yes(label, secret = False):
            return 'yes'

        asyncio.run(console.role.readCommand('simulation start example.json', yes))
        self.assertEqual(console.role._launches, {})
        self.assertEqual(ipc.requests, [])
        self.assertIn('Command queue is full', output.getvalue())

    def testCtrlCAndDeclinedConfirmationRestoreCommandPrompt(self):
        for cancel in ('\x03', 'no\n'):
            with self.subTest(cancel = repr(cancel)):
                console, ipc, output, _ = self.console()

                async def exercise(pipe, sessions, waitFor):
                    pipe.send_text('simulation start example.json\n')
                    await waitFor(lambda: len(sessions) == 2 and sessions[1].app.is_running)
                    pipe.send_text(cancel)
                    await waitFor(lambda: sessions[0].app.is_running)
                    pipe.send_text('help\n')
                    await waitFor(lambda: not console._commands.empty())
                    console.process()
                    await waitFor(lambda: 'simulation start' in output.getvalue())
                    self.assertEqual(ipc.requests, [])
                    self.assertIn('simulation start', output.getvalue())

                self.pipeExercise(console, exercise)
                self.assertIn('canceled', output.getvalue())

    def testInvalidInputAndQueueInjectionCannotSendIPC(self):
        console, ipc, output, _ = self.console()

        async def exercise(pipe, sessions, waitFor):
            pipe.send_text('simulation start ../training/example.json\n')
            await waitFor(lambda: 'input error' in output.getvalue())
            await waitFor(lambda: sessions[0].app.is_running)
            pipe.send_text('help\n')
            await waitFor(lambda: not console._commands.empty())
            console.process()

        self.pipeExercise(console, exercise)
        console._commands.put_nowait(('research-launch', object()))
        console.submit('ipc send runTraining')
        console.submit('training start example.json')
        console.process()
        self.assertEqual(ipc.requests, [])
        live, liveIPC, *_ = self.console('live-core')
        with self.assertRaises(ValueError):
            live.request('No', 'runTraining', {}, lambda result: None)
        self.assertEqual(liveIPC.requests, [])

    def testTimeoutFailureAndStaleTokenNeverRetry(self):
        from research.core.cli import simulation_input
        for failure in ('timeout', 'send', 'unconfirmed'):
            with self.subTest(failure = failure):
                console, ipc, output, clock = self.console()
                token = object()
                console.role._launches[token] = ('simulation', simulation_input.validate(readInput(PROJECT, 'simulation', 'example.json')))
                if failure == 'send':
                    ipc.sendFAR = mock.Mock(side_effect = RuntimeError('private-error-text'))
                console._commands.put_nowait(('research-launch', token))
                console._commands.put_nowait(('research-launch', token))
                console.process()
                if failure == 'timeout':
                    clock.return_value = 50
                    console.process()
                    self.assertEqual(len(ipc.canceled), 1)
                elif failure == 'unconfirmed':
                    ipc.reply({'result': True, 'message': 'private-error-text'})
                console.process()
                self.assertLessEqual(len(ipc.requests), 1)
                self.assertIn('No retry was sent', output.getvalue())
                self.assertNotIn('private-error-text', output.getvalue())

    def testInvalidAnalysisReplyExplainsIndicatorSettingsWithoutEchoingManagerText(self):
        from research.core.cli import simulation_input
        console, ipc, output, _ = self.console()
        token = object()
        console.role._launches[token] = ('simulation', simulation_input.validate(readInput(PROJECT, 'simulation', 'example.json')))
        console._commands.put_nowait(('research-launch', token))
        console.process()
        ipc.reply({'responseOn': 'ADDREQUEST', 'result': False, 'reason': 'INVALID_ANALYSIS',
                   'message': 'private-manager-detail'})
        self.assertIn('currency analysis settings', output.getvalue())
        self.assertIn('no indicator lines are active', output.getvalue())
        self.assertNotIn('duplicate simulation codes', output.getvalue())
        self.assertNotIn('private-manager-detail', output.getvalue())
        console.process()
        self.assertEqual(len(ipc.requests), 1)

    def testShutdownDiscardsPreparedLaunchWithoutDispatch(self):
        from research.core.cli import simulation_input
        console, ipc, _, _ = self.console()
        token = object()
        console.role._launches[token] = ('simulation', simulation_input.validate(readInput(PROJECT, 'simulation', 'example.json')))
        console._commands.put_nowait(('research-launch', token))
        console.submit('exit')
        console.process()
        console.role.dispatchLaunch(token)
        self.assertEqual(ipc.requests, [])
        self.assertEqual(console.role._launches, {})
        console.terminate.assert_called_once_with()

    def testShutdownReportsUnconfirmedTrainingWithoutExposingInput(self):
        console, ipc, output, _ = self.console()
        console.request('Training start', 'runTraining', {'controlKey': 'private-control-key'},
                        mock.Mock(), sensitive = True)
        console.stopInput()
        ipc.reply({'responseOn': 'RUNTRAININGREQUEST', 'result': True})
        console.process()
        self.assertEqual(len(ipc.requests), 1)
        self.assertEqual(ipc.canceled, [1])
        self.assertIn('outcome may be unknown', output.getvalue())
        self.assertNotIn('private-control-key', output.getvalue())
