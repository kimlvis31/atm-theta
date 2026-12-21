"""Offline research-launch regressions using permanent examples and real pipe input."""
import asyncio
import io
import json
import os
import queue
import time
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
    def testSavedBinResultThroughRealLocalIPC(self):
        from common.comm.ipc import IPCAssistant
        from research.core.simulation.results.result_store import ResultWorker, writeResult
        queues = {name: queue.Queue() for name in ('MAIN', 'SIMULATIONMANAGER')}
        source = IPCAssistant('MAIN', queues)
        manager = IPCAssistant('SIMULATIONMANAGER', queues)
        self.addCleanup(source.terminate)
        self.addCleanup(manager.terminate)
        worker = ResultWorker(PROJECT, manager)
        worker.start()
        self.addCleanup(worker.terminate)
        saved = io.BytesIO()
        writeResult(saved, 'saved-code', {'tradeLogs': [{'timestamp': index, 'price': 9,
                    'controlKey': 'private-control-key'} for index in range(25)]})
        path = mock.Mock()
        path.open.side_effect = lambda mode: io.BytesIO(saved.getvalue())
        output = io.StringIO()
        console = CoreConsole(PROJECT, 'research-core', {}, source, {}, mock.Mock(),
                              output = output, input = io.StringIO(), logViewer = mock.Mock())
        self.addCleanup(console.close)
        with mock.patch.object(worker.store, 'resultPath', return_value = path):
            console.submit('simulation result saved-code trades 20')
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and '"total": 25' not in output.getvalue():
                console.process()
                manager.processFARs()
                source.processFARRs()
                time.sleep(0.005)
        self.assertIn('"total": 25', output.getvalue())
        self.assertIn('"timestamp": 20', output.getvalue())
        self.assertNotIn('private-control-key', output.getvalue())
        path.open.assert_called_once_with('rb')

    def testQueueFiltersOnlyQueuedTrainingAndRejectsSimulatorQueue(self):
        from research.core.cli.commands import ResearchCommands
        console = mock.Mock()
        commands = ResearchCommands(console)
        with self.assertRaises(ValueError):
            commands.execute('simulator', ['queue'])
        commands.execute('training', ['queue'])
        callback = console.request.call_args.args[3]
        callback({'result': True, 'processes': {
            'queued': {'status': 'QUEUED', 'processType': 'TRAINING', 'completion_ETC_s': None},
            'active': {'status': 'TRAINING', 'processType': 'TRAINING'},
            'performance': {'status': 'QUEUED', 'processType': 'PERFORMANCETEST'}}})
        self.assertEqual([row['code'] for row in console.show.call_args.args[0]['items']], ['queued'])

    def testSavedResultPageOmitsCredentialsAndPaginates(self):
        from research.core.cli.result_view import resultPage
        data = {'tradeLogs': [{'timestamp': index, 'price': 3, 'controlKey': 'private-control-key',
                               'tradeControlTracker': {'secret': 'private-tracker'}} for index in range(25)]}
        first = resultPage(data, 'trades', 0, 20)
        second = resultPage(data, 'trades', first['nextOffset'], 20)
        self.assertEqual(first['total'], 25)
        self.assertEqual(len(first['items']), 20)
        self.assertEqual(second['items'][0]['timestamp'], 20)
        self.assertIsNone(second['nextOffset'])
        self.assertNotIn('private', json.dumps(first))
        self.assertNotIn('tradeControlTracker', json.dumps(first))
        with self.assertRaises(ValueError):
            resultPage(data, 'trades', 0, 21)

    def testResultSummaryAndReportKeepExistingNumbers(self):
        from research.core.cli.result_view import resultPage
        data = {'simulationSummary': {'USDT': {'gains': 123.5, 'controlKey': 'hidden'}},
                'periodicReports': {123: {'USDT': {'walletBalance_close': 456.5}}}}
        summary = resultPage(data, 'summary', 0, 20)
        reports = resultPage(data, 'reports', 0, 20)
        self.assertEqual(summary['items'], [{'key': 'USDT', 'values': {'gains': 123.5}}])
        self.assertEqual(reports['items'][0]['values']['USDT']['walletBalance_close'], 456.5)

    def testResearchResultCommandsUseReadOnlyPageRoutes(self):
        from research.core.cli.commands import ResearchCommands
        console = mock.Mock()
        commands = ResearchCommands(console)
        commands.execute('simulation', ['result', 'saved-code', 'trades', '20'])
        call = console.request.call_args
        self.assertEqual(call.args[1], 'getSimulationResultPage')
        self.assertEqual(call.args[2], {'simulationCode': 'saved-code', 'dataName': 'trades', 'offset': 20, 'limit': 20})
        self.assertEqual(call.kwargs['target'], 'SIMULATIONMANAGER')
        commands.execute('training', ['result', 'model-code', '20'])
        self.assertEqual(console.request.call_args.args[1], 'getResearchTrainingResult')
        self.assertEqual(console.request.call_args.args[2], {'neuralNetworkCode': 'model-code', 'offset': 20})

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
                   'Adam', '', '', '', '', '', 'MSE', '', '10', '64', '0.001', '0.01', '']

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
            self.assertEqual(params['trainingPrecision'],32)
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


class _HistoricalGPUReplay:
    """Test-only source overlay for the fixed 50-symbol PATHFINDER comparison."""
    def __init__(self, test):
        self.test, self.revision = test,'2b6d32d'

    def __enter__(self):
        from contextlib import ExitStack
        import hashlib
        import importlib
        import subprocess
        import sys
        import types
        root = 'src/research/core/simulation/'
        # The two unchanged registry modules are reloaded with their historical
        # dependencies so descriptor classes and decoder dictionaries stay local
        # to this test. The Simulation lifecycle, account and IPC are unchanged.
        suffixes = ('gpu.strategies','gpu.strategy_registry','gpu.reports','gpu.tef',
            'gpu.analysis','gpu.pipeline','gpu.parallel_analysis','gpu.streaming_work',
            'gpu.nna','nna_inference','gpu.ivp','gpu.streaming','gpu.streaming_nna',
            'gpu.mixed_strategies','gpu.engine')
        files = {suffix:root+suffix.replace('.','/')+'.py' for suffix in suffixes}
        cuda_files = (root+'gpu/simulation.cu',
            'sys/data/common/market-analysis/interpreted_volume_profile/analysis.cu')
        changed = subprocess.check_output(['git','diff','--name-only',self.revision,'--',root,
            'sys/data/common/market-analysis','sys/data/common/trading_strategies'],cwd=PROJECT).decode().splitlines()
        changed = {name for name in changed if Path(name).suffix in ('.py','.cu','.cuh')}
        self.test.assertFalse(changed-set(files.values())-set(cuda_files),
            'Historical GPU comparison requires a fresh audit of changed execution sources')
        blobs = {name:subprocess.check_output(['git','show',self.revision+':'+name],cwd=PROJECT).decode('utf-8')
                 for name in (*files.values(),*cuda_files)}
        self.cuda_reads = dict.fromkeys(cuda_files,0)
        reads, revision = self.cuda_reads,self.revision
        class HistoricalPath(type(Path())):
            def read_text(self, *args, **kwargs):
                try: name = self.resolve().relative_to(PROJECT).as_posix()
                except ValueError: name = None
                if name in reads:
                    reads[name] += 1
                    return blobs[name]
                return super().read_text(*args,**kwargs)
        current = {suffix:importlib.import_module('research.core.simulation.'+suffix) for suffix in suffixes}
        self.stack = ExitStack()
        try:
            for suffix in suffixes:
                name = 'research.core.simulation.'+suffix
                module = types.ModuleType(name)
                module.__file__,module.__package__ = current[suffix].__file__,current[suffix].__package__
                self.stack.callback(sys.modules.__setitem__,name,current[suffix])
                sys.modules[name] = module
                parent,attribute = name.rsplit('.',1)
                self.stack.enter_context(mock.patch.object(sys.modules[parent],attribute,module,create=True))
                exec(compile(blobs[files[suffix]],'git:'+revision+'/'+files[suffix],'exec'),vars(module))
                if 'Path' in vars(module): module.Path = HistoricalPath
            filename = sys.modules['research.core.simulation.gpu.engine'].GPUSimulator.evaluate.__code__.co_filename
            self.test.assertTrue(filename.startswith('git:'+revision+'/'))
            print('HISTORICAL_GPU_SCOPE','GPU-only end-to-end; no CPU observer or stage profiler',
                  'revision',revision,'account_lifecycle_IPC_and_unchanged_installed_sources_shared',flush=True)
            print('HISTORICAL_GPU_LOADED_PYTHON',json.dumps({name:hashlib.sha256(blobs[name].encode()).hexdigest()
                for name in files.values()},sort_keys=True),flush=True)
            print('HISTORICAL_GPU_CHANGED_EXECUTION_SOURCES',json.dumps(sorted(changed)),flush=True)
            return self
        except BaseException:
            self.stack.close()
            raise

    def report(self):
        for name,count in self.cuda_reads.items():
            self.test.assertGreater(count,0,'Historical CUDA source was not used: '+name)
        print('HISTORICAL_GPU_USED_CUDA',self.revision,json.dumps(self.cuda_reads,sort_keys=True),flush=True)

    def __exit__(self, *exception):
        self.stack.close()


class _LedgerAB:
    """Opt-in, engine-only ABBA using identical inputs from one real replay."""
    def __init__(self, test):
        import inspect
        from research.core.simulation.gpu.engine import GPUSimulator
        self.test = test
        self.code = GPUSimulator.evaluate.__code__
        self.names = tuple(inspect.signature(GPUSimulator.evaluate).parameters)[1:]
        self.calls = 0
        self.active = False

    def start(self):
        import sys
        self.previous_profile = sys.getprofile()
        self.active = True
        sys.setprofile(self.observe)

    def stop(self):
        if self.active:
            import sys
            sys.setprofile(self.previous_profile)
            self.active = False

    def observe(self, frame, event, result):
        if self.previous_profile:
            self.previous_profile(frame, event, result)
        if frame.f_code is not self.code:
            return
        if event == 'call':
            self.calls += 1
            self.inputs = {name:frame.f_locals[name] for name in self.names}
        elif event == 'return' and result is not None:
            self.plan = {name:frame.f_locals.get(name) for name in ('split_account_history','compact','pipelined','block_size')}

    def run(self):
        import ctypes
        import hashlib
        import inspect
        import subprocess
        import sys
        import types
        import numpy as np
        import torch
        from research.core.simulation.gpu import engine, runtime
        self.stop()
        test = self.test
        test.assertEqual(self.calls, 1, 'Ledger AB requires exactly one original evaluate call')
        test.assertEqual(tuple(self.inputs['prices'].shape), (50,1440,4))
        test.assertEqual(self.inputs['analysis'].shape[:2], (50,1440))
        test.assertEqual(self.inputs['precision'], 64)
        test.assertEqual(self.inputs['operation'], 'simulation')
        test.assertTrue(self.inputs['record_events'])
        test.assertFalse(self.inputs['partial_limit_fills'])
        test.assertTrue(self.inputs['consider_slippage'])
        test.assertEqual(sum(config.isolated for config in self.inputs['configs']),25)
        test.assertIsNone(self.inputs['continuation'])
        test.assertFalse(self.inputs['return_continuation'])
        test.assertTrue(all(c.order_type == 'MARKET' for c in self.inputs['configs']))
        revision = os.environ.get('ATM_RESEARCH_LEDGER_BASE', '17ad6e9')
        test.assertIn(revision, ('17ad6e9','e2027c3','8ec1d8c','3d97aee','dccf188'))
        directory = 'src/research/core/simulation/gpu/'
        def blob(name):
            return subprocess.check_output(['git','show',revision+':'+directory+name], cwd=PROJECT).decode('utf-8-sig')
        historical = {name:blob(name) for name in ('engine.py','simulation.cu','orders.cuh')}
        # Only this separately loaded module's Path reads historical CUDA blobs.
        # No source text, live module, operational object, or pathlib global is patched.
        class HistoricalPath:
            def __init__(self, value): self.path = Path(value)
            def with_name(self, name): return HistoricalPath(self.path.with_name(name))
            def read_text(self, **options):
                if self.path.parent == Path(engine.__file__).parent and self.path.name in ('simulation.cu','orders.cuh'):
                    return historical[self.path.name]
                return self.path.read_text(**options)
            def __getattr__(self, name): return getattr(self.path, name)
        module_name = 'research.core.simulation.gpu._ledger_ab_' + revision
        test.assertNotIn(module_name, sys.modules)
        previous = types.ModuleType(module_name)
        previous.__file__, previous.__package__ = engine.__file__, engine.__package__
        sys.modules[module_name] = previous
        try:
            exec(compile(historical['engine.py'], 'git:'+revision+'/engine.py', 'exec'), previous.__dict__)
            previous.Path = HistoricalPath
            test.assertEqual(tuple(inspect.signature(previous.GPUSimulator.evaluate).parameters)[1:], self.names)
            implementations = {'A_previous':previous.GPUSimulator(), 'B_current':engine.GPUSimulator()}
            def input_digest():
                digest = hashlib.sha256()
                for name,value in self.inputs.items():
                    digest.update(name.encode())
                    if isinstance(value,torch.Tensor):
                        digest.update(str((value.shape,value.dtype)).encode())
                        digest.update(value.detach().cpu().numpy().tobytes())
                    else:
                        digest.update(repr(value).encode())
                return digest.hexdigest()
            initial_digest = input_digest()
            def snapshot(result):
                active = (result.events[...,0] != 0).any(-1)
                return {name:value.detach().cpu().clone() for name,value in (
                    ('stats',result.stats), ('positions',result.positions), ('events',result.events),
                    ('account_history',result.account_history), ('event_states',result.event_states[active]),
                    ('event_tracker',result.event_tracker[active]))}
            def compare(actual, expected):
                for name in expected:
                    torch.testing.assert_close(actual[name],expected[name],rtol=0,atol=0,equal_nan=True,msg=name)
            def output_digest(output):
                digest = hashlib.sha256()
                for name,value in output.items():
                    array = value.numpy().copy()
                    array[np.isnan(array)] = np.nan
                    array[array == 0] = 0  # Canonicalize numerical zero only.
                    digest.update(name.encode())
                    digest.update(array.tobytes())
                return digest.hexdigest()
            print('LEDGER_AB_SCOPE', 'DIAGNOSTIC ONLY; engine evaluation on reused real input; excludes DB, analysis, reports and saving',
                  'original_fixture_and_saved_result_are_not_speed_measurements', 'baseline',revision,'plan',self.plan,
                  'input_sha256',initial_digest,flush=True)
            reference = None
            timings = dict.fromkeys(implementations)
            timings = {name:[] for name in timings}
            for warm,order in ((True,tuple(implementations)),(False,('A_previous','B_current','B_current','A_previous'))):
                for name in order:
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    tick = time.perf_counter()
                    result = implementations[name].evaluate(**self.inputs)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter()-tick
                    peak = torch.cuda.max_memory_allocated()-base
                    result.fill_events()
                    observed = snapshot(result)
                    del result
                    if reference is None: reference = observed
                    else: compare(observed,reference)
                    if not warm: timings[name].append(seconds)
                    print('LEDGER_AB_WARMUP' if warm else 'LEDGER_AB_ENGINE_ONLY',name,
                          'seconds',seconds,'peak_additional_cuda_bytes',peak,
                          'initialized_outputs_sha256',output_digest(observed),flush=True)
                    del observed
            test.assertEqual(input_digest(),initial_digest,'Ledger AB mutated an input')
            # Driver attributes are read from already compiled functions. Local
            # bytes include fixed local arrays and must not be called spill bytes.
            current_tail = Path(engine.__file__).with_name('simulation.cu').read_text(encoding='utf-8').split('// THETA_ORDER_HELPERS')[-1]
            for key,kernel in tuple(runtime._runtime.kernels.items()):
                source = key[1]
                if kernel.name not in ('simulate_candidates','finish_account_history') or '#define FIXED_SYMBOLS 50\n' not in source:
                    continue
                if source.endswith(current_tail):
                    which = 'B_current'
                elif source.endswith(historical['simulation.cu'].split('// THETA_ORDER_HELPERS')[-1]):
                    which = 'A_previous'
                else:
                    continue
                fields = {'max_threads_per_block':kernel.maxBlock,
                          'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
                          'split_account_history':int('#define THETA_ACCOUNT_HISTORY_SPLIT 1\n' in source)}
                with kernel.runtime.context(kernel.device):
                    for label,attribute in (('num_registers',4),('local_bytes',3),('static_shared_bytes',1)):
                        value = ctypes.c_int()
                        code = kernel.runtime.driver.cuFuncGetAttribute(ctypes.byref(value),attribute,kernel.function)
                        fields[label] = value.value if code == 0 else 'unavailable:'+str(code)
                print('LEDGER_AB_COMPILE',which,kernel.name,json.dumps(fields,sort_keys=True),flush=True)
            from statistics import median
            print('LEDGER_AB_RESULT','DIAGNOSTIC ENGINE ONLY',json.dumps(timings,sort_keys=True),
                  'previous_median',median(timings['A_previous']),'current_median',median(timings['B_current']),
                  'outputs_equal',True,'inputs_unchanged',True,flush=True)
        finally:
            sys.modules.pop(module_name, None)
            self.inputs.clear()


class _OrderCheckpoints:
    """Read existing Python/CUDA inputs and outputs without replacing producers."""
    def __init__(self, symbols):
        self.symbols = tuple(symbols)
        self.targets = {1719882360: 'ATOMUSDT', 1719922380: 'BNBUSDT'}
        self.previous = None
        self.active = False

    def start(self, mode):
        import sys
        self.stop()
        self.mode = mode
        self.previous = sys.getprofile()
        self.active = True
        sys.setprofile(self.observe)

    def stop(self):
        if self.active:
            import sys
            sys.setprofile(self.previous)
            self.active = False

    def emit(self, **values):
        print('ORDER_CHECKPOINT', self.mode, json.dumps(values, sort_keys=True, default=repr), flush=True)

    def observe(self, frame, event, result):
        if self.previous:
            self.previous(frame, event, result)
        name = frame.f_code.co_name
        if self.mode == 'CPU' and event == 'call' and name == '__orderCreationRequest_generate':
            values = frame.f_locals
            parent = frame.f_back.f_locals
            stamp, symbol = parent.get('timestamp'), values.get('symbol')
            if self.targets.get(stamp) != symbol:
                return
            simulation = values['self']
            positions = simulation._Simulation__positions
            definitions = simulation._Simulation__positions_def
            quote = definitions[symbol]['quoteAsset']
            asset = simulation._Simulation__assets[quote]
            wanted = ('quantity','entryPrice','currentPrice','allocatedBalance','isolatedWalletBalance',
                      'positionInitialMargin','unrealizedPNL','maintenanceMargin')
            self.emit(timestamp=stamp, symbol=symbol, stage='order_creation',
                request={key:values.get(key) for key in ('logicSource','side','quantity','price','orderType')},
                sizing={key:parent.get(key) for key in ('balance_allocated','balance_committed','balance_toCommit',
                    'balance_toEnter','balance_toEnter_eff','quantity_minUnit','th_tefVal')},
                asset={key:asset.get(key) for key in ('walletBalance','crossWalletBalance','isolatedWalletBalance',
                    'availableBalance','allocatableBalance','allocatedBalance','crossPositionInitialMargin','crossUnrealizedPNL')},
                positions={key:{field:value.get(field) for field in wanted} for key,value in positions.items()},
                allocation_order=list(simulation._Simulation__assets_def[quote]['_positionSymbols']))
        elif self.mode != 'CPU' and event == 'return' and name == 'evaluate' and frame.f_code.co_filename.endswith('gpu/engine.py'):
            self.gpu(frame.f_locals, result)
        elif self.mode != 'CPU' and event == 'return' and name == 'evaluate' and frame.f_code.co_filename.endswith('gpu\\engine.py'):
            self.gpu(frame.f_locals, result)

    def gpu(self, values, result):
        import torch
        if not values.get('record_events') or result is None or result.events is None:
            return
        times = values.get('timestamps')
        if not isinstance(times, torch.Tensor):
            return
        times = times.detach().cpu().tolist()
        for stamp,symbol in self.targets.items():
            if stamp not in times or symbol not in self.symbols:
                continue
            index, column = times.index(stamp), self.symbols.index(symbol)
            snapshots = values.get('account_snapshots')
            snapshot_rows = None if snapshots is None else snapshots[max(0,index-1):index+1].detach().cpu().tolist()
            events = result.events[index].detach().cpu().tolist()
            self.emit(timestamp=stamp, symbol=symbol, stage='engine_return',
                symbol_order=self.symbols, snapshot_columns='per symbol:quantity,entry,isolated_wallet,allocated; then cross,isolated_total',
                previous_and_current_snapshots=snapshot_rows,
                decision_closes=values['prices'][:,max(0,index-1),3].detach().cpu().tolist(),
                execution_closes=values['prices'][:,index,3].detach().cpu().tolist(),
                decision_analysis=values['analysis'][column,max(0,index-1)].detach().cpu().tolist(),
                actual_events=[row for group in events for row in group if row[0]],
                strategy_state=result.event_states[index,column].detach().cpu().tolist())


class _ReplayTimings:
    """Observe existing Research calls. Worker durations overlap the main timeline."""
    def __init__(self, test, mode, simulation):
        import sys
        import threading
        from collections import Counter
        from psycopg2.pool import ThreadedConnectionPool
        from common.market_data import reader
        from research.core.market_data.market import Worker
        from research.core.simulation.results.result_store import ResultStore
        from research.core.simulation.gpu import analysis, engine, pipeline
        import torch

        self.mode = mode
        self.seconds = Counter()
        self.calls = Counter()
        self.first = {}
        self.last = {}
        self.queries = []
        self.queryWindows = []
        self.buildWindows = []
        self.cpu = 0.
        details = os.environ.get('ATM_RESEARCH_PROFILE_IO') == 'confirm'
        stages = mode != 'CPU' and os.environ.get('ATM_RESEARCH_PROFILE_STAGES') == 'confirm'
        report_details = mode != 'CPU' and os.environ.get('ATM_RESEARCH_PROFILE_REPORTS') == 'confirm'
        methods = {'prepare': simulation._Simulation__prepareData,
                   'receive': simulation._Simulation__farr_onDataFetchResponse,
                   'dispatch': simulation._Simulation__sendMarketDataFetchRequests,
                   'save': simulation._Simulation__saveGPUCompatibleResults,
                   'file': ResultStore.save, 'query': reader.fetchMarketData}
        if mode == 'CPU':
            methods.update(analysis = simulation._Simulation__generateAnalysis,
                           strategy = simulation._Simulation__handleAnalysisResults,
                           trend = simulation._Simulation__updateWalletBalanceTrendAnalysis,
                           periodic = simulation._Simulation__updatePeriodicReport)
        else:
            from research.core.simulation.gpu.streaming import StreamingAnalysis
            methods.update(build = simulation._Simulation__buildGPUReplay,
                           stream = StreamingAnalysis.prepare,
                           market = pipeline.prepare_market, analysis = pipeline.PreparedMarket.build_features,
                           evaluate = engine.GPUSimulator.evaluate,
                           reports = simulation._Simulation__convertGPUReports,
                           release = simulation._Simulation__releaseGPUInputs)
        if details:
            from research.core.market_data.market import formatMarketRowsArrays
            methods.update(borrow = Worker._Worker__getReadConnection, give_back = Worker._Worker__putReadConnection,
                           pool_get = ThreadedConnectionPool.getconn, get_locked = ThreadedConnectionPool._getconn,
                           pool_put = ThreadedConnectionPool.putconn, put_locked = ThreadedConnectionPool._putconn,
                           connect = ThreadedConnectionPool._connect, format_rows = reader.formatMarketRows,
                           format_arrays = formatMarketRowsArrays, indicator = analysis.AnalysisCache.get)
        if stages:
            from research.core.simulation.gpu.streaming import IndicatorContinuation
            from research.core.simulation.gpu.runtime import compile_kernel
            methods.update(higher = StreamingAnalysis._higher, aggregate = pipeline._aggregate_cuda,
                           advance = IndicatorContinuation.advance, compile = compile_kernel)
        if mode != 'CPU' and (stages or details):
            methods.update(pack_market = StreamingAnalysis._pack_market,
                           transfer_market = StreamingAnalysis._transfer_market)
        if report_details:
            import gc
            from research.core.simulation.gpu.runtime import _Kernel
            methods['kernel'] = _Kernel.__call__
        names = {method.__code__: name for name, method in methods.items()}
        started = {}
        borrowed = {}
        if report_details:
            collections = {}
            def gc_phase(phase, info):
                thread = threading.get_ident()
                if phase == 'start':
                    collections[thread] = time.perf_counter()
                elif thread in collections:
                    stamp = collections.pop(thread)
                    if (thread, 'reports') in started:
                        self.seconds['report_gc'] += time.perf_counter() - stamp
                        self.calls['report_gc'] += 1
            gc.callbacks.append(gc_phase)
            test.addCleanup(gc.callbacks.remove, gc_phase)
        def enter(code, offset):
            name = names[code]
            # Only the opt-in stage diagnostic serializes CUDA work. Ordinary
            # elapsed runs keep symbol overlap and async transfers intact.
            if stages and name in ('higher', 'aggregate', 'advance', 'transfer_market'):
                torch.cuda.synchronize()
            now = time.perf_counter()
            thread = threading.get_ident()
            if name in ('format_rows', 'format_arrays') and thread in borrowed:
                self.seconds['cursor_execute_fetch'] += now - borrowed.pop(thread)
            self.first.setdefault(name, now)
            # NNA prepares its dependencies through a nested StreamingAnalysis.
            started.setdefault((thread, name), []).append(now)
        def leave(code, offset, result):
            name = names[code]
            if name == 'kernel':
                thread = threading.get_ident()
                if (thread, 'reports') not in started:
                    started.pop((thread, name), None)
                    return
                torch.cuda.current_stream().synchronize()
            if mode != 'CPU' and (name in ('market', 'analysis', 'evaluate', 'reports', 'indicator')
                                  or stages and name in ('stream', 'higher', 'aggregate', 'advance', 'transfer_market')):
                torch.cuda.synchronize()
            now = time.perf_counter()
            thread = threading.get_ident()
            stack = started[thread, name]
            duration = now - stack.pop()
            if stack:
                if name == 'stream':
                    name = 'stream_nna_inputs'
            else:
                del started[thread, name]
            if name == 'kernel':
                name = 'report_cuda'
            elif name in ('indicator', 'advance'):
                name = 'indicator_' + ('MST' if 'MST' in result else 'STS' if 'DMI_DX' in result else 'other')
            elif name == 'borrow' and (thread, 'query') in started:
                borrowed[thread] = now
            elif name in ('borrow', 'give_back', 'pool_get', 'get_locked', 'pool_put', 'put_locked', 'connect'):
                if (thread, 'query') not in started:
                    return
            self.seconds[name] += duration
            self.calls[name] += 1
            self.last[name] = now
            if name == 'query':
                self.queries.append(duration)
                self.queryWindows.append((now - duration, now))
            elif name == 'build':
                self.buildWindows.append((now - duration, now))
            if name in ('market', 'evaluate', 'reports') or (name == 'analysis' and mode != 'CPU'):
                print('REPLAY_STAGE', mode, name, round(duration, 4), 's', flush = True)

        monitor = sys.monitoring
        slot = monitor.PROFILER_ID
        monitor.use_tool_id(slot, 'Research replay timings')
        events = monitor.events
        def close():
            for code in names:
                monitor.set_local_events(slot, code, 0)
            for event in (events.PY_START, events.PY_RETURN):
                monitor.register_callback(slot, event, None)
            monitor.free_tool_id(slot)
        test.addCleanup(close)
        monitor.register_callback(slot, events.PY_START, enter)
        monitor.register_callback(slot, events.PY_RETURN, leave)
        for code in names:
            monitor.set_local_events(slot, code, events.PY_START | events.PY_RETURN)

    def report(self, begin, elapsed):
        times = dict(self.seconds)
        times['save_to_ack'] = elapsed - (self.first['save'] - begin)
        times['startup'] = self.first['dispatch'] - begin
        times['last_prepare_at'] = self.last['prepare'] - begin
        if self.mode == 'CPU':
            times['active_process'] = self.cpu
        else:
            times['first_input'] = self.first['build'] - begin
            # Count overlapping time once even with multiple simultaneous queries.
            windows = []
            for start, end in sorted(self.queryWindows):
                if windows and windows[-1][1] >= start:
                    windows[-1][1] = max(windows[-1][1], end)
                else:
                    windows.append([start, end])
            times['fetch_during_build'] = sum(max(0, min(end, stop) - max(start, first))
                for first, stop in self.buildWindows for start, end in windows)
        queries = sorted(self.queries)
        print('REPLAY_TIMINGS', self.mode, json.dumps({key: round(value, 5) for key, value in times.items()}),
              'calls', dict(self.calls), 'query_median_p95_ms',
              [round(1000 * queries[int(len(queries) * p)], 3) for p in (.5, .95)] if queries else [], flush = True)


class _ReplayMemory:
    """Sample only the integrated process (including the in-process DB and result workers)."""
    def __init__(self, test):
        import psutil
        import threading
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.initial = self._sample()
        self.peak = list(self.initial)
        self.samples = 1
        self.worker = threading.Thread(target = self._run, daemon = True)
        self.worker.start()
        test.addCleanup(self.close)

    def _sample(self):
        info = self.process.memory_info()
        return info.rss, getattr(info, 'private', None)

    def _run(self):
        while not self.stop.wait(.02):
            self.record()

    def record(self):
        for index, value in enumerate(self._sample()):
            if value is not None:
                self.peak[index] = max(self.peak[index], value)
        self.samples += 1

    def close(self):
        self.stop.set()
        self.worker.join()

    def report(self, mode):
        self.close()
        self.record()
        print('REPLAY_MEMORY', mode, 'initial_rss_private', self.initial, 'peak_rss_private', self.peak,
              'samples', self.samples, flush = True)


def _scaleMarkets(start, minutes):
    from contextlib import closing
    from test_live_multisymbol_recheck import connect
    from common.trade_core import margin
    if os.environ.get('ATM_PORTFOLIO_TEST') != 'confirm':
        raise ValueError('Read-only market verification is opt-in')
    with closing(connect()) as connection, connection.cursor() as cur:
        cur.execute('SHOW transaction_read_only')
        if cur.fetchone()[0] != 'on':
            raise RuntimeError('Read-only connection required')
        cur.execute("""SELECT symbol, contracttype, precisions, klines_availableranges,
                              depths_availableranges, aggtrades_availableranges, metrics_availableranges
                       FROM descriptors WHERE symbol LIKE '%USDT' ORDER BY symbol""")
        rows = cur.fetchall()
    eligible = {}
    last = start + (minutes-1) * 60
    for symbol, contract, precision, *ranges in rows:
        if contract != 'PERPETUAL' or symbol not in margin._LEVERAGEMARGINTABLE:
            continue
        if all(any(left <= start and right >= last for left, right in spans or ()) for spans in ranges):
            eligible[symbol] = precision
    return eligible


def _originalMarketLoader():
    """Read the unmodified reference builder without changing the checkout."""
    import subprocess
    path = 'src/research/core/cli/gpu_market.py'
    source = subprocess.check_output(['git','show','f672cb9:'+path], cwd=PROJECT)
    original = dict(__name__='research.core.cli.original_gpu_market', __package__='research.core.cli')
    exec(compile(source, path, 'exec'), original)
    print('PORTFOLIO_SEARCH_BUILDER f672cb9', flush=True)
    return original['load_market']


def _measurePortfolioSearch(test, ipc, width):
    """Time a complete, identical multi-market objective before and after changes."""
    from concurrent.futures import ThreadPoolExecutor
    from statistics import median
    import hashlib
    import torch
    from research.core.cli import gpu_jobs
    from research.core.cli.gpu_market import validate_market
    from research.core.optimization.parameter_optimizer import ParameterSpace, ParameterSpec, ScoreConfig, SimulationObjective
    from research.core.simulation.gpu.engine import SymbolConfig
    from research.core.simulation.gpu.strategy_registry import load_registry
    test.assertIn(width, (10, 30, 50))
    bits = int(os.environ.get('ATM_RESEARCH_SEARCH_BITS', '32'))
    test.assertIn(bits, (16, 32))
    bars, count = 1440, 52000
    markets = _scaleMarkets(1719792000, bars)
    symbols = list(markets)[:width]
    test.assertEqual(len(symbols), width)
    job = gpu_jobs.prepare(PROJECT, 'example_pathfinder_market.json', 'optimization')
    job['ipcA'] = ipc
    data = job['input']
    data['symbols'] = {s:dict(isolated=True, leverage=1, allocation_ratio=1/width,
        price_precision=markets[s]['price'], quantity_precision=markets[s]['quantity'],
        quote_precision=markets[s]['quote']) for s in symbols}
    data.update(precision=32,enginePrecision=32,analysisPrecision=bits,strategyParameterPrecision=bits)
    data['initialBalance'] = 100000.
    data['data']['market']['simulationRange'][1] = '2024-07-02T00:00:00Z'
    job['configs'] = [SymbolConfig(**settings) for settings in data['symbols'].values()]
    for config in job['configs']:
        config.values()
    job['paths']['market'] = validate_market(data)
    test.assertEqual(gpu_jobs._require_job_precision(job, 'optimization'),32)
    test.assertEqual(job['_precisionGroups'].analysis,max(32,bits))
    test.assertEqual(job['_precisionGroups'].strategy_parameter,bits)
    from research.core.cli.gpu_market import load_market
    paired = os.environ.get('ATM_RESEARCH_PAIRED_BUILDERS') == 'confirm'
    if paired or os.environ.get('ATM_RESEARCH_ORIGINAL_BUILDER') == 'confirm':
        test.assertEqual(bits,32,'The unmodified historical loader only supports the former shared precision setting')
        original = _originalMarketLoader()
        if not paired:
            load_market = original
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(load_market, job, ipc)
        while not future.done():
            ipc.processFARRs()
            test.assertLess(time.perf_counter()-start, 600)
            time.sleep(.001)
        prices, analysis, builder, strategy = future.result()
    if callable(getattr(builder, 'close', None)):
        test.addCleanup(builder.close)
    test.assertIsNone(analysis)
    test.assertEqual(tuple(prices.shape), (width,bars,4))
    names = load_registry(PROJECT).resolve(data['strategy']).parameter_names
    specs = [ParameterSpec(**(dict(item, decimals=5) if item['name']=='MST_Deadzone' else item))
             for item in data['parameterSpecs']]
    space = ParameterSpace(specs, symbols)
    limit = torch.cuda.mem_get_info()[0]
    def guard(plan):
        free, _ = torch.cuda.mem_get_info()
        test.assertLessEqual(plan.estimated_gpu_additional_bytes, min(free,limit))
    call = SimulationObjective(space, prices, job['configs'], strategy_parameters=names,
        analysis_builder=builder, strategy=strategy, scoring=ScoreConfig(**data['scoring']),
        initial_balance=data['initialBalance'], memory_limit_bytes=limit, plan_callback=guard,
        record_metrics=True,timestamps=job['_timestamps'],engine_precision=32,
        analysis_precision=bits,strategy_parameter_precision=bits)
    if callable(getattr(builder, 'close', None)):
        builder.memory_check = lambda: guard(call.last_plan)
    index = torch.arange(count, device='cuda')
    rows = torch.tensor(space.minimum, device='cuda', dtype=torch.float64).repeat(count,1)
    rows[:,space.indices['analysis','5.MST_0.nSamples','shared']] = 3 + index % 6
    rows[:,space.indices['analysis','0.STS.MMACDFast','shared']] = 3 + (index // 6) % 3
    rows[:,space.indices['strategy','MST_Deadzone','shared']] = (5000+(index//18)*5).double()/100000
    torch.cuda.synchronize()
    prepared = time.perf_counter()-start
    times = []
    print('PORTFOLIO_SEARCH_INPUT', width, bits, prepared, symbols, flush=True)
    if paired:
        # Interleave unchanged objectives on the same device. Keep every candidate,
        # configuration and row, including the original ordering inside each group.
        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(original, job, ipc)
            while not future.done():
                ipc.processFARRs()
                test.assertLess(time.perf_counter()-start, 600)
                time.sleep(.001)
            previous_prices, _, previous_builder, previous_strategy = future.result()
        test.addCleanup(previous_builder.close)
        test.assertTrue(torch.equal(prices, previous_prices))
        previous = SimulationObjective(space, previous_prices, job['configs'], strategy_parameters=names,
            analysis_builder=previous_builder, strategy=previous_strategy, scoring=ScoreConfig(**data['scoring']),
            initial_balance=data['initialBalance'], memory_limit_bytes=limit, plan_callback=guard,
            record_metrics=True,timestamps=job['_timestamps'],engine_precision=32,
            analysis_precision=bits,strategy_parameter_precision=bits)
        previous_builder.memory_check = lambda: guard(previous.last_plan)
        def measured(objective, candidates):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            values = objective(candidates)
            torch.cuda.synchronize()
            return values, time.perf_counter()-tick
        # First pass includes fresh analysis. Reverse the order for each group on the second cycle.
        first, cold_old = measured(previous, rows)
        current, cold_new = measured(call, rows)
        test.assertTrue(torch.equal(first, current))
        print('PAIRED_FIRST', bits, cold_old, cold_new, flush=True)
        grouped = [rows[i::18].contiguous() for i in range(18)]
        for cycle in range(2):
            timing = [0., 0.]
            for group, candidates in enumerate(grouped):
                pair = [None, None]
                for which in ((group+cycle)%2, (group+cycle+1)%2):
                    pair[which], duration = measured((previous, call)[which], candidates)
                    timing[which] += duration
                test.assertTrue(torch.equal(pair[0], pair[1]))
                test.assertTrue(torch.equal(pair[1], first[group::18]))
            print('PAIRED_GROUPS', bits, cycle, *timing, flush=True)
        return
    for repeat in range(4):
        tick = time.perf_counter()
        scores = call(rows)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-tick
        test.assertEqual(call.last_plan.analysis_groups, 18)
        test.assertTrue(torch.isfinite(scores).any().item())
        if repeat:
            test.assertTrue(torch.equal(scores, reference))
            times.append(elapsed)
        else:
            reference = scores.clone()
            first = elapsed
        print('PORTFOLIO_SEARCH_STEP', width, bits, repeat, elapsed, flush=True)
    peak = torch.cuda.max_memory_allocated()-base
    test.assertLessEqual(peak, limit)
    if hasattr(builder, 'history'):
        print('PORTFOLIO_SEARCH_CACHE', builder.history.hits, builder.history.misses,
              builder.history.nbytes, flush=True)
    print('PORTFOLIO_SEARCH', width, bits, count, 'first_total', prepared+first, 'median', median(times),
          'symbol_KIPS', count*(bars-1)*width/median(times)/1000, 'peak_bytes', peak,
          'best', scores.max().item(), 'index', scores.argmax().item(),
          'digest', hashlib.sha256(scores.cpu().numpy().tobytes()).hexdigest(), flush=True)
    if os.environ.get('ATM_RESEARCH_SEARCH_STEP') == 'confirm':
        from research.core.optimization.parameter_optimizer import OptimizerConfig, ParameterOptimizer, score_results
        # Three variable coordinates: 6 neighbours plus the original and final positions.
        config = OptimizerConfig(seeker_points=6500, batch_size=count, max_steps=1, seed=1729)
        optimizer = ParameterOptimizer(space, call, config, device=prices.device, precision=bits)
        del scores, reference, index, rows
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        result = optimizer.run()
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-tick
        peak = torch.cuda.max_memory_allocated()-base
        test.assertLessEqual(peak, limit)
        test.assertEqual(result.evaluations, count)
        test.assertEqual(result.best_score, result.records[-1]['score'])
        chosen = result.best_parameters
        settings = {symbol:chosen['analysis']['shared'] for symbol in symbols}
        values = [chosen['strategy']['shared'][name] for name in names]
        winner = call.simulator.evaluate(prices, builder(settings), [values], job['configs'],
            strategy=strategy, initial_balance=data['initialBalance'], operation='optimization',
            engine_precision=32,analysis_precision=bits,strategy_parameter_precision=bits,timestamps=job['_timestamps'])
        test.assertEqual(result.best_metrics['nTrades'], float(winner.field('trade_count')[0]))
        test.assertEqual(result.best_metrics['finalBalance'], float(winner.field('wallet_balance')[0]))
        test.assertEqual(result.best_score, float(score_results(winner, data['initialBalance'], call.scoring)[0]))
        print('PORTFOLIO_OPTIMIZER', width, bits, result.evaluations, 'seconds', elapsed,
              'symbol_KIPS', result.evaluations*(bars-1)*width/elapsed/1000, 'peak_bytes', peak,
              'best', result.best_score, 'trades', int(result.best_metrics['nTrades']),
              'balance', result.best_metrics['finalBalance'], 'analysis', chosen['analysis']['shared'],
              'deadzone', chosen['strategy']['shared']['MST_Deadzone'], flush=True)


class ResearchAnalysisBenchmark(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_RESEARCH_SCALE_INVENTORY') == 'confirm', 'Opt-in market coverage')
    def testScaleCoverage(self):
        from datetime import datetime, timezone
        import psutil
        print('AVAILABLE_MIB', psutil.virtual_memory().available // 2**20, flush = True)
        for date in ('2024-07-01', '2025-07-01', '2026-07-01', '2026-12-01', '2026-12-16'):
            start = int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp())
            markets = _scaleMarkets(start, 1440)
            print('COVERAGE', date, len(markets), ','.join(markets)[:560], flush=True)
            for minutes in (31 * 1440, 60 * 1440 + 1, 730 * 1440):
                longer = _scaleMarkets(start, minutes)
                print('COVERAGE_WINDOW', date, minutes, len(longer), 'same50',
                      list(longer)[:50] == list(markets)[:50] and len(longer) >= 50, flush=True)

    @unittest.skipUnless(os.environ.get('ATM_RESEARCH_COMPARE_FORMAT') == 'confirm',
                         'Opt-in Research conversion benchmark against the original DB formatter')
    def testDenseInputConversion(self):
        import statistics
        import subprocess
        import numpy as np
        from research.core.market_data import market
        from test_gpu_analysis import marketRows
        path = 'src/research/core/market_data/market.py'
        source = subprocess.check_output(['git', 'show', 'c08cb394947e8f5e22cbd26325f21d00dcdfc26a:' + path], cwd = PROJECT)
        original = {'__file__': str(PROJECT / path), '__name__': 'test_original_formatter'}
        exec(compile(source, path, 'exec'), original)
        functions = {'before': original['formatMarketRowsArrays'], 'after': market.formatMarketRowsArrays}
        bars = 43200
        rows = {name: [tuple(row[:-2]) + (int(row[-1]),) for row in records.values()]
                for name, records in marketRows(bars, missing = True).items()}
        for end in ((bars - 1) * 60, bars * 60 - 1):
            timings = {key: [] for key in functions}
            for trial in range(7):
                result = {}
                for key in (tuple(functions) if trial % 2 else tuple(reversed(functions))):
                    start = time.perf_counter()
                    result[key] = [functions[key](records, name, (0, end)) for name, records in rows.items()]
                    elapsed = time.perf_counter() - start
                    if trial:
                        timings[key].append(elapsed)
                for prior, current in zip(result['before'], result['after']):
                    for field in ('timestamps', 'values'):
                        np.testing.assert_array_equal(prior[field], current[field])
            for key, values in timings.items():
                elapsed = statistics.median(values)
                print('DB_FORMAT', end, key, round(elapsed, 5), round(bars / elapsed / 1000, 3), 'KIPS', flush=True)

    @unittest.skipUnless(os.environ.get('ATM_RESEARCH_COMPARE_INPUT') == 'confirm',
                         'Opt-in database row to CUDA input benchmark')
    def testDatabaseRowsToCUDA(self):
        """Include queue serialization, exclude SQL execution and analysis kernels."""
        from multiprocessing.reduction import ForkingPickler
        import statistics
        import torch
        from common.market_data.reader import formatMarketRows
        from research.core.market_data.market import formatMarketRowsArrays
        from research.core.simulation.gpu.market_input import build_dense_raw
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import marketRows, PRECISIONS
        symbol, bars = 'BTCUSDT', 30 * 1440
        bounds = (0, bars * 60 - 1)
        tables = marketRows(bars, missing = True)
        rows = {name: [(*row[:-2], int(row[-1])) for row in values.values()] for name, values in tables.items()}
        del tables
        specs = tuple(FeatureSpec(name, 0, name, 2) for name in rows)
        positions = {symbol: {'GR': bounds}}
        for bits in (32, 64):
            stream = StreamingAnalysis({symbol: PRECISIONS}, {symbol: specs}, precision = bits)
            timings = {'rows': [], 'arrays': []}
            sizes = {}
            def measure(label):
                dense = label == 'arrays'
                formatter = formatMarketRowsArrays if dense else formatMarketRows
                tables, total = {}, 0
                torch.cuda.synchronize()
                begin = time.perf_counter()
                for name, records in rows.items():
                    payload = ForkingPickler.dumps(formatter(records, name, bounds))
                    total += len(payload)
                    data = ForkingPickler.loads(payload)
                    tables[name] = [data] if dense else {row[0]: row for row in data}
                if dense:
                    tables = build_dense_raw(positions, *bounds, {symbol: tables})[symbol]
                    timestamps = tables['kline'].timestamps
                else:
                    timestamps = tuple(sorted(tables['kline']))
                packed = stream._pack_market(tables, specs, timestamps)
                device = stream._transfer_market(packed)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - begin
                sizes[label] = total
                if trial:
                    timings[label].append(seconds)
                return [{key: value.cpu() for key, value in group.items()} for group in device]
            try:
                for trial in range(7):
                    order = ('arrays', 'rows') if trial % 2 else ('rows', 'arrays')
                    result = {label: measure(label) for label in order}
                    torch.testing.assert_close(result['arrays'], result['rows'], rtol = 0, atol = 0, equal_nan = True)
                for label, samples in timings.items():
                    elapsed = statistics.median(samples)
                    print('DATABASE_INPUT', bits, label, round(elapsed, 5), 's',
                          round(bars / elapsed / 1000, 3), 'KIPS', sizes[label], 'bytes', flush = True)
            finally:
                stream.clear()

    @unittest.skipUnless(os.environ.get('ATM_RESEARCH_COMPARE_STREAMS') == 'confirm',
                         'Opt-in CUDA streaming comparison against the pre-parallel revision')
    def testParallelStreamingAgainstOriginal(self):
        import statistics
        import subprocess
        import types
        import torch
        from test_gpu_analysis import STS_PARAMS, PRECISIONS, marketRows
        from research.core.simulation.gpu import streaming
        from research.core.simulation.gpu.strategy_registry import load_registry, bind_analysis_features
        base = '93ec55eae9c0e89fcdb2d3163d3e47995129f4da'
        filename = Path(streaming.__file__)
        source = subprocess.check_output(['git', 'show', base + ':' + filename.relative_to(PROJECT).as_posix()],
                                         cwd = PROJECT)
        original = types.ModuleType(streaming.__name__ + '_original')
        original.__package__ = streaming.__package__
        original.__file__ = str(filename)
        exec(compile(source, original.__file__, 'exec'), vars(original))
        features = load_registry(PROJECT).resolve('PATHFINDER').features
        bound = bind_analysis_features(features, {5: {'MST_0': {'nSamples': 5}}, 0: {'STS': STS_PARAMS}})
        symbols = ('BTCUSDT', 'ETHUSDT', 'XRPUSDT')
        bars = 30 * 1440
        market = {symbol: marketRows(bars, missing = i == 1) for i, symbol in enumerate(symbols)}
        for row in market['XRPUSDT']['kline'].values():
            for index in range(2, 6):
                row[index] += 30
        for bits in (64, 32):
            timings = {'before': [], 'after': []}
            peaks = dict.fromkeys(timings, 0)
            for trial in range(5):
                records = {}
                for label in (('after', 'before') if trial % 2 else ('before', 'after')):
                    module = original if label == 'before' else streaming
                    stream = module.StreamingAnalysis(dict.fromkeys(symbols, PRECISIONS),
                                                      dict.fromkeys(symbols, bound), precision = bits)
                    try:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        base_bytes = torch.cuda.memory_allocated()
                        begin = time.perf_counter()
                        prepared = stream.prepare(market)
                        torch.cuda.synchronize()
                        seconds = time.perf_counter() - begin
                        if trial:
                            timings[label].append(seconds)
                            peaks[label] = max(peaks[label], torch.cuda.max_memory_allocated() - base_bytes)
                        records[label] = (prepared.prices.cpu(), prepared.features.cpu())
                        del prepared
                    finally:
                        stream.clear()
                for expected, actual in zip(records['before'], records['after']):
                    torch.testing.assert_close(actual, expected, rtol = 0, atol = 0, equal_nan = True)
            for label, samples in timings.items():
                seconds = statistics.median(samples)
                print('ANALYSIS_30D', bits, label, round(seconds, 4), 's', round(bars / seconds / 1000, 3),
                      'KIPS', 'peak_cuda_bytes', peaks[label], 'samples', samples, flush = True)

def _marketTransferReceiver(inbox, replies, buffer):
    """Return the slot only after the receiver owns the result."""
    import hashlib
    import numpy as np
    replies.put('ready')
    while True:
        payload = inbox.get()
        if payload is None:
            return
        values, check = payload
        if isinstance(values, tuple):
            values = np.frombuffer(buffer, dtype = np.float64, count = values[0] * values[1]).reshape(values).copy()
        else:
            values = values['values']
        replies.put(hashlib.sha256(values.tobytes()).digest() if check else values.shape)


class ResearchTransportBenchmark(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_RESEARCH_COMPARE_TRANSPORT') == 'confirm',
                         'Opt-in bounded queue and shared-slot transport comparison')
    def testMarketArrayTransport(self):
        import hashlib
        import multiprocessing
        import statistics
        import numpy as np
        from research.core.market_data.market import formatMarketRowsArrays
        from test_gpu_analysis import marketRows
        context = multiprocessing.get_context('spawn')
        inbox, replies = context.Queue(), context.Queue()
        buffer = context.RawArray('d', 60 * 1440 * 16)
        process = context.Process(target = _marketTransferReceiver, args = (inbox, replies, buffer))
        process.start()
        try:
            self.assertEqual(replies.get(timeout = 60), 'ready')
            for days in (7, 15, 30, 60):
                bars = days * 1440
                arrays = [formatMarketRowsArrays([(*row[:-2], int(row[-1])) for row in values.values()],
                          name, (0, bars * 60 - 1)) for name, values in marketRows(bars, missing = True).items()]
                timings = {'queue': [], 'shared': []}
                for trial in range(7):
                    for key in (tuple(timings) if trial % 2 else tuple(reversed(timings))):
                        start = time.perf_counter()
                        for array in arrays:
                            values = array['values']
                            if key == 'shared':
                                np.frombuffer(buffer, dtype = np.float64, count = values.size)[:] = values.ravel()
                                inbox.put((values.shape, not trial))
                            else:
                                inbox.put((array, not trial))
                            answer = replies.get(timeout = 30)
                            self.assertEqual(answer, values.shape if trial else hashlib.sha256(values.tobytes()).digest())
                        if trial:
                            timings[key].append(time.perf_counter() - start)
                for key, values in timings.items():
                    seconds = statistics.median(values)
                    print('TRANSFER', days, key, round(seconds * 1000, 4), round(bars / seconds / 1000, 3), 'KIPS', flush=True)
        finally:
            inbox.put(None)
            process.join(15)
            if process.is_alive():
                process.terminate()
                process.join(10)
            for channel in (inbox, replies):
                channel.cancel_join_thread()
                channel.close()
        self.assertEqual(process.exitcode, 0)


def _readOnlyMarketProcess(channels, ready, stop):
    """Use the existing read-only Research worker and actual queue transport."""
    import threading
    from common.comm.ipc import IPCAssistant
    from research.core.market_data.data_manager import DataManager
    manager = IPCAssistant('DATAMANAGER', channels)
    try:
        reader = DataManager(PROJECT, manager)
        thread = threading.Thread(target = reader.start, daemon = True)
        thread.start()
        try:
            ready.set()
            stop.wait()
        finally:
            reader.terminate('MAIN')
            thread.join(10)
            if thread.is_alive():
                raise RuntimeError('Research market loop did not stop')
    finally:
        manager.terminate()


def _fingerprintResult(value):
    """Compare independently saved runs without pickle ordering or identity differences."""
    import hashlib
    def canonical(item):
        if isinstance(item, dict):
            return ['map', [(canonical(key), canonical(item[key])) for key in sorted(item, key = repr)]]
        if isinstance(item, (list, tuple)):
            return [type(item).__name__, [canonical(part) for part in item]]
        if isinstance(item, (set, frozenset)):
            return ['set', [canonical(part) for part in sorted(item, key = repr)]]
        if isinstance(item, float) and item.is_integer():
            return int(item)
        return item
    digest = hashlib.sha256()
    for item in (value if isinstance(value, list) else [value]):
        digest.update(json.dumps(canonical(item), separators = (',', ':'), default = repr).encode())
        digest.update(b'\n')
    return digest.hexdigest()


@unittest.skipUnless(os.environ.get('ATM_RESEARCH_BENCHMARK') == 'confirm',
                     'Opt-in Research replay and result storage benchmark')
class ResearchIntegrationBenchmark(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_RESEARCH_REPEAT_TEF') == 'confirm', 'Opt-in single symbol timings')
    def testRepeatedSingleSymbol(self):
        """Time unmodified simulations after the DB read; observe repeated resource use."""
        import copy
        import gc
        import psutil
        import torch
        from research.core.simulation.simulation import Simulation
        from research.core.simulation.gpu.strategy_registry import load_registry
        from gpu_portfolio_data import _history
        from test_simulation_paths import _MemoryIPC, _complete, _SYMBOL
        from test_gpu_tef_parity import TEFRealMarketParityTests
        self.assertEqual(os.environ.get('ATM_PORTFOLIO_TEST'), 'confirm')
        start, bars = 1719792000, int(os.environ.get('ATM_REPEAT_BARS', '4321'))
        runs = int(os.environ.get('ATM_REPEAT_COUNT','4'))
        self.assertTrue(2 <= runs <= 48)
        _, _, precision, raw = _history(_SYMBOL, start, bars)
        market = {key:list(table.values()) for key,table in raw.items()}
        registry = load_registry(PROJECT)
        process = psutil.Process()
        timings = _ReplayTimings(self,'GPU64',Simulation)
        for name in os.environ.get('ATM_REPEAT_STRATEGIES','CGALPHA,BSCDELTA,MMACDDEFAULT').split(','):
            request = TEFRealMarketParityTests._configuration(registry.resolve(name),bars,start,precision,'PERPETUAL','MARKET',False)
            expected = None
            for run in range(-1,runs):
                device = 'CPU' if run < 0 else 'GPU'
                params = dict(copy.deepcopy(request),device=device,simulationCode='repeat_'+name)
                if run >= 0:
                    params['precision'] = 64
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                ipc = _MemoryIPC(market)
                simulation = Simulation(str(PROJECT),0,ipc,creationTime=start,**params)
                times = timings.seconds.copy()
                begin = time.perf_counter()
                simulation.start()
                _complete(simulation,ipc)
                if run >= 0:
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
                stages = timings.seconds - times
                result = next(data for _,code,data in ipc.requests if code=='saveSimulationData')
                fields = {key:_fingerprintResult(result[key]) for key in ('tradeLogs','periodicReports','simulationSummary')}
                if expected is None:
                    expected = fields
                self.assertEqual(fields,expected)
                trades = len(result['tradeLogs'])
                del simulation,ipc,result
                mem = process.memory_info()
                print('SINGLE_REPLAY',name,run,bars,trades,round(elapsed,5),
                      {k:round(v,5) for k,v in stages.items() if k in ('stream','evaluate','reports','build','compile')},
                      mem.rss,mem.private if hasattr(mem,'private') else None,
                      torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),torch.cuda.max_memory_allocated(),flush=True)
            gc.collect()
            print('SINGLE_AFTER_GC',name,process.memory_info().rss,torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),flush=True)

    def _compareMarketSlots(self, channels):
        """Compare slot capacities through the real read-only DataManager, same byte cap."""
        import hashlib
        from common.comm.ipc import IPCAssistant
        from research.core.market_data.shared_transport import SharedMarketSlots
        client = IPCAssistant('SIMULATOR0',channels)
        self.addCleanup(client.terminate)
        begin, count = 1719792000, 4320
        symbols = tuple(_scaleMarkets(begin,count))[:50]
        self.assertEqual(len(symbols),50)
        requests = [(s,t,c) for s in symbols for t,c in (('kline',13),('depth',16),('aggTrade',10),('metric',7))]
        reference = None
        for trial,capacity in enumerate((16,16,200,200,16,200,16)):
            pending,received = {},{}
            slots = SharedMarketSlots(max_slots=capacity)
            def receive(responder,requestID,functionResult):
                self.assertEqual(responder,'DATAMANAGER')
                self.assertEqual(functionResult['result'],'SDF')
                key,descriptor = pending.pop(requestID)
                received[key] = slots.receive(descriptor,functionResult['data'])
            try:
                tick = time.perf_counter()
                for symbol,target,columns in requests:
                    params = dict(symbol=symbol,target=target,fetchRange=(begin,begin+count*60-1))
                    descriptor = slots.reserve(count,columns)
                    if descriptor is not None:
                        params['shared'] = descriptor
                    request = client.sendFAR(targetProcess='DATAMANAGER',functionID='fetchMarketDataArrays',
                                             functionParams=params,farrHandler=receive)
                    pending[request] = ((symbol,target),descriptor)
                while pending and time.perf_counter()-tick<90:
                    client.processFARRs()
                    time.sleep(.0005)
                elapsed = time.perf_counter()-tick
                self.assertFalse(pending)
                self.assertEqual(len(received),len(requests))
                stats = slots.stats()
                self.assertEqual((stats['active_slots'],stats['receive_failures']),(0,0))
                digest = hashlib.sha256()
                for symbol,target,_ in requests:
                    for field in ('timestamps','values'):
                        digest.update(received[symbol,target][field].tobytes())
                if reference is None:
                    reference = digest.digest()
                self.assertEqual(reference,digest.digest())
                print('MARKET_SLOT_TRIAL',trial,capacity,round(elapsed,5),stats,flush=True)
            finally:
                slots.close()

    def testReadOnlyMarketThroughResearchIPC(self):
        """Time a real, bounded Research DataManager read without Live or trading."""
        import threading
        from common.comm.ipc import IPCAssistant
        from research.core.market_data.data_manager import DataManager
        if os.environ.get('ATM_RESEARCH_PROCESS_IPC') == 'confirm':
            import multiprocessing
            for key in ('ATM_RESEARCH_INTEGRATED', 'ATM_RESEARCH_FILES', 'ATM_PORTFOLIO_TEST'):
                self.assertEqual(os.environ.get(key), 'confirm')
            context = multiprocessing.get_context('spawn')
            channels = {name: context.Queue() for name in ('MAIN', 'DATAMANAGER', 'SIMULATOR0', 'SIMULATIONMANAGER')}
            ready, stop = context.Event(), context.Event()
            process = context.Process(target = _readOnlyMarketProcess, args = (channels, ready, stop))
            process.start()
            def finish():
                stop.set()
                process.join(30)
                if process.is_alive():
                    process.terminate()
                    process.join(10)
                for channel in channels.values():
                    channel.cancel_join_thread()
                    channel.close()
                self.assertEqual(process.exitcode, 0, 'Research market process failed or would not drain')
            self.addCleanup(finish)
            source = IPCAssistant('MAIN', channels)
            self.addCleanup(source.terminate)
            self.assertTrue(ready.wait(60), 'Read-only worker failed to initialize')
            print('RESEARCH_PROCESS_IPC', process.pid, flush = True)
            if os.environ.get('ATM_RESEARCH_EVOLVE') == 'confirm':
                from test_optimizer_scale import measure_registered_search
                if os.environ.get('ATM_RESEARCH_OBSERVE_WINNER') == 'confirm':
                    from test_optimizer_scale import observe_registered_inputs
                    observe_registered_inputs(self)
                self.saved_winner = measure_registered_search(self,PROJECT,source,_scaleMarkets)
                self.assertIsNotNone(self.saved_winner)
            if os.environ.get('ATM_RESEARCH_SLOT_TIMING') == 'confirm':
                return self._compareMarketSlots(channels)
            return self._integratedReplay(channels)
        channels = {name: queue.Queue() for name in ('MAIN', 'DATAMANAGER', 'SIMULATOR0', 'SIMULATIONMANAGER')}
        source = IPCAssistant('MAIN', channels)
        self.addCleanup(source.terminate)
        manager = IPCAssistant('DATAMANAGER', channels)
        self.addCleanup(manager.terminate)
        reader = DataManager(PROJECT, manager)
        thread = threading.Thread(target = reader.start, daemon = True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(reader.terminate, 'MAIN')
        if os.environ.get('ATM_RESEARCH_EXPORT_PUBLIC') == 'confirm':
            from test_optimizer_scale import export_public_market
            return export_public_market(self, source, _scaleMarkets)
        if os.environ.get('ATM_RESEARCH_REGISTERED_SEARCH') == 'confirm':
            from test_optimizer_scale import measure_registered_search
            return measure_registered_search(self, PROJECT, source, _scaleMarkets)
        if os.environ.get('ATM_RESEARCH_OPTIMIZER_SCALE') == 'confirm':
            from test_optimizer_scale import measure_optimizer_scale
            return measure_optimizer_scale(self, PROJECT, source, _scaleMarkets)
        if os.environ.get('ATM_RESEARCH_INTEGRATED') == 'confirm':
            self.assertEqual(os.environ.get('ATM_RESEARCH_FILES'), 'confirm')
            self.assertEqual(os.environ.get('ATM_PORTFOLIO_TEST'), 'confirm')
            return self._integratedReplay(channels)
        if os.environ.get('ATM_RESEARCH_SEEK') == 'confirm':
            if os.environ.get('ATM_RESEARCH_SEARCH_WIDTH'):
                return _measurePortfolioSearch(self, source, int(os.environ['ATM_RESEARCH_SEARCH_WIDTH']))
            self.assertEqual(os.environ.get('ATM_RESEARCH_FILES'), 'confirm')
            from test_parameter_optimizer import measureMarketSearch
            if os.environ.get('ATM_RESEARCH_ORIGINAL_BUILDER') == 'confirm':
                from research.core.cli import gpu_market
                # Both the objective and the IPC job import the loader at call time.
                active = gpu_market.load_market
                try:
                    gpu_market.load_market = _originalMarketLoader()
                    return measureMarketSearch(self, PROJECT, source)
                finally:
                    gpu_market.load_market = active
            return measureMarketSearch(self, PROJECT, source)
        start = 1719792000
        bars = 1440 if os.environ.get('ATM_RESEARCH_DAY') == 'confirm' else 240
        portfolio = os.environ.get('ATM_RESEARCH_PORTFOLIO', '')
        self.assertIn(portfolio, ('', 'cross', 'mixed', 'isolated'))
        symbols = ('BTCUSDT', 'ETHUSDT') if portfolio else ('BTCUSDT',)
        slipped = os.environ.get('ATM_RESEARCH_SLIPPAGE') == 'confirm'
        target = (start, start + bars * 60 - 1)
        replies = {}
        def received(responder, requestID, functionResult):
            self.assertEqual(responder, 'DATAMANAGER')
            replies[requestID] = functionResult
        begin = time.perf_counter()
        requests = {source.sendFAR(targetProcess = 'DATAMANAGER', functionID = 'fetchMarketData',
                                   functionParams = {'symbol': symbol, 'target': table, 'fetchRange': target},
                                   farrHandler = received): (symbol, table)
                    for symbol in symbols
                    for table in ('kline', 'depth', 'metric', 'aggTrade')}
        self.assertNotIn(None, requests)
        while len(replies) != len(requests) and time.perf_counter() - begin < 45:
            source.processFARRs()
            time.sleep(.001)
        self.assertEqual(replies.keys(), requests.keys())
        elapsed = time.perf_counter() - begin
        for requestID, reply in replies.items():
            self.assertEqual(reply['result'], 'SDF', requests[requestID])
            self.assertEqual([row[0] for row in reply['data']], list(range(start, target[1], 60)))
        print('RESEARCH_FETCH', len(replies) * bars, 'rows', round(elapsed * 1000, 3), 'ms')
        if os.environ.get('ATM_RESEARCH_REPLAY') != 'confirm':
            return

        # Feed the exact same manager responses to the two production replays.
        # Only the request transport is in memory. No strategy or fill is replaced.
        from research.core.cli.simulation_input import validate
        from research.core.simulation.simulation import Simulation
        from test_simulation_paths import _MemoryIPC, _complete
        from statistics import median
        import torch
        market = {symbol: {} for symbol in symbols}
        for rid, reply in replies.items():
            symbol, table = requests[rid]
            market[symbol][table] = reply['data']
        rows = market['BTCUSDT']
        class SymbolIPC(_MemoryIPC):
            def respond(self):
                pending, self.pending = self.pending, []
                for request in pending:
                    self.rows = market[request[3].get('symbol', 'BTCUSDT')]
                    self.pending.append(request)
                    super().respond()
        if os.environ.get('ATM_RESEARCH_PRECISION') == 'confirm':
            self._measurePrecision(rows)
        if os.environ.get('ATM_RESEARCH_IVP') == 'confirm':
            self._measureIVP(rows)
        pathfinder = os.environ.get('ATM_RESEARCH_PATHFINDER') == 'confirm'
        saved = {}
        timings = {'CPU': [], 'GPU': []}
        peaks = []
        repeats = 7 if os.environ.get('ATM_RESEARCH_PROFILE') == 'confirm' else 1
        for iteration, device in enumerate(('CPU', 'GPU') + (('GPU', 'CPU', 'CPU', 'GPU') * repeats)[:2*repeats]):
            data = readInput(PROJECT, 'simulation', 'example.json')
            span = [start, start + bars * 60]
            data.update(device = device, simulationCode = 'replay_' + device, simulationRange = span,
                        considerSlippage = slipped)
            position = data['positions']['BTCUSDT']
            position['dataRanges'] = {key: [list(target)] for key in rows}
            position['firstOpenTSs'] = dict.fromkeys(rows, start)
            tc = data['tradeConfigurations']['PASSIVE']
            tc.update(orderType = 'MARKET', orderOffset = None)
            if pathfinder:
                from common.trade_strat.teffunctions import TEFFUNCTIONS_DESCRIPTORS
                from test_gpu_analysis import STS_PARAMS
                descriptor = TEFFUNCTIONS_DESCRIPTORS['PATHFINDER']
                tc.update(teff_functionType = 'PATHFINDER',
                          teff_functionParams = [item['defaultValue'] for item in descriptor])
                analyses = data['currencyAnalysisConfigurations']['SMA20']
                analyses['5'] = dict(analyses['0'], SMA_Master = False, MST_Master = True,
                                     MST_0_LineActive = True, MST_0_NSamples = 2)
                analyses['0'].update(SMA_Master = False, STS_Master = True,
                                     **{'STS_' + key: value for key, value in STS_PARAMS.items()})
            else:
                tc.pop('teff_functionType')
                tc.pop('teff_functionParams')
                tc.update(strategyType = 'example_momentum',
                          strategyParams = {'threshold': .0001, 'quantity': .001})
            if portfolio:
                import copy
                asset = data['assets']['USDT']
                asset.update(_positionSymbols = list(symbols), _positionSymbols_crossed = [],
                             _positionSymbols_isolated = [])
                for symbol in symbols:
                    isolated = portfolio == 'isolated' or (portfolio == 'mixed' and symbol == 'ETHUSDT')
                    asset['_positionSymbols_isolated' if isolated else '_positionSymbols_crossed'].append(symbol)
                    entry = copy.deepcopy(position)
                    entry.update(isolated = isolated, assumedRatio = .5, weightedAssumedRatio = .5,
                                 tradeConfigurationCode = symbol)
                    if symbol == 'ETHUSDT':
                        entry['precisions']['price'] = 2
                    data['positions'][symbol] = entry
                    data['tradeConfigurations'][symbol] = dict(tc, isolated = isolated)
                del data['tradeConfigurations']['PASSIVE']
            if iteration == 1 and os.environ.get('ATM_RESEARCH_COMPARE_PRECISION') == 'confirm':
                import copy
                gpuInput = copy.deepcopy(data)
            ipc = SymbolIPC(rows) if portfolio else _MemoryIPC(rows)
            params = validate(data)
            if device == 'GPU':
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            simulation = Simulation(path_project = str(PROJECT), simulatorIndex = 0, ipcA = ipc,
                                    creationTime = start, **params)
            simulation.start()
            ipc.respond()
            try:
                _complete(simulation, ipc)
            except AssertionError:
                raise AssertionError('Simulation did not complete on ' + device + ': ' +
                                     str(simulation._Simulation__errorMsg)) from None
            if device == 'GPU':
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            if iteration >= 2:
                timings[device].append(elapsed * 1000)
                if device == 'GPU':
                    peaks.append(torch.cuda.max_memory_allocated() - before)
            records = [values for _, function, values in ipc.requests if function == 'saveSimulationData']
            self.assertEqual(len(records), 1)
            if portfolio:
                self.assertEqual({log['positionSymbol'] for log in records[0]['tradeLogs']}, set(symbols))
            if device in saved:
                self.assertEqual(records[0], saved[device])
            saved[device] = records[0]
            if iteration < 2:
                print('RESEARCH_REPLAY', device, bars, 'bars', len(records[0]['tradeLogs']), 'trades',
                      round(elapsed * 1000, 3), 'ms first')
            self.assertGreater(len(records[0]['tradeLogs']), 0)
            del simulation, ipc
        for device, samples in timings.items():
            print('WARM', device, [round(value, 3) for value in samples],
                  'median_ms', round(median(samples), 3), 'KIPS', round(bars / median(samples), 3))
        print('PEAK_CUDA_ALLOCATED_BYTES', max(peaks))
        self.assertEqual(set(saved['CPU']), set(saved['GPU']))
        for field in ('tradeLogs', 'periodicReports', 'simulationSummary'):
            left, right = saved['CPU'][field], saved['GPU'][field]
            if field == 'tradeLogs':
                self.assertEqual(len(left), len(right))
                for i, (cpu, gpu) in enumerate(zip(left, right)):
                    if cpu != gpu:
                        print('FIRST_DIFFERENCE', i, cpu, gpu)
                        self.assertEqual(cpu, gpu, str(i))
            else:
                for key in left:
                    self.assertEqual(left[key], right[key], str(key))
                self.assertEqual(left.keys(), right.keys())
        if os.environ.get('ATM_RESEARCH_COMPARE_PRECISION') == 'confirm':
            import copy
            import math
            self.assertEqual(gpuInput['device'], 'GPU')
            expected = saved['GPU']['simulationSummary']['USDT']['walletBalance_final']
            for bits in (32, 16):
                values = []
                first = None
                for attempt in range(repeats + 1):
                    ipc = SymbolIPC(rows) if portfolio else _MemoryIPC(rows)
                    params = validate(dict(copy.deepcopy(gpuInput),precision=32,enginePrecision=32,
                        analysisPrecision=bits,strategyParameterPrecision=bits))
                    self.assertEqual(params['enginePrecision'],32)
                    self.assertEqual(params['analysisPrecision'],max(32,bits))
                    self.assertEqual(params['strategyParameterPrecision'],bits)
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    simulation = Simulation(path_project = str(PROJECT), simulatorIndex = 0, ipcA = ipc,
                                            creationTime = start, **params)
                    simulation.start()
                    ipc.respond()
                    try:
                        _complete(simulation, ipc)
                    except AssertionError:
                        self.fail('FP' + str(bits) + ' replay failed: ' + str(simulation._Simulation__errorMsg))
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - begin) * 1000
                    results = [value for _, func, value in ipc.requests if func == 'saveSimulationData']
                    self.assertEqual(len(results), 1)
                    record = results[0]
                    self.assertTrue(record['tradeLogs'])
                    self.assertTrue(record['periodicReports'])
                    balance = record['simulationSummary']['USDT']['walletBalance_final']
                    self.assertTrue(math.isfinite(balance))
                    if attempt == 0:
                        first = record
                    else:
                        self.assertEqual(first, record)
                        values.append(elapsed)
                    del simulation, ipc
                print('RESEARCH_GPU_PRECISION', bits, 'trades', len(first['tradeLogs']), 'delta_vs_fp64',
                      round(balance - expected, 8), 'median_ms', round(median(values), 3),
                      'KIPS', round(bars / median(values), 3))
        self._benchmarkFeatures(rows)
        if os.environ.get('ATM_RESEARCH_FILES') == 'confirm':
            self._benchmarkFiles(saved['GPU'], source)

    def _priorArraySimulation(self):
        """Load the unedited pre-array implementation for the second replay only."""
        import importlib
        import subprocess
        import sys
        import types
        revision = 'e6e6d20326f417477ff0df58ab5255d892d8e841'
        for suffix in ('gpu.parallel_analysis', 'gpu.streaming', 'gpu_replay', 'simulation'):
            name = 'research.core.simulation.' + suffix
            current = importlib.import_module(name)
            path = Path(current.__file__)
            source = subprocess.check_output(['git', 'show', revision + ':' + path.relative_to(PROJECT).as_posix()],
                                             cwd = PROJECT)
            prior = types.ModuleType(name)
            prior.__file__, prior.__package__ = str(path), current.__package__
            self.addCleanup(sys.modules.__setitem__, name, current)
            sys.modules[name] = prior
            exec(compile(source, str(path), 'exec'), vars(prior))
        return prior.Simulation

    def _mixedReplaySettings(self, request, symbols, start, bars):
        """Use installed CPU/GPU strategies on the same real, ordered market universe."""
        import copy
        from common.trade_strat.teffunctions import TEFFUNCTIONS_DESCRIPTORS
        from research.core.simulation.gpu.strategy_registry import load_registry
        from test_gpu_tef_parity import TEFRealMarketParityTests
        registry = load_registry(PROJECT)
        names = tuple(sorted(set(TEFFUNCTIONS_DESCRIPTORS).intersection(registry.names()))) + ('example_momentum',)
        self.assertIn('PATHFINDER', names)
        self.assertGreater(len(names), 2)
        self.assertLessEqual(len(names), len(symbols))
        configs = request['currencyAnalysisConfigurations']
        pathfinder = configs.pop('SMA20')
        assigned = {}
        for index, symbol in enumerate(symbols):
            name = names[index % len(names)]
            assigned[symbol] = name
            position = request['positions'][symbol]
            position['currencyAnalysisConfigurationCode'] = symbol
            trade = request['tradeConfigurations'][symbol]
            if name == 'PATHFINDER':
                configs[symbol] = copy.deepcopy(pathfinder)
            elif name == 'example_momentum':
                trade.pop('teff_functionType')
                trade.pop('teff_functionParams')
                trade.update(strategyType=name, strategyParams=dict(threshold=.0005, quantity=1.))
                minute = dict(pathfinder['0'], STS_Master=False, SMA_Master=True,
                              SMA_0_LineActive=True, SMA_0_NSamples=14)
                configs[symbol] = {'0':minute}
            else:
                source = TEFRealMarketParityTests._configuration(registry.resolve(name), bars, start,
                    position['precisions'], position['contractType'], trade['orderType'], False)
                configs[symbol] = next(iter(source['currencyAnalysisConfigurations'].values()))
                trade.update(teff_functionType=name, teff_functionParams=[
                    field['defaultValue'] for field in TEFFUNCTIONS_DESCRIPTORS[name]])
        print('MIXED_REPLAY_ASSIGNMENTS', json.dumps(assigned,sort_keys=True), flush=True)
        return assigned

    def _integratedReplay(self, channels):
        """Run the actual fetch, analysis, trading, save and read paths independently."""
        import copy
        from tempfile import TemporaryDirectory
        import torch
        from common.comm import ipc
        from common.trade_strat.teffunctions import TEFFUNCTIONS_DESCRIPTORS
        from gpu_portfolio_data import SYMBOLS, _history
        from research.core.cli.simulation_input import validate
        from research.core.simulation.results.result_store import ResultWorker, readResult
        from research.core.simulation.simulation import Simulation
        from test_gpu_analysis import STS_PARAMS
        start = 1719792000
        days = int(os.environ.get('ATM_RESEARCH_DAYS', '7'))
        self.assertIn(days, (1, 2, 7, 30, 31, 60, 61, 730))
        modes = ('CPU', 'GPU64')
        compare_arrays = os.environ.get('ATM_RESEARCH_VERIFY_ARRAYS') == 'confirm'
        if compare_arrays:
            self.assertEqual(days, 730)
        if days == 730:
            # Run each long measurement in its own process so prior results do not occupy RAM.
            self.assertEqual(os.environ.get('ATM_PORTFOLIO_LONG'), 'confirm')
            mode = os.environ.get('ATM_RESEARCH_REPLAY')
            self.assertIn(mode, ('CPU', 'GPU32', 'GPU64'))
            modes = (mode, mode) if compare_arrays else (mode,)
        tail = int(os.environ.get('ATM_RESEARCH_TAIL_MINUTES', '0'))
        self.assertIn(tail, (0, 1) if days in (30, 60) else (0,))
        bars = days * 1440 + tail
        end = start + bars * 60
        width = int(os.environ.get('ATM_RESEARCH_SCALE', '0'))
        full_market = os.environ.get('ATM_RESEARCH_FULL_MARKET') == 'confirm'
        mixed_margin = os.environ.get('ATM_RESEARCH_MIXED_SLIPPAGE') == 'confirm'
        observe = os.environ.get('ATM_RESEARCH_FULL_OBSERVER') == 'confirm'
        reference = os.environ.get('ATM_RESEARCH_REFERENCE')
        selected = os.environ.get('ATM_RESEARCH_SCALE_DEVICE')
        check_orders = os.environ.get('ATM_RESEARCH_COMPARE_ORDERS') == 'confirm'
        ledger_ab_enabled = os.environ.get('ATM_RESEARCH_LEDGER_AB') == 'confirm'
        historical = None
        historical_base = os.environ.get('ATM_RESEARCH_GPU_BASE')
        if historical_base:
            self.assertEqual(historical_base,'2b6d32d')
            self.assertTrue(width==50 and days==1 and tail==0 and full_market and mixed_margin)
            self.assertTrue(not observe and not reference and not check_orders and not compare_arrays and not ledger_ab_enabled)
            self.assertIn(selected,(None,'GPU64'))
            self.assertIsNone(os.environ.get('ATM_RESEARCH_LIMIT_TRIAL'))
            for flag in ('ATM_RESEARCH_PROFILE_IO','ATM_RESEARCH_PROFILE_STAGES','ATM_RESEARCH_PROFILE_REPORTS',
                         'ATM_RESEARCH_MIX_STRATEGIES'):
                self.assertNotEqual(os.environ.get(flag),'confirm','Historical E2E requires the original standalone PATHFINDER scope')
            selected = 'GPU64'
            historical = self.enterContext(_HistoricalGPUReplay(self))
        if ledger_ab_enabled:
            self.assertTrue(width == 50 and days == 1 and tail == 0 and full_market)
            self.assertTrue(mixed_margin and not observe and not reference and not check_orders and not compare_arrays)
            self.assertIn(selected, (None,'GPU64'))
            self.assertIsNone(os.environ.get('ATM_RESEARCH_LIMIT_TRIAL'))
            for flag in ('ATM_RESEARCH_PROFILE_IO','ATM_RESEARCH_PROFILE_STAGES','ATM_RESEARCH_PROFILE_REPORTS'):
                self.assertNotEqual(os.environ.get(flag),'confirm','Ledger AB timings require stage profiling OFF')
            selected = 'GPU64'  # One fixture replay, followed by a separate engine-only diagnostic.
            print('LEDGER_AB_DIAGNOSTIC_MODE','Saved fixture results and fixture elapsed time are diagnostic only; not end-to-end speed evidence',flush=True)
        if check_orders:
            self.assertTrue(width and not selected and not observe and not reference)
        if reference:
            self.assertTrue(observe)
            self.assertIn(reference, ('record_cpu', 'compare_gpu'))
            self.assertEqual(selected, 'CPU' if reference == 'record_cpu' else 'GPU64')
        if observe:
            self.assertTrue(full_market and mixed_margin and width == 50 and (not selected or reference))
            self.assertIn(bars, (1440, 86401))
        if full_market or mixed_margin or selected:
            self.assertIn(width, (10, 30, 50))
        if width:
            self.assertIn(width, (10, 30, 50))
            if days != 1 and not observe and not check_orders:
                self.assertIn(selected, ('CPU','GPU32','GPU64'))
            self.assertEqual(os.environ.get('ATM_RESEARCH_PROCESS_IPC'), 'confirm')
            self.assertEqual(os.environ.get('ATM_RESEARCH_VERIFY_SHARED'), 'confirm')
            markets = _scaleMarkets(start, bars)
            SYMBOLS = tuple(markets)[:width]
            self.assertEqual(len(SYMBOLS), width)
            if selected:
                self.assertIn(selected, ('CPU','GPU32','GPU64'))
            modes = (selected,) if selected else ('GPU64', 'GPU64')
            if (observe and not reference) or check_orders:
                modes = ('GPU64', 'CPU')
            print('SCALE_MARKETS', width, start, end, ','.join(SYMBOLS), flush = True)
            print('SCALE_CONFIG', 'minutes', bars, 'full_market', full_market, 'mixed_slippage', mixed_margin, flush = True)
        request = readInput(PROJECT, 'simulation', 'example.json')
        request.update(simulationRange = [start, end], considerSlippage = True)
        asset = request['assets']['USDT']
        asset.update(_positionSymbols = list(SYMBOLS), _positionSymbols_crossed = list(SYMBOLS[:2]),
                     _positionSymbols_isolated = list(SYMBOLS[2:]))
        position = request['positions'].pop('BTCUSDT')
        trade = request['tradeConfigurations'].pop('PASSIVE')
        trade.update(orderType = 'MARKET', orderOffset = None, teff_functionType = 'PATHFINDER',
                     teff_functionParams = [item['defaultValue'] for item in TEFFUNCTIONS_DESCRIPTORS['PATHFINDER']])
        analyses = request['currencyAnalysisConfigurations']['SMA20']
        analyses['5'] = dict(analyses['0'], SMA_Master = False, MST_Master = True,
                             MST_0_LineActive = True, MST_0_NSamples = 2)
        analyses['0'].update(SMA_Master = False, STS_Master = True,
                             **{'STS_' + key: value for key, value in STS_PARAMS.items()})
        if days == 730 or width:
            # Match the standalone two-year PATHFINDER benchmark.
            from test_gpu_portfolio_pathfinder import _INITIAL
            request['considerSlippage'] = False
            asset.update(initialWalletBalance = _INITIAL, allocationRatio = 1,
                         _positionSymbols_crossed = [], _positionSymbols_isolated = list(SYMBOLS))
            trade.update(postStopLossReentry = True)
            analyses['5']['MST_0_NSamples'] = 5
        if mixed_margin:
            request['considerSlippage'] = True
            asset.update(_positionSymbols_crossed = list(SYMBOLS[::2]), _positionSymbols_isolated = list(SYMBOLS[1::2]))
        if os.environ.get('ATM_RESEARCH_LIMIT_TRIAL') in ('full', 'partial'):
            self.assertTrue(width)
            trade.update(orderType = 'LIMIT', orderOffset = .0005)
            request['partialLimitFills'] = os.environ['ATM_RESEARCH_LIMIT_TRIAL'] == 'partial'
            print('SCALE_LIMIT', os.environ['ATM_RESEARCH_LIMIT_TRIAL'], 'offset', trade['orderOffset'], flush=True)
        for symbol in SYMBOLS:
            if width:
                digits = markets[symbol]
                market = ('kline', 'aggTrade', 'depth', 'metric')
            else:
                _, _, digits, market = _history(symbol, start, 2)
                _history.cache_clear()
            isolated = symbol in asset['_positionSymbols_isolated']
            request['positions'][symbol] = dict(position, precisions = digits, tradeConfigurationCode = symbol,
                assumedRatio = 1 / len(SYMBOLS), weightedAssumedRatio = round(position['leverage'] / len(SYMBOLS), 3), isolated = isolated,
                firstOpenTSs = dict.fromkeys(market, start), dataRanges = {key: [[start, end - 1]] for key in market})
            request['tradeConfigurations'][symbol] = dict(trade, isolated = isolated)
        mixed_assignments = None
        if os.environ.get('ATM_RESEARCH_MIX_STRATEGIES') == 'confirm':
            self.assertTrue(width and check_orders and not full_market and not ledger_ab_enabled)
            mixed_assignments = self._mixedReplaySettings(request, SYMBOLS, start, bars)
        if hasattr(self,'saved_winner'):
            winner = self.saved_winner
            self.assertEqual(mixed_assignments,winner['assignments'])
            self.assertEqual([start,end],winner['span'])
            self.assertFalse(request['considerSlippage'])
            self.assertEqual(asset['initialWalletBalance'],winner['initial'])
            request['tradeConfigurations'] = winner['trades']
            for symbol, samples in winner['mst'].items():
                request['currencyAnalysisConfigurations'][symbol]['5']['MST_0_NSamples'] = samples
            modes = ('GPU64','CPU','GPU'+str(winner['enginePrecision']))
        client = ipc.IPCAssistant('SIMULATOR0', channels)
        self.addCleanup(client.terminate)
        server = ipc.IPCAssistant('SIMULATIONMANAGER', channels)
        self.addCleanup(server.terminate)
        updates = []
        for name in ('onSimulationUpdate', 'onSimulationCompletion'):
            server.addFARHandler(name, lambda requester, **event: updates.append(event),
                                 executionThread = ipc._THREADTYPE_MT, immediateResponse = False)
        folder = TemporaryDirectory(dir = Path(__file__).parent, prefix = 'result_benchmark_')
        self.addCleanup(folder.cleanup)
        observer = None
        if full_market:
            from gpu_full_market_config import MODEL_CODE, configureAll, fullMarketRegistry
            spec = self.enterContext(fullMarketRegistry())
            configureAll(request, MODEL_CODE)
            if reference:
                from gpu_market_observer import ReusableMarketObserver
                parent = Path(__file__).resolve().parent
                reference_dir = parent / ('result_benchmark_reference_' + str(bars))
                if reference == 'record_cpu':
                    reference_dir.mkdir()
                self.assertTrue(reference_dir.is_dir() and reference_dir.resolve() == reference_dir)
                observer = ReusableMarketObserver(SYMBOLS, start, bars, spec.features,
                    reference_dir=reference_dir, mode=reference)
                self.addCleanup(observer.close)
            elif observe:
                from gpu_market_observer import FullMarketObserver
                observer = FullMarketObserver(SYMBOLS, start, bars, spec.features)
                self.addCleanup(observer.close)
        worker = ResultWorker(folder.name, server)
        worker.start()
        self.addCleanup(worker.terminate)
        outputs = {}
        timings = None
        order_checkpoints = (_OrderCheckpoints(SYMBOLS) if check_orders and
                             os.environ.get('ATM_RESEARCH_ORDER_CHECKPOINTS') == 'confirm' else None)
        if order_checkpoints:
            self.addCleanup(order_checkpoints.stop)
        ledger_ab = _LedgerAB(self) if ledger_ab_enabled else None
        if ledger_ab:
            self.addCleanup(ledger_ab.stop)
        for run_index, mode in enumerate(modes):
            if compare_arrays and run_index:
                Simulation = self._priorArraySimulation()
            device = 'CPU' if mode == 'CPU' else 'GPU'
            code = 'integrated_' + mode
            if width:
                code += '_' + str(run_index)
            settings = dict(copy.deepcopy(request), device = device, simulationCode = code)
            if observe:
                settings['inferencePrecision'] = 32
            if device == 'GPU':
                settings['precision'] = int(mode[3:])
                if run_index==2 and hasattr(self,'saved_winner'):
                    settings.pop('precision')
                    for field in ('enginePrecision','analysisPrecision','strategyParameterPrecision','inferencePrecision'):
                        settings[field]=self.saved_winner[field]
            params = validate(settings)
            if device == 'GPU':
                if 'enginePrecision' in settings:
                    for field in ('enginePrecision','analysisPrecision','strategyParameterPrecision','inferencePrecision'):
                        self.assertEqual(params[field],max(32,settings[field]) if field=='analysisPrecision' else settings[field])
                else:
                    self.assertEqual(params['precision'], int(mode[3:]))
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            if not compare_arrays and ((not width and days == 730) or (device == 'GPU' and os.environ.get('ATM_RESEARCH_PROFILE_IO') == 'confirm')):
                timings = _ReplayTimings(self, mode, Simulation)
            memory = _ReplayMemory(self) if os.environ.get('ATM_RESEARCH_MEMORY') == 'confirm' else None
            begin = time.perf_counter()
            simulation = Simulation(path_project = str(PROJECT), simulatorIndex = 0, ipcA = client,
                                    creationTime = start, **params)
            if order_checkpoints:
                order_checkpoints.start(mode)
            if ledger_ab:
                ledger_ab.start()
            simulation.start()
            if observer and simulation.getStatus() != 'ERROR':
                (observer.start_gpu if device == 'GPU' else observer.start_cpu)(simulation)
            if full_market and simulation.getStatus() != 'ERROR':
                active = simulation._Simulation__analyzers['SMA20']['analysisParams']
                names = {name.split('_')[0] for by_interval in active.values() for name in by_interval}
                self.assertEqual(len(names), 17)
                print('FULL_ANALYSES', mode, {i:sorted(v) for i, v in active.items()}, flush=True)
                if device == 'GPU':
                    features = simulation._Simulation__gpuSettings['features_by_symbol']
                    self.assertEqual(set(features), set(SYMBOLS))
                    for group in features.values():
                        self.assertEqual({f.analysis for f in group if f.source == 'indicator'}, names)
                    print('FULL_GPU_FEATURES', len(features), len(features[SYMBOLS[0]]), flush=True)
            deadline = begin + (max(3600, 300 * days) if width and (selected or observe or check_orders) else 3600 if days == 730 else 600)
            checkpoint = begin + 60
            while simulation.getStatus() not in ('ERROR', 'COMPLETED') and time.perf_counter() < deadline:
                client.processFARRs()
                if (days == 730 or width) and time.perf_counter() >= checkpoint:
                    import psutil
                    print('REPLAY_PROGRESS', mode, round(time.perf_counter() - begin, 2), 's',
                          'prepared_to', simulation._Simulation__data_lastPrepared,
                          'completion', simulation._Simulation__completion,
                          'available_MiB', psutil.virtual_memory().available // 2**20, flush = True)
                    checkpoint = time.perf_counter() + 60
                if timings and device == 'CPU':
                    cursor = simulation._Simulation__nextAnalysisTarget
                    tick = time.perf_counter()
                    simulation.process()
                    if cursor != simulation._Simulation__nextAnalysisTarget:
                        timings.cpu += time.perf_counter() - tick
                else:
                    simulation.process()
                if observer and observer.errors:
                    self.fail(str(observer.errors[:2]))
                server.processFARs()
                time.sleep(.0005)
            self.assertEqual(simulation.getStatus(), 'COMPLETED', simulation._Simulation__errorMsg)
            if order_checkpoints:
                order_checkpoints.stop()
            if ledger_ab:
                ledger_ab.stop()
            # The simulator changes state before its completion notification
            # crosses the queue and reaches the manager's main-thread deque.
            notified_at = time.perf_counter()
            server.processFARs()
            while not any(event['simulationCode'] == code and 'simulationSummary' in event for event in updates):
                if time.perf_counter() - notified_at >= 5:
                    self.fail('No manager completion notification after saved simulation ' + code)
                time.sleep(.0005)
                server.processFARs()
            print('COMPLETION_DELIVERY_MS', mode, round((time.perf_counter() - notified_at) * 1000, 3), flush = True)
            if device == 'GPU':
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            if observer:
                with self.subTest(observation=mode):
                    (observer.stop_gpu if device == 'GPU' else observer.stop_cpu)()
            if os.environ.get('ATM_RESEARCH_VERIFY_SHARED') == 'confirm' and device == 'GPU':
                transport = simulation.getMarketTransportStats()
                print('MARKET_SLOTS', transport, flush = True)
                self.assertGreater(transport['shared_responses'], 0)
                self.assertEqual(transport['receive_failures'], 0)
                self.assertEqual(transport['active_slots'], 0)
                self.assertEqual(transport['active_bytes'], 0)
                self.assertLessEqual(transport['peak_bytes'], 128 * 1024 * 1024)
            if memory:
                memory.report(mode)
                if device == 'GPU':
                    print('CUDA_MEMORY', mode, 'peak_allocated', torch.cuda.max_memory_allocated(),
                          'peak_reserved', torch.cuda.max_memory_reserved(), flush = True)
            if timings:
                timings.report(begin, elapsed)
                if device == 'GPU':
                    expected = (bars + 30 * 1440 - 1) // (30 * 1440)
                    for stage in ('build', 'stream', 'evaluate', 'reports'):
                        self.assertEqual(timings.calls[stage], expected, stage)
            path = worker.store.resultPath(code)
            if memory:
                import hashlib
                with path.open('rb') as stream:
                    print('REPLAY_FILE', mode, hashlib.file_digest(stream, 'sha256').hexdigest(), flush = True)
            with path.open('rb') as stream:
                record = readResult(stream)
            result = record['result']
            # Validate GPU-only settings against the request before comparing
            # every common field, including NN precision, to the CPU reference.
            if device == 'GPU' and not historical:
                self.assertEqual(result['enginePrecision'],params['enginePrecision'])
                self.assertEqual(result['analysisPrecision'],max(32,params['analysisPrecision']))
                print('SAVED_PRECISIONS', mode, result['enginePrecision'],result['analysisPrecision'],
                      result['inferencePrecision'],flush=True)
                result = {key:value for key,value in result.items()
                          if key not in ('enginePrecision','analysisPrecision')}
            if not historical:
                self.assertEqual(result['inferencePrecision'],params['inferencePrecision'])
            outputs[run_index if compare_arrays or width else device] = result
            if selected or os.environ.get('ATM_RESEARCH_DIGEST') == 'confirm':
                for section in sorted(result):
                    print('RESULT_DIGEST', mode, section, _fingerprintResult(result[section]), flush = True)
            if width and selected and days > 1:
                for day in range(days + bool(tail)):
                    lower = start + day * 86400
                    upper = lower + 86400
                    logs = [r for r in result['tradeLogs'] if lower <= r['timestamp'] < upper]
                    reports = {k:v for k,v in result['periodicReports'].items() if lower <= k < upper}
                    print('SCALE_DAY', day, len(logs), _fingerprintResult(logs),
                          len(reports), _fingerprintResult(reports), flush=True)
            traded = {trade['positionSymbol'] for trade in result['tradeLogs']}
            if hasattr(self,'saved_winner'):
                actual = result['simulationSummary']['USDT']['walletBalance_final']
                best = self.saved_winner['best']
                print('WINNER_REPLAY', mode, json.dumps(dict(balance=actual,nTrades=len(result['tradeLogs']),
                    same_evaluation=run_index==2,analysis_bits=params.get('analysisPrecision',params.get('precision')),
                    delta_balance_percent=100*(actual/best['finalBalance']-1),
                    delta_trade_percent=100*(len(result['tradeLogs'])/best['nTrades']-1)
                        if best['nTrades'] else None)),flush=True)
                if run_index==2:
                    self.assertEqual(len(result['tradeLogs']),best['nTrades'])
                    self.assertEqual(actual,round(best['finalBalance'],8))
            if mixed_assignments is not None:
                from collections import Counter
                counts = Counter(mixed_assignments[row['positionSymbol']] for row in result['tradeLogs'])
                print('MIXED_REPLAY_TRADES',mode, {name:counts[name] for name in sorted(set(mixed_assignments.values()))},
                      flush=True)
            if width:
                self.assertEqual(set(result['positions']), set(SYMBOLS))
                self.assertTrue(traded and traded <= set(SYMBOLS))
                print('LEDGER_AB_FIXTURE_SCALE_DIAGNOSTIC' if ledger_ab else 'SCALE_RESULT', width, run_index, 'traded', len(traded), 'symbol_KIPS',
                      round(bars * width / elapsed / 1000, 3), flush = True)
            else:
                self.assertEqual(traded, set(SYMBOLS))
            self.assertTrue(result['periodicReports'])
            print('LEDGER_AB_FIXTURE_RUN_DIAGNOSTIC' if ledger_ab else 'INTEGRATED', mode, bars, 'minutes', len(result['tradeLogs']), 'trades',
                  len(result['periodicReports']), 'reports', round(elapsed, 4), 's', round(bars / elapsed / 1000, 3),
                  'KIPS', path.stat().st_size, 'bytes', 'wallet', result['simulationSummary']['USDT']['walletBalance_final'],
                  'peak_cuda_bytes', torch.cuda.max_memory_allocated() - base if device == 'GPU' else 0, flush = True)
            del simulation
            if width and memory:
                memory.close()
            if ledger_ab:
                ledger_ab.run()
            if historical:
                historical.report()
        if width and selected:
            self.assertEqual(len(outputs), 1)
            return
        if width:
            if check_orders:
                gpu_rows, cpu_rows = [outputs[index]['tradeLogs'] for index in range(2)]
                for index, (gpu_row, cpu_row) in enumerate(zip(gpu_rows, cpu_rows)):
                    if gpu_row != cpu_row:
                        def describe(row):
                            return {k:v for k,v in row.items() if k != 'tradeControlTracker'}
                        print('ORDER_FIRST', index, 'fields', [k for k in cpu_row if cpu_row[k]!=gpu_row.get(k)],
                              'gpu', describe(gpu_row), 'cpu', describe(cpu_row), flush=True)
                        for side, rows in (('GPU',gpu_rows), ('CPU',cpu_rows)):
                            for symbol in sorted({gpu_row['positionSymbol'],cpu_row['positionSymbol']}):
                                print('ORDER_WINDOW', side, symbol,
                                      [describe(row) for row in rows[:index] if row['positionSymbol']==symbol][-2:],
                                      [describe(row) for row in rows[index:index+200] if row['positionSymbol']==symbol][:2],flush=True)
                        self.fail('First different trade ' + str(index))
                self.assertEqual(len(gpu_rows),len(cpu_rows))
            self.assertEqual(outputs[0].keys(), outputs[1].keys())
            for section in outputs[0]:
                self.assertEqual(_fingerprintResult(outputs[0][section]), _fingerprintResult(outputs[1][section]), section)
            print('SCALE_MATCH', width, sorted(outputs[0]), flush = True)
            return
        if compare_arrays:
            prior, current = outputs[1], outputs[0]
            self.assertEqual(prior.keys(), current.keys())
            for key in prior:
                if key == 'tradeLogs':
                    self.assertEqual(len(prior[key]), len(current[key]))
                    for index, (old, new) in enumerate(zip(prior[key], current[key])):
                        self.assertEqual(old, new, 'First different trade ' + str(index))
                elif key == 'periodicReports':
                    self.assertEqual(prior[key].keys(), current[key].keys())
                    for stamp in prior[key]:
                        self.assertEqual(prior[key][stamp], current[key][stamp], 'Report ' + str(stamp))
                else:
                    self.assertEqual(prior[key], current[key], key)
            print('ARRAYS_MATCH', mode, sorted(current), flush = True)
            return
        if days == 730:
            return
        cpu, gpu = outputs['CPU'], outputs['GPU']
        self.assertEqual(cpu.keys(), gpu.keys())
        for key in cpu:
            if key == 'tradeLogs':
                for i, (left, right) in enumerate(zip(cpu[key], gpu[key])):
                    self.assertEqual(left, right, 'First differing trade ' + str(i))
                self.assertEqual(len(cpu[key]), len(gpu[key]))
            else:
                self.assertEqual(cpu[key], gpu[key], key)
        print('INTEGRATED_MATCH', sorted(cpu), flush = True)

    def _measureIVP(self, rows):
        import subprocess
        import torch
        from statistics import median
        from research.core.simulation.gpu import analysis
        from test_gpu_analysis import cudaTables
        revision = '6df77528cd5f6cf2be5cf304563d8e0474ff8418'
        path = 'src/research/core/simulation/gpu/analysis.py'
        original = subprocess.check_output(['git', 'show', revision + ':' + path], cwd = PROJECT)
        namespace = {'__file__': str(PROJECT / path), '__package__': analysis.__package__,
                     '__name__': analysis.__package__ + '.previous_analysis'}
        exec(compile(original, str(PROJECT / path), 'exec'), namespace)
        params = {'nSamples': 30, 'gammaFactor': .05, 'deltaFactor': 1.,
                  'prominence': .1, 'distance': 5, 'height': .5}
        table = cudaTables({'kline': {row[0]: row for row in rows['kline']}})['kline']
        timings = {'previous': [], 'current': []}
        reference = None
        for name in ('previous', 'current', 'current', 'previous') * 3:
            call = namespace['precompute_ivp_hybrid'] if name == 'previous' else analysis.precompute_ivp_hybrid
            torch.cuda.synchronize()
            begin = time.perf_counter()
            output = call(table, {'price': 1, 'quantity': 3, 'quote': 8}, params, precision = 64)
            torch.cuda.synchronize()
            timings[name].append(1000 * (time.perf_counter() - begin))
            if reference is None:
                reference = output
                self.assertTrue(any(bool(torch.isfinite(values).any()) for values in output.values()))
            torch.testing.assert_close(output, reference, equal_nan = True, atol = 0, rtol = 0)
        for name, samples in timings.items():
            ms = median(samples[1:])
            print('RESEARCH_IVP', name, 'median_ms', round(ms, 3), 'KIPS', round(len(table) / ms, 3))

    def _measurePrecision(self, rows):
        """Check actual exchange tick resolution before enabling a global arithmetic format."""
        import torch
        values = torch.tensor([row[2:6] for row in rows['kline']], dtype = torch.float64, device = 'cuda')
        amounts = torch.tensor([row[8] for row in rows['kline']], dtype = torch.float64, device = 'cuda')
        depth = torch.tensor([row[2:14] for row in rows['depth'] if None not in row[2:14]],
                             dtype = torch.float64, device = 'cuda')
        self.assertTrue(torch.isfinite(values).all().item())
        self.assertTrue(torch.isfinite(amounts).all().item())
        self.assertTrue(torch.isfinite(depth).all().item())
        self.assertGreater(depth.numel(), 0)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            candidate = values.to(dtype)
            tick = (values * 10).round()
            restored = (candidate.double() * 10).round()
            changed = int((tick != restored).sum())
            lost = int((candidate == (values + .1).to(dtype)).sum())
            amountOverflow = int((~torch.isfinite(amounts.to(dtype))).sum())
            depthOverflow = int((~torch.isfinite(depth.to(dtype))).sum())
            print('RESEARCH_PRECISION', str(dtype), 'prices', values.numel(), 'changed', changed,
                  'lost_tick', lost, 'volume_overflow', amountOverflow, 'depth_overflow', depthOverflow)
            if dtype == torch.float32:
                self.assertEqual((changed, lost, amountOverflow, depthOverflow), (0, 0, 0, 0))

    def _benchmarkFeatures(self, rows):
        import torch
        from test_gpu_analysis import STS_PARAMS
        from research.core.simulation.gpu.pipeline import build_analysis
        from research.core.simulation.gpu.strategy_registry import load_registry, bind_analysis_features
        if not (PROJECT / 'sys/data/common/trading_strategies/tef/functions/pathfinder_gpu.cuh').is_file():
            return
        features = load_registry(PROJECT).resolve('PATHFINDER').features
        bound = bind_analysis_features(features, {5: {'MST_0': {'nSamples': 2}}, 0: {'STS': STS_PARAMS}})
        raw = {table: {row[0]: row for row in values} for table, values in rows.items()}
        begin = time.perf_counter()
        inputs = build_analysis({'BTCUSDT': raw}, {'BTCUSDT': {'price': 1, 'quantity': 3, 'quote': 8}},
                                bound, precision = 64)
        data = inputs.features[0].cpu()
        self.assertEqual(tuple(data.shape), (len(raw['kline']), 5))
        self.assertEqual(torch.nonzero(data[:, 0]).flatten().tolist(), list(range(59, len(data), 60)))
        self.assertTrue(data[:, 1].eq(1).all())
        self.assertTrue(data[:, 2].equal(inputs.prices[0, :, 3].cpu()))
        self.assertTrue(torch.isnan(data[:59, 3]).all())
        self.assertTrue(torch.isfinite(data[-1, 3:]).all())
        print('RESEARCH_FEATURES_MS', round(1000 * (time.perf_counter() - begin), 3))
        # FP32 prices cannot represent Unix timestamps with one-minute resolution.
        # All decision boundaries must still be computed from integer timestamps.
        single = build_analysis({'BTCUSDT': raw}, {'BTCUSDT': {'price': 1, 'quantity': 3, 'quote': 8}},
                                bound, precision = 32)
        self.assertTrue(torch.equal(single.features[0, :, :2].cpu(), data[:, :2]))
        self.assertTrue(torch.equal(single.features[0, :, 2], single.prices[0, :, 3]))

    def _benchmarkFiles(self, simulation, ipc):
        from tempfile import TemporaryDirectory
        from research.core.cli import gpu_jobs
        from research.core.optimization.results import OptimizationResultStore
        from research.core.simulation.results.result_store import ResultStore, readResult
        with TemporaryDirectory(dir = Path(__file__).parent, prefix = 'result_benchmark_') as root:
            code = simulation.pop('simulationCode')
            store = ResultStore(root)
            begin = time.perf_counter()
            store.save(code, simulation)
            with ResultStore(root).resultPath(code).open('rb') as stream:
                self.assertEqual(readResult(stream)['result'], simulation)
            print('RESEARCH_BIN_ROUNDTRIP_MS', round(1000 * (time.perf_counter() - begin), 3))
            job = gpu_jobs.prepare(PROJECT, 'example_market.json', 'optimization')
            job['ipcA'] = ipc
            jobs = gpu_jobs.OptimizationJobs(root)
            try:
                begin = time.perf_counter()
                code = jobs.start(job)
                self.assertEqual(jobs.pause(code)['state'], 'paused')
                self.assertEqual(jobs.store.list(), [])
                self.assertIn(jobs.resume(code)['state'], ('queued', 'running'))
                while time.perf_counter() - begin < 90:
                    ipc.processFARRs()
                    if jobs.status(code)['state'] in ('completed', 'failed', 'cancelled'):
                        break
                    time.sleep(.002)
                self.assertEqual(jobs.status(code)['state'], 'completed', jobs.status(code))
            finally:
                jobs.close()
            result = OptimizationResultStore(root)
            self.assertEqual(result.list(), [code])
            document = result.read(code)
            self.assertEqual(gpu_jobs.OptimizationJobs(root).result(code), document)
            self.assertEqual(set(document), {'rCode', 'time', 'results'})
            target = document['results']['0']
            self.assertEqual(target['bestResult'], target['records'][-1])
            tc = result.read_trade_config(code, 0)
            self.assertEqual(tc['strategyType'], 'sma')
            self.assertEqual(tc['strategyParams'], {**target['bestResult']['modelParams']['strategy'],
                                                    **target['bestResult']['modelParams']['analysis']})
            self.assertIn('nSamples', tc['strategyParams'])
            self.assertCountEqual([p.suffix for p in Path(root).rglob('*') if p.is_file()],
                                  ['.bin', '.json', '.tc'])
            print('RESEARCH_SEARCH_AND_RELOAD_MS', round(1000 * (time.perf_counter() - begin), 3))
            # Check the legacy TEF export contract separately from the real joint search.
            settings = target['config']
            settings.pop('strategyType')
            settings['exitFunctionType'] = 'PATHFINDER'
            values = list(range(24))
            target['bestResult']['modelParams'] = values
            target['records'] = [target['bestResult']]
            result.save('tef_export', document['time'], {'0': target})
            tc = result.read_trade_config('tef_export', 0)
            self.assertEqual(tc['teff_functionType'], 'PATHFINDER')
            self.assertEqual(tc['teff_functionParams'], values)
            self.assertNotIn('strategyParams', tc)
            bitsList = (32, 16) if os.environ.get('ATM_RESEARCH_COMPARE_PRECISION') == 'confirm' else (32,)
            for bits, filename in ((bits, name) for bits in bitsList
                                   for name in ('example.json', 'example_pathfinder_market.json')):
                job = gpu_jobs.prepare(PROJECT, filename, 'optimization')
                if bits == 16:
                    job['input'].update(enginePrecision=32,analysisPrecision=bits,strategyParameterPrecision=bits,
                        jobCode=job['input']['jobCode']+'_half')
                job['ipcA'] = ipc
                jobs = gpu_jobs.OptimizationJobs(root)
                begin = time.perf_counter()
                try:
                    code = jobs.start(job)
                    while time.perf_counter() - begin < 90:
                        ipc.processFARRs()
                        if jobs.status(code)['state'] in ('completed', 'failed', 'cancelled'):
                            break
                        time.sleep(.002)
                    self.assertEqual(jobs.status(code)['state'], 'completed', jobs.status(code))
                finally:
                    jobs.close()
                target = result.read(code)['results']['0']
                self.assertEqual(target['config']['enginePrecision'],32)
                self.assertEqual(target['config']['analysisPrecision'],max(32,bits))
                self.assertEqual(target['config']['strategyParameterPrecision'],bits)
                self.assertEqual(target['bestResult'], target['records'][-1])
                tc = result.read_trade_config(code, 0)
                if filename == 'example_pathfinder_market.json':
                    parameters = target['config']['analysisParameters']
                    self.assertIn(parameters['5']['MST_0']['nSamples'], range(3, 9))
                    self.assertIn(parameters['0']['STS']['MMACDFast'], range(3, 6))
                    for record in target['records']:
                        self.assertIn(record['modelParams']['analysis']['5']['MST_0']['nSamples'], range(3, 9))
                        self.assertIn(record['modelParams']['analysis']['0']['STS']['MMACDFast'], range(3, 6))
                    self.assertEqual(parameters, target['bestResult']['modelParams']['analysis'])
                    self.assertEqual(tc['teff_functionParams'], target['bestResult']['modelParams']['strategy'])
                else:
                    self.assertEqual(tc['strategyType'], 'sma')
                print('RESEARCH_EXAMPLE_MS', filename, 'FP', bits, round(1000 * (time.perf_counter() - begin), 3))
