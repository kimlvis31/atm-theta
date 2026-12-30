import ast
import importlib
import hashlib
import io
import pickle
import queue
import sqlite3
import threading
import time
import traceback
import types
import unittest
import uuid
from pathlib import Path
from collections import deque
from unittest import mock

from research.core.simulation.results.result_store import ResultStore, ResultWorker, readResult, writeResult
from research.core.training.training_ipc import TrainingIPC
from common.neural_networks.model_store import readDescriptions
from common.runtime.core_startup import SAVE_STATE_SIZE

_PROJECT = Path(__file__).resolve().parents[2]


def loadCoreClass(relativePath, className, **dependencies):
    # Execute the unchanged production class with supplied dependencies; skip module startup imports.
    sourcePath = _PROJECT / relativePath
    tree = ast.parse(sourcePath.read_text(encoding = 'utf-8'))
    classNode = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == className)
    namespace = dict(dependencies, __name__ = 'research_core_test_runtime')
    if relativePath.startswith('src/research/core/simulation/'):
        namespace['__package__'] = 'research.core.simulation'
    if relativePath == 'src/research/core/simulation/simulation.py' and className == 'Simulation':
        namespace['__package__'] = 'research.core.simulation'
        # Preserve the production inheritance while retaining these tests' local
        # analysis/model boundaries in the unchanged orchestration methods.
        for suffix, part in (('GPUReplay', 'gpu_replay'), ('Account', 'account'), ('Orders', 'orders'),
                             ('Execution', 'execution'), ('Reporting', 'reporting'),
                             ('StateDiagnostics', 'state_diagnostics')):
            namespace['Simulation' + suffix] = importlib.import_module(
                'research.core.simulation.' + part).Simulation
        contracts = importlib.import_module('common.trade_strat.contracts')
        namespace.update(usesTargetExposure=contracts.usesTargetExposure,
                         getConfiguredStrategyName=contracts.getConfiguredStrategyName)
    exec(compile(ast.Module(body = [classNode], type_ignores = []), str(sourcePath), 'exec'), namespace)
    return namespace[className]


class FakeIPC:
    def __init__(self):
        self.handlers = {}
        self.replies  = []
        self.calls    = []

    def addFARHandler(self, functionID, handler, **options):
        self.handlers[functionID] = (handler, options)

    def sendFARR(self, **message):
        self.replies.append(message)

    def sendFAR(self, **message):
        self.calls.append(message)
        return 91


class ResearchCoreSplitTests(unittest.TestCase):
    def testSimulatorStatusProjectsRuntimeFieldsForLocalMainOnly(self):
        SimulationManager = loadCoreClass('src/research/core/simulation/simulation_manager.py', 'SimulationManager')
        manager = SimulationManager.__new__(SimulationManager)
        manager._SimulationManager__simulators = [{'processName': 'SIMULATOR0', 'allocated_simulationCodes': {'RUN'}}]
        manager._SimulationManager__simulators_central = {'simulatorActivation': {0: True}}
        manager._SimulationManager__simulations = {
            'RUN': {'_status': 'PROCESSING', '_allocatedSimulator': 0, '_completion': 0.5, 'assets': {'private': 100}},
            'DONE': {'_status': 'COMPLETED', '_allocatedSimulator': None, '_completion': None}}
        status = manager._SimulationManager__far_getSimulatorStatus('MAIN')
        self.assertTrue(status['result'])
        self.assertEqual(status['simulators'], [{'name': 'SIMULATOR0', 'active': True, 'simulations': ['RUN']}])
        self.assertEqual(status['simulations']['RUN'], {'status': 'PROCESSING', 'simulator': 'SIMULATOR0', 'completion': 0.5})
        self.assertIsNone(status['simulations']['DONE']['simulator'])
        for requester in ('research-core/MAIN', 'live-core/MAIN', 'research-gui/GUI'):
            self.assertFalse(manager._SimulationManager__far_getSimulatorStatus(requester)['result'])

    def testSimulatorActivationValidatesBeforeExistingOperation(self):
        SimulationManager = loadCoreClass('src/research/core/simulation/simulation_manager.py', 'SimulationManager')
        manager = SimulationManager.__new__(SimulationManager)
        manager.ipcA = mock.Mock()
        manager.ipcA.requesterMatches.side_effect = lambda requester, *args, **kwargs: requester == 'research-gui/GUI'
        manager._SimulationManager__simulators = [{'processName': 'SIMULATOR0'}]
        operation = mock.Mock(return_value = {'result': False, 'responseOn': 'SIMULATORACTIVATION'})
        manager._SimulationManager__setSimulatorActivation = operation
        handler = manager._SimulationManager__far_setSimulatorActivation
        for target in (-1, 1, True, False, '0', None, []):
            self.assertFalse(handler('MAIN', 1, target, True)['result'])
        for activation in (0, 1, 'true', None):
            self.assertFalse(handler('MAIN', 1, 0, activation)['result'])
        for requester in ('research-core/MAIN', 'live-core/MAIN', 'live-gui/GUI'):
            self.assertFalse(handler(requester, 1, 0, True)['result'])
        operation.assert_not_called()
        for requester, target in (('MAIN', 0), ('research-gui/GUI', 'all')):
            self.assertEqual(handler(requester, 1, target, False)['responseOn'], 'SIMULATORACTIVATION')
        self.assertEqual(operation.call_count, 2)

    def modelModule(self):
        ipcModule = types.SimpleNamespace(_THREADTYPE_MT = 0, _THREADTYPE_AT = 1)
        with mock.patch.object(importlib.import_module('common.comm'), 'ipc', ipcModule, create = True):
            return importlib.import_module('research.core.training.model_worker')

    def testResearchTopologyContainsOnlyHistoricalCoreProcesses(self):
        tree = ast.parse((_PROJECT / 'src/research/core/main.py').read_text(encoding = 'utf-8'))
        for statement in tree.body:
            if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == '_PROCESSES_SUBS' for target in statement.targets):
                self.assertEqual(ast.literal_eval(statement.value), ['DATAMANAGER', 'TRADEMANAGER', 'SIMULATIONMANAGER'])
                break
        else:
            self.fail('Research process topology was not declared')
        for relative in ('exchange/binance_api.py', 'market_analysis/analyzer.py', 'neural_network_manager.py',
                         'market_data/neural_network.py', 'market_data/simulation.py', 'market_data/account.py'):
            self.assertFalse((_PROJECT / 'src/research/core' / relative).exists())

    def testTrainingCommandIsDeferredAndRespondsAfterExecution(self):
        ipcA = FakeIPC()
        commands = queue.Queue()
        trainingIPC = TrainingIPC(ipcA, commands)
        processed = []
        def command(requester, requestID, value):
            processed.append(value)
            return {'result': True, 'value': value}
        trainingIPC.addFARHandler('train', command, immediateResponse = True)
        callback, options = ipcA.handlers['train']
        callback('research-gui::GUI', 12, value = 7)
        self.assertEqual(processed, [])
        self.assertEqual(ipcA.replies, [])
        self.assertFalse(options['immediateResponse'])
        callback, arguments = commands.get_nowait()
        callback(**arguments)
        self.assertEqual(processed, [7])
        self.assertEqual(ipcA.replies[0]['functionResult'], {'result': True, 'value': 7})

    def testMarketReplyIsMarshaledToTrainingQueue(self):
        ipcA = FakeIPC()
        commands = queue.Queue()
        trainingIPC = TrainingIPC(ipcA, commands)
        received = []
        def onReply(responder, requestID, functionResult):
            received.append(functionResult)
        trainingIPC.sendFAR('DATAMANAGER', 'fetchMarketData', {'target': 'kline'}, onReply)
        ipcA.calls[0]['farrHandler']('DATAMANAGER', 91, {'result': 'SDF', 'data': [(1, 2)]})
        self.assertEqual(received, [])
        callback, arguments = commands.get_nowait()
        callback(**arguments)
        self.assertEqual(received, [{'result': 'SDF', 'data': [(1, 2)]}])

    def testBinaryRoundTripPreservesTypesAndRejectsUnknownFormat(self):
        original = {'simulationRange': (1, 2), 'periodicReports': {42: {'values': (1, 2)}}, 'assets': {'USDT': {'symbols': {'BTCUSDT'}}}}
        stream = io.BytesIO()
        writeResult(stream, '../한글/result', original)
        stream.seek(0)
        record = readResult(stream)
        self.assertEqual(record['result'], original)
        self.assertIsInstance(record['result']['simulationRange'], tuple)
        self.assertIn(42, record['result']['periodicReports'])
        with self.assertRaises(ValueError):
            readResult(io.BytesIO(b'bad header'))
        stream = io.BytesIO()
        writeResult(stream, 'code', {})
        header = stream.getvalue().split(b'\x80', 1)[0]
        stream = io.BytesIO(header + pickle.dumps({'version': 999}))
        with self.assertRaises(ValueError):
            readResult(stream)

    def testResultPathCannotEscapeOwnedDirectory(self):
        store = ResultStore('unused-project')
        for code in ('../outside', '..\\outside', 'CON', '/root/result', '한글', '긴코드' * 1000):
            path = store.resultPath(code)
            self.assertEqual(path.parent, store.path_results)
            self.assertEqual(path.stem[4:], hashlib.sha256(code.encode('utf-8')).hexdigest())
            self.assertLess(len(path.name), 100)
            stream = io.BytesIO()
            writeResult(stream, code, {})
            stream.seek(0)
            self.assertEqual(readResult(stream)['simulationCode'], code)

    def testResultWorkerDrainsBeforeJoinAndAcknowledgesOnlyAfterSave(self):
        ipcA = FakeIPC()
        ipcModule = types.SimpleNamespace(_THREADTYPE_MT = 0)
        with mock.patch.object(importlib.import_module('common.comm'), 'ipc', ipcModule, create = True):
            worker = ResultWorker('unused-project', ipcA)
        sequence = []
        worker.store = types.SimpleNamespace(save = lambda code, result: sequence.append(('saved', code, result)))
        ipcA.sendFARR = lambda **response: sequence.append(('ack', response))
        worker.start()
        ipcA.handlers['saveSimulationData'][0]('SIMULATOR0', 1, 'RUN', simulationRange = (1, 2))
        worker.terminate()
        self.assertFalse(worker.thread.is_alive())
        self.assertEqual(sequence[0], ('saved', 'RUN', {'simulationRange': (1, 2)}))
        self.assertEqual(sequence[1][1]['functionResult']['saveResult'], True)

    def testResultWorkerReleasesCompletedPayloadWhileIdle(self):
        import weakref
        class Logs(list):
            def __reduce__(self):
                return list,(list(self),)
        worker,assistant,_=self.resultWorkerWithProgress()
        stored=[]
        def save(code,result):
            stream=io.BytesIO()
            writeResult(stream,code,result)
            stream.seek(0)
            stored.append(readResult(stream)['result'])
        worker.store=types.SimpleNamespace(save=save)
        logs=Logs([{'timestamp':60,'price':1.25,'tradeControlTracker':{'kept':True}}])
        reference=weakref.ref(logs)
        worker.start()
        try:
            assistant.handlers['saveSimulationData'][0]('SIMULATOR0',1,'RAM',tradeLogs=logs,
                periodicReports={60:{'USDT':{'walletBalance_close':1000.}}})
            del logs
            worker.tasks.join()
            self.assertTrue(worker.thread.is_alive())
            self.assertIsNone(reference(),'Idle worker retained the completed save payload')
            self.assertEqual(stored[0]['tradeLogs'][0]['tradeControlTracker'],{'kept':True})
            self.assertEqual(stored[0]['periodicReports'][60]['USDT']['walletBalance_close'],1000.)
            self.assertTrue(assistant.replies[0]['functionResult']['saveResult'])
        finally:
            worker.terminate()

    def testSaveFailureIsReturnedInsteadOfCompleted(self):
        ipcA = FakeIPC()
        ipcModule = types.SimpleNamespace(_THREADTYPE_MT = 0)
        with mock.patch.object(importlib.import_module('common.comm'), 'ipc', ipcModule, create = True):
            worker = ResultWorker('unused-project', ipcA)
        worker.store = mock.Mock()
        worker.store.save.side_effect = OSError('disk full')
        worker.start()
        ipcA.handlers['saveSimulationData'][0]('SIMULATOR0', 1, 'RUN', simulationRange = (1, 2))
        worker.terminate()
        self.assertFalse(ipcA.replies[0]['functionResult']['saveResult'])
        self.assertEqual(ipcA.replies[0]['functionResult']['errorMsg'], 'disk full')

    def resultWorkerWithProgress(self):
        assistant = FakeIPC()
        assistant.saveProgress = [0] * SAVE_STATE_SIZE
        ipcModule = types.SimpleNamespace(_THREADTYPE_MT = 0)
        with mock.patch.object(importlib.import_module('common.comm'), 'ipc', ipcModule, create = True):
            worker = ResultWorker('unused-project', assistant)
        return worker, assistant, assistant.saveProgress

    def testResultWriteProgressCountsBeforeEnqueueAndOnlyFinishesAfterStorage(self):
        worker, assistant, progress = self.resultWorkerWithProgress()
        entered, release = threading.Event(), threading.Event()
        def save(code, result):
            entered.set()
            if not release.wait(2):
                raise RuntimeError('test did not release storage')
            raise OSError('disk full')
        worker.store = mock.Mock()
        worker.store.save.side_effect = save
        put = worker.tasks.put
        def enqueue(task):
            if task is not None and task[0] in ('save', 'remove'):
                self.assertGreater(progress[0], progress[1])
            put(task)
        worker.tasks.put = enqueue
        worker.start()
        try:
            assistant.handlers['saveSimulationData'][0]('SIMULATOR0', 1, 'RUN')
            self.assertTrue(entered.wait(2))
            self.assertEqual(progress[:4], [1, 0, 0, 0])
            worker.remove('OLD')
            assistant.handlers['fetchSimulationTradeLogs'][0]('GUI', 2, 'RUN')
            self.assertEqual(progress[:4], [2, 0, 0, 0])
        finally:
            release.set()
            worker.terminate()
        self.assertEqual(progress[:4], [2, 2, 1, 0])
        self.assertFalse(worker.thread.is_alive())

    def testResultEnqueueFailureSettlesAcceptedWriteAndFreezeDoesNotAccept(self):
        worker, assistant, progress = self.resultWorkerWithProgress()
        with mock.patch.object(worker.tasks, 'put', side_effect = queue.Full):
            with self.assertRaises(queue.Full):
                assistant.handlers['saveSimulationData'][0]('SIMULATOR0', 1, 'RUN')
        self.assertEqual(progress[:4], [1, 1, 1, 0])
        progress[4] = 1
        with self.assertRaises(RuntimeError):
            worker.remove('OLD')
        self.assertEqual(progress[:4], [1, 1, 1, 0])

    def testUnexpectedResultWorkerDeathFailsCurrentAndQueuedWrites(self):
        worker, assistant, progress = self.resultWorkerWithProgress()
        worker.store = mock.Mock()
        worker.store.save.side_effect = SystemExit('worker stopped')
        assistant.handlers['saveSimulationData'][0]('SIMULATOR0', 1, 'RUN')
        worker.remove('OLD')
        with self.assertRaises(SystemExit):
            worker._ResultWorker__run()
        self.assertEqual(progress[:4], [2, 2, 2, 1])
        self.assertEqual(worker.tasks.unfinished_tasks, 0)
        worker.remove('LATE')
        self.assertEqual(progress[:4], [2, 2, 2, 1])

    def testDescriptionsAndDetailsUseBinaryResultsAndIgnoreLegacyDatabase(self):
        store = ResultStore('unused-project')
        binaryPath = store.resultPath('BIN')
        deletedPath = store.resultPath('DELETED')
        legacyPath = Path('unused-project') / 'sys' / 'data' / 'db' / 'atmTheta_simulations.db'
        records = {}
        for path, code, result, deleted in (
                (binaryPath, 'BIN', {'simulationRange': (1, 2), 'tradeLogs': [{'value': 5}],
                                     'periodicReports': {42: {'value': 9}}}, False),
                (deletedPath, 'DELETED', None, True)):
            stream = io.BytesIO()
            writeResult(stream, code, result, deleted)
            records[path] = stream.getvalue()
        opened = []
        def openBinary(path, mode = 'r', *args, **kwargs):
            opened.append(path)
            return io.BytesIO(records[path])
        def isFile(path):
            return path in (binaryPath, deletedPath, legacyPath)
        with mock.patch.object(type(store.path_results), 'glob', return_value = [binaryPath, deletedPath]), \
             mock.patch.object(type(store.path_results), 'is_file', autospec = True, side_effect = isFile), \
             mock.patch.object(type(store.path_results), 'open', autospec = True, side_effect = openBinary), \
             mock.patch.object(sqlite3, 'connect') as connect:
            self.assertTrue(legacyPath.is_file())
            descriptions = store.descriptions()
            self.assertEqual(set(descriptions), {'BIN'})
            self.assertEqual(descriptions['BIN']['simulationRange'], (1, 2))
            self.assertEqual(store.detail('BIN', 'tradeLogs'), [{'value': 5}])
            self.assertEqual(store.detail('BIN', 'periodicReports'), {42: {'value': 9}})
            with self.assertRaises(KeyError):
                store.detail('DELETED', 'tradeLogs')
            with self.assertRaises(KeyError):
                store.detail('OLD', 'tradeLogs')
            connect.assert_not_called()
        self.assertNotIn(legacyPath, opened)

    def testExplicitLegacyModelUpdateCopiesLogsAndDeletionPersistsTombstone(self):
        # Construct the storage worker without its directory/thread setup; run real SQL handlers in memory.
        modelModule = self.modelModule()
        ModelWorker = modelModule.ModelWorker
        worker = ModelWorker.__new__(ModelWorker)
        worker._ModelWorker__neuralNetworkDescriptions = {}
        worker._ModelWorker__neuralNetworkCodesByID = {}
        worker._ModelWorker__path_project = 'unused-project'
        worker._ModelWorker__dmConfig = {'print_Error': False}
        description = {'neuralNetworkType': 'MLP', 'nKlines': 2, 'hiddenLayers': [], 'outputLayer': {'nNodes': 1},
                        'generationTime': 17, 'hashedControlKey': b'hashed',
                        'neuralNetworkConnectionData': [('WEIGHT', '0', [1, 2], 0.125)],
                        'trainingLogs': [{'epoch': 1}], 'performanceTestLogs': [{'loss': 2}]}
        with sqlite3.connect(':memory:') as sqlConn:
            cursor = sqlConn.cursor()
            worker._ModelWorker__th_initialDBRead(sqlConn, cursor, {})
            task = {'type': 'updateConnectionData', 'params': {'neuralNetworkCode': 'OLD', 'newNeuralNetworkConnectionData': [('WEIGHT', '0', [1, 2], 0.75)]}}
            with mock.patch.object(modelModule, 'loadModelDescriptions', return_value = {'OLD': description}):
                worker._ModelWorker__ensureCanonical(sqlConn, cursor, task)
            worker._ModelWorker__th_updateConnectionData(sqlConn, cursor, task)
            copied = readDescriptions(sqlConn)['OLD']
            self.assertEqual(copied['neuralNetworkConnectionData'], [('WEIGHT', '0', [1, 2], '0.75')])
            self.assertEqual(copied['trainingLogs'], [{'epoch': 1}])
            self.assertEqual(copied['performanceTestLogs'], [{'loss': 2}])
            self.assertEqual(description['neuralNetworkConnectionData'][0][-1], 0.125)
            worker._ModelWorker__th_removeDescription(sqlConn, cursor, {'params': {'neuralNetworkCode': 'OLD'}})
            self.assertEqual(readDescriptions(sqlConn), {})
            self.assertEqual(sqlConn.execute('SELECT neuralNetworkCode FROM modelTombstones').fetchall(), [('OLD',)])

    def testModelSQLThreadLoadsAndDrainsQueuedWritesBeforeJoin(self):
        modelModule = self.modelModule()
        assistant = FakeIPC()
        assistant.saveProgress = [0] * SAVE_STATE_SIZE
        connect = sqlite3.connect
        memoryURI = f'file:research_models_{uuid.uuid4().hex}?mode=memory&cache=shared'
        mainThreadID = threading.get_ident()
        sqlThreads = []
        def openMemoryDatabase(path):
            sqlThreads.append(threading.get_ident())
            return connect(memoryURI, uri = True)
        description = {'type': 'MLP', 'nKlines': 2, 'hiddenLayers': [{'size': 1}], 'outputLayer': {'size': 1},
                        'generationTime': 17, 'hashedControlKey': b'hashed',
                        'connections': [('weight', 'i-0', (0, 1), '0.125')]}
        reader = connect(memoryURI, uri = True)
        self.addCleanup(reader.close)
        with mock.patch.object(modelModule.os, 'makedirs'), \
             mock.patch.object(modelModule.sqlite3, 'connect', side_effect = openMemoryDatabase), \
             mock.patch.object(modelModule, 'loadModelDescriptions', return_value = {}):
            worker = modelModule.ModelWorker('unused-project', {'print_Error': False}, assistant)
            worker.start()
            try:
                assistant.handlers['addNeuralNetworkDescription'][0]('TRADEMANAGER', 'MODEL', description)
                assistant.handlers['addNeuralNetworkTrainingLog'][0]('TRADEMANAGER', 'MODEL', {'epoch': 1})
                assistant.handlers['updateNeuralNetworkConnectionData'][0]('TRADEMANAGER', 'MODEL', description['connections'])
                assistant.handlers['addNeuralNetworkPerformanceTestLog'][0]('TRADEMANAGER', 'MODEL', {'loss': 2})
                assistant.handlers['addNeuralNetworkDescription'][0]('TRADEMANAGER', 'REMOVED', description)
                assistant.handlers['removeNeuralNetworkDescription'][0]('TRADEMANAGER', 'REMOVED')
                assistant.handlers['loadNeuralNetworkDescriptions'][0]('TRADEMANAGER', 91)
            finally:
                worker.terminate()
        self.assertTrue(worker.initialTaskComplete())
        self.assertIsNone(worker.lastError)
        self.assertFalse(worker._ModelWorker__wThread.is_alive())
        self.assertEqual(worker._ModelWorker__taskQueue.unfinished_tasks, 0)
        self.assertEqual(assistant.saveProgress[:4], [6, 6, 0, 0])
        assistant.handlers['addNeuralNetworkTrainingLog'][0]('TRADEMANAGER', 'MODEL', {'epoch': 2})
        self.assertEqual(assistant.saveProgress[:4], [6, 6, 0, 0])
        self.assertTrue(sqlThreads)
        self.assertTrue(all(threadID != mainThreadID for threadID in sqlThreads))
        stored = readDescriptions(reader)['MODEL']
        self.assertEqual(stored['neuralNetworkConnectionData'], [('weight', 'i-0', [0, 1], '0.125')])
        self.assertEqual(stored['trainingLogs'], [{'epoch': 1}])
        self.assertEqual(stored['performanceTestLogs'], [{'loss': 2}])
        self.assertNotIn('REMOVED', readDescriptions(reader))
        self.assertEqual(assistant.replies[0]['requestID'], 91)
        self.assertEqual(assistant.replies[0]['functionResult']['MODEL']['trainingLogs'], [{'epoch': 1}])

    def testModelSQLInitializationFailureRespondsClearlyAndJoins(self):
        modelModule = self.modelModule()
        assistant = FakeIPC()
        assistant.saveProgress = [0] * SAVE_STATE_SIZE
        with mock.patch.object(modelModule.os, 'makedirs'), \
             mock.patch.object(modelModule.sqlite3, 'connect', side_effect = OSError('model file denied')):
            worker = modelModule.ModelWorker('unused-project', {'print_Error': False}, assistant)
            worker.start()
            try:
                assistant.handlers['addNeuralNetworkTrainingLog'][0]('TRADEMANAGER', 'MODEL', {'epoch': 1})
                assistant.handlers['loadNeuralNetworkDescriptions'][0]('TRADEMANAGER', 91)
            finally:
                worker.terminate()
        self.assertFalse(worker.initialTaskComplete())
        self.assertFalse(worker._ModelWorker__wThread.is_alive())
        self.assertEqual(worker._ModelWorker__taskQueue.unfinished_tasks, 0)
        self.assertIn('model file denied', worker.lastError)
        self.assertFalse(assistant.replies[0]['functionResult']['result'])
        self.assertIn('model file denied', assistant.replies[0]['functionResult']['errorMsg'])
        self.assertEqual(assistant.saveProgress[:4], [1, 1, 1, 0])

    def testModelEnqueueFailureAndFreezeDoNotLeavePendingWrites(self):
        modelModule = self.modelModule()
        assistant = FakeIPC()
        assistant.saveProgress = [0] * SAVE_STATE_SIZE
        with mock.patch.object(modelModule.os, 'makedirs'):
            worker = modelModule.ModelWorker('unused-project', {'print_Error': False}, assistant)
        with mock.patch.object(worker._ModelWorker__taskQueue, 'put', side_effect = queue.Full):
            with self.assertRaises(queue.Full):
                assistant.handlers['addNeuralNetworkTrainingLog'][0]('TRADEMANAGER', 'MODEL', {})
        self.assertEqual(assistant.saveProgress[:4], [1, 1, 1, 0])
        assistant.saveProgress[4] = 1
        with self.assertRaises(RuntimeError):
            assistant.handlers['addNeuralNetworkTrainingLog'][0]('TRADEMANAGER', 'MODEL', {})
        self.assertEqual(assistant.saveProgress[:4], [1, 1, 1, 0])

    def testUnexpectedModelWorkerDeathFailsQueuedWritesWithoutHanging(self):
        modelModule = self.modelModule()
        assistant = FakeIPC()
        assistant.saveProgress = [0] * SAVE_STATE_SIZE
        with mock.patch.object(modelModule.os, 'makedirs'):
            worker = modelModule.ModelWorker('unused-project', {'print_Error': False}, assistant)
        assistant.handlers['addNeuralNetworkTrainingLog'][0]('TRADEMANAGER', 'MODEL', {})
        assistant.handlers['removeNeuralNetworkDescription'][0]('TRADEMANAGER', 'OLD')
        with mock.patch.object(modelModule.sqlite3, 'connect', side_effect = SystemExit('worker stopped')):
            with self.assertRaises(SystemExit):
                worker._ModelWorker__processLoop()
        self.assertEqual(assistant.saveProgress[:4], [2, 2, 2, 1])
        self.assertEqual(worker._ModelWorker__taskQueue.unfinished_tasks, 0)

    def testBadTrainingCallbackDoesNotStopStatusOrFollowingCommands(self):
        ResearchJobs = loadCoreClass('src/research/core/training/research_jobs.py', 'ResearchJobs',
                                      queue = queue, time = time, traceback = traceback,
                                      termcolor = types.SimpleNamespace(colored = lambda text, color: text))
        jobs = ResearchJobs.__new__(ResearchJobs)
        jobs.ipcA = FakeIPC()
        jobs.lastError = None
        jobs._ResearchJobs__commands = queue.Queue()
        jobs._ResearchJobs__modelWorker = mock.Mock(lastError = None)
        jobs._ResearchJobs__processLoopContinue = True
        jobs._ResearchJobs__neuralNetwork_currentProcessCode = 'JOB'
        jobs._ResearchJobs__neuralNetwork_currentProcessInternalData = {}
        jobs._ResearchJobs__neuralNetwork_processes = {'JOB': {'neuralNetworkCode': 'MODEL', 'status': 'TRAINING'}}
        jobs._ResearchJobs__neuralNetworks = {'MODEL': {'status': 'TRAINING'}}
        jobs.path_project = _PROJECT / 'tests' / 'research'
        jobs._ResearchJobs__processNeuralNetworks = mock.Mock()
        statuses = []
        def badCallback():
            raise ValueError('malformed market response')
        def goodCommand():
            statuses.append(jobs._ResearchJobs__far_getResearchJobStatus('TEST', 1))
        def stopCommand():
            jobs._ResearchJobs__processLoopContinue = False
        for callback in (badCallback, goodCommand, stopCommand):
            jobs._ResearchJobs__commands.put((callback, {}))
        thread = threading.Thread(target = jobs._ResearchJobs__run, daemon = False)
        jobs._ResearchJobs__thread = thread
        with mock.patch('builtins.print') as printError:
            thread.start()
            try:
                thread.join(2.0)
            finally:
                jobs.terminate()
        self.assertFalse(thread.is_alive())
        self.assertEqual(jobs._ResearchJobs__commands.unfinished_tasks, 0)
        jobs._ResearchJobs__modelWorker.terminate.assert_called_once()
        self.assertEqual(len(statuses), 1)
        self.assertEqual(statuses[0]['lastError']['error'], 'malformed market response')
        self.assertEqual(statuses[0]['processes']['JOB']['status'], 'ERROR')
        self.assertEqual(statuses[0]['neuralNetworks']['MODEL']['status'], 'STANDBY')
        printError.assert_called_once()

    def testAllIntervalsFinishOrdinaryAnalysisBeforeNNAAndRetention(self):
        import math
        import torch
        from common.market_analysis.analysis_order import CombinedAnalysis
        from common.neural_networks.inference import createModel, createInferenceModel
        from common import constants
        with mock.patch.dict('sys.modules', {'constants': constants}):
            from common import auxiliaries
        targets = ('kline', 'depth', 'aggTrade', 'metric')
        now = 1080
        calls = []
        nna = importlib.import_module('data.common.market-analysis.neural_network_analysis.analysis')
        def model(scope, inputs, length):
            metadata = {'formatVersion': 2, 'analysisScope': scope, 'neuralNetworkType': 'MLP',
                        'nKlines': length, 'hiddenSize': 2, 'device': 'cpu', 'inputs': inputs}
            created = createModel(metadata)
            with torch.no_grad():
                for parameter in created.parameters():
                    parameter.zero_()
                created.output.bias.fill_(math.log(3.0))
            return createInferenceModel(dict(metadata, stateDict = created.state_dict()))
        models = {str(iID): model('interval', [{'source': 'analysis', 'target': 'SMA_0', 'field': 'value',
                                               'intervalID': iID, 'normalization': 'none'}], 3) for iID in (0, 1)}
        models['combined'] = model('combined', [{'source': 'combined', 'target': 'TREND_0', 'field': 'value',
                                                 'normalization': 'none'}], 1)
        combinedForward = models['combined'].forward
        def forward(inputData):
            calls.append(('combinedNNA', None))
            return combinedForward(inputData)
        models['combined'].forward = forward
        raw = {target: {ts: [ts] for ts in range(0, now+1, 60)} for target in targets}
        aggregated = {}
        timestamps = {'raw': {target: deque(raw[target]) for target in targets}}
        closed = {}
        closedTS = {}
        params = {}
        order = {}
        kwargs = {}
        for intervalID, step in ((0, 60), (1, 180)):
            aggregated[intervalID] = {target: {ts: [ts] for ts in range(0, now+1, step)} for target in targets}
            timestamps[intervalID] = {target: deque(aggregated[intervalID][target]) for target in targets}
            closed[intervalID] = {target: {} for target in targets}
            closedTS[intervalID] = {target: deque() for target in targets}
            params[intervalID] = {'SMA_0': {}, 'NNA_0': {'nnCode': str(intervalID), 'alpha': 0.5, 'beta': 2}}
            order[intervalID] = [('SMA', 'SMA_0'), ('NNA', 'NNA_0')]
            kwargs[intervalID] = {'intervalID': intervalID}
            for code in params[intervalID]:
                aggregated[intervalID][code] = {ts: ({'NNA': 0, 'analysisCount': 1} if code == 'NNA_0' else {'value': 1}) for ts in range(0, now, step)}
                timestamps[intervalID][code] = deque(aggregated[intervalID][code])
        def generate(analysisType, timestamp, analysisResults, intervalID, **extra):
            calls.append((analysisType, intervalID))
            if analysisType == 'NNA':
                self.assertEqual(extra['rawTimestamp'], now)
                self.assertIs(extra['dataRaw'], raw)
                self.assertIs(extra['dataAggregated'], aggregated)
                for targetInterval in (0, 1):
                    self.assertEqual(aggregated[targetInterval]['SMA_0'][now], {'value': 99})
                    self.assertIn(900, aggregated[targetInterval]['SMA_0'])
                return nna.generate(intervalID = intervalID, timestamp = timestamp,
                                    klines = aggregated[intervalID]['kline'], neuralNetworks = models,
                                    analysisResults = analysisResults, **extra)
            self.assertEqual(extra, {})
            analysisResults[timestamp] = {'value': 99}
            return (1, 1)
        def combined(timestamp, dataRaw, dataAggregated, dataCombined):
            calls.append(('combined', None))
            self.assertAlmostEqual(dataAggregated[0]['NNA_0'][now]['NNA'], 0.5, places = 5)
            return {'value': sum(dataAggregated[iID]['SMA_0'][now]['value'] for iID in (0, 1))}
        configuration = {'TREND_0': {'analysisType': 'TREND', 'minInterval': 0,
                          'dependencies': [{'source': 'analysis', 'target': 'SMA_0', 'intervalID': iID,
                                            'referenceLength': 3} for iID in (0, 1)] +
                                          [{'source': 'analysis', 'target': 'NNA_0', 'intervalID': 0, 'referenceLength': 1}]},
                         'NNA_0': {'analysisType': 'NNA', 'nnCode': 'combined', 'alpha': 0.5, 'beta': 2}}
        engine = CombinedAnalysis(configuration, params, models, {'TREND': {'FN_GENERATE': combined}})
        dependencies = types.SimpleNamespace(analysisGenerator = generate,
                                       linearizeAnalysis = lambda **values: {'CLOSED_0': False})
        Simulation = loadCoreClass('src/research/core/simulation/simulation.py', 'Simulation',
                                   analyzers = dependencies, auxiliaries = auxiliaries, KLINTERVAL = 0,
                                   getHistoryTimestamp = importlib.import_module('common.market_analysis.analysis_order').getHistoryTimestamp)
        instance = Simulation.__new__(Simulation)
        instance._Simulation__device = 'CPU'
        fields = {'analysisExport': False, 'positions_def': {'BTCUSDT': {'precisions': {}, 'currencyAnalysisConfigurationCode': 'CONFIG'}},
                  'positions': {'BTCUSDT': {'GR': (0, now)}},
                  'analyzers': {'CONFIG': {'analysisParams': params, 'analysisToProcess_sorted': order}},
                  'analysisKwargs': {'BTCUSDT': kwargs}, 'data_raw': {'BTCUSDT': raw},
                  'data_agg': {'BTCUSDT': aggregated}, 'data_timestamps': {'BTCUSDT': timestamps},
                  'lastClosedAggregations': {'BTCUSDT': closed}, 'lastClosedAggregations_timestamps': {'BTCUSDT': closedTS},
                  'aggregators': {target: lambda **values: None for target in targets},
                  'combinedEngines': {'BTCUSDT': engine}, 'combinedLinearized': {}}
        for name, value in fields.items():
            setattr(instance, '_Simulation__'+name, value)
        instance._Simulation__generateAnalysis(now)
        self.assertEqual(calls, [('SMA', 0), ('SMA', 1), ('NNA', 0), ('NNA', 1), ('combined', None), ('combinedNNA', None)])
        self.assertEqual(instance._Simulation__combinedLinearized['BTCUSDT']['combined_TREND_0_value'], 198)
        self.assertAlmostEqual(instance._Simulation__combinedLinearized['BTCUSDT']['combined_NNA_0_NNA'], 0.5, places = 5)
        for intervalID in (0, 1):
            self.assertIn(900, aggregated[intervalID]['SMA_0'])
            self.assertNotIn(0, aggregated[intervalID]['SMA_0'])
            self.assertIn(900, aggregated[intervalID]['kline'])
        self.assertIn(900, raw['kline'])

    def testLateCombinedResultDoesNotCollectRemovedExport(self):
        from common import auxiliaries
        from common.market_analysis.analysis_order import CombinedAnalysis, getHistoryTimestamp
        def delayed(timestamp, **values):
            return {} if timestamp == 0 else {'late': 7}
        engine = CombinedAnalysis({'TREND_0': {'analysisType': 'TREND', 'minInterval': 0,
                                   'dependencies': [{'source': 'raw', 'target': 'kline', 'referenceLength': 1}]}},
                                  {}, {}, {'TREND': {'FN_GENERATE': delayed}})
        dependencies = types.SimpleNamespace(linearizeAnalysis = lambda **values: {'BASE': 9}, analysisGenerator = mock.Mock())
        Simulation = loadCoreClass('src/research/core/simulation/simulation.py', 'Simulation',
                                   analyzers = dependencies, auxiliaries = auxiliaries, KLINTERVAL = 0,
                                   getHistoryTimestamp = getHistoryTimestamp)
        instance = Simulation.__new__(Simulation)
        instance._Simulation__device = 'CPU'
        export = {'indexIdentifier': None, 'linearizedAnalysisKeys': None, 'data': []}
        raw = {target: {0: [0], 60: [60]} for target in ('kline', 'depth', 'aggTrade', 'metric')}
        fields = {'analysisExport': True, 'positions_def': {'BTCUSDT': {'precisions': {}, 'currencyAnalysisConfigurationCode': 'CONFIG'}},
                  'positions': {'BTCUSDT': {'GR': (0, 60), 'AE': export}},
                  'analyzers': {'CONFIG': {'analysisParams': {}, 'analysisToProcess_sorted': {}}},
                  'analysisKwargs': {'BTCUSDT': {}}, 'data_raw': {'BTCUSDT': raw}, 'data_agg': {'BTCUSDT': {}},
                  'data_timestamps': {'BTCUSDT': {'raw': {target: deque(rows) for target, rows in raw.items()}}},
                  'lastClosedAggregations': {'BTCUSDT': {}}, 'lastClosedAggregations_timestamps': {'BTCUSDT': {}},
                  'aggregators': {}, 'combinedEngines': {'BTCUSDT': engine}, 'combinedLinearized': {}}
        for name, value in fields.items():
            setattr(instance, '_Simulation__'+name, value)
        instance._Simulation__generateAnalysis(0)
        self.assertIsNone(export['linearizedAnalysisKeys'])
        actual = instance._Simulation__generateAnalysis(60)
        self.assertEqual(actual['BTCUSDT'], {'BASE': 9, 'combined_TREND_0_late': 7})
        self.assertEqual(export, {'indexIdentifier': None, 'linearizedAnalysisKeys': None, 'data': []})
        dependencies.analysisGenerator.assert_not_called()

    def testActualStartConnectsSparseVersionTwoAndIndependentCombinedEngines(self):
        from copy import deepcopy
        from common import auxiliaries
        from common.market_analysis.analysis_order import CombinedAnalysis, validateAnalysisModel
        from common.neural_networks.inference import createModel
        from research.core.simulation.nna_inference import create_research_inference_model
        import torch
        metadata = {'formatVersion': 2, 'analysisScope': 'interval', 'neuralNetworkType': 'MLP',
                    'nKlines': 3, 'hiddenSize': 2, 'device': 'cuda',
                    'inputs': [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'none'}]}
        metadata['stateDict'] = createModel(metadata).state_dict()
        config = {0: {'NNA_Master': True, 'NNA_1_LineActive': True, 'NNA_1_NeuralNetworkCode': 'MODEL'},
                  1: {'NNA_Master': False},
                  'combined': {'TREND_0': {'analysisType': 'TREND', 'minInterval': 5,
                               'dependencies': [{'source': 'aggregated', 'target': 'kline', 'intervalID': 1, 'referenceLength': 2}]}}}
        original = deepcopy(config)
        def parameters(currencyAnalysisConfiguration):
            settings = currencyAnalysisConfiguration
            return ({'NNA_1': {'nnCode': 'MODEL', 'alpha': 0.5, 'beta': 2}} if settings['NNA_Master'] else {}, [])
        dependencies = types.SimpleNamespace(constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = parameters,
                       ANALYSIS_GENERATIONORDER = ('NNA',), COMBINED_ANALYSES = {'TREND': {'FN_GENERATE': lambda **values: {'value': 1}}})
        loader = mock.Mock(return_value = metadata)
        Simulation = loadCoreClass('src/research/core/simulation/simulation.py', 'Simulation',
                                   analyzers = dependencies, auxiliaries = auxiliaries, deque = deque, KLINTERVAL = 0,
                                   _FETCHCHUNKSIZE = 1440, loadInferenceData = loader,
                                   validateAnalysisModel = validateAnalysisModel,
                                   CombinedAnalysis = CombinedAnalysis,
                                   trade_control_tracker = types.SimpleNamespace(getInitializedTradeControlTracker = lambda: {}),
                                   termcolor = types.SimpleNamespace(colored = lambda text, color: text))
        instance = Simulation.__new__(Simulation)
        instance._Simulation__device = 'CPU'
        instance._Simulation__precision = 64
        instance.path_project = 'unused-project'
        instance.simulatorIndex = 0
        instance.ipcA = FakeIPC()
        definitions = {symbol: {'currencyAnalysisConfigurationCode': 'CONFIG', 'precisions': {},
                               'dataRanges': {'kline': [(0, 179)], 'depth': [], 'aggTrade': [], 'metric': []}}
                       for symbol in ('BTCUSDT', 'ETHUSDT')}
        fields = {'currencyAnalysisConfigurations': {'CONFIG': config}, 'positions_def': definitions,
                  'assets_def': {'USDT': {'initialWalletBalance': 1000}}, 'simulationRange': (0, 179),
                  'simulationCode': 'RUN', 'data_nextFetchPoint': None, 'status': 'QUEUED', 'completion': None}
        for name in ('data_raw', 'data_agg', 'data_timestamps', 'lastClosedAggregations',
                      'lastClosedAggregations_timestamps', 'neuralNetworks', 'data_fetchRIDs', 'data_fetchGroups'):
            fields[name] = {}
        for name, value in fields.items():
            setattr(instance, '_Simulation__'+name, value)
        with mock.patch('research.core.simulation.nna_inference.create_research_inference_model',
                        wraps=create_research_inference_model) as factory:
            instance.start()
        factory.assert_called_once_with(metadata, device='cpu', precision=32)
        model = instance._Simulation__neuralNetworks['MODEL']
        self.assertEqual(model.getDevice(), 'cpu')
        self.assertEqual(model.inference_dtype, torch.float32)
        self.assertTrue(all(value.device.type == 'cpu' and value.dtype == torch.float32
                            for value in model._InferenceModel__model.parameters()))
        self.assertEqual(instance.getStatus(), 'PROCESSING')
        loader.assert_called_once_with('unused-project', 'MODEL')
        self.assertEqual(config, original)
        self.assertEqual(instance._Simulation__currencyAnalysisConfigurations['CONFIG'], original)
        self.assertIn('NNA_1', instance._Simulation__analyzers['CONFIG']['analysisParams'][0])
        engines = instance._Simulation__combinedEngines
        self.assertEqual(set(engines), {'BTCUSDT', 'ETHUSDT'})
        self.assertIsNot(engines['BTCUSDT'], engines['ETHUSDT'])
        self.assertEqual(engines['BTCUSDT'].retention, {'raw': 3, 'base': {1: 2}, 'analysis': {}})
        requests = [call for call in instance.ipcA.calls if call['functionID'] == 'fetchMarketData']
        self.assertEqual([request['functionParams']['fetchRange'] for request in requests], [(0, 179), (0, 179)])

    def testSimulationStartReachesMarketFetchWithAndWithoutStoredModel(self):
        for useModel in (False, True, 'missing', 'invalid'):
            with self.subTest(useModel = useModel):
                network = mock.Mock()
                network.getDevice.return_value = 'cpu'
                networkFactory = mock.Mock(return_value = network)
                storedModel = {'neuralNetworkCode': 'MODEL', 'formatVersion': 1, 'revision': 'research-v1',
                               'neuralNetworkType': 'RNN', 'nKlines': 2, 'hiddenSize': 1,
                               'device': 'auto', 'stateDict': {}}
                loadModel = mock.Mock(return_value = None if useModel == 'missing' else storedModel)
                if useModel == 'invalid':
                    networkFactory.side_effect = ValueError('invalid model')
                analyzerDependencies = types.SimpleNamespace(
                    constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = lambda currencyAnalysisConfiguration: ({'BASE_0': {}, **({'NNA_1': {'nnCode': 'MODEL'}} if currencyAnalysisConfiguration['NNA_Master'] else {})}, []),
                    ANALYSIS_GENERATIONORDER = ('BASE', 'NNA'))
                auxiliaryDependencies = types.SimpleNamespace(
                    formatInvalidLinesReportToString = mock.Mock(),
                    getNextIntervalTickTimestamp = lambda intervalID, timestamp, nTicks: timestamp + nTicks * 60)
                Simulation = loadCoreClass('src/research/core/simulation/simulation.py', 'Simulation',
                                             analyzers = analyzerDependencies, auxiliaries = auxiliaryDependencies,
                                             deque = deque, KLINTERVAL = 0, _FETCHCHUNKSIZE = 1440,
                                             trade_control_tracker = types.SimpleNamespace(getInitializedTradeControlTracker = lambda: {}),
                                             loadInferenceData = loadModel,
                                             validateAnalysisModel = importlib.import_module('common.market_analysis.analysis_order').validateAnalysisModel,
                                             termcolor = types.SimpleNamespace(colored = lambda text, color: text))
                simulation = Simulation.__new__(Simulation)
                simulation._Simulation__device = 'CPU'
                simulation._Simulation__precision = 64
                simulation.path_project = 'unused-project'
                simulation.simulatorIndex = 0
                simulation.ipcA = FakeIPC()
                configuration = {'NNA_Master': useModel}
                if useModel:
                    configuration.update(NNA_0_LineActive = True, NNA_0_NeuralNetworkCode = 'MODEL')
                fields = {'currencyAnalysisConfigurations': {'CONFIG': {1: configuration}},
                          'positions_def': {'BTCUSDT': {'currencyAnalysisConfigurationCode': 'CONFIG', 'precisions': {},
                                                       'dataRanges': {'kline': [(100, 199)], 'depth': [], 'aggTrade': [], 'metric': []}}},
                          'assets_def': {'USDT': {'initialWalletBalance': 1000}},
                          'simulationRange': (100, 199), 'simulationCode': 'RUN',
                          'data_nextFetchPoint': None, 'status': 'QUEUED', 'completion': None}
                for name in ('data_raw', 'data_agg', 'data_timestamps', 'lastClosedAggregations',
                              'lastClosedAggregations_timestamps', 'neuralNetworks', 'data_fetchRIDs', 'data_fetchGroups'):
                    fields[name] = {}
                for name, value in fields.items():
                    setattr(simulation, '_Simulation__' + name, value)
                simulation._Simulation__raiseSimulationError = mock.Mock()
                with mock.patch('research.core.simulation.nna_inference.create_research_inference_model',
                                networkFactory):
                    simulation.start()
                if useModel in ('missing', 'invalid'):
                    simulation._Simulation__raiseSimulationError.assert_called_once_with(errorCause = 'NEURALNETWORKCONNECTIONLOADERROR')
                    self.assertFalse(any(call['functionID'] == 'fetchMarketData' for call in simulation.ipcA.calls))
                    continue
                marketRequests = [call for call in simulation.ipcA.calls if call['functionID'] == 'fetchMarketData']
                self.assertEqual(len(marketRequests), 1)
                self.assertEqual(marketRequests[0]['targetProcess'], 'DATAMANAGER')
                self.assertEqual(marketRequests[0]['functionParams'], {'symbol': 'BTCUSDT', 'target': 'kline', 'fetchRange': (100, 199)})
                self.assertEqual(simulation.getStatus(), 'PROCESSING')
                self.assertEqual(simulation._Simulation__nextAnalysisTarget, 100)
                if useModel:
                    loadModel.assert_called_once_with('unused-project', 'MODEL')
                    networkFactory.assert_called_once_with(storedModel, device='cpu', precision=32)
                    self.assertIs(simulation._Simulation__neuralNetworks['MODEL'], network)
                    self.assertEqual(simulation._Simulation__neuralNetworks['MODEL'].getDevice(), 'cpu')
                else:
                    loadModel.assert_not_called()
                    networkFactory.assert_not_called()
