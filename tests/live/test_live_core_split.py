import ast
import importlib
import json
import queue
import sqlite3
import threading
import unittest
import uuid
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

projectPath = Path(__file__).resolve().parents[2]


class StorageIPC:
    def __init__(self):
        self.handlers  = {}
        self.responses = queue.Queue()

    def addFARHandler(self, functionID, handler, **kwargs):
        self.handlers[functionID] = handler

    def sendFARR(self, **response):
        self.responses.put(response)

    def requesterMatches(self, requester, processName, **kwargs):
        return requester in (processName, f'live-gui/{processName}')


class LiveCoreSplitTests(unittest.TestCase):
    def storageModule(self):
        return importlib.import_module('live.core.trading.accounts.account_storage')

    def makeStorage(self, module, assistant):
        with mock.patch.object(module.os, 'makedirs'), mock.patch.object(module.os.path, 'isfile', return_value = False):
            return module.AccountStorage(path_project = str(projectPath),
                                         tmConfig     = {'print_Error': False, 'print_Warning': False, 'print_Update': False},
                                         ipcA         = assistant)

    def testOnlyLiveManagersAreStarted(self):
        source = (projectPath / 'src/live/core/main.py').read_text(encoding = 'utf-8')
        tree   = ast.parse(source)
        processes = next(ast.literal_eval(node.value) for node in tree.body
                         if isinstance(node, ast.Assign)
                         and any(isinstance(target, ast.Name) and target.id == '_PROCESSES_SUBS' for target in node.targets))
        self.assertEqual(processes, ['DATAMANAGER', 'BINANCEAPI', 'TRADEMANAGER'])
        self.assertNotIn('SIMULATOR', source)
        self.assertNotIn('NEURALNETWORKMANAGER', source)
        self.assertNotIn('gui_manager', source)

    def testAccountStorageRetainsAccountsAndFlushesAllPendingData(self):
        module       = self.storageModule()
        assistant    = StorageIPC()
        storage      = self.makeStorage(module, assistant)
        connect      = sqlite3.connect
        memoryURI    = f'file:live_accounts_{uuid.uuid4().hex}?mode=memory&cache=shared'
        mainThreadID = threading.get_ident()
        sqlThreads   = []
        sqlPaths     = []

        def openMemoryDatabase(path):
            sqlThreads.append(threading.get_ident())
            sqlPaths.append(path)
            return connect(memoryURI, uri = True)

        position = {'contractType': 'PERPETUAL', 'quoteAsset': 'USDT', 'precisions': {'quantity': 3},
                    'tradeStatus': False, 'reduceOnly': True, 'stopTradeOnFSL': True,
                    'stopTradeOnUnknownTrade': True, 'currencyAnalysisCode': 'analysis',
                    'tradeConfigurationCode': 'strategy', 'tradeControlTracker': {'entries': [1]},
                    'isolatedWalletBalance': 20.0, 'quantity': 0.1, 'entryPrice': 100.0,
                    'leverage': 2, 'isolated': True, 'assumedRatio': 0.25,
                    'maxAllocatedBalance': 50.0, 'abruptClearingRecords': deque([[1, 'FSL']])}
        description = {'accountType': 'VIRTUAL', 'buid': None, 'hashedPassword': b'synthetic-password-hash',
                       'assets': {'USDT': {'crossWalletBalance': 100.0, 'allocationRatio': 0.5}},
                       'positions': {'BTCUSDT': position}}

        with connect(memoryURI, uri = True) as reader, mock.patch.object(module.sqlite3, 'connect', side_effect = openMemoryDatabase):
            self.addCleanup(reader.close)
            storage.start()
            try:
                for localID, accountType in (('virtual', 'VIRTUAL'), ('actual', 'ACTUAL')):
                    accountDescription = dict(description, accountType = accountType,
                                              buid = None if accountType == 'VIRTUAL' else 123456)
                    storage.queueWrite('addAccountDescription', {'localID': localID, 'accountDescription': accountDescription})
                assistant.handlers['loadAccountDescriptions'](requester = 'TRADEMANAGER', requestID = 1)
                loaded = assistant.responses.get(timeout = 5)['functionResult']
                self.assertEqual(set(loaded), {'virtual', 'actual'})
                self.assertEqual(loaded['actual']['buid'], 123456)
                self.assertEqual(loaded['virtual']['hashedPassword'], description['hashedPassword'])
                self.assertEqual(loaded['virtual']['positions']['BTCUSDT'], position)

                storage.queueWrite('editAccountData', {'updates': [(('virtual', 'assets', 'USDT', 'allocationRatio'), 0.75)]})
                storage.queueWrite('addAccountTradeLog', {'localID': 'virtual', 'tradeLog': {'type': 'synthetic', 'quantity': 0.1}})
                storage.queueWrite('updateAccountPeriodicReport', {'localID': 'virtual', 'timestamp': 100,
                                                                  'periodicReport': {'equity': 101.0}})
            finally:
                storage.terminate()
            self.assertEqual(reader.execute('SELECT allocationRatio FROM aat_virtual').fetchone()[0], 0.75)
            self.assertEqual(json.loads(reader.execute('SELECT tradeLog FROM atlt_virtual').fetchone()[0])['type'], 'synthetic')
            self.assertEqual(json.loads(reader.execute('SELECT periodicReport FROM aprt_virtual').fetchone()[0]), {'equity': 101.0})
            self.assertEqual(reader.execute('PRAGMA table_info(accountDescriptions)').fetchall()[-1][1], 'hashedPassword')
        self.assertTrue(sqlThreads)
        self.assertTrue(all(threadID != mainThreadID for threadID in sqlThreads))
        self.assertEqual(Path(sqlPaths[0]), projectPath / 'sys/data/live/core/tm/atmTheta_accounts.db')

    def testExistingLegacyAccountDatabaseIsUsedWithoutMigration(self):
        module    = self.storageModule()
        assistant = StorageIPC()
        canonical = projectPath / 'sys/data/live/core/tm/atmTheta_accounts.db'
        legacy    = projectPath / 'sys/data/db/atmTheta_accounts.db'
        with mock.patch.object(module.os, 'makedirs'), mock.patch.object(module.os.path, 'isfile', side_effect = lambda path: Path(path) == legacy):
            storage = module.AccountStorage(str(projectPath), {}, assistant)
        self.assertEqual(Path(storage._AccountStorage__path_dbFolder) / 'atmTheta_accounts.db', legacy)
        with mock.patch.object(module.os, 'makedirs'), mock.patch.object(module.os.path, 'isfile', return_value = True):
            storage = module.AccountStorage(str(projectPath), {}, assistant)
        self.assertEqual(Path(storage._AccountStorage__path_dbFolder) / 'atmTheta_accounts.db', canonical)

    def testAccountStorageInitializationFailureIsReported(self):
        module  = self.storageModule()
        storage = self.makeStorage(module, StorageIPC())
        with mock.patch.object(module.sqlite3, 'connect', side_effect = sqlite3.OperationalError('storage unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'Unable to initialize account storage: storage unavailable'):
                storage.start()
        self.assertFalse(storage._AccountStorage__wThread.is_alive())

    def testInferenceUsesSavedConnectionsWithoutANeuralNetworkProcess(self):
        from common import constants
        with mock.patch.dict('sys.modules', {'constants': constants}):
            from common import auxiliaries
        model = mock.Mock()
        model.getNKlines.return_value = 20
        networkFactory = mock.Mock(return_value = model)
        analysisModule = SimpleNamespace(ANALYSES = {}, ANALYSIS_GENERATIONORDER = ['NNA'],
                                         constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = lambda config: ({'NNA_0': {'nnCode': 'saved'}}, []))
        with mock.patch.dict('sys.modules', {'constants': constants, 'auxiliaries': auxiliaries}):
            module = importlib.import_module('live.core.market_analysis.currency_analysis')

        saved = {'neuralNetworkCode': 'saved', 'formatVersion': 1, 'revision': 'live-v1', 'neuralNetworkType': 'RNN',
                 'nKlines': 20, 'hiddenSize': 2, 'device': 'auto', 'stateDict': {}}
        config = {'1m': {'NNA_Master': True, 'NNA_0_LineActive': True,
                         'NNA_0_NeuralNetworkCode': 'saved', 'NI_MinCompleteAnalysis': 1, 'NI_NAnalysisToDisplay': 2}}
        assistant = mock.Mock()
        assistant.getPRD.return_value = {}
        with mock.patch.object(module, 'analyzers', analysisModule), \
             mock.patch.object(module, 'getInferenceModel', networkFactory), \
             mock.patch.object(module, 'loadInferenceData', return_value = saved) as loader:
            analysis = module.CurrencyAnalysis(assistant, 'analysis', 'BTCUSDT', 'configuration', config,
                                               path_project = str(projectPath), generationID = 1)
        loader.assert_called_once_with(str(projectPath), 'saved')
        networkFactory.assert_called_once_with(str(projectPath), 'saved', saved)
        self.assertEqual(analysis._CurrencyAnalysis__memCtrl['1m']['maxMarketDataReferenceLength'], 20)
        self.assertEqual(analysis._CurrencyAnalysis__status, module.STATUS_WAITINGSTREAM)
        self.assertTrue(all(call.kwargs['targetProcess'] == 'TRADEMANAGER' for call in assistant.sendFAR.call_args_list))

        with mock.patch.object(module, 'analyzers', analysisModule), \
             mock.patch.object(module, 'getInferenceModel', networkFactory), \
             mock.patch.object(module, 'loadInferenceData', return_value = None), mock.patch('builtins.print'):
            analysis = module.CurrencyAnalysis(assistant, 'missing', 'BTCUSDT', 'configuration', config,
                                               path_project = str(projectPath), generationID = 2)
        self.assertEqual(analysis._CurrencyAnalysis__status, module.STATUS_ERROR)
        for dependency in ('loadInferenceData', 'getInferenceModel'):
            with self.subTest(dependency = dependency), \
                 mock.patch.object(module, 'analyzers', analysisModule), \
                 mock.patch.object(module, 'loadInferenceData', return_value = saved), \
                 mock.patch.object(module, dependency, side_effect = ValueError('invalid model')), \
                 mock.patch('builtins.print'):
                analysis = module.CurrencyAnalysis(assistant, 'invalid', 'BTCUSDT', 'configuration', config,
                                                   path_project = str(projectPath), generationID = 3)
            self.assertEqual(analysis._CurrencyAnalysis__status, module.STATUS_ERROR)

        for scope in ('interval', 'combined'):
            with self.subTest(scope = scope), \
                 mock.patch.object(module, 'analyzers', analysisModule), \
                 mock.patch.object(module, 'loadInferenceData', return_value = dict(saved, formatVersion = 2, analysisScope = scope)), \
                 mock.patch.object(module, 'getInferenceModel') as factory, \
                 mock.patch('builtins.print') as printError:
                analysis = module.CurrencyAnalysis(assistant, 'version-two', 'BTCUSDT', 'configuration', config,
                                                   path_project = str(projectPath), generationID = 4)
            self.assertEqual(analysis._CurrencyAnalysis__status, module.STATUS_ERROR)
            factory.assert_not_called()
            self.assertIn(scope, str(printError.call_args))
            self.assertIn('time alignment', str(printError.call_args))


    def testNNAProcessesDummyKlinesWithAllInferenceModelTypes(self):
        import math
        import torch
        from common.neural_networks.inference import createModel, createInferenceModel
        nna = importlib.import_module('data.common.market-analysis.neural_network_analysis')
        constants = nna.constants
        self.assertEqual(nna.get_maximum_market_data_reference_length({'NNA_Master': True}), 2)
        self.assertEqual(nna.get_maximum_market_data_reference_length({'NNA_Master': False}), 0)
        klines = {}
        for index in range(4):
            timestamp = index * 60
            klines[timestamp] = [timestamp, timestamp + 59, 100.0 + index, 102.0 + index,
                                 99.0 + index, 101.0 + index, 10, 20.0 + index, 2000.0,
                                 8.0 + index, 800.0, True, constants.FORMATTEDDATATYPE_DUMMY]
        devices = ('cpu', 'cuda:0') if torch.cuda.is_available() else ('cpu',)
        for networkType, device in ((kind, target) for kind in ('MLP', 'CNN', 'RNN') for target in devices):
            with self.subTest(networkType = networkType, device = device):
                metadata = {'formatVersion': 1, 'neuralNetworkType': networkType,
                            'nKlines': 3, 'hiddenSize': 4, 'device': device}
                model = createModel(metadata)
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.zero_()
                    model.output.bias.fill_(math.log(3.0))
                inference = createInferenceModel(dict(metadata, stateDict = model.state_dict()))
                results = {}
                for timestamp in klines:
                    references = nna.generate(intervalID = constants.KLINE_INTERVAL_ID_1m,
                                                       timestamp = timestamp, klines = klines,
                                                       neuralNetworks = {'saved': inference}, nnCode = 'saved',
                                                       alpha = 0.5, beta = 2, analysisResults = results)
                    self.assertEqual(references, (3, 3))
                self.assertIsNone(results[0]['NNA'])
                self.assertIsNone(results[60]['NNA'])
                for timestamp in (120, 180):
                    self.assertEqual(results[timestamp]['analysisCount'], timestamp // 60)
                    self.assertAlmostEqual(results[timestamp]['NNA'], 0.5, places = 5)
                    self.assertEqual(nna.linearize(constants.KLINE_INTERVAL_ID_1m, 'NNA_0', results[timestamp]),
                                     {f'{constants.KLINE_INTERVAL_ID_1m}_NNA_0_NNA': results[timestamp]['NNA']})
                self.assertEqual(inference.getDevice(), device)

    def testAllIntervalsFinishOrdinaryAnalysisBeforeNNAAndRetention(self):
        from common import constants
        with mock.patch.dict('sys.modules', {'constants': constants}):
            from common import auxiliaries
        targets = ('kline', 'depth', 'aggTrade', 'metric')
        now = 1080
        calls = []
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
            params[intervalID] = {'SMA_0': {}, 'NNA_0': {}}
            order[intervalID] = [('SMA', 'SMA_0'), ('NNA', 'NNA_0')]
            kwargs[intervalID] = {'intervalID': intervalID}
            for code in params[intervalID]:
                aggregated[intervalID][code] = {ts: {'value': 1} for ts in range(0, now, step)}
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
            else:
                self.assertEqual(extra, {})
            analysisResults[timestamp] = {'value': 99}
            return (3, 3) if analysisType == 'SMA' else (1, 1)
        dependencies = SimpleNamespace(analysisGenerator = generate,
                                       linearizeAnalysis = lambda **values: {'CLOSED_0': False})
        with mock.patch.dict('sys.modules', {'constants': constants, 'auxiliaries': auxiliaries}):
            module = importlib.import_module('live.core.market_analysis.currency_analysis')
        instance = module.CurrencyAnalysis.__new__(module.CurrencyAnalysis)
        instance.ipcA = mock.Mock()
        fields = {'data_raw': raw, 'data_agg': aggregated, 'data_timestamps': timestamps,
                  'lastClosedAggregations': closed, 'lastClosedAggregations_timestamps': closedTS,
                  'analysisParams': params, 'analysisToProcess_sorted': order, 'analysisKwargs': kwargs,
                  'analysisQueue': deque([now]), 'currencyAnalysisCode': 'TEST', 'subscribers': {},
                  'memCtrl': {intervalID: {'analysisDisplayLength': 1} for intervalID in params}}
        for name, value in fields.items():
            setattr(instance, '_CurrencyAnalysis__'+name, value)
        with mock.patch.object(module, 'analyzers', dependencies):
            instance._CurrencyAnalysis__analyzeData()
        self.assertEqual(calls, [('SMA', 0), ('SMA', 1), ('NNA', 0), ('NNA', 1)])
        for intervalID in (0, 1):
            self.assertIn(900, aggregated[intervalID]['SMA_0'])
            self.assertNotIn(0, aggregated[intervalID]['SMA_0'])
            self.assertIn(900, aggregated[intervalID]['kline'])
        self.assertIn(900, raw['kline'])

    def testAnalysisIntegrationRejectsVersionTwoUntilAlignmentIsDefined(self):
        from common.market_analysis.analysis_order import validateAnalysisModel
        validateAnalysisModel({'formatVersion': 1})
        for scope in ('interval', 'combined'):
            with self.subTest(scope = scope), self.assertRaisesRegex(ValueError, scope + r'.*time alignment'):
                validateAnalysisModel({'formatVersion': 2, 'analysisScope': scope})

    def testInferenceRegistrySharesOnlyMatchingRevisionAndDevice(self):
        from common.neural_networks import model_registry
        saved = {'neuralNetworkCode': 'saved', 'formatVersion': 1, 'revision': 'revision-a',
                 'neuralNetworkType': 'RNN', 'device': 'cpu', 'nKlines': 20, 'hiddenSize': 2}
        with mock.patch.object(model_registry, 'createInferenceModel', side_effect = lambda data: mock.Mock()) as factory:
            first = model_registry.getInferenceModel('registry-test-project', 'saved', saved)
            self.assertIs(first, model_registry.getInferenceModel('registry-test-project', 'saved', dict(saved)))
            for changes in ({'revision': 'revision-b'}, {'device': 'cuda:0'}, {'neuralNetworkCode': 'other'}):
                self.assertIsNot(first, model_registry.getInferenceModel('registry-test-project', 'saved', dict(saved, **changes)))
            self.assertEqual(factory.call_count, 4)
        with mock.patch.object(model_registry, 'createInferenceModel', side_effect = ValueError('invalid model')):
            with self.assertRaisesRegex(ValueError, 'invalid model'):
                model_registry.getInferenceModel('registry-test-project', 'saved', dict(saved, revision = 'broken'))


if __name__ == '__main__':
    unittest.main()
