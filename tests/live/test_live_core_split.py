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



    def testNNAProcessesDummyKlinesWithAllInferenceModelTypes(self):
        import math
        import torch
        from common.neural_networks.inference import createModel, createInferenceModel
        nna = importlib.import_module('data.common.market-analysis.neural_network_analysis.analysis')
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
        dependencies = SimpleNamespace(analysisGenerator = generate,
                                       linearizeAnalysis = lambda **values: {'CLOSED_0': False})
        with mock.patch.dict('sys.modules', {'constants': constants, 'auxiliaries': auxiliaries}):
            module = importlib.import_module('live.core.market_analysis.currency_analysis')
        from test_analyzer_worker import MarketSnapshotIPC
        instance = module.CurrencyAnalysis(MarketSnapshotIPC(), 'TEST', 'BTCUSDT', 'CONFIG', {},
                                           str(projectPath), generationID=1)
        self.addCleanup(instance.dispose)
        instance.ipcA = mock.Mock()
        fields = {'data_raw': raw, 'data_agg': aggregated, 'data_timestamps': timestamps,
                  'lastClosedAggregations': closed, 'lastClosedAggregations_timestamps': closedTS,
                  'analysisParams': params, 'analysisToProcess_sorted': order, 'analysisKwargs': kwargs,
                  'analysisQueue': deque([now]), 'currencyAnalysisCode': 'TEST', 'subscribers': {},
                  'memCtrl': {intervalID: {'analysisDisplayLength': 1} for intervalID in params},
                  'combinedEngine': engine, 'combinedLinearized': {}, 'engineClock': None}
        for name, value in fields.items():
            setattr(instance, '_CurrencyAnalysis__'+name, value)
        with mock.patch.object(module, 'analyzers', dependencies), mock.patch.object(instance, '_CurrencyAnalysis__replayRaw'):
            instance._CurrencyAnalysis__analyzeData()
        self.assertEqual(calls, [('SMA', 0), ('SMA', 1), ('NNA', 0), ('NNA', 1), ('combined', None), ('combinedNNA', None)])
        self.assertEqual(instance._CurrencyAnalysis__combinedLinearized['combined_TREND_0_value'], 198)
        self.assertAlmostEqual(instance._CurrencyAnalysis__combinedLinearized['combined_NNA_0_NNA'], 0.5, places = 5)
        for intervalID in (0, 1):
            self.assertIn(900, aggregated[intervalID]['SMA_0'])
            self.assertNotIn(0, aggregated[intervalID]['SMA_0'])
            self.assertIn(900, aggregated[intervalID]['kline'])
        self.assertIn(900, raw['kline'])

    def testCausalReplayUsesFourActualAggregatorsAndFlushDoesNotRepeatAccountEvents(self):
        from common import constants, auxiliaries
        from common.market_data import aggregators
        from common.market_analysis.analysis_order import CombinedAnalysis
        with mock.patch.dict('sys.modules', {'constants': constants, 'auxiliaries': auxiliaries}):
            module = importlib.import_module('live.core.market_analysis.currency_analysis')
        targets = ('kline', 'depth', 'aggTrade', 'metric')
        raw = {target: {} for target in targets}
        for timestamp in (0, 60, 120):
            price = 101.0 + timestamp*100/60
            raw['kline'][timestamp] = (timestamp, timestamp+59, price, price+1, price-1, price, 1, 10.0, 1000.0, 4.0, 400.0, True, constants.FORMATTEDDATATYPE_FETCHED)
            raw['depth'][timestamp] = (timestamp, timestamp+59)+(1.0,)*12+(timestamp != 120, constants.FORMATTEDDATATYPE_FETCHED)
            raw['aggTrade'][timestamp] = (timestamp, timestamp+59, 2.0, 1.0, 1, 1, 200.0, 100.0, True, constants.FORMATTEDDATATYPE_FETCHED)
            raw['metric'][timestamp] = (timestamp, timestamp+59, 100.0, 10000.0, 1.0, True, constants.FORMATTEDDATATYPE_FETCHED)
        observed = []
        def combined(timestamp, dataRaw, dataAggregated, dataCombined):
            row = dataAggregated[1]['kline'][0]
            depth = dataAggregated[1]['depth'][0]
            observed.append((timestamp, row[constants.KLINDEX_CLOSEPRICE], row[constants.KLINDEX_VOLBASE], depth[constants.DEPTHINDEX_BIDS5]))
            return {'close': observed[-1][1], 'volume': observed[-1][2], 'depth': observed[-1][3]}
        configuration = {'TREND_0': {'analysisType': 'TREND', 'minInterval': 5,
                          'dependencies': [{'source': 'aggregated', 'target': target, 'intervalID': 1, 'referenceLength': 1}
                                           for target in ('kline', 'depth')]}}
        engine = CombinedAnalysis(configuration, {0: {}, 1: {}}, {}, {'TREND': {'FN_GENERATE': combined}})
        from test_analyzer_worker import MarketSnapshotIPC
        instance = module.CurrencyAnalysis(MarketSnapshotIPC(), 'TEST', 'BTCUSDT', 'CONFIG', {},
                                           str(projectPath), generationID=1)
        self.addCleanup(instance.dispose)
        instance.ipcA = mock.Mock()
        data = {iID: {target: {} for target in targets} for iID in (0, 1)}
        closed = {iID: {target: {} for target in targets} for iID in data}
        timestampData = {iID: {target: deque() for target in targets} for iID in data}
        timestampData['raw'] = {target: deque(raw[target]) for target in targets}
        fields = {'data_raw': raw, 'data_agg': data, 'data_timestamps': timestampData,
                  'lastClosedAggregations': closed,
                  'lastClosedAggregations_timestamps': {iID: {target: deque() for target in targets} for iID in data},
                  'analysisParams': {0: {}, 1: {}}, 'analysisToProcess_sorted': {0: [], 1: []},
                  'analysisKwargs': {0: {}, 1: {}}, 'analysisQueue': deque(), 'lastQueuedRawTS': None,
                  'lastAggregated': {target: None for target in targets},
                  'aggregators': {target: getattr(aggregators, 'aggregator_'+target) for target in targets},
                  'currencyInfo': {'precisions': {'price': 2, 'quantity': 2, 'quote': 2}},
                  'currencyAnalysisCode': 'TEST', 'subscribers': {}, 'subscriberTargets': {},
                  'memCtrl': {iID: {'analysisDisplayLength': 2} for iID in data},
                  'combinedEngine': engine, 'combinedLinearized': {}, 'engineClock': None,
                  'causalAnalysis': True, 'causalProcessed': {target: None for target in targets},
                  'disposed': False, 'status': module.STATUS_ANALYZING}
        for name, value in fields.items():
            setattr(instance, '_CurrencyAnalysis__'+name, value)
        dependencies = SimpleNamespace(analysisGenerator = mock.Mock(), linearizeAnalysis = lambda **values: {'CLOSED_0': False})
        with mock.patch.object(module, 'analyzers', dependencies), mock.patch.object(module.time, 'time', return_value = 9000):
            for target in targets:
                instance._CurrencyAnalysis__aggregateData(target)
            self.assertEqual(list(instance._CurrencyAnalysis__analysisQueue), [0, 60, 120])
            self.assertTrue(all(not rows for interval in data.values() for rows in interval.values()))
            instance._CurrencyAnalysis__analyzeData()
            self.assertEqual([(row[1], row[2]) for row in observed], [(101.0, 10.0), (201.0, 20.0), (301.0, 30.0)])
            raw['depth'][120] = (120, 179)+(4.0,)*12+(False, constants.FORMATTEDDATATYPE_FETCHED)
            instance._CurrencyAnalysis__aggregateData('depth')
            instance._CurrencyAnalysis__subscribers[('receive', 1)] = 120
            instance.process(allowPrep = False)
            self.assertEqual(observed[-1], (120, 301.0, 30.0, 4.0))
            self.assertEqual(data[1]['kline'][0][constants.KLINDEX_VOLBASE], 30.0)
            self.assertEqual(instance._CurrencyAnalysis__engineClock, 9000)
            dependencies.analysisGenerator.assert_not_called()
            self.assertFalse(any(call.kwargs['functionID'] == 'onAnalysisGeneration' for call in instance.ipcA.sendFAR.call_args_list))
            self.assertEqual(instance.ipcA.sendFAR.call_args.kwargs['functionParams']['data_agg']['combined']['combined_TREND_0_depth'], 4.0)
            sent = instance.ipcA.sendFAR.call_count
            instance.process(allowPrep = False)
            self.assertEqual(instance.ipcA.sendFAR.call_count, sent)

    def testActualPreparationPreservesSparseNNAConfigurationAndCombinedBaseIntervals(self):
        from copy import deepcopy
        from common import constants, auxiliaries
        from common.neural_networks.inference import createModel, createInferenceModel
        with mock.patch.dict('sys.modules', {'constants': constants, 'auxiliaries': auxiliaries}):
            module = importlib.import_module('live.core.market_analysis.currency_analysis')
        for combinedEnabled in (False, True):
            with self.subTest(combinedEnabled = combinedEnabled):
                metadata = {'formatVersion': 2, 'analysisScope': 'interval', 'neuralNetworkType': 'MLP',
                            'nKlines': 4, 'hiddenSize': 2, 'device': 'cpu',
                            'inputs': [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'none'}]}
                metadata['stateDict'] = createModel(metadata).state_dict()
                model = createInferenceModel(metadata)
                config = {14: {'NNA_Master': True, 'NNA_1_LineActive': True, 'NNA_1_NeuralNetworkCode': 'MODEL',
                               'NI_MinCompleteAnalysis': 1, 'NI_NAnalysisToDisplay': 2}}
                if combinedEnabled:
                    config[1] = {'NNA_Master': False, 'NI_MinCompleteAnalysis': 1, 'NI_NAnalysisToDisplay': 2}
                    config['combined'] = {'TREND_0': {'analysisType': 'TREND', 'minInterval': 5,
                                          'dependencies': [{'source': 'aggregated', 'target': 'kline', 'intervalID': 1, 'referenceLength': 3}]}}
                original = deepcopy(config)
                def parameters(settings):
                    return ({'NNA_1': {'nnCode': 'MODEL', 'alpha': 0.5, 'beta': 2}} if settings['NNA_Master'] else {}, [])
                dependencies = SimpleNamespace(ANALYSES = {}, ANALYSIS_GENERATIONORDER = ('NNA',),
                                constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = parameters,
                                COMBINED_ANALYSES = {'TREND': {'FN_GENERATE': lambda **values: {'value': 1}}})
                assistant = mock.Mock()
                assistant.getPRD.return_value = {}
                with mock.patch.object(module, 'analyzers', dependencies), \
                     mock.patch.object(module, 'loadInferenceData', return_value = metadata) as loader, \
                     mock.patch.object(module, 'getInferenceModel', return_value = model):
                    instance = module.CurrencyAnalysis(assistant, 'TEST', 'BTCUSDT', 'CONFIG', config,
                                                       path_project = str(projectPath), generationID = 1)
                self.assertTrue(instance.isPreparationValid())
                loader.assert_called_once_with(str(projectPath), 'MODEL')
                self.assertEqual(config, original)
                self.assertEqual(instance._CurrencyAnalysis__currencyAnalysisConfiguration, original)
                self.assertIn('NNA_1', instance._CurrencyAnalysis__analysisParams[14])
                self.assertEqual(instance._CurrencyAnalysis__combinedEngine.retention['raw'], 4)
                self.assertEqual(instance._CurrencyAnalysis__memCtrl[14]['maxMarketDataReferenceLength'], 1)
                if combinedEnabled:
                    self.assertEqual(instance._CurrencyAnalysis__analysisParams[1], {})
                    self.assertEqual(instance._CurrencyAnalysis__memCtrl[1]['maxMarketDataReferenceLength'], 3)
        invalid = {'combined': {'TREND_0': {'analysisType': 'TREND', 'minInterval': 0,
                               'dependencies': [{'source': 'aggregated', 'target': 'kline', 'intervalID': 9, 'referenceLength': 1}]}}}
        with mock.patch.object(module, 'analyzers', dependencies), mock.patch('builtins.print'):
            failed = module.CurrencyAnalysis(assistant, 'INVALID', 'BTCUSDT', 'CONFIG', invalid,
                                             path_project = str(projectPath), generationID = 2)
        self.assertFalse(failed.isPreparationValid())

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
