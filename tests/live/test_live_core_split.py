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

from common import ipc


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
        with mock.patch.dict('sys.modules', {'ipc': ipc}):
            return importlib.import_module('live.core.managers.workers.trade_manager.account_storage')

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
        analysisPackage = importlib.import_module('common.market_analysis')
        networkPackage  = importlib.import_module('common.neural_networks')
        model = mock.Mock()
        model.getNKlines.return_value = 20
        networkModule = SimpleNamespace(neuralNetwork_MLP = mock.Mock(return_value = model))
        analysisModule = SimpleNamespace(ANALYSES = {}, ANALYSIS_GENERATIONORDER = ['NNA'],
                                         constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = lambda config: ({'NNA_0': {'nnCode': 'saved'}}, []))
        imports = {'ipc': ipc, 'constants': constants, 'auxiliaries': auxiliaries,
                   'common.market_analysis.analyzers': analysisModule,
                   'common.neural_networks.neural_networks': networkModule}
        with mock.patch.dict('sys.modules', imports), \
             mock.patch.object(analysisPackage, 'analyzers', analysisModule, create = True), \
             mock.patch.object(networkPackage, 'neural_networks', networkModule, create = True):
            module = importlib.import_module('live.core.managers.workers.currency_analysis.currency_analysis')

        saved = {'neuralNetworkCode': 'saved', 'nKlines': 20, 'hiddenLayers': [{'size': 2}],
                 'outputLayer': {'type': 'SIGMOID', 'params': {}}, 'connections': [('weight', '0', [0, 0], 0.25)]}
        config = {'1m': {'NNA_Master': True, 'NNA_0_LineActive': True,
                         'NNA_0_NeuralNetworkCode': 'saved', 'NI_MinCompleteAnalysis': 1, 'NI_NAnalysisToDisplay': 2}}
        assistant = mock.Mock()
        assistant.getPRD.return_value = {}
        with mock.patch.object(module, 'loadModelData', return_value = saved) as loader:
            analysis = module.CurrencyAnalysis(assistant, 'analysis', 'BTCUSDT', 'configuration', config,
                                               path_project = str(projectPath))
        loader.assert_called_once_with(str(projectPath), 'saved')
        model.importConnectionsData.assert_called_once_with(connections = saved['connections'])
        model.setEvaluationMode.assert_called_once_with()
        self.assertEqual(analysis._CurrencyAnalysis__memCtrl['1m']['maxMarketDataReferenceLength'], 20)
        self.assertEqual(analysis._CurrencyAnalysis__status, module.STATUS_WAITINGSTREAM)
        self.assertTrue(all(call.kwargs['targetProcess'] == 'TRADEMANAGER' for call in assistant.sendFAR.call_args_list))

        with mock.patch.object(module, 'loadModelData', return_value = None), mock.patch('builtins.print'):
            analysis = module.CurrencyAnalysis(assistant, 'missing', 'BTCUSDT', 'configuration', config,
                                               path_project = str(projectPath))
        self.assertEqual(analysis._CurrencyAnalysis__status, module.STATUS_ERROR)


if __name__ == '__main__':
    unittest.main()
