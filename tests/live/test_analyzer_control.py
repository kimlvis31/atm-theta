"""TradeManager Analyzer control without processes, network or files."""
import unittest
from unittest.mock import Mock, patch

from live.core.trading.analyzer_control import AnalyzerControl


class FakePool:
    def __init__(self, count, events):
        self.count = count
        self.events = events
        self.pending = None

    @property
    def names(self):
        return [f'ANALYZER{index}' for index in range(self.count)]

    @property
    def actualCount(self):
        return self.count

    def resize(self, count, callback):
        self.events.append(('pool', count))
        self.pending = (count, callback)

    def process(self):
        if self.pending is not None:
            self.count, callback = self.pending
            self.pending = None
            callback({'result': True, 'nAnalyzers': self.count})


class FakePlacements:
    def __init__(self, events):
        self.events = events
        self.callback = None
        self.names = []
        self.resumes = 0

    def resizeAnalyzers(self, names, callback):
        self.events.append(('placement', len(names)))
        self.names = names
        self.callback = callback

    def rebalanceAnalyzers(self, callback):
        self.events.append(('rebalance',))
        self.callback = callback

    def processAnalyzerMoves(self):
        pass

    def setAnalyzerLiveness(self, provider):
        self.liveness = provider

    def setLiveAnalyzerNames(self, names):
        self.liveNames = list(names)

    def complete(self, moved = (), success = True):
        callback, self.callback = self.callback, None
        callback({'result': success, 'moved': list(moved), 'message': ''})

    def getAnalyzerMoveStatus(self):
        return {'busy': self.callback is not None}

    def getStatus(self, code = None):
        return [{'code': 'CA0', 'symbol': 'BTCUSDT', 'status': 'ANALYZING', 'analyzer': 'ANALYZER0'}]

    def resumeAnalyzerMoves(self):
        self.resumes += 1


class AnalyzerControlTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.pool = FakePool(3, self.events)
        self.placements = FakePlacements(self.events)
        self.control = AnalyzerControl('in-memory', self.pool, self.placements)
        self.savePatch = patch('live.core.trading.analyzer_control.saveAnalyzerCount')
        self.save = self.savePatch.start()
        self.addCleanup(self.savePatch.stop)

    def testGrowthPreservesPlacementUntilChildrenReady(self):
        response = self.control.setCount(20)
        self.assertTrue(response['result'])
        self.assertEqual(self.events, [('pool', 20)])
        self.control.process()
        self.assertEqual(self.events, [('pool', 20), ('placement', 20)])
        self.placements.complete()
        self.assertEqual(self.control.status()['lastResult']['moved'], [])
        self.save.assert_called_once_with('in-memory', 20)

    def testShrinkMovesBeforeStoppingChildren(self):
        self.control.setCount(1)
        self.assertEqual(self.events, [('placement', 1)])
        self.placements.complete(['CA2'])
        self.assertEqual(self.events, [('placement', 1), ('pool', 1)])
        self.assertEqual(self.pool.actualCount, 3)
        self.control.process()
        self.assertEqual(self.control.status()['lastResult']['moved'], ['CA2'])
        self.assertEqual(self.pool.actualCount, 1)

    def testStrictCountAndOverlapRejectionAndExplicitResume(self):
        for count in (True, False, 0, 21, 1.5, '2', None):
            self.assertFalse(self.control.setCount(count)['result'])
        accepted = self.control.setCount(2)
        self.assertFalse(self.control.setCount(4)['result'])
        self.assertFalse(self.control.rebalance()['result'])
        resumed = self.control.setCount(2)
        self.assertEqual(resumed['operationID'], accepted['operationID'])
        self.assertEqual(self.placements.resumes, 1)

    def testPersistenceFailureCanRetrySameRuntimeCount(self):
        self.save.side_effect = OSError('read only')
        self.control.setCount(3)
        result = self.control.status()['lastResult']
        self.assertEqual(result['nAnalyzers'], 3)
        self.assertFalse(result['persisted'])
        self.assertFalse(result['result'])
        self.save.side_effect = None
        self.control.setCount(3)
        self.assertTrue(self.control.status()['lastResult']['persisted'])
        self.assertEqual(self.events, [])

    def testManualRebalanceDoesNotSaveCount(self):
        self.control.rebalance()
        self.placements.complete(['CA1'])
        self.assertFalse(self.control.status()['busy'])
        self.assertEqual(self.control.status()['lastResult']['moved'], ['CA1'])
        self.save.assert_not_called()

    def testPlacementFailureKeepsShrinkChildrenAlive(self):
        self.control.setCount(1)
        self.placements.complete(success = False)
        self.assertEqual(self.pool.actualCount, 3)
        self.assertEqual(self.events, [('placement', 1)])
        self.save.assert_not_called()

    def testGrowthPlacementFailureRollsBackNewWorkers(self):
        self.control.setCount(4)
        self.control.process()
        self.placements.complete(success = False)
        self.control.process()
        self.assertEqual(self.pool.actualCount, 3)
        self.assertFalse(self.control.status()['lastResult']['result'])
        self.save.assert_not_called()

    def testTradeManagerCommandsAuthorizeExactRoles(self):
        from live.core.trading.trade_manager import TradeManager
        manager = TradeManager.__new__(TradeManager)
        manager.ipcA = Mock()
        manager.ipcA.requesterMatches.side_effect = lambda requester, *args, **kwargs: requester == 'live-gui/GUI'
        manager._TradeManager__analyzerControl = self.control
        for requester in ('BINANCEAPI', 'research-gui/GUI', 'live-gui/MAIN'):
            self.assertFalse(manager._TradeManager__far_setAnalyzerCount(requester, nAnalyzers = 2)['result'])
        self.assertTrue(manager._TradeManager__far_getAnalyzerStatus('MAIN')['result'])
        self.assertTrue(manager._TradeManager__far_setAnalyzerCount('live-gui/GUI', nAnalyzers = 2)['result'])


    def testRealRuntimeLoaderRegistersControlHandlers(self):
        from common.runtime.loader import loadTradeManager
        managerClass = loadTradeManager('live-core')
        manager = managerClass.__new__(managerClass)
        manager.ipcA = Mock()
        manager.ipcA.requesterMatches.side_effect = lambda requester, *args, **kwargs: requester == 'live-gui/GUI'
        analysisConfigurations = Mock()
        analysisConfigurations.getCodes.return_value = ['SMA20']
        analysisConfigurations.getConfiguration.return_value = {0: {}, 3: {}}
        tradeConfigurations = Mock()
        tradeConfigurations.getCodes.return_value = ['SAFE']
        tradeConfigurations.getConfiguration.return_value = {'leverage': 2, 'isolated': True}
        manager._TradeManager__currencyAnalysisConfigurations = analysisConfigurations
        manager._TradeManager__tradeConfigurations = tradeConfigurations
        controller = Mock()
        controller.setCount.return_value = {'result': True, 'operationID': 7}
        controller.rebalance.return_value = {'result': True, 'operationID': 8}
        controller.status.return_value = {'nAnalyzers': 2, 'busy': True}
        manager._TradeManager__analyzerControl = controller
        manager._TradeManager__registerAnalyzerHandlers()
        handlers = {call.args[0]: call.args[1] for call in manager.ipcA.addFARHandler.call_args_list}
        self.assertEqual(set(handlers), {'setAnalyzerCount', 'rebalanceAnalyzers', 'getAnalyzerStatus', 'getLiveStatus',
                                         'getLiveConfigurations', 'getLiveDiagnosticStatus'})
        self.assertEqual(handlers['setAnalyzerCount']('live-gui/GUI', 100, nAnalyzers = 2)['operationID'], 7)
        self.assertEqual(handlers['rebalanceAnalyzers']('MAIN', 101)['operationID'], 8)
        self.assertEqual(handlers['getAnalyzerStatus']('MAIN', 102)['nAnalyzers'], 2)
        self.assertFalse(handlers['getAnalyzerStatus']('research-gui/GUI', 103)['result'])
        self.assertEqual(handlers['getLiveConfigurations']('MAIN', 104, kind = 'analysis'),
                         {'result': True, 'items': [{'code': 'SMA20', 'kind': 'analysis'}]})
        self.assertEqual(handlers['getLiveConfigurations']('MAIN', 105, kind = 'analysis', code = 'SMA20'),
                         {'result': True, 'items': [{'code': 'SMA20', 'kind': 'analysis',
                                                     'intervalIDs': [0, 3], 'nIntervals': 2}]})
        self.assertEqual(handlers['getLiveConfigurations']('MAIN', 106, kind = 'analysis', code = 'MISSING'),
                         {'result': True, 'items': []})
        for requester in ('live-core/MAIN', 'research-core/MAIN', 'live-gui/GUI', 'UNKNOWN'):
            self.assertFalse(handlers['getLiveConfigurations'](requester, 107, kind = 'analysis')['result'])
        controller.setCount.assert_called_once_with(2)
        controller.rebalance.assert_called_once_with()
        for call in manager.ipcA.addFARHandler.call_args_list:
            self.assertTrue(call.kwargs['immediateResponse'])

    def testAnalyzerStatusIncludesProcessAndOwnedAnalyses(self):
        self.pool.children = {'ANALYZER0': {'process': Mock(pid = 123)}}
        status = self.control.status()
        self.assertEqual(status['analyzers'], [
            {'name': 'ANALYZER0', 'pid': 123, 'analyses': ['CA0']},
            {'name': 'ANALYZER1', 'pid': None, 'analyses': []},
            {'name': 'ANALYZER2', 'pid': None, 'analyses': []}])

    def testLiveStatusUsesSafeProjectionAndRejectsRemoteMain(self):
        from live.core.trading.trade_manager import TradeManager
        from live.core.trading.accounts.accounts import Accounts
        from live.core.market_analysis.currency_analyses import CurrencyAnalyses
        analyses = CurrencyAnalyses.__new__(CurrencyAnalyses)
        from live.core.market_analysis.currency_analysis_record import CurrencyAnalysisRecord, CurrencyAnalysisStatus
        analyses._CurrencyAnalyses__allocator = Mock(analyzers = [{'processName': 'ANALYZER0'}])
        analyses._CurrencyAnalyses__currencyAnalyses = {
            'CA0': CurrencyAnalysisRecord('CA0', 'BTCUSDT', 'CFG', {}, CurrencyAnalysisStatus.ANALYZING,
                                          allocatedAnalyzer = 0, appliedAccounts = {'private': object()})}
        accounts = Accounts.__new__(Accounts)
        account = Mock()
        account.isVirtual.return_value = True
        account.getAccountDescription.return_value = {'status': 'ACTIVE', 'tradeStatus': False,
                                                       'hashedPassword': b'secret', 'assets': {'USDT': 100}, 'positions': {}}
        accounts._Accounts__accounts = {'PAPER': account}
        manager = TradeManager.__new__(TradeManager)
        manager._TradeManager__currencyAnalyses = analyses
        manager._TradeManager__accounts = accounts
        manager._TradeManager__currencies = {'BTCUSDT': {'info_server': {'status': 'TRADING', 'extra': 'private'},
                                                          'collecting': (True, False)}}
        read = manager._TradeManager__far_getLiveStatus
        self.assertEqual(read('MAIN', section = 'account')['items'],
                         [{'id': 'PAPER', 'virtual': True, 'status': 'ACTIVE', 'tradeStatus': False}])
        self.assertEqual(read('MAIN', section = 'analysis')['items'],
                         [{'code': 'CA0', 'symbol': 'BTCUSDT', 'status': 'ANALYZING', 'analyzer': 'ANALYZER0'}])
        self.assertEqual(read('MAIN', section = 'market')['items'], [{'symbol': 'BTCUSDT', 'status': 'TRADING'}])
        self.assertEqual(read('MAIN', section = 'collection')['items'],
                         [{'symbol': 'BTCUSDT', 'collectingStream': True, 'collectingHistorical': False}])
        self.assertEqual(read('MAIN', section = 'collection', code = 'BTCUSDT')['items'],
                         [{'symbol': 'BTCUSDT', 'collectingStream': True, 'collectingHistorical': False}])
        self.assertEqual(read('MAIN', section = 'collection', code = 'MISSING')['items'], [])
        self.assertEqual(read('MAIN', section = 'account', code = 'MISSING')['items'], [])
        for requester in ('live-core/MAIN', 'research-core/MAIN', 'GUI', 'UNKNOWN'):
            self.assertFalse(read(requester, section = 'account')['result'])
            self.assertFalse(read(requester, section = 'collection')['result'])
        self.assertFalse(read('MAIN', section = 'trade')['result'])
        self.assertFalse(read('MAIN', section = 'market', code = [])['result'])

    def testRestartAndMarketDbStatusAllowOnlyLocalMainAndExistingGui(self):
        from live.core.market_analysis.currency_analyses import CurrencyAnalyses
        from live.core.market_data.market import Worker
        analyses = CurrencyAnalyses.__new__(CurrencyAnalyses)
        assistant = Mock()
        assistant.requesterMatches.side_effect = lambda requester, *args, **kwargs: requester == 'live-gui/GUI'
        analyses._CurrencyAnalyses__ipcA = assistant
        analyses._CurrencyAnalyses__restartCurrencyAnalysis = Mock(return_value = {'result': True})
        market = Worker.__new__(Worker)
        market._Worker__ipcA = assistant
        market._Worker__taskPool = Mock()
        for requester in ('MAIN', 'live-gui/GUI'):
            self.assertTrue(analyses._CurrencyAnalyses__far_restartCurrencyAnalysis(requester, 1, 'CA0')['result'])
            market._Worker__far_readDBStatus(requester, 1)
        self.assertEqual(market._Worker__taskPool.submit.call_count, 2)
        for requester in ('live-core/MAIN', 'research-core/MAIN'):
            self.assertFalse(analyses._CurrencyAnalyses__far_restartCurrencyAnalysis(requester, 1, 'CA0')['result'])
            market._Worker__far_readDBStatus(requester, 1)
        self.assertEqual(market._Worker__taskPool.submit.call_count, 2)
        self.assertEqual(analyses._CurrencyAnalyses__restartCurrencyAnalysis.call_count, 2)

    def testPendingStatusSeparatesConfirmedAndStartingWorkers(self):
        self.control.setCount(4)
        self.control.process()
        status = self.control.status()
        self.assertTrue(status['busy'])
        self.assertEqual(status['nAnalyzers'], 3)
        self.assertEqual(status['nRunningAnalyzers'], 4)
        self.placements.complete()
        self.assertEqual(self.control.status()['nAnalyzers'], 4)


    def testLostIdleChildCannotSilentlySaveOrRebalanceStaleOwnership(self):
        self.pool.count = 2
        for count in (2, 3, 4):
            result = self.control.setCount(count)
            self.assertFalse(result['result'])
            self.assertIn('confirmed placement', result['message'])
        self.assertFalse(self.control.rebalance()['result'])
        self.assertEqual(self.control.status()['nAnalyzers'], 3)
        self.assertEqual(self.control.status()['nRunningAnalyzers'], 2)
        self.assertEqual(self.events, [])
        self.save.assert_not_called()

    def testFailedPoolChangePreservesConfirmedCount(self):
        self.control.setCount(1)
        self.placements.complete(['CA2'])
        self.pool.count = 2
        _, callback = self.pool.pending
        self.pool.pending = None
        callback({'result': False, 'message': 'child shutdown failed'})
        status = self.control.status()
        self.assertEqual(status['nAnalyzers'], 3)
        self.assertEqual(status['nRunningAnalyzers'], 2)
        self.assertEqual(status['lastResult']['nAnalyzers'], 3)
        self.assertFalse(status['lastResult']['result'])
        self.save.assert_not_called()

    def testExactSurvivorsCheckedBeforeSuccessAndSave(self):
        self.control.setCount(4)
        self.control.process()
        self.pool.count = 3
        self.placements.complete()
        self.assertFalse(self.control.status()['lastResult']['result'])
        self.assertFalse(self.control.status()['busy'])
        self.save.assert_not_called()

    def testEqualCountWithWrongSurvivingNamesCannotSucceed(self):
        self.control.rebalance()
        with patch.object(FakePool, 'names', new_callable = lambda: property(lambda pool: ['ANALYZER0', 'ANALYZER2', 'ANALYZER3'])):
            self.placements.complete()
        self.assertFalse(self.control.status()['lastResult']['result'])
        self.save.assert_not_called()
