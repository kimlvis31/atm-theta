"""Network-free Analyzer move lifecycle checks."""
import unittest
from collections import deque
from unittest.mock import patch

from live.core.market_analysis import analyzer, currency_analysis


class FakeIPC:
    def __init__(self):
        self.calls = []
        self.prd = analyzer._IPC_PRD_INVALIDADDRESS

    def addFARHandler(self, *args, **kwargs):
        pass

    def getPRD(self, *args, **kwargs):
        return self.prd

    def formatPRD(self, *args):
        self.prd = args[-1]

    def sendFAR(self, **kwargs):
        self.calls.append(kwargs)

    def sendPRDEDIT(self, **kwargs):
        pass


class FakeAnalysis:
    def __init__(self, **parameters):
        self.symbol = parameters['currencySymbol']
        self.disposed = False
        self.active = False

    def getCurrencySymbol(self):
        return self.symbol

    def isPreparationValid(self):
        return True

    def dispose(self):
        self.disposed = True

    def activate(self):
        self.active = True


class AnalyzerWorkerTests(unittest.TestCase):
    def setUp(self):
        self.ipc = FakeIPC()
        self.worker = analyzer.Analyzer('', self.ipc, 0)
        self.parameters = {'currencyAnalysisCode': 'CA1', 'currencySymbol': 'BTCUSDT',
                           'currencyAnalysisConfigurationCode': 'CONFIG',
                           'currencyAnalysisConfiguration': {}}

    @patch.object(analyzer.currency_analysis, 'CurrencyAnalysis', FakeAnalysis)
    def testPrepareCommitAndDuplicateCommit(self):
        result = self.worker._Analyzer__far_prepareAnalysisMoves('TRADEMANAGER', 1, 10, [self.parameters])
        self.assertTrue(result['result'])
        self.assertEqual([call['functionID'] for call in self.ipc.calls], ['onAnalysisMovesResponse'])
        self.assertEqual(self.worker._Analyzer__currencyAnalysis, {})
        self.worker._Analyzer__far_commitAnalysisMoves('TRADEMANAGER', 2, 10, [])
        ca = self.worker._Analyzer__currencyAnalysis['CA1']
        self.assertTrue(ca.active)
        self.worker._Analyzer__far_commitAnalysisMoves('TRADEMANAGER', 3, 10, ['CA1'])
        self.assertIs(self.worker._Analyzer__currencyAnalysis['CA1'], ca)
        self.assertFalse(ca.disposed)

    @patch.object(analyzer.currency_analysis, 'CurrencyAnalysis', FakeAnalysis)
    def testCancelAndNormalRemoval(self):
        self.worker._Analyzer__far_prepareAnalysisMoves('TRADEMANAGER', 1, 11, [self.parameters])
        pending = self.worker._Analyzer__pendingAnalysisMoves[11]['CA1']
        self.worker._Analyzer__far_cancelAnalysisMoves('TRADEMANAGER', 11)
        self.assertTrue(pending.disposed)
        self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', **self.parameters)
        ca = self.worker._Analyzer__currencyAnalysis['CA1']
        self.worker._Analyzer__currencyAnalysis_currentPrep = 'CA1'
        self.worker._Analyzer__currencyAnalysis_prepQueue.extend(['CA1', 'CA1'])
        self.worker._Analyzer__far_removeCurrencyAnalysis('TRADEMANAGER', 'CA1')
        self.assertTrue(ca.disposed)
        self.assertEqual(self.worker._Analyzer__currencyAnalysis_prepQueue, deque())
        self.worker._Analyzer__far_onCurrenciesUpdate('DATAMANAGER', [{'symbol': 'BTCUSDT'}])
        self.assertEqual([call['functionID'] for call in self.ipc.calls].count('unregisterStreamSubscription'), 1)
        self.worker._Analyzer__far_removeCurrencyAnalysis('TRADEMANAGER', 'CA1')

    def testDisposedFetchCallbackDoesNotReadPayload(self):
        ca = currency_analysis.CurrencyAnalysis.__new__(currency_analysis.CurrencyAnalysis)
        ca._CurrencyAnalysis__disposed = True
        ca._CurrencyAnalysis__fetchRequests = {1: {}}
        ca._CurrencyAnalysis__analysisQueue = deque([1])
        ca._CurrencyAnalysis__subscribers = {('receiver', 1): None}
        ca.dispose()
        ca._CurrencyAnalysis__onFetchRequestResponse_FARR('DATAMANAGER', 1, None)
        self.assertEqual(ca._CurrencyAnalysis__fetchRequests, {})
        self.assertEqual(ca._CurrencyAnalysis__subscribers, {})

    def testExistingCurrencyPRDIsPreserved(self):
        ipc = FakeIPC()
        ipc.prd = {'BTCUSDT': {}}
        analyzer.Analyzer('', ipc, 0)
        self.assertEqual(ipc.prd, {'BTCUSDT': {}})
