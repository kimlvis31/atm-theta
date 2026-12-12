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


class MarketSnapshotIPC(FakeIPC):
    def __init__(self):
        super().__init__()
        self.currencies = {'BTCUSDT': {
            **{f'{target}s_availableRanges': [] for target in ('kline', 'depth', 'aggTrade', 'metric')},
            'precisions': {'price': 2, 'quantity': 3, 'quote': 2},
            'nested': {'labels': ['original']}}}

    def getPRD(self, processName, prdAddress):
        return self.currencies if prdAddress == 'CURRENCIES' else self.currencies[prdAddress[1]]


class CurrencyAnalysisSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.ipc = MarketSnapshotIPC()
        self.worker = analyzer.Analyzer('', self.ipc, 0)
        for code in ('CA1', 'CA2'):
            self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', code, 'BTCUSDT', 'CONFIG', {})
        self.first = self.worker._Analyzer__currencyAnalysis['CA1']
        self.second = self.worker._Analyzer__currencyAnalysis['CA2']
        self.metadata = self.ipc.currencies['BTCUSDT']

    def makeRow(self, target, nested = False, asTuple = True):
        indexes = currency_analysis.COMMONDATAINDEXES
        row = [1.0] * (indexes['closed'][target] + 2)
        row[indexes['openTime'][target]] = 60000
        row[indexes['closed'][target]] = False
        if nested:
            row[2] = {'values': [7]}
        return tuple(row) if asTuple else row

    def testSameSymbolSubscriptionAndMetadataSnapshots(self):
        for functionID in ('registerStreamSubscription', 'registerCurrecnyInfoSubscription'):
            self.assertEqual(sum(call['functionID'] == functionID for call in self.ipc.calls), 1)
        firstInfo = self.first._CurrencyAnalysis__currencyInfo
        secondInfo = self.second._CurrencyAnalysis__currencyInfo
        self.assertIsNot(firstInfo, secondInfo)
        self.assertIsNot(firstInfo['precisions'], secondInfo['precisions'])
        self.metadata['precisions']['price'] = 9
        self.assertEqual(firstInfo['precisions']['price'], 2)
        firstInfo['nested']['labels'].append('first')
        self.assertEqual(secondInfo['nested']['labels'], ['original'])
        self.worker._Analyzer__far_onCurrenciesUpdate('DATAMANAGER', [{'symbol': 'BTCUSDT', 'id': '_ONFIRSTSUBSCRIPTION'}])
        firstInfo = self.first._CurrencyAnalysis__currencyInfo
        secondInfo = self.second._CurrencyAnalysis__currencyInfo
        self.assertEqual(firstInfo['precisions']['price'], 9)
        self.metadata['nested']['labels'].append('source')
        firstInfo['nested']['labels'].append('first update')
        self.assertEqual(secondInfo['nested']['labels'], ['original'])

    def testPendingActivationRefreshesMetadataWithOwnedSnapshot(self):
        pending = currency_analysis.CurrencyAnalysis(self.ipc, 'CA3', 'BTCUSDT', 'CONFIG', {}, '', pending = True)
        self.metadata['precisions']['price'] = 11
        self.metadata['nested']['labels'].append('latest')
        pending.activate()
        info = pending._CurrencyAnalysis__currencyInfo
        self.assertEqual(info['precisions']['price'], 11)
        self.assertEqual(info['nested']['labels'], ['original', 'latest'])
        self.metadata['nested']['labels'].append('after activation')
        self.assertEqual(info['nested']['labels'], ['original', 'latest'])
        self.assertEqual(self.first._CurrencyAnalysis__currencyInfo['precisions']['price'], 2)

    def testAllStreamsOwnRowsIncludingNestedValuesAndRestart(self):
        handlers = {'kline': self.worker._Analyzer__far_onKlineStreamReceival,
                    'depth': self.worker._Analyzer__far_onDepthStreamReceival,
                    'aggTrade': self.worker._Analyzer__far_onAggTradeStreamReceival,
                    'metric': self.worker._Analyzer__far_onMetricStreamReceival}
        for target, handler in handlers.items():
            with self.subTest(target = target):
                row = self.makeRow(target, nested = True, asTuple = target != 'depth')
                handler('BINANCEAPI', 'BTCUSDT', row)
                firstRow = self.first._CurrencyAnalysis__data_raw[target][60000]
                secondRow = self.second._CurrencyAnalysis__data_raw[target][60000]
                self.assertEqual(type(firstRow), type(row))
                self.assertIsNot(firstRow, row)
                self.assertIsNot(firstRow, secondRow)
                row[2]['values'].append('source')
                firstRow[2]['values'].append('first')
                self.assertEqual(secondRow[2]['values'], [7])
        self.first.restart({})
        for target in handlers:
            self.assertEqual(self.first._CurrencyAnalysis__data_raw[target], {})
            self.assertIn(60000, self.second._CurrencyAnalysis__data_raw[target])
        self.assertIsNot(self.first._CurrencyAnalysis__data_agg, self.second._CurrencyAnalysis__data_agg)

    def testFetchResponsesOwnRowsForAllTargets(self):
        for requestID, target in enumerate(('kline', 'depth', 'aggTrade', 'metric'), 1):
            with self.subTest(target = target):
                row = self.makeRow(target, nested = True)
                response = {'result': 'SDF', 'data': [row], 'fetchRange': (60000, 119999)}
                for analysis in (self.first, self.second):
                    analysis._CurrencyAnalysis__fetchRequests[requestID] = {'target': target, 'complete': False}
                    analysis._CurrencyAnalysis__onFetchRequestResponse_FARR('DATAMANAGER', requestID, response)
                firstRow = self.first._CurrencyAnalysis__data_raw[target][60000]
                secondRow = self.second._CurrencyAnalysis__data_raw[target][60000]
                self.assertIs(type(firstRow), tuple)
                self.assertIsNot(firstRow, row)
                self.assertIsNot(firstRow, secondRow)
                firstRow[2]['values'].append('first')
                row[2]['values'].append('source')
                self.assertEqual(secondRow[2]['values'], [7])
        self.first.dispose()
        self.first._CurrencyAnalysis__data_raw['kline'].clear()
        self.assertIn(60000, self.second._CurrencyAnalysis__data_raw['kline'])

    def testFlatTupleRowsAreDistinctWithoutDeepcopy(self):
        row = self.makeRow('kline')
        with patch.object(currency_analysis, 'deepcopy', side_effect = AssertionError('flat row must use shallow copy')):
            firstRow = currency_analysis._snapshotMarketRow(row)
            secondRow = currency_analysis._snapshotMarketRow(row)
        self.assertEqual(firstRow, row)
        self.assertIs(type(firstRow), tuple)
        self.assertIsNot(firstRow, row)
        self.assertIsNot(firstRow, secondRow)
