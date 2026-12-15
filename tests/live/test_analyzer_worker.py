"""Network-free Analyzer move lifecycle checks."""
import unittest
import threading
from collections import deque
from unittest.mock import patch

from live.core.market_analysis import analyzer, currency_analysis
from common.comm import ipc
from common.comm.core_messaging import CoreIPC


class FakeIPC:
    def __init__(self):
        self.calls = []
        self.prd = analyzer._IPC_PRD_INVALIDADDRESS
        self.cancelled = []
        self.nextRequestID = 0

    def addFARHandler(self, *args, **kwargs):
        pass

    def getPRD(self, *args, **kwargs):
        return self.prd

    def formatPRD(self, *args):
        self.prd = args[-1]

    def sendFAR(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get('farrHandler') is not None:
            self.nextRequestID += 1
            return self.nextRequestID

    def cancelFAR(self, requestID):
        self.cancelled.append(requestID)

    def requesterMatches(self, requester, process, allowedPrograms):
        return requester in (process, 'live-gui/' + process)

    def sendPRDEDIT(self, **kwargs):
        pass


class FakeAnalysis:
    def __init__(self, **parameters):
        self.symbol = parameters['currencySymbol']
        self.generationID = parameters['generationID']
        self.configurationCode = parameters['currencyAnalysisConfigurationCode']
        self.disposed = False
        self.active = False

    def getCurrencySymbol(self):
        return self.symbol

    def getGenerationID(self):
        return self.generationID

    def isDisposed(self):
        return self.disposed

    def getConfigurationCode(self):
        return self.configurationCode

    def isPreparationValid(self):
        return True

    def dispose(self):
        self.disposed = True

    def activate(self, **kwargs):
        self.active = True


class AnalyzerWorkerTests(unittest.TestCase):
    def setUp(self):
        self.ipc = FakeIPC()
        self.worker = analyzer.Analyzer('', self.ipc, 0)
        self.parameters = {'currencyAnalysisCode': 'CA1', 'currencySymbol': 'BTCUSDT',
                           'currencyAnalysisConfigurationCode': 'CONFIG',
                           'currencyAnalysisConfiguration': {}, 'generationID': 1}

    @patch.object(analyzer.currency_analysis, 'CurrencyAnalysis', FakeAnalysis)
    def testPrepareCommitAndDuplicateCommit(self):
        result = self.worker._Analyzer__far_prepareAnalysisMoves('TRADEMANAGER', 1, 10, [self.parameters])
        self.assertTrue(result['result'])
        self.assertEqual([call['functionID'] for call in self.ipc.calls], ['onAnalysisMovesResponse'])
        self.assertEqual(self.worker._Analyzer__currencyAnalysis, {})
        self.worker._Analyzer__far_commitAnalysisMoves('TRADEMANAGER', 2, 10, [])
        ca = self.worker._Analyzer__currencyAnalysis['CA1']
        self.assertTrue(ca.active)
        self.assertFalse(self.worker._Analyzer__far_commitAnalysisMoves('TRADEMANAGER', 3, 10, ['CA1'])['result'])
        self.assertTrue(self.worker._Analyzer__far_commitAnalysisMoves('TRADEMANAGER', 4, 10, [])['result'])
        self.assertIs(self.worker._Analyzer__currencyAnalysis['CA1'], ca)
        self.assertFalse(ca.disposed)

    @patch.object(analyzer.currency_analysis, 'CurrencyAnalysis', FakeAnalysis)
    def testActivationRequiresExactPreparedCodes(self):
        self.worker._Analyzer__far_prepareAnalysisMoves('TRADEMANAGER', 1, 12, [self.parameters])
        result = self.worker._Analyzer__far_activateAnalysisMoves('TRADEMANAGER', 2, 12, [])
        self.assertFalse(result['result'])
        self.assertEqual(self.worker._Analyzer__currencyAnalysis, {})
        self.assertFalse(self.worker._Analyzer__far_commitAnalysisMoves('TRADEMANAGER', 3, 999, [])['result'])

    @patch.object(analyzer.currency_analysis, 'CurrencyAnalysis', FakeAnalysis)
    def testPartialActivationRollsBackAndPreservesSources(self):
        source = dict(self.parameters, currencyAnalysisCode = 'SOURCE')
        self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', **source)
        second = dict(self.parameters, currencyAnalysisCode = 'CA2')
        self.worker._Analyzer__far_prepareAnalysisMoves('TRADEMANAGER', 1, 13, [self.parameters, second])
        pending = dict(self.worker._Analyzer__pendingAnalysisMoves[13])
        with patch.object(pending['CA2'], 'activate', side_effect = RuntimeError('activation failed')):
            result = self.worker._Analyzer__far_activateAnalysisMoves('TRADEMANAGER', 2, 13, ['CA1', 'CA2'])
        self.assertFalse(result['result'])
        self.assertEqual(set(self.worker._Analyzer__currencyAnalysis), {'SOURCE'})
        self.assertTrue(all(ca.disposed for ca in pending.values()))
        self.assertEqual(self.worker._Analyzer__marketDataSubscription, {'BTCUSDT': {'SOURCE'}})
        self.assertTrue(self.worker._Analyzer__far_rollbackAnalysisMoves('TRADEMANAGER', 3, 13, ['CA1', 'CA2'])['result'])

    @patch.object(analyzer.currency_analysis, 'CurrencyAnalysis', FakeAnalysis)
    def testSourceRecoveryAfterLostFinalizationAndLateFinalize(self):
        self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', **self.parameters)
        self.worker._Analyzer__far_prepareAnalysisMoves('TRADEMANAGER', 1, 14, [])
        self.assertTrue(self.worker._Analyzer__far_finalizeAnalysisMoves('TRADEMANAGER', 2, 14, ['CA1'])['result'])
        self.assertNotIn('CA1', self.worker._Analyzer__currencyAnalysis)
        recovery = dict(self.parameters, generationID = 2, existingGenerationID = 1)
        self.assertTrue(self.worker._Analyzer__far_recoverAnalysisMoves('TRADEMANAGER', 3, 14, [recovery])['result'])
        recovered = self.worker._Analyzer__currencyAnalysis['CA1']
        self.assertTrue(recovered.active)
        self.assertFalse(self.worker._Analyzer__far_finalizeAnalysisMoves('TRADEMANAGER', 4, 14, ['CA1'])['result'])
        self.assertIs(self.worker._Analyzer__currencyAnalysis['CA1'], recovered)
        self.assertTrue(self.worker._Analyzer__far_recoverAnalysisMoves('TRADEMANAGER', 5, 14, [recovery])['result'])

    @patch.object(analyzer.currency_analysis, 'CurrencyAnalysis', FakeAnalysis)
    def testDuplicateFinalizeAndStaleMoveDoNotRemoveReaddedAnalysis(self):
        self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', **self.parameters)
        self.worker._Analyzer__far_prepareAnalysisMoves('TRADEMANAGER', 1, 15, [])
        self.worker._Analyzer__far_finalizeAnalysisMoves('TRADEMANAGER', 2, 15, ['CA1'])
        self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', **dict(self.parameters, generationID = 2))
        replacement = self.worker._Analyzer__currencyAnalysis['CA1']
        self.assertTrue(self.worker._Analyzer__far_finalizeAnalysisMoves('TRADEMANAGER', 3, 15, ['CA1'])['result'])
        self.assertIs(self.worker._Analyzer__currencyAnalysis['CA1'], replacement)
        self.worker._Analyzer__far_prepareAnalysisMoves('TRADEMANAGER', 4, 16, [])
        self.assertEqual(set(self.worker._Analyzer__analysisMoves), {16})
        self.assertFalse(self.worker._Analyzer__far_finalizeAnalysisMoves('TRADEMANAGER', 5, 15, ['CA1'])['result'])
        self.assertFalse(self.worker._Analyzer__far_prepareAnalysisMoves('TRADEMANAGER', 6, 15, [])['result'])
        self.assertIs(self.worker._Analyzer__currencyAnalysis['CA1'], replacement)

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
        self.assertTrue(self.worker._Analyzer__far_removeCurrencyAnalysis('TRADEMANAGER', 22, currencyAnalysisCode = 'CA1', generationID = 1)['result'])
        self.assertTrue(ca.disposed)
        self.assertEqual(self.worker._Analyzer__currencyAnalysis_prepQueue, deque())
        self.worker._Analyzer__far_onCurrenciesUpdate('DATAMANAGER', [{'symbol': 'BTCUSDT'}])
        self.assertEqual([call['functionID'] for call in self.ipc.calls].count('unregisterStreamSubscription'), 1)
        self.assertFalse(self.worker._Analyzer__far_removeCurrencyAnalysis('TRADEMANAGER', 23, currencyAnalysisCode = 'CA1', generationID = 1)['result'])

    def testDisposedFetchCallbackDoesNotReadPayload(self):
        ca = currency_analysis.CurrencyAnalysis(MarketSnapshotIPC(), 'CA1', 'BTCUSDT', 'CONFIG', {}, '', generationID = 1)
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

    @patch.object(analyzer.currency_analysis, 'CurrencyAnalysis', FakeAnalysis)
    def testLifecycleAcknowledgmentsRejectStaleGenerations(self):
        created = self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', 81, **self.parameters)
        self.assertEqual(created, {'result': True, 'generationID': 1, 'message': 'Currency analysis created', 'exists': True, 'currentGenerationID': 1, 'disposed': False})
        original = self.worker._Analyzer__currencyAnalysis['CA1']
        stale = self.worker._Analyzer__far_restartCurrencyAnalysis('TRADEMANAGER', 82, currencyAnalysisCode = 'CA1', currencyAnalysisConfiguration = {}, generationID = 2, expectedGenerationID = 9)
        self.assertFalse(stale['result'])
        self.assertIs(self.worker._Analyzer__currencyAnalysis['CA1'], original)
        restarted = self.worker._Analyzer__far_restartCurrencyAnalysis('TRADEMANAGER', 83, currencyAnalysisCode = 'CA1', currencyAnalysisConfiguration = {}, generationID = 2, expectedGenerationID = 1)
        self.assertTrue(restarted['result'])
        replacement = self.worker._Analyzer__currencyAnalysis['CA1']
        self.assertEqual(replacement.getGenerationID(), 2)
        self.assertTrue(original.disposed)
        self.assertFalse(self.worker._Analyzer__far_removeCurrencyAnalysis('TRADEMANAGER', 84, currencyAnalysisCode = 'CA1', generationID = 1)['result'])
        self.assertIs(self.worker._Analyzer__currencyAnalysis['CA1'], replacement)
        self.assertTrue(self.worker._Analyzer__far_removeCurrencyAnalysis('TRADEMANAGER', 85, currencyAnalysisCode = 'CA1', generationID = 2)['result'])
        self.assertFalse(self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', 86, **self.parameters)['result'])

    @patch.object(analyzer.currency_analysis, 'CurrencyAnalysis', FakeAnalysis)
    def testInvalidRestartPreservesWorkingInstance(self):
        self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', **self.parameters)
        original = self.worker._Analyzer__currencyAnalysis['CA1']
        self.worker._Analyzer__currencyAnalysis_currentPrep = 'CA1'
        self.worker._Analyzer__currencyAnalysis_prepQueue.append('CA1')
        with patch.object(FakeAnalysis, 'isPreparationValid', return_value = False):
            result = self.worker._Analyzer__far_restartCurrencyAnalysis('TRADEMANAGER', 91, currencyAnalysisCode = 'CA1', currencyAnalysisConfiguration = {}, generationID = 2, expectedGenerationID = 1)
        self.assertFalse(result['result'])
        self.assertIs(self.worker._Analyzer__currencyAnalysis['CA1'], original)
        self.assertFalse(original.disposed)
        self.assertEqual(self.worker._Analyzer__currencyAnalysis_currentPrep, 'CA1')
        self.assertEqual(self.worker._Analyzer__currencyAnalysis_prepQueue, deque(['CA1']))

    @patch.object(analyzer.currency_analysis, 'CurrencyAnalysis', FakeAnalysis)
    def testGenerationQueryReportsExistingAndAbsentExecution(self):
        self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', **self.parameters)
        result = self.worker._Analyzer__far_getCurrencyAnalysisGeneration('TRADEMANAGER', 101, 'CA1')
        self.assertTrue(result['result'])
        self.assertTrue(result['exists'])
        self.assertEqual(result['currencyAnalysisCode'], 'CA1')
        self.assertEqual(result['generationID'], 1)
        missing = self.worker._Analyzer__far_getCurrencyAnalysisGeneration('TRADEMANAGER', 102, 'MISSING')
        self.assertTrue(missing['result'])
        self.assertFalse(missing['exists'])
        self.assertIsNone(missing['generationID'])
        self.assertFalse(self.worker._Analyzer__far_getCurrencyAnalysisGeneration('GUI', 103, 'CA1')['result'])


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
        for generationID, code in enumerate(('CA1', 'CA2'), 1):
            self.worker._Analyzer__far_addCurrencyAnalysis('TRADEMANAGER', currencyAnalysisCode = code, currencySymbol = 'BTCUSDT', currencyAnalysisConfigurationCode = 'CONFIG', currencyAnalysisConfiguration = {}, generationID = generationID)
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

    def testInvalidRestartRetainsMarketAndFetchBuffers(self):
        row = self.makeRow('kline')
        self.first._CurrencyAnalysis__data_raw['kline'][60000] = row
        self.first._CurrencyAnalysis__fetchRequests[71] = {'target': 'kline', 'complete': False}
        self.first._CurrencyAnalysis__analysisQueue.append(60000)
        result = self.worker._Analyzer__far_restartCurrencyAnalysis('TRADEMANAGER', 104, currencyAnalysisCode = 'CA1', currencyAnalysisConfiguration = None, generationID = 3, expectedGenerationID = 1)
        self.assertFalse(result['result'])
        self.assertIs(self.worker._Analyzer__currencyAnalysis['CA1'], self.first)
        self.assertIs(self.first._CurrencyAnalysis__data_raw['kline'][60000], row)
        self.assertIn(71, self.first._CurrencyAnalysis__fetchRequests)
        self.assertEqual(self.first._CurrencyAnalysis__analysisQueue, deque([60000]))
        self.assertFalse(self.first._CurrencyAnalysis__disposed)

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
        pending = currency_analysis.CurrencyAnalysis(self.ipc, 'CA3', 'BTCUSDT', 'CONFIG', {}, '', pending = True, generationID = 3)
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

    def testFetchErrorCancelsOnlyOutstandingRequestsAndReleasesData(self):
        ca = self.first
        ca._CurrencyAnalysis__fetchRequests = {
            1: {'target': 'kline', 'complete': True},
            2: {'target': 'depth', 'complete': False},
            3: {'target': 'metric', 'complete': False}}
        ca._CurrencyAnalysis__analysisQueue.append(60000)
        ca._CurrencyAnalysis__data_raw['kline'][60000] = self.makeRow('kline')
        ca._CurrencyAnalysis__neuralNetworks['model'] = object()
        ca._CurrencyAnalysis__analysisKwargs = {'retained': object()}
        ca._CurrencyAnalysis__onFetchRequestResponse_FARR('DATAMANAGER', 2, {'result': 'DNA', 'data': None})
        self.assertEqual(ca._CurrencyAnalysis__status, currency_analysis.STATUS_ERROR)
        self.assertEqual(self.ipc.cancelled, [2, 3])
        self.assertEqual(ca._CurrencyAnalysis__fetchRequests, {})
        self.assertEqual(ca._CurrencyAnalysis__data_raw['kline'], {})
        self.assertEqual(ca._CurrencyAnalysis__neuralNetworks, {})
        self.assertIsNone(ca._CurrencyAnalysis__analysisKwargs)
        self.assertFalse(ca.isBusy())
        ca._CurrencyAnalysis__onFetchRequestResponse_FARR('DATAMANAGER', 3, None)

    def testFetchTimeoutFreesAnalyzerPreparationSlot(self):
        ca = self.first
        ca._CurrencyAnalysis__status = currency_analysis.STATUS_FETCHING
        ca._CurrencyAnalysis__fetchRequests = {7: {'target': 'kline', 'complete': False, 'deadline': 10}}
        self.worker._Analyzer__currencyAnalysis_currentPrep = 'CA1'
        self.worker._Analyzer__currencyAnalysis_prepQueue.append('CA2')
        with patch.object(currency_analysis.time, 'monotonic', return_value = 11):
            self.worker._Analyzer__process()
        self.assertEqual(ca._CurrencyAnalysis__status, currency_analysis.STATUS_ERROR)
        self.assertIsNone(self.worker._Analyzer__currencyAnalysis_currentPrep)
        self.assertEqual(self.worker._Analyzer__currencyAnalysis_prepQueue, deque(['CA2']))
        self.assertIn(7, self.ipc.cancelled)

    def testFailedFetchDispatchDoesNotQueueNoneRequestID(self):
        ca = self.first
        ca._CurrencyAnalysis__status = currency_analysis.STATUS_QUEUED
        ca._CurrencyAnalysis__availabilityChecks['kline'] = [(60000, 119999)]
        with patch.object(self.ipc, 'sendFAR', return_value = None):
            ca.process(allowPrep = True)
        self.assertEqual(ca._CurrencyAnalysis__status, currency_analysis.STATUS_ERROR)
        self.assertEqual(ca._CurrencyAnalysis__fetchRequests, {})

    def testRestartAndDisposalResetRemoteSubscribersThroughCoreIPC(self):
        self.worker.ipcA = CoreIPC(self.ipc)
        self.first.ipcA = self.worker.ipcA
        for action in ('restart', 'dispose'):
            with self.subTest(action = action):
                self.worker._Analyzer__far_registerCurrencyAnalysisSubscription('live-gui/GUI', 41, 'CA1', 'receiveAnalysis')
                self.first._CurrencyAnalysis__fetchRequests = {55: {'complete': False}}
                if action == 'restart':
                    self.first.restart({})
                else:
                    self.first.dispose()
                reset = [call for call in self.ipc.calls if call['functionID'] == 'receiveAnalysis'][-1]
                self.assertEqual(reset['targetProcess'], 'live-gui/GUI')
                self.assertEqual(reset['functionParams'], {'currencyAnalysisCode': 'CA1', 'subRequestID': 41, 'data_agg': None})
                self.assertEqual(self.first._CurrencyAnalysis__subscribers, {})
                self.assertEqual(self.first._CurrencyAnalysis__subscriberTargets, {})
                self.assertIn(55, self.ipc.cancelled)

    def testMalformedFetchResponseEntersError(self):
        ca = self.first
        ca._CurrencyAnalysis__fetchRequests = {9: {'target': 'kline', 'complete': False}}
        ca._CurrencyAnalysis__onFetchRequestResponse_FARR('DATAMANAGER', 9, ipc._FAR_TIMEOUT)
        self.assertEqual(ca._CurrencyAnalysis__status, currency_analysis.STATUS_ERROR)

    def testMoveCompletionReannouncesOwnedStatusWithoutChangingPreparation(self):
        self.worker._Analyzer__far_prepareAnalysisMoves('TRADEMANAGER', 1, 20, [])
        self.first._CurrencyAnalysis__status = currency_analysis.STATUS_QUEUED
        self.first._CurrencyAnalysis__needQueueAppend = False
        self.worker._Analyzer__currencyAnalysis_prepQueue.append('CA2')
        self.worker._Analyzer__currencyAnalysis_currentPrep = 'CA2'
        self.ipc.calls.clear()
        self.worker._Analyzer__far_cancelAnalysisMoves('TRADEMANAGER', 20, ['CA1', 'CA1', 'MISSING'])
        self.assertEqual(len(self.ipc.calls), 1)
        self.assertEqual(self.ipc.calls[0]['functionID'], 'onCurrencyAnalysisStatusUpdate')
        self.assertEqual(self.ipc.calls[0]['functionParams'], {'currencyAnalysisCode': 'CA1', 'generationID': 1, 'newStatus': currency_analysis.STATUS_QUEUED})
        self.assertFalse(self.first._CurrencyAnalysis__needQueueAppend)
        self.assertEqual(self.worker._Analyzer__currencyAnalysis_prepQueue, deque(['CA2']))
        self.assertEqual(self.worker._Analyzer__currencyAnalysis_currentPrep, 'CA2')
        self.worker._Analyzer__far_cancelAnalysisMoves('TRADEMANAGER', 19, ['CA2'])
        self.assertEqual(len(self.ipc.calls), 1)


class FetchCallbackCancellationTests(unittest.TestCase):
    def makeAssistant(self):
        # Exercise request bookkeeping without receiver threads, sockets or app processes.
        assistant = ipc.IPCAssistant.__new__(ipc.IPCAssistant)
        assistant.processName = 'ANALYZER0'
        assistant._IPCAssistant__requestLock = threading.RLock()
        assistant._IPCAssistant__continueLoop = True
        assistant._IPCAssistant__FARRHandlers = {}
        assistant._IPCAssistant__remoteRequests = {}
        assistant._IPCAssistant__FARRs_MT = deque()
        assistant._IPCAssistant__FARRs_AT = deque()
        assistant.requestIDs_Availables = {0}
        assistant.requestIDs_nPrepared = 1
        assistant._IPCAssistant__sendMessage = lambda *args, **kwargs: True
        return assistant

    def testCancelledRequestCannotBeReusedByLateResponse(self):
        assistant = self.makeAssistant()
        received = []
        first = assistant.sendFAR('DATAMANAGER', 'fetchMarketData', {}, lambda *args: received.append(args))
        self.assertTrue(assistant.cancelFAR(first))
        second = assistant.sendFAR('DATAMANAGER', 'fetchMarketData', {}, lambda *args: received.append(args))
        self.assertNotEqual(first, second)
        assistant._IPCAssistant__messageInterpreter_FARR('DATAMANAGER', ({'result': 'SDF'}, first, True))
        assistant.processFARRs()
        self.assertEqual(received, [])
        assistant._IPCAssistant__messageInterpreter_FARR('DATAMANAGER', ('second', second, True))
        assistant.processFARRs()
        self.assertEqual(received[0][2], 'second')
        self.assertNotIn(first, assistant.requestIDs_Availables)

    def testCancelQueuedResponsesDropsCallbacksAndPreservesOtherCalls(self):
        assistant = self.makeAssistant()
        received = []
        requestID = assistant.sendFAR('DATAMANAGER', 'fetchMarketData', {}, lambda *args: received.append(args))
        assistant._IPCAssistant__messageInterpreter_FARR('DATAMANAGER', ('queued', requestID, True))
        self.assertTrue(assistant.cancelFAR(requestID))
        self.assertEqual(assistant._IPCAssistant__FARRs_MT, deque())
        self.assertEqual(assistant._IPCAssistant__FARRHandlers, {})
        assistant.processFARRs()
        self.assertEqual(received, [])
        self.assertNotIn(requestID, assistant.requestIDs_Availables)
