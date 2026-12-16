"""Network-free Analyzer move lifecycle checks."""
import unittest
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from unittest.mock import Mock, patch
from types import SimpleNamespace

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

    def testAnalyzerPoolForwardsInferenceBatchModeAndAllSettings(self):
        from live.core.market_analysis.analyzer_pool import AnalyzerPool

        settings = {'IMMEDIATE': {}, 'FIXED': {'period_ms': 100},
                    'EXTENSIVE': {'idle_ms': 10, 'maxWait_ms': 100},
                    'DYNAMIC': {'queueWindow': 32, 'batchWindow': 8,
                                'batchWeight': 10, 'maxWait_ms': 100}}
        with patch('common.neural_networks.inference_service.InferenceService') as service:
            pool = AnalyzerPool({}, None, path_project = 'project', nnaBatchPeriod_ms = 100,
                                nnaBatchMode = 'DYNAMIC', nnaBatchSettings = settings)
        service.assert_called_once_with('project', period_ms = 100,
                                        batch_mode = 'DYNAMIC', batch_settings = settings)
        self.assertIs(pool.inferenceService, service.return_value)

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


class DedicatedCurrencyAnalysisTests(unittest.TestCase):
    def makeAnalysis(self, code = 'CA1', mode = 'DEDICATED', client = None):
        ca = currency_analysis.CurrencyAnalysis(MarketSnapshotIPC(), code, 'BTCUSDT', 'CONFIG',
                                                {'nnaExecutionMode': mode}, '', generationID = 1,
                                                inferenceClient = client)
        self.addCleanup(ca.dispose)
        return ca

    def testDedicatedLoadUsesDistinctModelOwnersAndReleasesAll(self):
        models = {code: Mock(getNKlines = Mock(return_value = 4)) for code in ('FIRST', 'SECOND')}
        client = Mock(load = Mock(side_effect = lambda code, owner: (models[code], 1)))
        dependencies = SimpleNamespace(ANALYSES = {}, ANALYSIS_GENERATIONORDER = ('NNA',),
            constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = lambda settings:
                ({f'NNA_{index}': {'nnCode': code} for index, code in enumerate(models)}, []))
        config = {'nnaExecutionMode': 'DEDICATED', 0: {'NI_MinCompleteAnalysis': 1, 'NI_NAnalysisToDisplay': 2}}
        with patch.object(currency_analysis, 'analyzers', dependencies), \
             patch.object(currency_analysis, 'loadInferenceData') as localLoader, \
             patch.object(currency_analysis, 'getInferenceModel') as localFactory:
            ca = currency_analysis.CurrencyAnalysis(MarketSnapshotIPC(), 'CA1', 'BTCUSDT', 'CONFIG',
                                                    config, '', generationID = 1, inferenceClient = client)
        self.addCleanup(ca.dispose)
        self.assertTrue(ca.isPreparationValid())
        localLoader.assert_not_called()
        localFactory.assert_not_called()
        owners = {call.args[1] for call in client.load.call_args_list}
        self.assertEqual(len(owners), 2)
        self.assertEqual(ca._CurrencyAnalysis__memCtrl[0]['maxMarketDataReferenceLength'], 4)
        ca.dispose()
        self.assertEqual({call.args[0] for call in client.release.call_args_list}, owners)

    def testFailedSecondModelLoadImmediatelyReleasesEarlierOwners(self):
        client = Mock(load = Mock(side_effect = [(Mock(getNKlines = Mock(return_value = 4)), 1), ValueError('missing')]))
        dependencies = SimpleNamespace(ANALYSES = {}, ANALYSIS_GENERATIONORDER = ('NNA',),
            constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = lambda settings:
                ({'NNA_0': {'nnCode': 'FIRST'}, 'NNA_1': {'nnCode': 'SECOND'}}, []))
        config = {'nnaExecutionMode': 'DEDICATED', 0: {'NI_MinCompleteAnalysis': 1, 'NI_NAnalysisToDisplay': 2}}
        with patch.object(currency_analysis, 'analyzers', dependencies), patch('builtins.print'):
            ca = currency_analysis.CurrencyAnalysis(MarketSnapshotIPC(), 'CA1', 'BTCUSDT', 'CONFIG',
                                                    config, '', generationID = 1, inferenceClient = client)
        self.addCleanup(ca.dispose)
        self.assertFalse(ca.isPreparationValid())
        self.assertEqual({call.args[0] for call in client.release.call_args_list},
                         {call.args[1] for call in client.load.call_args_list})
        self.assertEqual(ca._CurrencyAnalysis__inferenceOwners, set())

    def testRealDedicatedInitialIntervalAndCombinedOutputsMatchLocal(self):
        import torch
        from common.neural_networks.inference import createModel
        from common.neural_networks.inference_service import InferenceClient
        from common.neural_networks.model_store import saveInferenceModel
        from live.core.market_analysis.analyzer_pool import AnalyzerPool
        constants = currency_analysis.constants
        inputs = [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'maxabs'}]
        settings = {code + '_Master': False for code in currency_analysis.analyzers.ANALYSES}
        settings.update(NNA_Master = True, NNA_0_LineActive = True, NNA_0_NeuralNetworkCode = 'INTERVAL',
                        NNA_0_Alpha = 0.5, NNA_0_Beta = 2, NI_MinCompleteAnalysis = 1, NI_NAnalysisToDisplay = 2)
        config = {0: settings, 'combined': {'NNA_0': {'analysisType': 'NNA', 'nnCode': 'COMBINED'}}}
        baseTime = 1797292800
        with TemporaryDirectory(prefix = 'neural_inference_', dir = Path(__file__).parents[1] / 'common') as project:
            torch.manual_seed(1729)
            for code, scope in (('INTERVAL', 'interval'), ('COMBINED', 'combined')):
                metadata = {'formatVersion': 2, 'analysisScope': scope, 'neuralNetworkType': 'MLP',
                            'nKlines': 2, 'hiddenSize': 2, 'device': 'cpu', 'inputs': inputs}
                saveInferenceModel(project, code, metadata, createModel(metadata))
            pool = AnalyzerPool({}, None, path_project = project, nnaBatchPeriod_ms = 0)
            client = InferenceClient(pool.inferenceService.endpoint(0))
            analyses = []
            try:
                pool.process()
                self.assertIsNone(pool.inferenceService.stats()['pid'])
                local = currency_analysis.CurrencyAnalysis(MarketSnapshotIPC(), 'LOCAL', 'BTCUSDT', 'CONFIG',
                                                           config, project, generationID = 1)
                analyses.append(local)
                with ThreadPoolExecutor(max_workers = 1) as executor:
                    future = executor.submit(currency_analysis.CurrencyAnalysis, MarketSnapshotIPC(), 'DEDICATED',
                                             'BTCUSDT', 'CONFIG', dict(config, nnaExecutionMode = 'DEDICATED'),
                                             project, generationID = 1, inferenceClient = client)
                    deadline = time.monotonic() + 45
                    while not future.done():
                        pool.process()
                        self.assertLess(time.monotonic(), deadline, 'Lazy inference load timed out')
                        time.sleep(0.01)
                    dedicated = future.result()
                analyses.append(dedicated)
                self.assertTrue(pool.inferenceService.stats()['alive'])
                for ca in analyses:
                    self.assertTrue(ca.isPreparationValid())
                    ca._CurrencyAnalysis__currencyInfo.update({target + 's_availableRanges': [(baseTime, baseTime+1000)]
                                                               for target in ('kline', 'depth', 'aggTrade', 'metric')})
                    self.assertTrue(ca._CurrencyAnalysis__checkDataAvailable())
                    for offset in (0, 60, 120):
                        stamp = baseTime + offset
                        price = 100.0 + offset / 60
                        rows = {'kline': (stamp, stamp+59, price, price+1, price-1, price, 1, 10.0, 1000.0, 4.0, 400.0, True, constants.FORMATTEDDATATYPE_FETCHED),
                                'depth': (stamp, stamp+59)+(1.0,)*12+(True, constants.FORMATTEDDATATYPE_FETCHED),
                                'aggTrade': (stamp, stamp+59, 2.0, 1.0, 1, 1, 200.0, 100.0, True, constants.FORMATTEDDATATYPE_FETCHED),
                                'metric': (stamp, stamp+59, 100.0, 10000.0, 1.0, True, constants.FORMATTEDDATATYPE_FETCHED)}
                        for target, row in rows.items():
                            ca._CurrencyAnalysis__data_raw[target][stamp] = row
                            ca._CurrencyAnalysis__data_timestamps['raw'][target].append(stamp)
                    ca._CurrencyAnalysis__status = currency_analysis.STATUS_INITIALANALYZING
                    ca.process(True)
                    if ca is dedicated:
                        self.assertTrue(ca._CurrencyAnalysis__analysisWorkerDone.wait(10))
                        ca.process(True)
                    self.assertTrue(ca.isRunning())
                for key in ('combined_NNA_0_NNA',):
                    self.assertIsNotNone(local._CurrencyAnalysis__combinedLinearized[key])
                    self.assertAlmostEqual(local._CurrencyAnalysis__combinedLinearized[key],
                                           dedicated._CurrencyAnalysis__combinedLinearized[key], places = 5)
                expected = local._CurrencyAnalysis__data_agg[0]['NNA_0'][baseTime+120]['NNA']
                actual = dedicated._CurrencyAnalysis__data_agg[0]['NNA_0'][baseTime+120]['NNA']
                self.assertIsNotNone(expected)
                self.assertAlmostEqual(expected, actual, places = 5)
            finally:
                for ca in analyses:
                    ca.dispose()
                client.close()
                pool.close()

    def testBlockedDedicatedAnalysisDoesNotBlockAnotherCAAndBuffersArrivals(self):
        first, second = self.makeAnalysis(), self.makeAnalysis('CA2')
        started, finish = threading.Event(), threading.Event()
        first._CurrencyAnalysis__status = currency_analysis.STATUS_ANALYZING
        first._CurrencyAnalysis__analysisQueue.append(60)
        second._CurrencyAnalysis__status = currency_analysis.STATUS_ANALYZING
        def analyze():
            started.set()
            if not finish.wait(3):
                raise TimeoutError('Test worker was not released')
            first._CurrencyAnalysis__analysisQueue.clear()
            return True, 123
        with patch.object(first, '_CurrencyAnalysis__analyzeData', side_effect = analyze), \
             patch.object(first, '_CurrencyAnalysis__aggregateData', return_value = True):
            try:
                self.assertIsNone(first.process(False))
                self.assertTrue(started.wait(1))
                second.process(False)
                original = {'precisions': {'price': 7}}
                first.onCurrencyUpdate(original)
                original['precisions']['price'] = 9
                first.addSubscriber('receiver', 17)
                self.assertNotIn(('receiver', 17), first._CurrencyAnalysis__subscribers)
                self.assertEqual(first._CurrencyAnalysis__currencyInfo['precisions']['price'], 2)
                finish.set()
                self.assertTrue(first._CurrencyAnalysis__analysisWorkerDone.wait(2))
                self.assertEqual(first.process(False), 123)
                self.assertEqual(first._CurrencyAnalysis__currencyInfo['precisions']['price'], 7)
                self.assertIn(('receiver', 17), first._CurrencyAnalysis__subscribers)
            finally:
                finish.set()
                first._CurrencyAnalysis__analysisWorkerDone.wait(2)

    def testDedicatedVersionTwoModelsPrepareIntervalAndCombinedDependencies(self):
        inputs = [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'none'}]
        models = {code: Mock(getNKlines = Mock(return_value = 4), getInputs = Mock(return_value = inputs),
                            getAnalysisScope = Mock(return_value = scope), getMinInterval = Mock(return_value = 0))
                  for code, scope in (('INTERVAL', 'interval'), ('COMBINED', 'combined'))}
        client = Mock(load = Mock(side_effect = lambda code, owner: (models[code], 2)))
        dependencies = SimpleNamespace(ANALYSES = {}, ANALYSIS_GENERATIONORDER = ('NNA',), COMBINED_ANALYSES = {},
            constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = lambda settings:
                ({'NNA_0': {'nnCode': 'INTERVAL', 'alpha': 0.5, 'beta': 2}}, []))
        config = {'nnaExecutionMode': 'DEDICATED', 0: {'NI_MinCompleteAnalysis': 1, 'NI_NAnalysisToDisplay': 2},
                  'combined': {'NNA_0': {'analysisType': 'NNA', 'nnCode': 'COMBINED'}}}
        with patch.object(currency_analysis, 'analyzers', dependencies):
            ca = currency_analysis.CurrencyAnalysis(MarketSnapshotIPC(), 'CA1', 'BTCUSDT', 'CONFIG',
                                                    config, '', generationID = 1, inferenceClient = client)
        self.addCleanup(ca.dispose)
        self.assertTrue(ca.isPreparationValid())
        self.assertEqual(ca._CurrencyAnalysis__combinedEngine.retention['raw'], 4)
        self.assertEqual(ca._CurrencyAnalysis__memCtrl[0]['maxMarketDataReferenceLength'], 1)
        self.assertEqual({call.args[0] for call in client.load.call_args_list}, set(models))

    def testExecutionModeDecodeIsLiveOnlyAndStrict(self):
        from common.market_analysis.configuration import decodeConfiguration
        for mode in ('LOCAL', 'DEDICATED'):
            config = {0: {}, 'nnaExecutionMode': mode}
            self.assertEqual(decodeConfiguration(config, allowExecutionMode = True), config)
            with self.assertRaises(ValueError):
                decodeConfiguration(config)
        self.assertNotIn('nnaExecutionMode', decodeConfiguration({0: {}}))
        for mode in (None, True, 'local', 'REMOTE'):
            with self.assertRaises(ValueError):
                decodeConfiguration({0: {}, 'nnaExecutionMode': mode}, allowExecutionMode = True)

    def testDisposeDuringInitialInferenceSuppressesLateDispatch(self):
        ca = self.makeAnalysis()
        started, finish = threading.Event(), threading.Event()
        ca._CurrencyAnalysis__status = currency_analysis.STATUS_INITIALANALYZING
        ca._CurrencyAnalysis__data_raw['kline'][60] = ('retained',)
        def analyze():
            started.set()
            if not finish.wait(3):
                raise TimeoutError('Test worker was not released')
            ca._CurrencyAnalysis__sendAnalysisFAR(targetProcess = 'TRADEMANAGER', functionID = 'onAnalysisGeneration',
                                                 functionParams = {'generationID': 1})
            return True, None
        with patch.object(ca, '_CurrencyAnalysis__aggregateData', return_value = True), \
             patch.object(ca, '_CurrencyAnalysis__analyzeData', side_effect = analyze):
            try:
                ca.process(True)
                self.assertTrue(started.wait(1))
                ca.dispose()
                self.assertIn(60, ca._CurrencyAnalysis__data_raw['kline'])
                finish.set()
                self.assertTrue(ca._CurrencyAnalysis__analysisWorkerDone.wait(2))
                self.assertEqual(ca._CurrencyAnalysis__data_raw['kline'], {})
                self.assertFalse(any(call['functionID'] == 'onAnalysisGeneration' for call in ca.ipcA.calls))
            finally:
                finish.set()
                ca._CurrencyAnalysis__analysisWorkerDone.wait(2)

    def testOmittedModeRemainsLocalWithoutWorkerOrService(self):
        ca = currency_analysis.CurrencyAnalysis(MarketSnapshotIPC(), 'LOCAL', 'BTCUSDT', 'CONFIG', {}, '', generationID = 1)
        self.addCleanup(ca.dispose)
        ca._CurrencyAnalysis__status = currency_analysis.STATUS_ANALYZING
        with patch.object(ca, '_CurrencyAnalysis__analyzeData', return_value = (True, 17)), \
             patch.object(currency_analysis.threading, 'Thread') as thread:
            self.assertEqual(ca.process(False), 17)
        thread.assert_not_called()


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
