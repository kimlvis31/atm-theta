import unittest
from types import SimpleNamespace
from unittest import mock

from common.market_analysis.analysis_order import CombinedAnalysis, getHistoryTimestamp
from common.market_analysis import analyzers


def dependency(source = 'raw', target = 'kline', length = 1, **kwargs):
    return {'source': source, 'target': target, 'referenceLength': length, **kwargs}


def configuration(minimum = 5, dependencies = None):
    return {'TREND_0': {'analysisType': 'TREND', 'minInterval': minimum,
                        'dependencies': dependencies or [dependency()], 'params': {}}}


class CombinedAnalysisTests(unittest.TestCase):
    def testIntervalCacheTracksCorrectionsMissingCellsAndRepeatedInputs(self):
        import importlib
        import torch
        from common.neural_networks.inference import createInferenceModel, createModel
        from common.neural_networks.features import evaluateNNA
        module = importlib.import_module('data.common.market-analysis.neural_network_analysis.analysis')
        metadata = {'formatVersion': 2, 'analysisScope': 'interval', 'neuralNetworkType': 'MLP',
                    'nKlines': 3, 'hiddenSize': 4, 'device': 'cpu',
                    'inputs': [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'none'}]}
        model = createInferenceModel(dict(metadata, stateDict = createModel(metadata).state_dict()))
        raw = {'kline': {k: [0] * 5 + [k / 600] for k in range(0, 241, 60)}}
        results, caches = {}, {}
        def evaluate(now):
            module.generate(0, now, raw['kline'], {'M': model}, 'M', .5, 2, results,
                            rawTimestamp = now, analysisCode = 'NNA_0', dataRaw = raw, dataAggregated = {},
                            neuralNetworkInputCaches = caches)
            return results[now]['NNA']
        baseline = evaluateNNA(model, 120, raw, {}, {}, .5, 2)
        with mock.patch.object(model, 'forward', wraps = model.forward) as forward:
            self.assertEqual(evaluate(120), baseline)
            self.assertEqual(evaluate(120), baseline)
            self.assertEqual(forward.call_count, 1)
        self.assertIn('NNA_0', caches)
        raw['kline'][60][5] = float('nan')
        raw['kline'][120][5] = 1.e50
        self.assertIsNone(evaluate(120))
        raw['kline'][60][5] = .15
        self.assertIsNone(evaluate(120))
        raw['kline'][120][5] = .3
        for now in (120, 180, 240, 120):
            self.assertEqual(evaluate(now), evaluateNNA(model, now, raw, {}, {}, .5, 2))
        torch.testing.assert_close(caches['NNA_0'].build(120, raw, {}, {}), torch.tensor([[0.], [.15], [.3]]))

    def testIncrementalTensorMatchesMixedWindowRebuild(self):
        import numpy as np
        import torch
        from common.neural_networks.features import InputTensorCache, buildInputTensor
        specs = [{'source': 'analysis', 'target': 'SMA_0', 'field': 'x', 'intervalID': 1, 'normalization': mode}
                 for mode in ('none', 'minmax', 'maxabs', 'zscore')]
        specs += [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'none'},
                  {'source': 'aggregated', 'target': 'kline', 'field': 'CLOSEPRICE', 'intervalID': 1, 'normalization': 'maxabs'},
                  {'source': 'combined', 'target': 'TREND_0', 'field': 'value', 'normalization': 'zscore'}]
        def row(value):
            return [0] * 5 + [value]
        raw = {'kline': {ts: row(ts) for ts in range(0, 1081, 60)}}
        slow = {ts: {'x': 2.0} for ts in range(0, 1081, 180)}
        agg = {1: {'SMA_0': slow, 'kline': {ts: row(ts) for ts in slow}}}
        combined = {'TREND_0': {0.1: {'value': 1}, 0.2: {'value': -2}, 0.3: {'value': 6}}}
        cache = InputTensorCache(specs, 3)
        numpyCache = InputTensorCache(specs, 3, usesNumpyInput = True)

        def check(timestamp):
            expected = buildInputTensor(specs, 3, timestamp, raw, agg, combined)
            actual = cache.build(timestamp, raw, agg, combined)
            numpyActual = numpyCache.build(timestamp, raw, agg, combined)
            if expected is None:
                self.assertIsNone(actual)
                self.assertIsNone(numpyActual)
            else:
                torch.testing.assert_close(actual, expected, rtol = 0, atol = 0)
                self.assertIsInstance(numpyActual, np.ndarray)
                torch.testing.assert_close(torch.from_numpy(numpyActual), expected, rtol = 0, atol = 0)
        check(360)
        slow[360]['x'] = -5.0
        raw['kline'][360][5] = 0.0
        check(360)
        check(420)
        slow[180]['x'] = 14
        combined['TREND_0'][0.4] = {'value': 9}
        check(420)
        for invalid in (None, float('nan'), '', float('inf')):
            slow[360]['x'] = invalid
            check(480)
            slow[360]['x'] = 3.0
            check(480)
        check(540)
        del raw['kline'][540]
        check(540)
        raw['kline'][540] = row(-1)
        check(540)
        check(1080)
        check(360)

    def testFrameworkUpdatesRetainIsolatedHistoryAcrossDeadlines(self):
        received = []
        def generate(dataAggregated, **kwargs):
            rows = dataAggregated[1]['SMA_0']
            received.append([(k, r['x']) for k, r in rows.items()])
            rows.clear()
            return {'value': len(received)}
        settings = configuration(5, [dependency('analysis', 'SMA_0', 2, intervalID = 1)])
        engine = self.engine(generate, settings, {1: {'SMA_0': {}}})
        rows = {0: {'x': 0}, 180: {'x': 1}, 360: {'x': 2}}
        agg = {1: {'SMA_0': rows}}
        def update(ts, now):
            engine.update(ts, now, {}, agg, updatedIntervals = {1: ts // 180 * 180})
            self.assertFalse(engine.errors)
        update(180, 0)
        update(240, 1)
        self.assertFalse(engine.isDue(5))
        rows[180]['x'] = 4
        update(300, 2)
        rows[180]['x'] = 8
        engine.advanceBefore(6)
        self.assertEqual(received[-1], [(0, 0), (180, 4)])
        update(360, 10)
        rows[180]['x'] = -3
        update(360, 15)
        self.assertEqual(received[-2:], [[(180, 8), (360, 2)], [(180, -3), (360, 2)]])
        self.assertEqual(len(received), 4)

    def testHistoryTimestampMonthlyOffsetAndOrdinaryConstantTimePath(self):
        from datetime import datetime, timezone
        from common import constants
        january = int(datetime(2027, 1, 15, tzinfo = timezone.utc).timestamp())
        november = int(datetime(2026, 11, 1, tzinfo = timezone.utc).timestamp())
        self.assertEqual(getHistoryTimestamp(constants.KLINE_INTERVAL_ID_1M, january, -2), november)
        with mock.patch('common.auxiliaries.getNextIntervalTickTimestamp', return_value = 123) as nextTick:
            self.assertEqual(getHistoryTimestamp(0, 180, -2), 123)
            nextTick.assert_called_once_with(intervalID = 0, timestamp = 180, nTicks = -2)

    def testArrayIndicatorSnapshotsDetectInPlaceChangesWithoutAmbiguousTruth(self):
        import numpy as np
        calls = []
        def generate(dataAggregated, **kwargs):
            profile = dataAggregated[0]['IVP_0'][0]['volumePriceLevelProfile']
            calls.append(float(profile[0, 0]))
            return {'value': calls[-1]}
        settings = configuration(minimum = 0, dependencies = [dependency('analysis', 'IVP_0', intervalID = 0)])
        engine = self.engine(generate, settings, {0: {'IVP_0': {}}})
        profile = np.array([[1.0, np.nan], [2.0, 3.0]])
        aggregated = {0: {'IVP_0': {0: {'volumePriceLevelProfile': profile,
                                          'nested': [({'array': np.array([np.nan, 4.0])},)]}}}}
        engine.update(0, 0, {}, aggregated)
        engine.update(0, 1, {}, aggregated)
        self.assertEqual(calls, [1.0])
        profile[0, 0] = 5.0
        self.assertEqual(engine.update(0, 2, {}, aggregated)['combined_TREND_0_value'], 5.0)
        self.assertEqual(calls, [1.0, 5.0])
        aggregated[0]['IVP_0'][0]['nested'][0][0]['array'][1] = 6.0
        engine.update(0, 3, {}, aggregated)
        self.assertEqual(calls, [1.0, 5.0, 5.0])

    def engine(self, function, settings = None, parameters = None):
        return CombinedAnalysis(settings or configuration(), parameters or {}, {}, {'TREND': {'FN_GENERATE': function}})

    def testPluginNeedsNoGUIContract(self):
        module = SimpleNamespace(ANALYSIS_SCOPE = 'combined', ANALYSIS_CODE = 'CUSTOM', generate = lambda **kwargs: {})
        with mock.patch.object(analyzers, 'COMBINED_ANALYSES', {}):
            analyzers.registerCombinedAnalysisModule(module)
            self.assertIs(analyzers.COMBINED_ANALYSES['CUSTOM']['FN_GENERATE'], module.generate)
            with self.assertRaises(ValueError):
                analyzers.registerCombinedAnalysisModule(module)

    def testSameCandleMutationCoalescesLatestAtDeadline(self):
        calls = []
        def generate(**kwargs):
            value = kwargs['dataRaw']['kline'][0][0]
            calls.append(value)
            return {'value': value}
        engine = self.engine(generate)
        raw = {'kline': {0: [1]}}
        self.assertEqual(engine.update(0, 0, raw, {})['combined_TREND_0_value'], 1)
        raw['kline'][0][0] = 2
        engine.update(0, 1, raw, {})
        raw['kline'][0][0] = 3
        engine.update(0, 2, raw, {})
        self.assertFalse(engine.isDue(4))
        self.assertTrue(engine.isDue(5))
        self.assertEqual(engine.flush(5)['combined_TREND_0_value'], 3)
        engine.update(0, 6, raw, {})
        self.assertEqual(calls, [1, 3])

    def testMissingInputDoesNotSpinAndRetentionIsDeclared(self):
        engine = self.engine(lambda **kwargs: {'value': 1}, configuration(dependencies = [dependency(length = 2), dependency('analysis', 'SMA_0', 4, intervalID = 0)]), {0: {'SMA_0': {}}})
        engine.update(0, 0, {'kline': {0: [1]}}, {})
        self.assertFalse(engine.isDue(1))
        self.assertEqual(engine.retention, {'raw': 2, 'base': {}, 'analysis': {0: {'SMA_0': 4}}})

    def testMissingReferencesAndCyclesRejected(self):
        for dependencies in ([dependency('combined', 'MISSING')], [dependency('analysis', 'MISSING', intervalID = 0)]):
            with self.assertRaises(ValueError):
                self.engine(lambda **kwargs: {}, configuration(dependencies = dependencies))
        settings = configuration(dependencies = [dependency('combined', 'TREND_0')])
        with self.assertRaises(ValueError):
            self.engine(lambda **kwargs: {}, settings)

    def testCopiesAreBoundedAndPluginFailureClearsSignal(self):
        calls = []
        def generate(**kwargs):
            history = kwargs['dataRaw']['kline']
            calls.append(list(history))
            self.assertNotIn(120, history)
            value = history[60][0]
            history[60][0] = -1
            if value == 2:
                raise ValueError('expected plugin failure')
            return {'value': value}
        engine = self.engine(generate, configuration(minimum = 0))
        raw = {'kline': {0: [0], 60: [1], 120: [9]}}
        engine.update(60, 60, raw, {})
        self.assertEqual(raw['kline'][60], [1])
        raw['kline'][60][0] = 2
        with mock.patch('common.market_analysis.combined_analysis.getLogger') as logger:
            result = engine.update(60, 61, raw, {})
            logger.return_value.exception.assert_called_once()
        self.assertIsNone(result['combined_TREND_0_value'])
        self.assertEqual(calls, [[60], [60]])
        self.assertIsInstance(engine.errors['TREND_0'], str)

    def testCombinedDependenciesRetainExecutionHistoryAndRunIndependently(self):
        counts = {'A': 0, 'B': 0}
        def generate(dataCombined, name, **kwargs):
            counts[name] += 1
            return {'value': counts[name]}
        settings = {'A': {'analysisType': 'TREND', 'minInterval': 0, 'dependencies': [dependency()], 'params': {'name': 'A'}},
                    'B': {'analysisType': 'TREND', 'minInterval': 0, 'dependencies': [dependency('combined', 'A', 2)], 'params': {'name': 'B'}}}
        engine = self.engine(generate, settings)
        for now in (0, 1, 2):
            engine.update(0, now, {'kline': {0: [now]}}, {})
        self.assertEqual(counts, {'A': 3, 'B': 2})
        self.assertEqual(list(engine.results['A']), [1, 2])

    def testFailureInvalidatesDependentsAndRecovers(self):
        def generate(dataRaw, dataCombined, name, **kwargs):
            if name == 'A':
                value = dataRaw['kline'][0][0]
                if value == 2:
                    raise ValueError('upstream failure')
            else:
                value = next(reversed(dataCombined['A'].values()))['value']
            return {'value': value}
        settings = {'A': {'analysisType': 'TREND', 'minInterval': 0, 'dependencies': [dependency()], 'params': {'name': 'A'}},
                    'B': {'analysisType': 'TREND', 'minInterval': 0, 'dependencies': [dependency('combined', 'A')], 'params': {'name': 'B'}}}
        engine = self.engine(generate, settings)
        self.assertEqual(engine.update(0, 0, {'kline': {0: [1]}}, {})['combined_B_value'], 1)
        with mock.patch('common.market_analysis.combined_analysis.getLogger') as logger:
            result = engine.update(0, 1, {'kline': {0: [2]}}, {})
            logger.return_value.exception.assert_called_once()
        self.assertIsNone(result['combined_A_value'])
        self.assertIsNone(result['combined_B_value'])
        self.assertEqual(engine.results['A'], {})
        self.assertEqual(engine.results['B'], {})
        self.assertFalse(engine.isDue(2))
        self.assertEqual(engine.update(0, 3, {'kline': {0: [3]}}, {})['combined_B_value'], 3)

    def testThrottledDependencyDoesNotBlockOtherChangedDependency(self):
        calls = []
        def generate(name, **kwargs):
            calls.append(name)
            return {'value': len(calls)}
        settings = {'A': {'analysisType': 'TREND', 'minInterval': 10, 'dependencies': [dependency()], 'params': {'name': 'A'}},
                    'B': {'analysisType': 'TREND', 'minInterval': 0, 'dependencies': [dependency('combined', 'A'), dependency()], 'params': {'name': 'B'}}}
        engine = self.engine(generate, settings)
        engine.update(0, 0, {'kline': {0: [1]}}, {})
        engine.update(0, 1, {'kline': {0: [2]}}, {})
        self.assertEqual(calls, ['A', 'B', 'B'])

    def testReplayRunsPendingDeadlineWithPreviousSnapshot(self):
        calls = []
        def generate(timestamp, dataRaw, **kwargs):
            value = dataRaw['kline'][timestamp][0]
            calls.append((timestamp, value))
            return {'value': value}
        engine = self.engine(generate, configuration(minimum = 90))
        engine.update(0, 0, {'kline': {0: [1]}}, {})
        engine.update(60, 60, {'kline': {60: [2]}}, {})
        engine.advanceBefore(120)
        self.assertEqual(calls, [(0, 1), (60, 2)])
        self.assertEqual(list(engine.results['TREND_0']), [90])
        engine.update(120, 120, {'kline': {120: [3]}}, {})
        self.assertEqual(calls, [(0, 1), (60, 2)])
        engine.advanceBefore(180)
        self.assertEqual(calls, [(0, 1), (60, 2)])
        engine.update(180, 180, {'kline': {180: [4]}}, {})
        self.assertEqual(calls[-1], (180, 4))

    def testMonthlyHistoryCrossesYearBoundary(self):
        from datetime import datetime, timezone
        from common import constants
        january = int(datetime(2026, 1, 1, tzinfo = timezone.utc).timestamp())
        december = int(datetime(2025, 12, 1, tzinfo = timezone.utc).timestamp())
        interval = constants.KLINE_INTERVAL_ID_1M
        settings = configuration(dependencies = [dependency('aggregated', 'kline', 2, intervalID = interval)])
        calls = []
        engine = self.engine(lambda dataAggregated, **kwargs: calls.append(list(dataAggregated[interval]['kline'])) or {'value': 1}, settings, {interval: {}})
        engine.update(january, january, {}, {interval: {'kline': {december: [1], january: [2]}}})
        self.assertEqual(calls, [[december, january]])

    def testRealCombinedNeuralModelWaitsForGeneralHistoryAndRecovers(self):
        import numpy as np
        import torch
        from common.neural_networks.inference import createModel, createInferenceModel
        metadata = {'formatVersion': 2, 'neuralNetworkType': 'MLP', 'nKlines': 2, 'hiddenSize': 2,
                    'analysisScope': 'combined', 'minInterval': 0,
                    'inputs': [{'source': 'combined', 'target': 'TREND_0', 'field': 'value', 'normalization': 'none'}]}
        trained = createModel(metadata)
        with torch.no_grad():
            for parameter in trained.parameters():
                parameter.zero_()
        model = createInferenceModel({**metadata, 'stateDict': trained.state_dict()})
        def forward(inputData):
            self.assertIsInstance(inputData, np.ndarray)
            return model.forward(inputData).detach().cpu().numpy()
        numpyModel = SimpleNamespace(usesNumpyInput = True, getInputs = model.getInputs,
                                     getNKlines = model.getNKlines, getAnalysisScope = model.getAnalysisScope,
                                     getMinInterval = model.getMinInterval, forward = mock.Mock(side_effect = forward))
        def generate(timestamp, dataRaw, **kwargs):
            value = dataRaw['kline'][timestamp][0]
            if value == -1:
                raise ValueError('missing upstream value')
            return {'value': value}
        settings = configuration(minimum = 0)
        settings['ALIAS_0'] = {'analysisType': 'NNA', 'nnCode': 'MODEL', 'alpha': 0.5, 'beta': 2}
        for candidate in (model, numpyModel):
            with self.subTest(usesNumpyInput = getattr(candidate, 'usesNumpyInput', False)):
                engine = CombinedAnalysis(settings, {}, {'MODEL': candidate}, {'TREND': {'FN_GENERATE': generate}})
                self.assertIsNone(engine.update(0, 0, {'kline': {0: [1]}}, {})['combined_ALIAS_0_NNA'])
                self.assertEqual(engine.update(60, 60, {'kline': {60: [2]}}, {})['combined_ALIAS_0_NNA'], 0)
                with mock.patch('common.market_analysis.combined_analysis.getLogger'):
                    result = engine.update(120, 120, {'kline': {120: [-1]}}, {})
                self.assertIsNone(result['combined_ALIAS_0_NNA'])
                self.assertIsNone(engine.update(180, 180, {'kline': {180: [3]}}, {})['combined_ALIAS_0_NNA'])
                self.assertEqual(engine.update(240, 240, {'kline': {240: [4]}}, {})['combined_ALIAS_0_NNA'], 0)
        self.assertGreaterEqual(numpyModel.forward.call_count, 2)

    def testLegacyIntervalNnaNumpyInputMatchesTorch(self):
        import importlib
        import numpy as np
        import torch
        from common.neural_networks.inference import createModel, createInferenceModel
        module = importlib.import_module('data.common.market-analysis.neural_network_analysis.analysis')
        metadata = {'formatVersion': 1, 'neuralNetworkType': 'MLP', 'nKlines': 2,
                    'hiddenSize': 3, 'device': 'cpu'}
        trained = createModel(metadata)
        with torch.no_grad():
            for parameter in trained.parameters():
                parameter.zero_()
            trained.output.bias.fill_(0.7)
        model = createInferenceModel({**metadata, 'stateDict': trained.state_dict()})
        fields = (module.KLINDEX_OPENPRICE, module.KLINDEX_HIGHPRICE, module.KLINDEX_LOWPRICE,
                  module.KLINDEX_CLOSEPRICE, module.KLINDEX_VOLBASE, module.KLINDEX_VOLBASETAKERBUY)
        def row(values):
            result = [0] * (max(fields) + 1)
            for index, value in zip(fields, values):
                result[index] = value
            return result
        klines = {0: row((10, 13, 9, 12, 4, 2)), 60: row((12, 15, 11, 14, 8, 3))}
        torchForward = mock.Mock(wraps = model.forward)
        numpyForward = mock.Mock(wraps = model.forward)
        torchModel = SimpleNamespace(getInputs = model.getInputs, getNKlines = model.getNKlines,
                                     forward = torchForward, usesNumpyInput = False)
        numpyModel = SimpleNamespace(getInputs = model.getInputs, getNKlines = model.getNKlines,
                                     forward = numpyForward, usesNumpyInput = True)
        torchResults = {0: {'analysisCount': 0}}
        numpyResults = {0: {'analysisCount': 0}}
        for candidate, results in ((torchModel, torchResults), (numpyModel, numpyResults)):
            module.generate(0, 60, klines, {'M': candidate}, 'M', .5, 2, results)
        torchInput = torchForward.call_args.kwargs['inputData']
        numpyInput = numpyForward.call_args.kwargs['inputData']
        self.assertIsInstance(torchInput, torch.Tensor)
        self.assertIsInstance(numpyInput, np.ndarray)
        self.assertEqual(numpyInput.shape, (12,))
        torch.testing.assert_close(torch.from_numpy(numpyInput), torchInput, rtol = 0, atol = 0)
        torch.testing.assert_close(model.forward(torchInput), model.forward(numpyInput), rtol = 0, atol = 0)
        self.assertEqual(numpyResults[60]['NNA'], torchResults[60]['NNA'])
        self.assertGreater(numpyResults[60]['NNA'], 0)
