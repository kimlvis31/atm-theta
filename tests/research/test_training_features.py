"""Training inputs against real common aggregators, indicators and scheduling."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from common import auxiliaries
from common.market_analysis import analyzers
from common.market_analysis.configuration import decodeConfiguration
from common.market_data.aggregators import aggregator_kline
from common.neural_networks.features import buildInputTensor
from common.neural_networks.inference import createModel
from research.core.training.feature_data import TrainingFeatureData


_PROJECT = Path(__file__).resolve().parents[2]
_BEGIN = 1767225600
_PRECISIONS = {'price': 1, 'quantity': 3, 'quote': 8}


def rows(count = 40):
    """The formatted candle fixture used by the offline simulator replay."""
    result = {}
    for index in range(count):
        phase = index % 20
        price = 100 + (phase if phase <= 10 else 20 - phase) * .5
        timestamp = _BEGIN + index * 60
        result[timestamp] = (timestamp, timestamp + 59, price, price + .4, price - .4,
                             price + (.1 if phase < 10 else -.1), 10, 20., 20 * price,
                             10., 10 * price, True, 0)
    return result


def spec(source = 'raw', target = 'kline', field = 'CLOSEPRICE', normalization = 'none', **extra):
    return dict(source = source, target = target, field = field, normalization = normalization, **extra)


def metadata(inputs, length = 3, scope = 'combined'):
    return {'formatVersion': 2, 'analysisScope': scope, 'nKlines': length,
            'inputs': inputs, 'neuralNetworkCode': 'OUTPUT'}


def configuration(interval = 1):
    source = json.loads((_PROJECT / 'scripts/research/simulation/example.json').read_text(encoding = 'utf-8'))
    settings = source['currencyAnalysisConfigurations']['SMA20']['0']
    settings['SMA_0_NSamples'] = 3
    return {interval: settings}


class TrainingFeatureTests(unittest.TestCase):
    def testCombinedTrainingJobWithActiveCandleAndIndicator(self):
        from safetensors.torch import save
        from common.neural_networks import model_store
        from research.core.cli import training_input
        from research.core.training import safetensors_training
        from test_safetensors_training import jobsFor
        from test_training_input import example

        def generate(timestamp, dataRaw, dataAggregated, dataCombined):
            return {'value': next(reversed(dataRaw['kline'].values()))[5]}
        analyzers.registerCombinedAnalysisModule(SimpleNamespace(
            ANALYSIS_SCOPE = 'combined', ANALYSIS_CODE = 'TRAINJOB', generate = generate))
        self.addCleanup(analyzers.COMBINED_ANALYSES.pop, 'TRAINJOB')
        config = configuration()
        config['combined'] = {'JOB_0': {'analysisType': 'TRAINJOB', 'minInterval': 90,
                              'dependencies': [{'source': 'raw', 'target': 'kline', 'referenceLength': 1}]}}
        settings = dict(example(), neuralNetworkCode = 'SOURCE', outputNeuralNetworkCode = 'OUTPUT',
                        analysisConfig = json.loads(json.dumps(config)), nEpochs = 1, batchSize = 8,
                        targetRange = [_BEGIN, _BEGIN + 119*60])
        settings = training_input.validate(training_input.validate(settings, requireControlKey = False))
        specs = [spec(normalization = 'minmax'), spec('aggregated', intervalID = 1),
                 spec('analysis', 'SMA_0', 'SMA', intervalID = 1), spec('combined', 'JOB_0', 'value')]
        info = dict(metadata(specs), neuralNetworkCode = 'SOURCE', device = 'cpu',
                    neuralNetworkType = 'MLP', hiddenSize = 4, minInterval = 120)
        def checkpoint(model, info):
            return model_store._decodeInferenceData(
                save(model.state_dict(), metadata = {'metadata': json.dumps(info)}), info['neuralNetworkCode'])
        source = checkpoint(createModel(info), info)
        jobs = jobsFor()
        jobs._ResearchJobs__currencies['BTCUSDT']['precisions'] = _PRECISIONS.copy()
        saved = []
        def publish(project, code, meta, model, overwrite):
            self.assertFalse(overwrite)
            saved.append(checkpoint(model, meta))
            return saved[-1]
        with mock.patch.object(model_store, 'loadModelDescriptions', return_value = {}), \
             mock.patch.object(Path, 'exists', return_value = False), \
             mock.patch.object(safetensors_training, 'loadInferenceData', return_value = source), \
             mock.patch.object(safetensors_training, 'saveInferenceModel', side_effect = publish):
            response = jobs._ResearchJobs__far_runTraining('MAIN', 1, **settings)
            self.assertTrue(response['result'], response)
            jobs._ResearchJobs__processNeuralNetworks()
            rid = jobs._ResearchJobs__neuralNetwork_currentProcessInternalData['klineFetchRequestRID']
            jobs._ResearchJobs__farr_onKlineFetchRequestResponse('DATAMANAGER', rid,
                {'result': 'SDF', 'data': list(rows(120).values())})
            for _ in range(200):
                jobs._ResearchJobs__processNeuralNetworks()
                if jobs._ResearchJobs__neuralNetwork_currentProcessCode is None:
                    break
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]['inputs'], specs)
        self.assertEqual(saved[0]['minInterval'], 120)
        self.assertEqual(saved[0]['analysisScope'], 'combined')

    def testRepeatedConfigurationDecodeAcceptsIntegerIntervalKeys(self):
        config = {str(key): value for key, value in configuration().items()}
        decoded = decodeConfiguration(decodeConfiguration(config))
        self.assertEqual(tuple(decoded), (1,))
        inputs = [spec('analysis', 'SMA_0', 'SMA', intervalID = 1)]
        features = TrainingFeatureData(metadata(inputs), rows(), decoded, precisions = _PRECISIONS)
        self.assertIsNotNone(features.build(_BEGIN + 13 * 60))

    def testRawColumnsUseIdenticalNormalizationAndOnlySkipMissingWindow(self):
        candles = rows(12)
        inputs = [spec(normalization = mode) for mode in ('none', 'minmax', 'zscore', 'maxabs')]
        candles[_BEGIN + 3 * 60] = (*candles[_BEGIN + 3 * 60][:5], None, *candles[_BEGIN + 3 * 60][6:])
        features = TrainingFeatureData(metadata(inputs), {ts: row[:11] for ts, row in candles.items()})
        for index in range(12):
            now = _BEGIN + index * 60
            expected = buildInputTensor(inputs, 3, now, {'kline': candles}, {})
            actual = features.build(now)
            if expected is None:
                self.assertIsNone(actual)
            else:
                self.assertEqual(actual.device.type, 'cpu')
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, expected, rtol = 0, atol = 0)
        self.assertIsNone(features.build(_BEGIN + 4 * 60))
        self.assertIsNotNone(features.build(_BEGIN + 6 * 60))

    def testMixedIntervalsAndSMAIncludeActiveCandleAndMatchSharedReplay(self):
        candles = rows(40)
        inputs = [spec(), spec('aggregated', intervalID = 1),
                  spec('analysis', 'SMA_0', 'SMA', intervalID = 1, normalization = 'minmax')]
        config = configuration()
        features = TrainingFeatureData(metadata(inputs), candles, config, precisions = _PRECISIONS)
        raw, aggregate, closed, indicators = {'kline': {}}, {}, {}, {}
        parameters, invalid = analyzers.constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration(config[1])
        self.assertFalse(invalid)
        for now, row in candles.items():
            raw['kline'][now] = row
            tick = auxiliaries.getNextIntervalTickTimestamp(1, now, nTicks = 0)
            aggregator_kline(raw['kline'], aggregate, closed, now, tick, 1, _PRECISIONS)
            analyzers.analysisGenerator('SMA', intervalID = 1, timestamp = tick,
                klines = aggregate, precisions = _PRECISIONS, analysisResults = indicators,
                **parameters['SMA_0'])
            expected = buildInputTensor(inputs, 3, now, raw, {1: {'kline': aggregate, 'SMA_0': indicators}})
            actual = features.build(now)
            if expected is None:
                self.assertIsNone(actual)
            else:
                torch.testing.assert_close(actual, expected, rtol = 0, atol = 0)
                self.assertEqual(float(actual[-1, 1]), float(torch.tensor(row[5], dtype = torch.float32)))
        # Rewinding must reconstruct the active bar, not retain its later close.
        rewind = _BEGIN + 13 * 60
        fresh = TrainingFeatureData(metadata(inputs), {ts: row for ts, row in candles.items() if ts <= rewind},
                                    config, precisions = _PRECISIONS)
        torch.testing.assert_close(features.build(rewind), fresh.build(rewind), rtol = 0, atol = 0)

    def testNestedCombinedReplaysDeadlineUsingOnlyAvailableMinute(self):
        calls = []
        def generate(timestamp, dataRaw, dataAggregated, dataCombined, offset = 0):
            calls.append((timestamp, tuple(dataRaw.get('kline', {}))))
            if dataCombined:
                return {'value': next(reversed(dataCombined['TRAINA_0'].values()))['value'] + offset}
            return {'value': next(reversed(dataRaw['kline'].values()))[5] + offset}
        plugin = SimpleNamespace(ANALYSIS_SCOPE = 'combined', ANALYSIS_CODE = 'TRAINFIXTURE', generate = generate)
        analyzers.registerCombinedAnalysisModule(plugin)
        self.addCleanup(analyzers.COMBINED_ANALYSES.pop, 'TRAINFIXTURE')
        dependency = lambda source, target: dict(source = source, target = target, referenceLength = 1)
        combined = {'TRAINA_0': {'analysisType': 'TRAINFIXTURE', 'minInterval': 90,
                                'dependencies': [dependency('raw', 'kline')], 'params': {'offset': 1}},
                    'TRAINB_0': {'analysisType': 'TRAINFIXTURE', 'minInterval': 0,
                                'dependencies': [dependency('combined', 'TRAINA_0')], 'params': {'offset': 2}}}
        inputs = [spec('combined', 'TRAINB_0', 'value')]
        candles = rows(10)
        features = TrainingFeatureData(metadata(inputs), candles, {0: configuration(0)[0], 'combined': combined})
        raw, expectedHistory = {'kline': {}}, {}
        # At 90-second spacing, each odd deadline uses the previous minute's
        # snapshot; exact minute deadlines use the newly arrived minute.
        executions = {0: (60, 0), 2: (150, 1), 3: (240, 3), 5: (330, 4),
                      6: (420, 6), 8: (510, 7), 9: (600, 9)}
        for index, (now, row) in enumerate(candles.items()):
            raw['kline'][now] = row
            if index in executions:
                execution, minute = executions[index]
                expectedHistory[_BEGIN + execution] = {'value': candles[_BEGIN + minute * 60][5] + 3}
            expected = buildInputTensor(inputs, 3, now, raw, {}, {'TRAINB_0': expectedHistory})
            actual = features.build(now)
            if expected is None:
                self.assertIsNone(actual)
            else:
                torch.testing.assert_close(actual, expected, rtol = 0, atol = 0)
        self.assertTrue(any(ts % 60 == 30 for ts in expectedHistory))
        self.assertTrue(all(all(key <= timestamp for key in keys) for timestamp, keys in calls))

    def testUnavailableInputsAndMissingPrecisionFailWithCause(self):
        with self.assertRaisesRegex(ValueError, 'missing target: depth'):
            TrainingFeatureData(metadata([spec(target = 'depth', field = 'BIDS0')]), rows())
        with self.assertRaisesRegex(ValueError, 'actual symbol precisions'):
            TrainingFeatureData(metadata([spec('aggregated', intervalID = 1)]), rows())
        with self.assertRaisesRegex(ValueError, 'Missing training interval analysis'):
            TrainingFeatureData(metadata([spec('analysis', 'SMA_0', 'SMA', intervalID = 1)]), rows())
        config = configuration(0)
        config[0].update(WOI_Master = True, WOI_0_LineActive = True, WOI_0_NSamples = 3)
        with self.assertRaisesRegex(ValueError, 'requires depth'):
            TrainingFeatureData(metadata([spec('analysis', 'WOI_0', 'WOI', intervalID = 0)]), rows(), config,
                                precisions = _PRECISIONS)

    def testNNAUsesFrozenCPUModelAndRejectsTrainingModelReference(self):
        inputs = [spec('analysis', 'NNA_0', 'NNA', intervalID = 0)]
        config = configuration(0)
        config[0].update(NNA_Master = True, NNA_0_LineActive = True,
                         NNA_0_NeuralNetworkCode = 'DEPENDENCY', NNA_0_Alpha = .5, NNA_0_Beta = 2)
        data = dict(metadata([spec()], length = 2, scope = 'interval'), neuralNetworkType = 'MLP',
                    hiddenSize = 2, device = 'cpu', neuralNetworkCode = 'DEPENDENCY')
        data['stateDict'] = createModel(data).state_dict()
        with mock.patch('common.neural_networks.model_store.loadInferenceData', return_value = data):
            features = TrainingFeatureData(metadata(inputs), rows(), config, precisions = _PRECISIONS,
                                           path_project = str(_PROJECT), sourceCode = 'SOURCE')
        self.assertIsNotNone(features.build(_BEGIN + 6 * 60))
        self.assertEqual(features._models['DEPENDENCY'].getDevice(), 'cpu')
        for code in ('SOURCE', 'OUTPUT'):
            config[0]['NNA_0_NeuralNetworkCode'] = code
            with self.assertRaisesRegex(ValueError, 'source or output model'):
                TrainingFeatureData(metadata(inputs), rows(), config, precisions = _PRECISIONS,
                                    path_project = str(_PROJECT), sourceCode = 'SOURCE')
