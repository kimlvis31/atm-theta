import importlib
import math
from pathlib import Path
import unittest
from unittest import mock

import torch

from research.core.simulation.gpu.analysis import AnalysisCache, precompute_nna, precompute_ivp_hybrid


PROJECT = Path(__file__).resolve().parents[2]
PRECISIONS = {'price': 5, 'quantity': 4, 'quote': 5}


class StreamingEligibilityTests(unittest.TestCase):
    def test_supported_indicators_and_unknown_sources(self):
        from research.core.simulation.gpu.streaming import supports_streaming
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        supported = {'TEST': (FeatureSpec('value', 0, 'indicator', 'S', 'STS'),)}
        self.assertTrue(supports_streaming(supported))
        self.assertTrue(supports_streaming(supported, models = {'unused': object()}))
        self.assertTrue(supports_streaming({'TEST': (FeatureSpec('value', 0, 'indicator', 'NB0', 'IVP'),)}))
        self.assertFalse(supports_streaming({'TEST': (FeatureSpec('value', 0, 'external', 'value'),)}))


class PipelineRegistryTests(unittest.TestCase):
    def test_trusted_registry_and_active_parameters(self):
        from research.core.simulation.gpu.strategy_registry import load_registry, bind_analysis_features
        registry = load_registry(PROJECT)
        momentum = registry.resolve('example_momentum')
        self.assertEqual(momentum.parameter_names, ('threshold', 'quantity'))
        self.assertEqual(momentum.build(PROJECT).feature_count, 1)
        self.assertEqual(len(registry.resolve('PATHFINDER').parameter_names), 24)
        self.assertEqual(registry.resolve('sma').parameter_names, ('scale',))
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        feature = FeatureSpec('average', 6, 'indicator', 'SMA', 'SMA')
        bound = bind_analysis_features((feature,), {6: {'SMA_0': {'nSamples': 2}}})
        self.assertEqual(dict(bound[0].parameters), {'nSamples': 2})
        with self.assertRaises(ValueError):
            bind_analysis_features((feature,), {6: {'SMA_0': {}, 'SMA_1': {}}})

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_two_hour_closed_pipeline_with_kline_only(self):
        from research.core.simulation.gpu.pipeline import build_analysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from common import constants
        raw = {'kline': marketRows(bars = 361)['kline']}
        features = (FeatureSpec('two_hour_close', constants.KLINE_INTERVAL_ID_2h, 'kline', 5),
                    FeatureSpec('average', constants.KLINE_INTERVAL_ID_2h, 'indicator', 'SMA', 'SMA', (('nSamples', 2),)))
        output = build_analysis({'TEST': raw}, {'TEST': PRECISIONS}, features)
        self.assertEqual(tuple(output.prices.shape), (1, 361, 4))
        self.assertTrue(torch.isnan(output.features[0, :119, 0]).all().item())
        self.assertAlmostEqual(output.features[0, 119, 0].item(), raw['kline'][119 * 60][5])
        self.assertEqual(output.features[0, 119, 0].item(), output.features[0, 238, 0].item())
        changed = {'kline': {key: list(row) for key, row in raw['kline'].items()}}
        changed['kline'][360 * 60][5] *= 2
        second = build_analysis({'TEST': changed}, {'TEST': PRECISIONS}, features)
        torch.testing.assert_close(output.features[:, :360], second.features[:, :360], equal_nan = True)
PACKAGES = {'SMA': 'moving_average_simple', 'EMA': 'moving_average_exponential',
            'WMA': 'moving_average_weighted', 'VOL': 'volume', 'BOL': 'bollinger_band',
            'MST': 'market_sentiment', 'STS': 'short_term_scalar',
            'NES': 'net_execution_strength', 'WOI': 'weighted_order_imbalance', 'MFI': 'money_flow_index',
            'DMIxADX': 'directional_movement_index_average_directional_index',
            'MMACD': 'multi_moving_average_convergence_divergence',
            'PSAR': 'parabolic_stop_and_reverse', 'SWING': 'swing', 'TPD': 'temporal_probability_distribution'}
STS_PARAMS = {'MMACDFast': 3, 'MMACDSlow': 7, 'MMACDSignal': 3, 'DMIxADXNSamples': 5,
              'MFINSamples': 5, 'WOINSamples': 4, 'WOIBaseNSamples': 9,
              'OSCScale': 1., 'WMMACD': 1., 'WMFI': 1., 'WDMIxADX': 1., 'WWOI': 1.}


def marketRows(bars = 160, step = 60, missing = False):
    """Dense CPU rows and timestamps, with realistic CPU market column counts."""
    tables = {name: {} for name in ('kline', 'depth', 'aggTrade', 'metric')}
    for index in range(bars):
        timestamp = index * step
        close = 100 + index * .04 + math.sin(index / 3.) * 3
        tables['kline'][timestamp] = [timestamp, timestamp + step - 1, close - .2, close + 1, close - 1,
                                       close, 10., 7. + index % 9, 700. + index * 2,
                                       3. + index % 4, 300. + index, 1., 0.]
        tables['depth'][timestamp] = [timestamp, timestamp + step - 1,
                                      *(10. + math.sin(index / 5. + level) * 3 + level for level in range(12)), 1., 0.]
        tables['aggTrade'][timestamp] = [timestamp, timestamp + step - 1, 3., 4., 2., 3.,
                                         400. + math.sin(index / 4.) * 100, 350. + math.cos(index / 4.) * 80, 1., 0.]
        tables['metric'][timestamp] = [timestamp, timestamp + step - 1, 1000. + math.sin(index / 7.) * 30,
                                      100000., 1. + math.sin(index / 5.) * .2, 1., 0.]
    if missing:
        for index in (0, 19, 20, 83):
            if index >= bars:
                continue
            for name, column in (('kline', 5), ('depth', 6), ('aggTrade', 6), ('metric', 2)):
                tables[name][index * step][column] = None
        for index in (1, 2, 28, 29):
            if index < bars:
                tables['metric'][index * step][2] = 0.
                tables['metric'][index * step][4] = 0.
        for index, column in ((0, 3), (23, 3), (24, 4)):
            if index < bars:
                tables['kline'][index * step][column] = None
    return tables


def cudaTables(tables, precision = 64):
    dtype = torch.float32 if precision == 32 else torch.float64
    return {name: torch.tensor([[float('nan') if value is None else value for value in row]
                               for row in rows.values()], dtype = dtype, device = 'cuda')
            for name, rows in tables.items()}


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class GPUStreamingAnalysisTests(unittest.TestCase):
    def test_ivp_profile_metadata_and_previews_survive_chunk_boundaries(self):
        from research.core.simulation.gpu.ivp import StreamingIVP
        parameters = {'nSamples': 5, 'gammaFactor': .1, 'deltaFactor': 1.,
                      'prominence': .01, 'distance': 2, 'height': 0.}
        rows = marketRows(bars = 80, missing = True)
        for index, row in enumerate(rows['kline'].values()):
            factor = 1. if index < 18 else 2. if index < 28 else .8 if index < 42 else 1.3
            for column in range(2, 6):
                if row[column] is not None:
                    row[column] *= factor
        tables = cudaTables(rows)
        expected = precompute_ivp_hybrid(tables['kline'], PRECISIONS, parameters, precision = 64)
        stream = StreamingIVP(parameters, PRECISIONS, precision = 64, device = 'cuda', max_bytes = 64 * 1024 * 1024)
        pieces = {name: [] for name in expected}
        start = 0
        for stop in (1, 4, 5, 6, 18, 19, 23, 24, 25, 28, 29, 42, 43, 79, 80):
            chunk = {'kline': tables['kline'][start:stop]}
            state = stream.metadata_state.clone()
            profile = None if stream.previous_profile is None else stream.previous_profile.clone()
            profile_layout = None if stream.profile_metadata is None else stream.profile_metadata.clone()
            tail = None if stream.tail is None else stream.tail.clone()
            preview = stream.advance(chunk, commit = False)
            self.assertEqual(stream.processed, start)
            torch.testing.assert_close(stream.metadata_state, state, rtol = 0, atol = 0, equal_nan = True)
            if profile is not None:
                torch.testing.assert_close(stream.previous_profile, profile, rtol = 0, atol = 0, equal_nan = True)
            else:
                self.assertIsNone(stream.previous_profile)
            if profile_layout is not None:
                torch.testing.assert_close(stream.profile_metadata, profile_layout, rtol = 0, atol = 0, equal_nan = True)
            else:
                self.assertIsNone(stream.profile_metadata)
            if tail is not None:
                torch.testing.assert_close(stream.tail, tail, rtol = 0, atol = 0, equal_nan = True)
            else:
                self.assertIsNone(stream.tail)
            actual = stream.advance(chunk)
            self.assertLessEqual(stream.tail.shape[0], parameters['nSamples'] - 1)
            for name in expected:
                torch.testing.assert_close(preview[name], actual[name], rtol = 0, atol = 0, equal_nan = True)
                pieces[name].append(actual[name])
            start = stop
        for name in expected:
            torch.testing.assert_close(torch.cat(pieces[name]), expected[name], rtol = 0, atol = 0, equal_nan = True)
        self.assertTrue(any(bool(torch.isfinite(vector).any()) for vector in expected.values()))
        # The historical maximum lies far outside the retained raw window.
        self.assertGreater(stream.metadata_state[0].item(), stream.tail[:, 3].max().item())
        self.assertEqual(tuple(stream.metadata_state.shape), (4,))
        self.assertIsNotNone(stream.profile_metadata)

    def test_ivp_continuation_rejects_the_same_invalid_inputs_without_committing(self):
        from research.core.simulation.gpu.ivp import StreamingIVP
        parameters = {'nSamples': 3, 'gammaFactor': .05, 'deltaFactor': 1.,
                      'prominence': .1, 'distance': 5, 'height': .5}
        with self.assertRaises(NotImplementedError):
            StreamingIVP(parameters, PRECISIONS, precision = 32, device = 'cuda', max_bytes = 1024 * 1024)
        tables = cudaTables(marketRows(bars = 8))
        stream = StreamingIVP(parameters, PRECISIONS, precision = 64, device = 'cuda', max_bytes = 1024 * 1024)
        stream.advance({'kline': tables['kline'][:4]})
        before = stream.metadata_state.clone()
        invalid = tables['kline'][4:].clone()
        invalid[0, 4] = invalid[0, 3] + 1
        with self.assertRaisesRegex(ValueError, 'low <= high'):
            stream.advance({'kline': invalid})
        self.assertEqual(stream.processed, 4)
        torch.testing.assert_close(stream.metadata_state, before, rtol = 0, atol = 0, equal_nan = True)

    def test_all_indicator_recurrences_keep_exact_chunk_boundary_state(self):
        from research.core.simulation.gpu.streaming import IndicatorContinuation
        cases = [(code, {'nSamples': 5}) for code in ('SMA', 'EMA', 'WMA', 'MST', 'NES', 'WOI', 'MFI', 'DMIxADX')]
        cases += [(code, {'nSamples': 5, 'MAType': kind, **({'bandWidth': 2.} if code == 'BOL' else {})})
                  for code in ('VOL', 'BOL') for kind in ('SMA', 'WMA', 'EMA')]
        cases += [('STS', STS_PARAMS),
                  ('MMACD', {'signal_nSamples': 4, 'activatedMAs': [3, 5, 8],
                             'activatedMAPairs': [(3, 5), (3, 8), (5, 8)], 'maxMANSamples': 8}),
                  ('PSAR', {'start': .02, 'acceleration': .005, 'maximum': .2}),
                  ('SWING', {'swingRange': .02}),
                  ('TPD', {'viewLength': 4, 'nSamples': 7, 'nSamplesMA': 5})]
        for precision in (32, 64):
            tables = cudaTables(marketRows(bars = 160, missing = True), precision)
            cache = AnalysisCache({0: tables}, PRECISIONS, precision = precision)
            for code, parameters in cases:
                with self.subTest(precision = precision, analysis = code, parameters = parameters):
                    expected = cache.get(0, code, parameters)
                    stream = IndicatorContinuation(code, parameters, PRECISIONS, precision = precision,
                        device = 'cuda', max_bytes = 64 * 1024 * 1024)
                    pieces = {name: [] for name in expected}
                    start = 0
                    for stop in (1, 2, 4, 7, 10, 13, 21, 22, 84, 159, 160):
                        chunk = {name: value[start:stop] for name, value in tables.items()}
                        preview = stream.advance(chunk, commit = False)
                        actual = stream.advance(chunk)
                        for name in expected:
                            torch.testing.assert_close(preview[name], actual[name], rtol = 0, atol = 0, equal_nan = True)
                            pieces[name].append(actual[name])
                        self.assertLessEqual(stream.output_tail.shape[1], stream.lookback)
                        start = stop
                    for name in expected:
                        torch.testing.assert_close(torch.cat(pieces[name]), expected[name], rtol = 0, atol = 0, equal_nan = True)

    def test_forming_and_closed_higher_bars_cross_raw_chunk_boundaries(self):
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.pipeline import build_analysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from common import constants
        interval = constants.KLINE_INTERVAL_ID_5m
        specifications = (
            FeatureSpec('timestamp', 0, 'timestamp', 0, closed = False),
            FeatureSpec('raw_STS', 0, 'indicator', 'S', 'STS', tuple(STS_PARAMS.items())),
            FeatureSpec('closed', interval, 'closed', 0),
            FeatureSpec('closed_MST', interval, 'indicator', 'MST', 'MST', (('nSamples', 3),)),
            FeatureSpec('forming_MST', interval, 'indicator', 'MST', 'MST', (('nSamples', 3),), closed = False),
            FeatureSpec('forming_close', interval, 'kline', 5, closed = False),
            FeatureSpec('closed_MST_duplicate', interval, 'indicator', 'MST', 'MST', (('nSamples', 3),)))
        raw = marketRows(bars = 127, missing = True)
        # Begin inside a higher candle: closed and forming histories have
        # intentionally different first bars in the established pipeline.
        raw = {name: {stamp: row for stamp, row in rows.items() if stamp >= 2 * 60} for name, rows in raw.items()}
        expected = build_analysis({'TEST': raw}, {'TEST': PRECISIONS}, specifications)
        timestamps = tuple(raw['kline'])
        stream = StreamingAnalysis({'TEST': PRECISIONS}, {'TEST': specifications}, include_depth = True)
        actual, prices, depths, start = [], [], [], 0
        for stop in (1, 2, 3, 4, 17, 59, 60, 61, len(timestamps) - 1, len(timestamps)):
            keys = timestamps[start:stop]
            chunk = {name: {stamp: rows[stamp] for stamp in keys} for name, rows in raw.items()}
            prepared = stream.prepare({'TEST': chunk})
            actual.append(prepared.features)
            prices.append(prepared.prices)
            depths.append(prepared.depth)
            start = stop
        torch.testing.assert_close(torch.cat(actual, dim = 1), expected.features, rtol = 0, atol = 0, equal_nan = True)
        torch.testing.assert_close(torch.cat(prices, dim = 1), expected.prices, rtol = 0, atol = 0, equal_nan = True)
        self.assertEqual(torch.cat(depths, dim = 1).shape, (1, len(timestamps), 13))
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            stream.prepare({'TEST': chunk})
        stream.clear()
        self.assertEqual(stream.states, {})


    def test_three_symbol_streams_preserve_exact_results_across_callers_and_row_order(self):
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.pipeline import build_analysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from common import constants
        interval = constants.KLINE_INTERVAL_ID_5m
        specifications = (
            FeatureSpec('STS', 0, 'indicator', 'S', 'STS', tuple(STS_PARAMS.items())),
            FeatureSpec('closed_MST', interval, 'indicator', 'MST', 'MST', (('nSamples', 3),)),
            FeatureSpec('forming_MST', interval, 'indicator', 'MST', 'MST', (('nSamples', 3),), closed=False),
            FeatureSpec('forming_close', interval, 'kline', 5, closed=False))
        raw = marketRows(bars=67, missing=True)
        raw = {name: {stamp: row for stamp, row in rows.items() if stamp >= 120} for name, rows in raw.items()}
        symbols = ('BTCUSDT', 'ETHUSDT', 'XRPUSDT')
        precisions = {symbol: PRECISIONS for symbol in symbols}
        expected = build_analysis({symbol: raw for symbol in symbols}, precisions, specifications)
        expected_features, expected_prices = expected.features.cpu(), expected.prices.cpu()
        stream = StreamingAnalysis(precisions, {symbol: specifications for symbol in symbols}, include_depth=True)
        timestamps, pieces, prices, start = tuple(raw['kline']), [], [], 0
        try:
            for stop in (1, 3, 4, 19, 64, 65):
                keys = timestamps[start:stop]
                chunk = {symbol: {name: {stamp: rows[stamp] for stamp in reversed(keys)}
                                 for name, rows in raw.items()} for symbol in symbols}
                caller = torch.cuda.Stream()
                with torch.cuda.stream(caller):
                    prepared = stream.prepare(chunk)
                    pieces.append(prepared.features.cpu())
                    prices.append(prepared.prices.cpu())
                start = stop
            self.assertEqual(len({worker.cuda_stream for worker in stream._streams.values()}), 3)
            torch.testing.assert_close(torch.cat(pieces, dim=1), expected_features, rtol=0, atol=0, equal_nan=True)
            torch.testing.assert_close(torch.cat(prices, dim=1), expected_prices, rtol=0, atol=0, equal_nan=True)
        finally:
            stream.clear()


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA device is required; no CPU fallback')
class GPUAnalysisTests(unittest.TestCase):
    def compare(self, code, params, *, precision = 64, missing = False, intervalID = 0):
        step = 60 if intervalID == 0 else 180
        rows = marketRows(step = step, missing = missing)
        # API examples: per-interval kline [160,13], depth [160,16],
        # aggTrade [160,10], metric [160,7], all contiguous CUDA tensors.
        tables = cudaTables(rows, precision)
        cache = AnalysisCache({intervalID: tables}, PRECISIONS, precision = precision)
        actual = cache.get(intervalID, code, params)
        module = importlib.import_module('data.common.market-analysis.' + PACKAGES[code] + '.analysis')
        expected = {}
        for timestamp in rows['kline']:
            module.generate(intervalID = intervalID, precisions = PRECISIONS, timestamp = timestamp,
                            klines = rows['kline'], depths = rows['depth'], aggTrades = rows['aggTrade'],
                            metrics = rows['metric'], analysisResults = expected, **params)
        for field, result in actual.items():
            values = []
            for record in expected.values():
                if field in ('BOLLOW', 'BOLHIGH'):
                    band = record['BOL']
                    value = None if band is None else band[0 if field == 'BOLLOW' else 1]
                elif code == 'SWING':
                    value = module.linearize(intervalID, 'SWING', record)[f'{intervalID}_SWING_{field}']
                else:
                    value = record[field]
                values.append(float('nan') if value is None else value)
            with self.subTest(code = code, field = field, precision = precision, missing = missing, interval = intervalID):
                self.assertTrue(result.is_cuda)
                self.assertTrue(result.is_contiguous())
                self.assertEqual(result.shape, (160,))
                self.assertEqual(result.dtype, torch.float64 if precision == 64 else torch.float32)
                torch.testing.assert_close(result.cpu().double(), torch.tensor(values, dtype = torch.float64),
                                           equal_nan = True, rtol = 1.e-9 if precision == 64 else .002,
                                           atol = 1.e-8 if precision == 64 else .002)
        return cache, actual

    def testMovingAveragesVolumesAndBandsMatchCPUWarmupRecurrenceAndMissingValues(self):
        for precision in (64, 32):
            for missing in (False, True):
                for interval in (0, 1):
                    for code in ('SMA', 'EMA', 'WMA'):
                        self.compare(code, {'nSamples': 5}, precision = precision, missing = missing, intervalID = interval)
                    for kind in ('SMA', 'EMA', 'WMA'):
                        self.compare('VOL', {'nSamples': 5, 'MAType': kind}, precision = precision, missing = missing, intervalID = interval)
                        self.compare('BOL', {'nSamples': 5, 'MAType': kind, 'bandWidth': 2.}, precision = precision, missing = missing, intervalID = interval)

    def testExecutionImbalanceAndMoneyFlowMatchCPU(self):
        for code in ('NES', 'WOI', 'MFI'):
            for missing in (False, True):
                self.compare(code, {'nSamples': 5}, missing = missing)

    def testDirectionalMultipleMAsParabolicAndSwingMatchCPU(self):
        cases = [('DMIxADX', {'nSamples': 5}),
                 ('MMACD', {'signal_nSamples': 4, 'activatedMAs': [3, 5, 8],
                            'activatedMAPairs': [(3, 5), (3, 8), (5, 8)], 'maxMANSamples': 8}),
                 ('PSAR', {'start': .02, 'acceleration': .005, 'maximum': .2}),
                 ('SWING', {'swingRange': .02}),
                 ('TPD', {'viewLength': 4, 'nSamples': 7, 'nSamplesMA': 5})]
        for code, params in cases:
            for missing in (False, True):
                self.compare(code, params, missing = missing)

    def testLocalPathfinderMarketSentimentAndScalarMatchCPU(self):
        for code in ('MST', 'STS'):
            path = PROJECT / 'sys/data/common/market-analysis' / PACKAGES[code] / 'analysis.cu'
            if not path.is_file():
                self.skipTest('Local PATHFINDER analysis source is not distributed: ' + code)
        for code, params in (('MST', {'nSamples': 5}), ('STS', STS_PARAMS)):
            for precision in (64, 32):
                for missing in (False, True):
                    self.compare(code, params, precision = precision, missing = missing)

    def testCacheSharesHistoriesAcrossCandidatePeriodsAndEvictsLeastRecentEntry(self):
        tables = cudaTables(marketRows(24))
        size = 24 * 8
        cache = AnalysisCache({0: tables, 1: tables}, PRECISIONS, precision = 64, max_bytes = size * 2, max_entries = 2)
        first = cache.get(0, 'SMA', {'nSamples': 3})
        second = cache.get(0, 'SMA', {'nSamples': 4})
        shared = cache.get(0, 'SMA', {'nSamples': 3, 'lineIndex': 9, 'analysisCode': 'SMA_9'})
        self.assertIs(first, shared)
        # Different scoring periods are views of the same cached full history.
        self.assertEqual(first['SMA'][5:].untyped_storage().data_ptr(), shared['SMA'][10:].untyped_storage().data_ptr())
        cache.get(1, 'SMA', {'nSamples': 3})
        self.assertEqual(len(cache), 2)
        self.assertEqual(cache.nbytes, size * 2)
        self.assertIs(first, cache.get(0, 'SMA', {'nSamples': 3}))
        self.assertIsNot(second, cache.get(0, 'SMA', {'nSamples': 4}))
        with self.assertRaisesRegex(ValueError, 'exceeding max_bytes'):
            cache.get(0, 'VOL', {'nSamples': 3, 'MAType': 'SMA'})
        cache.clear()
        self.assertEqual(cache.nbytes, 0)
        self.assertEqual(len(cache), 0)

    def testBoundedNNAUsesExistingCUDAForwardWithSameWeightsAndCPUFeatureInputs(self):
        from common.neural_networks.features import buildInputTensor, evaluateNNA
        from common.neural_networks.inference import createModel, createInferenceModel
        inputs = [{'source': 'raw', 'target': 'kline', 'field': field, 'normalization': normalization}
                  for field, normalization in (('CLOSEPRICE', 'none'), ('HIGHPRICE', 'minmax'),
                                               ('LOWPRICE', 'zscore'), ('VOLBASE', 'maxabs'))]
        rows = marketRows(60, missing = True)
        features = cudaTables(rows)['kline'][:, [5, 3, 4, 7]].contiguous()
        window, batch = 4, 7
        # Scratch cap permits exactly seven [K,F] float32 inputs, validity flags
        # and scalar predictions. The entire [T,K,F] window tensor is never built.
        cap = batch * (window * len(inputs) * 4 + 1 + 4)
        for network in ('MLP', 'CNN', 'RNN'):
            metadata = {'formatVersion': 2, 'neuralNetworkType': network, 'analysisScope': 'interval',
                        'nKlines': window, 'hiddenSize': 5, 'inputs': inputs, 'device': 'cpu'}
            initialized = createModel(metadata)
            with torch.no_grad():
                for index, value in enumerate(initialized.parameters()):
                    value.copy_(torch.linspace(-.08 + index * .01, .09 + index * .01, value.numel()).reshape_as(value))
            data = dict(metadata, stateDict = initialized.state_dict())
            cpu = createInferenceModel(data, device = 'cpu')
            gpu = createInferenceModel(data, device = 'cuda')
            expectedInputs = [buildInputTensor(inputs, window, timestamp, rows, {})
                              for timestamp in rows['kline']]
            position = [window - 1]
            original = gpu.forward
            def forward(inputData):
                self.assertTrue(inputData.is_cuda)
                self.assertLessEqual(inputData.shape[0], batch)
                for local in range(inputData.shape[0]):
                    expected = expectedInputs[position[0] + local]
                    expected = torch.zeros((window, len(inputs))) if expected is None else expected
                    torch.testing.assert_close(inputData[local].cpu(), expected, rtol = 1.e-6, atol = 1.e-6)
                position[0] += inputData.shape[0]
                return original(inputData = inputData)
            with self.subTest(network = network), mock.patch.object(gpu, 'forward', side_effect = forward) as called:
                actual = precompute_nna(gpu, features, alpha = .5, beta = 2, precision = 64,
                                        batch_size = 99, max_batch_bytes = cap)['NNA']
                self.assertEqual(called.call_count, math.ceil((features.shape[0] - window + 1) / batch))
                expected = [evaluateNNA(cpu, timestamp, rows, {}, {}, .5, 2) for timestamp in rows['kline']]
                torch.testing.assert_close(actual.cpu(), torch.tensor([float('nan') if value is None else value
                                                                       for value in expected], dtype = torch.float64),
                                           equal_nan = True, rtol = 0, atol = 2.e-5)
            with self.assertRaisesRegex(ValueError, 'max_batch_bytes'):
                precompute_nna(gpu, features, max_batch_bytes = 1)
            with self.assertRaisesRegex(ValueError, 'max_output_bytes'):
                precompute_nna(gpu, features, max_output_bytes = 1)
            with self.assertRaisesRegex(ValueError, 'already be on CUDA'):
                precompute_nna(cpu, features)

    def testUnsupportedCalculationsParametersShapesAndInputMutationFailExplicitly(self):
        tables = cudaTables(marketRows(12))
        cache = AnalysisCache({0: tables}, PRECISIONS, precision = 64)
        for code in ('NNA', 'unknown'):
            with self.assertRaisesRegex(NotImplementedError, 'not supported'):
                cache.get(0, code, {})
        with self.assertRaisesRegex(ValueError, 'IVP requires exactly'):
            cache.get(0, 'IVP', {})
        for params in ({'nSamples': 1}, {'nSamples': 2.5}, {'nSamples': True}, {'nSamples': 5, 'extra': 1}):
            with self.assertRaises(ValueError):
                cache.get(0, 'SMA', params)
        with self.assertRaisesRegex(ValueError, 'MAType'):
            cache.get(0, 'BOL', {'nSamples': 3, 'MAType': 'unknown', 'bandWidth': 2.})
        with self.assertRaisesRegex(ValueError, 'requires the depth'):
            AnalysisCache({0: {'kline': tables['kline']}}, PRECISIONS, precision = 64).get(0, 'WOI', {'nSamples': 3})
        with self.assertRaisesRegex(ValueError, 'aligned'):
            AnalysisCache({0: {'kline': tables['kline'], 'depth': tables['depth'][:-1]}}, PRECISIONS, precision = 64)
        with self.assertRaisesRegex(ValueError, 'CPU market columns'):
            AnalysisCache({0: {'kline': tables['kline'][:, :4]}}, PRECISIONS, precision = 64)
        with self.assertRaisesRegex(ValueError, 'CUDA tensors'):
            AnalysisCache({0: {'kline': tables['kline'].cpu()}}, PRECISIONS, precision = 64)
        tables['kline'][0, 5] += 1
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            cache.get(0, 'SMA', {'nSamples': 3})

    def testExplicitIVPHybridMatchesCPUProfilesRebinningScipyPeaksAndMissingBoundaries(self):
        import numpy as np
        from research.core.simulation.gpu import ivp
        module = importlib.import_module('data.common.market-analysis.interpreted_volume_profile.analysis')
        params = {'nSamples': 5, 'gammaFactor': .05, 'deltaFactor': 1., 'prominence': .1, 'distance': 5, 'height': .5}
        for missing in (False, True):
            tables = marketRows(72, missing = missing)
            for index, row in enumerate(tables['kline'].values()):
                factor = .82 if index < 18 else 1.2 if index < 36 else 2.4 if index < 54 else .6
                for column in (2, 3, 4, 5):
                    if row[column] is not None:
                        row[column] *= factor
                if missing and index in (6, 7, 28):
                    row[7] = None
            klines = cudaTables(tables)['kline']
            records, expected, position, divisions = {}, [], [0], set()
            expectedProfileCalls = [0]
            def advance(index):
                while position[0] <= index:
                    timestamp = position[0] * 60
                    module.generate(0, PRECISIONS, timestamp, tables['kline'], analysisResults = records, **params)
                    result = records[timestamp]
                    expected.append(result['volumePriceLevelProfile_NearBoundaries'])
                    if result['volumePriceLevelProfile'] is not None:
                        expectedProfileCalls[0] += 1
                    if result['divisionHeight'] is not None:
                        divisions.add(result['divisionHeight'])
                    if len(records) > 2:
                        del records[min(records)]
                    position[0] += 1
                return records[index * 60]
            originalCompile = ivp.compile_kernel
            profileCalls = [0]
            def compileProfile(source, name, *, device):
                original = originalCompile(source, name, device = device)
                if name != 'update_ivp_profile':
                    return original
                def launch(grid, block, args):
                    original(grid, block, args)
                    profileCalls[0] += 1
                    record = advance(args[3].value)
                    profile = record['volumePriceLevelProfile']
                    torch.testing.assert_close(args[2].cpu(), torch.from_numpy(profile), rtol = 1.e-12, atol = 1.e-10)
                return launch
            with self.subTest(missing = missing), mock.patch.object(ivp, 'compile_kernel', side_effect = compileProfile):
                actual = precompute_ivp_hybrid(klines, PRECISIONS, params, precision = 64)
            advance(klines.shape[0] - 1)
            self.assertGreater(profileCalls[0], 0)
            self.assertEqual(profileCalls[0], expectedProfileCalls[0])
            self.assertLessEqual(profileCalls[0], len(tables['kline']) - params['nSamples'] + 1)
            self.assertGreater(len(divisions), 2)
            self.assertTrue(any(any(value is not None for value in row) for row in expected))
            for index, (name, values) in enumerate(actual.items()):
                self.assertEqual(name, 'NB' + str(index))
                desired = torch.tensor([float('nan') if row[index] is None else row[index] for row in expected], dtype = torch.float64)
                torch.testing.assert_close(values.cpu(), desired, rtol = 0, atol = 0, equal_nan = True)
            self.assertTrue(np.isnan(actual['NB0'].cpu().numpy()[:params['nSamples'] - 1]).all())

    def testIVPHybridPreservesZeroProfileNaNsAndNativeCPUDomainErrors(self):
        module = importlib.import_module('data.common.market-analysis.interpreted_volume_profile.analysis')
        params = {'nSamples': 3, 'gammaFactor': .05, 'deltaFactor': 1., 'prominence': .1, 'distance': 5, 'height': .5}
        def cpu(tables):
            records = {}
            for timestamp in tables['kline']:
                module.generate(0, PRECISIONS, timestamp, tables['kline'], analysisResults = records, **params)
            return records
        zero = marketRows(8)
        for row in zero['kline'].values():
            row[7] = 0.
        self.assertTrue(all(all(value is None for value in record['volumePriceLevelProfile_NearBoundaries'])
                            for record in cpu(zero).values()))
        self.assertTrue(all(bool(torch.isnan(values).all()) for values in
                            precompute_ivp_hybrid(cudaTables(zero)['kline'], PRECISIONS, params, precision = 64).values()))
        invalid = marketRows(8)
        for row in invalid['kline'].values():
            for column in (2, 3, 4, 5):
                row[column] = 0.
        for run in (lambda: cpu(invalid),
                    lambda: precompute_ivp_hybrid(cudaTables(invalid)['kline'], PRECISIONS, params, precision = 64)):
            with self.assertRaises(ValueError):
                run()
        absentOpen = marketRows(8)
        for row in absentOpen['kline'].values():
            row[2] = None
        for run in (lambda: cpu(absentOpen),
                    lambda: precompute_ivp_hybrid(cudaTables(absentOpen)['kline'], PRECISIONS, params, precision = 64)):
            with self.assertRaises(TypeError):
                run()
        klines = cudaTables(zero)['kline']
        with self.assertRaisesRegex(NotImplementedError, 'precision=64 only'):
            precompute_ivp_hybrid(klines, PRECISIONS, params, precision = 32)
        with self.assertRaisesRegex(ValueError, 'max_profile_bytes'):
            precompute_ivp_hybrid(klines, PRECISIONS, params, precision = 64, max_profile_bytes = 1)
        with self.assertRaisesRegex(ValueError, 'max_output_bytes'):
            precompute_ivp_hybrid(klines, PRECISIONS, params, precision = 64, max_output_bytes = 1)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class CausalMixedNNATests(unittest.TestCase):
    def testMixedTimeframeWindowsIncludeCurrentBarWithoutFutureRows(self):
        from common.market_data import aggregators
        from common import auxiliaries
        from common.neural_networks.features import buildInputTensor
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.nna import market_windows
        inputs = [
            {'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'none'},
            {'source': 'aggregated', 'target': 'kline', 'field': 'HIGHPRICE', 'intervalID': 1, 'normalization': 'none'},
            {'source': 'aggregated', 'target': 'kline', 'field': 'VOLBASE', 'intervalID': 2, 'normalization': 'none'}]
        class Model:
            def getInputs(self): return inputs
            def getNKlines(self): return 3
        raw = marketRows(24)
        context = prepare_market({'BTCUSDT': raw}, {'BTCUSDT': PRECISIONS},
            (FeatureSpec('time', 0, 'timestamp', 0, closed = False),), models = {'model': Model()})
        aggregated = {interval: {'kline': {}} for interval in (1, 2)}
        closed = {interval: {} for interval in (1, 2)}
        try:
            for index, timestamp in enumerate(raw['kline']):
                for interval in (1, 2):
                    opening = auxiliaries.getNextIntervalTickTimestamp(interval, timestamp, nTicks = 0)
                    aggregators.aggregator_kline(raw['kline'], aggregated[interval]['kline'], closed[interval],
                                                 timestamp, opening, interval, PRECISIONS)
                actual = market_windows(context, 'BTCUSDT', Model(), [index])[0]
                expected = buildInputTensor(inputs, 3, timestamp, raw, aggregated)
                if expected is None:
                    self.assertFalse(bool(torch.isfinite(actual).all()))
                else:
                    torch.testing.assert_close(actual.cpu().float(), expected, rtol = 0, atol = 0)
            before = market_windows(context, 'BTCUSDT', Model(), [12]).clone()
            context.states['BTCUSDT']['tensors']['kline'][20:, 3] = 1.e12
            after = market_windows(context, 'BTCUSDT', Model(), [12])
            torch.testing.assert_close(before, after, equal_nan = True, rtol = 0, atol = 0)
        finally:
            context.clear()

    def testNNAScoresAreConnectedToOrdinaryPipelineAndPreserveMissing(self):
        from research.core.simulation.gpu.pipeline import build_analysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        class Model:
            def getInputs(self):
                return [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'minmax'},
                        {'source': 'aggregated', 'target': 'kline', 'field': 'HIGHPRICE', 'intervalID': 1, 'normalization': 'minmax'}]
            def getNKlines(self): return 2
            def getDevice(self): return 'cuda'
            def forward(self, inputData):
                return torch.sigmoid(inputData.mean(dim = (1, 2)))[:, None]
        raw = marketRows(15)
        feature = FeatureSpec('score', 0, 'indicator', 'NNA', 'NNA',
                              (('nnCode', 'saved'), ('alpha', .5), ('beta', 2)), closed = False)
        result = build_analysis({'BTCUSDT': raw}, {'BTCUSDT': PRECISIONS}, (feature,), models = {'saved': Model()})
        self.assertTrue(bool(torch.isnan(result.features[0, :3, 0]).all()))
        self.assertTrue(bool(torch.isfinite(result.features[0, 3:, 0]).all()))
        raw['kline'][600][5] = None
        result = build_analysis({'BTCUSDT': raw}, {'BTCUSDT': PRECISIONS}, (feature,), models = {'saved': Model()})
        self.assertTrue(bool(torch.isnan(result.features[0, 10:12, 0]).all()))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class NNAIndicatorInputTests(unittest.TestCase):
    def testFormingIndicatorsMatchOriginalCPUInputsAndInferenceAtEveryMinute(self):
        from common import auxiliaries
        from common.market_data import aggregators
        from common.neural_networks.features import buildInputTensor, evaluateNNA
        from common.neural_networks.inference import createModel, createInferenceModel
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.nna import precompute_market_nna
        inputs = [
            {'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'minmax'},
            {'source': 'analysis', 'target': 'EMA_0', 'field': 'EMA', 'intervalID': 1, 'normalization': 'zscore'},
            {'source': 'analysis', 'target': 'SMA_0', 'field': 'SMA', 'intervalID': 2, 'normalization': 'maxabs'}]
        metadata = {'formatVersion': 2, 'neuralNetworkType': 'MLP', 'analysisScope': 'combined',
                    'nKlines': 3, 'hiddenSize': 5, 'inputs': inputs, 'device': 'cpu'}
        initialized = createModel(metadata)
        with torch.no_grad():
            for index, parameter in enumerate(initialized.parameters()):
                parameter.fill_(.01 * (index + 1))
        metadata['stateDict'] = initialized.state_dict()
        cpu = createInferenceModel(metadata, device = 'cpu')
        gpu = createInferenceModel(metadata, device = 'cuda')
        raw = marketRows(36)
        raw['kline'][27 * 60][5] = None
        indicators = {1: ('EMA', 'EMA_0', importlib.import_module('data.common.market-analysis.moving_average_exponential.analysis')),
                      2: ('SMA', 'SMA_0', importlib.import_module('data.common.market-analysis.moving_average_simple.analysis'))}
        aggregated = {interval: {'kline': {}, code: {}} for interval, (_, code, _) in indicators.items()}
        closed = {interval: {} for interval in indicators}
        expected_windows, expected_scores = [], []
        for timestamp in raw['kline']:
            for interval, (_, code, module) in indicators.items():
                opening = auxiliaries.getNextIntervalTickTimestamp(interval, timestamp, nTicks = 0)
                aggregators.aggregator_kline(raw['kline'], aggregated[interval]['kline'], closed[interval],
                                             timestamp, opening, interval, PRECISIONS)
                module.generate(intervalID = interval, precisions = PRECISIONS, timestamp = opening,
                                klines = aggregated[interval]['kline'], nSamples = 3,
                                analysisResults = aggregated[interval][code])
            expected_windows.append(buildInputTensor(inputs, 3, timestamp, raw, aggregated))
            expected_scores.append(evaluateNNA(cpu, timestamp, raw, aggregated, {}, .5, 2))
        parameters = {'BTCUSDT': {1: {'EMA_0': {'nSamples': 3}}, 2: {'SMA_0': {'nSamples': 3}}}}
        context = prepare_market({'BTCUSDT': raw}, {'BTCUSDT': PRECISIONS},
            (FeatureSpec('timestamp', 0, 'timestamp', 0, closed = False),), models = {'saved': gpu},
            analysis_parameters = parameters)
        original = gpu.forward
        cursor = [0]
        def forward(inputData):
            for offset, actual in enumerate(inputData):
                expected = expected_windows[cursor[0] + offset]
                if expected is None:
                    self.assertTrue(bool((actual == 0).all()))
                else:
                    torch.testing.assert_close(actual.cpu(), expected, rtol = 1.e-5, atol = 1.e-6)
            cursor[0] += len(inputData)
            return original(inputData = inputData)
        try:
            with mock.patch.object(gpu, 'forward', side_effect = forward):
                actual = precompute_market_nna(context, 'BTCUSDT', {'nnCode': 'saved', 'alpha': .5, 'beta': 2}, batch_size = 5)['NNA']
            expected = torch.tensor([float('nan') if value is None else value for value in expected_scores], dtype = torch.float64)
            torch.testing.assert_close(actual.cpu(), expected, equal_nan = True, rtol = 0, atol = 2.e-5)
            self.assertEqual(cursor[0], len(raw['kline']))
            self.assertTrue(bool(torch.isfinite(actual[20:27]).all()))
            self.assertTrue(bool(torch.isnan(actual[27]).all()))
        finally:
            context.clear()


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class StreamingNNATests(unittest.TestCase):
    def testMixedInputsRetainInitialPartialBarAndFormingIndicatorsAcrossChunks(self):
        from research.core.simulation.gpu import streaming_nna
        from research.core.simulation.gpu.nna import market_windows, precompute_market_nna
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        inputs = [
            {'source': 'raw', 'target': 'metric', 'field': 'OPENINTEREST', 'normalization': 'minmax'},
            {'source': 'aggregated', 'target': 'kline', 'field': 'VOLBASE', 'intervalID': 2, 'normalization': 'maxabs'},
            {'source': 'analysis', 'target': 'EMA_0', 'field': 'EMA', 'intervalID': 1, 'normalization': 'zscore'},
            {'source': 'analysis', 'target': 'SMA_0', 'field': 'SMA', 'intervalID': 0, 'normalization': 'none'}]
        class Model:
            def getInputs(self): return inputs
            def getNKlines(self): return 3
            def getDevice(self): return 'cuda'
            def forward(self, inputData):
                return torch.sigmoid(inputData.mean(dim = (1, 2)))[:, None]
        raw = marketRows(49, missing = True)
        # Begin inside both higher intervals, exercising their initial partial.
        raw = {name: {stamp + 60: [row[0] + 60, row[1] + 60, *row[2:]]
                      for stamp, row in values.items()} for name, values in raw.items()}
        feature = FeatureSpec('score', 0, 'indicator', 'NNA', 'NNA', (('nnCode', 'saved'),), closed = False)
        features, precisions = {'BTCUSDT': (feature,)}, {'BTCUSDT': PRECISIONS}
        parameters = {'BTCUSDT': {0: {'SMA_0': {'nSamples': 3}}, 1: {'EMA_0': {'nSamples': 3}}}}
        models = {'saved': Model()}
        context = prepare_market({'BTCUSDT': raw}, precisions, (feature,), models = models,
                                 analysis_parameters = parameters)
        stream = streaming_nna.StreamingNNA(precisions, features, models = models, analysis_parameters = parameters)
        windows, scores = [], []
        original = streaming_nna.infer_windows
        def capture(model, values):
            windows.append(values.clone())
            return original(model, values)
        try:
            expected = precompute_market_nna(context, 'BTCUSDT', {'nnCode': 'saved'})['NNA']
            expected_windows = market_windows(context, 'BTCUSDT', models['saved'], range(49))
            stamps = tuple(raw['kline'])
            start = 0
            with mock.patch.object(streaming_nna, 'infer_windows', side_effect = capture):
                for stop in (1, 4, 11, 28, 48, 49):
                    chunk = {name: {stamp: values[stamp] for stamp in stamps[start:stop]}
                             for name, values in raw.items()}
                    scores.append(stream.prepare({'BTCUSDT': chunk})['BTCUSDT'][('saved', .5, 2)])
                    for openings, tail in stream.history[('BTCUSDT', 'saved')].values():
                        self.assertLessEqual(len(openings), 2)
                        self.assertLessEqual(len(tail), 2)
                    start = stop
            torch.testing.assert_close(torch.cat(windows), expected_windows, equal_nan = True, rtol = 0, atol = 0)
            torch.testing.assert_close(torch.cat(scores), expected, equal_nan = True, rtol = 0, atol = 0)
        finally:
            stream.clear()
            context.clear()

    def testThirtyDayBoundaryAndOneMinuteRemainderReuseBoundedRawWindows(self):
        from research.core.simulation.gpu.streaming_nna import StreamingNNA
        from research.core.simulation.gpu.nna import precompute_market_nna
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        class Model:
            def getInputs(self):
                return [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'minmax'}]
            def getNKlines(self): return 4
            def getDevice(self): return 'cuda'
            def forward(self, inputData): return inputData[:, -1, :1] * .1 + .4
        count = 30 * 24 * 60 + 1
        raw = {'kline': marketRows(count)['kline']}
        features = {'BTCUSDT': tuple(FeatureSpec('score' + str(alpha), 0, 'indicator', 'NNA', 'NNA',
                    (('nnCode', 'saved'), ('alpha', alpha), ('beta', 2)), closed = False) for alpha in (.5, .7))}
        precisions, models = {'BTCUSDT': PRECISIONS}, {'saved': Model()}
        context = prepare_market({'BTCUSDT': raw}, precisions, features['BTCUSDT'], models = models)
        stream = StreamingNNA(precisions, features, models = models)
        try:
            outputs = []
            for start, stop in ((0, count - 1), (count - 1, count)):
                chunk = {'kline': {stamp: row for stamp, row in raw['kline'].items() if start * 60 <= stamp < stop * 60}}
                with mock.patch.object(models['saved'], 'forward', wraps = models['saved'].forward) as forward:
                    outputs.append(stream.prepare({'BTCUSDT': chunk})['BTCUSDT'])
                self.assertEqual(forward.call_count, (stop - start + 127) // 128)
            for alpha in (.5, .7):
                expected = precompute_market_nna(context, 'BTCUSDT', {'nnCode': 'saved', 'alpha': alpha, 'beta': 2})['NNA']
                actual = torch.cat([output[('saved', alpha, 2)] for output in outputs])
                torch.testing.assert_close(actual, expected, equal_nan = True, rtol = 0, atol = 0)
                self.assertTrue(bool(torch.isfinite(actual[-1])))
            self.assertEqual(len(stream.history[('BTCUSDT', 'saved')][0][1]), 3)
            self.assertEqual(stream.inputs.last_timestamp, (count - 1) * 60)
        finally:
            stream.clear()
            context.clear()


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class ParallelSimulationIndicatorTests(unittest.TestCase):
    @unittest.skipUnless(all((PROJECT / 'sys/data/common/market-analysis/short_term_scalar' / name).is_file()
                            for name in ('analysis.cu', 'simulation_parallel.cu')), 'Private STS CUDA source unavailable')
    def test_sts_matches_canonical_serial_kernel_and_state_exactly(self):
        long_sts = dict(STS_PARAMS, MMACDFast = 5, MMACDSlow = 17, MMACDSignal = 4,
                        DMIxADXNSamples = 13, MFINSamples = 14, WOINSamples = 8, WOIBaseNSamples = 11)
        self._compare_serial((('STS', STS_PARAMS), ('STS', long_sts)))

    def test_mfi_matches_canonical_serial_kernel_and_state_exactly(self):
        self._compare_serial((('MFI', {'nSamples': 5}), ('MFI', {'nSamples': 17})))

    def test_sts_without_optional_parallel_source_uses_serial(self):
        import ctypes
        from research.core.simulation.gpu.parallel_analysis import ParallelIndicatorKernel
        serial = mock.Mock()
        with mock.patch.object(Path, 'is_file', return_value = False):
            kernel = ParallelIndicatorKernel('STS', 64, 'cuda', serial)
        arguments = (None,) * 5 + (ctypes.c_int(200),) + (None,) * 6 + (ctypes.c_int(0), ctypes.c_int(0))
        self.assertEqual(kernel.workspace_bytes(200, 200), 0)
        kernel(grid = 1, block = 32, args = arguments)
        serial.assert_called_once_with(grid = 1, block = 32, args = arguments)
        self.assertIsNone(kernel.stages)

    def _compare_serial(self, cases):
        from research.core.simulation.gpu.streaming import IndicatorContinuation, _continuation_source
        from research.core.simulation.gpu.parallel_analysis import ParallelIndicatorKernel
        from research.core.simulation.gpu.runtime import compile_kernel
        rows = marketRows(bars = 1024, missing = True)
        # Delayed MA/WOI initialization must still scan historical raw rows when
        # the first valid window arrives in a later chunk.
        for index in range(30):
            rows['kline'][index * 60][5] = None
            rows['depth'][index * 60][6] = None
        for index in range(320, 355):
            rows['kline'][index * 60][7] = 0.
        partitions = ((1, 2, 4, 7, 19, 20, 31, 128, 129, 600, 601, 1023, 1024),
                      (513, 514, 1023, 1024))
        for precision in (32, 64):
            tables = cudaTables(rows, precision)
            for code, parameters in cases:
                # Compile the existing scalar continuation directly as the
                # reference; product code and canonical kernels are unchanged.
                source = 'typedef ' + ('double' if precision == 64 else 'float') + ' real;\n' + _continuation_source(code)
                serial_kernel = compile_kernel(source, 'generate_analysis', device = 'cuda')
                for stops in partitions:
                    with self.subTest(analysis = code, parameters = parameters, precision = precision, stops = stops):
                        reference = IndicatorContinuation(code, parameters, PRECISIONS, precision = precision,
                            device = 'cuda', max_bytes = 64 * 1024 * 1024)
                        reference.kernel = serial_kernel
                        actual = IndicatorContinuation(code, parameters, PRECISIONS, precision = precision,
                            device = 'cuda', max_bytes = 64 * 1024 * 1024)
                        self.assertIsInstance(actual.kernel, ParallelIndicatorKernel)
                        start = 0
                        for stop in stops:
                            chunk = {name: values[start:stop] for name, values in tables.items()}
                            saved = actual.state.clone()
                            preview = actual.advance(chunk, commit = False)
                            torch.testing.assert_close(actual.state, saved, rtol = 0, atol = 0, equal_nan = True)
                            expected = reference.advance(chunk)
                            result = actual.advance(chunk)
                            for name in result:
                                torch.testing.assert_close(preview[name], expected[name], rtol = 0, atol = 0, equal_nan = True)
                                torch.testing.assert_close(result[name], expected[name], rtol = 0, atol = 0, equal_nan = True)
                            torch.testing.assert_close(actual.state, reference.state, rtol = 0, atol = 0, equal_nan = True)
                            torch.testing.assert_close(actual.output_tail, reference.output_tail, rtol = 0, atol = 0, equal_nan = True)
                            start = stop
                        self.assertIsNotNone(actual.kernel.stages)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class AdditionalParallelIndicatorTests(unittest.TestCase):
    def test_mmacd_independent_mas_and_repeated_pairs_match_serial(self):
        periods = list(range(2, 12))
        cases = (
            ('MMACD', {'signal_nSamples': 4, 'activatedMAs': [3, 5, 5, 17],
                       'activatedMAPairs': [(3, 5), (5, 17), (5, 17)], 'maxMANSamples': 17}),
            ('MMACD', {'signal_nSamples': 3, 'activatedMAs': periods,
                       'activatedMAPairs': [(left, right) for index, left in enumerate(periods) for right in periods[index + 1:]],
                       'maxMANSamples': max(periods)}))
        ParallelSimulationIndicatorTests._compare_serial(self, cases)

    def test_bollinger_all_moving_averages_and_missing_window_carry_match_serial(self):
        cases = tuple(('BOL', {'nSamples': samples, 'MAType': kind, 'bandWidth': 2.})
                      for kind in ('SMA', 'WMA', 'EMA') for samples in (5, 63))
        ParallelSimulationIndicatorTests._compare_serial(self, cases)

    def test_execution_imbalance_and_directional_stages_match_serial(self):
        ParallelSimulationIndicatorTests._compare_serial(self,
            tuple((code, {'nSamples': 13}) for code in ('NES', 'WOI', 'DMIxADX')))

    @unittest.skipUnless(__import__('os').environ.get('ATM_GPU_INDICATOR_BENCHMARK') == '1',
                         'Set ATM_GPU_INDICATOR_BENCHMARK=1 for the opt-in 30-day CUDA comparison')
    def test_same_thirty_day_inputs_serial_and_parallel_timing(self):
        import statistics
        from research.core.simulation.gpu.streaming import IndicatorContinuation
        cases = [('MMACD', {'signal_nSamples': 9, 'activatedMAs': [5, 13, 26, 63],
                           'activatedMAPairs': [(5, 13), (13, 26), (26, 63)], 'maxMANSamples': 63})]
        cases += [('BOL', {'nSamples': 63, 'MAType': kind, 'bandWidth': 2.}) for kind in ('SMA', 'WMA', 'EMA')]
        cases += [(code, {'nSamples': 14}) for code in ('NES', 'WOI', 'DMIxADX')]
        rows = marketRows(bars = 30 * 24 * 60)
        for precision in (32, 64):
            tables = cudaTables(rows, precision)
            for code, parameters in cases:
                with self.subTest(analysis = code, parameters = parameters, precision = precision):
                    def make(serial):
                        engine = IndicatorContinuation(code, parameters, PRECISIONS, precision = precision,
                            device = 'cuda', max_bytes = 64 * 1024 * 1024)
                        if serial:
                            engine.kernel = engine.kernel.serial
                        return engine
                    # Compile and warm both paths before timing. Every measured
                    # engine starts from the same empty recurrence and raw rows.
                    baseline = make(True).advance(tables)
                    warmed = make(False).advance(tables)
                    for name in baseline:
                        torch.testing.assert_close(warmed[name], baseline[name], rtol = 0, atol = 0, equal_nan = True)
                    torch.cuda.synchronize()
                    timings = {True: [], False: []}
                    peaks = {True: 0, False: 0}
                    for trial in range(3):
                        for serial in ((False, True) if trial % 2 else (True, False)):
                            engine = make(serial)
                            began, ended = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                            torch.cuda.synchronize()
                            used = torch.cuda.memory_allocated()
                            torch.cuda.reset_peak_memory_stats()
                            began.record()
                            result = engine.advance(tables)
                            ended.record()
                            ended.synchronize()
                            timings[serial].append(began.elapsed_time(ended))
                            peaks[serial] = max(peaks[serial], torch.cuda.max_memory_allocated() - used)
                            for name in baseline:
                                torch.testing.assert_close(result[name], baseline[name], rtol = 0, atol = 0, equal_nan = True)
                            del result, engine
                    scalar, parallel = (statistics.median(timings[serial]) for serial in (True, False))
                    print('[indicator benchmark] analysis=%s parameters=%s precision=%d bars=%d serial_ms=%.3f parallel_ms=%.3f speedup=%.3f serial_bytes=%d parallel_bytes=%d' %
                          (code, parameters, precision, len(rows['kline']), scalar, parallel, scalar / parallel,
                           peaks[True], peaks[False]), flush = True)
