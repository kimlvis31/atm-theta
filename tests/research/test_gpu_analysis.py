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
    def test_ivp_oom_halves_groups_then_tiles_and_reports_minimum_failure(self):
        from research.core.simulation.gpu import streaming_ivp
        calls=[]
        def bounded(requests,preview,tile):
            calls.append((tuple(requests),tile))
            if len(requests)>1 or tile>16:
                raise torch.cuda.OutOfMemoryError('injected IVP allocation pressure')
            return list(requests)
        with mock.patch.object(streaming_ivp,'_run_group',side_effect=bounded):
            self.assertEqual(streaming_ivp._run_bounded([1,2],False),[1,2])
        self.assertEqual(calls,[((1,2),64),((1,),64),((1,),32),((1,),16),
                                ((2,),64),((2,),32),((2,),16)])
        with mock.patch.object(streaming_ivp,'_run_group',side_effect=torch.cuda.OutOfMemoryError('minimum')) as run:
            with self.assertRaisesRegex(RuntimeError,'minimum profile workspace.*chunkBars'):
                streaming_ivp._run_bounded([1],False)
        self.assertEqual([call.args[2] for call in run.call_args_list],[64,32,16,8,4,2,1])

    def test_common_analysis_minimum_preserves_fp64_and_independent_coefficients(self):
        from research.core.simulation.gpu.precision import (effective_analysis_precision,
                                                           resolve_precision_groups)
        self.assertEqual(effective_analysis_precision(16), 32)
        self.assertEqual(effective_analysis_precision(32), 32)
        self.assertEqual(effective_analysis_precision(64), 64)
        for invalid in (8, True, '16', None):
            with self.assertRaises(ValueError):
                effective_analysis_precision(invalid)
        for kind, engine in (('simulation',64), ('simulation',32), ('optimization',32)):
            groups = resolve_precision_groups(kind, engine_precision=engine,
                analysis_precision=16, strategy_parameter_precision=16, inference_precision=8)
            self.assertEqual((groups.analysis, groups.strategy_parameter, groups.inference), (32,16,8))
            self.assertEqual(len(groups.adjustments), 1)
            self.assertIn('analysisPrecision FP16 raised to FP32', groups.adjustments[0])

    def test_engine_input_dtype_is_independent_from_analysis_dtype(self):
        from research.core.simulation.gpu.pipeline import _price_dtype
        for analysis in (16,32,64):
            self.assertEqual(_price_dtype(analysis,32),torch.float32)
            self.assertEqual(_price_dtype(analysis,64),torch.float64)
            self.assertEqual(_price_dtype(analysis,None),torch.float64 if analysis==64 else torch.float32)
        for engine in (16,8,True,'32'):
            with self.assertRaises(ValueError):_price_dtype(32,engine)

    def test_supported_indicators_and_unknown_sources(self):
        from research.core.simulation.gpu.streaming import supports_streaming
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        supported = {'TEST': (FeatureSpec('value', 0, 'indicator', 'S', 'STS'),)}
        self.assertTrue(supports_streaming(supported))
        self.assertTrue(supports_streaming(supported, models = {'unused': object()}))
        self.assertTrue(supports_streaming({'TEST': (FeatureSpec('value', 0, 'indicator', 'NB0', 'IVP'),)}))
        self.assertFalse(supports_streaming({'TEST': (FeatureSpec('value', 0, 'external', 'value'),)}))


class PipelineRegistryTests(unittest.TestCase):
    def test_registry_input_contracts_are_reusable_and_duplicates_fail(self):
        from dataclasses import replace
        from research.core.simulation.gpu.strategy_registry import StrategyRegistry, load_registry
        installed = load_registry(PROJECT)
        self.assertEqual(installed.resolve('target').input_kind, 'external_target')
        self.assertEqual(installed.resolve('sma').input_kind, 'kline_window')
        for name in ('target', 'sma'):
            original = installed.resolve(name)
            alias = replace(original, name='custom_' + name)
            local = StrategyRegistry()
            local.register(alias)
            self.assertEqual(local.resolve(alias.name).input_kind, original.input_kind)
            self.assertEqual(alias.build(PROJECT).source, original.build(PROJECT).source)
            with self.assertRaisesRegex(ValueError, 'already registered'):
                local.register(alias)
        with self.assertRaisesRegex(ValueError, 'input kind'):
            StrategyRegistry().register(replace(installed.resolve('target'), input_kind='strategy_name'))
        with self.assertRaisesRegex(ValueError, 'Export columns'):
            StrategyRegistry().register(replace(installed.resolve('target'), export_columns=('only_one',)))

    def test_registry_missing_installation_has_only_bundled_declarations(self):
        from research.core.simulation.gpu.strategy_registry import load_registry
        absent = load_registry(PROJECT / '__gpu_modules_not_installed__')
        self.assertEqual(set(absent.names()), {'target', 'sma'})
        with self.assertRaisesRegex(ValueError, 'Unregistered CUDA strategy'):
            absent.resolve('example_momentum')
        with self.assertRaisesRegex(ValueError, 'Unregistered CUDA strategy'):
            absent.resolve('PATHFINDER')

    def test_registry_decoder_isolation_reloading_and_failed_scope_cleanup(self):
        from research.core.simulation.gpu import strategy_registry, reports
        before = dict(reports._TRACKER_DECODERS)
        first = strategy_registry.load_registry(PROJECT)
        second = strategy_registry.load_registry(PROJECT)
        self.assertEqual(set(first.tracker_decoders), set(second.tracker_decoders))
        self.assertEqual(reports._TRACKER_DECODERS, before)
        self.assertIsNot(first.tracker_decoders['example_momentum'], second.tracker_decoders['example_momentum'])
        def failed(project):
            reports.register_tracker_decoder('scope_only', lambda state, metadata, timestamp: {})
            reports.register_tracker_decoder('scope_only', lambda state, metadata, timestamp: {})
        with mock.patch.object(strategy_registry, '_load_registry', side_effect=failed):
            with self.assertRaisesRegex(ValueError, 'already registered'):
                strategy_registry.load_registry(PROJECT)
        self.assertIsNone(reports._DECODER_SCOPE.get())
        self.assertEqual(reports._TRACKER_DECODERS, before)
        self.assertNotIn('scope_only', first.tracker_decoders)
        self.assertNotIn('scope_only', strategy_registry.load_registry(PROJECT).tracker_decoders)

    def test_direct_tracker_uses_trusted_decoders_and_explicit_maps_are_isolated(self):
        from research.core.simulation.gpu.reports import _tracker, _TRACKER_DECODERS
        from research.core.simulation.gpu.strategy_registry import load_registry
        event = [0.] * 17
        event[1] = 1
        before = dict(_TRACKER_DECODERS)
        registry = load_registry(PROJECT)
        configuration = {'strategyType': 'tef', 'teff_functionType': 'PATHFINDER'}
        state = [0.] * 16
        metadata = [0., 0., 0.]
        direct = _tracker(event, state, metadata, (60, 120), configuration)
        explicit = _tracker(event, state, metadata, (60, 120), configuration,
                            tracker_decoders=registry.tracker_decoders)
        self.assertEqual(direct, explicit)
        self.assertEqual(_TRACKER_DECODERS, before)
        with self.assertRaisesRegex(ValueError, 'No GPU tracker decoder'):
            _tracker(event, state, metadata, (60, 120), configuration, tracker_decoders={})
        self.assertEqual(_tracker(event, [], None, (60, 120), {'strategyType': 'target'}),
                         {'slExited': None, 'teff_model': {}})
        selected = _tracker(event, [], None, (60, 120),
            {'strategyType': 'custom', 'teff_functionType': 'PATHFINDER'},
            tracker_decoders={'custom': lambda state, metadata, timestamp: {'selected': 'custom'}})
        self.assertEqual(selected['selected'], 'custom')
        self.assertEqual(_tracker(event, [], None, (60, 120), {}),
                         {'slExited': None, 'teff_model': {}})
        self.assertEqual(_tracker(event, [], None, (60, 120),
                         {'strategyType': 'tef', 'teff_functionType': None}),
                         {'slExited': None, 'teff_model': {}})
        with self.assertRaisesRegex(ValueError, 'No GPU tracker decoder'):
            _tracker(event, [], None, (60, 120), {'strategyType': None, 'teff_functionType': 'PATHFINDER'})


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
    dtype = torch.float64 if precision == 64 else torch.float32
    return {name: torch.tensor([[float('nan') if value is None else value for value in row]
                               for row in rows.values()], dtype = dtype, device = 'cuda')
            for name, rows in tables.items()}


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class GPUStreamingAnalysisTests(unittest.TestCase):
    def test_ivp_oom_retry_commits_each_chronological_row_only_once(self):
        from research.core.simulation.gpu import streaming_ivp
        from research.core.simulation.gpu.ivp import StreamingIVP
        parameters=dict(nSamples=5,gammaFactor=.1,deltaFactor=1.,prominence=.01,distance=2,height=0.)
        tables=cudaTables(marketRows(bars=24,missing=True))
        expected=StreamingIVP(parameters,PRECISIONS,precision=64,device='cuda',max_bytes=64*1024*1024)
        actual=StreamingIVP(parameters,PRECISIONS,precision=64,device='cuda',max_bytes=64*1024*1024)
        expected_output=expected.advance(tables)
        original=streaming_ivp._run_group
        attempts=[]
        def fail_after_private_work(requests,preview,tile):
            result=original(requests,preview,tile)
            attempts.append(tile)
            self.assertEqual(actual.processed,0)
            if len(attempts)==1:
                raise torch.cuda.OutOfMemoryError('injected after private IVP work')
            return result
        with mock.patch.object(streaming_ivp,'_run_group',side_effect=fail_after_private_work):
            output=actual.advance(tables)
        self.assertEqual(attempts,[64,32])
        self.assertEqual(actual.processed,24)
        for name in expected_output:
            torch.testing.assert_close(output[name],expected_output[name],rtol=0,atol=0,equal_nan=True)
        for name in ('metadata_state','previous_profile','profile_metadata','tail'):
            torch.testing.assert_close(getattr(actual,name),getattr(expected,name),rtol=0,atol=0,equal_nan=True)

    def test_ivp_profile_budget_selects_smaller_tiles_before_allocation(self):
        from research.core.simulation.gpu import streaming_ivp
        from research.core.simulation.gpu.ivp import StreamingIVP
        parameters=dict(nSamples=5,gammaFactor=.1,deltaFactor=1.,prominence=.01,distance=2,height=0.)
        tables=cudaTables(marketRows(bars=24,missing=True))
        def engine():
            return StreamingIVP(parameters,PRECISIONS,precision=64,device='cuda',max_bytes=64*1024*1024)
        original=streaming_ivp._descriptors
        observed=[]
        def capture(items):
            observed.extend((item['capacity'],item['tile']) for item in items if 'tile' in item)
            return original(items)
        with mock.patch.object(streaming_ivp,'_descriptors',side_effect=capture):
            expected=engine().advance(tables)
        capacity=max(value[0] for value in observed)
        bounded=engine()
        bounded._profile_limit=capacity*8*3+16+capacity*(2*8+7)+4
        observed.clear()
        with mock.patch.object(streaming_ivp,'_descriptors',side_effect=capture):
            actual=bounded.advance(tables)
        self.assertTrue(observed)
        self.assertTrue(all(tile==1 for _,tile in observed))
        self.assertEqual(bounded.processed,24)
        for name in expected:
            torch.testing.assert_close(actual[name],expected[name],rtol=0,atol=0,equal_nan=True)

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
        with self.assertRaisesRegex(ValueError, '16, 32 or 64'):
            StreamingIVP(parameters, PRECISIONS, precision = 8, device = 'cuda', max_bytes = 1024 * 1024)
        tables = cudaTables(marketRows(bars = 8))
        valid = tables['kline'][4:]
        reversed_prices = valid.clone()
        reversed_prices[0, 4] = reversed_prices[0, 3] + 1
        infinite = valid.clone()
        infinite[0, 7] = float('inf')
        zero_close = valid.clone()
        zero_close[0, 5] = 0
        cases = ((reversed_prices, 'low <= high'), (infinite, 'infinite market values'),
                 (valid.to(dtype=torch.float32), 'CUDA float64'), (zero_close, 'math domain error'))
        for precision in (16, 32, 64):
            stream = StreamingIVP(parameters, PRECISIONS, precision = precision, device = 'cuda', max_bytes = 1024 * 1024)
            stream.advance({'kline': tables['kline'][:4]})
            before = {name: getattr(stream, name).clone() for name in
                      ('metadata_state', 'previous_profile', 'profile_metadata', 'tail')}
            division = stream._division
            expected = stream.advance({'kline': valid}, commit=False)
            for invalid, message in cases:
                for commit in (False, True):
                    with self.subTest(precision=precision, invalid=message, commit=commit):
                        with self.assertRaisesRegex(ValueError, message):
                            stream.advance({'kline': invalid}, commit=commit)
                        self.assertEqual(stream.processed, 4)
                        self.assertEqual(stream._division, division)
                        for name, value in before.items():
                            torch.testing.assert_close(getattr(stream, name), value, rtol=0, atol=0, equal_nan=True)
            actual = stream.advance({'kline': valid})
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0, equal_nan=True)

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
        for precision in (16, 32, 64):
            tables = cudaTables(marketRows(bars = 160, missing = True), precision)
            cache = AnalysisCache({0: tables}, PRECISIONS, precision = precision)
            fp32_cache = AnalysisCache({0: tables}, PRECISIONS, precision = 32) if precision == 16 else None
            for code, parameters in cases:
                with self.subTest(precision = precision, analysis = code, parameters = parameters):
                    expected = cache.get(0, code, parameters)
                    if fp32_cache is not None:
                        fp32_expected = fp32_cache.get(0, code, parameters)
                        for name in expected:
                            torch.testing.assert_close(expected[name], fp32_expected[name], rtol=0, atol=0, equal_nan=True)
                    stream = IndicatorContinuation(code, parameters, PRECISIONS, precision = precision,
                        device = 'cuda', max_bytes = 64 * 1024 * 1024)
                    self.assertEqual(stream.precision, 64 if precision == 64 else 32)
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
    def test_fp64_decimal_round_large_scaled_values(self):
        import ctypes
        from research.core.simulation.gpu.analysis import _HEADER
        from research.core.simulation.gpu.runtime import compile_kernel
        values = [sign * (123456789.1234567 + index * .00000001)
                  for sign in (1, -1) for index in range(80)]
        data = torch.tensor(values, dtype=torch.float64, device='cuda')
        result = torch.empty_like(data)
        source = 'typedef double real;\n' + _HEADER + '''
extern "C" __global__ void test_round(const double *values,double *output,int count,int digits) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) output[i]=decimal_round(values[i],digits);
}
'''
        kernel = compile_kernel(source, 'test_round', device=data.device)
        for digits in (5, 7, 8, 10, 12):
            kernel(2, 128, (data, result, ctypes.c_int(len(values)), ctypes.c_int(digits)))
            self.assertEqual(result.cpu().tolist(), [round(value, digits) for value in values])

    def test_fp64_ema_seed_matches_cpu_python_sum_in_every_gpu_path(self):
        import sys
        from research.core.simulation.gpu.streaming import IndicatorContinuation
        module = importlib.import_module('data.common.market-analysis.moving_average_exponential.analysis')
        rows = marketRows(bars=160)
        closes = [1.]*13+[1.e16]+[1000.+index*.01 for index in range(146)]
        for row,price in zip(rows['kline'].values(),closes):
            row[2:6] = [price]*4
        precisions = dict(PRECISIONS,price=12)
        parameters = {'nSamples':14}
        expected = {}
        for timestamp in rows['kline']:
            module.generate(intervalID=0,precisions=precisions,timestamp=timestamp,
                klines=rows['kline'],analysisResults=expected,**parameters)
        values = torch.tensor([float('nan') if value['EMA'] is None else value['EMA']
            for value in expected.values()],dtype=torch.float64)
        if sys.version_info>=(3,12):
            sequential = 0.
            for price in reversed(closes[:14]):
                sequential += price
            self.assertNotEqual(round(sequential/14,12),values[13].item())
        tables = cudaTables(rows)
        cache = AnalysisCache({0:tables},precisions,precision=64)
        self.addCleanup(cache.clear)
        torch.testing.assert_close(cache.get(0,'EMA',parameters)['EMA'].cpu(),values,
                                   rtol=0,atol=0,equal_nan=True)
        engine = IndicatorContinuation('EMA',parameters,precisions,precision=64,device='cuda',
            max_bytes=8*1024*1024,first_batch_bars=128)
        pieces = [engine.advance({'kline':tables['kline'][:128]})['EMA'],
                  engine.advance({'kline':tables['kline'][128:]})['EMA']]
        torch.testing.assert_close(torch.cat(pieces).cpu(),values,rtol=0,atol=0,equal_nan=True)
        forming = IndicatorContinuation('EMA',parameters,precisions,precision=64,device='cuda',max_bytes=8*1024*1024)
        forming.advance({'kline':tables['kline'][:13]})
        state = forming.state.clone()
        preview = forming.preview({'kline':tables['kline'][13:16]})['EMA']
        reference = torch.tensor([round(sum([price]+closes[:13])/14,12) for price in closes[13:16]],dtype=torch.float64)
        torch.testing.assert_close(preview.cpu(),reference,rtol=0,atol=0,equal_nan=True)
        torch.testing.assert_close(forming.state,state,rtol=0,atol=0,equal_nan=True)
        self.assertEqual(forming.processed,13)

    def test_fp64_woi_and_dmi_initial_sums_match_python(self):
        rows = marketRows(bars=480)
        for index, row in enumerate(rows['depth'].values()):
            for column in range(2, 14):
                row[column] *= 1.e8 if (index + column) % 3 == 0 else .03
        tables = cudaTables(rows)
        cache = AnalysisCache({0: tables}, PRECISIONS, precision=64)
        for code in ('WOI', 'DMIxADX'):
            params = {'nSamples': 13}
            actual = cache.get(0, code, params)
            module = importlib.import_module('data.common.market-analysis.' + PACKAGES[code] + '.analysis')
            expected = {}
            for timestamp in rows['kline']:
                module.generate(intervalID=0, precisions=PRECISIONS, timestamp=timestamp,
                    klines=rows['kline'], depths=rows['depth'], analysisResults=expected, **params)
            for field, vector in actual.items():
                reference = torch.tensor([float('nan') if row[field] is None else row[field]
                    for row in expected.values()], dtype=torch.float64)
                torch.testing.assert_close(vector.cpu(), reference, rtol=0, atol=0, equal_nan=True)

    def test_fp64_volume_rounding_at_large_quote_volume(self):
        rows = marketRows(bars=160)
        precisions = dict(PRECISIONS, quote=8)
        for index, row in enumerate(rows['kline'].values()):
            row[8] = 123456789.1234567 + index * .00000001
            row[10] = 98765432.9876543 + index * .00000001
        cache = AnalysisCache({0: cudaTables(rows)}, precisions, precision=64)
        module = importlib.import_module('data.common.market-analysis.volume.analysis')
        for kind in ('SMA', 'EMA', 'WMA'):
            actual = cache.get(0, 'VOL', {'nSamples': 5, 'MAType': kind})
            expected = {}
            for timestamp in rows['kline']:
                module.generate(intervalID=0, precisions=precisions, timestamp=timestamp,
                    klines=rows['kline'], analysisResults=expected, nSamples=5, MAType=kind)
            for field, vector in actual.items():
                reference = torch.tensor([float('nan') if row[field] is None else row[field]
                    for row in expected.values()], dtype=torch.float64)
                torch.testing.assert_close(vector.cpu(), reference, rtol=0, atol=0, equal_nan=True)

    def test_ivp_low_precision_profiles_and_streaming_keep_price_grid(self):
        from research.core.simulation.gpu.ivp import StreamingIVP
        parameters = {'nSamples': 5, 'gammaFactor': .1, 'deltaFactor': 1.,
                      'prominence': .01, 'distance': 2, 'height': 0.}
        rows = marketRows(bars=80)
        for index, row in enumerate(rows['kline'].values()):
            row[7] *= 100000.123
            if index >= 35:
                for column in range(2, 6):
                    row[column] *= 1.2
        tables = cudaTables(rows)
        profiles = []
        histories = []
        for precision in (16, 32, 64):
            expected = precompute_ivp_hybrid(tables['kline'], PRECISIONS, parameters, precision=precision)
            stream = StreamingIVP(parameters, PRECISIONS, precision=precision, device='cuda', max_bytes=64*1024*1024)
            self.assertEqual(stream.precision, 64 if precision == 64 else 32)
            histories.append(expected)
            pieces = {name: [] for name in expected}
            start = 0
            for stop in (4, 5, 19, 35, 36, 80):
                chunk = {'kline': tables['kline'][start:stop]}
                preview = stream.advance(chunk, commit=False)
                values = stream.advance(chunk)
                for name in expected:
                    torch.testing.assert_close(preview[name], values[name], rtol=0, atol=0, equal_nan=True)
                    pieces[name].append(values[name])
                start = stop
            self.assertEqual(stream.previous_profile.dtype, torch.float64 if precision == 64 else torch.float32)
            self.assertTrue(torch.isfinite(stream.previous_profile).all().item())
            profiles.append(stream.previous_profile.to(dtype=torch.float64))
            for name in expected:
                torch.testing.assert_close(torch.cat(pieces[name]), expected[name], rtol=0, atol=0, equal_nan=True)
                for value in expected[name].cpu().tolist():
                    if math.isfinite(value):
                        self.assertEqual(value, round(value, PRECISIONS['price']))
        torch.testing.assert_close(profiles[0], profiles[1], rtol=0, atol=0, equal_nan=True)
        for name in histories[0]:
            torch.testing.assert_close(histories[0][name], histories[1][name], rtol=0, atol=0, equal_nan=True)
        self.assertFalse(torch.equal(profiles[0], profiles[2]))
        self.assertFalse(torch.equal(profiles[1], profiles[2]))

    def test_ivp_and_other_indicators_share_low_precision_pipeline(self):
        from research.core.simulation.gpu.pipeline import build_analysis
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        specs = (FeatureSpec('boundary', 0, 'indicator', 'NB5', 'IVP',
                 tuple({'nSamples': 5, 'gammaFactor': .1, 'deltaFactor': 1., 'prominence': .01,
                        'distance': 2, 'height': 0.}.items())),
                 FeatureSpec('average', 0, 'indicator', 'SMA', 'SMA', (('nSamples', 5),)))
        rows = marketRows(bars=45)
        for precision in (16, 32):
            expected = build_analysis({'TEST': rows}, {'TEST': PRECISIONS}, specs, precision=precision)
            stream = StreamingAnalysis({'TEST': PRECISIONS}, {'TEST': specs}, precision=precision)
            actual = stream.prepare({'TEST': rows})
            self.assertEqual(actual.features.dtype, torch.float32)
            torch.testing.assert_close(actual.features, expected.features, rtol=0, atol=0, equal_nan=True)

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
            with self.assertRaisesRegex(ValueError,'NNA feature window exceeds max_batch_bytes'), mock.patch.object(gpu,'forward') as rejected:
                precompute_nna(gpu,features,alpha=.5,beta=2,precision=64,batch_size=99,max_batch_bytes=cap)
            rejected.assert_not_called()
            with self.subTest(network = network), mock.patch.object(gpu, 'forward', side_effect = forward) as called:
                actual = precompute_nna(gpu, features, alpha = .5, beta = 2, precision = 64,
                                        batch_size = batch, max_batch_bytes = cap)['NNA']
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

    def test_saved_mlp_separates_nna_normalization_inference_and_scoring_differences(self):
        import ctypes
        import json
        from common.neural_networks.features import buildInputTensor, _fieldIndexes
        from common.neural_networks.inference import createInferenceModel
        from common.neural_networks.model_store import loadInferenceData
        from research.core.simulation.gpu.analysis import _HEADER
        from research.core.simulation.gpu.nna import infer_windows
        from research.core.simulation.gpu.runtime import compile_kernel
        code = 'ATM_PAPER_FIXTURE_MLP_INTERVAL_CPU'
        data = loadInferenceData(PROJECT, code)
        if data is None:
            self.skipTest('Existing untrained paper MLP fixture is absent; no model is created')
        self.assertEqual(data['neuralNetworkType'], 'MLP')
        cpu = createInferenceModel(data, device='cpu')
        gpu = createInferenceModel(data, device='cuda')
        inputs, window = cpu.getInputs(), cpu.getNKlines()
        self.assertTrue(all(spec['source'] == 'raw' for spec in inputs))
        rows = marketRows(bars=window + 255)
        stamps = tuple(rows['kline'])[window - 1:]
        # The same CPU-built FP32 windows isolate inference-device and batch
        # differences from normalization. The production GPU preparation is
        # separately measured against these inputs, without replacing it.
        cpu_inputs = torch.stack([buildInputTensor(inputs, window, stamp, rows, {}) for stamp in stamps])
        # InferenceClient's _ModelProxy uses the original NumPy normalization;
        # direct inference models use the Torch CPU normalization above.
        numpy_inputs = torch.stack([torch.from_numpy(buildInputTensor(inputs, window, stamp, rows, {},
            usesNumpyInput=True)) for stamp in stamps])
        raw_windows = torch.tensor([[[rows[spec['target']][stamp - (window - t - 1)*60]
            [_fieldIndexes(spec['target'])[spec['field'].upper()]] for spec in inputs]
            for t in range(window)] for stamp in stamps], dtype=torch.float64, device='cuda')
        captured = []
        forward = gpu.forward
        def capture(inputData):
            captured.append(inputData.clone())
            return forward(inputData=inputData)
        with mock.patch.object(gpu, 'forward', side_effect=capture):
            prepared_predictions, valid = infer_windows(gpu, raw_windows)
        self.assertTrue(valid.all().item())
        same_gpu_inputs = cpu_inputs.cuda()
        cpu_single = torch.stack([cpu.forward(inputData=row)[0] for row in cpu_inputs])[:, None]
        cpu_batch = cpu.forward(inputData=cpu_inputs)
        cpu_numpy_single = torch.stack([cpu.forward(inputData=row)[0] for row in numpy_inputs])[:, None]
        gpu_single = torch.stack([gpu.forward(inputData=row)[0] for row in same_gpu_inputs])[:, None]
        gpu_batch = gpu.forward(inputData=same_gpu_inputs)
        self.assertTrue(all(value.dtype == torch.float32 for value in
                            (cpu_single, cpu_batch, gpu_single, gpu_batch)))
        diagnostics = {'model': code, 'revision': data['revision'], 'rows': len(stamps), 'inference_bits': 32}
        def compare(label, first, second):
            first, second = first.detach().cpu().double(), second.detach().cpu().double()
            diagnostics[label] = {'different': int((first != second).sum()),
                                  'max_abs': float((first - second).abs().max())}
        compare('normalization', cpu_inputs, captured[0])
        compare('normalization_numpy', numpy_inputs, captured[0])
        compare('cpu_torch_numpy_normalization', cpu_inputs, numpy_inputs)
        compare('cpu_normalization_prediction_effect', cpu_single, cpu_numpy_single)
        compare('normalization_prediction_effect', gpu_batch, prepared_predictions)
        compare('cpu_batch_effect', cpu_single, cpu_batch)
        compare('gpu_batch_effect', gpu_single, gpu_batch)
        compare('single_device_effect', cpu_single, gpu_single)
        compare('batch_device_effect', cpu_batch, gpu_batch)
        path = PROJECT / 'sys/data/common/market-analysis/neural_network_analysis/analysis.cu'
        source = 'typedef double real;\ntypedef double score_type;\n' + _HEADER + path.read_text(encoding='utf-8')
        source += '''
extern "C" __global__ void trace_nna(const float *prediction,double *trace,int count,double alpha,int beta) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    double value=(double)prediction[i]*2.0-1.0;
    trace[i]=value;
    trace[count+i]=pow(value/alpha,(double)beta);
    trace[2*count+i]=atan(trace[count+i]);
    trace[3*count+i]=nna_score_unrounded(value,alpha,beta);
}
'''
        score = compile_kernel(source, 'score_nna', device='cuda')
        trace_kernel = compile_kernel(source, 'trace_nna', device='cuda')
        count = len(stamps)
        flags = torch.ones(count, dtype=torch.uint8, device='cuda')
        for alpha, beta in ((.5, 2), (.17, 3), (.01, 20)):
            python_scores = {}
            for label, predictions in (('cpu_single', cpu_single), ('cpu_batch', cpu_batch),
                    ('gpu_single', gpu_single), ('gpu_batch', gpu_batch), ('prepared', prepared_predictions),
                    ('cpu_numpy_single', cpu_numpy_single)):
                centered_values = [value*2-1 for value in predictions.cpu().flatten().tolist()]
                python_scores[label] = torch.tensor([math.copysign(abs(round(
                    math.atan(pow(value/alpha, beta))*2/math.pi, 5)), value)
                    for value in centered_values], dtype=torch.float64)
            for label, first, second in (('cpu_batch_score_effect', 'cpu_single', 'cpu_batch'),
                    ('gpu_batch_score_effect', 'gpu_single', 'gpu_batch'),
                    ('single_device_score_effect', 'cpu_single', 'gpu_single'),
                    ('batch_device_score_effect', 'cpu_batch', 'gpu_batch'),
                    ('normalization_score_effect', 'gpu_batch', 'prepared'),
                    ('cpu_single_gpu_batch_score_effect', 'cpu_single', 'gpu_batch'),
                    ('cpu_normalization_score_effect', 'cpu_single', 'cpu_numpy_single'),
                    ('cpu_proxy_gpu_prepared_score_effect', 'cpu_numpy_single', 'prepared')):
                compare('alpha%s_beta%d_%s' % (alpha, beta, label), python_scores[first], python_scores[second])
            for label, predictions in (('cpu_single', cpu_single), ('gpu_batch', gpu_batch)):
                prediction_values = predictions.cpu().flatten().tolist()
                prediction_tensor = predictions.to(device='cuda').contiguous()
                actual = torch.empty(count, dtype=torch.float64, device='cuda')
                trace = torch.empty((4, count), dtype=torch.float64, device='cuda')
                arguments = (ctypes.c_int(count), ctypes.c_double(alpha), ctypes.c_int(beta))
                trace_kernel((count + 127)//128, 128, (prediction_tensor, trace, *arguments))
                score((count + 127)//128, 128, (prediction_tensor, flags, actual,
                    ctypes.c_int(count), ctypes.c_int(0), ctypes.c_double(alpha), ctypes.c_int(beta)))
                centered = [value*2 - 1 for value in prediction_values]
                powers = [pow(value/alpha, beta) for value in centered]
                angles = [math.atan(value) for value in powers]
                raw_scores = [value*2/math.pi for value in angles]
                expected = [math.copysign(abs(round(value, 5)), centered[index])
                            for index, value in enumerate(raw_scores)]
                prefix = '%s_alpha%s_beta%d_' % (label, alpha, beta)
                for stage, reference, observed in zip(('center', 'pow', 'atan', 'unrounded'),
                        (centered, powers, angles, raw_scores), trace):
                    compare(prefix + stage, torch.tensor(reference, dtype=torch.float64), observed)
                compare(prefix + 'rounded', torch.tensor(expected, dtype=torch.float64), actual)
                torch.testing.assert_close(actual.cpu(), torch.tensor(expected, dtype=torch.float64), rtol=0, atol=0)
        # Device/batch inference may differ. Observe these differences without
        # changing weights, model execution, tolerance, or production batches.
        print('NNA_STAGE_COMPARISON ' + json.dumps(diagnostics, sort_keys=True))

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
            profileCalls = [0]
            with self.subTest(missing=missing):
                actual=precompute_ivp_hybrid(klines,PRECISIONS,params,precision=64)
                stream=ivp.StreamingIVP(params,PRECISIONS,precision=64,device=klines.device,max_bytes=64*1024*1024)
                for row in range(len(klines)):
                    chunk=stream.advance({'kline':klines[row:row+1]})
                    record=advance(row)
                    profile=record['volumePriceLevelProfile']
                    if profile is None:
                        self.assertIsNone(stream.previous_profile)
                    else:
                        profileCalls[0]+=1
                        torch.testing.assert_close(stream.previous_profile.cpu(),torch.from_numpy(profile),rtol=1.e-12,atol=1.e-10)
                    for field in actual:
                        torch.testing.assert_close(chunk[field][0],actual[field][row],rtol=0,atol=0,equal_nan=True)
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
        with self.assertRaisesRegex(ValueError, '16, 32 or 64'):
            precompute_ivp_hybrid(klines, PRECISIONS, params, precision = 8)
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


class _NNACheckpoints:
    """Opt-in synchronized observations; never replace numerical operations."""
    def __init__(self,model,*,stream=None,enabled=False):
        from contextlib import ExitStack
        from collections import defaultdict
        self.model,self.stream,self.enabled=model,stream,enabled
        self.device=torch.device(model.getDevice())
        self.seconds,self.calls=defaultdict(float),defaultdict(int)
        self.stack=ExitStack()

    def call(self,label,function,*args,**kwargs):
        if not self.enabled:return function(*args,**kwargs)
        import time
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        started=time.perf_counter()
        try:return function(*args,**kwargs)
        finally:
            if self.device.type=='cuda':torch.cuda.synchronize(self.device)
            self.seconds[label]+=time.perf_counter()-started
            self.calls[label]+=1

    def wrap(self,label,function):
        return lambda *args,**kwargs:self.call(label,function,*args,**kwargs)

    def __enter__(self):
        if self.enabled:
            self.stack.enter_context(mock.patch.object(self.model,'forward',new=self.wrap('inference',self.model.forward)))
            if self.stream is None:
                from common.neural_networks import features
                self.stack.enter_context(mock.patch.object(features,'_normalizeColumn',new=self.wrap('normalization',features._normalizeColumn)))
                self.stack.enter_context(mock.patch.object(features,'buildInputTensor',new=self.wrap('input_total',features.buildInputTensor)))
            else:
                from research.core.simulation.gpu import streaming_nna
                self.stack.enter_context(mock.patch.object(self.stream.inputs,'prepare',new=self.wrap('input_prepare',self.stream.inputs.prepare)))
                for name in ('window','batch_window'):
                    original=getattr(self.stream,name)
                    if original is not None:
                        self.stack.enter_context(mock.patch.object(self.stream,name,new=self.wrap('gather',original)))
                self.stack.enter_context(mock.patch.object(self.stream,'score',new=self.wrap('score',self.stream.score)))
                self.stack.enter_context(mock.patch.object(streaming_nna,'infer_windows',new=self.wrap('normalize_and_infer',streaming_nna.infer_windows)))
        return self

    def __exit__(self,*error):
        try:return self.stack.__exit__(*error)
        finally:self.model=self.stream=None

    def report(self):
        seconds=dict(self.seconds)
        if self.device.type=='cpu':
            seconds['input_gather_and_adapter']=max(0,seconds.get('input_total',0)-seconds.get('normalization',0))
            seconds['score_and_adapter']=max(0,seconds.get('evaluation_total',0)-seconds.get('input_total',0)-seconds.get('inference',0))
        else:
            seconds['normalization_and_validity']=max(0,seconds.get('normalize_and_infer',0)-seconds.get('inference',0))
        return dict(enabled=self.enabled,synchronized_diagnostic=self.enabled,seconds=seconds,calls=dict(self.calls))


class ResearchInferencePolicyTests(unittest.TestCase):
    @staticmethod
    def metadata(network,version=2,scope='interval'):
        from common.neural_networks.inference import createModel,createInferenceModel
        data=dict(formatVersion=version,neuralNetworkType=network,nKlines=4,hiddenSize=5,device='cpu')
        if version==2:
            inputs=[dict(source='raw',target='kline',field='CLOSEPRICE',normalization='minmax')]
            if scope=='combined':inputs.append(dict(source='combined',target='SIGNAL',field='value',normalization='none'))
            data.update(analysisScope=scope,inputs=inputs)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(778)
            data['stateDict']=createModel(data).state_dict()
        return data

    def testOriginalCPUFP32IsExactlyPreservedForAllModelsAndMetadata(self):
        from common.neural_networks.inference import createInferenceModel
        from research.core.simulation.nna_inference import create_research_inference_model
        for network in ('MLP','CNN','RNN'):
            for version,scope in ((1,'interval'),(2,'interval'),(2,'combined')):
                with self.subTest(network=network,version=version,scope=scope):
                    data=self.metadata(network,version,scope)
                    original=createInferenceModel(data,device='cpu')
                    current=create_research_inference_model(data,device='cpu')
                    fields=6 if version==1 else len(data['inputs'])
                    values=torch.linspace(-1,1,8*4*fields,dtype=torch.float32).reshape(8,4,fields)
                    self.assertEqual(current.inference_precision,32)
                    self.assertEqual(current.inference_dtype,torch.float32)
                    self.assertTrue(torch.equal(current.forward(values),original.forward(values)))
                    for row in values:
                        self.assertTrue(torch.equal(current.forward(row),original.forward(row)))
                    self.assertIsNot(current._InferenceModel__model,original._InferenceModel__model)
                    self.assertTrue(all(value.dtype==torch.float32 and value.device.type=='cpu'
                        for value in current._InferenceModel__model.parameters()))
                    with self.assertRaisesRegex(ValueError,'inferencePrecision'):
                        create_research_inference_model(data,device='cpu',precision=64)
                    with self.assertRaisesRegex(RuntimeError,'CPU FP8'):
                        create_research_inference_model(data,device='cpu',precision=8)

    def testCPUFP16UsesNativeModelOrExplicitlyReportsUnsupportedOperation(self):
        from common.neural_networks.inference import _Model
        from research.core.simulation.nna_inference import create_research_inference_model
        for network in ('MLP','CNN','RNN'):
            with self.subTest(network=network):
                data=self.metadata(network)
                reference=_Model(data,device='cpu',dtype=torch.float16)
                reference.load_state_dict(data['stateDict'])
                reference.eval()
                values=torch.linspace(-1,1,12,dtype=torch.float32).reshape(3,4,1)
                try:
                    with torch.inference_mode():expected=reference(values.half()).float()
                except (RuntimeError,NotImplementedError):
                    with self.assertRaisesRegex(RuntimeError,'FP16 inference is unavailable'):
                        create_research_inference_model(data,device='cpu',precision=16)
                else:
                    current=create_research_inference_model(data,device='cpu',precision=16)
                    self.assertEqual(current.inference_dtype,torch.float16)
                    self.assertTrue(torch.equal(current.forward(values),expected))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class NNAIndicatorInputTests(unittest.TestCase):
    def testNativeGPUFP16AndFP8UseActualKernelsOrExplicitUnsupportedErrors(self):
        import json
        from common.neural_networks.inference import _Model
        from research.core.simulation.nna_inference import create_research_inference_model
        for network in ('MLP','CNN','RNN'):
            with self.subTest(network=network):
                data=ResearchInferencePolicyTests.metadata(network)
                values=torch.linspace(-1,1,12,device='cuda',dtype=torch.float32).reshape(3,4,1)
                reference=_Model(data,device='cuda',dtype=torch.float16)
                reference.load_state_dict(data['stateDict'])
                reference.eval()
                try:
                    with torch.inference_mode():expected=reference(values.half()).float()
                    torch.cuda.synchronize()
                except (RuntimeError,NotImplementedError):
                    with self.assertRaisesRegex(RuntimeError,'FP16 inference is unavailable'):
                        create_research_inference_model(data,device='cuda',precision=16)
                else:
                    half=create_research_inference_model(data,device='cuda',precision=16)
                    self.assertTrue(torch.equal(half.forward(values),expected))
                    self.assertTrue(all(value.dtype==torch.float16 for value in half._InferenceModel__model.parameters()))
                capability=torch.cuda.get_device_capability()
                if capability<(8,9) or not callable(getattr(torch,'_scaled_mm',None)):
                    with self.assertRaisesRegex(RuntimeError,'FP8 inference requires'):
                        create_research_inference_model(data,device='cuda',precision=8)
                    print('RESEARCH_NNA_FP8 '+json.dumps(dict(network=network,capability=capability,
                        native_execution=False,reason='unsupported device/backend')),flush=True)
                else:
                    native=torch._scaled_mm
                    with mock.patch('torch._scaled_mm',wraps=native) as gemm:
                        fp8=create_research_inference_model(data,device='cuda',precision=8)
                        result=fp8.forward(values)
                    self.assertEqual(result.dtype,torch.float32)
                    self.assertEqual(result.device.type,'cuda')
                    self.assertTrue(bool(torch.isfinite(result).all()))
                    self.assertGreater(gemm.call_count,0)
                    for call in gemm.call_args_list:
                        self.assertEqual(call.args[0].dtype,torch.float8_e4m3fn)
                        self.assertEqual(call.args[1].dtype,torch.float8_e4m3fn)
                        self.assertEqual(call.kwargs['out_dtype'],torch.float32)
                        self.assertIs(call.kwargs['use_fast_accum'],False)
                    print('RESEARCH_NNA_FP8 '+json.dumps(dict(network=network,capability=capability,
                        native_execution=True,native_gemm_calls=gemm.call_count)),flush=True)

    def testResearchFP32MLPCNNRNNPreservesOriginalDevicesAndReportsCrossDeviceDifferences(self):
        """Isolate inference from normalization with identical prepared FP32 inputs."""
        import ctypes
        import json
        import time
        from common.neural_networks.inference import createModel,createInferenceModel
        from research.core.simulation.nna_inference import create_research_inference_model
        from research.core.simulation.gpu.analysis import _HEADER
        from research.core.simulation.gpu.runtime import compile_kernel
        path=PROJECT/'sys/data/common/market-analysis/neural_network_analysis/analysis.cu'
        score=compile_kernel('typedef double real;\ntypedef double score_type;\n'+
            _HEADER+path.read_text(encoding='utf-8'),'score_nna',device='cuda')
        inputs=[{'source':'raw','target':'kline','field':field,'normalization':'none'}
            for field in ('CLOSEPRICE','HIGHPRICE','LOWPRICE','VOLBASE')]
        combined=[*inputs,{'source':'analysis','target':'SMA_0','field':'SMA','intervalID':0,
            'normalization':'none'},{'source':'combined','target':'SIGNAL','field':'value','normalization':'none'}]
        for network in ('MLP','CNN','RNN'):
            for version,scope,specifications in ((1,'interval',None),(2,'interval',inputs),(2,'combined',combined)):
                with self.subTest(network=network,version=version,scope=scope):
                    metadata=dict(formatVersion=version,neuralNetworkType=network,nKlines=4,
                        hiddenSize=5,device='cpu')
                    if version==2:
                        metadata.update(analysisScope=scope,inputs=specifications)
                        if scope=='combined': metadata['minInterval']=60
                    initialized=createModel(metadata)
                    with torch.no_grad():
                        for index,parameter in enumerate(initialized.parameters()):
                            parameter.copy_(torch.linspace(-.13+index*.01,.11+index*.01,
                                parameter.numel()).reshape_as(parameter))
                    weights={name:value.clone() for name,value in initialized.state_dict().items()}
                    # Explicit Research devices must override saved preferences.
                    data=dict(metadata,stateDict=weights,device='cuda')
                    cpu=create_research_inference_model(data,device='cpu',precision=32)
                    gpu=create_research_inference_model(dict(data,device='cpu'),device='cuda',precision=32)
                    original_cpu=createInferenceModel(data,device='cpu')
                    original_gpu=createInferenceModel(data,device='cuda')
                    self.assertEqual(torch.device(cpu.getDevice()).type,'cpu')
                    self.assertEqual(torch.device(gpu.getDevice()).type,'cuda')
                    self.assertEqual(cpu.inference_precision,32)
                    self.assertEqual(gpu.inference_precision,32)
                    self.assertEqual(cpu.inference_dtype,torch.float32)
                    self.assertEqual(gpu.inference_dtype,torch.float32)
                    self.assertEqual(cpu.getNKlines(),4)
                    self.assertEqual(gpu.getNKlines(),4)
                    self.assertEqual(cpu.getInputs(),specifications)
                    self.assertEqual(gpu.getInputs(),specifications)
                    self.assertEqual(cpu.getAnalysisScope(),scope)
                    self.assertEqual(gpu.getAnalysisScope(),scope)
                    self.assertEqual(cpu.getMinInterval(),60 if scope=='combined' else None)
                    self.assertEqual(gpu.getMinInterval(),cpu.getMinInterval())
                    fields=6 if version==1 else len(specifications)
                    sequence=torch.arange(128*4*fields,dtype=torch.float64).reshape(128,4,fields)
                    prepared=(torch.sin(sequence*.17)*.75+torch.cos(sequence*.07)*.125).float()
                    device_inputs=prepared.cuda()
                    cpu.forward(inputData=prepared[0]);gpu.forward(inputData=device_inputs[:1])
                    torch.cuda.synchronize(device_inputs.device)
                    started=time.perf_counter()
                    expected=torch.stack([cpu.forward(inputData=row) for row in prepared])
                    cpu_seconds=time.perf_counter()-started
                    original_expected=torch.stack([original_cpu.forward(inputData=row) for row in prepared])
                    self.assertTrue(torch.equal(expected,original_expected),'Original CPU FP32 changed')
                    self.assertTrue(torch.equal(cpu.forward(inputData=prepared),original_cpu.forward(inputData=prepared)))
                    references={'gpu_single':torch.stack([original_gpu.forward(inputData=row.unsqueeze(0))[0]
                        for row in device_inputs]),'gpu_batch128':original_gpu.forward(inputData=device_inputs)}
                    measured={}
                    def measure(label,call):
                        torch.cuda.synchronize(device_inputs.device)
                        baseline=torch.cuda.memory_allocated(device_inputs.device)
                        torch.cuda.reset_peak_memory_stats(device_inputs.device)
                        started=time.perf_counter()
                        result=call()
                        torch.cuda.synchronize(device_inputs.device)
                        measured[label]=dict(seconds=time.perf_counter()-started,
                            peak_mib=torch.cuda.max_memory_allocated(device_inputs.device)/2**20,
                            workspace_mib=(torch.cuda.max_memory_allocated(device_inputs.device)-baseline)/2**20)
                        self.assertEqual(result.device,device_inputs.device)
                        self.assertEqual(result.dtype,torch.float32)
                        observed=result.cpu()
                        self.assertTrue(torch.equal(result,references[label]),label+' changed original GPU FP32 predictions')
                        measured[label].update(cpu_prediction_differences=int((observed!=expected).sum()),
                            cpu_prediction_maximum=float((observed-expected).abs().max()))
                        return result
                    single=measure('gpu_single',lambda:torch.stack([gpu.forward(inputData=row.unsqueeze(0))[0]
                        for row in device_inputs]))
                    batch=measure('gpu_batch128',lambda:gpu.forward(inputData=device_inputs))
                    self.assertEqual(expected.device.type,'cpu')
                    self.assertEqual(expected.dtype,torch.float32)
                    self.assertEqual(tuple(expected.shape),(128,1))
                    self.assertGreater(expected.unique().numel(),1)
                    # This is the existing CPU evaluateNNA curve, also used by
                    # legacy interval analysis; score_nna is the production GPU kernel.
                    values=[value*2-1 for value in expected.flatten().tolist()]
                    expected_scores=torch.tensor([math.copysign(abs(round(math.atan(pow(value/.5,2))*2/math.pi,5)),value)
                        for value in values],dtype=torch.float64)
                    valid=torch.ones(128,device=device_inputs.device,dtype=torch.uint8)
                    for label,prediction in (('gpu_single',single),('gpu_batch128',batch)):
                        actual=torch.empty(128,device=device_inputs.device,dtype=torch.float64)
                        score(1,128,(prediction.contiguous(),valid,actual,ctypes.c_int(128),ctypes.c_int(0),
                            ctypes.c_double(.5),ctypes.c_int(2)))
                        self.assertEqual(actual.device,device_inputs.device)
                        observed=actual.cpu()
                        baseline_scores=torch.empty_like(actual)
                        score(1,128,(references[label].contiguous(),valid,baseline_scores,ctypes.c_int(128),ctypes.c_int(0),
                            ctypes.c_double(.5),ctypes.c_int(2)))
                        self.assertTrue(torch.equal(actual,baseline_scores),'Original GPU scores changed')
                        measured[label].update(cpu_score_differences=int((observed!=expected_scores).sum()),
                            cpu_score_maximum=float((observed-expected_scores).abs().max()))
                    for name,value in initialized.state_dict().items():
                        self.assertTrue(torch.equal(weights[name],value),'saved FP32 weights changed')
                    print('RESEARCH_NNA_FP32_COMPARE '+json.dumps(dict(network=network,format=version,scope=scope,
                        rows=128,cpu_single_seconds=cpu_seconds,original_cpu_equal=True,original_gpu_equal=True,**measured)),flush=True)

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
    def testLegacyFullMarketPredictionsAndCachedZeroFlagsMatchIndependentGPUStreaming(self):
        from common.neural_networks.inference import createModel
        from research.core.simulation.nna_inference import create_research_inference_model
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.nna import precompute_market_nna,precompute_market_nna_predictions
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        metadata=dict(formatVersion=1,neuralNetworkType='MLP',nKlines=4,hiddenSize=5,device='cpu')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(991)
            metadata['stateDict']=createModel(metadata).state_dict()
        model=create_research_inference_model(metadata,device='cuda')
        raw=marketRows(145,missing=True)
        fields=tuple(FeatureSpec('legacy_'+str(interval),interval,'indicator','NNA','NNA',(('nnCode','legacy'),),closed=False)
                     for interval in (0,1,2))
        context=prepare_market({'TEST':raw},{'TEST':PRECISIONS},fields,models={'legacy':model},precision=64)
        stream=StreamingAnalysis({'TEST':PRECISIONS},{'TEST':fields},models={'legacy':model},precision=64)
        try:
            reference=stream.prepare({'TEST':raw}).features[0]
            for column,interval in enumerate((0,1,2)):
                parameters=dict(nnCode='legacy',_legacy_interval=interval)
                predictions=precompute_market_nna_predictions(context,'TEST',parameters)
                self.assertEqual(len(predictions),3)
                self.assertEqual(predictions[2].dtype,torch.uint8)
                direct=precompute_market_nna(context,'TEST',parameters)['NNA']
                cached=precompute_market_nna(context,'TEST',parameters,predictions=predictions)['NNA']
                torch.testing.assert_close(cached,direct,rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(cached,reference[:,column],rtol=0,atol=0,equal_nan=True)
        finally:
            context.clear()
            stream.clear()

    def testResearchSmallContiguousNormalizationUsesOriginalValuesWithoutDeviceIndexTransfer(self):
        from common.neural_networks.inference import createModel
        from research.core.simulation.nna_inference import create_research_inference_model
        from research.core.simulation.gpu.nna import infer_windows
        fields = ('OPENPRICE','HIGHPRICE','LOWPRICE','CLOSEPRICE','VOLBASE','VOLQUOTE')
        inputs = [dict(source='raw',target='kline',field=field,normalization='zscore' if index<4 else 'maxabs')
                  for index,field in enumerate(fields)]
        metadata = dict(formatVersion=2,analysisScope='interval',neuralNetworkType='MLP',nKlines=8,
                        hiddenSize=8,inputs=inputs,device='cpu')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(933)
            metadata['stateDict'] = createModel(metadata).state_dict()
        model = create_research_inference_model(metadata,device='cuda')
        windows = torch.arange(5*8*6,dtype=torch.float64,device='cuda').reshape(5,8,6)
        windows[1] = 0
        windows[2,0,0] = float('nan')
        reference = windows.clone()
        valid = torch.isfinite(windows).all(dim=(1,2))
        for index,spec in enumerate(inputs):
            values = windows[:,:,index]
            if spec['normalization']=='zscore':
                offset,scale = values.mean(dim=1,keepdim=True),values.std(dim=1,unbiased=False,keepdim=True)
            else:
                offset,scale = 0,values.abs().amax(dim=1,keepdim=True)
            reference[:,:,index] = torch.where(scale==0,0,(values-offset)/scale)
        reference = reference.to(torch.float32)
        valid &= torch.isfinite(reference).all(dim=(1,2))
        reference = torch.where(valid[:,None,None],reference,0)
        expected = model.forward(inputData=reference)
        captured = []
        original = model.forward
        def capture(inputData):
            captured.append(inputData.clone())
            return original(inputData=inputData)
        with mock.patch.object(model,'forward',side_effect=capture),\
             mock.patch('torch.tensor',side_effect=AssertionError('Contiguous groups require no device indices')):
            predicted,usable = infer_windows(model,windows)
        self.assertTrue(torch.equal(captured[0],reference))
        self.assertTrue(torch.equal(predicted,expected))
        self.assertTrue(torch.equal(usable,valid.to(torch.uint8)))

    def testResearchNormalizationReleasesFP64CopiesBeforeInference(self):
        from research.core.simulation.gpu.nna import infer_windows
        observed = []
        class Model:
            inference_precision = 32
            _research_inference = True
            def getInputs(self):
                return [dict(normalization='minmax') for _ in range(300)]
            def forward(self,inputData):
                observed.append(torch.cuda.memory_allocated(inputData.device))
                return torch.sigmoid(inputData.mean(dim=(1,2)))[:,None]
        windows = torch.arange(16*100*300,dtype=torch.float64,device='cuda').reshape(16,100,300)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated(windows.device)
        predicted,valid = infer_windows(Model(),windows)
        self.assertEqual(tuple(predicted.shape),(16,1))
        self.assertTrue(bool(valid.all()))
        # Only the FP32 prepared inputs and small validity buffers should be
        # live at model entry, rather than a second full FP64 window matrix.
        self.assertLessEqual(observed[0]-baseline,windows.numel()*4+1024*1024)

    def testResearchBatchCapacityUsesRemainingBudgetAndFreeVRAMOnlyForNativeResearchCUDA(self):
        from types import SimpleNamespace
        from research.core.simulation.gpu.nna import inference_batch_capacity
        model = SimpleNamespace(inference_precision=32,_research_inference=True,inference_workspace_bytes_per_row=44*2**20)
        with mock.patch('torch.cuda.mem_get_info',return_value=(2*2**30,2*2**30)) as available:
            capacity = inference_batch_capacity(model,100,300,max_bytes=1024*2**20,device='cuda',reserved_bytes=2**20,batch_size=4)
            self.assertEqual(capacity,4)
            self.assertLessEqual(capacity*(100*300*40+8+44*2**20),511*2**20)
            available.assert_called_once()
        with mock.patch('torch.cuda.mem_get_info',return_value=(2*2**30,2*2**30)):
            with self.assertRaisesRegex(MemoryError,'batchSize=128'):
                inference_batch_capacity(model,100,300,max_bytes=1024*2**20,device='cuda',reserved_bytes=2**20)
        with mock.patch('torch.cuda.mem_get_info',return_value=(2**20,2**30)):
            with self.assertRaisesRegex(MemoryError,'Requested GPU NNA batchSize=128 requires 6059181056 bytes; available batch memory budget is 786432 bytes'):
                inference_batch_capacity(model,100,300,max_bytes=1024*2**20,device='cuda')
        with mock.patch('torch.cuda.mem_get_info') as available:
            for precision,device in ((32,'cuda'),(16,'cuda'),(32,'cpu')):
                model.inference_precision = precision
                model._research_inference = False
                with self.subTest(precision=precision,device=device),self.assertRaises(MemoryError):
                    inference_batch_capacity(model,100,300,max_bytes=1024*2**20,device=device)
            available.assert_not_called()

    def testResearchWideRepeatedInputsKeepOriginalWindowsAndNormalizationExact(self):
        from common.neural_networks.inference import createModel
        from research.core.simulation.nna_inference import create_research_inference_model
        from research.core.simulation.gpu import streaming_nna
        from research.core.simulation.gpu.nna import market_windows
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        base = [dict(source='raw',target='metric',field='OPENINTEREST',normalization='minmax'),
                dict(source='aggregated',target='kline',field='VOLBASE',intervalID=0,normalization='maxabs'),
                dict(source='analysis',target='EMA_0',field='EMA',intervalID=0,normalization='zscore'),
                dict(source='raw',target='kline',field='CLOSEPRICE',normalization='none'),
                dict(source='raw',target='kline',field='VOLBASETAKERBUY',normalization='minmax'),
                dict(source='analysis',target='SMA_0',field='SMA',intervalID=0,normalization='minmax')]
        metadata = dict(formatVersion=2,analysisScope='interval',neuralNetworkType='MLP',nKlines=5,
                        hiddenSize=8,inputs=base*50,device='cpu')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(871)
            metadata['stateDict'] = createModel(metadata).state_dict()
        model = create_research_inference_model(metadata,device='cuda')
        raw = marketRows(59,missing=True)
        raw = {name:{stamp+60:[row[0]+60,row[1]+60,*row[2:]] for stamp,row in table.items()}
               for name,table in raw.items()}
        feature = FeatureSpec('score',0,'indicator','NNA','NNA',(('nnCode','wide'),),closed=False)
        parameters = {'TEST':{0:{'SMA_0':{'nSamples':3},'EMA_0':{'nSamples':3}}}}
        context = prepare_market({'TEST':raw},{'TEST':PRECISIONS},(feature,),models={'wide':model},
                                 analysis_parameters=parameters)
        stream = streaming_nna.StreamingNNA({'TEST':PRECISIONS},{'TEST':(feature,)},models={'wide':model},
                                            analysis_parameters=parameters,max_bytes=128*2**20)
        windows, normalized = [], []
        original_infer, original_forward = streaming_nna.infer_windows, model.forward
        def capture_inputs(inputData):
            normalized.append(inputData.clone())
            return original_forward(inputData)
        def capture_windows(selected,values):
            windows.append(values.clone())
            return original_infer(selected,values)
        try:
            expected = market_windows(context,'TEST',model,range(59))
            reference = expected.clone()
            valid = torch.isfinite(expected).all(dim=(1,2))
            # Preserve the original per-column implementation as the independent
            # reference, including its zscore reduction and FP32 boundary.
            for index,spec in enumerate(metadata['inputs']):
                values = expected[:,:,index]
                kind = spec['normalization']
                if kind == 'minmax':
                    offset = values.amin(dim=1,keepdim=True)
                    scale = values.amax(dim=1,keepdim=True)-offset
                elif kind == 'maxabs':
                    offset = 0
                    scale = values.abs().amax(dim=1,keepdim=True)
                elif kind == 'zscore':
                    offset = values.mean(dim=1,keepdim=True)
                    scale = values.std(dim=1,unbiased=False,keepdim=True)
                else:continue
                reference[:,:,index] = torch.where(scale==0,0,(values-offset)/scale)
            reference = reference.to(torch.float32)
            valid &= torch.isfinite(reference).all(dim=(1,2))
            reference = torch.where(valid[:,None,None],reference,0)
            stamps = tuple(raw['kline'])
            with mock.patch.object(streaming_nna,'infer_windows',side_effect=capture_windows),\
                 mock.patch.object(model,'forward',side_effect=capture_inputs):
                begin = 0
                for end in (1,4,11,28,48,58,59):
                    piece = {name:{stamp:table[stamp] for stamp in stamps[begin:end]} for name,table in raw.items()}
                    stream.prepare({'TEST':piece})
                    begin = end
            torch.testing.assert_close(torch.cat(windows),expected,rtol=0,atol=0,equal_nan=True)
            self.assertTrue(torch.equal(torch.cat(normalized),reference))
            tails = stream.history['TEST','wide']
            self.assertEqual(len({value[1].data_ptr() for value in tails.values()}),6)
        finally:
            stream.clear()
            context.clear()

    def testLargeResearchNNAIntervals(self):
        """Opt-in: independent model lifetimes, 100 MB weights, 30,000 input values."""
        import gc
        import json
        import os
        import time
        from common.neural_networks.inference import createModel,createInferenceModel
        from common.neural_networks.features import evaluateNNA
        from research.core.simulation.nna_inference import create_research_inference_model
        from research.core.simulation.gpu.streaming_nna import StreamingNNA
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        if os.environ.get('ATM_RESEARCH_LARGE_NNA') != 'confirm':
            self.skipTest('Opt-in large FP32 inference models with FP64 market inputs')
        bars = int(os.environ.get('ATM_RESEARCH_NNA_BARS', '145'))
        profile = os.environ.get('ATM_RESEARCH_NNA_STAGES')=='confirm'
        self.assertTrue(145 <= bars <= 43201)
        rows = marketRows(bars)
        stamps = tuple(rows['kline'])
        inputs = [dict(source='raw',target='kline',field=field,normalization='minmax')
                  for _ in range(50) for field in ('OPENPRICE','HIGHPRICE','LOWPRICE','CLOSEPRICE','VOLBASE','VOLBASETAKERBUY')]
        feature = FeatureSpec('score',0,'indicator','NNA','NNA',(('nnCode','benchmark'),),closed=False)
        sizes = {'MLP':833, 'CNN':27716, 'RNN':min(range(4700,5001),key=lambda h:abs(4*(h*h+303*h+1)-100000000))}
        for kind, size in sizes.items():
            with self.subTest(kind=kind):
                metadata = dict(formatVersion=2,analysisScope='interval',neuralNetworkType=kind,
                                nKlines=100,hiddenSize=size,inputs=inputs,device='cpu')
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(7149)
                    metadata['stateDict'] = createModel(metadata).state_dict()
                sample = sorted({99,100,128,bars//2 if bars>200 else 123,bars-1})
                original_cpu = createInferenceModel(metadata,device='cpu')
                with _NNACheckpoints(original_cpu,enabled=profile) as original_cpu_stages:
                    original_expected = [original_cpu_stages.call('evaluation_total',evaluateNNA,
                        original_cpu,stamps[i],rows,{}, {},.5,2) for i in sample]
                del original_cpu
                cpu = create_research_inference_model(metadata, device='cpu')
                with _NNACheckpoints(cpu,enabled=profile) as cpu_stages:
                    expected = [cpu_stages.call('evaluation_total',evaluateNNA,cpu,stamps[i],rows,{}, {},.5,2) for i in sample]
                self.assertTrue(all(value is not None for value in expected))
                del cpu
                baseline = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                gpu = create_research_inference_model(metadata, device='cuda')
                stream = StreamingNNA({'TEST':PRECISIONS},{'TEST':(feature,)},models={'benchmark':gpu},
                                      precision=64, max_bytes=1024*2**20)
                try:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    chunks = []
                    with _NNACheckpoints(gpu,stream=stream,enabled=profile) as gpu_stages:
                        for begin in range(0,bars,720):
                            piece = {key:{stamp:table[stamp] for stamp in stamps[begin:begin+720]}
                                     for key,table in rows.items()}
                            chunks.append(stream.prepare({'TEST':piece})['TEST'][('benchmark',.5,2)])
                    output = torch.cat(chunks)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    self.assertTrue(output[:99].isnan().all())
                    self.assertTrue(output[99:].isfinite().all())
                    observed = output[sample].cpu().tolist()
                    capacity = stream.last_batch_capacity['TEST','benchmark']
                    report = dict(kind=kind,bars=bars,checked=sample,inference_precision=32,market_precision=64,
                        model_bytes=gpu.parameter_bytes,elapsed=elapsed,kips=bars/elapsed/1000,
                        peak_bytes=torch.cuda.max_memory_allocated()-baseline,batch_capacity=capacity,
                        valid=int(output.isfinite().sum()),distinct=int(output[99:].unique().numel()),
                        cpu_scores=expected,gpu_scores=observed,
                        cross_device_mismatches=sum(left!=right for left,right in zip(expected,observed)),
                        cross_device_mismatch_ratio=sum(left!=right for left,right in zip(expected,observed))/len(sample),
                        cross_device_maximum=max(abs(left-right) for left,right in zip(expected,observed)),
                        original_cpu_reproduced=expected==original_expected,original_cpu_scores=original_expected,
                        checkpoints=dict(original_cpu=original_cpu_stages.report(),cpu=cpu_stages.report(),gpu=gpu_stages.report()))
                    saved_output = output.cpu()
                    del chunks,output
                finally:
                    stream.clear()
                    del gpu,stream
                    gc.collect()
                # Run the original GPU FP32 factory independently, over the
                # same market and the same native batch size. No observed CPU
                # inputs/predictions are supplied to this GPU execution.
                from research.core.simulation.gpu.pipeline import prepare_market
                from research.core.simulation.gpu.nna import precompute_market_nna
                original_gpu = createInferenceModel(metadata,device='cuda')
                context = prepare_market({'TEST':rows},{'TEST':PRECISIONS},(feature,),
                    models={'benchmark':original_gpu},precision=64,max_bytes=1024*2**20)
                try:
                    original_output = precompute_market_nna(context,'TEST',{'nnCode':'benchmark'},
                        batch_size=capacity,max_batch_bytes=128*2**20)['NNA'].cpu()
                    same = (saved_output==original_output)|(saved_output.isnan()&original_output.isnan())
                    report.update(original_gpu_reproduced=bool(same.all()),
                        original_gpu_mismatches=int((~same).sum()),
                        original_gpu_scores=original_output[sample].tolist())
                finally:
                    context.clear()
                    del original_gpu,context
                print('RESEARCH_NNA_LARGE',json.dumps(report),flush=True)
                self.assertTrue(report['original_cpu_reproduced'],'Original CPU FP32 changed')
                self.assertTrue(report['original_gpu_reproduced'],'Original GPU FP32 changed')
                self.assertEqual(observed,expected)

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

    def _compare_serial(self, cases, rows = None):
        from research.core.simulation.gpu.streaming import IndicatorContinuation, _continuation_source
        from research.core.simulation.gpu.parallel_analysis import ParallelIndicatorKernel
        from research.core.simulation.gpu.runtime import compile_kernel
        rows = marketRows(bars = 1024, missing = True) if rows is None else rows
        # Delayed MA/WOI initialization must still scan historical raw rows when
        # the first valid window arrives in a later chunk.
        for index in range(30):
            rows['kline'][index * 60][5] = None
            rows['depth'][index * 60][6] = None
        for index in range(320, 355):
            rows['kline'][index * 60][7] = 0.
        partitions = ((1, 2, 4, 7, 19, 20, 31, 128, 129, 600, 601, 1023, 1024),
                      (513, 514, 1023, 1024))
        for precision in (16, 32, 64):
            tables = cudaTables(rows, 64 if precision==64 else 32)
            for code, parameters in cases:
                # Compile the existing scalar continuation directly as the
                # reference; product code and canonical kernels are unchanged.
                from research.core.simulation.gpu.precision import effective_analysis_precision
                effective = effective_analysis_precision(precision)
                source = 'typedef ' + ('double' if effective == 64 else 'float') + ' real;\n' + _continuation_source(code)
                if effective==16:
                    from research.core.simulation.gpu.analysis_fp16 import apply_fp16_source
                    source=apply_fp16_source(source,code,kind='continuation')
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



from gpu_indicators.sma import SMAParallelTests

from gpu_indicators.ema import EMAParallelTests

from gpu_indicators.wma import WMAParallelTests

from gpu_indicators.volume import VolumeParallelTests

from gpu_indicators.tpd import TPDParallelTests

from gpu_indicators.psar import PSARParallelTests

from gpu_indicators.swing import SwingParallelTests

from gpu_indicators.mst import MSTParallelTests

from gpu_indicators.mmacd import MMACDParallelTests

from gpu_indicators.bollinger import BollingerParallelTests

from gpu_indicators.nes import NESParallelTests

from gpu_indicators.woi import WOIParallelTests

from gpu_indicators.dmi_adx import DMIxADXParallelTests

from gpu_indicators.parameters import ModuleParameterPackingTests


def _native_nna_scores(predictions):
    """Use the production CUDA score curve without modifying predictions."""
    import ctypes
    from research.core.simulation.gpu.analysis import _HEADER
    from research.core.simulation.gpu.runtime import compile_kernel
    path=PROJECT/'sys/data/common/market-analysis/neural_network_analysis/analysis.cu'
    kernel=compile_kernel('typedef float real;\ntypedef float score_type;\n'+_HEADER+
        path.read_text(encoding='utf-8'),'score_nna',device=predictions.device)
    count=predictions.numel()
    valid=torch.ones(count,device=predictions.device,dtype=torch.uint8)
    output=torch.empty(count,device=predictions.device,dtype=torch.float32)
    kernel((count+127)//128,128,(predictions.contiguous(),valid,output,ctypes.c_int(count),
        ctypes.c_int(0),ctypes.c_double(.5),ctypes.c_int(2)))
    return output


class NativeNNAHardwareProfileTests(unittest.TestCase):
    def testFP8FP16FP32MLPCNNRNNNativeHardwareProfile(self):
        """Opt-in hardware acceptance: unsupported native execution is a failure."""
        import json
        import os
        import time
        from common.neural_networks.inference import createModel,createInferenceModel
        from research.core.simulation.nna_inference import create_research_inference_model
        if os.environ.get('ATM_RESEARCH_NATIVE_NNA')!='confirm':
            self.skipTest('Set ATM_RESEARCH_NATIVE_NNA=confirm for native FP8/16/32 acceptance')
        self.assertTrue(torch.cuda.is_available(),'Native hardware acceptance requires CUDA; no fallback')
        size=os.environ.get('ATM_RESEARCH_NNA_PROFILE_SIZE','small')
        self.assertIn(size,('small','large'))
        large=size=='large'
        window,fields=(100,300) if large else (8,6)
        rows=int(os.environ.get('ATM_RESEARCH_NNA_PROFILE_ROWS','16' if large else '128'))
        batch=int(os.environ.get('ATM_RESEARCH_NNA_PROFILE_BATCH','8' if large else '32'))
        repeats=int(os.environ.get('ATM_RESEARCH_NNA_PROFILE_REPEATS','1' if large else '3'))
        self.assertTrue(1<=rows<=4096 and 1<=batch<=128 and 1<=repeats<=20)
        sizes={'MLP':833,'CNN':27716,
            'RNN':min(range(4700,5001),key=lambda h:abs(4*(h*h+303*h+1)-100000000))} if large else dict.fromkeys(('MLP','CNN','RNN'),32)
        values=torch.arange(rows*window*fields,device='cuda',dtype=torch.float32).reshape(rows,window,fields)
        values=torch.sin(values*.017)*.75+torch.cos(values*.031)*.125
        for network,hidden in sizes.items():
            metadata=dict(formatVersion=2,analysisScope='interval',neuralNetworkType=network,
                nKlines=window,hiddenSize=hidden,device='cpu',inputs=[dict(source='raw',target='kline',
                    field=('OPENPRICE','HIGHPRICE','LOWPRICE','CLOSEPRICE','VOLBASE','VOLBASETAKERBUY')[i%6],
                    normalization='none') for i in range(fields)])
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(7149)
                metadata['stateDict']=createModel(metadata).state_dict()
            original=createInferenceModel(metadata,device='cuda')
            reference=torch.cat([original.forward(values[i:i+batch]) for i in range(0,rows,batch)])
            reference_scores=_native_nna_scores(reference)
            del original
            torch.cuda.synchronize()
            for bits in (32,16,8):
                with self.subTest(network=network,precision=bits):
                    baseline=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    started=time.perf_counter()
                    try:
                        model=create_research_inference_model(metadata,device='cuda',precision=bits)
                    except (RuntimeError,NotImplementedError) as error:
                        print('NATIVE_NNA_PROFILE '+json.dumps(dict(network=network,precision=bits,
                            native_execution=False,error=str(error),device=torch.cuda.get_device_name(),
                            capability=torch.cuda.get_device_capability())),flush=True)
                        raise
                    torch.cuda.synchronize()
                    load_seconds=time.perf_counter()-started
                    inner=model._InferenceModel__model
                    calls=0
                    if bits==8:
                        native=torch._scaled_mm
                        def observed(left,right,**options):
                            nonlocal calls
                            self.assertEqual(left.dtype,torch.float8_e4m3fn)
                            self.assertEqual(right.dtype,torch.float8_e4m3fn)
                            self.assertEqual(options['out_dtype'],torch.float32)
                            self.assertIs(options['use_fast_accum'],False)
                            calls+=1
                            return native(left,right,**options)
                        with mock.patch('torch._scaled_mm',side_effect=observed):
                            model.forward(values[:min(rows,batch)])
                        self.assertGreater(calls,0,'FP8 must execute native E4M3 GEMM')
                    else:
                        dtype=torch.float16 if bits==16 else torch.float32
                        self.assertTrue(all(p.device.type=='cuda' and p.dtype==dtype for p in inner.parameters()))
                        def observed(module,inputs,output):
                            nonlocal calls
                            self.assertEqual(inputs[0].dtype,dtype)
                            self.assertEqual(output.dtype,dtype)
                            self.assertEqual(output.device.type,'cuda')
                            calls+=1
                        hook=inner.register_forward_hook(observed)
                        try:model.forward(values[:min(rows,batch)])
                        finally:hook.remove()
                        self.assertGreater(calls,0)
                    torch.cuda.synchronize()
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    begin.record()
                    started=time.perf_counter()
                    for _ in range(repeats):
                        prediction=torch.cat([model.forward(values[i:i+batch]) for i in range(0,rows,batch)])
                    end.record();end.synchronize()
                    seconds=time.perf_counter()-started
                    cuda_seconds=begin.elapsed_time(end)/1000
                    peak=torch.cuda.max_memory_allocated()
                    score_started=time.perf_counter()
                    scores=_native_nna_scores(prediction)
                    torch.cuda.synchronize()
                    score_seconds=time.perf_counter()-score_started
                    delta=(prediction-reference).double()
                    errors=int((prediction!=reference).sum())
                    score_errors=int((scores!=reference_scores).sum())
                    self.assertTrue(bool(torch.isfinite(prediction).all()))
                    self.assertEqual(prediction.dtype,torch.float32)
                    print('NATIVE_NNA_PROFILE '+json.dumps(dict(network=network,precision=bits,
                        native_execution=True,native_probe_calls=calls,size=size,rows=rows,window=window,fields=fields,
                        input_kind='deterministic prepared FP32 GPU windows; normalization none',
                        weights_kind='seeded synthetic saved FP32 state',seed=7149,
                        input_values_per_row=window*fields,batch=batch,repeats=repeats,
                        saved_fp32_weight_bytes=sum(v.numel()*v.element_size() for v in metadata['stateDict'].values()),
                        model_bytes=model.parameter_bytes,load_seconds=load_seconds,seconds=seconds,
                        cuda_seconds=cuda_seconds,kips=rows*repeats/seconds/1000,score_seconds=score_seconds,
                        baseline_bytes=baseline,peak_bytes=peak,incremental_peak_bytes=peak-baseline,
                        exact_prediction_percent=100*(1-errors/rows),prediction_mismatches=errors,
                        prediction_error_percent=100*errors/rows,mae=float(delta.abs().mean()),
                        rmse=float(delta.square().mean().sqrt()),maximum=float(delta.abs().max()),
                        relative_l2_error_percent=float(delta.norm()/reference.double().norm().clamp_min(1e-30)*100),
                        exact_score_percent=100*(1-score_errors/rows),score_mismatches=score_errors,
                        score_maximum=float((scores-reference_scores).abs().max()),
                        direction_agreement_percent=float((scores.sign()==reference_scores.sign()).double().mean()*100),
                        device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
                        torch_version=torch.__version__,cuda_version=torch.version.cuda)),flush=True)
                    if bits==32:
                        self.assertTrue(torch.equal(prediction,reference),'Original GPU FP32 prediction changed')
                        self.assertTrue(torch.equal(scores,reference_scores),'Original GPU FP32 score changed')
                    del model,inner,prediction,scores
            del metadata,reference,reference_scores


class NativePrecisionAcceptanceTests(unittest.TestCase):
    def testAllEffectiveSimulationAndOptimizationPrecisionCombinationsExecute(self):
        """51 request groups exercise FP32 analysis minimum and independent fields."""
        import asyncio
        import io
        import json
        import os
        import time
        from contextlib import redirect_stdout
        from copy import deepcopy
        from types import SimpleNamespace
        from research.core.cli import gpu_jobs
        from research.core.cli.commands import ResearchCommands,precision_selection
        from research.core.optimization.parameter_optimizer import ParameterSpace,ParameterSpec,SimulationObjective
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.pipeline import build_analysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.analysis import precompute_nna
        from research.core.simulation.gpu.strategy_precision import quantize_strategy_parameters
        from research.core.simulation.nna_inference import create_research_inference_model
        if os.environ.get('ATM_RESEARCH_NATIVE_PRECISIONS')!='confirm':
            self.skipTest('Set ATM_RESEARCH_NATIVE_PRECISIONS=confirm for all native precision groups')
        self.assertTrue(torch.cuda.is_available(),'Native acceptance requires CUDA; no fallback')
        metadata=ResearchInferencePolicyTests.metadata('MLP')
        models={bits:create_research_inference_model(metadata,device='cuda',precision=bits) for bits in (32,16,8)}
        space=ParameterSpace([ParameterSpec('scale',.4,.6,decimals=4)],['BTCUSDT'])
        candidate=torch.tensor([[.5001],[.6]],device='cuda',dtype=torch.float64)
        raw=marketRows(16)
        feature=(FeatureSpec('mean',0,'indicator','SMA','SMA',(('nSamples',2),)),)
        fp32_features=build_analysis({'BTCUSDT':raw},{'BTCUSDT':PRECISIONS},feature,
            precision=32,engine_precision=64).features
        cases=[('simulation',engine,analysis,coefficient,inference) for engine in (32,64)
            for analysis in (16,32,64) if analysis<=engine
            for coefficient in (16,32,64) if coefficient<=engine for inference in (8,16,32)]
        cases += [('optimization',32,analysis,coefficient,inference)
            for analysis in (16,32) for coefficient in (16,32) for inference in (8,16,32)]
        self.assertEqual(len(cases),51)
        self.assertEqual(len(set(cases)),51)
        for kind,engine,analysis,coefficient,inference in cases:
            with self.subTest(kind=kind,engine=engine,analysis=analysis,
                              strategy_parameter=coefficient,inference=inference):
                request=dict(strategy='target',symbols={'BTCUSDT':dict(market_fee=0,limit_fee=0)},
                    data=dict(prices='prices.npy',analysis='analysis.npy'),enginePrecision=engine,
                    analysisPrecision=analysis,strategyParameterPrecision=coefficient,
                    inferencePrecision=inference,initialBalance=1000.)
                if kind=='simulation':request['parameters']=[[.5001]]
                else:request['parameterSpecs']=[dict(name='scale',minimum=.4,maximum=.6,decimals=4)]
                shown,notices=[],[]
                console=SimpleNamespace(pathProject=PROJECT,show=shown.append,notify=notices.append)
                commands=object.__new__(ResearchCommands)
                commands.console=console
                async def decline(prompt):return 'n'
                with mock.patch.object(gpu_jobs,'safe_path',side_effect=lambda root,name,suffix:Path(root)/name),\
                     mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(request)):
                    command='simulation gpu start' if kind=='simulation' else 'optimization start'
                    self.assertTrue(asyncio.run(commands.readCommand(command+' --file native_precision_acceptance.json',decline)))
                    job=gpu_jobs.prepare(PROJECT,'native_precision_acceptance.json',kind)
                selection=precision_selection(dict(job['input'],device='GPU'),kind=kind,
                    requested=job['_requestedPrecisions'],groups=job['_precisionGroups'])
                self.assertEqual([selection['selected'][name] for name in
                    ('enginePrecision','analysisPrecision','strategyParameterPrecision','inferencePrecision')],
                    [engine,max(32,analysis),coefficient,inference])
                if analysis == 16:
                    self.assertEqual(len(selection['adjustments']),1)
                    self.assertIn('analysisPrecision FP16 raised to FP32',selection['adjustments'][0])
                else:
                    self.assertEqual(selection['adjustments'],[])
                self.assertEqual(len(shown),1,notices)
                self.assertEqual(shown[0]['precisionSelection'],selection)
                self.assertEqual(notices,['GPU start canceled.'])
                gpu_jobs._require_job_precision(job,kind)
                prepared=build_analysis({'BTCUSDT':raw},{'BTCUSDT':PRECISIONS},feature,
                    precision=analysis,engine_precision=engine)
                self.assertEqual(prepared.prices.dtype,torch.float64 if engine==64 else torch.float32)
                self.assertEqual(prepared.features.dtype,torch.float64 if analysis==64 else torch.float32)
                if analysis in (16,32):
                    torch.testing.assert_close(prepared.features,fp32_features,rtol=0,atol=0,equal_nan=True)
                inputs=prepared.prices[0,:,3:4].to(torch.float32)
                scores=precompute_nna(models[inference],inputs,precision=analysis,batch_size=8)['NNA']
                self.assertEqual(models[inference].inference_precision,inference)
                self.assertEqual(models[inference].inference_dtype,
                    {8:torch.float8_e4m3fn,16:torch.float16,32:torch.float32}[inference])
                self.assertEqual(scores.dtype,prepared.features.dtype)
                finite=torch.isfinite(scores)&torch.isfinite(prepared.features[0,:,0])
                controls=torch.stack((torch.where(finite,torch.ones_like(scores),torch.zeros_like(scores)),
                    torch.where(finite,.25+scores.abs().clamp(max=.5),torch.zeros_like(scores))),dim=1).unsqueeze(0)
                torch.cuda.synchronize()
                started=time.perf_counter()
                quantized=[]
                def observe_coefficients(strategy,values,bits,*,device):
                    self.assertEqual(bits,coefficient)
                    actual=quantize_strategy_parameters(strategy,values,bits,device=device)
                    original=torch.as_tensor(values,device=device,
                        dtype=values.dtype if isinstance(values,torch.Tensor) else torch.float64)
                    selected={16:torch.float16,32:torch.float32,64:torch.float64}[bits]
                    expected=original.to(selected).to(actual.dtype)
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                    quantized.append(actual.detach().clone())
                    return actual
                with mock.patch('research.core.simulation.gpu.strategy_precision.quantize_strategy_parameters',
                                side_effect=observe_coefficients):
                    if kind=='simulation':
                        result=GPUSimulator().evaluate(prepared.prices,controls,[[.5001]],job['configs'],
                            strategy=job['_strategy'],initial_balance=1000.,record_events=True,
                            engine_precision=engine,analysis_precision=analysis,
                            strategy_parameter_precision=coefficient,inference_precision=inference)
                        self.assertEqual(result.positions.dtype,prepared.prices.dtype)
                        self.assertEqual(result.stats.dtype,torch.float64)
                        balance=float(result.field('wallet_balance')[0]);trades=int(result.field('trade_count')[0])
                        self.assertGreater(len(result.fill_events()),0)
                    else:
                        objective=SimulationObjective(space,prepared.prices,job['configs'],strategy_parameters=('scale',),
                            strategy=job['_strategy'],analysis=controls,initial_balance=1000.,record_metrics=True,
                            engine_precision=engine,analysis_precision=analysis,
                            strategy_parameter_precision=coefficient,inference_precision=inference)
                        self.assertEqual((objective.enginePrecision,objective.analysisPrecision,
                            objective.strategyParameterPrecision,objective.inferencePrecision),
                            (engine,max(32,analysis),coefficient,inference))
                        evaluated=objective(candidate)
                        self.assertEqual(tuple(evaluated.shape),(2,))
                        self.assertTrue(bool(torch.isfinite(evaluated).all()))
                        balance=objective.best_metrics['finalBalance'];trades=objective.best_metrics['nTrades']
                self.assertGreater(len(quantized),0,'Execution did not round its strategy coefficients')
                torch.cuda.synchronize()
                self.assertTrue(math.isfinite(balance));self.assertGreater(trades,0)
                print('NATIVE_PRECISION_ACCEPTANCE '+json.dumps(dict(kind=kind,precision_selection=selection,
                    bars=16,candidates=1 if kind=='simulation' else 2,nn_type='MLP',
                    balance=balance,trades=trades,seconds=time.perf_counter()-started,
                    price_dtype=str(prepared.prices.dtype),analysis_dtype=str(prepared.features.dtype),
                    inference_dtype=str(models[inference].inference_dtype),native_execution=True)),flush=True)
        for kind,engine in (('simulation',32),('optimization',32)):
            output=io.StringIO()
            with redirect_stdout(output),self.assertWarns(UserWarning):
                groups=gpu_jobs._job_precision_groups(dict(enginePrecision=engine,analysisPrecision=64,
                    strategyParameterPrecision=64,inferencePrecision=32),kind,announce=True)
            self.assertIn('lowered',output.getvalue())
            self.assertEqual(groups.analysis,engine)
            self.assertEqual(groups.strategy_parameter,engine)
            self.assertEqual(groups.inference,32)
            self.assertEqual(len(groups.adjustments),2)


class NvrtcCUDA13DiscoveryTests(unittest.TestCase):
    def _load(self,platform,entries,accepted):
        from pathlib import PurePosixPath
        from types import SimpleNamespace
        from research.core.simulation.gpu import runtime
        searched,attempted=[],[]
        class LibraryPath(PurePosixPath):
            def resolve(self):return self
            def glob(self,pattern):
                searched.append((str(self),pattern))
                return [LibraryPath(path) for path in entries.get(str(self),())]
        library=object()
        def load(name):
            attempted.append(name)
            if name==accepted:return library
            raise OSError('Unavailable fixture library')
        platform_api=SimpleNamespace(name=platform,environ={},add_dll_directory=mock.Mock())
        with mock.patch.object(runtime,'Path',LibraryPath),\
             mock.patch.object(runtime,'os',platform_api),\
             mock.patch.object(runtime,'find_library',return_value=None),\
             mock.patch.object(runtime,'ctypes',SimpleNamespace(CDLL=load)):
            loaded,handles=runtime._loadNvrtc(SimpleNamespace(__file__='/site-packages/torch/__init__.py'))
        self.assertIs(loaded,library)
        self.assertEqual(handles,[])
        return searched,attempted

    def testLinuxCUDA13WheelLibraryIsFoundWithoutLoadingBuiltins(self):
        directory='/site-packages/nvidia/cu13/lib'
        library=directory+'/libnvrtc.so.13'
        searched,attempted=self._load('posix',{directory:[directory+'/libnvrtc-builtins.so.13',library]},library)
        self.assertIn((directory,'libnvrtc.so*'),searched)
        self.assertEqual(attempted,[library])

    def testLinuxCUDA12KeepsPriorityAndCUDA13SonameIsAnAdditionalFallback(self):
        older='/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12'
        newer='/site-packages/nvidia/cu13/lib/libnvrtc.so.13'
        _,attempted=self._load('posix',{'/site-packages/nvidia/cuda_nvrtc/lib':[older],
            '/site-packages/nvidia/cu13/lib':[newer]},older)
        self.assertEqual(attempted,[older])
        _,attempted=self._load('posix',{},'libnvrtc.so.13')
        self.assertEqual(attempted,['libnvrtc.so','libnvrtc.so.12','libnvrtc.so.11.2','libnvrtc.so.13'])

    def testWindowsKeepsItsExistingDLLCandidates(self):
        searched,attempted=self._load('nt',{},'nvrtc64_120_0.dll')
        self.assertEqual(attempted,['nvrtc64_120_0.dll'])
        self.assertTrue(all('cu13' not in directory and pattern=='nvrtc64_*.dll'
            for directory,pattern in searched))


class NvrtcCUDA13ABITests(unittest.TestCase):
    def testCUDA13ScorePointerAnnotationsKeepTheirEightByteArgumentWidth(self):
        from research.core.simulation.gpu import runtime
        ptx=b'''
.visible .entry score_nna(
 .param .u64 .ptr .align 1 score_nna_param_0,
 .param .u64 .ptr .align 1 score_nna_param_1,
 .param .u64 .ptr .align 1 score_nna_param_2,
 .param .u32 score_nna_param_3,
 .param .u32 score_nna_param_4,
 .param .f64 score_nna_param_5,
 .param .u32 score_nna_param_6
) { }
'''
        self.assertEqual(runtime._parameterSizes(ptx,'score_nna'),(8,8,8,4,4,8,4))

    def testPointerStateSpacesAndPointeeAlignmentPreserveLegacyScalarAndArrayWidths(self):
        from research.core.simulation.gpu import runtime
        for space in ('',' .const',' .global',' .local',' .shared'):
            for alignment in ('',' .align 1',' .align 16'):
                with self.subTest(space=space,alignment=alignment):
                    self.assertEqual(runtime._parseParameterSizes('.param .u64 .ptr'+space+alignment+' pointer'),(8,))
        self.assertEqual(runtime._parseParameterSizes(
            '.param .u32 .ptr.global.align 16 pointer, .param .align 8 .b8 values[16], '
            '.param .s32 count, .param .f32 value, .param .u64 address'),(4,16,4,4,8))

    def testUnsupportedPointerAnnotationsAndMalformedWidthsStillFailClosed(self):
        from research.core.simulation.gpu import runtime
        for parameter in ('.param .u64 .ptr .texture pointer',
                          '.param .u64 .ptr .global .unknown pointer',
                          '.param .u64 .ptr .align 0 pointer',
                          '.param .u64 .ptr .align 3 pointer',
                          '.param .u16 .ptr pointer',
                          '.param .f64 .ptr pointer',
                          '.param .u128 .ptr pointer',
                          '.param .u64 .align 1 pointer',
                          '.param .u64 .ptr .ptr pointer',
                          '.param .u64 .ptr pointer trailing'):
            with self.subTest(parameter=parameter),self.assertRaisesRegex(RuntimeError,'Unsupported CUDA kernel parameter ABI'):
                runtime._parseParameterSizes(parameter)
