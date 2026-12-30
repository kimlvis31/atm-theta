"""Offline closed-sample timing, mixed-routing and unchanged-source benchmarks."""
import json
import os
from collections import deque
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types
import unittest
from unittest.mock import patch

from live.core.market_analysis import analyzer, currency_analysis, currency_analyses
from test_analyzer_worker import MarketSnapshotIPC
from paper_statistics import _latency_observations
from live.core.market_analysis.currency_analysis_record import CurrencyAnalysisRecord, CurrencyAnalysisStatus
from live.core.market_analysis.analyzer_allocator import AnalyzerAllocator


TARGETS = ('kline', 'depth', 'aggTrade', 'metric')
ROOT = Path(__file__).resolve().parents[2]


class OutputIPC(MarketSnapshotIPC):
    def __init__(self):
        super().__init__()
        self.outputs = []

    def sendFAR(self, **parameters):
        if parameters.get('functionID') == 'onAnalysisGeneration':
            self.outputs.append(parameters['functionParams'])


def rows(timestamp, closed = True):
    result = {}
    for target in TARGETS:
        indexes = currency_analysis.COMMONDATAINDEXES
        row = [1.0] * (indexes['closed'][target] + 2)
        row[indexes['openTime'][target]] = timestamp
        row[1] = timestamp + 59
        row[indexes['closed'][target]] = closed
        row[-1] = currency_analysis.FORMATTEDDATATYPE_STREAMED
        result[target] = tuple(row)
    return result


def ready(module, code, indicators = False, symbol = 'BTCUSDT'):
    ipc = OutputIPC()
    if symbol != 'BTCUSDT':
        ipc.currencies[symbol] = ipc.currencies['BTCUSDT']
    for target in TARGETS:
        ipc.currencies['BTCUSDT'][target + 's_availableRanges'] = [[0, 2000000000]]
    configuration = {}
    if indicators:
        settings = {key + '_Master': False for key in module.analyzers.ANALYSES}
        settings.update(SMA_Master = True, SMA_0_LineActive = True, SMA_0_NSamples = 5,
                        NI_MinCompleteAnalysis = 1, NI_NAnalysisToDisplay = 2)
        configuration[0] = settings
    item = module.CurrencyAnalysis(ipc, code, symbol, 'CONFIG', configuration, '', generationID = 1)
    item._CurrencyAnalysis__checkDataAvailable()
    # Fixture starts after history preparation; real receive/aggregate/generate paths stay intact.
    item._CurrencyAnalysis__status = module.STATUS_ANALYZING
    return item, ipc


def receiver(module, code):
    manager = module.CurrencyAnalyses.__new__(module.CurrencyAnalyses)
    record = CurrencyAnalysisRecord(code, 'BTCUSDT', 'CONFIG', {}, CurrencyAnalysisStatus.ANALYZING,
                                    allocatedAnalyzer = 0, generationID = 1)
    records = {code: record}
    fields = {'currencyAnalyses': records, 'commands': {}, 'uncertainAnalyses': set(),
              'tmConfig': {'print_Warning': False}, 'ipcA': OutputIPC(),
              'linearizedAnalyses': {code: {'lastReceived': None, 'data': {}, 'timestamps': deque()}}}
    fields['allocator'] = AnalyzerAllocator(OutputIPC(), ['ANALYZER0'], records,
                                            lambda *args: None, lambda *args: None,
                                            lambda *args: None, lambda *args: None)
    for name, value in fields.items():
        setattr(manager, '_CurrencyAnalyses__' + name, value)
    return manager


def diagnostic_status(manager):
    """Call each unchanged revision's public status API in offline comparisons."""
    method = getattr(manager, 'getDiagnosticStatus', None)
    return method() if method is not None else manager.getPaperTestStatus()


class AnalysisLatencyTests(unittest.TestCase):
    def test_diagnostic_status_preserves_filters_across_51_indicator_records(self):
        settings = {key + '_Master': False for key in currency_analysis.analyzers.ANALYSES}
        general = dict(settings, SMA_Master = True, SMA_0_LineActive = True, SMA_0_NSamples = 5,
                       NI_MinCompleteAnalysis = 1, NI_NAnalysisToDisplay = 2)
        nna = dict(settings, NNA_Master = True, NNA_0_LineActive = True, NNA_0_NeuralNetworkCode = 'INTERVAL',
                   NNA_0_Alpha = .5, NNA_0_Beta = 2, NI_MinCompleteAnalysis = 1, NI_NAnalysisToDisplay = 2)
        profiles = (('general', {0: general}, 1, []),
                    ('interval_nna', {0: nna}, 0, ['0_NNA_0_NNA']),
                    ('combined_nna', {'combined': {'NNA_0': {'analysisType': 'NNA', 'nnCode': 'COMBINED'}}},
                     0, ['combined_NNA_0_NNA']))
        for profile, configuration, generalCount, nnaKeys in profiles:
            with self.subTest(profile = profile):
                records, states = {}, {}
                for index in range(51):
                    code = (('PAPER_' if index % 2 == 0 else 'LIVE_') + str(index)
                            if index < 50 else 'MEASUREMENT_RKLB_ANALYSIS')
                    symbol = ('BTCUSDT', 'ETHUSDT', 'RKLBUSDT')[index % 3] if index < 50 else 'RKLBUSDT'
                    records[code] = CurrencyAnalysisRecord(code, symbol, 'CONFIG', configuration,
                        CurrencyAnalysisStatus.ANALYZING, allocatedAnalyzer = 0)
                    latest = {'OPENTIME': 1767225600, 'KLINE_CLOSEPRICE': 100.0,
                              '0_SMA_0_VALUE': float(index), '0_NNA_0_NNA': .5, 'combined_NNA_0_NNA': .75}
                    states[code] = {'lastReceived': latest['OPENTIME'], 'data': {latest['OPENTIME']: latest}}
                manager = receiver(currency_analyses, 'PAPER_0')
                manager._CurrencyAnalyses__currencyAnalyses = records
                manager._CurrencyAnalyses__linearizedAnalyses = states
                manager._CurrencyAnalyses__allocator = AnalyzerAllocator(OutputIPC(), ['ANALYZER0'], records,
                    lambda *args: None, lambda *args: None, lambda *args: None, lambda *args: None)

                result = manager.getDiagnosticStatus()
                self.assertEqual([row['code'] for row in result], list(records))
                self.assertEqual(len(result), 51)
                for row in result:
                    self.assertEqual(row['generalIndicatorCount'], generalCount)
                    self.assertEqual(row['generalIndicatorsReady'], generalCount)
                    self.assertEqual(row['missingGeneralIndicators'], [])
                    self.assertEqual([item['key'] for item in row['nna']], nnaKeys)
                    self.assertEqual(row['nnaReady'], bool(nnaKeys))
                for code in ('PAPER_0', 'LIVE_25', 'MEASUREMENT_RKLB_ANALYSIS'):
                    self.assertEqual([row['code'] for row in manager.getDiagnosticStatus(code = code)], [code])
                    self.assertEqual([row['code'] for row in manager.getDiagnosticStatus(
                        code = code, symbols = [records[code].symbol])], [code])
                    self.assertEqual(manager.getDiagnosticStatus(code = code, symbols = ['MISSING']), [])
                self.assertEqual(manager.getDiagnosticStatus(code = 'MISSING'), [])
                self.assertEqual(manager.getDiagnosticStatus(symbols = []), [])
                for symbol in ('BTCUSDT', 'ETHUSDT', 'RKLBUSDT'):
                    self.assertEqual([row['code'] for row in manager.getDiagnosticStatus(symbols = [symbol])],
                                     [code for code, record in records.items() if record.symbol == symbol])
                self.assertFalse(hasattr(manager, 'getPaperTestStatus'))

    def test_general_zero_history_receipt_readiness_and_reset(self):
        code = 'ARBITRARY_LIVE_ANALYSIS'
        manager = receiver(currency_analyses, code)
        manager.attachAccount(code, 'A', lambda **event: None, analysisHistorySize = 0)
        row = {'OPENTIME': 1767225600, 'KLINE_CLOSEPRICE': 100.0, 'custom_signal': 2.0}
        manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', code, row, generationID = 1)
        status = manager.getDiagnosticStatus(strategyInputs = {
            'declared': ('custom_signal',), 'missing': ('not_present',), 'unknown': None})[0]
        self.assertEqual(status['latestOutputTimestamp'], row['OPENTIME'])
        self.assertIsInstance(status['received_ns'], int)
        self.assertEqual(status['strategyInputsReady'], {'declared': True, 'missing': False, 'unknown': None})
        self.assertEqual(status['strategyInputsStatus'], 'unknown')
        self.assertEqual(status['nnaInputStatus'], 'not_required')
        self.assertFalse(hasattr(manager, 'getPaperTestStatus'))
        self.assertEqual(list(manager.getLinearizedAnalysis(code)), [])
        state = manager._CurrencyAnalyses__linearizedAnalyses[code]
        self.assertIs(state['latestAnalysis'], row)
        self.assertNotIn('paperLatestAnalysis', state)
        manager._CurrencyAnalyses__resetAnalysis(code, CurrencyAnalysisStatus.ANALYZING)
        reset = manager.getDiagnosticStatus(strategyInputs = {'declared': ('custom_signal',)})[0]
        self.assertIsNone(reset['received_ns'])
        self.assertEqual(reset['strategyInputsReady'], {'declared': False})

    def test_declared_strategy_inputs_observation_never_loads_strategy(self):
        from common.trade_strat import strategy_loader
        configuration = {'strategyType': 'undeclared_strategy'}
        key = (str(strategy_loader.STRATEGY_DIRECTORY), 'undeclared_strategy')
        with patch.object(strategy_loader, '_loadStrategy', side_effect=AssertionError('observer loaded code')):
            self.assertIsNone(strategy_loader.getDeclaredAnalysisInputs(configuration))
            with patch.dict(strategy_loader._ANALYSIS_INPUTS, {key: ('custom_signal',)}):
                self.assertEqual(strategy_loader.getDeclaredAnalysisInputs(configuration), ('custom_signal',))
        example = {'strategyType': 'example_momentum'}
        strategy_loader.getAnalysisHistorySize(example)
        self.assertEqual(strategy_loader.getDeclaredAnalysisInputs(example),
                         {'KLINE_CLOSEPRICE': {'positive': True}})
        self.assertIsNone(strategy_loader.getDeclaredAnalysisInputs({'teff_functionType': []}))

    def test_declared_input_rules_preserve_strategy_conditions_without_execution(self):
        from common.trade_strat import strategy_loader, teffunctions
        example = {'strategyType': 'example_momentum'}
        strategy_loader.getAnalysisHistorySize(example)
        declarations = {'renamed_momentum': strategy_loader.getDeclaredAnalysisInputs(example)}
        for name in ('MMACDDEFAULT', 'SPDDEFAULT'):
            declarations['renamed_' + name] = strategy_loader.getDeclaredAnalysisInputs(
                {'strategyType': 'tef', 'teff_functionType': name})
        code = 'DECLARED_INPUTS'
        manager = receiver(currency_analyses, code)
        state = manager._CurrencyAnalyses__linearizedAnalyses[code]
        latest = {'KLINE_CLOSEPRICE': 100.0, '0_MMACD_MSDELTAABSMAREL': 0.0,
                  '0_SWING_0_LSPRICE': 90.0, '0_SWING_0_LSTYPE': -1}
        state['latestAnalysis'] = latest
        with patch.object(strategy_loader, '_loadStrategy', side_effect=AssertionError('diagnostic loaded strategy')), \
             patch.object(strategy_loader, 'getStrategy', side_effect=AssertionError('diagnostic constructed strategy')), \
             patch.object(teffunctions, 'TEFFUNCTIONS_GET_TEF',
                          {name: unittest.mock.Mock(side_effect=AssertionError('diagnostic executed TEF'))
                           for name in ('MMACDDEFAULT', 'SPDDEFAULT')}):
            self.assertEqual(manager.getDiagnosticStatus(strategyInputs=declarations)[0]['strategyInputsReady'],
                             dict.fromkeys(declarations, True))
            for key, invalidValues, affected in (
                    ('KLINE_CLOSEPRICE', (None, 0, -1, True, float('nan'), float('inf'), 10 ** 400),
                     ('renamed_momentum', 'renamed_SPDDEFAULT')),
                    ('0_SWING_0_LSPRICE', (None, 0, -1, False, float('inf'), 10 ** 400),
                     ('renamed_SPDDEFAULT',)),
                    ('0_SWING_0_LSTYPE', (None, 0, 2, float('nan'), 10 ** 400),
                     ('renamed_SPDDEFAULT',)),
                    ('0_MMACD_MSDELTAABSMAREL', (None, True, float('nan'), float('inf'), 10 ** 400),
                     ('renamed_MMACDDEFAULT',))):
                original = latest[key]
                for value in invalidValues:
                    with self.subTest(key=key, value=value):
                        latest[key] = value
                        result = manager.getDiagnosticStatus(strategyInputs=declarations)[0]['strategyInputsReady']
                        self.assertEqual(result, {name: name not in affected for name in declarations})
                del latest[key]
                self.assertEqual(manager.getDiagnosticStatus(strategyInputs=declarations)[0]['strategyInputsReady'],
                                 {name: name not in affected for name in declarations})
                latest[key] = original
            self.assertEqual(manager.getDiagnosticStatus()[0]['strategyInputsReady'], {})

    def test_declared_inputs_support_renamed_modules_and_unknown_metadata(self):
        from common.trade_strat import strategy_loader, teffunctions
        declaration = {'signal': {'positive': True, 'allowedValues': (1, 2)}}
        module = types.ModuleType('renamed_strategy_module')
        module.REQUIRED_ANALYSIS_INPUTS = declaration
        function = types.SimpleNamespace(__module__=module.__name__)
        key = (str(strategy_loader.STRATEGY_DIRECTORY), 'renamed_strategy')
        with patch.dict(sys.modules, {module.__name__: module}), \
             patch.dict(teffunctions.TEFFUNCTIONS_GET_TEF, {'RENAMED_FUNCTION': function}), \
             patch.dict(strategy_loader._ANALYSIS_INPUTS, {key: declaration}), \
             patch.object(strategy_loader, '_loadStrategy', side_effect=AssertionError('observer loaded strategy')):
            self.assertEqual(strategy_loader.getDeclaredAnalysisInputs({'strategyType': 'RENAMED_STRATEGY'}),
                             declaration)
            config = {'teff_functionType': 'RENAMED_FUNCTION'}
            self.assertEqual(strategy_loader.getDeclaredAnalysisInputs(config), declaration)
            del module.REQUIRED_ANALYSIS_INPUTS
            self.assertIsNone(strategy_loader.getDeclaredAnalysisInputs(config))
            for invalid in (None, 'signal', {'signal': None}, {'signal': {'positive': 1}},
                            {'signal': {'unknown': True}}, {'signal': {'allowedValues': ()}},
                            {'signal': {'allowedValues': (10 ** 400,)}},
                            {'signal': {'allowedValues': (float('nan'),)}}):
                with self.subTest(invalid=invalid):
                    module.REQUIRED_ANALYSIS_INPUTS = invalid
                    self.assertIsNone(strategy_loader.getDeclaredAnalysisInputs(config))
                    self.assertIsNone(strategy_loader.analysisInputsReady(invalid, {'signal': 1}))
            with patch.dict(sys.modules, {module.__name__: None}):
                self.assertIsNone(strategy_loader.getDeclaredAnalysisInputs(config))
        for legacy in (['signal', 'signal'], ('signal',)):
            self.assertTrue(strategy_loader.analysisInputsReady(legacy, {'signal': 0}))
            self.assertFalse(strategy_loader.analysisInputsReady(legacy, {}))
        self.assertTrue(strategy_loader.analysisInputsReady(declaration, {'signal': 2}))
        self.assertFalse(strategy_loader.analysisInputsReady(declaration, {'signal': 3}))

    def test_nna_observer_distinguishes_missing_input_invalid_output_and_ready(self):
        from common.neural_networks import features
        model = types.SimpleNamespace(getInputs=lambda: (), getNKlines=lambda: 1,
                                      forward=lambda **kwargs: [float('nan')])
        observed = []
        observer = lambda model, inputs, output: observed.append((inputs, output))
        with features.observeNNA(observer), patch.object(features, 'buildInputTensor', return_value=None):
            self.assertIsNone(features.evaluateNNA(model, 0, {}, {}, {}, .5, 2))
        with features.observeNNA(observer), patch.object(features, 'buildInputTensor', return_value=object()):
            self.assertIsNone(features.evaluateNNA(model, 0, {}, {}, {}, .5, 2))
            model.forward = lambda **kwargs: [.75]
            self.assertIsInstance(features.evaluateNNA(model, 0, {}, {}, {}, .5, 2), float)
        self.assertEqual(observed, [('unavailable', 'unknown'), ('ready', 'invalid'), ('ready', 'ready')])
        with features.observeNNA(lambda *args: (_ for _ in ()).throw(RuntimeError('observer'))), \
             patch.object(features, 'buildInputTensor', return_value=object()):
            self.assertIsInstance(features.evaluateNNA(model, 0, {}, {}, {}, .5, 2), float)

    def test_nna_actual_load_branches_report_success_and_failure(self):
        item, _ = ready(currency_analysis, 'NORMAL')
        model = types.SimpleNamespace(getNKlines=lambda: 2)
        item._CurrencyAnalysis__neuralNetworks = {'DUMMY': None}
        with patch.object(currency_analysis, 'loadInferenceData', return_value={'formatVersion': 1}), \
             patch.object(currency_analysis, 'validateAnalysisModel'), \
             patch.object(currency_analysis, 'configurePendingCPUInference'), \
             patch.object(currency_analysis, 'getInferenceModel', return_value=model), \
             patch.object(currency_analysis, '_diagnostic') as diagnostic:
            item._CurrencyAnalysis__loadNeuralNetworks()
        self.assertTrue(any(call.args[0] == 'nna_model_load' and call.kwargs['stage'] == 'loaded'
                            for call in diagnostic.call_args_list))
        item._CurrencyAnalysis__neuralNetworks = {'DUMMY': None}
        with patch.object(currency_analysis, 'loadInferenceData', return_value=None), \
             patch.object(currency_analysis, 'configurePendingCPUInference'), \
             patch.object(currency_analysis, '_diagnostic') as diagnostic:
            item._CurrencyAnalysis__loadNeuralNetworks()
        self.assertEqual(item._CurrencyAnalysis__status, currency_analysis.STATUS_ERROR)
        self.assertTrue(any(call.args[0] == 'nna_model_load' and call.kwargs['stage'] == 'failed'
                            for call in diagnostic.call_args_list))

    def test_legacy_nna_reports_missing_input_even_when_fallback_output_is_zero(self):
        model = types.SimpleNamespace(getInputs=lambda: None, getNKlines=lambda: 2)
        results, observed = {}, []
        for timestamp in (0, 60):
            currency_analysis.analyzers.analysisGenerator(analysisType='NNA', intervalID=0, timestamp=timestamp,
                klines={}, neuralNetworks={'DUMMY': model}, nnCode='DUMMY', alpha=.5, beta=2,
                analysisResults=results,
                diagnosticObserver=lambda model, inputs, output: observed.append((inputs, output)))
        self.assertEqual(observed, [('unavailable', 'unknown'), ('unavailable', 'ready')])
        self.assertEqual(results[60]['NNA'], 0)

    def test_all_analysis_names_accept_guarded_positive_then_zero_without_timing(self):
        codes = ('NORMAL', 'ARBITRARY_LIVE_ANALYSIS', 'MEASUREMENT_RKLB_ANALYSIS', 'PAPER_BTCUSDT')
        worker = analyzer.Analyzer('', MarketSnapshotIPC(), 0)
        items = {code: ready(currency_analysis, code, symbol='RKLBUSDT')[0] for code in codes}
        worker._Analyzer__currencyAnalysis = items
        worker._Analyzer__marketDataSubscription = {'RKLBUSDT': set(codes)}
        start = 1767225600
        for item in items.values():
            item.onDataStreamReceival('aggTrade', rows(start)['aggTrade'])
        receive = worker._Analyzer__far_onAggTradeStreamReceival
        positive = rows(start+60)['aggTrade']
        receive('BINANCEAPI', 'RKLBUSDT', positive, paperEarlyClose=True)
        for code, item in items.items():
            self.assertIn(start+60, item._CurrencyAnalysis__data_raw['aggTrade'])
            self.assertIsNone(item._CurrencyAnalysis__paperTimings)
        # Delayed Original Positive Closures Are Deduplicated For Every Analysis.
        receive('BINANCEAPI', 'RKLBUSDT', positive)
        timestamp = start+120
        dummy = (timestamp, timestamp+59)+(None,)*6+(True, currency_analysis.FORMATTEDDATATYPE_DUMMY)
        receive('BINANCEAPI', 'RKLBUSDT', dummy, paperEarlyClose=True, confirmedNoTrade=True)
        for item in items.values():
            self.assertEqual(item._CurrencyAnalysis__data_raw['aggTrade'][timestamp], dummy)
        receive('BINANCEAPI', 'RKLBUSDT', dummy)
        receive('BINANCEAPI', 'RKLBUSDT', dummy, paperEarlyClose=True, confirmedNoTrade=True)
        for item in items.values():
            self.assertEqual(item._CurrencyAnalysis__stream['aggTrade']['lastStream'], (timestamp, True))

    def test_zero_history_still_reports_latest_paper_result(self):
        code = 'PAPER_BTCUSDT'
        manager = receiver(currency_analyses, code)
        received = []
        manager.attachAccount(code, 'A', lambda **event: received.append(event['linearizedAnalysis']),
                              analysisHistorySize = 0)
        row = {'OPENTIME': 1767225600, 'KLINE_CLOSEPRICE': 100.0}
        manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', code, row, generationID = 1)
        self.assertEqual(received, [row])
        self.assertEqual(list(manager.getLinearizedAnalysis(code)), [])
        from common.trade_strat import strategy_loader
        configuration = {'strategyType': 'example_momentum'}
        strategy_loader.getAnalysisHistorySize(configuration)
        inputs = {'example_momentum': strategy_loader.getDeclaredAnalysisInputs(configuration)}
        self.assertTrue(manager.getDiagnosticStatus(strategyInputs=inputs)[0]['strategyInputsReady']['example_momentum'])
        manager._CurrencyAnalyses__resetAnalysis(code, CurrencyAnalysisStatus.ANALYZING)
        self.assertFalse(manager.getDiagnosticStatus(strategyInputs=inputs)[0]['strategyInputsReady']['example_momentum'])

    def test_paper_earlier_receipts_burst_rejections_gaps_reset_and_move(self):
        code = 'PAPER_BTCUSDT'
        manager = receiver(currency_analyses, code)
        accept = manager._CurrencyAnalyses__far_onAnalysisGeneration
        start = 1767225600
        receipts = []

        def receive(index, received_ns, owner = 'ANALYZER0', generation = 1):
            with patch.object(currency_analyses.time, 'time_ns', return_value = received_ns):
                accept(owner, code, {'OPENTIME': start + index * 60}, generationID = generation)
            return manager.getDiagnosticStatus()[0]

        self.assertFalse(manager.getDiagnosticStatus()[0].get('paperEarlierReceived_ns', ()))
        # Three bars arrive within 30 seconds, retaining actual TM receipt times.
        for index in range(8):
            received_ns = (start + 600) * 1000000000 + index * 10000000000
            status = receive(index, received_ns)
            self.assertEqual(status['paperReceived_ns'], received_ns)
            self.assertEqual(status['paperPrevReceived_ns'], receipts[-1] if receipts else None)
            expected = tuple(reversed(receipts[max(0, index - 4):max(0, index - 1)]))
            earlier = status.get('paperEarlierReceived_ns', ())
            self.assertEqual(earlier, expected)
            if earlier:
                self.assertIs(type(earlier), tuple)
                self.assertTrue(all(type(value) is int for value in earlier))
            receipts.append(received_ns)
        saved = (status['paperReceived_ns'], status['paperPrevReceived_ns'],
                 status['paperEarlierReceived_ns'])
        for index, owner, generation in ((7, 'ANALYZER0', 1), (0, 'ANALYZER0', 1),
                (8, 'ANALYZER1', 1), (8, 'ANALYZER0', 2)):
            status = receive(index, receipts[-1] + 1, owner, generation)
            self.assertEqual((status['paperReceived_ns'], status['paperPrevReceived_ns'],
                              status['paperEarlierReceived_ns']), saved)
        # Ownership/generation changes preserve the accepted continuous history.
        record = manager._CurrencyAnalyses__currencyAnalyses[code]
        allocator = manager._CurrencyAnalyses__allocator
        allocator.analyzers[0]['processName'] = 'ANALYZER1'
        allocator.setLiveAnalyzerNames(['ANALYZER1'])
        record.generationID = 2
        moved = receipts[-1] + 10000000000
        status = receive(8, moved, 'ANALYZER1', 2)
        self.assertEqual(status['paperPrevReceived_ns'], receipts[-1])
        self.assertEqual(status['paperEarlierReceived_ns'], tuple(reversed(receipts[-4:-1])))
        status = receive(8, moved + 1, 'ANALYZER0', 1)
        self.assertEqual(status['paperReceived_ns'], moved)
        # A missing minute breaks the contiguous chain, which then rebuilds.
        fresh = []
        for index in range(10, 14):
            received_ns = moved + index * 10000000000
            status = receive(index, received_ns, 'ANALYZER1', 2)
            self.assertEqual(status['paperPrevReceived_ns'], fresh[-1] if fresh else None)
            self.assertEqual(status.get('paperEarlierReceived_ns', ()), tuple(reversed(fresh[:-1])))
            fresh.append(received_ns)
        manager._CurrencyAnalyses__resetAnalysis(code, CurrencyAnalysisStatus.ANALYZING)
        status = manager.getDiagnosticStatus()[0]
        self.assertIsNone(status['paperPrevReceived_ns'])
        self.assertFalse(status.get('paperEarlierReceived_ns', ()))
        status = receive(0, moved + 200000000000, 'ANALYZER1', 2)
        self.assertIsNone(status['paperPrevReceived_ns'])
        self.assertFalse(status.get('paperEarlierReceived_ns', ()))

    def test_paper_previous_receipt_rejections_legacy_and_restart_reset(self):
        code = 'PAPER_BTCUSDT'
        manager = receiver(currency_analyses, code)
        accept = manager._CurrencyAnalyses__far_onAnalysisGeneration
        state = manager._CurrencyAnalyses__linearizedAnalyses[code]
        start = 1767225600
        self.assertIsNone(manager.getDiagnosticStatus()[0]['paperPrevReceived_ns'])
        previous = None
        for index in range(7):
            timestamp = start + index * 60
            accept('ANALYZER0', code, {'OPENTIME': timestamp}, generationID = 1)
            status = manager.getDiagnosticStatus()[0]
            self.assertEqual(status['paperPrevReceived_ns'], previous)
            self.assertEqual(status['lastReceived'], timestamp)
            self.assertEqual(state['data'][timestamp], {'OPENTIME': timestamp})
            self.assertIs(type(status['paperReceived_ns']), int)
            self.assertGreater(status['paperReceived_ns'], 0)
            previous = status['paperReceived_ns']
        saved = manager.getDiagnosticStatus()[0]['paperPrevReceived_ns']
        self.assertIs(type(saved), int)
        for timestamp, owner, generation in ((start + 360, 'ANALYZER0', 1),
                (start, 'ANALYZER0', 1), (start + 420, 'ANALYZER1', 1),
                (start + 420, 'ANALYZER0', 2)):
            accept(owner, code, {'OPENTIME': timestamp}, generationID = generation)
            self.assertEqual(manager.getDiagnosticStatus()[0]['paperPrevReceived_ns'], saved)
        # Skip one actual minute: the old receipt must not masquerade as current - 60.
        accept('ANALYZER0', code, {'OPENTIME': start + 480}, generationID = 1)
        status = manager.getDiagnosticStatus()[0]
        self.assertEqual(status['lastReceived'], start + 480)
        self.assertIsNone(status['paperPrevReceived_ns'])
        skipped_received = status['paperReceived_ns']
        accept('ANALYZER0', code, {'OPENTIME': start + 540}, generationID = 1)
        self.assertEqual(manager.getDiagnosticStatus()[0]['paperPrevReceived_ns'], skipped_received)
        manager._CurrencyAnalyses__resetAnalysis(code, CurrencyAnalysisStatus.ANALYZING)
        self.assertIsNone(manager.getDiagnosticStatus()[0]['paperPrevReceived_ns'])
        self.assertNotIn('paperReceived_ns', state)
        self.assertNotIn('received_ns', state)
        self.assertNotIn('latestAnalysis', state)
        accept('ANALYZER0', code, {'OPENTIME': start}, generationID = 1)
        self.assertIsNone(manager.getDiagnosticStatus()[0]['paperPrevReceived_ns'])
        legacy = receiver(currency_analyses, 'NORMAL')
        legacy._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', 'NORMAL',
            {'OPENTIME': start}, generationID = 1)
        legacy_state = legacy._CurrencyAnalyses__linearizedAnalyses['NORMAL']
        self.assertEqual(legacy_state['lastReceived'], start)
        self.assertNotIn('paperPrevReceived_ns', legacy_state)
        self.assertNotIn('paperReceived_ns', legacy_state)
        self.assertNotIn('paperEarlierReceived_ns', legacy_state)
        self.assertEqual(legacy_state['latestAnalysis'], {'OPENTIME': start})
        self.assertIsInstance(legacy_state['received_ns'], int)

    def test_paper_status_lists_unready_general_indicators(self):
        code = 'PAPER_BTCUSDT'
        manager = receiver(currency_analyses, code)
        settings = {key + '_Master': False for key in currency_analysis.analyzers.ANALYSES}
        settings.update(SMA_Master = True, SMA_0_LineActive = True, SMA_0_NSamples = 5,
                        NI_MinCompleteAnalysis = 1, NI_NAnalysisToDisplay = 2)
        record = manager._CurrencyAnalyses__currencyAnalyses[code]
        record.configuration = {0: settings}
        manager._CurrencyAnalyses__linearizedAnalyses[code]['data'][1] = {}
        manager._CurrencyAnalyses__linearizedAnalyses[code]['lastReceived'] = 1

        status = manager.getDiagnosticStatus()[0]
        self.assertEqual(status['generalIndicatorCount'], 1)
        self.assertEqual(status['generalIndicatorsReady'], 0)
        self.assertEqual(status['missingGeneralIndicators'], ['0_SMA_0'])

        manager._CurrencyAnalyses__linearizedAnalyses[code]['data'][1]['0_SMA_0_VALUE'] = 1.0
        status = manager.getDiagnosticStatus()[0]
        self.assertEqual(status['generalIndicatorCount'], 1)
        self.assertEqual(status['generalIndicatorsReady'], 1)
        self.assertEqual(status['missingGeneralIndicators'], [])

    def test_closed_output_has_per_type_observations_and_no_result_contamination(self):
        enabled = patch.object(currency_analysis, '_diagnosticsEnabled', return_value=True)
        enabled.start()
        self.addCleanup(enabled.stop)
        item, ipc = ready(currency_analysis, 'ARBITRARY_ANALYSIS')
        timestamp = 1767225600 + item._CurrencyAnalysis__paperTimingPhase * 60
        for target, row in rows(timestamp).items():
            item.onDataStreamReceival(target, row, apiSent_ns = time.perf_counter_ns())
        item.process(False)
        self.assertEqual(len(ipc.outputs), 1)
        output = ipc.outputs[0]
        timing = currency_analyses.CurrencyAnalyses._CurrencyAnalyses__paperTiming(
            output['paperTiming'], timestamp, time.perf_counter_ns())
        self.assertEqual(set(timing['dataTypes']), {'K', 'D', 'A', 'M'})
        for row in timing['dataTypes'].values():
            self.assertTrue(all(type(value) is float and value >= 0 for value in row.values()))
        self.assertNotIn('paperTiming', output['linearizedAnalysis'])
        self.assertEqual(item._CurrencyAnalysis__paperTimings, {})

    def test_invalid_or_missing_stamps_stay_unknown_and_statistics_exclude_stale(self):
        convert = currency_analyses.CurrencyAnalyses._CurrencyAnalyses__paperTiming
        self.assertIsNone(convert({'openTime': 1}, 2, 100))
        self.assertIsNone(convert({'openTime': 1, 'generationStart_ns': 300, 'dispatch_ns': 200}, 1, 400))
        value = convert({'openTime': 1, 'generationStart_ns': 200, 'dispatch_ns': 300,
                         'samples': {'kline': [250, 260, 100]}}, 1, 400)
        self.assertIsNone(value['dataTypes']['K']['arrivalToTradeManager_ms'])
        self.assertIsNone(value['dataTypes']['D']['apiToAnalyzer_ms'])
        self.assertEqual(_latency_observations({'latestOutputTimestamp': 2, 'paperTiming': value}), {})
        observed = _latency_observations({'latestOutputTimestamp': 1, 'paperTiming': value})
        self.assertEqual(set(observed), {'analysis_generation_ms', 'analysis_dispatchToTradeManager_ms'})

    def test_actual_tm_acceptance_status_and_unsampled_output_clear_previous_timing(self):
        enabled = patch.object(currency_analysis, '_diagnosticsEnabled', return_value=True)
        enabled.start()
        self.addCleanup(enabled.stop)
        code = 'ARBITRARY_ANALYSIS'
        item, ipc = ready(currency_analysis, code, indicators = True)
        manager = receiver(currency_analyses, code)
        start = 1767225600 + item._CurrencyAnalysis__paperTimingPhase * 60
        for index in range(2):
            for target, row in rows(start + index * 60).items():
                item.onDataStreamReceival(target, row)
            item.process(False)
            parameters = ipc.outputs[-1]
            manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', **parameters)
            status = manager.getDiagnosticStatus()[0]
            self.assertEqual(status['lastReceived'], start + index * 60)
            self.assertEqual(status['paperTimingSampleIntervalMinutes'], 5)
            if index == 0:
                self.assertEqual(status['paperTiming']['openTime'], start)
                self.assertGreaterEqual(status['paperTiming']['dispatchToTradeManager_ms'], 0)
                self.assertIsNone(status['paperTiming']['dataTypes']['K']['apiToAnalyzer_ms'])
            else:
                self.assertIsNone(status['paperTiming'])
            saved = manager._CurrencyAnalyses__linearizedAnalyses[code]['lastReceived']
            manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER1', **parameters)
            wrong_generation = {**parameters, 'generationID': 2}
            manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', **wrong_generation)
            self.assertEqual(manager._CurrencyAnalyses__linearizedAnalyses[code]['lastReceived'], saved)

    def test_mixed_routing_late_updates_and_paper_removal(self):
        ipc = MarketSnapshotIPC()
        worker = analyzer.Analyzer('', ipc, 0)
        paper, _ = ready(currency_analysis, 'PAPER_BTCUSDT')
        normal, _ = ready(currency_analysis, 'NORMAL')
        worker._Analyzer__currencyAnalysis = {'PAPER_BTCUSDT': paper, 'NORMAL': normal}
        worker._Analyzer__marketDataSubscription = {'BTCUSDT': {'PAPER_BTCUSDT', 'NORMAL'}}
        receive = worker._Analyzer__far_onAggTradeStreamReceival
        row = rows(1767225600)['aggTrade']
        receive('BINANCEAPI', 'BTCUSDT', row, paperEarlyClose = True)
        self.assertEqual(normal._CurrencyAnalysis__data_raw['aggTrade'][1767225600], row)
        self.assertEqual(paper._CurrencyAnalysis__data_raw['aggTrade'][1767225600], row)
        receive('BINANCEAPI', 'BTCUSDT', rows(1767225600, False)['aggTrade'])
        receive('BINANCEAPI', 'BTCUSDT', row)
        self.assertEqual(paper._CurrencyAnalysis__stream['aggTrade']['lastStream'], (1767225600, True))
        self.assertEqual(normal._CurrencyAnalysis__data_raw['aggTrade'][1767225600], row)
        worker._Analyzer__marketDataSubscription['BTCUSDT'].remove('PAPER_BTCUSDT')
        del worker._Analyzer__currencyAnalysis['PAPER_BTCUSDT']
        receive('BINANCEAPI', 'BTCUSDT', rows(1767225660)['aggTrade'], paperEarlyClose = True)
        self.assertIn(1767225660, normal._CurrencyAnalysis__data_raw['aggTrade'])
        receive('BINANCEAPI', 'BTCUSDT', rows(1767225660)['aggTrade'])
        self.assertIn(1767225660, normal._CurrencyAnalysis__data_raw['aggTrade'])

    def test_timings_preserve_pending_samples_and_reset(self):
        enabled = patch.object(currency_analysis, '_diagnosticsEnabled', return_value=True)
        enabled.start()
        self.addCleanup(enabled.stop)
        item, _ = ready(currency_analysis, 'ARBITRARY_ANALYSIS')
        for timestamp in range(1767225600, 1767225600 + 350 * 60, 60):
            item.onDataStreamReceival('kline', rows(timestamp)['kline'])
        self.assertEqual(len(item._CurrencyAnalysis__paperTimings), 70)
        item.restart({})
        self.assertEqual(item._CurrencyAnalysis__paperTimings, {})
        self.assertIsNone(item._CurrencyAnalysis__paperEarlyAggTradeCloseTS)

    def test_confirmed_no_trade_paper_routing_and_original_dummy_deduplication(self):
        worker = analyzer.Analyzer('', MarketSnapshotIPC(), 0)
        paper, paperIPC = ready(currency_analysis, 'PAPER_BTCUSDT')
        normal, normalIPC = ready(currency_analysis, 'NORMAL')
        worker._Analyzer__currencyAnalysis = {'PAPER_BTCUSDT': paper, 'NORMAL': normal}
        worker._Analyzer__marketDataSubscription = {'BTCUSDT': {'PAPER_BTCUSDT', 'NORMAL'}}
        start = 1767225600
        for item in (paper, normal):
            for target, row in rows(start).items():
                item.onDataStreamReceival(target, row)
            item.process(False)
        timestamp = start + 60
        dummy = (timestamp, timestamp + 59) + (None,) * 6 + (True, currency_analysis.FORMATTEDDATATYPE_DUMMY)
        receive = worker._Analyzer__far_onAggTradeStreamReceival
        receive('OTHER', 'BTCUSDT', dummy, paperEarlyClose = True, confirmedNoTrade = True)
        receive('BINANCEAPI', 'BTCUSDT', dummy, confirmedNoTrade = True)
        self.assertNotIn(timestamp, paper._CurrencyAnalysis__data_raw['aggTrade'])
        self.assertNotIn(timestamp, normal._CurrencyAnalysis__data_raw['aggTrade'])
        receive('BINANCEAPI', 'BTCUSDT', dummy, paperEarlyClose = True, confirmedNoTrade = True)
        self.assertEqual(paper._CurrencyAnalysis__data_raw['aggTrade'][timestamp], dummy)
        self.assertEqual(normal._CurrencyAnalysis__data_raw['aggTrade'][timestamp], dummy)
        for item in (paper, normal):
            for target, row in rows(timestamp).items():
                if target != 'aggTrade':
                    item.onDataStreamReceival(target, row)
            item.process(False)
        accepted = (len(paperIPC.outputs), len(normalIPC.outputs))
        self.assertTrue(any(row['linearizedAnalysis']['OPENTIME'] == timestamp for row in normalIPC.outputs))
        receive('BINANCEAPI', 'BTCUSDT', dummy)
        receive('BINANCEAPI', 'BTCUSDT', dummy, paperEarlyClose = True, confirmedNoTrade = True)
        paper.process(False)
        normal.process(False)
        self.assertEqual((len(paperIPC.outputs), len(normalIPC.outputs)), accepted)
        self.assertEqual(normal._CurrencyAnalysis__data_raw['aggTrade'][timestamp], dummy)
        self.assertIsNone(paper._CurrencyAnalysis__paperEarlyAggTradeCloseTS)

    def test_confirmed_no_trade_rejects_startup_gaps_partial_previous_and_malformed_rows(self):
        start = 1767225600
        dummy = lambda ts: (ts, ts + 59) + (None,) * 6 + (True, currency_analysis.FORMATTEDDATATYPE_DUMMY)
        for code in ('PAPER_BTCUSDT', 'NORMAL'):
            item, _ = ready(currency_analysis, code)
            item.onDataStreamReceival('aggTrade', dummy(start), paperEarlyClose = True, confirmedNoTrade = True)
            self.assertEqual(item._CurrencyAnalysis__data_raw['aggTrade'], {})
        item, _ = ready(currency_analysis, 'PAPER_BTCUSDT')
        item.onDataStreamReceival('aggTrade', rows(start, False)['aggTrade'])
        item.onDataStreamReceival('aggTrade', dummy(start + 60), paperEarlyClose = True, confirmedNoTrade = True)
        self.assertNotIn(start + 60, item._CurrencyAnalysis__data_raw['aggTrade'])
        item.onDataStreamReceival('aggTrade', rows(start)['aggTrade'])
        invalid = [dummy(start + 120), rows(start + 60)['aggTrade'],
                   dummy(start + 60)[:-2] + (False, currency_analysis.FORMATTEDDATATYPE_DUMMY)]
        for row in invalid:
            item.onDataStreamReceival('aggTrade', row, paperEarlyClose = True, confirmedNoTrade = True)
        self.assertEqual(set(item._CurrencyAnalysis__data_raw['aggTrade']), {start})
        item._CurrencyAnalysis__status = currency_analysis.STATUS_WAITINGDATAAVAILABLE
        item.onDataStreamReceival('aggTrade', dummy(start + 60), paperEarlyClose = True, confirmedNoTrade = True)
        self.assertNotIn(start + 60, item._CurrencyAnalysis__data_raw['aggTrade'])

    def test_confirmed_no_trade_ranges_are_compressed_bounded_and_restart_cleared(self):
        item, _ = ready(currency_analysis, 'PAPER_BTCUSDT')
        start = 1767225600
        item.onDataStreamReceival('aggTrade', rows(start)['aggTrade'])
        for index in range(1, 1600):
            timestamp = start + index * 60
            dummy = (timestamp, timestamp + 59) + (None,) * 6 + (True, currency_analysis.FORMATTEDDATATYPE_DUMMY)
            item.onDataStreamReceival('aggTrade', dummy, paperEarlyClose = True, confirmedNoTrade = True)
        ranges = item._CurrencyAnalysis__paperNoTradeRanges
        self.assertEqual(len(ranges), 1)
        self.assertEqual(ranges[0], (start + 159 * 60, start + 1599 * 60))
        # Separate quiet ranges all survive within the 24-hour window.
        for index in range(1600, 1800):
            timestamp = start + index * 60
            if index % 2:
                dummy = (timestamp, timestamp + 59) + (None,) * 6 + (True, currency_analysis.FORMATTEDDATATYPE_DUMMY)
                item.onDataStreamReceival('aggTrade', dummy, paperEarlyClose = True, confirmedNoTrade = True)
            else:
                item.onDataStreamReceival('aggTrade', rows(timestamp)['aggTrade'])
        self.assertEqual(len(ranges), 101)
        item.restart({})
        self.assertFalse(item._CurrencyAnalysis__paperNoTradeRanges)
        self.assertFalse(item._CurrencyAnalysis__paperNoTradeCorrections)
        self.assertFalse(item._CurrencyAnalysis__paperNoTradeQuarantined)

    def test_confirmed_no_trade_matches_original_dummy_with_general_combined_and_nna(self):
        from common.neural_networks.inference import createInferenceModel, createModel
        settings = {key + '_Master': False for key in currency_analysis.analyzers.ANALYSES}
        settings.update(SMA_Master = True, SMA_0_LineActive = True, SMA_0_NSamples = 2,
                        NNA_Master = True, NNA_0_LineActive = True, NNA_0_NeuralNetworkCode = 'INTERVAL',
                        NNA_0_Alpha = .5, NNA_0_Beta = 2, NI_MinCompleteAnalysis = 1, NI_NAnalysisToDisplay = 2)
        config = {0: settings, 'combined': {'NNA_0': {'analysisType': 'NNA', 'nnCode': 'COMBINED'}}}
        metadata, models = {}, {}
        for code, scope in (('INTERVAL', 'interval'), ('COMBINED', 'combined')):
            value = {'formatVersion': 2, 'analysisScope': scope, 'neuralNetworkType': 'MLP',
                     'nKlines': 2, 'hiddenSize': 2, 'device': 'cpu',
                     'inputs': [{'source': 'raw', 'target': 'kline', 'field': 'CLOSEPRICE', 'normalization': 'none'}]}
            metadata[code] = value
            models[code] = createInferenceModel(dict(value, stateDict = createModel(value).state_dict()))
        analyses = []
        with patch.object(currency_analysis, 'loadInferenceData', side_effect = lambda path, code: metadata[code]), \
             patch.object(currency_analysis, 'getInferenceModel', side_effect = lambda path, code, data: models[code]):
            for _ in range(2):
                ipc = OutputIPC()
                for target in TARGETS:
                    ipc.currencies['BTCUSDT'][target + 's_availableRanges'] = [[0, 2000000000]]
                item = currency_analysis.CurrencyAnalysis(ipc, 'PAPER_BTCUSDT', 'BTCUSDT', 'CONFIG', config, '', generationID = 1)
                item._CurrencyAnalysis__checkDataAvailable()
                item._CurrencyAnalysis__status = currency_analysis.STATUS_ANALYZING
                analyses.append((item, ipc))
        self.assertTrue(all(item.isPreparationValid() for item, _ in analyses))
        start = 1767225600
        for index in range(6):
            timestamp = start + index * 60
            batch = rows(timestamp)
            if index:
                batch['aggTrade'] = (timestamp, timestamp + 59) + (None,) * 6 + (True, currency_analysis.FORMATTEDDATATYPE_DUMMY)
            for mode, (item, ipc) in enumerate(analyses):
                for target, row in batch.items():
                    flags = {'paperEarlyClose': True, 'confirmedNoTrade': True} if mode == 0 and index and target == 'aggTrade' else {}
                    item.onDataStreamReceival(target, row, **flags)
                with patch.object(currency_analysis, '_diagnosticsEnabled', return_value=True):
                    item.process(False)
        expected = [value['linearizedAnalysis'] for value in analyses[1][1].outputs]
        actual = [value['linearizedAnalysis'] for value in analyses[0][1].outputs]
        self.assertEqual(actual, expected)
        self.assertTrue(actual)
        self.assertIsNotNone(actual[-1]['0_NNA_0_NNA'])
        self.assertIsNotNone(actual[-1]['combined_NNA_0_NNA'])
        for key in ('0_NNA_0_NNA', 'combined_NNA_0_NNA'):
            self.assertEqual(analyses[0][1].outputs[-1]['nnaStatus'][key]['input'], 'ready')
            self.assertEqual(analyses[0][1].outputs[-1]['nnaStatus'][key]['output'], 'ready')
        # A closed actual row arriving before causal replay replaces the provisional
        # input without discarding previously generated ordinary/NNA/combined state.
        item = analyses[0][0]
        timestamp = start + 6 * 60
        item.onDataStreamReceival('aggTrade', (timestamp, timestamp + 59) + (None,) * 6 +
            (True, currency_analysis.FORMATTEDDATATYPE_DUMMY), paperEarlyClose = True, confirmedNoTrade = True)
        engine = item._CurrencyAnalysis__combinedEngine
        with patch('builtins.print'):
            item.onDataStreamReceival('aggTrade', rows(timestamp)['aggTrade'])
        self.assertIs(item._CurrencyAnalysis__combinedEngine, engine)
        self.assertFalse(item._CurrencyAnalysis__paperNoTradeQuarantined)
        self.assertEqual(item._CurrencyAnalysis__data_raw['aggTrade'][timestamp], rows(timestamp)['aggTrade'])

    def test_confirmed_no_trade_contradiction_rebuilds_without_republishing_history(self):
        for code in ('PAPER_BTCUSDT', 'NORMAL', 'MEASUREMENT_RKLB_ANALYSIS'):
            item, ipc = ready(currency_analysis, code)
            start = 1767225600
            for target, row in rows(start).items():
                item.onDataStreamReceival(target, row)
            item.process(False)
            timestamp = start + 60
            dummy = (timestamp, timestamp + 59) + (None,) * 6 + (True, currency_analysis.FORMATTEDDATATYPE_DUMMY)
            for target, row in rows(timestamp).items():
                if target == 'aggTrade':
                    item.onDataStreamReceival(target, dummy, paperEarlyClose = True, confirmedNoTrade = True)
                else:
                    item.onDataStreamReceival(target, row)
            item.process(False)
            count = len(ipc.outputs)
            # Even a partial actual row must be detected before reverse-order rejection.
            actual = rows(timestamp, False)['aggTrade']
            with patch('builtins.print') as report:
                item.onDataStreamReceival('aggTrade', actual)
            self.assertTrue(report.called)
            self.assertTrue(item._CurrencyAnalysis__paperNoTradeQuarantined)
            self.assertEqual(item._CurrencyAnalysis__data_raw['aggTrade'][timestamp], actual)
            self.assertEqual(item.getGenerationID(), 1)
            item.process(True)
            item.process(True)
            self.assertTrue(item.isRunning())
            self.assertFalse(item._CurrencyAnalysis__paperNoTradeQuarantined)
            for target, row in rows(timestamp).items():
                item.onDataStreamReceival(target, row)
            item.process(False)
            self.assertEqual(len(ipc.outputs), count)
            self.assertTrue(item._CurrencyAnalysis__paperNoTradeCorrections[timestamp][currency_analysis.ATINDEX_CLOSED])
            for target, row in rows(timestamp + 60).items():
                item.onDataStreamReceival(target, row)
            item.process(False)
            self.assertEqual(len(ipc.outputs), count + 1)
            self.assertEqual(ipc.outputs[-1]['linearizedAnalysis']['OPENTIME'], timestamp + 60)

    def test_confirmed_no_trade_worker_blocks_dispatch_before_deferred_recovery(self):
        for code in ('PAPER_BTCUSDT', 'NORMAL', 'MEASUREMENT_RKLB_ANALYSIS'):
            item, ipc = ready(currency_analysis, code)
            start = 1767225600
            item.onDataStreamReceival('aggTrade', rows(start)['aggTrade'])
            timestamp = start + 60
            dummy = (timestamp, timestamp + 59) + (None,) * 6 + (True, currency_analysis.FORMATTEDDATATYPE_DUMMY)
            item.onDataStreamReceival('aggTrade', dummy, paperEarlyClose = True, confirmedNoTrade = True)
            item._CurrencyAnalysis__analysisWorker = object()
            item.onDataStreamReceival('aggTrade', rows(timestamp)['aggTrade'])
            self.assertTrue(item._CurrencyAnalysis__paperNoTradeQuarantined)
            item._CurrencyAnalysis__sendAnalysisFAR(targetProcess = 'TRADEMANAGER', functionID = 'onAnalysisGeneration',
                functionParams = {'linearizedAnalysis': {'OPENTIME': timestamp}})
            self.assertEqual(ipc.outputs, [])
            self.assertEqual(len(item._CurrencyAnalysis__deferredCalls), 1)
            item._CurrencyAnalysis__analysisWorker = None
            function, args = item._CurrencyAnalysis__deferredCalls.popleft()
            with patch('builtins.print'):
                function(*args)
            self.assertEqual(item._CurrencyAnalysis__paperNoTradeCorrections[timestamp], rows(timestamp)['aggTrade'])

    def test_confirmed_no_trade_correction_overrides_delayed_dummy_history(self):
        for code in ('PAPER_BTCUSDT', 'NORMAL', 'MEASUREMENT_RKLB_ANALYSIS'):
            item, _ = ready(currency_analysis, code)
            timestamp = 1767225600
            actual = rows(timestamp)['aggTrade']
            dummy = (timestamp, timestamp + 59) + (None,) * 6 + (True, currency_analysis.FORMATTEDDATATYPE_DUMMY)
            item._CurrencyAnalysis__paperNoTradeCorrections[timestamp] = actual
            item._CurrencyAnalysis__fetchRequests[1] = {'target': 'aggTrade', 'complete': False}
            item._CurrencyAnalysis__onFetchRequestResponse_FARR('DATAMANAGER', 1,
                {'result': 'SDF', 'data': [dummy], 'fetchRange': (timestamp, timestamp + 59)})
            self.assertEqual(item._CurrencyAnalysis__data_raw['aggTrade'][timestamp], actual)
            self.assertEqual(item._CurrencyAnalysis__status, currency_analysis.STATUS_INITIALANALYZING)

    @unittest.skipUnless(os.environ.get('ATM_PAPER_RECEIPT_BENCHMARK') == '1', 'Opt-in receipt benchmark')
    def test_paper_receipt_interleaved_exact_baseline(self):
        revision = 'b788514' if os.getenv('ATM_ANALYZER_ORIGINAL') == 'analysis_history_size' else 'aa6f3c1'
        baseline = {}
        for name in ('currency_analysis', 'currency_analyses'):
            source = subprocess.check_output(['git', '--no-replace-objects', 'show',
                revision + ':src/live/core/market_analysis/' + name + '.py'], cwd = ROOT)
            module = types.ModuleType('receipt_baseline_' + name)
            module.__file__ = globals()[name].__file__
            exec(compile(source, '<git-' + revision + '-' + name + '>', 'exec'), module.__dict__)
            baseline[name] = module

        def clean(value):
            if isinstance(value, dict):
                return {key: clean(item) for key, item in value.items() if key not in {
                    'paperPrevReceived_ns', 'paperEarlierReceived_ns', 'paperTiming', 'paperReceived_ns', 'barCloseToReceive_ms',
                    'averageAnalysisGenerationTime_ns', 'paperLatestAnalysis', 'received_ns',
                    'previousReceived_ns', 'freshness', 'timing', 'nnaInputStatus', 'nnaOutputStatus',
                    'strategyInputsStatus', 'latestAnalysis', 'diagnosticTiming'}}
            if isinstance(value, (tuple, list)):
                return [clean(item) for item in value]
            return value

        inputs = [rows(1767225600 + index * 60) for index in range(120)]

        def full_path(analysis_module, manager_module):
            item, ipc = ready(analysis_module, 'PAPER_BTCUSDT', indicators = True)
            manager = receiver(manager_module, 'PAPER_BTCUSDT')
            began = time.perf_counter_ns()
            for batch in inputs:
                for target, row in batch.items():
                    item.onDataStreamReceival(target, row)
                item.process(False)
                manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', **ipc.outputs[-1])
            elapsed = time.perf_counter_ns() - began
            return elapsed / len(inputs), clean(ipc.outputs), clean(diagnostic_status(manager))

        def populated(manager_module):
            manager = receiver(manager_module, 'PAPER_BENCH0')
            records, states = {}, {}
            for index in range(50):
                code = 'PAPER_BENCH' + str(index)
                fixture = receiver(manager_module, code)
                records.update(fixture._CurrencyAnalyses__currencyAnalyses)
                states.update(fixture._CurrencyAnalyses__linearizedAnalyses)
            manager._CurrencyAnalyses__currencyAnalyses = records
            manager._CurrencyAnalyses__linearizedAnalyses = states
            manager._CurrencyAnalyses__allocator = AnalyzerAllocator(OutputIPC(), ['ANALYZER0'], records,
                lambda *args: None, lambda *args: None, lambda *args: None, lambda *args: None)
            return manager, tuple(records)

        def acceptance(manager_module):
            manager, codes = populated(manager_module)
            # Same 50-code workload, 200 accepted bars per code, reducing short-sample noise.
            began = time.perf_counter_ns()
            for index in range(200):
                for code in codes:
                    manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', code,
                        {'OPENTIME': 1767225600 + index * 60, 'KLINE_CLOSEPRICE': 1.0}, generationID = 1)
            elapsed = time.perf_counter_ns() - began
            return elapsed / 10000, clean(manager._CurrencyAnalyses__linearizedAnalyses), clean(diagnostic_status(manager))

        def status_query(manager_module):
            manager, codes = populated(manager_module)
            for index in range(4):
                for code in codes:
                    manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', code,
                        {'OPENTIME': 1767225600 + index * 60}, generationID = 1)
            query_ns = 0
            began = time.perf_counter_ns()
            for _ in range(40):
                query_start = time.perf_counter_ns()
                result = diagnostic_status(manager)
                query_ns += time.perf_counter_ns() - query_start
                json.dumps(result, sort_keys = True)
            elapsed = time.perf_counter_ns() - began
            return elapsed / 40, clean(result), query_ns / 40

        reports = []
        for scope, workload in (('tm_acceptance', acceptance), ('input_analysis_tm', full_path),
                                ('status_query_and_serialization_50_codes', status_query)):
            samples = {'baseline': [], 'candidate': []}
            query_samples = {'baseline': [], 'candidate': []}
            pairs = []
            for repeat in range(26):
                order = ('baseline', 'candidate') if repeat % 2 == 0 else ('candidate', 'baseline')
                results, pair = {}, {'order': order}
                for label in order:
                    analysis_module = baseline['currency_analysis'] if label == 'baseline' else currency_analysis
                    manager_module = baseline['currency_analyses'] if label == 'baseline' else currency_analyses
                    result = (workload(analysis_module, manager_module) if scope == 'input_analysis_tm'
                              else workload(manager_module))
                    results[label] = result
                    pair[label + '_ns'] = result[0]
                    if scope.startswith('status_'):
                        pair[label + '_query_ns'] = result[2]
                    if repeat >= 2:  # Two warm-up pairs, then 24 measured pairs balanced AB/BA.
                        samples[label].append(result[0])
                        if scope.startswith('status_'):
                            query_samples[label].append(result[2])
                self.assertEqual(results['baseline'][1], results['candidate'][1])
                if scope != 'status_query_and_serialization_50_codes':
                    self.assertEqual(results['baseline'][2], results['candidate'][2])
                if repeat >= 2:
                    pairs.append(pair)
            def summary(values):
                return {label: {'n': len(items), 'mean_ns': statistics.mean(items),
                                'median_ns': statistics.median(items)} for label, items in values.items()}
            report = {'scope': scope, 'baselineRevision': revision, 'per_operation': summary(samples),
                      'rawPairs': pairs, 'functionalParity': True,
                      'meanRatio': statistics.mean(samples['candidate']) / statistics.mean(samples['baseline']),
                      'medianRatio': statistics.median(samples['candidate']) / statistics.median(samples['baseline'])}
            if scope.startswith('status_'):
                report['query_only'] = summary(query_samples)
                report['queryMeanRatio'] = statistics.mean(query_samples['candidate']) / statistics.mean(query_samples['baseline'])
                report['queryMedianRatio'] = statistics.median(query_samples['candidate']) / statistics.median(query_samples['baseline'])
            reports.append(report)
        print('ATM_PAPER_RECEIPT_BENCHMARK ' + json.dumps(reports), flush = True)

    @unittest.skipUnless(os.environ.get('ATM_PAPER_STATUS_BENCHMARK') == '1', 'Opt-in paper status benchmark')
    def test_paper_status_query_and_serialization_benchmark(self):
        source = subprocess.check_output(['git', '--no-replace-objects', 'show',
            'aa6f3c1:src/live/core/market_analysis/currency_analyses.py'], cwd = ROOT)
        baseline = types.ModuleType('paper_status_baseline')
        baseline.__file__ = currency_analyses.__file__
        exec(compile(source, '<git-aa6f3c1-currency_analyses>', 'exec'), baseline.__dict__)
        settings = {key + '_Master': False for key in currency_analysis.analyzers.ANALYSES}
        settings.update(SMA_Master = True, SMA_0_LineActive = True, SMA_0_NSamples = 5,
                        NI_MinCompleteAnalysis = 1, NI_NAnalysisToDisplay = 2)
        records, states = {}, {}
        for index in range(50):
            code = 'PAPER_BENCH' + str(index)
            records[code] = CurrencyAnalysisRecord(code, 'SYMBOL' + str(index), 'CONFIG', {0: settings},
                CurrencyAnalysisStatus.ANALYZING, allocatedAnalyzer = 0)
            data = {'0_SMA_0_VALUE': float(index)} if index % 2 == 0 else {}
            states[code] = {'lastReceived': 1767225600, 'data': {1767225600: data}}
        manager = receiver(currency_analyses, 'PAPER_BENCH0')
        manager._CurrencyAnalyses__currencyAnalyses = records
        manager._CurrencyAnalyses__linearizedAnalyses = states
        manager._CurrencyAnalyses__allocator = AnalyzerAllocator(OutputIPC(), ['ANALYZER0'], records,
            lambda *args: None, lambda *args: None, lambda *args: None, lambda *args: None)
        samples = {'baseline': [], 'current': []}
        query_samples = {'baseline': [], 'current': []}
        for repeat in range(12):
            order = ('baseline', 'current') if repeat % 2 == 0 else ('current', 'baseline')
            for label in order:
                method = (baseline.CurrencyAnalyses.getPaperTestStatus if label == 'baseline'
                          else currency_analyses.CurrencyAnalyses.getDiagnosticStatus)
                began = time.perf_counter_ns()
                result = method(manager)
                query_samples[label].append(time.perf_counter_ns() - began)
                json.dumps(result, sort_keys = True)
                samples[label].append(time.perf_counter_ns() - began)
        clean = lambda result: [{key: value for key, value in row.items()
                                 if key not in ('missingGeneralIndicators', 'paperPrevReceived_ns',
                                                'paperEarlierReceived_ns', 'received_ns', 'previousReceived_ns',
                                                'freshness', 'timing', 'nnaInputStatus', 'nnaOutputStatus',
                                                'strategyInputsStatus')} for row in result]
        self.assertEqual(clean(baseline.CurrencyAnalyses.getPaperTestStatus(manager)),
                         clean(currency_analyses.CurrencyAnalyses.getDiagnosticStatus(manager)))
        summarize = lambda values: {'mean_ns': statistics.mean(values), 'median_ns': statistics.median(values)}
        print('ATM_PAPER_STATUS_BENCHMARK ' + json.dumps({
            'baselineRevision': 'aa6f3c1',
            'query_only': {label: summarize(values) for label, values in query_samples.items()},
            'query_and_serialization': {label: summarize(values) for label, values in samples.items()}},
            sort_keys = True), flush = True)

    @unittest.skipUnless(os.environ.get('ATM_ANALYSIS_LATENCY_BENCHMARK') == '1', 'Opt-in paired real-function benchmark')
    def test_interleaved_original_real_functions(self):
        source = subprocess.check_output(['git', '--no-replace-objects', 'show',
            '9ca2597:src/live/core/market_analysis/currency_analysis.py'], cwd = ROOT)
        baseline = types.ModuleType('latency_original_currency_analysis')
        baseline.__file__ = currency_analysis.__file__
        exec(compile(source, '<git-9ca2597-currency_analysis>', 'exec'), baseline.__dict__)
        manager_source = subprocess.check_output(['git', '--no-replace-objects', 'show',
            '9ca2597:src/live/core/market_analysis/currency_analyses.py'], cwd = ROOT)
        baseline_manager = types.ModuleType('latency_original_currency_analyses')
        baseline_manager.__file__ = currency_analyses.__file__
        exec(compile(manager_source, '<git-9ca2597-currency_analyses>', 'exec'), baseline_manager.__dict__)
        inputs = [rows(1767225600 + index * 60) for index in range(240)]
        reports = []
        for code in ('NORMAL', 'PAPER_BTCUSDT'):
            samples = {'baseline': [], 'candidate': []}
            generation_samples = {'baseline': [], 'candidate': []}
            expected = None
            for repeat in range(13):
                order = ('baseline', 'candidate') if repeat % 2 == 0 else ('candidate', 'baseline')
                for label in order:
                    module = baseline if label == 'baseline' else currency_analysis
                    item, ipc = ready(module, code, indicators = True)
                    manager = receiver(baseline_manager if label == 'baseline' else currency_analyses, code)
                    generation_ns = 0
                    began = time.perf_counter_ns()
                    for batch in inputs:
                        for target, row in batch.items():
                            item.onDataStreamReceival(target, row)
                        process_start = time.perf_counter_ns()
                        item.process(False)
                        generation_ns += time.perf_counter_ns() - process_start
                        manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', **ipc.outputs[-1])
                        # IPC releases message metadata after handoff; retain only outputs for equivalence.
                        ipc.outputs[-1].pop('paperTiming', None)
                    duration = time.perf_counter_ns() - began
                    output = [row['linearizedAnalysis'] for row in ipc.outputs]
                    if expected is None:
                        expected = output
                    self.assertEqual(output, expected)
                    self.assertEqual(len(output), len(inputs))
                    if repeat:
                        samples[label].append(duration / len(inputs))
                        generation_samples[label].append(generation_ns / len(inputs))
            report = {'code': code, 'samples': 12, 'closedOutputsPerSample': len(inputs),
                      'baselineRevision': '9ca2597',
                      'scope': 'real receive/continuity/snapshot/aggregation/queue/SMA/process/linearization/dispatch/TM acceptance and buffering; in-memory IPC boundary; no NNA',
                      'generation': {label: {'mean_ns': statistics.mean(values), 'median_ns': statistics.median(values)}
                                     for label, values in generation_samples.items()},
                      **{label: {'mean_ns': statistics.mean(values), 'median_ns': statistics.median(values)}
                         for label, values in samples.items()}}
            report['meanRatio'] = report['candidate']['mean_ns'] / report['baseline']['mean_ns']
            report['medianRatio'] = report['candidate']['median_ns'] / report['baseline']['median_ns']
            report['generationMeanRatio'] = report['generation']['candidate']['mean_ns'] / report['generation']['baseline']['mean_ns']
            report['generationMedianRatio'] = report['generation']['candidate']['median_ns'] / report['generation']['baseline']['median_ns']
            report['detailedSampleIntervalMinutes'] = 5
            reports.append(report)
        print('ATM_ANALYSIS_LATENCY_BENCHMARK ' + json.dumps(reports), flush = True)
        for report in reports:
            self.assertLess(report['meanRatio'], 1.10, report)
            self.assertLess(report['medianRatio'], 1.10, report)
            self.assertLess(report['generationMeanRatio'], 1.10, report)
            self.assertLess(report['generationMedianRatio'], 1.10, report)
