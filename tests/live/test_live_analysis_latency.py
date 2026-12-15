"""Offline closed-sample timing, mixed-routing and unchanged-source benchmarks."""
import json
import os
from collections import deque
from pathlib import Path
import statistics
import subprocess
import time
import types
import unittest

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


def ready(module, code, indicators = False):
    ipc = OutputIPC()
    for target in TARGETS:
        ipc.currencies['BTCUSDT'][target + 's_availableRanges'] = [[0, 2000000000]]
    configuration = {}
    if indicators:
        settings = {key + '_Master': False for key in module.analyzers.ANALYSES}
        settings.update(SMA_Master = True, SMA_0_LineActive = True, SMA_0_NSamples = 5,
                        NI_MinCompleteAnalysis = 1, NI_NAnalysisToDisplay = 2)
        configuration[0] = settings
    item = module.CurrencyAnalysis(ipc, code, 'BTCUSDT', 'CONFIG', configuration, '', generationID = 1)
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
              'linearizedAnalyses': {code: {'lastReceived': None, 'data': {}, 'timestamps': deque()}}}
    fields['allocator'] = AnalyzerAllocator(OutputIPC(), ['ANALYZER0'], records,
                                            lambda *args: None, lambda *args: None,
                                            lambda *args: None, lambda *args: None)
    for name, value in fields.items():
        setattr(manager, '_CurrencyAnalyses__' + name, value)
    return manager


class AnalysisLatencyTests(unittest.TestCase):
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

        status = manager.getPaperTestStatus()[0]
        self.assertEqual(status['generalIndicatorCount'], 1)
        self.assertEqual(status['generalIndicatorsReady'], 0)
        self.assertEqual(status['missingGeneralIndicators'], ['0_SMA_0'])

        manager._CurrencyAnalyses__linearizedAnalyses[code]['data'][1]['0_SMA_0_VALUE'] = 1.0
        status = manager.getPaperTestStatus()[0]
        self.assertEqual(status['generalIndicatorCount'], 1)
        self.assertEqual(status['generalIndicatorsReady'], 1)
        self.assertEqual(status['missingGeneralIndicators'], [])

    def test_closed_output_has_per_type_observations_and_no_result_contamination(self):
        item, ipc = ready(currency_analysis, 'PAPER_BTCUSDT')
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
        code = 'PAPER_BTCUSDT'
        item, ipc = ready(currency_analysis, code, indicators = True)
        manager = receiver(currency_analyses, code)
        start = 1767225600 + item._CurrencyAnalysis__paperTimingPhase * 60
        for index in range(2):
            for target, row in rows(start + index * 60).items():
                item.onDataStreamReceival(target, row)
            item.process(False)
            parameters = ipc.outputs[-1]
            manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', **parameters)
            status = manager.getPaperTestStatus()[0]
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
        self.assertEqual(normal._CurrencyAnalysis__data_raw['aggTrade'], {})
        self.assertEqual(paper._CurrencyAnalysis__data_raw['aggTrade'][1767225600], row)
        receive('BINANCEAPI', 'BTCUSDT', rows(1767225600, False)['aggTrade'])
        receive('BINANCEAPI', 'BTCUSDT', row)
        self.assertEqual(paper._CurrencyAnalysis__stream['aggTrade']['lastStream'], (1767225600, True))
        self.assertEqual(normal._CurrencyAnalysis__data_raw['aggTrade'][1767225600], row)
        worker._Analyzer__marketDataSubscription['BTCUSDT'].remove('PAPER_BTCUSDT')
        del worker._Analyzer__currencyAnalysis['PAPER_BTCUSDT']
        receive('BINANCEAPI', 'BTCUSDT', rows(1767225660)['aggTrade'], paperEarlyClose = True)
        self.assertNotIn(1767225660, normal._CurrencyAnalysis__data_raw['aggTrade'])
        receive('BINANCEAPI', 'BTCUSDT', rows(1767225660)['aggTrade'])
        self.assertIn(1767225660, normal._CurrencyAnalysis__data_raw['aggTrade'])

    def test_timings_bounded_and_reset(self):
        item, _ = ready(currency_analysis, 'PAPER_BTCUSDT')
        for timestamp in range(1767225600, 1767225600 + 350 * 60, 60):
            item.onDataStreamReceival('kline', rows(timestamp)['kline'])
        self.assertEqual(len(item._CurrencyAnalysis__paperTimings), 64)
        item.restart({})
        self.assertEqual(item._CurrencyAnalysis__paperTimings, {})
        self.assertIsNone(item._CurrencyAnalysis__paperEarlyAggTradeCloseTS)

    @unittest.skipUnless(os.environ.get('ATM_PAPER_STATUS_BENCHMARK') == '1', 'Opt-in paper status benchmark')
    def test_paper_status_query_and_serialization_benchmark(self):
        source = subprocess.check_output(['git', '--no-replace-objects', 'show',
            'd05e042:src/live/core/market_analysis/currency_analyses.py'], cwd = ROOT)
        baseline = types.ModuleType('paper_status_baseline')
        baseline.__file__ = currency_analyses.__file__
        exec(compile(source, '<git-d05e042-currency_analyses>', 'exec'), baseline.__dict__)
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
                          else currency_analyses.CurrencyAnalyses.getPaperTestStatus)
                began = time.perf_counter_ns()
                result = method(manager)
                query_samples[label].append(time.perf_counter_ns() - began)
                json.dumps(result, sort_keys = True)
                samples[label].append(time.perf_counter_ns() - began)
        clean = lambda result: [{key: value for key, value in row.items()
                                 if key != 'missingGeneralIndicators'} for row in result]
        self.assertEqual(clean(baseline.CurrencyAnalyses.getPaperTestStatus(manager)),
                         clean(currency_analyses.CurrencyAnalyses.getPaperTestStatus(manager)))
        summarize = lambda values: {'mean_ns': statistics.mean(values), 'median_ns': statistics.median(values)}
        print('ATM_PAPER_STATUS_BENCHMARK ' + json.dumps({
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
