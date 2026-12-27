"""Opt-in, offline paired benchmarks of unmodified baseline/current real methods.

Run through tests/run_tests.py with ATM_NO_TRADE_BENCHMARK=1. Git source is
compiled in memory; no worktree, sockets, accounts, database or output files.
Only external market input, clocks and IPC boundaries are fixtures.
"""
import copy
import gc
import json
import os
import statistics
import subprocess
import time
import types
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

from live.core.exchange import binance_api
from live.core.market_analysis import analyzer, currency_analysis, currency_analyses
from test_live_bar_close import PREFIX, T, call, fixture, trade
from test_live_analysis_latency import OutputIPC, TARGETS, receiver, rows


ROOT = Path(__file__).resolve().parents[2]
REVISION = '252d6d4f530c303f400e3beaf39b66e662b70a50'
if os.environ.get('ATM_NO_TRADE_DIAGNOSTIC_BASELINE') == '1':
    REVISION = '7437becce643b18b4dd9358769f3ed233ce7fe12'
if os.environ.get('ATM_NO_TRADE_HANDOVER_BASELINE') == '1':
    REVISION = '3ee65f0'
if os.environ.get('ATM_DIAGNOSTICS_PERF') in ('OFF', 'ON'):
    REVISION = '2684c92'
PAIRS = 31
SYMBOLS = 50


def baseline_modules():
    modules = {}
    for name, current, relative in (
            ('api', binance_api, 'exchange/binance_api.py'),
            ('analysis', currency_analysis, 'market_analysis/currency_analysis.py'),
            ('analyzer', analyzer, 'market_analysis/analyzer.py'),
            ('manager', currency_analyses, 'market_analysis/currency_analyses.py')):
        path = 'src/live/core/' + relative
        source = subprocess.check_output(['git', '--no-replace-objects', 'show', REVISION + ':' + path], cwd=ROOT)
        module = types.ModuleType('no_trade_baseline_' + name)
        module.__file__ = current.__file__
        exec(compile(source, '<git-' + REVISION + '-' + name + '>', 'exec'), module.__dict__)
        modules[name] = module
    return modules


CURRENT = {'api': binance_api, 'analysis': currency_analysis,
           'analyzer': analyzer, 'manager': currency_analyses}


def clean(value):
    # Wall/perf stamps are observations, not analysis values or stored market rows.
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()
                if key not in ('apiSent_ns', 'paperTiming')}
    if isinstance(value, (list, tuple, deque)):
        return [clean(item) for item in value]
    return value


def raw_kline(symbol, timestamp, count=60, quantity=20):
    return {'e': 'continuous_kline', 'ps': symbol, 'E': (timestamp+60)*1000,
            'k': {'i': '1m', 't': timestamp*1000, 'T': (timestamp+60)*1000-1,
                  'o': '10', 'h': '10', 'l': '10', 'c': '10', 'n': count,
                  'v': str(quantity), 'q': str(quantity*10), 'V': str(quantity),
                  'Q': str(quantity*10), 'x': True}}


def raw_trade(identifier, timestamp, symbol):
    result = trade(identifier, timestamp, symbol)
    # Binance timestamps are integer milliseconds, including sub-second trades.
    result['T'] = int(result['T'])
    return result


def make_api(module, symbols=SYMBOLS):
    api, _, sent, logs, requests = fixture(module.BinanceAPIManager, symbols)
    data = getattr(api, PREFIX + 'binance_TWM_StreamingData')
    connection = {'connectionID': 0, 'buffer': deque(), 'status': module.TWMSTATUS_READY,
                  'connectionName_market': 'offline_market', 'connectionName_public': 'offline_public',
                  'connectionTime': T-60, 'terminationCheckList': []}
    getattr(api, PREFIX + 'binance_TWM_Connections')[0] = connection
    setattr(api, PREFIX + 'connection_serverAvailable', True)
    setattr(api, PREFIX + 'binance_TWM_Restart', None)
    handlers = {module._BINANCE_TWM_STREAMDATATYPE_AGGTRADES:
                getattr(api, PREFIX + 'processTWMStreamMessages_AggTrade'),
                module._BINANCE_TWM_STREAMDATATYPE_KLINE:
                getattr(api, PREFIX + 'processTWMStreamMessages_Kline')}
    setattr(api, PREFIX + 'binance_TWM_StreamHandlers', handlers)
    for state in data.values():
        state.update(connectionID_MAIN=0, connectionID_EXPIRED=None)
        # Metrics/depth enter at the formatted IPC boundary in these workloads.
        # A future active metric prevents unrelated REST scheduling by the clock.
        state['metrics']['lastInterval'] = [T+86400, T+86459, 7., 70., 1.2, False,
                                            module.FORMATTEDDATATYPE_STREAMED]
        for subscriber in ('DATAMANAGER', 'ANALYZER0'):
            state['subscriptions'].append({
                'subscriber': subscriber, 'subscriptionID': None,
                'fID_kline': 'onKlineStreamReceival', 'fID_depth': 'onDepthStreamReceival',
                'fID_aggTrade': 'onAggTradeStreamReceival', 'fID_metric': 'onMetricStreamReceival',
                'closedOnly': subscriber == 'DATAMANAGER',
                'paperTiming': subscriber == 'ANALYZER0',
                'earlyAggTradeClose': subscriber == 'ANALYZER0'})
    return api, data, sent, logs, requests


def make_analysis(module, symbol, code):
    ipc = OutputIPC()
    ipc.currencies[symbol] = copy.deepcopy(ipc.currencies['BTCUSDT'])
    for target in TARGETS:
        ipc.currencies[symbol][target + 's_availableRanges'] = [[0, 2000000000]]
    settings = {key + '_Master': False for key in module.analyzers.ANALYSES}
    settings.update(SMA_Master=True, SMA_0_LineActive=True, SMA_0_NSamples=5,
                    NI_MinCompleteAnalysis=1, NI_NAnalysisToDisplay=2)
    item = module.CurrencyAnalysis(ipc, code, symbol, 'CONFIG', {0: settings}, '', generationID=1)
    item._CurrencyAnalysis__checkDataAvailable()
    item._CurrencyAnalysis__status = module.STATUS_ANALYZING
    return item, ipc


class Pipeline:
    """Real API interpretation/announcement, Analyzer routing, CA and TM acceptance."""
    def __init__(self, modules, symbols=SYMBOLS):
        self.modules = modules
        self.api, self.data, self.sent, self.logs, self.requests = make_api(modules['api'], symbols)
        self.items, self.ipcs, self.managers, self.receipts = {}, {}, {}, {}
        self.worker = modules['analyzer'].Analyzer.__new__(modules['analyzer'].Analyzer)
        subscriptions = {}
        for symbol in self.data:
            code = 'PAPER_' + symbol
            item, ipc = make_analysis(modules['analysis'], symbol, code)
            self.items[code], self.ipcs[code] = item, ipc
            self.receipts[code] = []
            self.managers[code] = receiver(modules['manager'], code)
            subscriptions[symbol] = {code}
            accept = self.managers[code]._CurrencyAnalyses__far_onAnalysisGeneration
            original_send = ipc.sendFAR
            def dispatch(original_send=original_send, accept=accept, code=code, **parameters):
                original_send(**parameters)
                if parameters.get('functionID') == 'onAnalysisGeneration':
                    self.receipts[code].append((parameters['functionParams']['linearizedAnalysis']['OPENTIME'], time.time()))
                    accept('ANALYZER0', **parameters['functionParams'])
            ipc.sendFAR = dispatch
        self.worker._Analyzer__currencyAnalysis = self.items
        self.worker._Analyzer__marketDataSubscription = subscriptions
        original_send = self.api.ipcA.sendFAR
        def route(**parameters):
            original_send(**parameters)
            if parameters['targetProcess'] == 'ANALYZER0':
                method = getattr(self.worker, '_Analyzer__far_' + parameters['functionID'])
                method('BINANCEAPI', **parameters['functionParams'])
        self.api.ipcA.sendFAR = route
        # Observe the connection's initial partial minute through its real
        # interpreter before any measured minute; a newly seen connection
        # intentionally cannot prove that its initial partial minute was empty.
        connection = getattr(self.api, PREFIX + 'binance_TWM_Connections')[0]
        for symbol in self.data:
            opened = raw_kline(symbol, T, 0, 0)
            opened['E'], opened['k']['x'] = T*1000, False
            connection['buffer'].append({'data': opened})
        with patch.object(modules['api'].time, 'time', return_value=T), \
             patch.object(modules['api'].time, 'monotonic', return_value=T):
            call(self.api, 'processTWMStreamMessages')

    def drain(self):
        for item in self.items.values():
            # The production process has a chunk limit; repeatedly schedule it
            # exactly as an Analyzer loop would until its current queue drains.
            for _ in range(100):
                item.process(False)
                if not item._CurrencyAnalysis__analysisQueue:
                    break

    def minute(self, timestamp, identifier, zero=False):
        module = self.modules['api']
        connection = getattr(self.api, PREFIX + 'binance_TWM_Connections')[0]
        if not zero:
            for offset in range(20):
                for symbol in self.data:
                    connection['buffer'].append({'data': raw_trade(identifier+offset, timestamp+1+offset/100, symbol)})
        for symbol in self.data:
            connection['buffer'].append({'data': raw_kline(symbol, timestamp, 0 if zero else 60, 0 if zero else 20)})
        with patch.object(module.time, 'time', return_value=timestamp+60), \
             patch.object(module.time, 'monotonic', return_value=timestamp+60):
            while connection['buffer']:
                for state in self.data.values(): state['lastAnnounced_ns'] = 0
                call(self.api, 'processTWMStreamMessages')
        with patch.object(module.time, 'time', return_value=timestamp+62), \
             patch.object(module.time, 'monotonic', return_value=timestamp+62):
            call(self.api, 'generateInternalStreamMessages')
            for state in self.data.values(): state['lastAnnounced_ns'] = 0
            call(self.api, 'processTWMStreamMessages')
            for symbol in self.data:
                for target in ('depth', 'metric'):
                    method = getattr(self.worker, '_Analyzer__far_on' + target.title() + 'StreamReceival')
                    method('BINANCEAPI', symbol, rows(timestamp)[target])
            self.drain()

    def finish(self, timestamp, identifier):
        module = self.modules['api']
        connection = getattr(self.api, PREFIX + 'binance_TWM_Connections')[0]
        for symbol in self.data:
            connection['buffer'].append({'data': raw_trade(identifier, timestamp+1, symbol)})
            self.data[symbol]['lastAnnounced_ns'] = 0
        with patch.object(module.time, 'time', return_value=timestamp+1), \
             patch.object(module.time, 'monotonic', return_value=timestamp+1):
            call(self.api, 'processTWMStreamMessages')
            self.drain()

    def signature(self):
        return {'databaseIPC': clean([message for message in self.sent if message['targetProcess'] == 'DATAMANAGER']),
                'outputs': {code: clean(ipc.outputs) for code, ipc in self.ipcs.items()},
                'tradeState': {symbol: clean((state['aggTrades']['lastStream'], state['aggTrades']['lastInterval']))
                               for symbol, state in self.data.items()},
                'tm': {code: clean(manager._CurrencyAnalyses__linearizedAnalyses[code]['data'])
                       for code, manager in self.managers.items()}}


def api_workload(modules):
    module = modules['api']
    batches = [make_api(module) for _ in range(8)]
    inputs = [raw_trade(index, T+1+index/100, symbol)
              for index in range(120) for symbol in batches[0][1]]
    for api, data, _, _, _ in batches:
        connection = getattr(api, PREFIX + 'binance_TWM_Connections')[0]
        for symbol in data:
            opened = raw_kline(symbol, T, 0, 0)
            opened['E'], opened['k']['x'] = T*1000, False
            connection['buffer'].append({'data': opened})
        with patch.object(module.time, 'time', return_value=T), \
             patch.object(module.time, 'monotonic', return_value=T):
            call(api, 'processTWMStreamMessages')
        connection['buffer'].extend({'data': row} for row in inputs)
        connection['buffer'].extend({'data': raw_kline(symbol, T, 360, 120)} for symbol in data)
    gc.collect()
    started = time.perf_counter_ns()
    for api, data, _, _, _ in batches:
        connection = getattr(api, PREFIX + 'binance_TWM_Connections')[0]
        with patch.object(module.time, 'time', return_value=T+60), \
             patch.object(module.time, 'monotonic', return_value=T+60):
            while connection['buffer']:
                for state in data.values(): state['lastAnnounced_ns'] = 0
                call(api, 'processTWMStreamMessages')
        with patch.object(module.time, 'time', return_value=T+62), \
             patch.object(module.time, 'monotonic', return_value=T+62):
            call(api, 'generateInternalStreamMessages')
            for state in data.values(): state['lastAnnounced_ns'] = 0
            call(api, 'processTWMStreamMessages')
    elapsed = time.perf_counter_ns()-started
    signatures = []
    for _, data, sent, _, _ in batches:
        early = [message for message in sent if message['functionParams'].get('paperEarlyClose')]
        if len(early) != SYMBOLS or any(message['functionParams'].get('confirmedNoTrade') for message in early):
            raise AssertionError('Expected one real-volume early-close IPC per symbol')
        signatures.append({'marketIPC': clean(sent), 'tradeState': clean([
            (state['aggTrades']['lastStream'], state['aggTrades']['lastInterval']) for state in data.values()])})
    return elapsed/len(batches), signatures


def analysis_workload(modules):
    analyses = [make_analysis(modules['analysis'], 'TEST'+str(index)+'USDT', 'PAPER_BENCH'+str(index))
                for index in range(SYMBOLS)]
    inputs = [rows(T+index*60) for index in range(32)]
    gc.collect()
    started = time.perf_counter_ns()
    for batch in inputs:
        for item, _ in analyses:
            for target, row in batch.items(): item.onDataStreamReceival(target, row)
            item.process(False)
    elapsed = time.perf_counter_ns()-started
    return elapsed/len(inputs), [clean(ipc.outputs) for _, ipc in analyses]


def full_workload(modules):
    pipeline = Pipeline(modules)
    gc.collect()
    started = time.perf_counter_ns()
    for index in range(24): pipeline.minute(T+index*60, index*20)
    # Real next-minute trades finalize stored originals without a synthetic close.
    pipeline.finish(T+1440, 480)
    elapsed = time.perf_counter_ns()-started
    return elapsed/24, pipeline.signature()


def summary(samples):
    before, after = samples['baseline'], samples['current']
    return {'samples': len(before),
            **{label: {'mean_ns': statistics.mean(values), 'median_ns': statistics.median(values)}
               for label, values in samples.items()},
            'meanChange_pct': (statistics.mean(after)/statistics.mean(before)-1)*100,
            'medianChange_pct': (statistics.median(after)/statistics.median(before)-1)*100}


@unittest.skipUnless(os.environ.get('ATM_NO_TRADE_BENCHMARK') == '1', 'Requires ATM_NO_TRADE_BENCHMARK=1')
class NoTradeSpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = baseline_modules()

    def test_paired_real_functions_50_symbols(self):
        reports = []
        for scope, workload, unit in (
                ('api_main', api_workload, '50 symbols / 120 real trades per symbol / Kline / minute generator / announcements'),
                ('ca_main', analysis_workload, 'one closed minute / 50 symbols / SMA'),
                ('api_analyzer_ca_tm_full', full_workload, 'one closed minute / 50 symbols / 20 real trades per symbol / SMA')):
            samples = {'baseline': [], 'current': []}
            raw_pairs = []
            for repeat in range(PAIRS+2):
                order = ('baseline', 'current') if repeat % 2 == 0 else ('current', 'baseline')
                results, pair = {}, {'order': order}
                for label in order:
                    results[label] = workload(self.baseline if label == 'baseline' else CURRENT)
                    pair[label+'_ns'] = results[label][0]
                    if repeat >= 2: samples[label].append(results[label][0])
                self.assertEqual(results['baseline'][1], results['current'][1], scope+' functional parity')
                if repeat >= 2: raw_pairs.append(pair)
            reports.append({'scope': scope, 'unit': unit, 'symbols': SYMBOLS,
                            'baselineRevision': REVISION, 'functionalParity': True,
                            'warmupPairs': 2, 'rawPairs': raw_pairs, **summary(samples)})
        print('ATM_NO_TRADE_NORMAL_BENCHMARK '+json.dumps(reports, sort_keys=True), flush=True)

    def test_confirmed_empty_minutes_wait_database_and_duplicate_parity(self):
        reports = []
        for gap in (1, 5, 60):
            pipelines = {label: Pipeline(modules, 1) for label, modules in (('baseline', self.baseline), ('current', CURRENT))}
            before_resume = {}
            for label, pipeline in pipelines.items():
                pipeline.minute(T, 0)  # Actual traded minute and connection warm-up.
                for index in range(1, gap+1): pipeline.minute(T+index*60, 20, zero=True)
                before_resume[label] = pipeline.signature()
                pipeline.minute(T+(gap+1)*60, 20)
                # Finalize the next actual traded interval by the next real ID.
                pipeline.finish(T+(gap+2)*60, 40)
            old, new = pipelines['baseline'].signature(), pipelines['current'].signature()
            self.assertEqual(old['databaseIPC'], new['databaseIPC'], 'Original DB-bound messages must remain exact')
            self.assertEqual(old['tradeState'], new['tradeState'], 'Real trade IDs/accumulators must remain exact')
            self.assertEqual(old['outputs'], new['outputs'], 'Catch-up analysis results must remain exact')
            self.assertEqual(old['tm'], new['tm'])
            code = next(iter(new['outputs']))
            old_times = [row['linearizedAnalysis']['OPENTIME'] for row in before_resume['baseline']['outputs'][code]]
            new_times = [row['linearizedAnalysis']['OPENTIME'] for row in before_resume['current']['outputs'][code]]
            self.assertEqual(new_times, [T+index*60 for index in range(gap+1)])
            if (os.environ.get('ATM_NO_TRADE_DIAGNOSTIC_BASELINE') == '1'
                    or os.environ.get('ATM_NO_TRADE_HANDOVER_BASELINE') == '1'):
                self.assertEqual(old_times, new_times, 'Empty-minute outputs must advance in the same order')
            else:
                self.assertEqual(old_times, [T])
            all_times = [row['linearizedAnalysis']['OPENTIME'] for row in new['outputs'][code]]
            self.assertEqual(len(all_times), len(set(all_times)))
            early = [message['functionParams'] for message in pipelines['current'].sent
                     if message['functionParams'].get('confirmedNoTrade')]
            self.assertEqual(len(early), gap)
            for params in early:
                self.assertTrue(params['paperEarlyClose'])
                self.assertEqual(params['aggTrade'][2:8], (None,)*6)
                self.assertTrue(params['aggTrade'][8])
                self.assertEqual(params['aggTrade'][9], binance_api.FORMATTEDDATATYPE_DUMMY)
            reports.append({'gapMinutes': gap,
                            **({'baselineRevision': REVISION} if (
                                os.environ.get('ATM_NO_TRADE_DIAGNOSTIC_BASELINE') == '1'
                                or os.environ.get('ATM_NO_TRADE_HANDOVER_BASELINE') == '1') else {}),
                            'baselineOutputsBeforeNextTrade': len(old_times),
                            'currentOutputsBeforeNextTrade': len(new_times),
                            'confirmedEmptyOutputsAdvanced': gap, 'databaseIPCParity': True,
                            'catchupOutputParity': True, 'duplicateOutputs': 0,
                            'replayWaitAfterClose_s': {
                                label: [received-(opened+60) for opened, received in pipeline.receipts[code]
                                        if T < opened <= T+gap*60]
                                for label, pipeline in pipelines.items()}})
        print('ATM_NO_TRADE_REPLAY '+json.dumps(reports, sort_keys=True), flush=True)
