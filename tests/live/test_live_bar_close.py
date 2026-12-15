"""Offline real-method minute closure and interleaved HEAD/current benchmarks.

Run only with tests/run_tests.py test_live_bar_close. No sockets or DB access.
"""
import statistics
import os
import gc
import subprocess
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from live.core.exchange import binance_api as production


T = 1800000000
PREFIX = '_BinanceAPIManager__'


def call(api, name, *args, **kwargs):
    return getattr(api, PREFIX+name)(*args, **kwargs)


def trade(identifier=0, timestamp=T+1, symbol='TESTUSDT', quantity='1', maker=False):
    return {'e': 'aggTrade', 's': symbol, 'a': identifier, 'f': identifier*3, 'l': identifier*3+2,
            'p': '10', 'q': quantity, 'm': maker, 'T': timestamp*1000}


def fixture(cls=production.BinanceAPIManager, symbols=1):
    api = cls.__new__(cls)
    calls, logs, requests = [], [], []
    api.ipcA = SimpleNamespace(sendFAR=lambda **params: calls.append(params))
    api.config_BinanceAPI = {'rateLimitIPSharingNumber': 1}
    for name, value in {'binance_TWM_StreamingData': {}, 'binance_TWM_Connections': {},
                        'isg_last_check': None, 'binance_fetchBlock': False,
                        'binance_fetchRetryAfter': 0, 'binance_fetchRequests': {},
                        'binance_fetchRequests_SymbolsByPriority': {0: set(), 1: set(), 2: set()},
                        'logger': lambda **params: logs.append(params),
                        'addFetchRequest': lambda **params: requests.append(params),
                        'recordMetricRESTEvidence': lambda *args, **kwargs: None,
                        'checkAPIRateLimit': lambda **params: True}.items():
        setattr(api, PREFIX+name, value)
    for index in range(symbols):
        symbol = 'TESTUSDT' if symbols == 1 else f'TEST{index}USDT'
        def state(container):
            return {container: {}, 'waitingFetch': False, 'buffer': [],
                    'lastStream': None, 'lastInterval': None}
        data = {'quantityPrecision': 3, 'quotePrecision': 3, 'pricePrecision': 3,
                'klines': state('klines'), 'aggTrades': state('aggTrades'),
                'depths': state('depths'), 'metrics': state('metrics'), 'updatedTypes': 0,
                'lastAnnounced_ns': 0, 'subscriptions': [], 'fetchPriority': 2}
        data['metrics'].update(pollingStandBy=None, pollingRetry=None)
        data['metrics']['lastInterval'] = [T, T+59, 7., 70., 1.2, False, production.FORMATTEDDATATYPE_STREAMED]
        data['metrics']['lastStream'] = (T, False)
        getattr(api, PREFIX+'binance_TWM_StreamingData')[symbol] = data
    handlers = {production._BINANCE_TWM_STREAMDATATYPE_AGGTRADES: getattr(api, PREFIX+'processTWMStreamMessages_AggTrade')}
    setattr(api, PREFIX+'binance_TWM_StreamHandlers', handlers)
    return api, next(iter(getattr(api, PREFIX+'binance_TWM_StreamingData').values())), calls, logs, requests


def subscribe(api, requester='ANALYZER0', early=True):
    call(api, 'far_registerStreamSubscription', requester, None, 'TESTUSDT',
         paperTiming=early, earlyAggTradeClose=early)


def reconcile(data, closed=True):
    data['klines']['lastInterval'] = [T, T+59, 10., 10., 10., 10., 3, 1., 10., 1., 10., closed,
                                      production.FORMATTEDDATATYPE_STREAMED]
    data['klines']['lastExchangeClosed'] = data['klines']['lastInterval']
    data['klines']['lastExchangeClosedReceived'] = time.monotonic()-3


class MinuteClosureTests(unittest.TestCase):
    def tick(self, api, timestamp):
        with patch.object(production.time, 'time', return_value=timestamp):
            call(api, 'generateInternalStreamMessages')

    def test_matching_kline_grace_optin_and_storage_isolation(self):
        api, data, sent, _, _ = fixture()
        subscribe(api)
        subscribe(api, 'DATAMANAGER', False)
        sent.clear()
        call(api, 'processTWMStreamMessages_AggTrade', trade())
        reconcile(data)
        original = list(data['aggTrades']['lastInterval'])
        self.tick(api, T+61)
        self.assertNotIn('paperClose', data['aggTrades'])
        self.tick(api, T+62)
        self.assertEqual(data['aggTrades']['lastInterval'], original)
        self.assertEqual(data['aggTrades']['lastStream'], 0)
        call(api, 'processTWMStreamMessages')
        early = [item for item in sent if item['functionParams'].get('paperEarlyClose')]
        self.assertEqual(len(early), 1)
        self.assertEqual(early[0]['targetProcess'], 'ANALYZER0')
        self.assertIsInstance(early[0]['functionParams']['apiSent_ns'], int)
        self.assertEqual(early[0]['functionParams']['aggTrade'][2:8], (1., 0, 3, 0, 10., 0))
        self.tick(api, T+63)
        self.assertNotIn('paperClose', data['aggTrades'])
        self.assertTrue(all('apiSent_ns' not in row['functionParams'] for row in sent if row['targetProcess'] == 'DATAMANAGER'))

    def test_missing_or_mismatching_exchange_confirmation_falls_back(self):
        for kind in ('missing', 'open', 'different_minute', 'base', 'quote', 'pending', 'buffered'):
            with self.subTest(kind=kind):
                api, data, _, _, _ = fixture()
                subscribe(api)
                call(api, 'processTWMStreamMessages_AggTrade', trade())
                reconcile(data)
                if kind == 'missing': data['klines']['lastExchangeClosed'] = None
                if kind == 'open': data['klines']['lastInterval'][11] = False
                if kind == 'different_minute': data['klines']['lastInterval'][0] += 60
                if kind == 'base': data['klines']['lastInterval'][7] += .001
                if kind == 'quote': data['klines']['lastInterval'][8] += .001
                if kind == 'pending': data['aggTrades']['waitingFetch'] = True
                if kind == 'buffered': data['aggTrades']['buffer'].append((0, 10., 1., False, 3, T+1))
                self.tick(api, T+65)
                self.assertNotIn('paperClose', data['aggTrades'])

    def test_late_real_trade_duplicates_and_final_original_remain_exact(self):
        api, data, sent, logs, _ = fixture()
        subscribe(api)
        subscribe(api, 'DATAMANAGER', False)
        call(api, 'processTWMStreamMessages_AggTrade', trade())
        reconcile(data)
        self.tick(api, T+62)
        call(api, 'processTWMStreamMessages')
        call(api, 'processTWMStreamMessages_AggTrade', trade(1, T+58, quantity='2', maker=True))
        call(api, 'processTWMStreamMessages_AggTrade', trade(1, T+58, quantity='2', maker=True))
        call(api, 'processTWMStreamMessages_AggTrade', trade(2, T+60))
        self.assertEqual(data['aggTrades']['aggTrades'][T][2:8], (1., 2., 3, 3, 10., 20.))
        self.assertTrue(data['aggTrades']['aggTrades'][T][8])
        self.assertEqual(data['aggTrades']['lastStream'], 2)
        self.assertEqual(len([log for log in logs if 'Late AggTrade' in log['message']]), 1)
        data['lastAnnounced_ns'] = 0
        data['updatedTypes'] |= production._BINANCE_TWM_STREAMDATATYPE_FLAGS['aggTrade']
        call(api, 'processTWMStreamMessages')
        finals = [row for row in sent if row['targetProcess'] == 'DATAMANAGER' and row['functionParams'].get('aggTrade', (None,))[0] == T]
        self.assertTrue(any(row['functionParams']['aggTrade'][8] for row in finals))

    def test_no_phantom_empty_minute_or_id_advance(self):
        api, data, _, _, _ = fixture()
        subscribe(api)
        reconcile(data)
        self.tick(api, T+600)
        self.assertIsNone(data['aggTrades']['lastInterval'])
        self.assertIsNone(data['aggTrades']['lastStream'])
        self.assertNotIn('paperClose', data['aggTrades'])

    def test_missing_trade_fields_and_invalid_ids_remain_recovery_only(self):
        for field in ('p', 'q', 'm', 'T', 'f', 'l'):
            with self.subTest(missing=field):
                api, data, _, _, requests = fixture()
                malformed = trade()
                del malformed[field]
                self.assertFalse(call(api, 'processTWMStreamMessages_AggTrade', malformed)[2])
                self.assertIsNone(data['aggTrades']['lastStream'])
                self.assertIsNone(data['aggTrades']['lastInterval'])
                self.assertTrue(data['aggTrades']['waitingFetch'])
                self.assertEqual(len(requests), 1)

    def test_exchange_close_is_retained_across_new_kline_and_real_grace(self):
        api, data, _, _, _ = fixture()
        subscribe(api)
        call(api, 'processTWMStreamMessages_AggTrade', trade())
        def kline(timestamp, closed):
            return {'ps': 'TESTUSDT', 'E': (timestamp+60)*1000,
                    'k': {'t': timestamp*1000, 'T': (timestamp+60)*1000-1,
                          'o': '10', 'h': '10', 'l': '10', 'c': '10', 'n': 3,
                          'v': '1', 'q': '10', 'V': '1', 'Q': '10', 'x': closed}}
        with patch.object(production.time, 'monotonic', return_value=100.):
            call(api, 'processTWMStreamMessages_Kline', kline(T, True))
        call(api, 'processTWMStreamMessages_Kline', kline(T+60, False))
        self.assertEqual(data['klines']['lastInterval'][0], T+60)
        self.assertEqual(data['klines']['lastExchangeClosed'][0], T)
        with patch.object(production.time, 'monotonic', return_value=101.):
            self.tick(api, T+65)
        self.assertNotIn('paperClose', data['aggTrades'])
        with patch.object(production.time, 'monotonic', return_value=102.):
            self.tick(api, T+66)
        self.assertIn('paperClose', data['aggTrades'])

    def test_metric_stream_missing_fields_preserves_ready_values(self):
        api, data, _, _, _ = fixture()
        result = call(api, 'processInternalStreamMessages_Metric',
                      {'s': 'TESTUSDT', 'E': T, 'a': T+59, 'x': True}, True)
        self.assertTrue(result[2])
        self.assertEqual(data['metrics']['lastInterval'][2:5], [7., 70., 1.2])

    def test_local_metric_closes_do_not_consume_poll_retry_budget(self):
        for pending in (False, True):
            for offset in (0, 240):
                with self.subTest(pending=pending, offset=offset):
                    api, data, _, _, _ = fixture()
                    metric = data['metrics']
                    metric['lastInterval'] = [T+offset, T+offset+59, None, None, None, False,
                                              production.FORMATTEDDATATYPE_INCOMPLETE]
                    metric['lastStream'] = (T+offset, False)
                    metric['waitingFetch'] = pending
                    retry = (T, 2, T+1000)
                    metric['pollingRetry'] = retry
                    self.tick(api, T+offset+62)
                    self.assertEqual(metric['pollingRetry'], retry)
                    self.assertTrue(metric['metrics'][T+offset][5])

    def test_actual_partial_poll_consumes_one_retry_per_bucket(self):
        api, data, _, _, _ = fixture()
        metric = data['metrics']
        metric['lastInterval'][2:5] = [None, None, None]
        task = {'status': 'formatted', 'fetchTarget': None,
                'data': [(T+i*60, T+i*60+59, None, None, None, False,
                          production.FORMATTEDDATATYPE_INCOMPLETE) for i in range(2)]}
        with patch.object(production.time, 'time', return_value=T+3):
            call(api, 'handleFetchTask_REST_metric', 'TESTUSDT', 'poll', task, True, None)
        self.assertEqual(metric['pollingRetry'], (T, 1, T+8))
        metric['waitingFetch'] = True
        self.tick(api, T+122)
        self.assertEqual(metric['pollingRetry'], (T, 1, T+8))

    def test_queued_real_next_minute_supersedes_pending_paper_snapshot(self):
        api, data, sent, _, _ = fixture()
        subscribe(api)
        sent.clear()
        call(api, 'processTWMStreamMessages_AggTrade', trade())
        reconcile(data)
        self.tick(api, T+62)
        call(api, 'processTWMStreamMessages_AggTrade', trade(1, T+60))
        call(api, 'processTWMStreamMessages')
        self.assertFalse(any(row['functionParams'].get('paperEarlyClose') for row in sent))

    def test_subscription_upgrade_and_initialization(self):
        api, data, _, _, _ = fixture()
        subscribe(api, early=False)
        subscribe(api)
        self.assertEqual(len(data['subscriptions']), 1)
        self.assertTrue(data['subscriptions'][0]['paperTiming'])
        self.assertTrue(data['subscriptions'][0]['earlyAggTradeClose'])
        setattr(api, PREFIX+'binance_MarketExchangeInfo_Symbols', {'NEW': {'pricePrecision': 2, 'quantityPrecision': 2, 'quotePrecision': 2}})
        setattr(api, PREFIX+'binance_TWM_StreamingData_SubscriptionsBackUp', {})
        call(api, 'initializeStreamingDataForSymbol', 'NEW')

    def test_metric_pending_rest_closes_known_values_without_new_requests(self):
        api, data, _, _, requests = fixture()
        data['metrics']['waitingFetch'] = True
        setattr(api, PREFIX+'binance_fetchBlock', True)
        setattr(api, PREFIX+'binance_fetchRetryAfter', T+1000)
        self.tick(api, T+62)
        self.assertEqual(data['metrics']['metrics'][T][2:6], (7., 70., 1.2, True))
        self.assertEqual(data['metrics']['lastInterval'][0], T+60)
        self.assertFalse(requests)

    def test_metric_missing_fields_stay_missing_and_bucket_does_not_leak(self):
        api, data, _, _, _ = fixture()
        data['metrics']['waitingFetch'] = True
        data['metrics']['lastInterval'] = [T+240, T+299, 7., None, 1.2, False, production.FORMATTEDDATATYPE_INCOMPLETE]
        data['metrics']['lastStream'] = (T+240, False)
        self.tick(api, T+302)
        self.assertEqual(data['metrics']['metrics'][T+240][2:6], (7., None, 1.2, True))
        self.assertEqual(data['metrics']['lastInterval'][2:5], [None, None, None])

    def test_late_poll_completes_retained_and_active_minute_without_rewinding(self):
        api, data, _, _, _ = fixture()
        data['metrics']['lastInterval'][3] = None
        data['metrics']['waitingFetch'] = True
        self.tick(api, T+62)
        task = {'status': 'formatted', 'data': [(T, T+59, 7., 70., 1.2, False, production.FORMATTEDDATATYPE_FETCHED)], 'fetchTarget': None}
        call(api, 'handleFetchTask_REST_metric', 'TESTUSDT', 'poll', task, True, None)
        self.assertEqual(data['metrics']['lastInterval'][0], T+60)
        self.assertEqual(data['metrics']['lastInterval'][2:5], [7., 70., 1.2])
        self.assertEqual(data['metrics']['lastStream'][0], T+60)
        self.assertEqual(data['metrics']['metrics'][T][2:6], (7., 70., 1.2, True))

    def test_120_second_block_announces_both_late_metric_closes(self):
        api, data, sent, logs, requests = fixture()
        subscribe(api, 'DATAMANAGER', False)
        sent.clear()
        metric = data['metrics']
        metric['lastInterval'][2:5] = [None, None, None]
        metric['waitingFetch'] = True
        setattr(api, PREFIX+'binance_fetchBlock', True)
        setattr(api, PREFIX+'binance_fetchRetryAfter', T+140)
        endpointCalls = []
        def oi(**kwargs):
            endpointCalls.append(('OI', kwargs))
            return [{'timestamp': T*1000, 'sumOpenInterest': '7', 'sumOpenInterestValue': '70'}]
        def ls(**kwargs):
            endpointCalls.append(('LS', kwargs))
            return [{'timestamp': T*1000, 'longShortRatio': '1.2'}]
        setattr(api, PREFIX+'binance_client_default', SimpleNamespace(
            futures_open_interest_hist=oi, futures_global_longshort_ratio=ls))
        task = {'status': 'pending', 'fetchTarget': (T, T+59)}
        for timestamp in (T+62, T+122):
            self.tick(api, timestamp)
            call(api, 'handleFetchTask_REST_metric', 'TESTUSDT', 'poll', task, True, None)
            data['lastAnnounced_ns'] = 0
            call(api, 'processTWMStreamMessages')
        self.assertFalse(endpointCalls)
        self.assertFalse(requests)
        self.assertEqual(set(metric['pendingIntervals']), {T, T+60})
        self.assertFalse(metric['metrics'])
        incomplete = [row['functionParams']['metric'] for row in sent
                      if row['targetProcess'] == 'DATAMANAGER' and row['functionParams'].get('metric', (None,)*6)[5]]
        self.assertEqual([(row[0], row[2:6]) for row in incomplete],
                         [(T, (None, None, None, True)), (T+60, (None, None, None, True))])

        sent.clear()
        setattr(api, PREFIX+'binance_fetchBlock', False)
        with patch.object(production.time, 'time', return_value=T+156.9):
            call(api, 'handleFetchTask_REST_metric', 'TESTUSDT', 'poll', task, True, None)
        data['lastAnnounced_ns'] = 0
        call(api, 'processTWMStreamMessages')
        recovered = [row['functionParams']['metric'] for row in sent
                     if row['targetProcess'] == 'DATAMANAGER' and row['functionParams'].get('metric', (None,)*6)[5]]
        self.assertEqual([(row[0], row[2:6]) for row in recovered],
                         [(T, (7., 70., 1.2, True)), (T+60, (7., 70., 1.2, True))])
        self.assertEqual([endpoint for endpoint, _ in endpointCalls], ['OI', 'LS'])
        self.assertEqual(task['status'], 'complete')
        self.assertEqual(metric['lastInterval'][0], T+120)
        self.assertEqual(metric['lastInterval'][2:6], [7., 70., 1.2, False])
        self.assertEqual(metric['lastStream'], (T+120, False))
        self.assertNotIn('pendingIntervals', metric)
        self.assertFalse(logs)

    def test_503_retry_after_preserves_cached_oi_and_blocks_followup(self):
        api, data, _, _, _ = fixture()
        data['metrics']['lastInterval'][2:5] = [None, None, None]
        calls = []
        class Failure(Exception):
            status_code = 503
            response = SimpleNamespace(headers={'Retry-After': '120'}, status_code=503)
        def fail(**kwargs):
            calls.append(kwargs)
            raise Failure('offline 503 fixture')
        setattr(api, PREFIX+'binance_client_default', SimpleNamespace(
            futures_open_interest_hist=lambda **kwargs: [{'timestamp': T*1000, 'sumOpenInterest': '7', 'sumOpenInterestValue': '70'}],
            futures_global_longshort_ratio=fail))
        task = {'status': 'pending', 'fetchTarget': (T, T+59)}
        with patch.object(production.time, 'time', return_value=T+4):
            call(api, 'handleFetchTask_REST_metric', 'TESTUSDT', 'poll', task, True, None)
            call(api, 'handleFetchTask_REST_metric', 'TESTUSDT', 'poll', task, True, None)
        self.assertEqual(len(calls), 1)
        self.assertTrue(task['metricOI'])
        self.assertEqual(data['metrics']['lastInterval'][2:5], [7., 70., None])
        self.assertIsNone(data['metrics']['pollingRetry'])
        self.assertEqual(getattr(api, PREFIX+'binance_fetchRetryAfter'), T+124)
        data['metrics']['waitingFetch'] = True
        self.tick(api, T+62)
        self.assertTrue(data['metrics']['metrics'][T][5])
        self.assertEqual(data['metrics']['metrics'][T][2:5], (7., 70., None))

    def test_cached_oi_partial_empty_and_unrelated_bucket_do_not_invent_fields(self):
        api, data, _, _, _ = fixture()
        data['metrics']['lastInterval'][2:5] = [None, None, 1.2]
        call(api, 'releaseCachedMetricOI', 'TESTUSDT', [
            {'timestamp': (T-300)*1000, 'sumOpenInterest': '99'},
            {'timestamp': T*1000, 'sumOpenInterest': '7'},
            {'timestamp': T*1000, 'sumOpenInterest': None, 'sumOpenInterestValue': '70'},
            {'timestamp': (T+1)*1000, 'sumOpenInterest': '900'}])
        self.assertEqual(data['metrics']['lastInterval'][2:5], [7., 70., 1.2])
        call(api, 'releaseCachedMetricOI', 'TESTUSDT', [])
        self.assertEqual(data['metrics']['lastInterval'][2:5], [7., 70., 1.2])


class OriginalComparisonTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("ATM_LIVE_BAR_CLOSE_BENCH") == "1", "Requires ATM_LIVE_BAR_CLOSE_BENCH=1")
    def test_interleaved_actual_methods_50_symbols(self):
        root = Path(__file__).resolve().parents[2]
        source = subprocess.run(['git', 'show', '9ca2597:src/live/core/exchange/binance_api.py'], cwd=root,
                                check=True, capture_output=True, text=True, encoding='utf-8').stdout
        namespace = {'__name__': 'offline_original_binance'}
        exec(compile(source, 'git:9ca2597/binance_api.py', 'exec'), namespace)
        original = namespace['BinanceAPIManager']
        timings = {mode: {'original': [], 'current': []} for mode in ('main', 'full')}
        signatures = {}
        stages = {'original': [0., 0., 0.], 'current': [0., 0., 0.]}
        for repeat in range(16):
            for mode in ('main', 'full'):
                order = (('original', original), ('current', production.BinanceAPIManager))
                if repeat % 2: order = order[::-1]
                for label, cls in order:
                    batches = []
                    for batch in range(8):
                        api, _, sent, _, _ = fixture(cls, 50)
                        data = getattr(api, PREFIX+'binance_TWM_StreamingData')
                        inputs = [trade(identifier, T+identifier/100, symbol) for identifier in range(20) for symbol in data]
                        for symbol, state in data.items():
                            for subscriber in ('DATAMANAGER', 'ANALYZER0'):
                                state['subscriptions'].append({
                                    'subscriber': subscriber, 'subscriptionID': None,
                                    'fID_kline': 'onKlineStreamReceival', 'fID_depth': 'onDepthStreamReceival',
                                    'fID_aggTrade': 'onAggTradeStreamReceival', 'fID_metric': 'onMetricStreamReceival',
                                    'closedOnly': subscriber == 'DATAMANAGER',
                                    'paperTiming': subscriber == 'ANALYZER0',
                                    'earlyAggTradeClose': subscriber == 'ANALYZER0'})
                            # Actual Exchange-Closed Kline Input, Not A Synthetic Closure.
                            call(api, 'processTWMStreamMessages_Kline', {
                                'ps': symbol, 'E': (T+60)*1000,
                                'k': {'t': T*1000, 'T': (T+60)*1000-1,
                                      'o': '10', 'h': '10', 'l': '10', 'c': '10', 'n': 60,
                                      'v': '20', 'q': '200', 'V': '20', 'Q': '200', 'x': True}})
                            state['klines']['lastExchangeClosedReceived'] = time.monotonic()-3
                        if mode == 'full':
                            getattr(api, PREFIX+'binance_TWM_Connections')[0] = {'connectionID': 0, 'buffer': deque({'data': row} for row in inputs)}
                            for state in data.values(): state['connectionID_EXPIRED'] = None
                        batches.append((api, data, inputs, sent))
                    # Expired Fixture Managers Contain Bound-Handler Cycles; Collect
                    # Them Before Timing Either Revision, Never During A Later Rival.
                    gc.collect()
                    with patch.object(production.time, 'time', return_value=T+62):
                        begin = time.perf_counter_ns()
                        for api, data, inputs, sent in batches:
                            if mode == 'main':
                                handler = getattr(api, PREFIX+'processTWMStreamMessages_AggTrade')
                                for row in inputs: handler(row)
                            else:
                                stageBegin = time.perf_counter_ns()
                                call(api, 'processTWMStreamMessages')
                                stageMiddle = time.perf_counter_ns()
                                call(api, 'generateInternalStreamMessages')
                                stageEnd = time.perf_counter_ns()
                                # Simulated Minute Passage Includes The Existing Announcement Gate.
                                for state in data.values(): state['lastAnnounced_ns'] = 0
                                call(api, 'processTWMStreamMessages')
                                if repeat >= 2:
                                    stages[label][0] += stageMiddle-stageBegin
                                    stages[label][1] += stageEnd-stageMiddle
                                    stages[label][2] += time.perf_counter_ns()-stageEnd
                        elapsed = time.perf_counter_ns()-begin
                    if label == 'current' and mode == 'full':
                        for _, _, _, messages in batches:
                            early = [row['functionParams'] for row in messages if row['functionParams'].get('paperEarlyClose')]
                            self.assertEqual(len(early), 50)
                            self.assertTrue(all(row['aggTrade'][8] for row in early))
                            for row in early:
                                sampled = row['aggTrade'][0] % 300 == (sum(row['symbol'].encode('utf-8')) % 5)*60
                                self.assertEqual('apiSent_ns' in row, sampled)
                    if repeat >= 2: timings[mode][label].append(elapsed/1e6/len(batches))
                    signatures[label] = [(state['aggTrades']['lastStream'], state['aggTrades']['lastInterval'],
                                          state['metrics']['lastInterval']) for state in data.values()]
                self.assertEqual(signatures['original'], signatures['current'])
        print('Full stage totals_ms WS / minute generator / announcements: '+str({label: [round(x/1e6, 3) for x in times] for label, times in stages.items()}), flush=True)
        for mode, values in timings.items():
            before, after = values['original'], values['current']
            regression = (statistics.median(after)/statistics.median(before)-1)*100
            meanRegression = (statistics.mean(after)/statistics.mean(before)-1)*100
            print(f'HEAD9ca2597/current {mode} 50symbols count={len(before)} '
                  f'original mean_ms={statistics.mean(before):.4f} median_ms={statistics.median(before):.4f} '
                  f'current mean_ms={statistics.mean(after):.4f} median_ms={statistics.median(after):.4f} median_regression_pct={regression:.2f} mean_regression_pct={meanRegression:.2f}', flush=True)
            self.assertLess(meanRegression, 10., f'{mode} mean regression exceeds approved limit')
            self.assertLess(regression, 10., f'{mode} median regression exceeds approved limit')
