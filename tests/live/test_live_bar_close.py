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
         earlyAggTradeClose=early)


def reconcile(data, closed=True):
    data['klines']['lastInterval'] = [T, T+59, 10., 10., 10., 10., 3, 1., 10., 1., 10., closed,
                                      production.FORMATTEDDATATYPE_STREAMED]
    data['klines']['lastExchangeClosed'] = data['klines']['lastInterval']
    data['klines']['lastExchangeClosedReceived'] = time.monotonic()-3


class ConfirmedNoTradeClosureTests(unittest.TestCase):
    def test_ordinary_analyzer_no_trade_subscription_keeps_database_unchanged(self):
        api, data, sent, _, _, connection = self.setup_stream()
        with patch.object(production.time, 'time', return_value=T-60):
            subscribe(api, 'ANALYZER1', False)
        self.kline(api, connection, T)
        self.announce(api, data)
        self.assertEqual({row['targetProcess'] for row in self.early(sent)}, {'ANALYZER0', 'ANALYZER1'})
        self.assertFalse(any(row['targetProcess'] == 'DATAMANAGER' and
                             row['functionParams'].get('confirmedNoTrade') for row in sent))
        self.assertIsNone(data['aggTrades']['lastInterval'])
        self.assertIsNone(data['aggTrades']['lastStream'])
        self.assertFalse(data['aggTrades']['aggTrades'])
        ordinary = next(sub for sub in data['subscriptions'] if sub['subscriber'] == 'ANALYZER1')
        self.assertNotIn('paperTiming', ordinary)
        self.assertTrue(ordinary['earlyAggTradeClose'])

    def setup_stream(self, early=True):
        api, data, sent, logs, requests = fixture()
        connection = {'connectionID': 1, 'status': production.TWMSTATUS_READY,
                      'connectionName_market': 'market', 'connectionName_public': 'public',
                      'buffer': deque(), 'terminationCheckList': set()}
        getattr(api, PREFIX+'binance_TWM_Connections')[1] = connection
        setattr(api, PREFIX+'connection_serverAvailable', True)
        setattr(api, PREFIX+'binance_TWM_Restart', None)
        data.update(connectionID_MAIN=1, connectionID_EXPIRED=None)
        getattr(api, PREFIX+'binance_TWM_StreamHandlers')[production._BINANCE_TWM_STREAMDATATYPE_KLINE] = getattr(api, PREFIX+'processTWMStreamMessages_Kline')
        with patch.object(production.time, 'time', return_value=T-60):
            subscribe(api, early=early)
            subscribe(api, 'DATAMANAGER', False)
        self.kline(api, connection, T-60, False, monotonic=1.)
        self.kline(api, connection, T-60, True, monotonic=2.)
        return api, data, sent, logs, requests, connection

    def test_ordinary_guarded_positive_then_zero_advances_without_next_real_trade(self):
        api, data, sent, _, _, connection = self.setup_stream(early=False)
        with patch.object(production.time, 'time', return_value=T-60):
            subscribe(api, 'ANALYZER1', False)
        call(api, 'processTWMStreamMessages_InterpretMessage', connection, {'data': trade(0, T+1)})
        original = list(data['aggTrades']['lastInterval'])
        self.kline(api, connection, T, n=3, v='1', q='10', V='1', Q='10')
        self.announce(api, data)
        early = [row for row in sent if row['functionParams'].get('paperEarlyClose')]
        self.assertEqual({row['targetProcess'] for row in early}, {'ANALYZER0', 'ANALYZER1'})
        self.assertTrue(all(row['functionParams']['aggTrade'][0] == T for row in early))
        self.assertEqual(data['aggTrades']['lastInterval'], original)
        self.kline(api, connection, T+60, monotonic=110.)
        self.announce(api, data, T+122, 112.)
        self.announce(api, data, T+123, 113.)
        self.assertEqual([row['functionParams']['aggTrade'][0] for row in self.early(sent)], [T+60, T+60])
        self.assertEqual(data['aggTrades']['lastInterval'], original)
        self.assertEqual(data['aggTrades']['lastStream'], 0)
        self.assertFalse(any(row['targetProcess'] == 'DATAMANAGER' and
                             row['functionParams'].get('paperEarlyClose') for row in sent))

    def kline(self, api, connection, opened, closed=True, monotonic=100., **values):
        content = {'t': opened*1000, 'T': (opened+60)*1000-1, 'i': '1m',
                   'o': '10', 'h': '10', 'l': '10', 'c': '10', 'n': 0,
                   'v': '0', 'q': '0', 'V': '0', 'Q': '0', 'x': closed}
        content.update(values)
        wall = opened+60 if closed else opened+1
        with patch.object(production.time, 'time', return_value=wall), patch.object(production.time, 'monotonic', return_value=monotonic):
            call(api, 'processTWMStreamMessages_InterpretMessage', connection,
                 {'data': {'e': production._BINANCE_TWM_STREAMDATATYPE_KLINE,
                           'ps': 'TESTUSDT', 'E': wall*1000, 'k': content}})

    def announce(self, api, data, wall=T+62, monotonic=102.):
        data['lastAnnounced_ns'] = 0
        with patch.object(production.time, 'time', return_value=wall), patch.object(production.time, 'monotonic', return_value=monotonic):
            call(api, 'generateInternalStreamMessages')
            call(api, 'processTWMStreamMessages')

    @staticmethod
    def early(sent):
        return [row for row in sent if row['functionParams'].get('confirmedNoTrade')]

    @patch.object(production, '_diagnosticsEnabled', return_value=True)
    @patch.object(production.diagnostics, 'evidence')
    def test_exact_dummy_consecutive_minutes_and_storage_isolation(self, evidence, enabled):
        api, data, sent, logs, _, connection = self.setup_stream()
        self.kline(api, connection, T)
        self.announce(api, data, T+61, 101.)
        self.assertFalse(self.early(sent))
        self.announce(api, data)
        rows = self.early(sent)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['targetProcess'], 'ANALYZER0')
        self.assertTrue(rows[0]['functionParams']['paperEarlyClose'])
        self.assertEqual(rows[0]['functionParams']['aggTrade'],
                         (T, T+59, None, None, None, None, None, None, True, production.FORMATTEDDATATYPE_DUMMY))
        self.assertIsNone(data['aggTrades']['lastInterval'])
        self.assertIsNone(data['aggTrades']['lastStream'])
        self.assertFalse(data['aggTrades']['aggTrades'])
        self.assertTrue(any(event.args[0] == 'market_no_trade_guard' and event.kwargs.get('openTime') == T
                            for event in evidence.call_args_list))
        self.kline(api, connection, T+60, monotonic=110.)
        self.announce(api, data, T+122, 112.)
        self.announce(api, data, T+123, 113.)
        self.assertEqual([row['functionParams']['aggTrade'][0] for row in self.early(sent)], [T, T+60])

    def test_raw_exact_zero_rejects_positive_underflow_and_invalid_fields(self):
        for field, value in [('n', 1), ('n', .1), ('n', False), ('v', '1e-1000'),
                             ('q', '0.00000000000000000001'), ('V', '1e-1000'),
                             ('Q', '1e-1000'), ('v', 'NaN'), ('q', False), ('i', '5m'),
                             ('T', (T+60)*1000), ('x', 1)]:
            with self.subTest(field=field, value=value):
                api, data, sent, _, _, connection = self.setup_stream()
                self.kline(api, connection, T, **{field: value})
                self.announce(api, data)
                self.assertFalse(self.early(sent))

    def test_recovery_connection_and_unprocessed_buffers_block(self):
        for condition in ('kline_fetch', 'trade_fetch', 'kline_buffer', 'trade_buffer',
                          'connection_buffer', 'restart', 'disconnected', 'expired', 'preparing'):
            with self.subTest(condition=condition):
                api, data, sent, _, _, connection = self.setup_stream()
                self.kline(api, connection, T)
                if condition == 'kline_fetch': data['klines']['waitingFetch'] = True
                if condition == 'trade_fetch': data['aggTrades']['waitingFetch'] = True
                if condition == 'kline_buffer': data['klines']['buffer'].append(())
                if condition == 'trade_buffer': data['aggTrades']['buffer'].append(())
                if condition == 'connection_buffer': connection['buffer'].extend([{'stream': 'test', 'data': {'e': 'ignored'}}]*1001)
                if condition == 'restart': setattr(api, PREFIX+'binance_TWM_Restart', 'OVERFLOW')
                if condition == 'disconnected': setattr(api, PREFIX+'connection_serverAvailable', False)
                if condition == 'expired': data['connectionID_EXPIRED'] = 2
                if condition == 'preparing': connection['status'] = production.TWMSTATUS_PREPARING
                self.announce(api, data)
                self.assertFalse(self.early(sent))

    def test_receive_grace_is_independent_from_wall_boundary(self):
        api, data, sent, _, _, connection = self.setup_stream()
        self.kline(api, connection, T)
        self.announce(api, data, T+100, 101.999)
        self.assertFalse(self.early(sent))
        self.announce(api, data, T+101, 102.)
        self.assertEqual(len(self.early(sent)), 1)

    def test_positive_open_kline_cannot_be_overwritten_by_zero_close(self):
        api, data, sent, _, _, connection = self.setup_stream()
        self.kline(api, connection, T, False, monotonic=90., n=1, v='1', q='10', V='1', Q='10')
        self.kline(api, connection, T)
        self.announce(api, data)
        self.assertFalse(self.early(sent))

    def test_startup_reconnect_and_new_subscriber_partial_minutes_are_excluded(self):
        api, data, sent, _, _, connection = self.setup_stream()
        self.kline(api, connection, T)
        with patch.object(production.time, 'time', return_value=T+61):
            subscribe(api, 'ANALYZER1')
        self.announce(api, data)
        self.assertEqual([row['targetProcess'] for row in self.early(sent)], ['ANALYZER0'])
        data['paperNoTrade']['warmup'] = True
        self.kline(api, connection, T+60)
        self.announce(api, data, T+122, 102.)
        self.assertEqual(len(self.early(sent)), 1)

    def test_duplicate_reversed_conflicting_and_real_trade_race_cannot_fake_close(self):
        for conflict in ('positive', 'real', 'duplicate'):
            with self.subTest(conflict=conflict):
                api, data, sent, _, _, connection = self.setup_stream()
                self.kline(api, connection, T)
                if conflict == 'positive': self.kline(api, connection, T, n=1)
                if conflict == 'real': connection['buffer'].append({'data': trade(0, T+1)})
                if conflict == 'duplicate': self.kline(api, connection, T, monotonic=101.)
                self.announce(api, data)
                self.assertEqual(len(self.early(sent)), int(conflict == 'duplicate'))

    def test_old_positive_unresolved_minute_cannot_be_skipped(self):
        api, data, sent, _, _, connection = self.setup_stream()
        # The New Zero Must Not Bypass The Earlier Exchange-Confirmed Positive.
        self.kline(api, connection, T, n=3, v='1', q='10', V='1', Q='10')
        self.kline(api, connection, T+60, monotonic=110.)
        self.announce(api, data, T+122, 112.)
        self.assertFalse(self.early(sent))
        self.assertEqual(data['subscriptions'][0]['paperNoTradeNextTS'], T)

    def test_handover_retains_main_proof_but_defers_publication(self):
        for change_main in (False, True):
            with self.subTest(change_main=change_main):
                api, data, sent, _, _, connection = self.setup_stream()
                connections = getattr(api, PREFIX+'binance_TWM_Connections')
                connections[2] = dict(connection, connectionID=2, buffer=deque(),
                                      terminationCheckList=set())
                data['connectionID_EXPIRED'] = 2
                if change_main:
                    connections[3] = dict(connection, connectionID=3, buffer=deque(),
                                          terminationCheckList=set())
                    connection = connections[3]
                    data['connectionID_MAIN'] = 3
                    # Start The New Generation During Its Partial Minute.
                    self.kline(api, connection, T, False, monotonic=90.)
                    self.kline(api, connection, T, monotonic=95.)
                    expected = T+60
                else:
                    expected = T
                self.kline(api, connection, expected, monotonic=100.)
                state = data['paperNoTrade']
                self.assertIn(expected, state['minutes'])
                self.announce(api, data, expected+62, 102.)
                self.assertFalse(self.early(sent))
                self.assertFalse(state['warmup'])
                data['connectionID_EXPIRED'] = None
                self.announce(api, data, expected+63, 103.)
                self.assertIs(data['paperNoTrade'], state)
                self.assertEqual([row['functionParams']['aggTrade'][0]
                                  for row in self.early(sent)], [expected])
                self.announce(api, data, expected+64, 104.)
                self.assertEqual(len(self.early(sent)), 1)
                self.assertIsNone(data['aggTrades']['lastInterval'])
                self.assertFalse(data['aggTrades']['aggTrades'])

    def test_handover_positive_and_recovery_guards_remain_blocking(self):
        for recovery in (False, True):
            with self.subTest(recovery=recovery):
                api, data, sent, _, _, connection = self.setup_stream()
                getattr(api, PREFIX+'binance_TWM_Connections')[2] = dict(
                    connection, connectionID=2, buffer=deque(), terminationCheckList=set())
                data['connectionID_EXPIRED'] = 2
                self.kline(api, connection, T, n=1, v='1', q='10', V='1', Q='10')
                self.kline(api, connection, T+60, monotonic=110.)
                if recovery:
                    data['aggTrades']['waitingFetch'] = True
                self.announce(api, data, T+122, 112.)
                data['connectionID_EXPIRED'] = None
                self.announce(api, data, T+123, 113.)
                self.assertFalse(self.early(sent))
                self.assertIn(T, data['paperNoTrade']['required'])
                self.assertEqual(data['paperNoTrade']['warmup'], recovery)

    def test_expired_zero_cannot_reset_main_and_positive_still_blocks(self):
        for positive in (False, True):
            with self.subTest(positive=positive):
                api, data, sent, _, _, connection = self.setup_stream()
                expired = dict(connection, connectionID=2, buffer=deque(), terminationCheckList=set())
                getattr(api, PREFIX+'binance_TWM_Connections')[2] = expired
                data['connectionID_EXPIRED'] = 2
                self.kline(api, connection, T)
                state = data['paperNoTrade']
                self.kline(api, expired, T, n=int(positive))
                self.assertIs(data['paperNoTrade'], state)
                self.assertFalse(state['warmup'])
                data['connectionID_EXPIRED'] = None
                self.announce(api, data)
                self.assertEqual(len(self.early(sent)), int(not positive))

    @patch.object(production, '_diagnosticsEnabled', return_value=True)
    @patch.object(production.diagnostics, 'evidence')
    def test_guard_diagnostics_are_bounded_and_logger_failure_preserves_protection(self, evidence, enabled):
        api, data, sent, logs, _, connection = self.setup_stream()
        self.kline(api, connection, T)
        getattr(api, PREFIX+'binance_TWM_Connections')[2] = {
            'connectionID': 2, 'status': production.TWMSTATUS_EXPIRED,
            'connectionName_market': 'expired_market', 'connectionName_public': 'expired_public',
            'buffer': deque(), 'symbols': {'TESTUSDT'}, 'terminationCheckList': set()}
        data['connectionID_EXPIRED'] = 2
        for _ in range(10):
            self.kline(api, connection, T+60)
            self.announce(api, data, T+122, 112.)
        guards = [event.kwargs for event in evidence.call_args_list if event.args[0] == 'market_no_trade_guard']
        self.assertTrue(any(row.get('stage') == 'unready' and 'connection_handover' in row.get('reason', '')
                            for row in guards))
        self.assertLessEqual(len(guards), 6)
        self.assertFalse(self.early(sent))
        self.assertFalse(data['paperNoTrade']['warmup'])
        self.assertTrue(all('connectionID' not in row and 'subscriber' not in row for row in guards))
        evidence.side_effect = RuntimeError('offline diagnostic failure')
        data['connectionID_EXPIRED'] = None
        self.kline(api, connection, T+120, False, monotonic=120.)
        self.kline(api, connection, T+120, monotonic=130.)
        self.announce(api, data, T+182, 132.)
        self.assertEqual([row['functionParams']['aggTrade'][0] for row in self.early(sent)], [T, T+60, T+120])
        self.kline(api, connection, T+180, monotonic=140.)
        self.announce(api, data, T+242, 142.)
        self.assertEqual([row['functionParams']['aggTrade'][0] for row in self.early(sent)], [T, T+60, T+120, T+180])

    def test_original_positive_recovery_and_early_close_resume_zero_sequence(self):
        api, data, sent, _, _, connection = self.setup_stream()
        self.kline(api, connection, T, n=3, v='1', q='10', V='1', Q='10')
        self.kline(api, connection, T+60, monotonic=110.)
        self.announce(api, data, T+122, 112.)
        self.assertFalse(self.early(sent))
        for content in (trade(0, T+1), trade(1, T+120)):
            call(api, 'processTWMStreamMessages_InterpretMessage', connection, {'data': content})
        self.kline(api, connection, T+120, monotonic=120., n=3, v='1', q='10', V='1', Q='10')
        self.announce(api, data, T+182, 122.)
        self.kline(api, connection, T+180, monotonic=130.)
        self.announce(api, data, T+242, 132.)
        self.assertEqual([row['functionParams']['aggTrade'][0] for row in self.early(sent)], [T+180])

    def test_first_zero_after_five_real_minutes_keeps_frontier_and_state_bounded(self):
        api, data, sent, _, _, connection = self.setup_stream()
        for index in range(5):
            opened = T+index*60
            call(api, 'processTWMStreamMessages_InterpretMessage', connection,
                 {'data': trade(index, opened+1)})
            self.kline(api, connection, opened, monotonic=100.+index*10,
                       n=3, v='1', q='10', V='1', Q='10')
            self.announce(api, data, opened+62, 102.+index*10)
        self.assertFalse(self.early(sent))
        self.assertEqual(data['subscriptions'][0]['paperNoTradeNextTS'], T+300)
        self.assertLessEqual(len(data['subscriptions'][0]['paperNoTradeResolved']), 1)
        self.assertFalse(data['paperNoTrade']['required'])
        self.kline(api, connection, T+300, monotonic=200.)
        self.announce(api, data, T+362, 202.)
        self.assertEqual([row['functionParams']['aggTrade'][0] for row in self.early(sent)], [T+300])

    def test_later_real_and_original_dummy_still_reach_all_subscribers(self):
        api, data, sent, _, _, connection = self.setup_stream()
        self.kline(api, connection, T)
        self.announce(api, data)
        for content in (trade(0, T+1), trade(1, T+120)):
            call(api, 'processTWMStreamMessages_InterpretMessage', connection, {'data': content})
        self.announce(api, data, T+182, 200.)
        for subscriber in ('ANALYZER0', 'DATAMANAGER'):
            originals = [row['functionParams']['aggTrade'] for row in sent
                         if row['targetProcess'] == subscriber and 'aggTrade' in row['functionParams']
                         and not row['functionParams'].get('paperEarlyClose')]
            self.assertTrue(any(row[0] == T and row[8] and row[9] == production.FORMATTEDDATATYPE_STREAMED for row in originals))
            self.assertTrue(any(row[0] == T+60 and row[9] == production.FORMATTEDDATATYPE_DUMMY for row in originals))
        self.assertEqual(data['aggTrades']['lastStream'], 1)


class MinuteClosureTests(unittest.TestCase):
    def tick(self, api, timestamp):
        with patch.object(production.time, 'time', return_value=timestamp):
            call(api, 'generateInternalStreamMessages')

    @patch.object(production, '_diagnosticsEnabled', return_value=True)
    def test_matching_kline_grace_diagnostics_and_storage_isolation(self, enabled):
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
        self.assertNotIn('paperTiming', data['subscriptions'][0])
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
                                self.assertEqual('apiSent_ns' in row, sampled and production._diagnosticsEnabled())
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
