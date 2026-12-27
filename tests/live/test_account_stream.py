"""Offline account stream controls and unchanged existing REST-path comparison.

Run only via tests/run_tests.py test_account_stream. No network or live account
is needed; constructor/startup are never invoked on the production manager.
"""
import ast
from copy import deepcopy
from contextlib import ExitStack
import json
from pathlib import Path
import pickle
import statistics
import subprocess
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch

import requests

from live.core.exchange.account_shadow_stream import AccountShadowStream
from live.core.exchange.measurement_fills import MeasurementFills
from live.core.exchange.wallet_reflection import WalletReflection


ROOT = Path(__file__).resolve().parents[2]
SOURCE = 'src/live/core/exchange/binance_api.py'
PREFIX = '_BinanceAPIManager'
SNAPSHOT = {'assets': [{'asset': 'USDT', 'walletBalance': '100',
                        'crossWalletBalance': '100'}], 'positions': []}


class WalletReflectionTests(unittest.TestCase):
    @staticmethod
    def event(value='101', stamp=20):
        return dict(e='ACCOUNT_UPDATE', T=stamp, a={'B': [{'a': 'USDT', 'wb': value}]})

    @staticmethod
    def rest(observer, value, start, end):
        observer.rest([{'asset': 'USDT', 'walletBalance': value}], start, end)

    def test_following_mismatch_recovery_and_inflight_rest_not_confirmation(self):
        observer = WalletReflection()
        self.rest(observer, '100', 1, 2)
        observer.event(self.event(), 30, True)
        self.rest(observer, '101', 29, 31)
        self.assertEqual(observer.checkpoint()['counts']['matched'], 0)
        self.rest(observer, '100', 32, 33)
        self.assertEqual(observer.checkpoint()['status'], 'following_rest_mismatch')
        self.rest(observer, '101', 34, 40)
        report = observer.checkpoint()
        self.assertEqual(report['status'], 'matched_after_mismatch')
        self.assertEqual(report['eventReceiptToMatchingREST_ms'], 10)
        self.assertEqual(report['counts']['recovered'], 1)

    def test_duplicate_superseded_reverse_gap_and_rest_first_are_distinct(self):
        observer = WalletReflection()
        self.rest(observer, '100', 1, 2)
        observer.event(self.event(), 30, True)
        observer.event(self.event(), 31, True)
        observer.event(self.event('102', 21), 32, True)
        observer.event(self.event('99', 19), 33, True)
        report = observer.checkpoint()
        self.assertEqual(report['counts']['duplicates'], 1)
        self.assertEqual(report['counts']['superseded'], 1)
        self.assertEqual(report['counts']['outOfOrder'], 1)
        observer.gap()
        self.rest(observer, '102', 40, 41)
        self.assertEqual(observer.checkpoint()['status'], 'unverified_gap')
        observer.event(self.event('102', 22), 42, True)
        self.assertEqual(observer.checkpoint()['status'], 'unverified_unchanged_or_rest_preceded_event')
        observer.event(self.event('102', 23), 43, True)
        self.assertEqual(observer.checkpoint()['counts']['unchanged'], 1)

    def test_emit_is_separate_anonymous_and_only_on_change(self):
        now = [0]
        log = Mock()
        stream = AccountShadowStream('PRIVATE_KEY', clock=lambda: now[0],
                                     wallClock=lambda: .030, logger=log)
        stream._connected = True
        stream.submitSnapshot({'assets': [{'asset': 'USDT', 'walletBalance': '100'}]}, 1, 2)
        socket = Mock()
        socket.recv.return_value = json.dumps(self.event())
        stream._receive(socket)
        stream._emit()
        messages = [call.args[0] for call in log.call_args_list if call.args[0].startswith('WalletReflection ')]
        self.assertEqual(len(messages), 1)
        encoded = messages[0]
        for sensitive in ('PRIVATE', 'walletBalance', 'wb', 'USDT', 'accountID', '101'):
            self.assertNotIn(sensitive, encoded)
        log.reset_mock()
        stream._emit()
        self.assertFalse(any(call.args[0].startswith('WalletReflection ') for call in log.call_args_list))


class MeasurementFillTests(unittest.TestCase):
    @staticmethod
    def fill(trade=1, **fields):
        order = dict(c='PRIVATE_ORDER', s='XRPUSDT', x='TRADE', t=trade,
                     X='PARTIALLY_FILLED', m=True, n='0.001', N='USDT',
                     rp='0.02', l='2', z='2')
        order.update(fields)
        return dict(e='ORDER_TRADE_UPDATE', E=1000, o=order)

    def registered(self, **kwargs):
        observer = MeasurementFills(**kwargs)
        self.assertTrue(observer.register('PRIVATE_ORDER', strategyID='two_symbol_measurement',
                                          symbol='XRPUSDT', sent_ms=900))
        return observer

    def test_account_isolation_attribution_dedup_and_anonymous_checkpoint(self):
        observer = self.registered()
        other = MeasurementFills()
        event = self.fill()
        for target in (observer, other):
            target.observe(event, 1010)
            target.observe(event, 1011)
        observer.observe(self.fill(2, X='FILLED', m=False, n='0.002', N='BNB',
                                   rp='-0.01', l='1', z='3'), 1020)
        observer.response('PRIVATE_ORDER', 950)
        report = observer.checkpoint()
        row = report['orders'][0]
        self.assertEqual(row['observedFills'], 2)
        self.assertEqual(row['duplicates'], 1)
        self.assertEqual(row['observedCommissionByAsset'], {'USDT': '0.001', 'BNB': '0.002'})
        self.assertEqual(row['observedRealizedPNLUSDT'], '0.01')
        self.assertEqual((row['makerFills'], row['takerFills']), (1, 1))
        self.assertEqual((row['partialFillEvents'], row['fullFillEvents']), (1, 1))
        self.assertEqual(row['responseRoundTrip_ms'], 50)
        self.assertEqual(other.checkpoint()['orders'], [])
        self.assertNotIn('PRIVATE_ORDER', json.dumps(report))
        self.assertNotIn('tradeId', json.dumps(report))

    def test_missing_values_gaps_and_timeouts_are_unknown(self):
        observer = self.registered()
        observer.observe(self.fill(n=None, N=None, rp=None, m=None, z='5'), 990)
        observer.response('PRIVATE_ORDER', 1200, observed=False)
        observer.gap()
        row = observer.checkpoint()['orders'][0]
        self.assertFalse(row['commissionComplete'])
        self.assertFalse(row['realizedPNLComplete'])
        self.assertFalse(row['streamCoverageComplete'])
        self.assertIsNone(row['observedRealizedPNLUSDT'])
        self.assertIsNone(row['responseRoundTrip_ms'])
        self.assertIsNone(row['meanEventWallDelay_ms'])
        self.assertEqual(row['missingCommissionFills'], 1)
        self.assertEqual(row['unknownLiquidityFills'], 1)

    def test_capacity_never_evicts_dedup_keys_or_accepts_unattributed_orders(self):
        observer = self.registered(capacity=1)
        self.assertFalse(observer.register('OTHER', strategyID='other', symbol='XRPUSDT'))
        self.assertFalse(observer.register('OTHER', strategyID='two_symbol_measurement', symbol='RKLBUSDT'))
        observer.observe(self.fill(), 1010)
        observer.observe(self.fill(2), 1020)
        observer.observe(self.fill(), 1030)
        row = observer.checkpoint()['orders'][0]
        self.assertEqual(row['observedFills'], 1)
        self.assertEqual(row['duplicates'], 1)
        self.assertFalse(row['streamCoverageComplete'])

    def test_stream_checkpoint_is_separate_from_identifier_bearing_diagnostics(self):
        stream = AccountShadowStream('PRIVATE_KEY')
        stream.registerMeasurementOrder('PRIVATE_ORDER', strategyID='two_symbol_measurement',
                                        symbol='XRPUSDT', sent_ms=900)
        socket = Mock()
        socket.recv.return_value = json.dumps(self.fill())
        stream._receive(socket)
        report = stream.measurementCheckpoint()
        self.assertEqual(report['orders'][0]['observedFills'], 1)
        self.assertNotIn('accountID', report)
        self.assertNotIn('PRIVATE', json.dumps(report))

    def test_emit_reports_only_changed_measurement_deltas_and_preserves_cli(self):
        now = [0]
        log = Mock()
        stream = AccountShadowStream('PRIVATE_KEY', clock=lambda: now[0],
                                     wallClock=lambda: 1.1, logger=log)
        stream.registerMeasurementOrder('PRIVATE_ORDER', strategyID='two_symbol_measurement',
                                        symbol='XRPUSDT', sent_ms=900, action='ENTRY')
        socket = Mock()
        socket.recv.return_value = json.dumps(self.fill())
        stream._receive(socket)
        now[0] = 30
        stream._emit()
        messages = [call.args[0] for call in log.call_args_list]
        self.assertTrue(any(message.startswith('AccountShadow ') for message in messages))
        measured = [json.loads(message.split(' ', 1)[1]) for message in messages
                    if message.startswith('TwoSymbolMeasurement ')]
        self.assertEqual(measured[0]['orders'][0]['observedFills'], 1)
        self.assertEqual(measured[0]['orders'][0]['action'], 'ENTRY')
        self.assertFalse(measured[0]['orders'][0]['commissionComplete'])
        log.reset_mock()
        now[0] = 60
        stream._emit()
        self.assertFalse(any(call.args[0].startswith('TwoSymbolMeasurement ')
                             for call in log.call_args_list))
        stream._receive(socket)
        now[0] = 90
        stream._emit()
        measured = [json.loads(call.args[0].split(' ', 1)[1]) for call in log.call_args_list
                    if call.args[0].startswith('TwoSymbolMeasurement ')]
        self.assertEqual(measured[0]['orders'][0]['observedFills'], 0)
        self.assertEqual(measured[0]['orders'][0]['duplicates'], 1)
        self.assertEqual(measured[0]['orders'][0]['commissionDeltaByAsset'], {})
        self.assertNotIn('PRIVATE', json.dumps(measured))

    def test_observer_failure_does_not_suppress_original_event_queue(self):
        stream = AccountShadowStream('PRIVATE_KEY')
        socket = Mock()
        socket.recv.return_value = json.dumps(self.fill())
        with patch.object(stream._measurementFills, 'observe', side_effect=ValueError('PRIVATE')):
            stream._receive(socket)
        self.assertEqual(stream.diagnostics()['total']['orderEvents'], 1)
        self.assertEqual(len(stream._queue), 1)


def manager_class(revision='current'):
    if revision == 'current':
        source = (ROOT / SOURCE).read_text(encoding='utf-8')
    else:
        source = subprocess.run(['git', '--no-replace-objects', 'show', revision + ':' + SOURCE],
                                cwd=ROOT, check=True, capture_output=True, text=True,
                                encoding='utf-8').stdout
    tree = ast.parse(source)
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                      and node.name == 'BinanceAPIManager')
    # Production methods compiled unchanged; their constructor has network and
    # IPC ownership and deliberately is not part of these offline fixtures.
    names = {'__readActivatedAccountsData', 'enableAccountShadow',
             'getAccountShadowDiagnostics', '__processAccountShadowStreams',
             '__far_generateAccountInstance', '__far_removeAccountInstance',
             '__accountShadowLog', '__activationError', '__closeAccountClient',
             '__far_getAccountStreamDiagnostics', '__callREST', '__marketRESTBlocked',
             '__applyRESTError', '__applyMetricRetryAfter'}
    definition.body = [node for node in definition.body
                       if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {'time': time, '_BINANCE_RATELIMITTYPE_REQUESTWEIGHT': 'REQUEST_WEIGHT',
                 '_BINANCE_ACCOUNTDATAREADTOLERATEDCONSECUTIVEFAILS': 3,
                 'binance': types.SimpleNamespace(Client=Mock()), 'requests': requests}
    from test_live_order_reconciliation import exchange_support
    helpers = exchange_support(tree, namespace)
    exec(compile(ast.Module(body=helpers+[definition], type_ignores=[]), SOURCE, 'exec'), namespace)
    return namespace['BinanceAPIManager']


def manager_fixture(cls):
    manager = cls.__new__(cls)
    client = types.SimpleNamespace(API_KEY='OFFLINEKEY', futures_account=Mock(return_value=deepcopy(SNAPSHOT)))
    values = {'binance_activatedAccounts_LocalIDs': {'offline'},
              'binance_activatedAccounts_readInterval_ns': 0,
              'binance_activatedAccounts_lastDataRead_ns': 0,
              'binance_activatedAccounts_dataReadRequest': False,
              'binance_client_users': {'offline': {'accountInstance': client,
                                                 'nConsecutiveDataReadFails': 0}},
              'accountShadowStreams': {}, 'checkAPIRateLimit': Mock(return_value=True)}
    values.update(connection_serverAvailable=True, binance_createdOrders={},
                  binance_activatedAccounts_maxActivation=10,
                  computeActivatedAccountsDataReadInterval=Mock(), logger=Mock())
    for key, value in values.items():
        setattr(manager, PREFIX + '__' + key, value)
    manager.ipcA = types.SimpleNamespace(sendFAR=Mock())
    return manager, client


def baseline_stream_class():
    """Load original observer and comparison engine without changing either."""
    modules = {}
    for name, path in (('engine', 'src/live/core/trading/accounts/account_shadow.py'),
                       ('stream', 'src/live/core/exchange/account_shadow_stream.py')):
        source = subprocess.run(['git', '--no-replace-objects', 'show', 'd6a40d2:' + path],
                                cwd=ROOT, check=True, capture_output=True, text=True,
                                encoding='utf-8').stdout
        namespace = {'__name__': 'offline_baseline_' + name}
        exec(compile(source, 'd6a40d2:' + path, 'exec'), namespace)
        modules[name] = namespace
    modules['stream']['AccountShadow'] = modules['engine']['AccountShadow']
    return modules['stream']['AccountShadowStream']


class AccountStreamTests(unittest.TestCase):
    def setUp(self):
        # Neither lifecycle tests nor timing measurements may reach an endpoint.
        self.offline = ExitStack()
        self.addCleanup(self.offline.close)
        for target in ('socket.socket', 'socket.create_connection',
                       'requests.sessions.Session.request'):
            self.offline.enter_context(patch(target, side_effect=AssertionError('network forbidden')))

    def observer(self, **kwargs):
        shadow = kwargs.pop('shadow', Mock())
        shadow.compare.return_value = {'mismatches': 0}
        return AccountShadowStream('OFFLINEKEY', shadow=shadow, **kwargs), shadow

    def test_default_and_unknown_account_never_start(self):
        manager, client = manager_fixture(manager_class())
        with patch.object(AccountShadowStream, 'start') as start:
            self.assertTrue(manager.enableAccountShadow('offline'))
            self.assertFalse(manager.enableAccountShadow('unknown', enabled=True))
            self.assertEqual(manager.getAccountShadowDiagnostics('offline')['status'], 'disabled')
            start.assert_not_called()
        client.futures_account.assert_not_called()

    def test_explicit_opt_in_existing_account_and_stop(self):
        manager, client = manager_fixture(manager_class())
        with patch.object(AccountShadowStream, 'start') as start:
            self.assertTrue(manager.enableAccountShadow('offline', enabled=True))
            self.assertTrue(manager.enableAccountShadow('offline', enabled=True))
            start.assert_called_once()
        stream = getattr(manager, PREFIX + '__accountShadowStreams')['offline']
        with patch.object(stream, 'stop', wraps=stream.stop) as stop:
            manager.enableAccountShadow('offline', enabled=False)
            stop.assert_called_once()
        self.assertEqual(manager.getAccountShadowDiagnostics('offline')['status'], 'stopped')

    def activation(self, manager, client=None):
        client = client or Mock(API_KEY='OFFLINEKEY')
        client.get_account.return_value = {'uid': 'OFFLINE_UID'}
        client.get_account_api_permissions.return_value = {'enableFutures': True}
        namespace = getattr(manager, PREFIX + '__far_generateAccountInstance').__globals__
        namespace['binance'].Client = Mock(return_value=client)
        return namespace['binance'].Client, client

    def activate(self, manager):
        return getattr(manager, PREFIX + '__far_generateAccountInstance')(
            'TRADEMANAGER', 'OFFLINE_REQUEST', 'offline', 'OFFLINE_UID',
            'OFFLINEKEY', 'OFFLINESECRET')

    def test_successful_activation_starts_observer_once_and_removal_stops(self):
        manager, _ = manager_fixture(manager_class())
        _, client = self.activation(manager)
        with patch.object(AccountShadowStream, 'start') as start:
            self.assertEqual(self.activate(manager), {'result': True, 'failType': None})
            start.assert_called_once()
            self.assertTrue(manager.enableAccountShadow('offline', enabled=True))
            start.assert_called_once()
        stream = getattr(manager, PREFIX + '__accountShadowStreams')['offline']
        with patch.object(stream, 'stop') as stop:
            result = getattr(manager, PREFIX + '__far_removeAccountInstance')(
                'TRADEMANAGER', localID='offline')
            self.assertTrue(result['result'])
            stop.assert_called_once()
        client.futures_create_order.assert_not_called()
        client.futures_cancel_order.assert_not_called()
        client.futures_account.assert_not_called()

    def test_observer_start_failure_keeps_authenticated_account_and_rest(self):
        manager, _ = manager_fixture(manager_class())
        _, client = self.activation(manager)
        client.futures_account.return_value = deepcopy(SNAPSHOT)
        with patch.object(AccountShadowStream, 'start', side_effect=RuntimeError('OFFLINEKEY OFFLINESECRET')):
            result = self.activate(manager)
        self.assertTrue(result['result'])
        self.assertIn('offline', getattr(manager, PREFIX + '__binance_activatedAccounts_LocalIDs'))
        getattr(manager, PREFIX + '__readActivatedAccountsData')()
        self.assertEqual(manager.ipcA.sendFAR.call_count, 1)
        self.assertNotIn('OFFLINEKEY', json.dumps(manager.getAccountShadowDiagnostics('offline')))
        self.assertNotIn('OFFLINESECRET', json.dumps(manager.getAccountShadowDiagnostics('offline')))
        client.futures_create_order.assert_not_called()

    def test_activation_errors_identify_stage_without_exception_or_credentials(self):
        stages = ('CLIENT_SETUP', 'GET_ACCOUNT', 'GET_API_PERMISSIONS')
        for stage in stages:
            with self.subTest(stage=stage):
                manager, _ = manager_fixture(manager_class())
                factory, client = self.activation(manager)
                sensitive = RuntimeError('OFFLINEKEY OFFLINESECRET https://secret.invalid/body')
                if stage == 'CLIENT_SETUP':
                    factory.side_effect = sensitive
                elif stage == 'GET_ACCOUNT':
                    client.get_account.side_effect = sensitive
                else:
                    client.get_account_api_permissions.side_effect = sensitive
                with patch.object(AccountShadowStream, 'start') as start:
                    result = self.activate(manager)
                    start.assert_not_called()
                self.assertFalse(result['result'])
                self.assertEqual(result['failType'], 'ACTIVATIONERROR')
                self.assertEqual(result['errorStage'], stage)
                self.assertIsInstance(result['errorCode'], str)
                encoded = json.dumps(result)
                for token in ('OFFLINEKEY', 'OFFLINESECRET', 'secret.invalid'):
                    self.assertNotIn(token, encoded)
                self.assertEqual(result.get('errorMessage', result['errorCode']), result['errorCode'])
                client.futures_create_order.assert_not_called()

    def test_failed_rest_never_publishes_snapshot_or_changes_order_state(self):
        manager, client = manager_fixture(manager_class())
        stream = Mock()
        getattr(manager, PREFIX + '__accountShadowStreams')['offline'] = stream
        orders = {'ATMTHETA_OFFLINE': {'localID': 'offline', 'status': 'NEW'}}
        setattr(manager, PREFIX + '__binance_createdOrders', orders)
        client.futures_account.side_effect = RuntimeError('OFFLINEKEY OFFLINESECRET')
        getattr(manager, PREFIX + '__readActivatedAccountsData')()
        manager.ipcA.sendFAR.assert_not_called()
        stream.submitSnapshot.assert_not_called()
        stream.recordRESTFailure.assert_called_once()
        self.assertEqual(orders, {'ATMTHETA_OFFLINE': {'localID': 'offline', 'status': 'NEW'}})

    def test_failed_reauthentication_preserves_existing_observer_and_client(self):
        manager, existing_client = manager_fixture(manager_class())
        existing_stream = Mock()
        getattr(manager, PREFIX + '__accountShadowStreams')['offline'] = existing_stream
        _, rejected_client = self.activation(manager)
        rejected_client.get_account.side_effect = RuntimeError('OFFLINESECRET')
        result = self.activate(manager)
        self.assertFalse(result['result'])
        self.assertIs(getattr(manager, PREFIX + '__accountShadowStreams')['offline'], existing_stream)
        self.assertIs(getattr(manager, PREFIX + '__binance_client_users')['offline']['accountInstance'],
                      existing_client)
        existing_stream.stop.assert_not_called()
        rejected_client.close_connection.assert_called_once()

    def test_observer_stop_error_cannot_block_account_removal(self):
        manager, _ = manager_fixture(manager_class())
        stream = Mock()
        stream.stop.side_effect = RuntimeError('OFFLINESECRET')
        stream.diagnostics.return_value = {'status': 'stopping', 'accountID': 'account-1'}
        getattr(manager, PREFIX + '__accountShadowStreams')['offline'] = stream
        result = getattr(manager, PREFIX + '__far_removeAccountInstance')('TRADEMANAGER', localID='offline')
        self.assertTrue(result['result'])
        self.assertNotIn('offline', getattr(manager, PREFIX + '__binance_client_users'))
        self.assertNotIn('offline', getattr(manager, PREFIX + '__accountShadowStreams'))
        self.assertNotIn('OFFLINESECRET', json.dumps(manager.getAccountShadowDiagnostics('offline')))

    def test_diagnostics_ipc_accepts_dispatcher_request_id_and_redacts_account_identity(self):
        manager, _ = manager_fixture(manager_class())
        with patch.object(AccountShadowStream, 'start') as start:
            manager.enableAccountShadow('offline', enabled=True)
            start.assert_called_once()
        handler = getattr(manager, PREFIX + '__far_getAccountStreamDiagnostics')
        result = handler('MAIN', 'REQ1', localID='offline')
        self.assertTrue(result['result'])
        self.assertEqual(result['diagnostics']['accountID'], 'account-1')
        self.assertNotIn('OFFLINEKEY', json.dumps(result))
        self.assertNotIn('offline', json.dumps(result))
        unspecified = handler('MAIN', 'REQ2')
        self.assertEqual(unspecified, {'result': False})
        self.assertFalse(handler('TRADEMANAGER', 'REQ3', localID='offline')['result'])
        self.assertFalse(handler('MAIN', 'REQ4', localID=[])['result'])

    def test_snapshot_is_copied_and_scoped(self):
        first, shadow = self.observer(wallClock=lambda: 1)
        second, other = self.observer(wallClock=lambda: 1)
        first._connected = True
        first._gap('connected')
        snapshot = deepcopy(SNAPSHOT)
        first.submitSnapshot(snapshot, 1001, 1002)
        snapshot['assets'][0]['walletBalance'] = '0'
        first._drain()
        self.assertEqual(shadow.compare.call_args.args[0][0]['walletBalance'], '100')
        other.compare.assert_not_called()
        self.assertEqual(first.diagnostics()['comparison'], {'mismatches': 0})
        self.assertEqual(second.diagnostics()['status'], 'disabled')

    def test_disabled_observer_restart_uses_fresh_listener_and_engine(self):
        manager, _ = manager_fixture(manager_class())
        with patch.object(AccountShadowStream, 'start') as start:
            self.assertTrue(manager.enableAccountShadow('offline', enabled=True))
            first = getattr(manager, PREFIX + '__accountShadowStreams')['offline']
            first._connected = True
            first._gap('connected')
            first.submitSnapshot(SNAPSHOT, int(time.time() * 1000) + 1,
                                 int(time.time() * 1000) + 2)
            first._drain()
            self.assertFalse(first.diagnostics()['awaitingFreshBaseline'])
            self.assertEqual(first.diagnostics()['total']['comparisons'], 1)
            manager.enableAccountShadow('offline', enabled=False)
            self.assertEqual(first.diagnostics()['status'], 'stopped')
            self.assertTrue(manager.enableAccountShadow('offline', enabled=True))
            second = getattr(manager, PREFIX + '__accountShadowStreams')['offline']
            self.assertEqual(start.call_count, 2)
        self.assertIsNot(first, second)
        self.assertIsNot(first._shadow, second._shadow)
        self.assertNotIn('comparison', second.diagnostics())
        self.assertEqual(len(second._queue), 0)

    def test_real_engine_listener_summary_never_includes_values_or_symbols(self):
        stream = AccountShadowStream('OFFLINEKEY', wallClock=lambda: 1)
        stream._connected = True
        stream._gap('connected')
        stream.submitSnapshot(SNAPSHOT, 1001, 1002)
        stream._drain()
        event = {'e': 'ACCOUNT_UPDATE', 'E': 1003, 'T': 1003,
                 'a': {'B': [{'a': 'PRIVATE_ASSET', 'wb': '987654321', 'cw': '987654321'}],
                       'P': [{'s': 'PRIVATE_POSITION', 'pa': '456789', 'ep': '100',
                              'iw': '0', 'ps': 'BOTH', 'mt': 'cross'}]}}
        stream._receive(types.SimpleNamespace(recv=lambda **kwargs: json.dumps(event)))
        stream._drain()
        stream.submitSnapshot(SNAPSHOT, 1004, 1005)
        stream._drain()
        report = stream.diagnostics()
        self.assertEqual(report['status'], 'observing')
        encoded = json.dumps(report)
        for token in ('OFFLINEKEY', 'PRIVATE_ASSET', 'PRIVATE_POSITION', '987654321', '456789'):
            self.assertNotIn(token, encoded)

    def test_summary_interval_counters_and_failing_logger_are_isolated(self):
        now = [0]
        logger = Mock()
        stream = AccountShadowStream('OFFLINEKEY', clock=lambda: now[0],
            wallClock=lambda: 1, accountID='OFFLINEKEY', logger=logger)
        stream._connected = True
        stream._gap('connected')
        stream.submitSnapshot(SNAPSHOT, 1001, 1003)
        stream._drain()
        stream.recordRESTFailure(1004, 1007)
        before = stream.diagnostics()
        self.assertEqual(before['total']['restSuccesses'], 1)
        self.assertEqual(before['total']['restFailures'], 1)
        self.assertEqual(before['total']['comparisons'], 1)
        self.assertEqual(before['timings']['rest']['samples'], 2)
        now[0] = stream.SUMMARY_SECONDS
        stream._emit()
        logger.assert_called_once()
        self.assertNotIn('OFFLINEKEY', logger.call_args.args[0])
        after = stream.diagnostics()
        self.assertEqual(after['total']['comparisons'], 1)
        self.assertEqual(after['interval']['comparisons'], 0)
        logger.side_effect = RuntimeError('OFFLINEKEY')
        stream._emit(summary=True)
        self.assertEqual(stream.diagnostics()['total']['loggerErrors'], 1)
        self.assertFalse(stream.diagnostics()['awaitingFreshBaseline'])

    def test_event_to_first_later_rest_timing_ignores_inflight_failure_and_repeats(self):
        now, wall = [10.0], [1.0]
        stream = AccountShadowStream('OFFLINEKEY', clock=lambda: now[0], wallClock=lambda: wall[0])
        event = json.dumps({'e': 'ACCOUNT_UPDATE', 'E': 1000, 'T': 1000,
                            'a': {'B': [{'a': 'USDT', 'wb': '100', 'cw': '100'}], 'P': []}})
        stream._receive(types.SimpleNamespace(recv=lambda **kwargs: event))
        stream._drain()
        now[0] = 10.1
        stream.recordRESTFailure(1001, 1100)
        now[0] = 10.25
        stream.submitSnapshot(SNAPSHOT, 1000, 1250)
        self.assertEqual(stream.diagnostics()['timings']['eventToRest']['samples'], 0)
        now[0] = 10.5
        stream.submitSnapshot(SNAPSHOT, 1001, 1500)
        timing = stream.diagnostics()['timings']['eventToRest']
        self.assertEqual(timing['samples'], 1)
        self.assertEqual(timing['mean_ms'], 500)
        now[0] = 11.0
        stream.submitSnapshot(SNAPSHOT, 1002, 2000)
        self.assertEqual(stream.diagnostics()['timings']['eventToRest']['samples'], 1)
        wall[0] = 2.0
        stream._receive(types.SimpleNamespace(recv=lambda **kwargs: event))
        stream._drain()
        stream._gap('stream_interrupted')
        now[0] = 12.0
        stream.submitSnapshot(SNAPSHOT, 2001, 3000)
        self.assertEqual(stream.diagnostics()['timings']['eventToRest']['samples'], 1)

    def test_overflow_requires_fresh_snapshot_after_gap(self):
        stream, shadow = self.observer(queueSize=1, wallClock=lambda: 2)
        stream._connected = True
        stream._enqueue('event', {'e': 'ACCOUNT_UPDATE'})
        stream._enqueue('event', {'e': 'ACCOUNT_UPDATE'})
        stream.submitSnapshot(SNAPSHOT, 1999, 2001)
        stream._drain()
        shadow.compare.assert_not_called()
        shadow.onEvent.assert_not_called()
        shadow.invalidate.assert_called_with('queue_overflow')
        stream.submitSnapshot(SNAPSHOT, 2001, 2002)
        stream._drain()
        shadow.compare.assert_called_once()

    def test_disconnected_snapshots_cannot_reseed(self):
        stream, shadow = self.observer()
        stream.submitSnapshot(SNAPSHOT, 1, 2)
        stream._drain()
        shadow.compare.assert_not_called()

    def test_mode_change_invalidates_listener_until_a_new_rest_request(self):
        wall = [1.0]
        stream = AccountShadowStream('OFFLINEKEY', wallClock=lambda: wall[0])
        stream._connected = True
        stream._gap('connected')
        stream.submitSnapshot(SNAPSHOT, 1001, 1002)
        stream._drain()
        wall[0] = 2.0
        event = json.dumps({'e': 'ACCOUNT_CONFIG_UPDATE', 'E': 2000, 'T': 2000,
                            'ai': {'j': True}})
        stream._receive(types.SimpleNamespace(recv=lambda **kwargs: event))
        stream.submitSnapshot(SNAPSHOT, 1999, 2001)
        stream._drain()
        self.assertTrue(stream.diagnostics()['awaitingFreshBaseline'])
        self.assertEqual(stream.diagnostics()['reason'], 'event_state_invalidated')
        self.assertNotIn('comparison', stream.diagnostics())
        stream.submitSnapshot(SNAPSHOT, 2001, 2002)
        stream._drain()
        self.assertFalse(stream.diagnostics()['awaitingFreshBaseline'])
        self.assertEqual(stream.diagnostics()['total']['freshBaselines'], 2)

    def test_reconnect_discards_old_generation_and_inflight_rest(self):
        now = [2]
        stream, shadow = self.observer(wallClock=lambda: now[0])
        stream._connected = True
        stream._gap('connected')
        stream.submitSnapshot(SNAPSHOT, 2001, 2002)
        stream._enqueue('event', {'e': 'ACCOUNT_UPDATE'})
        now[0] = 3
        stream._gap('stream_interrupted')
        stream._connected = False
        stream._drain()
        shadow.compare.assert_not_called()
        shadow.onEvent.assert_not_called()
        now[0] = 4
        stream._connected = True
        stream._gap('connected')
        stream.submitSnapshot(SNAPSHOT, 3999, 4001)
        stream._drain()
        shadow.compare.assert_not_called()
        stream.submitSnapshot(SNAPSHOT, 4001, 4002)
        stream._drain()
        shadow.compare.assert_called_once()

    def test_gap_during_comparison_cannot_publish_old_generation(self):
        stream, shadow = self.observer(wallClock=lambda: 1)
        stream._connected = True
        stream._gap('connected')
        shadow.compare.side_effect = lambda *args, **kwargs: (
            stream._gap('queue_overflow'), {'mismatches': 0})[1]
        stream.submitSnapshot(SNAPSHOT, 1001, 1002)
        stream._drain()
        self.assertEqual(stream.diagnostics()['status'], 'resync')
        self.assertEqual(stream.diagnostics()['reason'], 'queue_overflow')
        shadow.invalidate.assert_called_with('queue_overflow')

    def test_reconnect_backoff_is_bounded_and_errors_are_redacted(self):
        stream, _ = self.observer(session=Mock())
        stream._requestKey = lambda: 'KEY123'
        attempts = []
        delays = []
        def connect(*args, **kwargs):
            attempts.append(None)
            if len(attempts) == 3:
                stream._stop.set()
            raise OSError('OFFLINEKEY KEY123')
        stream._connect = connect
        stream._stop.wait = lambda delay: delays.append(delay) or False
        stream._run()
        self.assertEqual(delays, [2, 4])
        self.assertNotIn('OFFLINEKEY', json.dumps(stream.diagnostics()))
        self.assertNotIn('KEY123', json.dumps(stream.diagnostics()))

    def test_native_events_expiry_malformed_and_no_secret_report(self):
        stream, shadow = self.observer()
        event = {'e': 'ACCOUNT_UPDATE', 'E': 1000, 'T': 999,
                 'a': {'B': [{'a': 'USDT', 'wb': '100', 'cw': '100'}], 'P': []}}
        stream._receive(types.SimpleNamespace(recv=lambda **kw: json.dumps(event)))
        stream._drain()
        self.assertEqual(shadow.onEvent.call_args.args, (event,))
        self.assertIsInstance(shadow.onEvent.call_args.kwargs['received_ms'], int)
        with self.assertRaises(RuntimeError):
            stream._receive(types.SimpleNamespace(recv=lambda **kw: '{"e":"listenKeyExpired"}'))
        stream._receive(types.SimpleNamespace(recv=lambda **kw: '[]'))
        self.assertEqual(stream.diagnostics()['reason'], 'malformed_event')
        self.assertNotIn('OFFLINEKEY', json.dumps(stream.diagnostics()))

    def test_budget_denial_has_no_network_and_requests_run_on_worker(self):
        session = Mock()
        session.request.return_value = types.SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda: {'listenKey': 'KEY123'})
        stream, _ = self.observer(session=session)
        result = []
        thread = threading.Thread(target=lambda: result.append(stream._requestKey()))
        thread.start()
        try:
            self.assertTrue(self.wait_for(lambda: stream._budgetPending))
            stream.grantBudget(lambda: False)
            session.request.assert_not_called()
            stream.grantBudget(lambda: True)
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result, ['KEY123'])
            call = session.request.call_args
            self.assertEqual(call.args, ('POST', stream.REST_URL))
            self.assertEqual(call.kwargs['timeout'], (3, 5))
            self.assertIs(call.kwargs['allow_redirects'], False)
        finally:
            stream.stop()
            thread.join(2)

    @staticmethod
    def wait_for(predicate):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if predicate():
                return True
            threading.Event().wait(0.001)
        return False

    def test_rate_limit_retry_after_is_not_logged(self):
        stream, _ = self.observer(session=Mock(), clock=lambda: 10)
        stream._session.request.return_value = types.SimpleNamespace(
            status_code=429, headers={'Retry-After': '200'})
        stream._budget = Mock()
        stream._budget.wait.return_value = True
        with self.assertRaisesRegex(RuntimeError, 'rate_limited'):
            stream._requestKey()
        self.assertEqual(stream._deferUntil, 210)
        self.assertTrue(stream.budgetDeferred())

    def test_manager_budget_gate_and_shared_cooldown(self):
        manager, _ = manager_fixture(manager_class())
        stream, _ = self.observer(clock=lambda: 10)
        stream._budgetPending = True
        streams = getattr(manager, PREFIX + '__accountShadowStreams')
        streams['offline'] = stream
        getattr(manager, PREFIX + '__processAccountShadowStreams')()
        limiter = getattr(manager, PREFIX + '__checkAPIRateLimit')
        limiter.assert_called_once_with(limitType='REQUEST_WEIGHT', weight=1,
                                        extraOnly=True, apply=True, printUpdated=False)
        self.assertTrue(stream._budget.is_set())
        stream._deferUntil = 20
        limiter.reset_mock()
        setattr(manager, PREFIX + '__accountShadowNextBudget_ns', 0)
        getattr(manager, PREFIX + '__processAccountShadowStreams')()
        limiter.assert_not_called()

    def test_key_requests_reject_redirects_without_following(self):
        for methodKey in (None, 'OLDKEY'):
            for status in (301, 302, 307, 308):
                with self.subTest(methodKey=methodKey, status=status):
                    stream, _ = self.observer(session=Mock())
                    stream._budget = Mock()
                    stream._budget.wait.return_value = True
                    stream._session.request.return_value = types.SimpleNamespace(
                        status_code=status, headers={'Location': 'https://untrusted.invalid/SECRET'})
                    with self.assertRaisesRegex(RuntimeError, '^key_redirect_rejected$'):
                        stream._requestKey(methodKey)
                    stream._session.request.assert_called_once()
                    call = stream._session.request.call_args
                    self.assertIs(call.kwargs['allow_redirects'], False)
                    self.assertEqual(call.args[0], 'POST' if methodKey is None else 'PUT')
                    self.assertNotIn('SECRET', json.dumps(stream.diagnostics()))

    def test_keepalive_accepts_unchanged_or_omitted_key(self):
        for data in ({}, {'listenKey': 'OLDKEY'}):
            with self.subTest(data=data):
                stream, _ = self.observer(session=Mock())
                stream._budget = Mock()
                stream._budget.wait.return_value = True
                stream._session.request.return_value = types.SimpleNamespace(
                    status_code=200, raise_for_status=lambda: None, json=lambda: data)
                self.assertEqual(stream._requestKey('OLDKEY'), 'OLDKEY')
                call = stream._session.request.call_args
                self.assertEqual(call.args[0], 'PUT')
                self.assertIs(call.kwargs['allow_redirects'], False)

    def test_keepalive_changed_key_forces_socket_reconnect(self):
        now = [0]
        stream, _ = self.observer(session=Mock(), clock=lambda: now[0])
        stream._budget = Mock()
        stream._budget.wait.return_value = True
        replies = [{'listenKey': 'OLDKEY'}, {'listenKey': 'NEWKEY'}, {'listenKey': 'NEWKEY'}]
        stream._session.request.side_effect = [types.SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda data=data: data)
            for data in replies]
        urls = []
        socket = Mock()
        def receive(**kwargs):
            now[0] += stream.KEEPALIVE_SECONDS
            raise TimeoutError()
        socket.recv.side_effect = receive
        class Connection:
            def __enter__(self):
                if len(urls) == 2:
                    stream._stop.set()
                return socket
            def __exit__(self, *args):
                return False
        def connect(url, **kwargs):
            urls.append(url)
            return Connection()
        stream._connect = connect
        stream._stop.wait = lambda delay: False
        stream._run()
        self.assertEqual(urls, [stream.WS_URL + 'OLDKEY', stream.WS_URL + 'NEWKEY'])
        self.assertEqual([call.args[0] for call in stream._session.request.call_args_list],
                         ['POST', 'PUT', 'POST'])
        self.assertFalse(stream._logger.isEnabledFor(50))
        self.assertNotIn('KEY', json.dumps(stream.diagnostics()))

    def test_keepalive_and_rotation_use_private_socket_only(self):
        now = [0]
        stream, _ = self.observer(clock=lambda: now[0], session=Mock())
        keys = []
        stream._requestKey = lambda key=None: keys.append(key) or 'KEY123'
        calls = []
        socket = Mock()
        def receive(**kwargs):
            now[0] += stream.KEEPALIVE_SECONDS
            raise TimeoutError()
        socket.recv.side_effect = receive
        class Connection:
            def __enter__(self):
                return socket
            def __exit__(self, *args):
                stream._stop.set()
        def connect(url, **kwargs):
            calls.append((url, kwargs))
            return Connection()
        stream._connect = connect
        stream._run()
        self.assertEqual(calls[0][0], stream.WS_URL + 'KEY123')
        self.assertEqual(calls[0][1]['max_queue'], 128)
        self.assertGreater(len(keys), 1)
        self.assertIsNone(keys[0])
        self.assertTrue(all(key == 'KEY123' for key in keys[1:]))
        self.assertGreaterEqual(now[0], stream.ROTATE_SECONDS)
        self.assertLess(stream.ROTATE_SECONDS, 24 * 3600)
        stream._session.request.assert_not_called()
        self.assertIsNone(stream._apiKey)

    def test_stop_unblocks_pending_key_without_request(self):
        stream, _ = self.observer(session=Mock())
        result = []
        thread = threading.Thread(target=lambda: result.append(stream._requestKey()))
        thread.start()
        try:
            self.assertTrue(self.wait_for(lambda: stream._budgetPending))
            stream.stop()
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result, [None])
            stream._session.request.assert_not_called()
        finally:
            stream.stop()
            thread.join(2)

    def test_read_hook_preserves_authoritative_ipc_and_failure(self):
        manager, client = manager_fixture(manager_class())
        stream = Mock()
        stream.submitSnapshot.side_effect = ValueError('OFFLINEKEY')
        getattr(manager, PREFIX + '__accountShadowStreams')['offline'] = stream
        getattr(manager, PREFIX + '__readActivatedAccountsData')()
        client.futures_account.assert_called_once_with()
        sent = manager.ipcA.sendFAR.call_args.kwargs['functionParams']
        self.assertIs(sent['accountData'], client.futures_account.return_value)
        stream._gap.assert_called_once_with('snapshot_rejected')
        self.assertIs(stream.submitSnapshot.call_args.kwargs['owned'], True)
        self.assertLessEqual(stream.submitSnapshot.call_args.args[1], stream.submitSnapshot.call_args.args[2])

    def test_existing_read_path_offline_timing_and_behavior(self):
        classes = {'baseline_d6a40d2': manager_class('d6a40d2'), 'current_disabled': manager_class()}
        original_observer = baseline_stream_class()
        results = {}
        # Same immutable synthetic response and unchanged production methods in
        # every mode. Handoff measures REST return -> fake IPC completion; total
        # includes all observer publication after sendFAR. Worker work is a
        # separate measurement and is never subtracted from the manager time.
        for workload, size in (('memory_lower_bound', 0), ('memory_lower_bound', 1000),
                               ('json_rest_pickle_ipc', 1000)):
                snapshot = deepcopy(SNAPSHOT)
                snapshot['positions'] = [dict(symbol='OFFLINE%04dUSDT' % index,
                    positionAmt='0', entryPrice='0', leverage='10', isolated=False,
                    isolatedWallet='0', positionSide='BOTH', unrealizedProfit='0',
                    positionInitialMargin='0', openOrderInitialMargin='0')
                    for index in range(size)]
                encoded_response = json.dumps(snapshot)
                result_key = '%s_positions_%d' % (workload, size)
                modes = ('baseline_d6a40d2', 'baseline_active', 'current_disabled',
                         'current_passive', 'current_active')
                fixtures = {name: manager_fixture(classes['baseline_d6a40d2' if name.startswith('baseline')
                                                         else 'current_disabled']) for name in modes}
                passive = AccountShadowStream('OFFLINEKEY', wallClock=lambda: 0)
                active = AccountShadowStream('OFFLINEKEY', wallClock=lambda: 0)
                active._connected = True
                active._gap('connected')
                baseline_active = original_observer('OFFLINEKEY', wallClock=lambda: 0)
                baseline_active._connected = True
                baseline_active._gap('connected')
                workers = {'baseline_active': baseline_active, 'current_active': active}
                for name, observer in (('baseline_active', baseline_active),
                                       ('current_passive', passive), ('current_active', active)):
                    getattr(fixtures[name][0], PREFIX + '__accountShadowStreams')['offline'] = observer
                counters = {}
                # Lightweight fake endpoint/IPC avoids Mock call-recording and
                # allocation noise; production read methods are unchanged.
                for name, (manager, client) in fixtures.items():
                    counters[name] = {'reads': 0, 'ipc': 0, 'same': True,
                                      'route': True, 'returned_ns': 0, 'handoff_ns': 0,
                                      'snapshot': None}
                    counter = counters[name]
                    def read(counter=counter):
                        counter['reads'] += 1
                        value = json.loads(encoded_response) if workload == 'json_rest_pickle_ipc' else snapshot
                        counter['snapshot'] = value
                        counter['returned_ns'] = time.perf_counter_ns()
                        return value
                    def send(counter=counter, **kwargs):
                        if workload == 'json_rest_pickle_ipc':
                            # Same local IPC message shape and pickle protocol;
                            # memory-only serialization, no process or queue I/O.
                            pickle.dumps(('BINANCEAPI', 2, (kwargs['functionID'],
                                kwargs['functionParams'], None)), protocol=pickle.HIGHEST_PROTOCOL)
                        handoff = time.perf_counter_ns()
                        counter['ipc'] += 1
                        counter['same'] &= kwargs['functionParams']['accountData'] is counter['snapshot']
                        counter['route'] &= (kwargs['targetProcess'] == 'TRADEMANAGER'
                                             and kwargs['functionID'] == 'onAccountDataReceival')
                        counter['handoff_ns'] = handoff - counter['returned_ns']
                    client.futures_account = read
                    manager.ipcA.sendFAR = send
                    setattr(manager, PREFIX + '__checkAPIRateLimit', lambda **kwargs: True)
                samples = {name: {'rest_to_tm_ipc_ns': [], 'total_method_ns': []}
                           for name in modes}
                worker_samples = {name: [] for name in workers}
                warmups, repeats = 20, 200
                for sweep in range(warmups + repeats):
                    order = modes if sweep % 2 == 0 else tuple(reversed(modes))
                    # Matching valid event input for both historical/current
                    # active engines, outside the measured REST method. No
                    # synthetic network delay or waiting is introduced.
                    event_ms = int(time.time() * 1000)
                    event_json = json.dumps({'e': 'ACCOUNT_UPDATE', 'E': event_ms, 'T': event_ms,
                        'a': {'B': [{'a': 'USDT', 'wb': '100', 'cw': '100'}], 'P': []}})
                    for name in order:
                        manager, client = fixtures[name]
                        if name in workers:
                            workers[name]._receive(types.SimpleNamespace(
                                recv=lambda **kwargs: event_json))
                        read = getattr(manager, PREFIX + '__readActivatedAccountsData')
                        started = time.perf_counter_ns()
                        read()
                        total = time.perf_counter_ns() - started
                        if sweep >= warmups:
                            samples[name]['rest_to_tm_ipc_ns'].append(counters[name]['handoff_ns'])
                            samples[name]['total_method_ns'].append(total)
                        if name in workers:
                            started = time.perf_counter_ns()
                            workers[name]._drain()
                            worker = time.perf_counter_ns() - started
                            if sweep >= warmups:
                                worker_samples[name].append(worker)
                for name, counter in counters.items():
                    self.assertEqual(counter['reads'], warmups + repeats)
                    self.assertEqual(counter['ipc'], warmups + repeats)
                    self.assertTrue(counter['same'])
                    self.assertTrue(counter['route'])
                self.assertLessEqual(len(passive._queue), 1)
                self.assertEqual(len(active._queue), 0)
                self.assertIsNone(active._snapshot)
                self.assertFalse(active.diagnostics()['awaitingFreshBaseline'])
                self.assertEqual(active.diagnostics()['total']['comparisons'], warmups + repeats)
                self.assertEqual(active.diagnostics()['status'], 'observing')
                self.assertIn('comparison', active.diagnostics())
                def summary(values):
                    ordered = sorted(values)
                    return {'n': len(values), 'mean': round(statistics.mean(values)),
                            'median': round(statistics.median(values)),
                            'p95': ordered[(95 * len(ordered) + 99) // 100 - 1]}
                results[result_key] = {name: {metric: summary(values) for metric, values in metrics.items()}
                                      for name, metrics in samples.items()}
                results[result_key]['worker_event_and_compare_ns'] = {
                    name: summary(values) for name, values in worker_samples.items()}
                # Paired differences use matching synthetic calls, not ratios
                # of unrelated runs. Timings are observations, never a gate.
                results[result_key]['active_minus_baseline_ns'] = {
                    metric: summary([active_ns - base_ns for active_ns, base_ns in
                        zip(samples['current_active'][metric], samples['baseline_d6a40d2'][metric])])
                    for metric in samples['current_active']}
                results[result_key]['active_minus_baseline_active_ns'] = {
                    metric: summary([active_ns - base_ns for active_ns, base_ns in
                        zip(samples['current_active'][metric], samples['baseline_active'][metric])])
                    for metric in samples['current_active']}
        for workload, measurements in results.items():
            print('ACCOUNT_STREAM_READ_TIMING ' + json.dumps(
                {'workload': workload, 'measurements': measurements}, sort_keys=True))


if __name__ == '__main__':
    unittest.main()
