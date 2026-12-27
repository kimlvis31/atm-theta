"""Offline real-order reconciliation; production class is compiled unchanged.

Run tests/run_tests.py test_live_order_reconciliation. Set ATM_LIVE_ORDER_PERF=1
for alternating original/current main-path and full-path comparisons. Set
ATM_LIVE_ORDER_PERF_BASELINE=60fcad7 for the preceding version (default 33ba47c). Git source
is read into memory; no services, settings, database or temporary files are used.
"""
import ast
from copy import deepcopy
from functools import lru_cache
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
import types
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]
SOURCE = 'src/live/core/exchange/binance_api.py'
BASELINE = '33ba47c'
PREVIOUS = '60fcad7'
LOCAL, SYMBOL, CLIENT = 'TEST_ACCOUNT', 'BTCUSDT', 'ATMTHETA_TEST'
PREFIX = '_BinanceAPIManager'


class APIError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(str(code))


class Client:
    def __init__(self, response):
        self.response = response
        self.create = None
        self.cancel = None
        self.query = None
        self.trades = []
        self.calls = []
        self.parameters = []

    def dispatch(self, name, value):
        self.calls.append(name)
        if isinstance(value, Exception): raise value
        return deepcopy(self.response if value is None else value)

    def request(self, name, value, kwargs):
        self.parameters.append((name, deepcopy(kwargs)))
        return self.dispatch(name, value)

    def futures_create_order(self, **kwargs): return self.request('create', self.create, kwargs)
    def futures_cancel_order(self, **kwargs): return self.request('cancel', self.cancel, kwargs)
    def futures_get_order(self, **kwargs): return self.request('query', self.query, kwargs)
    def futures_account_trades(self, **kwargs): return self.request('trades', self.trades, kwargs)


class IPC:
    def __init__(self): self.results = []
    def sendFARR(self, **kwargs): self.results.append(kwargs)


def exchange_support(tree, namespace):
    """Load unchanged production REST support for AST-only offline fixtures."""
    from collections.abc import Mapping
    from datetime import timezone
    from email.utils import parsedate_to_datetime
    from threading import RLock
    import requests
    from common import diagnostics
    namespace.update(Mapping=Mapping, timezone=timezone,
                     parsedate_to_datetime=parsedate_to_datetime, RLock=RLock,
                     requests=requests, diagnostics=diagnostics)
    namespace.setdefault('math', math)
    helpers = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in (
                '_diagnostic', '_diagnosticsEnabled', '_incident', '_sampledStreamParams', '_RESTCooldownError'):
            helpers.append(node)
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in (
                '_METRIC_VALUE_LIMIT', '_REST_COOLDOWN_LOCK') for target in node.targets):
            helpers.append(node)
    return helpers


def load_class(source):
    tree = ast.parse(source)
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                      and node.name == 'BinanceAPIManager')
    namespace = {'time': time, 'math': math, 'lru_cache': lru_cache,
                 'binance': types.SimpleNamespace(exceptions=types.SimpleNamespace(BinanceAPIException=APIError))}
    helpers = exchange_support(tree, namespace)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith('_BINANCE_'):
                    try: namespace[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError): pass
    exec(compile(ast.Module(body=helpers+[definition], type_ignores=[]), '<unchanged BinanceAPIManager>', 'exec'), namespace)
    return namespace['BinanceAPIManager']


def response(status='FILLED', executed=2, price='100'):
    return {'clientOrderId': CLIENT, 'symbol': SYMBOL, 'orderId': 42,
            'status': status, 'type': 'LIMIT', 'side': 'BUY', 'origQty': '2',
            'executedQty': str(executed), 'avgPrice': price}


def fixture(cls, result=None, tracked=True, *, legacy_keys=False):
    manager = cls.__new__(cls)
    client = Client(result or response())
    tracker = {'IPCRID': 'CREATE_ID', 'localID': LOCAL, 'positionSymbol': SYMBOL,
               'lastCheckTime': 0, 'lastExecutedQuantity': 0.0,
               'nCheckFails': 0, 'unconfirmed': False}
    manager.ipcA = IPC()
    manager._offline_legacy_keys = legacy_keys
    for name, value in {'__connection_serverAvailable': True,
                        '__binance_client_users': {LOCAL: {'accountInstance': client}},
                        '__binance_activatedAccounts_LocalIDs': {LOCAL},
                        '__binance_createdOrders': {CLIENT if legacy_keys else (LOCAL, CLIENT): tracker} if tracked else {},
                        '__checkAPIRateLimit': lambda **kwargs: True,
                        '__logger': lambda **kwargs: None}.items():
        setattr(manager, PREFIX+name, value)
    return manager, client, tracker


def cancel(manager):
    getattr(manager, PREFIX+'__far_cancelOrder')('TRADEMANAGER', 'CANCEL_ID', LOCAL, SYMBOL, CLIENT)


def poll(manager): getattr(manager, PREFIX+'__checkCreatedOrdersCompletion')()


def create(manager):
    getattr(manager, PREFIX+'__far_createOrder')('TRADEMANAGER', 'CREATE_ID', LOCAL, SYMBOL,
        {'symbol': SYMBOL, 'newClientOrderId': CLIENT, 'type': 'LIMIT', 'side': 'BUY', 'quantity': 2})


def trackers(manager): return getattr(manager, PREFIX+'__binance_createdOrders')


def tracker_key(manager, local_id=LOCAL, client_id=CLIENT):
    """Historical fixtures use their native key; production code is unchanged."""
    return client_id if manager._offline_legacy_keys else (local_id, client_id)


class LiveOrderReconciliation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = load_class((ROOT / SOURCE).read_text(encoding='utf-8'))

    def setUp(self):
        for target in ('socket.socket', 'socket.create_connection'):
            blocker = patch(target, side_effect=AssertionError('Network forbidden in offline reconciliation'))
            blocker.start()
            self.addCleanup(blocker.stop)

    def test_cancel_final_fill_closes_matching_create_request(self):
        for rejected in (False, True):
            with self.subTest(rejected=rejected):
                manager, client, _ = fixture(self.current)
                if rejected: client.cancel = APIError(-2011)
                cancel(manager)
                result = manager.ipcA.results[-1]
                self.assertTrue(result['functionResult']['result'])
                self.assertEqual(result['functionResult']['closedCreateRequestID'], 'CREATE_ID')
                self.assertEqual(result['requestID'], 'CANCEL_ID')
                self.assertTrue(result['complete'])
                self.assertFalse(trackers(manager))

    def test_pending_cancel_retains_original_tracker_until_terminal(self):
        for rejected in (False, True):
            with self.subTest(rejected=rejected):
                manager, client, tracker = fixture(self.current, response('PENDING_CANCEL', 0))
                if rejected: client.cancel = APIError(-2011)
                cancel(manager)
                self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'ORDERSTATUSPENDING')
                self.assertIs(trackers(manager)[tracker_key(manager)], tracker)
                count = len(manager.ipcA.results)
                poll(manager)
                self.assertEqual(len(manager.ipcA.results), count)
                tracker['lastCheckTime'] = 0
                client.query = response()
                poll(manager)
                self.assertEqual(manager.ipcA.results[-1]['requestID'], 'CREATE_ID')
                self.assertTrue(manager.ipcA.results[-1]['complete'])
                self.assertFalse(trackers(manager))
                self.assertNotIn('create', client.calls)

    def test_invalid_average_price_uses_completion_in_every_path(self):
        for price in (None, '0', '-1', 'nan', 'inf', 'bad', True):
            for path in (create, poll, cancel):
                with self.subTest(price=price, path=path.__name__):
                    manager, client, _ = fixture(self.current, response(price=price), tracked=path is not create)
                    client.trades = [{'orderId': 42, 'price': '101', 'qty': '2'}]
                    path(manager)
                    if path is create:
                        self.assertFalse(manager.ipcA.results)
                        poll(manager)
                    result = manager.ipcA.results[-1]['functionResult']
                    self.assertTrue(result['result'])
                    self.assertEqual(result['orderResult']['averagePrice'], 101)

    def test_missing_price_defers_cancel_until_original_poll_completes(self):
        manager, client, tracker = fixture(self.current, response(price='0'))
        cancel(manager)
        self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'ORDERSTATUSPENDING')
        self.assertIs(trackers(manager)[tracker_key(manager)], tracker)
        client.trades = [{'orderId': 42, 'price': '100', 'qty': '2'}]
        poll(manager)
        self.assertEqual(manager.ipcA.results[-1]['requestID'], 'CREATE_ID')
        self.assertFalse(trackers(manager))

    def test_unpriced_cancel_observation_prevents_losing_later_stale_fill(self):
        manager, client, tracker = fixture(self.current, response('CANCELED', 1, '0'))
        cancel(manager)
        self.assertEqual(tracker['lastExecutedQuantity'], 0)
        client.query = response('CANCELED', 0)
        count = len(manager.ipcA.results)
        poll(manager)
        self.assertEqual(len(manager.ipcA.results), count)
        self.assertIs(trackers(manager)[tracker_key(manager)], tracker)
        tracker['lastCheckTime'] = 0
        client.query = response('CANCELED', 1)
        poll(manager)
        self.assertEqual(manager.ipcA.results[-1]['functionResult']['orderResult']['executedQuantity'], 1)
        self.assertFalse(trackers(manager))

    def test_ambiguous_cancel_without_matching_tracker_is_unknown(self):
        for kind in ('absent', 'local', 'symbol', 'client', 'status'):
            with self.subTest(kind=kind):
                manager, client, tracker = fixture(self.current, response('PENDING_CANCEL', 0), tracked=kind != 'absent')
                if kind == 'local': tracker['localID'] = 'OTHER'
                if kind == 'symbol': tracker['positionSymbol'] = 'OTHER'
                if kind == 'client': client.response['clientOrderId'] = 'OTHER'
                if kind == 'status': client.response['status'] = 'UNRECOGNIZED'
                cancel(manager)
                self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'],
                                 'ORDERSTATUSPENDING' if kind in ('client', 'status') else 'ORDERSTATEUNKNOWN')
                self.assertEqual(bool(trackers(manager)), kind != 'absent')

    def test_unconfirmed_cancel_preserves_tracker_and_open_poll_resumes(self):
        for kind in ('parse', 'missing', 'regressed'):
            manager, client, tracker = fixture(self.current)
            if kind == 'parse': del client.response['executedQty']
            if kind == 'missing':
                client.cancel = APIError(-2011)
                client.query = APIError(-2013)
            if kind == 'regressed':
                tracker['lastExecutedQuantity'] = 1
                client.response = response('CANCELED', 0)
            cancel(manager)
            self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'ORDERSTATUSPENDING')
            self.assertIs(trackers(manager)[tracker_key(manager)], tracker)
            client.query = response('PARTIALLY_FILLED', 1)
            poll(manager)
            result = manager.ipcA.results[-1]
            self.assertEqual(result['requestID'], 'CREATE_ID')
            self.assertEqual(result['functionResult']['orderResult']['status'], 'PARTIALLY_FILLED')
            self.assertFalse(result['complete'])
            self.assertFalse(tracker['cancellationPending'])

    def test_poll_rejects_regressed_and_unrelated_results_then_recovers(self):
        for kind in ('regressed', 'client', 'status', 'side', 'type', 'filled'):
            manager, client, tracker = fixture(self.current)
            tracker['lastExecutedQuantity'] = 1
            if kind == 'regressed': client.query = response('CANCELED', 0)
            if kind == 'client':
                client.query = response()
                client.query['clientOrderId'] = 'OTHER'
            if kind == 'status': client.query = response('UNRECOGNIZED')
            if kind in ('side', 'type'):
                client.query = response()
                del client.query[kind]
            if kind == 'filled': client.query = response('FILLED', 1)
            poll(manager)
            self.assertFalse(manager.ipcA.results)
            self.assertIs(trackers(manager)[tracker_key(manager)], tracker)
            tracker['lastCheckTime'] = 0
            client.query = response()
            poll(manager)
            self.assertTrue(manager.ipcA.results[-1]['complete'])
            self.assertFalse(trackers(manager))

    def test_open_cancel_failure_and_post_only_rejection_keep_policy(self):
        for status in ('NEW', 'PARTIALLY_FILLED'):
            manager, client, _ = fixture(self.current, response(status, 0))
            client.cancel = APIError(-2011)
            cancel(manager)
            self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'APIERROR')
            self.assertIn(tracker_key(manager), trackers(manager))
        manager, client, _ = fixture(self.current, tracked=False)
        client.create = APIError(-5022)
        create(manager)
        self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'APIERROR')
        self.assertFalse(trackers(manager))

    def test_timeout_creation_and_mixed_query_failures(self):
        for mixed in (False, 'timeout', 'invalid'):
            manager, client, _ = fixture(self.current, tracked=False)
            client.create = TimeoutError('offline response timeout')
            create(manager)
            self.assertFalse(manager.ipcA.results)
            self.assertTrue(trackers(manager)[tracker_key(manager)]['unconfirmed'])
            for index in range(600):
                trackers(manager)[tracker_key(manager)]['lastCheckTime'] = 0
                client.query = APIError(-2013)
                if index == 0 and mixed == 'timeout': client.query = TimeoutError('offline')
                if index == 0 and mixed == 'invalid':
                    client.query = response()
                    client.query['clientOrderId'] = 'OTHER'
                poll(manager)
            result = manager.ipcA.results[-1]
            self.assertEqual(result['functionResult']['failType'], 'ORDERSTATEUNKNOWN' if mixed else 'NOTPLACED')
            self.assertTrue(result['complete'])
            self.assertFalse(trackers(manager))

    def test_typed_post_only_rejection_is_shared_by_all_accounts_and_reduce_only_modes(self):
        for local_id in (LOCAL, 'ATM_PAPER_04', 'OTHER_ACCOUNT'):
            for reduce_only in (False, True, None):
                with self.subTest(account=local_id, reduceOnly=reduce_only):
                    manager, client, _ = fixture(self.current, tracked=False)
                    setattr(manager, PREFIX+'__binance_client_users', {local_id: {'accountInstance': client}})
                    setattr(manager, PREFIX+'__binance_activatedAccounts_LocalIDs', {local_id})
                    client.create = APIError(-5022)
                    params = dict(symbol=SYMBOL, newClientOrderId=CLIENT, type='LIMIT',
                                  side='BUY', quantity=2, timeInForce='GTX')
                    if reduce_only is not None:
                        params['reduceOnly'] = reduce_only
                    getattr(manager, PREFIX+'__far_createOrder')(
                        'TRADEMANAGER', 'CREATE_ID', local_id, SYMBOL, params)
                    result = manager.ipcA.results[-1]['functionResult']
                    self.assertEqual(result['failType'], 'ORDERREJECTED')
                    self.assertEqual(result['errorCode'], -5022)
                    self.assertFalse(trackers(manager))

    def test_post_only_classification_requires_numeric_code_and_gtx_limit(self):
        for code, order_type, tif in (('-5022', 'LIMIT', 'GTX'), (-5022, 'LIMIT', 'GTC'),
                                      (-5022, 'MARKET', 'GTX'), (-2010, 'LIMIT', 'GTX')):
            manager, client, _ = fixture(self.current, tracked=False)
            client.create = APIError(code)
            getattr(manager, PREFIX+'__far_createOrder')('TRADEMANAGER', 'CREATE_ID', LOCAL, SYMBOL,
                dict(symbol=SYMBOL, newClientOrderId=CLIENT, type=order_type,
                     side='BUY', quantity=2, timeInForce=tif))
            self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'APIERROR')

    def test_final_cancel_without_tracker_does_not_close_unrelated_request(self):
        manager, _, _ = fixture(self.current, tracked=False)
        cancel(manager)
        self.assertIsNone(manager.ipcA.results[-1]['functionResult']['closedCreateRequestID'])

    def test_create_mismatched_response_retains_original_request(self):
        for field, value in (('clientOrderId', 'OTHER'), ('side', 'SELL'), ('type', 'MARKET'), ('origQty', '3')):
            manager, client, _ = fixture(self.current, tracked=False)
            client.response[field] = value
            create(manager)
            self.assertFalse(manager.ipcA.results)
            self.assertTrue(trackers(manager)[tracker_key(manager)]['unconfirmed'])
            client.query = response()
            poll(manager)
            self.assertEqual(manager.ipcA.results[-1]['requestID'], 'CREATE_ID')
            self.assertTrue(manager.ipcA.results[-1]['complete'])

    def test_create_average_completion_requires_same_order_and_execution(self):
        for field, value in (('clientOrderId', 'OTHER'), ('executedQty', '1'),
                             ('side', 'SELL'), ('type', 'MARKET'), ('origQty', '3')):
            manager, client, _ = fixture(self.current, response(price='0'), tracked=False)
            client.query = response()
            client.query[field] = value
            create(manager)
            self.assertFalse(manager.ipcA.results)
            self.assertEqual(trackers(manager)[tracker_key(manager)]['observedExecutedQuantity'], 2)
            client.query = response('CANCELED', 1)
            poll(manager)
            self.assertFalse(manager.ipcA.results)
            trackers(manager)[tracker_key(manager)]['lastCheckTime'] = 0
            client.query = response()
            poll(manager)
            self.assertTrue(manager.ipcA.results[-1]['complete'])

    def test_pending_creation_and_poll_resume_when_order_reopens(self):
        for initial in ('PENDING_CANCEL', 'NEW'):
            manager, client, _ = fixture(self.current, response(initial, 0), tracked=False)
            create(manager)
            client.query = response('PENDING_CANCEL', 0)
            tracker = trackers(manager)[tracker_key(manager)]
            poll(manager)
            count = len(manager.ipcA.results)
            self.assertTrue(tracker['cancellationPending'])
            tracker['lastCheckTime'] = 0
            client.query = response('NEW', 0)
            poll(manager)
            self.assertEqual(len(manager.ipcA.results), count+1)
            self.assertEqual(manager.ipcA.results[-1]['functionResult']['orderResult']['status'], 'NEW')
            self.assertFalse(tracker['cancellationPending'])

    def test_terminal_response_must_match_original_order_identity(self):
        for action in (poll, cancel):
            for field, value in (('side', 'SELL'), ('type', 'MARKET'), ('origQty', '3')):
                manager, client, _ = fixture(self.current, response('NEW', 0), tracked=False)
                create(manager)
                client.response = response()
                client.response[field] = value
                before = len(manager.ipcA.results)
                action(manager)
                self.assertIn(tracker_key(manager), trackers(manager))
                if action is poll: self.assertEqual(len(manager.ipcA.results), before)
                else: self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'ORDERSTATUSPENDING')
                trackers(manager)[tracker_key(manager)]['lastCheckTime'] = 0
                client.query = response()
                poll(manager)
                self.assertTrue(manager.ipcA.results[-1]['complete'])
                self.assertFalse(trackers(manager))

    def shared_manager(self):
        manager, first, _ = fixture(self.current, response('NEW', 0), tracked=False)
        second_local, second_symbol = 'OTHER_ACCOUNT', 'ETHUSDT'
        second = Client(dict(response('NEW', 0, '200'), symbol=second_symbol, orderId=84))
        users = getattr(manager, PREFIX+'__binance_client_users')
        users[second_local] = {'accountInstance': second}
        getattr(manager, PREFIX+'__binance_activatedAccounts_LocalIDs').add(second_local)
        budget = Mock(return_value=True)
        setattr(manager, PREFIX+'__checkAPIRateLimit', budget)
        create(manager)
        getattr(manager, PREFIX+'__far_createOrder')(
            'TRADEMANAGER', 'OTHER_CREATE', second_local, second_symbol,
            {'symbol': second_symbol, 'newClientOrderId': CLIENT,
             'type': 'LIMIT', 'side': 'BUY', 'quantity': 2})
        self.assertEqual(set(trackers(manager)), {(LOCAL, CLIENT), (second_local, CLIENT)})
        return manager, first, second, second_local, second_symbol, budget

    def test_equal_client_ids_query_and_fill_only_the_selected_account(self):
        manager, first, second, other, other_symbol, _ = self.shared_manager()
        second_tracker = trackers(manager)[other, CLIENT]
        second_before = deepcopy(second_tracker)
        first.query = response()
        second.query = dict(response(price='200'), symbol=other_symbol, orderId=84)
        count = len(manager.ipcA.results)
        getattr(manager, PREFIX+'__checkCreatedOrdersCompletion')(localID=LOCAL)
        self.assertNotIn((LOCAL, CLIENT), trackers(manager))
        self.assertIs(trackers(manager)[other, CLIENT], second_tracker)
        self.assertEqual(second_tracker, second_before)
        self.assertEqual(second.calls, ['create'])
        result = manager.ipcA.results[-1]
        self.assertEqual(len(manager.ipcA.results), count + 1)
        self.assertEqual(result['requestID'], 'CREATE_ID')
        self.assertEqual(result['functionResult']['localID'], LOCAL)
        self.assertEqual(result['functionResult']['orderResult']['averagePrice'], 100)
        self.assertEqual(first.parameters[-1], ('query', {'symbol': SYMBOL, 'origClientOrderId': CLIENT}))
        count = len(manager.ipcA.results)
        getattr(manager, PREFIX+'__checkCreatedOrdersCompletion')(localID=LOCAL)
        self.assertEqual(len(manager.ipcA.results), count)
        getattr(manager, PREFIX+'__checkCreatedOrdersCompletion')(localID=other)
        self.assertFalse(trackers(manager))
        result = manager.ipcA.results[-1]
        self.assertEqual(result['requestID'], 'OTHER_CREATE')
        self.assertEqual(result['functionResult']['localID'], other)
        self.assertEqual(result['functionResult']['orderResult']['averagePrice'], 200)
        self.assertEqual(second.parameters[-1], ('query', {'symbol': other_symbol, 'origClientOrderId': CLIENT}))

    def test_cancel_and_identity_rejection_leave_peer_account_untouched(self):
        manager, first, second, other, other_symbol, budget = self.shared_manager()
        first_tracker = trackers(manager)[LOCAL, CLIENT]
        second_tracker = trackers(manager)[other, CLIENT]
        second_before = deepcopy(second_tracker)
        calls, spent = list(first.calls), budget.call_count
        getattr(manager, PREFIX+'__far_cancelOrder')(
            'TRADEMANAGER', 'WRONG_SYMBOL_CANCEL', LOCAL, other_symbol, CLIENT)
        self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'ORDERSTATEUNKNOWN')
        self.assertEqual(first.calls, calls)
        self.assertEqual(budget.call_count, spent)
        self.assertIs(trackers(manager)[LOCAL, CLIENT], first_tracker)
        first.cancel = response('CANCELED', 0)
        cancel(manager)
        result = manager.ipcA.results[-1]
        self.assertTrue(result['complete'])
        self.assertEqual(result['functionResult']['closedCreateRequestID'], 'CREATE_ID')
        self.assertEqual(first.parameters[-1], ('cancel', {'symbol': SYMBOL, 'origClientOrderId': CLIENT}))
        self.assertNotIn((LOCAL, CLIENT), trackers(manager))
        self.assertIs(trackers(manager)[other, CLIENT], second_tracker)
        self.assertEqual(second_tracker, second_before)
        self.assertEqual(second.calls, ['create'])
        second.query = dict(response(price='200'), symbol=other_symbol)
        getattr(manager, PREFIX+'__checkCreatedOrdersCompletion')(localID=other)
        self.assertFalse(trackers(manager))
        self.assertEqual(manager.ipcA.results[-1]['requestID'], 'OTHER_CREATE')

    def test_same_account_duplicate_ids_preserve_original_before_network_or_budget(self):
        for state in ('open', 'unconfirmed', 'pending_cancel'):
            for symbol in (SYMBOL, 'ETHUSDT'):
                with self.subTest(state=state, duplicate_symbol=symbol):
                    initial = response('PENDING_CANCEL' if state == 'pending_cancel' else 'NEW', 0)
                    manager, client, _ = fixture(self.current, initial, tracked=False)
                    budget = Mock(return_value=True)
                    setattr(manager, PREFIX+'__checkAPIRateLimit', budget)
                    if state == 'unconfirmed':
                        client.create = TimeoutError('synthetic ambiguous creation')
                    create(manager)
                    original = trackers(manager)[LOCAL, CLIENT]
                    snapshot = deepcopy(original)
                    calls, parameters, spent = list(client.calls), deepcopy(client.parameters), budget.call_count
                    getattr(manager, PREFIX+'__far_createOrder')(
                        'TRADEMANAGER', 'DUPLICATE_REQUEST', LOCAL, symbol,
                        {'symbol': symbol, 'newClientOrderId': CLIENT,
                         'type': 'LIMIT', 'side': 'SELL', 'quantity': 3})
                    result = manager.ipcA.results[-1]
                    self.assertEqual(result['requestID'], 'DUPLICATE_REQUEST')
                    self.assertTrue(result['complete'])
                    self.assertFalse(result['functionResult']['result'])
                    self.assertEqual(result['functionResult']['failType'], 'DUPLICATECLIENTORDERID')
                    self.assertIs(trackers(manager)[LOCAL, CLIENT], original)
                    self.assertEqual(original, snapshot)
                    self.assertEqual(client.calls, calls)
                    self.assertEqual(client.parameters, parameters)
                    self.assertEqual(budget.call_count, spent)
                    if state == 'unconfirmed':
                        self.assertTrue(original['unconfirmed'])

    def test_unknown_account_result_does_not_query_or_finish_peer(self):
        manager, first, second, other, other_symbol, _ = self.shared_manager()
        peer = trackers(manager)[other, CLIENT]
        peer_before = deepcopy(peer)
        first.query = TimeoutError('synthetic query timeout')
        getattr(manager, PREFIX+'__checkCreatedOrdersCompletion')(localID=LOCAL)
        first.query = APIError(-2013)
        threshold = getattr(manager, PREFIX+'__checkCreatedOrdersCompletion').__globals__[
            '_BINANCE_CREATEDORDERCANCELLATIONTHRESHOLD']
        for _ in range(threshold):
            if (LOCAL, CLIENT) not in trackers(manager):
                break
            trackers(manager)[LOCAL, CLIENT]['lastCheckTime'] = 0
            getattr(manager, PREFIX+'__checkCreatedOrdersCompletion')(localID=LOCAL)
        self.assertNotIn((LOCAL, CLIENT), trackers(manager))
        self.assertIs(trackers(manager)[other, CLIENT], peer)
        self.assertEqual(peer, peer_before)
        self.assertEqual(second.calls, ['create'])
        result = manager.ipcA.results[-1]
        self.assertEqual(result['requestID'], 'CREATE_ID')
        self.assertEqual(result['functionResult']['failType'], 'ORDERSTATEUNKNOWN')
        second.query = dict(response(price='200'), symbol=other_symbol)
        getattr(manager, PREFIX+'__checkCreatedOrdersCompletion')(localID=other)
        self.assertFalse(trackers(manager))
        self.assertEqual(manager.ipcA.results[-1]['requestID'], 'OTHER_CREATE')

    def test_baseline_reproduction(self):
        versions = [(self.current, True, False)]
        for revision, pending in ((BASELINE, False), (PREVIOUS, True)):
            source = subprocess.run(['git', 'show', revision+':'+SOURCE], cwd=ROOT,
                                    check=True, capture_output=True, text=True, encoding='utf-8').stdout
            versions.append((load_class(source), pending, True))
        for cls, pending, legacy_keys in versions:
            with self.subTest(pending=pending, legacy_keys=legacy_keys):
                manager, _, _ = fixture(cls, response('PENDING_CANCEL', 0), legacy_keys=legacy_keys)
                cancel(manager)
                self.assertEqual(tracker_key(manager) in trackers(manager), pending)
                manager, _, _ = fixture(cls, response(price='0'), legacy_keys=legacy_keys)
                cancel(manager)
                self.assertEqual(tracker_key(manager) in trackers(manager), pending)

    @unittest.skipUnless(os.environ.get('ATM_LIVE_ORDER_PERF') == '1', 'Opt-in original/current performance comparison')
    def test_cross_performance(self):
        revision = os.environ.get('ATM_LIVE_ORDER_PERF_BASELINE', BASELINE)
        self.assertIn(revision, (BASELINE, PREVIOUS))
        baseline_source = subprocess.run(['git', 'show', revision+':'+SOURCE], cwd=ROOT,
                                         check=True, capture_output=True, text=True, encoding='utf-8').stdout
        baseline = load_class(baseline_source)
        cases = ((create, response()), (create, response('NEW', 0)),
                 (poll, response()), (poll, response('PARTIALLY_FILLED', 1)),
                 (cancel, response()), (cancel, response('CANCELED', 0)),
                 (cancel, response('PENDING_CANCEL', 0)), (cancel, response(price=None)))
        for group, selected in (('main', cases[:6]), ('all', cases)):
            samples = {'baseline': [], 'current': []}
            for round_index in range(8):
                versions = (('baseline', baseline), ('current', self.current))
                if round_index % 2: versions = versions[::-1]
                for label, cls in versions:
                    elapsed = 0
                    for _ in range(250):
                        for action, result in selected:
                            manager, _, _ = fixture(cls, result, tracked=action is not create,
                                                    legacy_keys=label == 'baseline')
                            started = time.perf_counter_ns()
                            action(manager)
                            elapsed += time.perf_counter_ns()-started
                    samples[label].append(elapsed/(250*len(selected)))
            before, after = (statistics.median(samples[name]) for name in ('baseline', 'current'))
            before_mean, after_mean = (statistics.mean(samples[name]) for name in ('baseline', 'current'))
            print(f'LIVE_ORDER_PERF {group}: baseline_revision={revision} baseline_median={before:.0f}ns current_median={after:.0f}ns '
                  f'ratio={after/before:.3f} baseline_mean={before_mean:.0f}ns current_mean={after_mean:.0f}ns '
                  f'samples={len(samples["current"])} calls_per_sample={250*len(selected)}')
