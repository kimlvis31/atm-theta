"""Offline real-order reconciliation; production class is compiled unchanged.

Run tests/run_tests.py test_live_order_reconciliation. Set ATM_LIVE_ORDER_PERF=1
for alternating 33ba47c/current main-path and full-path comparisons. Git source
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


ROOT = Path(__file__).resolve().parents[2]
SOURCE = 'src/live/core/exchange/binance_api.py'
BASELINE = '33ba47c'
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

    def dispatch(self, name, value):
        self.calls.append(name)
        if isinstance(value, Exception): raise value
        return deepcopy(self.response if value is None else value)

    def futures_create_order(self, **kwargs): return self.dispatch('create', self.create)
    def futures_cancel_order(self, **kwargs): return self.dispatch('cancel', self.cancel)
    def futures_get_order(self, **kwargs): return self.dispatch('query', self.query)
    def futures_account_trades(self, **kwargs): return self.dispatch('trades', self.trades)


class IPC:
    def __init__(self): self.results = []
    def sendFARR(self, **kwargs): self.results.append(kwargs)


def load_class(source):
    tree = ast.parse(source)
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                      and node.name == 'BinanceAPIManager')
    namespace = {'time': time, 'math': math, 'lru_cache': lru_cache,
                 'binance': types.SimpleNamespace(exceptions=types.SimpleNamespace(BinanceAPIException=APIError))}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith('_BINANCE_'):
                    try: namespace[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError): pass
    exec(compile(ast.Module(body=[definition], type_ignores=[]), '<unchanged BinanceAPIManager>', 'exec'), namespace)
    return namespace['BinanceAPIManager']


def response(status='FILLED', executed=2, price='100'):
    return {'clientOrderId': CLIENT, 'symbol': SYMBOL, 'orderId': 42,
            'status': status, 'type': 'LIMIT', 'side': 'BUY', 'origQty': '2',
            'executedQty': str(executed), 'avgPrice': price}


def fixture(cls, result=None, tracked=True):
    manager = cls.__new__(cls)
    client = Client(result or response())
    tracker = {'IPCRID': 'CREATE_ID', 'localID': LOCAL, 'positionSymbol': SYMBOL,
               'lastCheckTime': 0, 'lastExecutedQuantity': 0.0,
               'nCheckFails': 0, 'unconfirmed': False}
    manager.ipcA = IPC()
    for name, value in {'__connection_serverAvailable': True,
                        '__binance_client_users': {LOCAL: {'accountInstance': client}},
                        '__binance_activatedAccounts_LocalIDs': {LOCAL},
                        '__binance_createdOrders': {CLIENT: tracker} if tracked else {},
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


class LiveOrderReconciliation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current = load_class((ROOT / SOURCE).read_text(encoding='utf-8'))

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
                self.assertIs(trackers(manager)[CLIENT], tracker)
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
        self.assertIs(trackers(manager)[CLIENT], tracker)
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
        self.assertIs(trackers(manager)[CLIENT], tracker)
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
            self.assertIs(trackers(manager)[CLIENT], tracker)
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
            self.assertIs(trackers(manager)[CLIENT], tracker)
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
            self.assertIn(CLIENT, trackers(manager))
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
            self.assertTrue(trackers(manager)[CLIENT]['unconfirmed'])
            for index in range(600):
                trackers(manager)[CLIENT]['lastCheckTime'] = 0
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
            self.assertTrue(trackers(manager)[CLIENT]['unconfirmed'])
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
            self.assertEqual(trackers(manager)[CLIENT]['observedExecutedQuantity'], 2)
            client.query = response('CANCELED', 1)
            poll(manager)
            self.assertFalse(manager.ipcA.results)
            trackers(manager)[CLIENT]['lastCheckTime'] = 0
            client.query = response()
            poll(manager)
            self.assertTrue(manager.ipcA.results[-1]['complete'])

    def test_pending_creation_and_poll_resume_when_order_reopens(self):
        for initial in ('PENDING_CANCEL', 'NEW'):
            manager, client, _ = fixture(self.current, response(initial, 0), tracked=False)
            create(manager)
            client.query = response('PENDING_CANCEL', 0)
            tracker = trackers(manager)[CLIENT]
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
                self.assertIn(CLIENT, trackers(manager))
                if action is poll: self.assertEqual(len(manager.ipcA.results), before)
                else: self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'ORDERSTATUSPENDING')
                trackers(manager)[CLIENT]['lastCheckTime'] = 0
                client.query = response()
                poll(manager)
                self.assertTrue(manager.ipcA.results[-1]['complete'])
                self.assertFalse(trackers(manager))

    def test_baseline_reproduction(self):
        baseline_source = subprocess.run(['git', 'show', BASELINE+':'+SOURCE], cwd=ROOT,
                                         check=True, capture_output=True, text=True, encoding='utf-8').stdout
        baseline = load_class(baseline_source)
        for cls, pending in ((baseline, False), (self.current, True)):
            manager, _, _ = fixture(cls, response('PENDING_CANCEL', 0))
            cancel(manager)
            self.assertEqual(CLIENT in trackers(manager), pending)
            manager, _, _ = fixture(cls, response(price='0'))
            cancel(manager)
            self.assertEqual(CLIENT in trackers(manager), pending)

    @unittest.skipUnless(os.environ.get('ATM_LIVE_ORDER_PERF') == '1', 'Opt-in original/current performance comparison')
    def test_cross_performance(self):
        baseline_source = subprocess.run(['git', 'show', BASELINE+':'+SOURCE], cwd=ROOT,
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
                            manager, _, _ = fixture(cls, result, tracked=action is not create)
                            started = time.perf_counter_ns()
                            action(manager)
                            elapsed += time.perf_counter_ns()-started
                    samples[label].append(elapsed/(250*len(selected)))
            before, after = (statistics.median(samples[name]) for name in ('baseline', 'current'))
            before_mean, after_mean = (statistics.mean(samples[name]) for name in ('baseline', 'current'))
            print(f'LIVE_ORDER_PERF {group}: baseline_median={before:.0f}ns current_median={after:.0f}ns '
                  f'ratio={after/before:.3f} baseline_mean={before_mean:.0f}ns current_mean={after_mean:.0f}ns '
                  f'samples={len(samples["current"])} calls_per_sample={250*len(selected)}')
