"""Offline cancellation/fill regression; no app, database, files or network writes.

Production class definitions are compiled unchanged. Only IPC/storage/reporting
boundaries and random inputs are local fixtures. The fixed ae743c1 source is read
with git show into memory; no checkout or temporary comparison file is created.
ATM_PAPER_CANCEL_PERF=1 enables alternating baseline/current timing samples.
"""
import ast
from collections import deque
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
import types
import unittest

import auxiliaries
from common import constants
from common.trade_core import fees, order_formatting, slippage, trade_control_tracker


ROOT = Path(__file__).resolve().parents[2]
ACCOUNT_PATH = 'src/live/core/trading/accounts/account.py'
BASELINE = 'ae743c1'
SYMBOL, LOCAL, CLIENT = 'SUSHIUSDT', 'ATM_PAPER_02', 'ATMTHETA1797361268224099800'


class Sink:
    """Record external notifications without starting a service."""
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, deepcopy(kwargs)))

    def __getattr__(self, name):
        return self


class RandomInputs:
    """First cancel fails, following cancel succeeds, limit fill is complete."""
    def __init__(self):
        self.cancellations = 0
        self.partial = False

    def randint(self, low, high):
        self.cancellations += 1
        return 100 if self.cancellations == 1 else 0

    def random(self):
        return 0.0 if self.partial else 0.9

    def uniform(self, low, high):
        return 0.5


def load_class(source, name, random_inputs=None):
    tree = ast.parse(source)
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    namespace = {'__name__': 'paper_cancel_race_runtime', 'time': time, 'math': math,
                 'deque': deque, 'auxiliaries': auxiliaries, 'order_formatting': order_formatting,
                 'trade_control_tracker': trade_control_tracker, 'slippage': slippage,
                 'random': random_inputs, '_TRADINGFEE': fees.TRADINGFEE,
                 '_VIRTUALTRADE_TRADINGFEE': fees.TRADINGFEE,
                 '_VIRTUALTRADE_SERVER_PROBABILITY_SUCCESS': 0.95,
                 '_VIRTUALTRADE_SERVER_PROBABILITY_INCOMPLETEEXECUTION': 0.10,
                 '_VIRTUALTRADE_MARKETOPENLOSSRATE': 0.0015,
                 '_TRADE_MAXIMUMOCRGENERATIONATTEMPTS': 5,
                 'ACCOUNT_TYPE_VIRTUAL': 'VIRTUAL', 'ACCOUNT_TYPE_ACTUAL': 'ACTUAL'}
    namespace.update({name: getattr(constants, name) for name in dir(constants) if name.startswith('KLINDEX_')})
    exec(compile(ast.Module(body=[definition], type_ignores=[]), '<unchanged '+name+'>', 'exec'), namespace)
    return namespace[name]


def order_result(side='BUY', quantity=35505.0, executed=0.0, status='NEW'):
    return {'clientOrderId': CLIENT, 'status': status, 'type': 'LIMIT', 'side': side,
            'averagePrice': 0.1237 if executed else None,
            'originalQuantity': quantity, 'executedQuantity': executed}


def fixture(account_class, virtual_classes, side='BUY', quantity=35505.0):
    account = account_class.__new__(account_class)
    sign = 1 if side == 'BUY' else -1
    ocr = {'status': 'RESTING', 'dispatchID': 'CREATE_ORIGINAL', 'clientOrderID': CLIENT,
           'executedQuantity': 0.0, 'lastRequestReceived': False, 'nAttempts': 1,
           'originalQuantity': 0.0, 'targetQuantity': sign*quantity, 'logicSource': 'ENTRY',
           'forceClearRID': None, 'tcTrackerUpdate': None, 'cancelTime_ns': None,
           'tradeHandlerID': 4,
           'orderParams': {'symbol': SYMBOL, 'side': side, 'type': 'LIMIT', 'quantity': quantity,
                           'price': 0.1237, 'timeInForce': 'GTX', 'reduceOnly': False},
           'results': [{'requestType': 'CREATE', 'result': True, 'failType': None,
                        'orderResult': order_result(side, quantity), 'errorMessage': None}]}
    position = {'quoteAsset': 'USDT', 'contractType': 'PERPETUAL',
                'precisions': {'quantity': 3, 'price': 4, 'quote': 8},
                'quantity': 0.0, 'entryPrice': None, '_orderCreationRequest': ocr,
                '_tradeHandlers': deque(), 'tradeControlTracker': trade_control_tracker.getInitializedTradeControlTracker(),
                'tradeStatus': True, 'stopTradeOnUnknownTrade': True,
                'abruptClearingRecords': deque(), 'isolated': False}
    storage, ipc, reports, logger = Sink(), Sink(), Sink(), Sink()
    values = {'localID': LOCAL, 'accountType': 'VIRTUAL', 'positions': {SYMBOL: position},
              'assets': {'USDT': {'walletBalance': 10000.0}}, 'accountStorage': storage,
              'ipcA': ipc, 'logger': logger, 'updatePeriodicReport_onTrade': reports}
    for key, value in values.items():
        setattr(account, '_Account__'+key, value)
    server_class, virtual_class = virtual_classes
    virtual = virtual_class.__new__(virtual_class)
    kline = [0] * 20
    kline[constants.KLINDEX_OPENTIME] = 2
    kline[constants.KLINDEX_HIGHPRICE] = 0.13
    kline[constants.KLINDEX_LOWPRICE] = 0.12
    kline[constants.KLINDEX_CLOSEPRICE] = 0.1237
    vposition = deepcopy(position)
    vposition.update(lastValidKline=kline, openOrders={CLIENT: {
        'type': 'LIMIT', 'side': side, 'price': 0.1237, 'quantity': quantity,
        'executedQuantity': 0.0, 'averagePrice': 0.0, '_klineOpenTS': 1,
        '_high': 0.13, '_low': 0.12, 'requestID': 'CREATE_ORIGINAL'}})
    virtual._VirtualAccount__localID = LOCAL
    virtual._VirtualAccount__positions = {SYMBOL: vposition}
    virtual._VirtualAccount__assets = {'USDT': {'crossWalletBalance': 10000.0}}
    virtual._VirtualAccount__requests = {'order_cancellation': deque(), 'order_creation': deque()}
    virtual._VirtualAccount__logger = Sink()
    server = server_class.__new__(server_class)
    server._VirtualServer__accounts = {LOCAL: virtual}
    server._VirtualServer__logger = Sink()
    account._Account__virtualServer = server
    return types.SimpleNamespace(account=account, position=position, ocr=ocr, virtual=virtual,
                                 storage=storage, logger=logger, side=side, quantity=quantity)


def deliver(state, response):
    result, request_id = response
    state.account.onPositionControlRequestsResponse(functionResult=result, requestID=request_id)


def check(state, quantity=None):
    if quantity is None:
        quantity = (1 if state.side == 'BUY' else -1)*state.quantity
    state.account._Account__trade_checkTrade(SYMBOL, quantity, 0.1237)


def prepare_responses(state):
    inputs = state.virtual._VirtualAccount__handle_requests_order_cancellation.__func__.__globals__['random']
    inputs.cancellations, inputs.partial = 0, False
    state.account._Account__orderCreationRequest_cancel(SYMBOL)
    responses = state.virtual._VirtualAccount__handle_requests_order_cancellation()
    responses.extend(state.virtual._VirtualAccount__evaluate_open_orders())
    return responses


def receive_and_check(state, responses, reverse_responses=False):
    cancel_id = state.ocr['dispatchID']
    for response in reversed(responses) if reverse_responses else responses:
        deliver(state, response)
    fill_recorded = any(item['orderResult'] and item['orderResult']['status'] == 'FILLED'
                        for item in state.ocr['results'])
    check(state)
    if state.position['_orderCreationRequest'] is not None:
        for response in state.virtual._VirtualAccount__handle_requests_order_cancellation():
            deliver(state, response)
        check(state)
    logs = [kwargs['functionParams']['tradeLog'] for _, kwargs in state.storage.calls
            if kwargs.get('functionID') == 'addAccountTradeLog']
    return {'fill_response_id': responses[-1][1], 'cancel_id_differs': cancel_id != responses[-1][1],
            'fill_recorded': fill_recorded, 'trade_status': state.position['tradeStatus'],
            'known_quantity': sum(item['quantity'] for item in logs if item['logicSource'] == 'ENTRY'),
            'unknown_quantity': sum(item['quantity'] for item in logs if item['logicSource'] == 'UNKNOWN'),
            'terminated': state.position['_orderCreationRequest'] is None}


def race(state, reverse_responses=False):
    """Relevant full path, with original request routing and virtual fill execution."""
    return receive_and_check(state, prepare_responses(state), reverse_responses)


def normal_fill(state, repeated_ticks=0):
    response = {'localID': LOCAL, 'positionSymbol': SYMBOL, 'responseOn': 'CREATEORDER',
                'result': True, 'failType': None, 'errorMessage': None,
                'orderResult': order_result(executed=state.quantity, quantity=state.quantity, status='FILLED')}
    deliver(state, (response, 'CREATE_ORIGINAL'))
    check(state)
    for _ in range(repeated_ticks):
        check(state)


class PaperCancelRaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / ACCOUNT_PATH).read_text(encoding='utf-8')
        result = subprocess.run(['git', 'show', BASELINE+':'+ACCOUNT_PATH], cwd=ROOT,
                                check=True, capture_output=True)
        cls.baseline_source = result.stdout.decode('utf-8')
        cls.Account = load_class(cls.source, 'Account')
        cls.Before = load_class(cls.baseline_source, 'Account')
        cls.server_source = (ROOT / 'src/live/core/trading/paper/virtual_server.py').read_text(encoding='utf-8')
        cls.virtual_source = (ROOT / 'src/live/core/trading/paper/account_virtual_server.py').read_text(encoding='utf-8')
        cls.virtual_classes = (load_class(cls.server_source, 'VirtualServer'),
                               load_class(cls.virtual_source, 'VirtualAccount', RandomInputs()))

    def make(self, account_class=None, **kwargs):
        return fixture(account_class or self.Account, self.virtual_classes, **kwargs)

    def test_baseline_reproduces_logged_cancel_fill_race(self):
        outcome = race(self.make(self.Before))
        print(json.dumps({'event': 'paper_cancel_baseline_reproduction', 'revision': BASELINE,
                          'source_sha256': hashlib.sha256(self.baseline_source.encode()).hexdigest(), **outcome}))
        self.assertTrue(outcome['cancel_id_differs'])
        self.assertFalse(outcome['fill_recorded'], 'Original CREATE request ID is rejected after cancel overwrites dispatchID')
        self.assertEqual(outcome['unknown_quantity'], 35505.0)
        self.assertFalse(outcome['trade_status'])

    def test_fill_during_failed_cancel_is_accounted_without_unknown_trade(self):
        for side, quantity in [('BUY', 35505.0), ('SELL', 17.125), ('BUY', 0.001)]:
            with self.subTest(side=side, quantity=quantity):
                outcome = race(self.make(side=side, quantity=quantity))
                self.assertTrue(outcome['fill_recorded'], outcome)
                self.assertEqual(outcome['known_quantity'], quantity, outcome)
                self.assertEqual(outcome['unknown_quantity'], 0, outcome)
                self.assertTrue(outcome['trade_status'], outcome)
                self.assertTrue(outcome['terminated'], outcome)

    def test_unrelated_create_response_remains_rejected(self):
        state = self.make()
        state.account._Account__orderCreationRequest_cancel(SYMBOL)
        response = {'positionSymbol': SYMBOL, 'responseOn': 'CREATEORDER', 'result': True,
                    'failType': None, 'errorMessage': None,
                    'orderResult': {**order_result(executed=35505, status='FILLED'), 'clientOrderId': 'UNRELATED'}}
        deliver(state, (response, 'UNRELATED_CREATE'))
        self.assertEqual(len(state.ocr['results']), 1)
        self.assertEqual(state.ocr['executedQuantity'], 0)

    def test_fill_before_late_failed_cancel_is_not_lost(self):
        outcome = race(self.make(), reverse_responses=True)
        self.assertEqual(outcome['known_quantity'], 35505.0, outcome)
        self.assertEqual(outcome['unknown_quantity'], 0, outcome)
        self.assertTrue(outcome['trade_status'], outcome)

    def test_partial_fill_then_successful_cancel_is_recorded_once(self):
        for reverse_responses in (False, True):
            with self.subTest(reverse_responses=reverse_responses):
                state = self.make(quantity=20.0)
                inputs = state.virtual._VirtualAccount__handle_requests_order_cancellation.__func__.__globals__['random']
                inputs.cancellations, inputs.partial = 0, True
                state.account._Account__orderCreationRequest_cancel(SYMBOL)
                responses = state.virtual._VirtualAccount__handle_requests_order_cancellation()
                responses.extend(state.virtual._VirtualAccount__evaluate_open_orders())
                for response in reversed(responses) if reverse_responses else responses:
                    deliver(state, response)
                check(state, 10.0)
                self.assertEqual(state.position['quantity'], 10.0)
                self.assertTrue(state.position['tradeStatus'])
                self.assertIsNotNone(state.position['_orderCreationRequest'])
                # A partially filled order must remain cancellable. Use the same
                # real cancellation route rather than fabricating its result.
                if not state.virtual._VirtualAccount__requests['order_cancellation']:
                    state.account._Account__orderCreationRequest_cancel(SYMBOL)
                for response in state.virtual._VirtualAccount__handle_requests_order_cancellation():
                    deliver(state, response)
                check(state, 10.0)
                logs = [kwargs['functionParams']['tradeLog'] for _, kwargs in state.storage.calls
                        if kwargs.get('functionID') == 'addAccountTradeLog']
                self.assertEqual(sum(item['quantity'] for item in logs), 10.0)
                self.assertEqual({item['logicSource'] for item in logs}, {'ENTRY'})
                self.assertTrue(state.position['tradeStatus'])
                self.assertIsNone(state.position['_orderCreationRequest'])

    def test_cancel_fallback_rejects_mismatched_or_invalid_fill(self):
        changes = [{'clientOrderId': 'UNRELATED'}, {'side': 'SELL'}, {'type': 'MARKET'},
                   {'originalQuantity': 35506.0}, {'executedQuantity': 35506.0},
                   {'executedQuantity': -1.0}, {'averagePrice': None},
                   {'averagePrice': float('nan')}, {'averagePrice': float('inf')},
                   {'averagePrice': 0.0}]
        for change in changes:
            with self.subTest(change=change):
                state = self.make()
                state.account._Account__orderCreationRequest_cancel(SYMBOL)
                response = {'localID': LOCAL, 'positionSymbol': SYMBOL, 'responseOn': 'CREATEORDER',
                            'result': True, 'failType': None, 'errorMessage': None,
                            'orderResult': {**order_result(executed=35505, status='FILLED'), **change}}
                deliver(state, (response, 'CREATE_ORIGINAL'))
                self.assertEqual(len(state.ocr['results']), 1)
                self.assertEqual(state.ocr['status'], 'CANCELING')

    def test_unrelated_cancel_response_remains_rejected(self):
        state = self.make()
        state.account._Account__orderCreationRequest_cancel(SYMBOL)
        response = {'positionSymbol': SYMBOL, 'responseOn': 'CANCELORDER', 'result': False,
                    'failType': 'ORDERNOTFOUND', 'errorMessage': 'Non-Existing Order', 'orderResult': None}
        deliver(state, (response, 'UNRELATED_CANCEL'))
        self.assertEqual(len(state.ocr['results']), 1)
        self.assertEqual(state.ocr['status'], 'CANCELING')

    def test_duplicate_and_decreasing_partial_fill_are_rejected(self):
        state = self.make(quantity=20.0)
        state.account._Account__orderCreationRequest_cancel(SYMBOL)
        response = {'localID': LOCAL, 'positionSymbol': SYMBOL, 'responseOn': 'CREATEORDER',
                    'result': True, 'failType': None, 'errorMessage': None,
                    'orderResult': order_result(quantity=20, executed=10, status='PARTIALLY_FILLED')}
        deliver(state, (response, 'CREATE_ORIGINAL'))
        count = len(state.ocr['results'])
        self.assertEqual(count, 2)
        deliver(state, (response, 'CREATE_ORIGINAL'))
        decreased = deepcopy(response)
        decreased['orderResult']['executedQuantity'] = 9
        deliver(state, (decreased, 'CREATE_ORIGINAL'))
        self.assertEqual(len(state.ocr['results']), count)
        check(state, 10)
        self.assertEqual(state.ocr['executedQuantity'], 10)

    def test_wrong_account_and_unknown_symbol_do_not_enter_fallback(self):
        state = self.make()
        state.account._Account__orderCreationRequest_cancel(SYMBOL)
        response = {'localID': 'OTHER_ACCOUNT', 'positionSymbol': SYMBOL, 'responseOn': 'CREATEORDER',
                    'result': True, 'failType': None, 'errorMessage': None,
                    'orderResult': order_result(executed=35505, status='FILLED')}
        deliver(state, (response, 'CREATE_ORIGINAL'))
        self.assertEqual(len(state.ocr['results']), 1)
        # Another known position is used, so this exercises routing/identity
        # protection rather than the account's existing missing-symbol behavior.
        state.account._Account__positions['OTHERUSDT'] = deepcopy(state.position)
        other = deepcopy(response)
        other.update(localID=LOCAL, positionSymbol='OTHERUSDT')
        other['orderResult']['clientOrderId'] = 'OTHER_CLIENT'
        deliver(state, (other, 'CREATE_ORIGINAL'))
        self.assertEqual(len(state.ocr['results']), 1)

    def test_actual_account_keeps_original_request_id_guard(self):
        state = self.make()
        state.account._Account__accountType = 'ACTUAL'
        state.ocr['dispatchID'] = 'CANCEL_ACTUAL'
        state.ocr['status'] = 'CANCELING'
        state.ocr['virtualCreateDispatchID'] = 'CREATE_ORIGINAL'
        response = {'localID': LOCAL, 'positionSymbol': SYMBOL, 'responseOn': 'CREATEORDER',
                    'result': True, 'failType': None, 'errorMessage': None,
                    'orderResult': order_result(executed=35505, status='FILLED')}
        deliver(state, (response, 'CREATE_ORIGINAL'))
        self.assertEqual(len(state.ocr['results']), 1)
        self.assertEqual(state.ocr['status'], 'CANCELING')

    def test_regeneration_rejects_previous_create_id_and_fill(self):
        state = self.make(quantity=20.0)
        state.account._Account__orderCreationRequest_cancel(SYMBOL)
        response = {'localID': LOCAL, 'positionSymbol': SYMBOL, 'responseOn': 'CREATEORDER',
                    'result': True, 'failType': None, 'errorMessage': None,
                    'orderResult': order_result(quantity=20, executed=10, status='PARTIALLY_FILLED')}
        deliver(state, (response, 'CREATE_ORIGINAL'))
        self.assertIsNotNone(state.ocr.get('virtualFillResult'))
        state.account._Account__orderCreationRequest_regenerate(SYMBOL, 10.0)
        count = len(state.ocr['results'])
        self.assertIsNone(state.ocr.get('virtualCreateDispatchID'))
        self.assertIsNone(state.ocr.get('virtualFillResult'))
        deliver(state, (response, 'CREATE_ORIGINAL'))
        self.assertEqual(len(state.ocr['results']), count)
        self.assertEqual(state.ocr['executedQuantity'], 0)
        self.assertEqual(state.ocr['status'], 'DISPATCHED')

    def test_normal_fill_and_repeated_account_checks(self):
        state = self.make()
        normal_fill(state, repeated_ticks=8)
        self.assertEqual(state.position['quantity'], 35505.0)
        self.assertTrue(state.position['tradeStatus'])
        self.assertIsNone(state.position['_orderCreationRequest'])
        logs = [kwargs['functionParams']['tradeLog'] for _, kwargs in state.storage.calls
                if kwargs.get('functionID') == 'addAccountTradeLog']
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]['logicSource'], 'ENTRY')

    def test_opposite_and_excess_account_quantity_remain_unknown(self):
        for quantity in (-1.0, 35505.001):
            with self.subTest(quantity=quantity):
                state = self.make()
                check(state, quantity)
                self.assertFalse(state.position['tradeStatus'])
                self.assertEqual(state.position['abruptClearingRecords'][-1][1], 'UNKNOWNTRADE')

    @unittest.skipUnless(os.environ.get('ATM_PAPER_CANCEL_PERF') == '1', 'Explicit offline timing opt-in')
    def test_alternating_primary_and_full_path_timings(self):
        batch, rounds = 32, 48
        for scope in ('primary', 'full', 'normal', 'normal_repeated_ticks'):
            samples = {'before': [], 'after': []}
            outcomes = {}
            for round_number in range(rounds+1):
                order = [('before', self.Before), ('after', self.Account)]
                if round_number % 2:
                    order.reverse()
                for label, account_class in order:
                    states = [self.make(account_class) for _ in range(batch)]
                    if scope == 'primary':
                        prepared = [prepare_responses(state) for state in states]
                    started = time.perf_counter_ns()
                    if scope == 'primary':
                        outcomes[label] = receive_and_check(states[0], prepared[0])
                        for state, responses in zip(states[1:], prepared[1:]):
                            receive_and_check(state, responses)
                    elif scope == 'full':
                        outcomes[label] = race(states[0])
                        for state in states[1:]:
                            race(state)
                    else:
                        for state in states:
                            normal_fill(state, repeated_ticks=8 if scope == 'normal_repeated_ticks' else 0)
                    elapsed = (time.perf_counter_ns()-started)/batch
                    if round_number:
                        samples[label].append(elapsed)
            means = {key: statistics.mean(value) for key, value in samples.items()}
            medians = {key: statistics.median(value) for key, value in samples.items()}
            print(json.dumps({'event': 'paper_cancel_offline_timing', 'scope': scope,
                              'batch': batch, 'samples_ns_per_case': samples,
                              'paired_samples': rounds, 'mean_ns_per_case': means,
                              'median_ns_per_case': medians,
                              'after_before_mean_ratio': means['after']/means['before'],
                              'after_before_median_ratio': medians['after']/medians['before'],
                              'paired_after_before_ratios': [after/before for before, after in zip(samples['before'], samples['after'])],
                              'baseline_revision': BASELINE, 'outcomes': outcomes,
                              'scope_note': 'Fixture creation/AST compilation excluded. Primary includes real received cancel/fill delivery, trade checking and retry; full additionally includes initial cancel routing and virtual fill execution. Normal includes fill delivery/check; normal_repeated_ticks adds eight unchanged-quantity checks. External storage/IPC/reporting are in-memory sinks.'}))
