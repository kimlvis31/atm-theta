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
from unittest.mock import patch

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


class ActualIPC(Sink):
    def sendFAR(self, *args, **kwargs):
        self(*args, **kwargs)
        return 'CANCEL_ACTUAL' if kwargs.get('functionID') == 'cancelOrder' else 'CREATE_ACTUAL'


def actual_response(state, response_on='CREATEORDER', executed=None, status='FILLED', result=True):
    return {'localID': LOCAL, 'positionSymbol': SYMBOL, 'responseOn': response_on,
            'result': result, 'failType': None if result else 'APIERROR',
            'errorMessage': None if result else 'Synthetic cancellation failure',
            'orderResult': order_result(side=state.side, quantity=state.quantity,
                                       executed=state.quantity if executed is None else executed,
                                       status=status) if result else None}


def actual_race(state, reverse_responses=False, prepared=None):
    if prepared is None:
        state.account._Account__orderCreationRequest_cancel(SYMBOL)
        prepared = [(actual_response(state, 'CANCELORDER', result=False), 'CANCEL_ACTUAL'),
                    (actual_response(state), 'CREATE_ORIGINAL')]
    for response in reversed(prepared) if reverse_responses else prepared:
        deliver(state, response)
    check(state)
    logs = [kwargs['functionParams']['tradeLog'] for _, kwargs in state.storage.calls
            if kwargs.get('functionID') == 'addAccountTradeLog']
    return {'known_quantity': sum(item['quantity'] for item in logs if item['logicSource'] == 'ENTRY'),
            'unknown_quantity': sum(item['quantity'] for item in logs if item['logicSource'] == 'UNKNOWN'),
            'trade_status': state.position['tradeStatus'],
            'terminated': state.position['_orderCreationRequest'] is None}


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
              'tradeStatus': True, 'accountControlRequest': None,
              'accountControlResult': None, 'tradeStatusClearRequired': False,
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
        cls.actual_baseline_source = subprocess.run(['git', 'show', '33ba47c:'+ACCOUNT_PATH], cwd=ROOT,
                                                     check=True, capture_output=True).stdout.decode('utf-8')
        cls.ActualBefore = load_class(cls.actual_baseline_source, 'Account')
        cls.server_source = (ROOT / 'src/live/core/trading/paper/virtual_server.py').read_text(encoding='utf-8')
        cls.virtual_source = (ROOT / 'src/live/core/trading/paper/account_virtual_server.py').read_text(encoding='utf-8')
        cls.virtual_classes = (load_class(cls.server_source, 'VirtualServer'),
                               load_class(cls.virtual_source, 'VirtualAccount', RandomInputs()))

    def make(self, account_class=None, **kwargs):
        return fixture(account_class or self.Account, self.virtual_classes, **kwargs)

    def make_actual(self, account_class=None, **kwargs):
        state = self.make(account_class, **kwargs)
        state.account._Account__accountType = 'ACTUAL'
        state.account._Account__ipcA = ActualIPC()
        return state

    def test_virtual_crossing_rejection_has_common_numeric_code_for_every_account(self):
        for local_id in (LOCAL, 'ATM_PAPER_04', 'ARBITRARY_ACCOUNT'):
            state = self.make()
            state.virtual._VirtualAccount__localID = local_id
            state.virtual._VirtualAccount__requests['order_creation'].append(dict(
                requestID='SYNTHETIC_CREATE', positionSymbol=SYMBOL,
                orderParams=dict(deepcopy(state.ocr['orderParams']), newClientOrderId=CLIENT)))
            inputs = state.virtual._VirtualAccount__handle_requests_order_creation.__func__.__globals__['random']
            inputs.cancellations = 1
            response, request_id = state.virtual._VirtualAccount__handle_requests_order_creation()[0]
            self.assertEqual(response['failType'], 'ORDERREJECTED')
            self.assertEqual(response['errorCode'], -5022)
            self.assertEqual(request_id, 'SYNTHETIC_CREATE')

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
                    # The first update has no newer snapshot evidence. Read the
                    # existing in-process virtual position on the next update,
                    # just as Account.update does, before retrying cancellation.
                    self.assertFalse(state.account._Account__orderCreationRequest_cancel(SYMBOL))
                    retry_after = state.ocr['_cancelRetryAfter']
                    # Equal wall-clock ticks must remain insufficient evidence.
                    # Advance only this snapshot/retry interval deterministically.
                    for snapshot_time, accepted in ((retry_after, False), (retry_after+0.001, True)):
                        with patch.object(time, 'time', return_value=snapshot_time):
                            started = time.time()
                            snapshot_quantity = state.virtual._VirtualAccount__positions[SYMBOL]['quantity']
                            state.account._Account__orderSnapshot = dict(started=started, completed=time.time(),
                                                                         quantities={SYMBOL: snapshot_quantity})
                            self.assertEqual(state.account._Account__orderCreationRequest_cancel(SYMBOL), accepted)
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

    def test_actual_cancel_fill_race_is_reproduced_before_and_fixed_after(self):
        with patch('socket.socket', side_effect=AssertionError('Network forbidden')):
            before = actual_race(self.make_actual(self.ActualBefore))
            self.assertEqual(before['known_quantity'], 0)
            self.assertFalse(before['terminated'])
            print(json.dumps({'event': 'actual_cancel_baseline_reproduction', 'revision': '33ba47c',
                              'source_sha256': hashlib.sha256(self.actual_baseline_source.encode()).hexdigest(),
                              **before}))
            for side, quantity in [('BUY', 35505.0), ('SELL', 17.125), ('BUY', 0.001)]:
                for reverse in (False, True):
                    with self.subTest(side=side, quantity=quantity, reverse=reverse):
                        after = actual_race(self.make_actual(side=side, quantity=quantity), reverse)
                        self.assertEqual(after, {'known_quantity': quantity, 'unknown_quantity': 0,
                                                 'trade_status': True, 'terminated': True})

    def test_actual_partial_fill_rejects_stale_and_unrelated_responses(self):
        with patch('socket.socket', side_effect=AssertionError('Network forbidden')):
            state = self.make_actual(quantity=20.0)
            state.account._Account__orderCreationRequest_cancel(SYMBOL)
            partial = actual_response(state, executed=10, status='PARTIALLY_FILLED')
            deliver(state, (partial, 'CREATE_ORIGINAL'))
            count = len(state.ocr['results'])
            for executed, status in [(10, 'PARTIALLY_FILLED'), (9, 'PARTIALLY_FILLED'), (0, 'NEW')]:
                deliver(state, (actual_response(state, executed=executed, status=status), None))
            unrelated = actual_response(state)
            unrelated['orderResult']['clientOrderId'] = 'OLD_ORDER'
            deliver(state, (unrelated, None))
            deliver(state, (actual_response(state, 'CANCELORDER', executed=9, status='CANCELED'), 'CANCEL_ACTUAL'))
            self.assertEqual(len(state.ocr['results']), count)
            self.assertEqual(state.ocr['status'], 'CANCELING')
            deliver(state, (actual_response(state, 'CANCELORDER', executed=10, status='CANCELED'), 'CANCEL_ACTUAL'))
            check(state, 10)
            self.assertEqual(state.position['quantity'], 10)
            self.assertTrue(state.position['tradeStatus'])
            self.assertIsNone(state.position['_orderCreationRequest'])

    def test_actual_regeneration_rejects_previous_order_with_unsolicited_id(self):
        with patch('socket.socket', side_effect=AssertionError('Network forbidden')):
            state = self.make_actual(quantity=20)
            state.account._Account__orderCreationRequest_cancel(SYMBOL)
            old = actual_response(state, executed=10, status='PARTIALLY_FILLED')
            deliver(state, (old, 'CREATE_ORIGINAL'))
            state.account._Account__orderCreationRequest_regenerate(SYMBOL, 10)
            count = len(state.ocr['results'])
            deliver(state, (old, None))
            self.assertEqual(len(state.ocr['results']), count)
            self.assertIsNone(state.ocr.get('createDispatchID'))
            self.assertIsNone(state.ocr.get('fillResult'))
            self.assertEqual(state.ocr['status'], 'DISPATCHED')

    def test_actual_pending_cancel_waits_for_terminal_create_response(self):
        with patch('socket.socket', side_effect=AssertionError('Network forbidden')):
            for executed, status in [(0, 'CANCELED'), (0, 'REJECTED'), (10, 'EXPIRED'), (20, 'FILLED')]:
                with self.subTest(executed=executed, status=status):
                    state = self.make_actual(quantity=20)
                    state.account._Account__orderCreationRequest_cancel(SYMBOL)
                    pending = actual_response(state, 'CANCELORDER', result=False)
                    pending['failType'] = 'ORDERSTATUSPENDING'
                    deliver(state, (pending, 'CANCEL_ACTUAL'))
                    for _ in range(3):
                        check(state, 0)
                    self.assertEqual(state.ocr['status'], 'CANCELING')
                    self.assertEqual(len([kwargs for _, kwargs in state.account._Account__ipcA.calls
                                          if kwargs.get('functionID') == 'cancelOrder']), 1)
                    deliver(state, (actual_response(state, executed=executed, status=status), 'CREATE_ORIGINAL'))
                    check(state, executed)
                    self.assertEqual(state.position['quantity'], executed)
                    self.assertTrue(state.position['tradeStatus'])
                    self.assertIsNone(state.position['_orderCreationRequest'])

    def test_actual_pending_cancel_open_confirmation_restores_resting_once(self):
        with patch('socket.socket', side_effect=AssertionError('Network forbidden')):
            for executed, status in [(0, 'NEW'), (10, 'PARTIALLY_FILLED')]:
                state = self.make_actual(quantity=20)
                if executed:
                    deliver(state, (actual_response(state, executed=executed, status=status), 'CREATE_ORIGINAL'))
                    check(state, executed)
                state.account._Account__orderCreationRequest_cancel(SYMBOL)
                pending = actual_response(state, 'CANCELORDER', result=False)
                pending['failType'] = 'ORDERSTATUSPENDING'
                deliver(state, (pending, 'CANCEL_ACTUAL'))
                deliver(state, (actual_response(state, executed=executed, status=status), 'CREATE_ORIGINAL'))
                check(state, executed)
                self.assertEqual(state.ocr['status'], 'RESTING')
                self.assertEqual(state.ocr['dispatchID'], 'CREATE_ORIGINAL')
                self.assertFalse(state.ocr['orderStatusPending'])
                logs = [kwargs['functionParams']['tradeLog'] for _, kwargs in state.storage.calls
                        if kwargs.get('functionID') == 'addAccountTradeLog']
                self.assertEqual(sum(log['quantity'] for log in logs), executed)
                unknown = actual_response(state, result=False)
                unknown['failType'] = 'ORDERSTATEUNKNOWN'
                deliver(state, (unknown, 'CREATE_ORIGINAL'))
                check(state, executed)
                self.assertIsNone(state.position['_orderCreationRequest'])

    def test_actual_create_pending_cancel_does_not_settle_or_lose_partial_fill(self):
        with patch('socket.socket', side_effect=AssertionError('Network forbidden')):
            state = self.make_actual(quantity=20)
            state.account._Account__orderCreationRequest_cancel(SYMBOL)
            deliver(state, (actual_response(state, executed=10, status='PARTIALLY_FILLED'), 'CREATE_ORIGINAL'))
            deliver(state, (actual_response(state, executed=10, status='PENDING_CANCEL'), 'CREATE_ORIGINAL'))
            self.assertEqual(state.ocr['status'], 'CANCELING')
            unknown = actual_response(state, result=False)
            unknown['failType'] = 'ORDERSTATEUNKNOWN'
            deliver(state, (unknown, 'CREATE_ORIGINAL'))
            check(state, 10)
            logs = [kwargs['functionParams']['tradeLog'] for _, kwargs in state.storage.calls
                    if kwargs.get('functionID') == 'addAccountTradeLog']
            self.assertEqual(sum(log['quantity'] for log in logs), 10)
            self.assertEqual({log['logicSource'] for log in logs}, {'ENTRY'})
            self.assertIsNone(state.position['_orderCreationRequest'])

    def test_actual_unknown_cancel_state_does_not_retry(self):
        with patch('socket.socket', side_effect=AssertionError('Network forbidden')):
            state = self.make_actual(quantity=20)
            state.account._Account__orderCreationRequest_cancel(SYMBOL)
            unknown = actual_response(state, 'CANCELORDER', result=False)
            unknown['failType'] = 'ORDERSTATEUNKNOWN'
            deliver(state, (unknown, 'CANCEL_ACTUAL'))
            check(state, 0)
            self.assertIsNone(state.position['_orderCreationRequest'])
            self.assertEqual(len([kwargs for _, kwargs in state.account._Account__ipcA.calls
                                  if kwargs.get('functionID') in ('cancelOrder', 'createOrder')]), 1)

    def test_actual_cancel_closes_only_matching_create_callback_including_zero(self):
        with patch('socket.socket', side_effect=AssertionError('Network forbidden')):
            for closed_id in (None, 'OTHER', 0):
                state = self.make_actual(quantity=20)
                state.ocr['dispatchID'] = 0
                state.account._Account__orderCreationRequest_cancel(SYMBOL)
                response = actual_response(state, 'CANCELORDER', executed=0, status='CANCELED')
                response['closedCreateRequestID'] = closed_id
                deliver(state, (response, 'CANCEL_ACTUAL'))
                released = [args for args, kwargs in state.account._Account__ipcA.calls
                            if args and isinstance(args[0], (int, str))]
                self.assertEqual(released, [(0,)] if closed_id == 0 else [])

    @unittest.skipUnless(os.environ.get('ATM_PAPER_CANCEL_PERF') == '1', 'Explicit offline timing opt-in')
    def test_actual_alternating_primary_and_full_path_timings(self):
        batch, rounds = 16, 24
        with patch('socket.socket', side_effect=AssertionError('Network forbidden')):
            for scope in ('primary', 'full', 'normal', 'normal_repeated_ticks'):
                samples, outcomes = {'before': [], 'after': []}, {}
                for round_number in range(rounds+1):
                    order = [('before', self.ActualBefore), ('after', self.Account)]
                    if round_number % 2:
                        order.reverse()
                    for label, account_class in order:
                        states = [self.make_actual(account_class) for _ in range(batch)]
                        prepared = []
                        if scope == 'primary':
                            for state in states:
                                state.account._Account__orderCreationRequest_cancel(SYMBOL)
                                prepared.append([(actual_response(state, 'CANCELORDER', result=False), 'CANCEL_ACTUAL'),
                                                 (actual_response(state), 'CREATE_ORIGINAL')])
                        started = time.perf_counter_ns()
                        for index, state in enumerate(states):
                            if scope in ('primary', 'full'):
                                outcomes[label] = actual_race(state, prepared=prepared[index] if prepared else None)
                            else:
                                normal_fill(state, repeated_ticks=8 if scope == 'normal_repeated_ticks' else 0)
                        elapsed = (time.perf_counter_ns()-started)/batch
                        if round_number:
                            samples[label].append(elapsed)
                means = {key: statistics.mean(value) for key, value in samples.items()}
                medians = {key: statistics.median(value) for key, value in samples.items()}
                print(json.dumps({'event': 'actual_cancel_offline_timing', 'scope': scope,
                                  'baseline_revision': '33ba47c', 'batch': batch, 'paired_samples': rounds,
                                  'samples_ns_per_case': samples, 'mean_ns_per_case': means,
                                  'median_ns_per_case': medians,
                                  'after_before_mean_ratio': means['after']/means['before'],
                                  'after_before_median_ratio': medians['after']/medians['before'], 'outcomes': outcomes,
                                  'scope_note': 'Network blocked. Actual account routing with synthetic normalized Binance replies; IPC/storage are sinks. Primary excludes initial cancel dispatch; full includes it. Fixture/compilation excluded.'}))

    def test_regeneration_rejects_previous_create_id_and_fill(self):
        state = self.make(quantity=20.0)
        state.account._Account__orderCreationRequest_cancel(SYMBOL)
        response = {'localID': LOCAL, 'positionSymbol': SYMBOL, 'responseOn': 'CREATEORDER',
                    'result': True, 'failType': None, 'errorMessage': None,
                    'orderResult': order_result(quantity=20, executed=10, status='PARTIALLY_FILLED')}
        deliver(state, (response, 'CREATE_ORIGINAL'))
        self.assertIsNotNone(state.ocr.get('fillResult'))
        state.account._Account__orderCreationRequest_regenerate(SYMBOL, 10.0)
        count = len(state.ocr['results'])
        self.assertIsNone(state.ocr.get('createDispatchID'))
        self.assertIsNone(state.ocr.get('fillResult'))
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
