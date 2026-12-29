"""Offline master trade switch regression tests using unchanged production classes.

Run only through tests/run_tests.py test_master_trade_orders. Constructors,
services and credentials are never used; sockets are blocked during every test.
"""
import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
import math
from pathlib import Path
import time
import types
import unittest
from unittest.mock import Mock, call, patch

from live.core.cli.aaf import safeActivationError
from live.core import paper_timing


ROOT = Path(__file__).resolve().parents[2]
LOCAL = 'OFFLINE_MASTER'
SYMBOL = 'OFFLINEUSDT'
ACCOUNT_SOURCE = 'src/live/core/trading/accounts/account.py'
ACCOUNTS_SOURCE = 'src/live/core/trading/accounts/accounts.py'
EXCHANGE_SOURCE = 'src/live/core/exchange/binance_api.py'


class APIError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(str(code))


def production_class(path, name, **extra):
    """Compile the entire class as written, without importing startup owners."""
    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    definition = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == name)
    namespace = {'time': time, 'math': math, 'deque': deque,
                 'lru_cache': lru_cache, 'safeActivationError': safeActivationError,
                 'paper_timing': paper_timing,
                 'binance': types.SimpleNamespace(
                     exceptions=types.SimpleNamespace(BinanceAPIException=APIError))}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        namespace[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        if target.id == '_ACCOUNT_CONTROL_TIMEOUT_NS':
                            namespace[target.id] = eval(compile(ast.Expression(node.value), path, 'eval'), {'int': int})
    namespace.update(extra)
    helpers = []
    if name == 'BinanceAPIManager':
        from test_live_order_reconciliation import exchange_support
        helpers = exchange_support(tree, namespace)
    exec(compile(ast.Module(body=helpers+[definition], type_ignores=[]), str(ROOT / path), 'exec'), namespace)
    return namespace[name]


class IPC:
    def __init__(self):
        self.requests = []
        self.edits = []
        self.responses = []
        self.cancelled = []
        self.removals = []

    def sendFAR(self, **kwargs):
        request = dict(kwargs, dispatchID='OFFLINE_%d' % (len(self.requests) + 1))
        self.requests.append(request)
        return request['dispatchID']

    def sendPRDEDIT(self, **kwargs):
        self.edits.append(kwargs)

    def sendFARR(self, **kwargs):
        self.responses.append(kwargs)

    def sendPRDREMOVE(self, **kwargs):
        self.removals.append(kwargs)

    def cancelFAR(self, request_id):
        self.cancelled.append(request_id)

    def requesterMatches(self, requester, expected, **kwargs):
        return requester == expected

    def matching(self, function):
        return [request for request in self.requests if request['functionID'] == function]

    def respond(self, request, result, responder='BINANCEAPI', request_id=None):
        request['farrHandler'](responder, request_id or request['dispatchID'], result)


def exchange_fixture(cls):
    manager = cls.__new__(cls)
    client = Mock()
    client.futures_get_open_orders.return_value = []
    client.futures_cancel_order.side_effect = lambda **kwargs: dict(
        open_order(kwargs['origClientOrderId'], kwargs['symbol']), status='CANCELED')
    client.futures_get_order.return_value = dict(open_order('ATMTHETA_TRACKED'),
                                                status='PENDING_CANCEL', side='BUY', type='LIMIT')
    values = {'connection_serverAvailable': True,
              'binance_client_users': {LOCAL: {'accountInstance': client}},
              'binance_activatedAccounts_LocalIDs': {LOCAL},
              'binance_activatedAccounts_maxActivation': 10,
              'binance_createdOrders': {},
              'binance_activatedAccounts_dataReadRequest': False,
              'checkAPIRateLimit': Mock(return_value=True),
              'computeActivatedAccountsDataReadInterval': Mock(),
              'logger': Mock()}
    for key, value in values.items():
        setattr(manager, '_BinanceAPIManager__' + key, value)
    manager.ipcA = IPC()
    manager.enableAccountShadow = Mock(return_value=True)
    return manager, client


def cancel_all(manager, requester='TRADEMANAGER', local_id=LOCAL):
    return manager._BinanceAPIManager__far_cancelATMOpenOrders(requester, 'CANCEL_ALL', local_id)


def open_order(client_id='ATMTHETA_OFFLINE', symbol=SYMBOL):
    return {'clientOrderId': client_id, 'symbol': symbol, 'orderId': 42,
            'status': 'NEW', 'origQty': '1', 'executedQty': '0',
            'type': 'LIMIT', 'side': 'BUY'}


def tracked_order():
    return {'localID': LOCAL, 'IPCRID': 'EXISTING_CREATE', 'positionSymbol': SYMBOL,
            'lastCheckTime': 0, 'lastExecutedQuantity': 0.0,
            'nCheckFails': 0, 'unconfirmed': False}


def account_fixture(cls, trade_status=False, account_type='ACTUAL', status='ACTIVE'):
    account = cls.__new__(cls)
    position = {'_tradeHandlers': deque(), '_orderCreationRequest': None,
                '_marginTypeControlRequest': None, '_leverageControlRequest': None,
                'precisions': {'quantity': 3, 'price': 2, 'quote': 8},
                'quantity': 1, 'tradeStatus': True, 'tradable': True,
                'tradeConfigurationCode': 'OFFLINE_CONFIG',
                'abruptClearingRecords': {}, 'quoteAsset': 'USDT'}
    values = {'localID': LOCAL, 'buid': 'OFFLINE_UID', 'accountType': account_type,
              'status': status, 'tradeStatus': trade_status,
              'positions': {SYMBOL: position, 'OTHERUSDT': deepcopy(position)},
              'assets': {}, 'currencies': {}, 'tradeConfigurations_loaded': {},
              'ipcA': IPC(), 'accountStorage': Mock(), 'virtualServer': Mock(),
              'accountControlRequest': None, 'accountControlResult': None,
              'tradeStatusClearRequired': False,
              'binanceInstanceGeneration_rID': None,
              'binanceInstanceGeneration_result': None, 'logger': Mock(),
              'unregisterPositionFromCurrencyAnalysis': Mock(),
              'unregisterPositionTradeConfiguration': Mock()}
    for key, value in values.items():
        setattr(account, '_Account__' + key, value)
    account.verifyPassword = lambda password: password == 'offline'
    return account


def account_ipc(account):
    return account._Account__ipcA


def complete_control(account, result=None, request=None):
    request = request or account_ipc(account).matching('cancelATMOpenOrders')[-1]
    account_ipc(account).respond(request, result or {'result': True, 'failType': None})
    account.processAccountControl()
    return account.getAccountControlResult()


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.network = patch('socket.socket', side_effect=AssertionError('Network forbidden in offline regression'))
        self.network.start()
        self.addCleanup(self.network.stop)
        connection = patch('socket.create_connection', side_effect=AssertionError('Network forbidden in offline regression'))
        connection.start()
        self.addCleanup(connection.stop)


class MasterTradeExchangeTests(OfflineTests):
    @classmethod
    def setUpClass(cls):
        cls.exchange = production_class(EXCHANGE_SOURCE, 'BinanceAPIManager')

    def test_all_symbols_only_atm_prefix_and_exact_budget(self):
        manager, client = exchange_fixture(self.exchange)
        client.futures_get_open_orders.return_value = [
            open_order('ATMTHETA_ONE', 'AAAUSDT'), open_order('MANUAL', 'AAAUSDT'),
            open_order('ATMTHETA_TWO', 'BBBUSDT'), open_order('atmtheta_lower', 'CCCUSDT')]
        result = cancel_all(manager)
        self.assertTrue(result['result'])
        self.assertIsNone(result['failType'])
        client.futures_cancel_order.assert_has_calls([
            call(symbol='AAAUSDT', origClientOrderId='ATMTHETA_ONE'),
            call(symbol='BBBUSDT', origClientOrderId='ATMTHETA_TWO')])
        self.assertEqual(client.futures_cancel_order.call_count, 2)
        budget = manager._BinanceAPIManager__checkAPIRateLimit.call_args_list
        self.assertEqual([entry.kwargs['weight'] for entry in budget], [40, 1, 1])
        self.assertTrue(all(entry.kwargs['apply'] for entry in budget))

    def test_invalid_requests_and_disconnected_accounts_never_query(self):
        cases = (('requester', 'INVALIDREQUESTER'), ('server', 'SERVERUNAVAILABLE'),
                 ('missing', 'LOCALIDNOTFOUND'), ('inactive', 'ACCOUNTNOTACTIVATED'))
        for cause, fail_type in cases:
            with self.subTest(cause=cause):
                manager, client = exchange_fixture(self.exchange)
                if cause == 'server': manager._BinanceAPIManager__connection_serverAvailable = False
                if cause == 'missing': manager._BinanceAPIManager__binance_client_users.clear()
                if cause == 'inactive': manager._BinanceAPIManager__binance_activatedAccounts_LocalIDs.clear()
                result = cancel_all(manager, requester='GUI' if cause == 'requester' else 'TRADEMANAGER')
                self.assertFalse(result['result'])
                self.assertEqual(result['failType'], fail_type)
                client.futures_get_open_orders.assert_not_called()
                client.futures_cancel_order.assert_not_called()

    def test_budget_denial_stops_before_network_boundary(self):
        manager, client = exchange_fixture(self.exchange)
        manager._BinanceAPIManager__checkAPIRateLimit.return_value = False
        self.assertEqual(cancel_all(manager)['failType'], 'APIRATELIMITREACHED')
        client.futures_get_open_orders.assert_not_called()
        client.futures_cancel_order.assert_not_called()

    def test_fetch_failure_and_malformed_result_never_report_success(self):
        for response in (OSError('offline fetch'), None, {}, 'bad', [None], [{'symbol': SYMBOL}]):
            with self.subTest(response=response):
                manager, client = exchange_fixture(self.exchange)
                if isinstance(response, Exception):
                    client.futures_get_open_orders.side_effect = response
                else:
                    client.futures_get_open_orders.return_value = response
                self.assertFalse(cancel_all(manager)['result'])
                client.futures_cancel_order.assert_not_called()

    def test_partial_failure_preserves_account_and_retry_is_possible(self):
        for failure in (APIError(-1000), OSError('offline cancel')):
            with self.subTest(failure=type(failure).__name__):
                manager, client = exchange_fixture(self.exchange)
                client.futures_get_open_orders.return_value = [open_order()]
                client.futures_cancel_order.side_effect = failure
                self.assertFalse(cancel_all(manager)['result'])
                self.assertIs(manager._BinanceAPIManager__binance_client_users[LOCAL]['accountInstance'], client)
                self.assertIn(LOCAL, manager._BinanceAPIManager__binance_activatedAccounts_LocalIDs)
                client.futures_cancel_order.side_effect = lambda **kwargs: dict(
                    open_order(kwargs['origClientOrderId'], kwargs['symbol']), status='CANCELED')
                self.assertTrue(cancel_all(manager)['result'])

    def test_cancel_budget_denial_never_cancels_and_keeps_connection(self):
        manager, client = exchange_fixture(self.exchange)
        client.futures_get_open_orders.return_value = [open_order()]
        manager._BinanceAPIManager__checkAPIRateLimit.side_effect = [True, False]
        self.assertFalse(cancel_all(manager)['result'])
        client.futures_cancel_order.assert_not_called()
        self.assertIn(LOCAL, manager._BinanceAPIManager__binance_client_users)

    def test_tracked_order_blocks_success_until_existing_completion_finishes(self):
        manager, client = exchange_fixture(self.exchange)
        tracker = tracked_order()
        manager._BinanceAPIManager__binance_createdOrders[(LOCAL, 'ATMTHETA_TRACKED')] = tracker
        result = cancel_all(manager)
        self.assertFalse(result['result'])
        self.assertEqual(result['failType'], 'ORDERSTATUSPENDING')
        self.assertIs(manager._BinanceAPIManager__binance_createdOrders[(LOCAL, 'ATMTHETA_TRACKED')], tracker)
        self.assertFalse(manager.ipcA.responses)
        client.futures_get_order.return_value = dict(open_order('ATMTHETA_TRACKED'),
            status='CANCELED', executedQty='0.4', avgPrice='101')
        self.assertTrue(cancel_all(manager)['result'])
        self.assertFalse(manager._BinanceAPIManager__binance_createdOrders)
        self.assertEqual(len(manager.ipcA.responses), 1)
        final = manager.ipcA.responses[0]
        self.assertEqual(final['requestID'], 'EXISTING_CREATE')
        self.assertTrue(final['complete'])
        self.assertEqual(final['functionResult']['responseOn'], 'CREATEORDER')
        self.assertEqual(final['functionResult']['orderResult']['executedQuantity'], 0.4)
        self.assertEqual(final['functionResult']['orderResult']['averagePrice'], 101)

    def test_cancel_rejects_tracker_for_different_symbol_before_any_cancellation(self):
        manager, client = exchange_fixture(self.exchange)
        client_id = 'ATMTHETA_TRACKED'
        tracker = tracked_order()
        tracker['positionSymbol'] = 'OTHERUSDT'
        trackers = manager._BinanceAPIManager__binance_createdOrders
        trackers[(LOCAL, client_id)] = tracker
        client.futures_get_open_orders.return_value = [
            open_order('ATMTHETA_UNTRACKED'), open_order(client_id)]
        result = manager._BinanceAPIManager__cancelATMOpenOrders(client, LOCAL)
        self.assertEqual(result, (False, 'ORDERIDENTITYMISMATCH'))
        client.futures_cancel_order.assert_not_called()
        self.assertIs(trackers[(LOCAL, client_id)], tracker)

    def test_remove_created_orders_preserves_other_account_with_same_client_id(self):
        manager, client = exchange_fixture(self.exchange)
        client_id = 'ATMTHETA_TRACKED'
        other_tracker = {'localID': 'OTHER_ACCOUNT'}
        trackers = manager._BinanceAPIManager__binance_createdOrders
        trackers[(LOCAL, client_id)] = tracked_order()
        trackers[('OTHER_ACCOUNT', client_id)] = other_tracker
        manager._BinanceAPIManager__removeCreatedOrders(LOCAL)
        self.assertNotIn((LOCAL, client_id), trackers)
        self.assertIs(trackers[('OTHER_ACCOUNT', client_id)], other_tracker)
        client.futures_cancel_order.assert_not_called()

    def test_other_account_tracker_does_not_block_or_get_removed(self):
        manager, client = exchange_fixture(self.exchange)
        tracker = {'localID': 'OTHER_ACCOUNT'}
        manager._BinanceAPIManager__binance_createdOrders[('OTHER_ACCOUNT', 'OTHER')] = tracker
        self.assertTrue(cancel_all(manager)['result'])
        self.assertIs(manager._BinanceAPIManager__binance_createdOrders[('OTHER_ACCOUNT', 'OTHER')], tracker)

    def test_account_generation_and_removal_do_not_cancel_orders(self):
        manager, existing = exchange_fixture(self.exchange)
        new_client = Mock()
        new_client.get_account.return_value = {'uid': 'OFFLINE_UID'}
        new_client.get_account_api_permissions.return_value = {'enableFutures': True}
        namespace = manager._BinanceAPIManager__far_generateAccountInstance.__globals__
        with patch.object(namespace['binance'], 'Client', create=True, return_value=new_client):
            result = manager._BinanceAPIManager__far_generateAccountInstance(
                'TRADEMANAGER', 'GENERATE', LOCAL, 'OFFLINE_UID', 'OFFLINE_KEY', 'OFFLINE_SECRET')
        self.assertTrue(result['result'])
        manager.enableAccountShadow.assert_any_call(LOCAL, enabled=True)
        new_client.futures_get_open_orders.assert_not_called()
        new_client.futures_cancel_order.assert_not_called()
        manager._BinanceAPIManager__far_removeAccountInstance('TRADEMANAGER', localID=LOCAL)
        manager.enableAccountShadow.assert_called_with(LOCAL, enabled=False)
        new_client.futures_get_open_orders.assert_not_called()
        new_client.futures_cancel_order.assert_not_called()
        self.assertNotIn(LOCAL, manager._BinanceAPIManager__binance_client_users)

    def test_uncertain_cancel_responses_and_unknown_untracked_order_fail(self):
        for response in ({'status': 'CANCELED'}, dict(open_order(), status='PENDING_CANCEL'),
                         dict(open_order(), clientOrderId='WRONG', status='CANCELED'),
                         dict(open_order(), status='CANCELED', executedQty='nan'), APIError(-2011)):
            with self.subTest(response=response):
                manager, client = exchange_fixture(self.exchange)
                client.futures_get_open_orders.return_value = [open_order()]
                client.futures_cancel_order.side_effect = response if isinstance(response, Exception) else None
                client.futures_cancel_order.return_value = response
                self.assertFalse(cancel_all(manager)['result'])
                self.assertIn(LOCAL, manager._BinanceAPIManager__binance_client_users)

    def test_removal_retains_connection_while_an_order_is_tracked(self):
        manager, client = exchange_fixture(self.exchange)
        tracker = tracked_order()
        manager._BinanceAPIManager__binance_createdOrders[(LOCAL, 'ATMTHETA_TRACKED')] = tracker
        result = manager._BinanceAPIManager__far_removeAccountInstance('TRADEMANAGER', localID=LOCAL)
        self.assertFalse(result['result'])
        self.assertEqual(result['failType'], 'ORDERSTATUSPENDING')
        self.assertIn(LOCAL, manager._BinanceAPIManager__binance_client_users)
        self.assertIs(manager._BinanceAPIManager__binance_createdOrders[(LOCAL, 'ATMTHETA_TRACKED')], tracker)
        client.futures_get_open_orders.assert_not_called()
        client.futures_cancel_order.assert_not_called()


class MasterTradeAccountTests(OfflineTests):
    @classmethod
    def setUpClass(cls):
        cls.account = production_class(ACCOUNT_SOURCE, 'Account')

    def assert_pending(self, account, result, status):
        self.assertTrue(result['result'])
        self.assertTrue(result['pending'])
        self.assertIs(account._Account__tradeStatus, status)
        requests = account_ipc(account).matching('cancelATMOpenOrders')
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]['targetProcess'], 'BINANCEAPI')
        self.assertEqual(requests[0]['functionParams'], {'localID': LOCAL})
        self.assertIsNotNone(requests[0]['farrHandler'])
        return requests[0]

    def test_on_waits_for_cancellation_confirmation(self):
        account = account_fixture(self.account)
        self.assert_pending(account, account.setAccountTradeStatus('offline', True), False)
        self.assertIsNone(account.getAccountControlResult())
        result = complete_control(account)
        self.assertTrue(result['result'])
        self.assertIs(account._Account__tradeStatus, True)
        self.assertIsNone(account.getAccountControlResult())
        self.assertFalse(account_ipc(account).matching('removeAccountInstance'))

    def test_off_stops_immediately_then_waits_for_confirmation(self):
        account = account_fixture(self.account, trade_status=True)
        self.assert_pending(account, account.setAccountTradeStatus('offline', False), False)
        self.assertIsNone(account.getAccountControlResult())
        self.assertTrue(complete_control(account)['result'])
        self.assertIs(account._Account__tradeStatus, False)

    def test_same_status_does_not_cancel(self):
        for status in (False, True):
            with self.subTest(status=status):
                account = account_fixture(self.account, trade_status=status)
                account.setAccountTradeStatus('offline', status)
                self.assertFalse(account_ipc(account).matching('cancelATMOpenOrders'))
                self.assertIs(account._Account__tradeStatus, status)

    def test_failure_keeps_off_connection_and_allows_retry(self):
        for initial, desired in ((False, True), (True, False)):
            for failure in ('APIRATELIMITREACHED', 'SERVERUNAVAILABLE', 'CANCELORDERFAILED', 'ORDERSTATUSPENDING'):
                with self.subTest(initial=initial, desired=desired, failure=failure):
                    account = account_fixture(self.account, trade_status=initial)
                    self.assert_pending(account, account.setAccountTradeStatus('offline', desired), False)
                    result = complete_control(account, {'result': False, 'failType': failure})
                    self.assertFalse(result['result'])
                    self.assertIs(account._Account__tradeStatus, False)
                    self.assertEqual(account._Account__status, 'ACTIVE')
                    self.assertFalse(account_ipc(account).matching('removeAccountInstance'))
                    retry = account.setAccountTradeStatus('offline', desired)
                    self.assertTrue(retry['pending'])
                    self.assertEqual(len(account_ipc(account).matching('cancelATMOpenOrders')), 2)
                    self.assertTrue(complete_control(account)['result'])
                    self.assertIs(account._Account__tradeStatus, desired)

    def test_bad_password_invalid_boolean_and_inactive_on_never_cancel(self):
        cases = (('wrong', True, 'ACTIVE'), ('offline', 'ON', 'ACTIVE'),
                 ('offline', 1, 'ACTIVE'), ('offline', None, 'ACTIVE'),
                 ('offline', True, 'INACTIVE'))
        for password, desired, status in cases:
            with self.subTest(password=password, desired=desired, status=status):
                account = account_fixture(self.account, status=status)
                result = account.setAccountTradeStatus(password, desired)
                self.assertFalse(result['result'])
                self.assertFalse(account_ipc(account).matching('cancelATMOpenOrders'))
                self.assertIs(account._Account__tradeStatus, False)

    def test_wrong_responder_wrong_id_and_duplicate_response_do_not_complete_twice(self):
        account = account_fixture(self.account)
        request = self.assert_pending(account, account.setAccountTradeStatus('offline', True), False)
        ipc = account_ipc(account)
        ipc.respond(request, {'result': True}, responder='GUI')
        ipc.respond(request, {'result': True}, request_id='UNRELATED_REQUEST')
        account.processAccountControl()
        self.assertIsNone(account.getAccountControlResult())
        self.assertIs(account._Account__tradeStatus, False)
        self.assertTrue(complete_control(account, request=request)['result'])
        edits = len(ipc.edits)
        ipc.respond(request, {'result': True})
        account.processAccountControl()
        self.assertIsNone(account.getAccountControlResult())
        self.assertEqual(len(ipc.edits), edits)

    def test_duplicate_pending_request_does_not_dispatch_again(self):
        account = account_fixture(self.account)
        self.assert_pending(account, account.setAccountTradeStatus('offline', True), False)
        self.assertFalse(account.setAccountTradeStatus('offline', True)['result'])
        self.assertTrue(account.setAccountTradeStatus('offline', False)['superseded'])
        self.assertEqual(len(account_ipc(account).matching('cancelATMOpenOrders')), 1)
        self.assertTrue(complete_control(account)['result'])
        self.assertIs(account._Account__tradeStatus, False)

    def test_late_failed_attempt_response_cannot_enable_or_finish_retry(self):
        account = account_fixture(self.account)
        old = self.assert_pending(account, account.setAccountTradeStatus('offline', True), False)
        self.assertFalse(complete_control(account, {'result': False, 'failType': 'CANCELORDERFAILED'})['result'])
        self.assertTrue(account.setAccountTradeStatus('offline', True)['pending'])
        account_ipc(account).respond(old, {'result': True})
        account.processAccountControl()
        self.assertIs(account._Account__tradeStatus, False)
        self.assertIsNone(account.getAccountControlResult())
        self.assertTrue(complete_control(account)['result'])
        self.assertIs(account._Account__tradeStatus, True)

    def test_deactivate_and_remove_from_on_wait_before_disconnect(self):
        for action in ('deactivate', 'remove'):
            with self.subTest(action=action):
                account = account_fixture(self.account, trade_status=True)
                self.assert_pending(account, getattr(account, action)('offline'), False)
                ipc = account_ipc(account)
                self.assertFalse(ipc.matching('removeAccountInstance'))
                self.assertEqual(account._Account__status, 'ACTIVE')
                account._Account__accountStorage.queueWrite.assert_not_called()
                result = complete_control(account)
                # Connection removal can itself require an acknowledged response.
                removals = ipc.matching('removeAccountInstance')
                self.assertEqual(len(removals), 1)
                if result is None:
                    ipc.respond(removals[0], {'result': True, 'failType': None})
                    account.processAccountControl()
                    result = account.getAccountControlResult()
                self.assertTrue(result['result'])
                self.assertIs(account._Account__tradeStatus, False)
                if action == 'deactivate':
                    self.assertEqual(account._Account__status, 'INACTIVE')
                else:
                    account._Account__accountStorage.queueWrite.assert_called()

    def test_deactivate_and_remove_failure_keep_active_connection_for_retry(self):
        for action in ('deactivate', 'remove'):
            with self.subTest(action=action):
                account = account_fixture(self.account, trade_status=True)
                self.assert_pending(account, getattr(account, action)('offline'), False)
                result = complete_control(account, {'result': False, 'failType': 'CANCELORDERFAILED'})
                self.assertFalse(result['result'])
                self.assertEqual(account._Account__status, 'ACTIVE')
                self.assertIs(account._Account__tradeStatus, False)
                self.assertFalse(account_ipc(account).matching('removeAccountInstance'))
                account._Account__accountStorage.queueWrite.assert_not_called()
                self.assertTrue(getattr(account, action)('offline')['pending'])
                self.assertEqual(len(account_ipc(account).matching('cancelATMOpenOrders')), 2)

    def test_deactivate_and_remove_already_off_skip_cancellation(self):
        for action in ('deactivate', 'remove'):
            with self.subTest(action=action):
                account = account_fixture(self.account)
                result = getattr(account, action)('offline')
                self.assertTrue(result['result'])
                self.assertFalse(account_ipc(account).matching('cancelATMOpenOrders'))
                account.processAccountControl()
                self.assertEqual(len(account_ipc(account).matching('removeAccountInstance')), 1)

    def test_activation_never_cancels_or_claims_outstanding_order_was_cancelled(self):
        account = account_fixture(self.account, status='INACTIVE')
        old = {'clientOrderID': 'ATMTHETA_EXISTING', 'status': 'RESTING'}
        position = account._Account__positions[SYMBOL]
        position['_orderCreationRequest'] = old
        self.assertTrue(account.activate('offline', None, 'OFFLINE_KEY', 'OFFLINE_SECRET')['result'])
        request = account_ipc(account).matching('generateAccountInstance')[-1]
        account_ipc(account).respond(request, {'result': True, 'failType': None})
        self.assertFalse(account_ipc(account).matching('cancelATMOpenOrders'))
        self.assertIs(position['_orderCreationRequest'], old)
        self.assertIs(account._Account__tradeStatus, False)

    def test_virtual_switches_stay_local_and_position_switches_do_not_cancel(self):
        account = account_fixture(self.account, account_type='VIRTUAL')
        self.assertTrue(account.setAccountTradeStatus('offline', True)['result'])
        self.assertIs(account._Account__tradeStatus, True)
        self.assertTrue(account.setAccountTradeStatus('offline', False)['result'])
        self.assertFalse(account_ipc(account).matching('cancelATMOpenOrders'))
        for account_type in ('VIRTUAL', 'ACTUAL'):
            with self.subTest(account_type=account_type):
                account = account_fixture(self.account, account_type=account_type)
                for desired in (False, True):
                    self.assertTrue(account.updatePositionTradeStatus('offline', SYMBOL, desired)['result'])
                self.assertFalse(account_ipc(account).matching('cancelATMOpenOrders'))

    def test_manual_force_clear_keeps_original_dispatch_when_master_off(self):
        account = account_fixture(self.account)
        result = account._Account__orderCreationRequest_generate(
            SYMBOL, 'FORCECLEAR', 'MARKET', 'SELL', 1, None, ipcRID='MANUAL_CLEAR')
        self.assertTrue(result)
        requests = account_ipc(account).matching('createOrder')
        self.assertEqual(len(requests), 1)
        self.assertTrue(requests[0]['functionParams']['orderParams']['reduceOnly'])
        self.assertFalse(account_ipc(account).matching('cancelATMOpenOrders'))

    def test_actual_off_blocks_automatic_order_at_final_dispatch_boundary(self):
        for logic_source in ('ENTRY', 'EXIT', 'CLEAR'):
            with self.subTest(logic_source=logic_source):
                account = account_fixture(self.account)
                result = account._Account__orderCreationRequest_generate(
                    SYMBOL, logic_source, 'MARKET', 'BUY', 1, None,
                    tradeHandlerID=42, strategyID='offline')
                self.assertFalse(result)
                self.assertFalse(account_ipc(account).matching('createOrder'))
                self.assertIsNone(account._Account__positions[SYMBOL]['_orderCreationRequest'])

    def test_timeout_keeps_off_and_late_confirmation_cannot_complete_retry(self):
        account = account_fixture(self.account)
        old = self.assert_pending(account, account.setAccountTradeStatus('offline', True), False)
        control = account._Account__accountControlRequest
        timeout = account.processAccountControl.__globals__['_ACCOUNT_CONTROL_TIMEOUT_NS']
        with patch.object(time, 'monotonic_ns', return_value=control['started_ns'] + timeout):
            account.processAccountControl()
        self.assertFalse(account.getAccountControlResult()['result'])
        self.assertEqual(account_ipc(account).cancelled, [old['dispatchID']])
        self.assertTrue(account.setAccountTradeStatus('offline', True)['pending'])
        account_ipc(account).respond(old, {'result': True})
        account.processAccountControl()
        self.assertIsNone(account.getAccountControlResult())
        self.assertIs(account._Account__tradeStatus, False)
        self.assertTrue(complete_control(account)['result'])

    def test_on_and_lifecycle_wait_for_pending_order_settlement(self):
        for action in ('on', 'deactivate', 'remove'):
            with self.subTest(action=action):
                account = account_fixture(self.account, trade_status=action != 'on')
                position = account._Account__positions[SYMBOL]
                original = {'dispatchID': 'EXISTING_CREATE', 'createDispatchID': 'EXISTING_CREATE', 'results': []}
                position['_orderCreationRequest'] = original
                result = account.setAccountTradeStatus('offline', True) if action == 'on' else getattr(account, action)('offline')
                self.assert_pending(account, result, False)
                self.assertIsNone(complete_control(account))
                self.assertIs(position['_orderCreationRequest'], original)
                self.assertFalse(account_ipc(account).matching('removeAccountInstance'))
                self.assertIs(account._Account__tradeStatus, False)
                position['_orderCreationRequest'] = None  # Existing settlement path has finished.
                account.processAccountControl()
                if action == 'on':
                    self.assertTrue(account.getAccountControlResult()['result'])
                    self.assertIs(account._Account__tradeStatus, True)
                else:
                    request = account_ipc(account).matching('removeAccountInstance')[-1]
                    account_ipc(account).respond(request, {'result': True})
                    self.assertTrue(account.getAccountControlResult()['result'])


class MasterTradeOrderIdentityTests(OfflineTests):
    @classmethod
    def setUpClass(cls):
        cls.account = production_class(
            ACCOUNT_SOURCE, 'Account',
            order_formatting=types.SimpleNamespace(getFormattedOCRString=lambda **kwargs: 'OCR'))

    def generate(self, account, symbol=SYMBOL):
        self.assertTrue(account._Account__orderCreationRequest_generate(
            symbol, 'ENTRY', 'MARKET', 'BUY', 1, None,
            tradeHandlerID=42, strategyID='offline'))
        params = account_ipc(account).matching('createOrder')[-1]['functionParams']['orderParams']
        identity = params['newClientOrderId']
        self.assertTrue(identity.startswith('ATMTHETA'))
        self.assertEqual(len(identity), 36)
        self.assertRegex(identity, r'^[\.A-Z\:/a-z0-9_-]{1,36}$')
        self.assertEqual(account._Account__positions[symbol]['_orderCreationRequest']['clientOrderID'], identity)
        return identity

    def test_fixed_clock_distinct_orders_share_one_allocator_across_accounts(self):
        identities = []
        with patch.object(time, 'time_ns', return_value=1_800_000_000_000_000_000):
            for local_id in ('OFFLINE_A', 'OFFLINE_B', 'OFFLINE_C'):
                account = account_fixture(self.account, trade_status=True)
                account._Account__localID = local_id
                identities.extend((self.generate(account), self.generate(account, 'OTHERUSDT')))
                # A separate, confirmed-flat request on the same account also receives a new ID.
                account._Account__positions[SYMBOL]['_orderCreationRequest'] = None
                identities.append(self.generate(account))
        self.assertEqual(len(set(identities)), len(identities))

    def test_regeneration_and_clock_rollback_never_reuse_an_identity(self):
        account = account_fixture(self.account, trade_status=True)
        identities = []
        for timestamp in (1_800_000_000_000_000_000, 1_800_000_000_000_000_000, 1):
            with patch.object(time, 'time_ns', return_value=timestamp):
                if not identities:
                    identities.append(self.generate(account))
                else:
                    account._Account__orderCreationRequest_regenerate(SYMBOL, 0.5)
                    identities.append(account_ipc(account).matching('createOrder')[-1]
                                      ['functionParams']['orderParams']['newClientOrderId'])
                    self.assertEqual(account._Account__positions[SYMBOL]['_orderCreationRequest']
                                     ['clientOrderID'], identities[-1])
        self.assertEqual(len(set(identities)), 3)
        self.assertEqual(account._Account__positions[SYMBOL]['_orderCreationRequest']['nAttempts'], 3)
        self.assertEqual([request['functionParams']['orderParams']['newClientOrderId']
                          for request in account_ipc(account).matching('createOrder')], identities)

    def test_concurrent_calls_use_the_same_locked_process_sequence(self):
        issue = self.account._Account__nextClientOrderID
        with patch.object(time, 'time_ns', return_value=1):
            with ThreadPoolExecutor(max_workers=8) as workers:
                identities = list(workers.map(lambda _: issue(), range(512)))
        self.assertEqual(len(set(identities)), 512)
        self.assertTrue(all(len(identity) == 36 and identity.startswith('ATMTHETA') for identity in identities))

    def test_independent_process_sessions_differ_with_same_clock_and_sequence(self):
        identities = []
        for token in ('0123456789abcdef', 'fedcba9876543210'):
            with patch('secrets.token_hex', return_value=token), patch.object(time, 'time_ns', return_value=1):
                independent = production_class(ACCOUNT_SOURCE, 'Account')
                identities.append(independent._Account__nextClientOrderID())
        self.assertNotEqual(*identities)
        self.assertTrue(all(identity.endswith('000000000000') for identity in identities))

    def test_sequence_exhaustion_fails_without_wrapping_or_dispatch(self):
        account = account_fixture(self.account, trade_status=True)
        with patch.object(self.account, '_Account__clientOrderIDSequence', 0xffffffffffff):
            last = self.account._Account__nextClientOrderID()
            self.assertTrue(last.endswith('ffffffffffff'))
            with self.assertRaises(OverflowError):
                self.generate(account)
            self.assertIsNone(account._Account__positions[SYMBOL]['_orderCreationRequest'])
            self.assertFalse(account_ipc(account).matching('createOrder'))

    def test_duplicate_id_failure_terminates_while_ordinary_rejection_regenerates(self):
        for failure, expected_creates in (('DUPLICATECLIENTORDERID', 1), ('APIERROR', 2)):
            with self.subTest(failure=failure):
                account = account_fixture(self.account, trade_status=True)
                account._Account__positions[SYMBOL]['quantity'] = 0
                account._Account__assets = {'USDT': {}}
                original_id = self.generate(account)
                original = account._Account__positions[SYMBOL]['_orderCreationRequest']
                account.onPositionControlRequestsResponse(
                    {'localID': LOCAL, 'positionSymbol': SYMBOL, 'responseOn': 'CREATEORDER',
                     'result': False, 'orderResult': None, 'failType': failure,
                     'errorMessage': 'synthetic rejection'}, original['dispatchID'])
                account._Account__trade_checkTrade(SYMBOL, 0, None)
                requests = account_ipc(account).matching('createOrder')
                self.assertEqual(len(requests), expected_creates)
                if failure == 'DUPLICATECLIENTORDERID':
                    self.assertIsNone(account._Account__positions[SYMBOL]['_orderCreationRequest'])
                    self.assertEqual(original['nAttempts'], 1)
                else:
                    self.assertIs(account._Account__positions[SYMBOL]['_orderCreationRequest'], original)
                    self.assertEqual(original['nAttempts'], 2)
                    self.assertNotEqual(original_id, requests[-1]['functionParams']['orderParams']['newClientOrderId'])


class MasterTradeAccountsFARTests(OfflineTests):
    @classmethod
    def setUpClass(cls):
        cls.account = production_class(ACCOUNT_SOURCE, 'Account')
        cls.accounts = production_class(ACCOUNTS_SOURCE, 'Accounts')

    def fixture(self, trade_status=False):
        account = account_fixture(self.account, trade_status=trade_status)
        accounts = self.accounts.__new__(self.accounts)
        server = Mock()
        server.getPositionControlRequestResponses.return_value = []
        for key, value in {'accounts': {LOCAL: account}, 'ipcA': account_ipc(account),
                           'virtualServer': server, 'activating': {}, 'aafActivating': {}, 'descriptionsLoaded': True,
                           'accountControlRequests': {}, 'virtualAccounts_lastUpdated_ns': 0,
                           'tmConfig': {}}.items():
            setattr(accounts, '_Accounts__' + key, value)
        return accounts, account, account_ipc(account)

    def test_far_off_supersedes_pending_on_and_finishes_only_off_once(self):
        accounts, account, ipc = self.fixture()
        accounts._Accounts__far_setAccountTradeStatus('GUI', 'GUI_ON', LOCAL, 'offline', True)
        self.assertFalse(ipc.responses)
        accounts.process()
        self.assertFalse(ipc.responses)
        accounts._Accounts__far_setAccountTradeStatus('GUI', 'GUI_OFF', LOCAL, 'offline', False)
        self.assertEqual([response['requestID'] for response in ipc.responses], ['GUI_ON'])
        self.assertFalse(ipc.responses[0]['functionResult']['result'])
        self.assertEqual(len(ipc.matching('cancelATMOpenOrders')), 1)
        request = ipc.matching('cancelATMOpenOrders')[0]
        ipc.respond(request, {'result': True})
        accounts.process()
        self.assertEqual([response['requestID'] for response in ipc.responses], ['GUI_ON', 'GUI_OFF'])
        self.assertTrue(ipc.responses[-1]['functionResult']['result'])
        self.assertTrue(ipc.responses[-1]['complete'])
        self.assertIs(account._Account__tradeStatus, False)
        ipc.respond(request, {'result': True})
        accounts.process()
        self.assertEqual(len(ipc.responses), 2)

    def test_far_lifecycle_final_response_waits_for_disconnect_confirmation(self):
        for action in ('removeAccount', 'deactivateAccount'):
            with self.subTest(action=action):
                accounts, account, ipc = self.fixture(trade_status=True)
                getattr(accounts, '_Accounts__far_' + action)('GUI', 'GUI_LIFECYCLE', LOCAL, 'offline')
                self.assertFalse(ipc.responses)
                ipc.respond(ipc.matching('cancelATMOpenOrders')[0], {'result': True})
                accounts.process()
                self.assertFalse(ipc.responses)
                self.assertIn(LOCAL, accounts._Accounts__accounts)
                ipc.respond(ipc.matching('removeAccountInstance')[0], {'result': True})
                accounts.process()
                self.assertEqual(len(ipc.responses), 1)
                self.assertEqual(ipc.responses[0]['requestID'], 'GUI_LIFECYCLE')
                self.assertTrue(ipc.responses[0]['functionResult']['result'])
                self.assertEqual(LOCAL in accounts._Accounts__accounts, action != 'removeAccount')

    def test_far_invalid_requester_password_and_missing_account_never_cancel(self):
        for requester, local_id, password in (('OTHER', LOCAL, 'offline'),
                                               ('GUI', 'MISSING', 'offline'), ('GUI', LOCAL, 'wrong')):
            with self.subTest(requester=requester, local_id=local_id, password=password):
                accounts, account, ipc = self.fixture()
                accounts._Accounts__far_setAccountTradeStatus(requester, 'GUI_BAD', local_id, password, True)
                self.assertEqual(len(ipc.responses), 1)
                self.assertFalse(ipc.responses[0]['functionResult']['result'])
                self.assertTrue(ipc.responses[0]['complete'])
                self.assertFalse(ipc.matching('cancelATMOpenOrders'))


class ManualForceClearResponseRoutingTests(OfflineTests):
    @classmethod
    def setUpClass(cls):
        cls.account = production_class(ACCOUNT_SOURCE, 'Account',
            order_formatting=types.SimpleNamespace(getFormattedOCRString=lambda **kwargs: 'OCR'))
        cls.accounts = production_class(ACCOUNTS_SOURCE, 'Accounts')

    fixture = MasterTradeAccountsFARTests.fixture

    def route(self, ipc):
        ipc.requesterMatches = Mock(side_effect=lambda requester, expected, **kwargs:
            expected == 'GUI' and requester in ('GUI', 'live-gui/GUI'))

    def test_local_and_remote_completion_and_failure_use_original_validated_requester(self):
        for requester in ('GUI','live-gui/GUI'):
            for account_type in ('VIRTUAL','ACTUAL'):
                for remaining, complete in ((0,True),(0.5,False),(1,False)):
                    with self.subTest(requester=requester,account_type=account_type,remaining=remaining):
                        accounts, account, ipc = self.fixture()
                        account._Account__accountType = account_type
                        self.route(ipc)
                        accounts._Accounts__far_forceClearPosition(requester,'MANUAL',LOCAL,'offline',SYMBOL)
                        ipc.requesterMatches.assert_called_once_with(requester,'GUI',allowedPrograms=('live-gui',))
                        order = account._Account__positions[SYMBOL]['_orderCreationRequest']
                        self.assertEqual(order['forceClearRequester'],requester)
                        self.assertEqual(order['orderParams']['type'],'MARKET')
                        self.assertTrue(order['orderParams']['reduceOnly'])
                        self.assertFalse(ipc.responses)
                        account._Account__orderCreationRequest_terminate(SYMBOL,remaining)
                        self.assertEqual(len(ipc.responses),1)
                        response = ipc.responses[0]
                        self.assertEqual((response['targetProcess'],response['requestID']), (requester,'MANUAL'))
                        self.assertIs(response['functionResult']['result'],complete)
                        self.assertIs(response['complete'],True)
                        self.assertIsNone(account._Account__positions[SYMBOL]['_orderCreationRequest'])

    def test_local_and_remote_rejections_and_immediate_dispatch_failure_keep_requester(self):
        for requester in ('GUI','live-gui/GUI'):
            for failure in ('missing','password','zero','dispatch'):
                with self.subTest(requester=requester,failure=failure):
                    accounts, account, ipc = self.fixture()
                    self.route(ipc)
                    local_id = 'MISSING' if failure == 'missing' else LOCAL
                    password = 'wrong' if failure == 'password' else 'offline'
                    if failure == 'zero':
                        account._Account__positions[SYMBOL]['quantity'] = 0
                    if failure == 'dispatch':
                        account._Account__orderCreationRequest_generate = Mock(return_value=False)
                    accounts._Accounts__far_forceClearPosition(requester,'REJECT',local_id,password,SYMBOL)
                    self.assertEqual(len(ipc.responses),1)
                    response = ipc.responses[0]
                    self.assertEqual((response['targetProcess'],response['requestID']),(requester,'REJECT'))
                    self.assertFalse(response['functionResult']['result'])
                    self.assertTrue(response['complete'])
                    self.assertFalse(ipc.matching('createOrder'))
                    self.assertIsNone(account._Account__positions[SYMBOL]['_orderCreationRequest'])

    def test_invalid_requester_is_rejected_before_accessing_account_or_dispatching(self):
        for requester in ('OTHER','untrusted/GUI','live-gui/MAIN'):
            with self.subTest(requester=requester):
                accounts, account, ipc = self.fixture()
                self.route(ipc)
                account.forceClearPosition = Mock()
                accounts._Accounts__far_forceClearPosition(requester,'INVALID',LOCAL,'offline',SYMBOL)
                account.forceClearPosition.assert_not_called()
                self.assertFalse(ipc.matching('createOrder'))
                self.assertEqual(ipc.responses[0]['targetProcess'],requester)
                self.assertEqual(ipc.responses[0]['functionResult']['message'],'INVALIDREQUESTER')

    def test_direct_call_default_and_existing_order_without_requester_keep_local_gui(self):
        for legacy_order in (False,True):
            with self.subTest(legacy_order=legacy_order):
                accounts, account, ipc = self.fixture()
                self.assertTrue(account.forceClearPosition('offline',SYMBOL,'DIRECT')['result'])
                if legacy_order:
                    account._Account__positions[SYMBOL]['_orderCreationRequest'].pop('forceClearRequester')
                account._Account__orderCreationRequest_terminate(SYMBOL,0)
                self.assertEqual(ipc.responses[0]['targetProcess'],'GUI')
                self.assertEqual(ipc.responses[0]['requestID'],'DIRECT')
