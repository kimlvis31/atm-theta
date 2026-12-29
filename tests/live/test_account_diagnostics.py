"""Offline account checks through unchanged production classes; no writes/network.

Run only with tests/run_tests.py test_account_diagnostics. IPC, persistence and
the final order dispatch boundary are memory mocks. No live CLI is invoked.
"""
from collections import deque
from copy import deepcopy
from pathlib import Path
import time
import unittest
from unittest.mock import Mock, patch

from common import diagnostics
from common.trade_core import trade_control_tracker
from live.core import paper_timing
from live.core.exchange.measurement_fills import MeasurementFills
from live.core.trading.accounts.order_retry_guard import clear_residual, fresh_snapshot, creation_failure_kind, clear_rejection_quantity
from live.core.trading.paper.account_diagnostics import VirtualAccountDiagnostics
import test_paper_cancel_race as cancellation


ROOT = Path(__file__).resolve().parents[2]
SYMBOL = 'OTHERUSDT'


def account_fixture(account_class, kind='VIRTUAL', action='ENTRY'):
    account = account_class.__new__(account_class)
    clear = action == 'CLEAR'
    params = dict(symbol=SYMBOL, side='SELL' if clear else 'BUY', type='MARKET' if clear else 'LIMIT',
                  quantity=2.0, reduceOnly=clear, newClientOrderId='offline-original')
    if not clear:
        params.update(price=1.0, timeInForce='GTX')
    result = dict(clientOrderId='offline-original', type=params['type'], side=params['side'],
                  status='CANCELED' if clear else 'NEW', originalQuantity=2.0,
                  executedQuantity=1.0 if clear else 0.0, averagePrice=1.0 if clear else None)
    ocr = dict(logicSource=action, forceClearRID=None, tradeHandlerID=1,
               originalQuantity=2.0 if clear else 0.0, targetQuantity=0.0 if clear else 2.0,
               clientOrderID='offline-original', orderParams=params, status='SETTLED' if clear else 'RESTING',
               executedQuantity=0.0, dispatchID='original-dispatch', nAttempts=1, tcTrackerUpdate=None,
               cancelTime_ns=None, tradeConfigurationCode='CUSTOM',
               lastRequestReceived=True, results=[dict(requestType='CREATE', result=True, failType=None,
                   orderResult=result, errorMessage=None, resultReceivalTime=1000.0)])
    position = dict(quantity=2.0 if clear else 0.0, entryPrice=1.0 if clear else None,
        quoteAsset='USDT', contractType='PERPETUAL', precisions={'quantity': 3, 'price': 4, 'quote': 8},
        tradeConfigurationCode='CUSTOM', _orderCreationRequest=ocr, _tradeHandlers=deque(),
        tradeControlTracker=trade_control_tracker.getInitializedTradeControlTracker(),
        tradeStatus=True, stopTradeOnUnknownTrade=True, abruptClearingRecords=deque(), isolated=False)
    fields = dict(localID='ARBITRARY_ACCOUNT', accountType=kind, positions={SYMBOL: position},
        assets={'USDT': {'walletBalance': 50.0}}, tradeStatus=True, accountControlRequest=None,
        accountStorage=Mock(), ipcA=Mock(), virtualServer=Mock(), logger=Mock(),
        updatePeriodicReport_onTrade=Mock(), trade_onAbruptClearing=Mock())
    fields['virtualServer'].createOrder.return_value = 'new-dispatch'
    fields['virtualServer'].cancelOrder.return_value = 'cancel-dispatch'
    fields['ipcA'].sendFAR.return_value = 'cancel-dispatch'
    for name, value in fields.items():
        setattr(account, '_Account__'+name, value)
    return account, position, ocr


class RetryGuardTests(unittest.TestCase):
    def test_clear_rejection_requires_definite_rejection_without_quantity_change(self):
        ocr = dict(logicSource='CLEAR', forceClearRID=None, tradeHandlerID=3,
                   originalQuantity=2.0, targetQuantity=0, executedQuantity=0,
                   orderParams=dict(type='MARKET', reduceOnly=True, quantity=2.0))
        result = dict(requestType='CREATE', result=False, failType='VIRTUALRANDOM', orderResult=None)
        self.assertEqual(clear_rejection_quantity(ocr, result, 2.0, 'VIRTUAL'), 2.0)
        self.assertIsNone(clear_rejection_quantity(ocr, result, 2.0, 'ACTUAL'))
        for reason in ('ORDERSTATEUNKNOWN', 'DUPLICATECLIENTORDERID', 'UNCLASSIFIED',
                       'APIRATELIMITREACHED', 'ACCOUNTNOTACTIVATED', 'INVALIDREQUESTER'):
            self.assertIsNone(clear_rejection_quantity(ocr, dict(result, failType=reason), 2.0, 'ACTUAL'))
        for reason in ('APIERROR', 'ORDERREJECTED'):
            self.assertEqual(clear_rejection_quantity(ocr, dict(result, failType=reason), 2.0, 'ACTUAL'), 2.0)
        for quantity in (0, -2, 1, 3, float('nan')):
            self.assertIsNone(clear_rejection_quantity(ocr, result, quantity, 'VIRTUAL'))
        self.assertIsNone(clear_rejection_quantity(dict(ocr, executedQuantity=1), result, 2.0, 'VIRTUAL'))
        self.assertIsNone(clear_rejection_quantity(dict(ocr, forceClearRID='manual'), result, 2.0, 'VIRTUAL'))

    def test_freshness_requires_started_after_result_with_valid_clock_and_duration(self):
        self.assertTrue(fresh_snapshot(1004, 1002, 1003, 1001))
        for values in ((1004, 1000, 1003, 1001), (1004, 1001, 1003, 1001),
                       (1020, 1002, 1003, 1001), (1004, 1005, 1006, 1001),
                       (1004, True, 1003, 1001), (1004, float('nan'), 1003, 1001),
                       (1004, 990, 1003, 989)):
            with self.subTest(values=values):
                self.assertFalse(fresh_snapshot(*values))

    def test_signed_clear_residual_requires_terminal_not_a_live_partial(self):
        for direction in (1, -1):
            ocr = dict(logicSource='CLEAR', forceClearRID=None, tradeHandlerID=3,
                       originalQuantity=2.0*direction, targetQuantity=0, executedQuantity=1.0,
                       orderParams=dict(type='MARKET', reduceOnly=True, quantity=2.0))
            result = dict(result=True, orderResult=dict(status='CANCELED', executedQuantity=1.0))
            self.assertEqual(clear_residual(ocr, result, direction*1.0, 3), 1.0)
            result['orderResult']['status'] = 'PARTIALLY_FILLED'
            self.assertIsNone(clear_residual(ocr, result, direction*1.0, 3))

    def test_clear_excludes_manual_force_protection_and_mismatching_residual(self):
        ocr = dict(logicSource='CLEAR', forceClearRID=None, tradeHandlerID=3,
                   originalQuantity=2.0, targetQuantity=0, executedQuantity=1.0,
                   orderParams=dict(type='MARKET', reduceOnly=True, quantity=2.0))
        result = dict(result=True, orderResult=dict(status='EXPIRED', executedQuantity=1.0))
        for changes in ({'tradeHandlerID': None}, {'forceClearRID': 'manual'},
                        {'logicSource': 'FORCECLEAR'}, {'logicSource': 'FSLIMMED'}, {'targetQuantity': 1},
                        {'executedQuantity': 0}):
            self.assertIsNone(clear_residual(dict(ocr, **changes), result, 1.0, 3))
        for residual in (0, -1, 1.5, 2, float('inf')):
            self.assertIsNone(clear_residual(ocr, result, residual, 3))


class AccountRequestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.account_class = cancellation.load_class((ROOT/cancellation.ACCOUNT_PATH).read_text(encoding='utf-8'), 'Account')
        cls.account_class._Account__handleAnalysisResults.__globals__['paper_timing'] = paper_timing

    def test_cancel_is_not_duplicated_and_retry_waits_for_matching_fresh_snapshot(self):
        for kind in ('ACTUAL', 'VIRTUAL'):
            account, position, ocr = account_fixture(self.account_class, kind)
            with self.subTest(kind=kind), patch.object(time, 'time', return_value=1004):
                self.assertTrue(account._Account__orderCreationRequest_cancel(SYMBOL))
                self.assertFalse(account._Account__orderCreationRequest_cancel(SYMBOL))
                ocr.update(status='RESTING', _cancelRetryAfter=1001, _cancelRetryQuantity=0.0)
                self.assertFalse(account._Account__orderCreationRequest_cancel(SYMBOL))
                account._Account__orderSnapshot = dict(started=1000, completed=1003, quantities={SYMBOL: 0.0})
                self.assertFalse(account._Account__orderCreationRequest_cancel(SYMBOL))
                account._Account__orderSnapshot.update(started=1002, quantities={SYMBOL: 1.0})
                self.assertFalse(account._Account__orderCreationRequest_cancel(SYMBOL))
                account._Account__orderSnapshot['quantities'][SYMBOL] = 0.0
                self.assertTrue(account._Account__orderCreationRequest_cancel(SYMBOL))
                self.assertEqual(ocr['_cancelAttempts'], 2)
                self.assertEqual(ocr['clientOrderID'], 'offline-original')

    def test_cancel_cap_and_unknown_results_block_dispatch(self):
        for key, value in (('_cancelAttempts', 5), ('_cancelRetryBlocked', True)):
            account, position, ocr = account_fixture(self.account_class)
            ocr[key] = value
            self.assertFalse(account._Account__orderCreationRequest_cancel(SYMBOL))
            account._Account__virtualServer.cancelOrder.assert_not_called()

    def test_unknown_cancel_response_marks_existing_order_nonretryable(self):
        account, position, ocr = account_fixture(self.account_class, 'ACTUAL')
        account._Account__orderCreationRequest_cancel(SYMBOL)
        account._Account__onPositionControlResponse(dict(localID='ARBITRARY_ACCOUNT', positionSymbol=SYMBOL,
            responseOn='CANCELORDER', result=False, failType='ORDERSTATEUNKNOWN',
            orderResult=None, errorMessage=None), 'cancel-dispatch')
        self.assertTrue(ocr['_cancelRetryBlocked'])
        self.assertFalse(account._Account__orderCreationRequest_cancel(SYMBOL))
        account._Account__virtualServer.createOrder.assert_not_called()

    def test_terminal_clear_keeps_same_ocr_until_new_authoritative_snapshot(self):
        for kind in ('ACTUAL', 'VIRTUAL'):
            for direction in (1, -1):
                account, position, ocr = account_fixture(self.account_class, kind, 'CLEAR')
                position['quantity'] *= direction
                ocr['originalQuantity'] *= direction
                ocr['orderParams']['side'] = ocr['results'][0]['orderResult']['side'] = 'SELL' if direction == 1 else 'BUY'
                account._Account__orderSnapshot = dict(started=999, completed=1001, quantities={SYMBOL: direction*1.0})
                with self.subTest(kind=kind, direction=direction), patch.object(time, 'time', return_value=1004):
                    account._Account__trade_checkTrade(SYMBOL, direction*1.0, 1.0)
                    self.assertIs(position['_orderCreationRequest'], ocr)
                    self.assertTrue(ocr['_clearAwaitingSnapshot'])
                    self.assertEqual(ocr['nAttempts'], 1)
                    account._Account__orderSnapshot.update(started=1002, completed=1003)
                    account._Account__trade_checkTrade(SYMBOL, direction*1.0, 1.0)
                    self.assertIs(position['_orderCreationRequest'], ocr)
                    self.assertEqual(ocr['nAttempts'], 2)
                    self.assertEqual(ocr['orderParams']['quantity'], 1.0)
                    self.assertTrue(ocr['orderParams']['reduceOnly'])
                    self.assertNotEqual(ocr['clientOrderID'], 'offline-original')

    def test_clear_stopped_or_unmatched_result_never_creates_replacement(self):
        for stopped, matching in ((True, True), (False, False)):
            account, position, ocr = account_fixture(self.account_class, action='CLEAR')
            account._Account__tradeStatus = not stopped
            if not matching:
                ocr['results'][0]['orderResult']['clientOrderId'] = 'foreign'
            account._Account__orderCreationRequest_terminate = Mock()
            account._Account__orderSnapshot = dict(started=1002, completed=1003, quantities={SYMBOL: 1.0})
            with patch.object(time, 'time', return_value=1004):
                account._Account__trade_checkTrade(SYMBOL, 1.0, 1.0)
            account._Account__virtualServer.createOrder.assert_not_called()
            if stopped:
                account._Account__orderCreationRequest_terminate.assert_called_once()
            else:
                account._Account__orderCreationRequest_terminate.assert_called_once()
                self.assertTrue(ocr['_orderUncertain'])
                self.assertIs(position['_uncertainOrder'], ocr)

    def test_uncertain_actual_creation_ends_ocr_but_locks_symbol_without_resending(self):
        for reason in ('UNCLASSIFIED', 'ORDERSTATEUNKNOWN', 'VIRTUALRANDOM'):
            account, position, ocr = account_fixture(self.account_class, 'ACTUAL')
            ocr['status'] = 'SETTLED'
            ocr['results'][-1].update(result=False, failType=reason, orderResult=None)
            account._Account__trade_checkTrade(SYMBOL, 0.0, None)
            self.assertIsNone(position['_orderCreationRequest'])
            self.assertIs(position['_uncertainOrder'], ocr)
            self.assertTrue(ocr['_orderUncertain'])
            self.assertFalse(account._Account__orderCreationRequest_generate(SYMBOL, 'ENTRY', 'MARKET', 'BUY', 2, None))
            account._Account__ipcA.sendFAR.assert_not_called()
            account._Account__virtualServer.createOrder.assert_not_called()

    def test_terminal_incomplete_and_retry_cap_lock_entry_without_marking_order_uncertain(self):
        for executed, remaining, attempts in ((0.0, 2.0, 1), (1.0, 1.0, 5)):
            account, position, ocr = account_fixture(self.account_class, action='CLEAR')
            ocr['results'][-1]['orderResult']['executedQuantity'] = executed
            ocr['nAttempts'] = attempts
            account._Account__orderSnapshot = dict(started=1002, completed=1003, quantities={SYMBOL: remaining})
            with patch.object(time, 'time', return_value=1004):
                account._Account__trade_checkTrade(SYMBOL, remaining, 1.0)
            self.assertIsNone(position['_orderCreationRequest'])
            self.assertNotIn('_uncertainOrder', position)
            self.assertTrue(position['tradeControlTracker']['clearSafety']['incomplete'])
            self.assertFalse(account._Account__orderCreationRequest_generate(SYMBOL, 'ENTRY', 'MARKET', 'BUY', 2, None))
            self.assertFalse(account._Account__orderCreationRequest_generate(
                SYMBOL, 'CLEAR', 'MARKET', 'SELL', remaining, None, tradeHandlerID=9))
            account._Account__virtualServer.createOrder.assert_not_called()

    def test_confirmed_clear_rejection_waits_for_new_snapshot_and_retries_exact_current_quantity(self):
        for kind, reason in (('ACTUAL', 'APIERROR'), ('ACTUAL', 'ORDERREJECTED'), ('VIRTUAL', 'VIRTUALRANDOM')):
            for direction in (1, -1):
                account, position, ocr = account_fixture(self.account_class, kind, 'CLEAR')
                position['quantity'] = ocr['originalQuantity'] = 2.0*direction
                ocr['orderParams']['side'] = 'SELL' if direction > 0 else 'BUY'
                ocr['results'][-1].update(result=False, failType=reason, orderResult=None)
                account._Account__orderSnapshot = dict(started=999, completed=1003, quantities={SYMBOL: 2.0*direction})
                with self.subTest(kind=kind, direction=direction), patch.object(time, 'time', return_value=1004):
                    account._Account__trade_checkTrade(SYMBOL, 2.0*direction, 1.0)
                    self.assertTrue(ocr['_clearAwaitingSnapshot'])
                    self.assertEqual(ocr['nAttempts'], 1)
                    account._Account__orderSnapshot['started'] = 1002
                    account._Account__trade_checkTrade(SYMBOL, 2.0*direction, 1.0)
                self.assertEqual(ocr['nAttempts'], 2)
                self.assertEqual(ocr['orderParams']['quantity'], 2.0)
                self.assertTrue(ocr['orderParams']['reduceOnly'])
                self.assertNotEqual(ocr['clientOrderID'], 'offline-original')
                self.assertIs(position['_orderCreationRequest'], ocr)

    def test_clear_retries_stop_at_cap_and_new_strategy_calls_cannot_reset_count(self):
        for kind, reason in (('ACTUAL', 'APIERROR'), ('VIRTUAL', 'VIRTUALRANDOM')):
            account, position, ocr = account_fixture(self.account_class, kind, 'CLEAR')
            for attempt in range(1, 6):
                ocr.update(status='SETTLED', lastRequestReceived=True)
                ocr['results'].append(dict(requestType='CREATE', result=False, failType=reason,
                    orderResult=None, errorMessage=None, resultReceivalTime=1000.0+attempt))
                account._Account__orderSnapshot = dict(started=1001.0+attempt, completed=1002.0+attempt,
                                                      quantities={SYMBOL: 2.0})
                with patch.object(time, 'time', return_value=1003.0+attempt):
                    account._Account__trade_checkTrade(SYMBOL, 2.0, 1.0)
                self.assertEqual(ocr['nAttempts'], min(attempt+1, 5))
            self.assertIsNone(position['_orderCreationRequest'])
            self.assertTrue(position['tradeControlTracker']['clearSafety']['retryLimit'])
            for _ in range(3):
                self.assertFalse(account._Account__orderCreationRequest_generate(
                    SYMBOL, 'CLEAR', 'MARKET', 'SELL', 2.0, None, tradeHandlerID=10))
                self.assertFalse(account._Account__orderCreationRequest_generate(
                    SYMBOL, 'ENTRY', 'MARKET', 'BUY', 2.0, None, tradeHandlerID=10))
            dispatch = account._Account__virtualServer.createOrder if kind == 'VIRTUAL' else account._Account__ipcA.sendFAR
            self.assertEqual(dispatch.call_count, 4)

    def test_clear_retry_refuses_stopped_position_configuration_switch_and_quantity_disruption(self):
        for changes in ({'tradeStatus': False}, {'tradeConfigurationCode': 'SWITCHED'},
                        {'_marginTypeControlRequest': 'pending'}, {'_leverageControlRequest': 'pending'},
                        {'quantity': 3.0}):
            for kind in ('ACTUAL', 'VIRTUAL'):
                account, position, ocr = account_fixture(self.account_class, kind, 'CLEAR')
                position.update(changes)
                ocr['results'][-1].update(result=False, failType='ORDERREJECTED', orderResult=None)
                account._Account__orderSnapshot = dict(started=1002, completed=1003, quantities={SYMBOL: 2.0})
                with patch.object(time, 'time', return_value=1004):
                    account._Account__trade_checkTrade(SYMBOL, 2.0, 1.0)
                self.assertIsNone(position['_orderCreationRequest'])
                account._Account__virtualServer.createOrder.assert_not_called()
                self.assertFalse(any(call.kwargs.get('functionID') == 'createOrder'
                                     for call in account._Account__ipcA.sendFAR.call_args_list))

    def test_clear_unknown_outcome_never_retries_even_with_matching_snapshot(self):
        for reason in ('ORDERSTATEUNKNOWN', 'DUPLICATECLIENTORDERID', 'UNCLASSIFIED'):
            account, position, ocr = account_fixture(self.account_class, 'ACTUAL', 'CLEAR')
            ocr['results'][-1].update(result=False, failType=reason, orderResult=None)
            account._Account__orderSnapshot = dict(started=1002, completed=1003, quantities={SYMBOL: 2.0})
            with patch.object(time, 'time', return_value=1004):
                account._Account__trade_checkTrade(SYMBOL, 2.0, 1.0)
            self.assertIs(position['_uncertainOrder'], ocr)
            self.assertTrue(position['tradeControlTracker']['clearSafety']['uncertain'])
            account._Account__ipcA.sendFAR.assert_not_called()

    def test_clear_safety_copy_survives_restart_and_scopes_account_symbol(self):
        account, position, ocr = account_fixture(self.account_class, action='CLEAR')
        account._Account__trackClearSafety(SYMBOL, ocr, pending=False, incomplete=True)
        saved = trade_control_tracker.copyTradeControlTracker(position['tradeControlTracker'])
        saved['clearSafety']['attempts'] = 5
        self.assertEqual(position['tradeControlTracker']['clearSafety']['attempts'], 1)
        restored, other_position, _ = account_fixture(self.account_class, action='ENTRY')
        other_position['_orderCreationRequest'] = None
        other_position['tradeControlTracker'] = deepcopy(saved)
        self.assertFalse(restored._Account__orderCreationRequest_generate(SYMBOL, 'ENTRY', 'MARKET', 'BUY', 1, None))
        other_position['quantity'] = 2.0
        self.assertTrue(restored._Account__orderCreationRequest_generate(SYMBOL, 'EXIT', 'MARKET', 'SELL', 1, None))
        independent, independent_position, _ = account_fixture(self.account_class)
        independent_position['_orderCreationRequest'] = None
        self.assertTrue(independent._Account__orderCreationRequest_generate(SYMBOL, 'ENTRY', 'MARKET', 'BUY', 1, None))

    def test_clear_safety_only_recovers_on_later_flat_snapshot_or_explicit_settlement(self):
        account, position, ocr = account_fixture(self.account_class, 'ACTUAL', 'CLEAR')
        account._Account__trackClearSafety(SYMBOL, ocr, pending=False, incomplete=True)
        position['_orderCreationRequest'] = None
        account._Account__orderSnapshot = dict(started=999, completed=1003, quantities={SYMBOL: 0.0})
        with patch.object(time, 'time', return_value=1004):
            self.assertFalse(account._Account__recoverClearSafety(SYMBOL, 0.0))
            account._Account__orderSnapshot['started'] = 1002
            self.assertTrue(account._Account__recoverClearSafety(SYMBOL, 0.0))
            account._Account__trackClearSafety(SYMBOL, ocr, pending=True, uncertain=True, incomplete=True)
            self.assertFalse(account._Account__recoverClearSafety(SYMBOL, 0.0))
            account._Account__accountControlRequest = dict(stage='SETTLING', confirmedCancellationAt=1001)
            self.assertTrue(account._Account__recoverClearSafety(SYMBOL, 2.0) is False)
            account._Account__orderSnapshot['quantities'][SYMBOL] = 2.0
            self.assertTrue(account._Account__recoverClearSafety(SYMBOL, 2.0))

    def test_confirmed_not_submitted_failure_ends_without_freezing_or_retrying(self):
        for reason in ('APIRATELIMITREACHED', 'SERVERUNAVAILABLE', 'LOCALIDNOTFOUND',
                       'ACCOUNTNOTACTIVATED', 'INVALIDREQUESTER', 'POSITIONNOTFOUND', 'UNSUPPORTEDORDERTYPE'):
            self.assertEqual(creation_failure_kind(reason, 'ACTUAL'), 'not_submitted')
            account, position, ocr = account_fixture(self.account_class, 'ACTUAL')
            ocr['status'] = 'SETTLED'
            ocr['results'][-1].update(result=False, failType=reason, orderResult=None)
            account._Account__orderCreationRequest_terminate = Mock()
            account._Account__trade_checkTrade(SYMBOL, 0.0, None)
            self.assertFalse(ocr.get('_orderUncertain'))
            account._Account__orderCreationRequest_terminate.assert_called_once()
            account._Account__ipcA.sendFAR.assert_not_called()

    def test_known_api_rejection_preserves_bounded_entry_retry(self):
        for reason in ('APIERROR', 'ORDERREJECTED'):
            account, position, ocr = account_fixture(self.account_class, 'ACTUAL')
            ocr['status'] = 'SETTLED'
            ocr['results'][-1].update(result=False, failType=reason, orderResult=None)
            account._Account__trade_checkTrade(SYMBOL, 0.0, None)
            self.assertEqual(ocr['nAttempts'], 2)
            self.assertFalse(ocr.get('_orderUncertain'))
            self.assertEqual(account._Account__ipcA.sendFAR.call_args.kwargs['functionID'], 'createOrder')

    def test_numeric_gtx_rejection_is_classified_for_arbitrary_strategy_and_account(self):
        for kind in ('ACTUAL', 'VIRTUAL'):
            account, position, ocr = account_fixture(self.account_class, kind)
            account._Account__onPositionControlResponse(dict(localID='ARBITRARY_ACCOUNT', positionSymbol=SYMBOL,
                responseOn='CREATEORDER', result=False, failType='APIERROR', errorCode=-5022,
                orderResult=None, errorMessage='synthetic'), 'original-dispatch')
            self.assertEqual(ocr['results'][-1]['failType'], 'ORDERREJECTED')

    def test_virtual_unknown_order_keeps_common_identity_lock(self):
        account, position, ocr = account_fixture(self.account_class, 'VIRTUAL')
        ocr.update(status='SETTLED', strategyID='arbitrary')
        ocr['results'][-1].update(result=False, failType='ORDERSTATEUNKNOWN', orderResult=None)
        account._Account__trade_checkTrade(SYMBOL, 0.0, None)
        self.assertIs(position['_uncertainOrder'], ocr)
        self.assertTrue(ocr['_orderUncertain'])
        account._Account__virtualServer.createOrder.assert_not_called()

    def test_authoritative_late_result_releases_uncertainty_without_new_order(self):
        account, position, ocr = account_fixture(self.account_class, 'ACTUAL')
        ocr['status'] = 'SETTLED'
        ocr['results'][-1].update(result=False, failType='ORDERSTATEUNKNOWN', orderResult=None)
        account._Account__trade_checkTrade(SYMBOL, 0.0, None)
        self.assertTrue(ocr['_orderUncertain'])
        result = dict(clientOrderId=ocr['clientOrderID'], status='NEW', type='LIMIT', side='BUY',
                      originalQuantity=2.0, executedQuantity=0.0, averagePrice=None)
        response = dict(localID='ARBITRARY_ACCOUNT', positionSymbol=SYMBOL, responseOn='CREATEORDER',
                        result=True, failType=None, orderResult=result, errorMessage=None)
        account._Account__onPositionControlResponse(response, 'original-dispatch')
        self.assertFalse(ocr.get('_orderUncertain'))
        self.assertNotIn('_uncertainOrder', position)
        self.assertIs(position['_orderCreationRequest'], ocr)
        self.assertEqual(ocr['status'], 'RESTING')
        account._Account__ipcA.sendFAR.assert_not_called()

    def test_manual_settlement_requires_global_cancel_ack_and_later_fresh_snapshot(self):
        account, position, ocr = account_fixture(self.account_class, 'ACTUAL')
        ocr['status'] = 'SETTLED'
        ocr['results'][-1].update(result=False, failType='ORDERSTATEUNKNOWN', orderResult=None)
        account._Account__trade_checkTrade(SYMBOL, 0.0, None)
        account._Account__accountControlRequest = dict(stage='SETTLING', confirmedCancellationAt=1001)
        account._Account__orderSnapshot = dict(started=1000, completed=1003, quantities={SYMBOL: 0.0})
        with patch.object(time, 'time', return_value=1004):
            self.assertFalse(account._Account__manualSettlementConfirmed(SYMBOL, 0.0))
            self.assertFalse(account._Account__settleUncertainOrder(SYMBOL, 0.0))
            account._Account__orderSnapshot['started'] = 1002
            self.assertTrue(account._Account__manualSettlementConfirmed(SYMBOL, 0.0))
            self.assertTrue(account._Account__settleUncertainOrder(SYMBOL, 0.0))
        self.assertNotIn('_uncertainOrder', position)
        account._Account__ipcA.sendFAR.assert_not_called()

    def test_arbitrary_real_account_has_timing_with_warning_print_disabled(self):
        account, _, _ = account_fixture(self.account_class, 'ACTUAL')
        account._Account__tmConfig = {'print_Warning': False}
        with patch.object(diagnostics, 'enabled', return_value=True):
            self.assertTrue(account._Account__diagnosticTimingEnabled())


class GeneralDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.enabled = patch.object(diagnostics, 'enabled', return_value=True)
        self.enabled.start()
        self.addCleanup(self.enabled.stop)
        for name in ('observe', 'observe_many', 'incident', 'recover'):
            patched = patch.object(diagnostics, name, side_effect=lambda *args, _kind=name, **kw: self.calls.append((_kind, args, kw)))
            patched.start()
            self.addCleanup(patched.stop)
        for state in (paper_timing._received, paper_timing._queued, paper_timing._rounds):
            original = deepcopy(state)
            state.clear()
            self.addCleanup(lambda target=state, saved=original: (target.clear(), target.update(saved)))

    def test_worker_cache_is_account_local_and_refreshes_with_identity(self):
        cls = cancellation.load_class((ROOT/cancellation.ACCOUNT_PATH).read_text(encoding='utf-8'), 'Account')
        first, _, _ = account_fixture(cls)
        second, _, _ = account_fixture(cls)
        second._Account__localID = 'SECOND_PRIVATE_ACCOUNT'
        with patch.object(diagnostics, 'trace_id', wraps=diagnostics.trace_id) as trace:
            worker = first._Account__diagnosticWorker()
            self.assertEqual(first._Account__diagnosticWorker(), worker)
            self.assertNotEqual(second._Account__diagnosticWorker(), worker)
            first._Account__localID = 'CHANGED_PRIVATE_ACCOUNT'
            self.assertNotEqual(first._Account__diagnosticWorker(), worker)
        self.assertEqual(trace.call_count, 3)

    def test_decision_detail_observes_nested_configuration_mutations(self):
        cls = cancellation.load_class((ROOT/cancellation.ACCOUNT_PATH).read_text(encoding='utf-8'), 'Account')
        account, position, _ = account_fixture(cls)
        position['tradeConfigurationCode'] = 'PRIVATE_CONFIG'
        position['currencyAnalysisCode'] = 'PRIVATE_ANALYSIS'
        configuration = {'strategyType': 'tef', 'nested': {'threshold': [1]}}
        account._Account__tradeConfigurations_loaded = {'PRIVATE_CONFIG': configuration}
        with patch.object(diagnostics, 'evidence') as evidence:
            for threshold in (1, 2):
                configuration['nested']['threshold'][0] = threshold
                account._Account__diagnosticDetail('decision_detail', SYMBOL, 'evaluation', 'observed')
            configuration['strategyType'] = 'other'
            account._Account__diagnosticDetail('decision_detail', SYMBOL, 'evaluation', 'observed')
        rows = [call.kwargs for call in evidence.call_args_list]
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({row['configurationTrace'] for row in rows}), 3)
        self.assertEqual([row['strategyType'] for row in rows], ['tef', 'tef', 'other'])
        self.assertNotIn('PRIVATE_CONFIG', repr(rows))
        self.assertNotIn('nested', repr(account._Account__diagnosticWorkerCache))

    def test_timing_worker_is_reused_within_round_and_refreshed_next_round(self):
        with patch.object(diagnostics, 'trace_id', wraps=diagnostics.trace_id) as trace:
            for offset in (0, 100):
                analysis = {'OPENTIME': 1800000000+offset}
                paper_timing.receive(analysis, SYMBOL, offset+1, False)
                with patch.object(paper_timing.time, 'perf_counter_ns', return_value=offset+2):
                    paper_timing.enqueue('PRIVATE_ACCOUNT', SYMBOL, analysis)
                paper_timing.begin('PRIVATE_ACCOUNT', offset+3, offset+3, offset+4, ())
                paper_timing._rounds['PRIVATE_ACCOUNT'].update(update=offset+5, handling=offset+6)
                with patch.object(paper_timing.time, 'perf_counter_ns', return_value=offset+7):
                    checkpoint = paper_timing.take('PRIVATE_ACCOUNT', SYMBOL, analysis)
                paper_timing.decision(checkpoint, offset+8, offset+9)
                paper_timing.decision(checkpoint, offset+8, offset+9)
                paper_timing.end('PRIVATE_ACCOUNT')
        worker_calls = [call for call in trace.call_args_list if call.args == ('account', 'PRIVATE_ACCOUNT')]
        self.assertEqual(len(worker_calls), 2)
        workers = {tags['worker'] for _, args, tags in self.calls if args[0] in ('tm_to_decision_ms', 'account_update_round_ms')}
        self.assertEqual(len(workers), 1)

    def test_shared_comparison_report_rejects_private_values_and_unknown_classifications(self):
        from live.core.trading.accounts.account_diagnostics import comparisonReport, publishComparison
        report = dict(status='mismatch', compared=2, mismatches=1, missing=0,
            maxAbsError=987654321, reasons=[dict(account='PRIVATE_ACCOUNT')],
            reasonCounts={'quantity:value-mismatch': 1, 'PRIVATE_REASON': 1,
                          'walletBalance:value-mismatch': -1},
            coverage={'position.quantity': {'compared': 1, 'notVerified': 0, 'PRIVATE_VALUE': 987654321},
                      'PRIVATE_POSITION': {'compared': 1}})
        safe = comparisonReport(report)
        self.assertEqual(safe['reasonCounts'], {'quantity:value-mismatch': 1})
        self.assertEqual(safe['coverage'], {'position.quantity': {'compared': 1, 'notVerified': 0}})
        self.assertNotIn('maxAbsError', safe)
        self.assertNotIn('reasons', safe)
        publishComparison(safe, worker='opaque-worker')
        for forbidden in ('PRIVATE_ACCOUNT', 'PRIVATE_REASON', 'PRIVATE_POSITION', 'PRIVATE_VALUE', '987654321'):
            self.assertNotIn(forbidden, repr((safe, self.calls)))
        self.assertTrue(all(tags['worker'] == 'opaque-worker' for _, _, tags in self.calls))

    def test_tm_queue_decision_trace_distinguishes_analyses_without_account_export(self):
        analysis = {'OPENTIME': 1800000000}
        paper_timing.receive(analysis, SYMBOL, 1, False, 'CUSTOM_ANALYSIS')
        with patch.object(paper_timing.time, 'perf_counter_ns', return_value=2):
            paper_timing.enqueue('PRIVATE_ACCOUNT', SYMBOL, analysis)
        paper_timing.begin('PRIVATE_ACCOUNT', 3, 3, 4, ())
        paper_timing._rounds['PRIVATE_ACCOUNT'].update(update=5, handling=6)
        with patch.object(paper_timing.time, 'perf_counter_ns', return_value=7):
            checkpoint = paper_timing.take('PRIVATE_ACCOUNT', SYMBOL, analysis)
        paper_timing.decision(checkpoint, 8, 9)
        paper_timing.end('PRIVATE_ACCOUNT')
        traces = {kw['trace'] for _, args, kw in self.calls if args[0] == 'tm_to_decision_ms'}
        self.assertEqual(traces, {diagnostics.trace_id(SYMBOL, analysis['OPENTIME'], 'CUSTOM_ANALYSIS')})
        self.assertNotEqual(next(iter(traces)), diagnostics.trace_id(SYMBOL, analysis['OPENTIME'], 'OTHER_ANALYSIS'))
        self.assertNotIn('PRIVATE_ACCOUNT', repr(self.calls))

    def test_create_and_cancel_response_latencies_keep_separate_request_starts(self):
        cls = cancellation.load_class((ROOT/cancellation.ACCOUNT_PATH).read_text(encoding='utf-8'), 'Account')
        account, position, ocr = account_fixture(cls)
        ocr['_requestSentByStage_ns'] = dict(create=1000000, cancel=3000000)
        with patch.object(time, 'perf_counter_ns', return_value=5000000):
            account._Account__observeOrderResponse(ocr, SYMBOL, 'create', True, None)
            account._Account__observeOrderResponse(ocr, SYMBOL, 'cancel', True, None)
        samples = [(kw['stage'], args[1]) for _, args, kw in self.calls if args[0] == 'order_response_ms']
        self.assertEqual(samples, [('create', 4), ('cancel', 2)])

    def test_clear_failure_retry_incomplete_limit_and_flat_recovery_share_opaque_order_trace(self):
        cls = cancellation.load_class((ROOT/cancellation.ACCOUNT_PATH).read_text(encoding='utf-8'), 'Account')
        account, position, ocr = account_fixture(cls, action='CLEAR')
        ocr['results'][-1].update(result=False, failType='VIRTUALRANDOM', orderResult=None)
        account._Account__orderSnapshot = dict(started=1002, completed=1003, quantities={SYMBOL: 2.0})
        with patch.object(time, 'time', return_value=1004):
            account._Account__observeOrderResponse(ocr, SYMBOL, 'create', False, 'VIRTUALRANDOM')
            account._Account__observeOrderResponse(ocr, SYMBOL, 'create', False, 'VIRTUALRANDOM')
            account._Account__trade_checkTrade(SYMBOL, 2.0, 1.0)
            ocr.update(nAttempts=5, status='SETTLED')
            ocr['results'].append(dict(requestType='CREATE', result=False, failType='VIRTUALRANDOM',
                orderResult=None, errorMessage=None, resultReceivalTime=1000.0))
            account._Account__observeOrderResponse(ocr, SYMBOL, 'create', False, 'VIRTUALRANDOM')
            account._Account__trade_checkTrade(SYMBOL, 2.0, 1.0)
            # Production reconciliation sees an authoritative later flat row.
            # The normal unknown-trade tracker reset must retain the safety
            # state until its recovery has been emitted with the same trace.
            account._Account__orderSnapshot['quantities'][SYMBOL] = 0.0
            account._Account__trade_checkTrade(SYMBOL, 0.0, None)
        linked = {'order_response', 'order_request_failed', 'order_retry', 'clear_incomplete', 'order_retry_limit'}
        calls = [(kind, args, tags) for kind, args, tags in self.calls if args[0] in linked]
        traces = {tags.get('trace') for _, _, tags in calls}
        self.assertEqual(len(traces), 1)
        self.assertRegex(next(iter(traces)), r'^[a-f0-9]{24}$')
        self.assertEqual(sum(kind == 'incident' and args[0] == 'order_request_failed' for kind, args, _ in calls), 1)
        self.assertTrue(any(kind == 'recover' and args[0] == 'clear_incomplete' for kind, args, _ in calls))
        self.assertTrue(any(kind == 'recover' and args[0] == 'order_retry_limit' for kind, args, _ in calls))
        self.assertTrue(any(kind == 'recover' and args[0] == 'order_request_failed' for kind, args, _ in calls))
        retries = [args[1] for _, args, _ in calls if args[0] == 'order_retry']
        self.assertEqual(retries, [2])
        self.assertTrue(all(tags['reason'] == 'VIRTUALRANDOM' for kind, args, tags in calls
                            if args[0] == 'order_response'))
        self.assertNotIn('clearSafety', position['tradeControlTracker'])
        self.assertNotIn('ARBITRARY_ACCOUNT', repr(calls))
        self.assertNotIn('offline-original', repr(calls))
        other, _, other_ocr = account_fixture(cls)
        other._Account__localID = 'SECOND_ACCOUNT'
        self.assertNotEqual(next(iter(traces)), other._Account__orderDiagnosticTrace(other_ocr, SYMBOL))

    def test_gtx_classification_requires_integer_exchange_rejection_code(self):
        cls = cancellation.load_class((ROOT/cancellation.ACCOUNT_PATH).read_text(encoding='utf-8'), 'Account')
        account, _, ocr = account_fixture(cls, 'ACTUAL')
        for code in (-5022, '-5022', -1000, None, False):
            account._Account__observeOrderResponse(ocr, SYMBOL, 'create', False, 'APIERROR', code)
        responses = [tags for _, args, tags in self.calls if args[0] == 'order_response']
        self.assertEqual([tags.get('code') for tags in responses], ['GTX_REJECTED', None, None, None, None])

    def test_clear_responses_show_current_order_attempts(self):
        cls = cancellation.load_class((ROOT/cancellation.ACCOUNT_PATH).read_text(encoding='utf-8'), 'Account')
        account, _, ocr = account_fixture(cls, action='CLEAR')
        ocr['strategyID'] = 'arbitrary'
        account._Account__observeOrderResponse(ocr, SYMBOL, 'create', False, 'VIRTUALRANDOM')
        responses = [args[1] for _, args, tags in self.calls if args[0] == 'order_response']
        self.assertEqual(responses, [1])
        self.assertEqual(ocr['nAttempts'], 1)

    def test_waiting_order_skips_detailed_formatting_when_trace_is_disabled(self):
        cls = cancellation.load_class((ROOT/cancellation.ACCOUNT_PATH).read_text(encoding='utf-8'), 'Account')
        account, _, _ = account_fixture(cls)
        account._Account__coreLog = Mock()
        account._Account__coreLog.isEnabledFor.return_value = False
        with patch.object(cancellation.order_formatting, 'getFormattedOCRString') as formatted:
            account._Account__trade_checkTrade(SYMBOL, 0.0, None)
        formatted.assert_not_called()
        self.assertIn('OCR Waiting', account._Account__logger.call_args.kwargs['message'])
        self.assertNotIn('\n', account._Account__logger.call_args.kwargs['message'])

    def test_price_and_time_skips_apply_to_arbitrary_account(self):
        paper_timing.skip('OTHER_ACCOUNT', SYMBOL, 1800000000, 'expired_price', deviation=.006)
        paper_timing.skip('OTHER_ACCOUNT', SYMBOL, 1800000000, 'expired_time')
        self.assertEqual([kw['reason'] for _, args, kw in self.calls], ['expired_price', 'expired_time'])

    def test_arbitrary_account_timing_exports_shared_metrics(self):
        analysis = {'OPENTIME': 1800000000}
        paper_timing.receive(analysis, SYMBOL, 1, False)
        with patch.object(paper_timing.time, 'perf_counter_ns', return_value=2):
            paper_timing.enqueue('ORDINARY_ACCOUNT', SYMBOL, analysis)
        paper_timing.begin('ORDINARY_ACCOUNT', 3, 3, 4, ())
        paper_timing._rounds['ORDINARY_ACCOUNT'].update(update=5, handling=6)
        with patch.object(paper_timing.time, 'perf_counter_ns', return_value=7):
            checkpoint = paper_timing.take('ORDINARY_ACCOUNT', SYMBOL, analysis)
        paper_timing.decision(checkpoint, 8, 9)
        message = paper_timing.end('ORDINARY_ACCOUNT')
        self.assertIsNone(message)
        names = [args[0] for _, args, _ in self.calls]
        self.assertIn('tm_to_decision_ms', names)
        self.assertIn('account_update_round_ms', names)
        self.assertNotIn('ORDINARY_ACCOUNT', repr(self.calls))

    def test_arbitrary_tm_analysis_receipt_distinguishes_unsampled_from_missing(self):
        from live.core.market_analysis import currency_analyses
        from test_live_analysis_latency import receiver
        manager = receiver(currency_analyses, 'ARBITRARY_ANALYSIS')
        for opened in (1800000000, 1800000060):
            manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', 'ARBITRARY_ANALYSIS',
                {'OPENTIME': opened, 'KLINE_CLOSEPRICE': 1.0}, generationID=1)
        received = [item for item in self.calls if item[1][0] == 'analysis_tm_received']
        self.assertEqual(len(received), 2)
        self.assertFalse(any(args[0] == 'analysis_timing_unavailable' for _, args, _ in self.calls))
        self.assertNotIn('paperLatestAnalysis', manager._CurrencyAnalyses__linearizedAnalyses['ARBITRARY_ANALYSIS'])
        state = manager._CurrencyAnalyses__linearizedAnalyses['ARBITRARY_ANALYSIS']
        status = manager.getDiagnosticStatus()[0]
        self.assertEqual(status['latestOutputTimestamp'], 1800000060)
        self.assertEqual(status['received_ns'], state['received_ns'])
        self.assertIs(state['latestAnalysis'], state['data'][1800000060])
        manager = receiver(currency_analyses, 'ARBITRARY_ANALYSIS')
        phase = sum('BTCUSDT'.encode('utf-8')) % 5
        manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', 'ARBITRARY_ANALYSIS',
            {'OPENTIME': 1800000000+phase*60, 'KLINE_CLOSEPRICE': 1.0}, generationID=1)
        missing = [tags['reason'] for _, args, tags in self.calls if args[0] == 'analysis_timing_unavailable']
        self.assertEqual(missing, ['eligible_sample_unobserved'])

    def test_fill_quantity_and_fee_checks_export_only_classifications_for_custom_strategy(self):
        fills = MeasurementFills()
        self.assertTrue(fills.register('private-client-id', symbol=SYMBOL, sent_ms=10))
        fills.response('private-client-id', 11, outcome='acknowledged')
        event = dict(e='ORDER_TRADE_UPDATE', E=12, o=dict(c='private-client-id', s=SYMBOL,
            X='FILLED', x='TRADE', t=1, m=True, n='0.003', N='USDT', rp='1.2', l='2', z='3'))
        fills.observe(event, 13)
        fills.observe(event, 14)
        names = [args[0] for _, args, kw in self.calls]
        self.assertIn('fill_quantity_unverified', names)
        self.assertIn('order_fill_duplicate', names)
        exported = repr(self.calls)
        self.assertNotIn('private-client-id', exported)
        self.assertNotIn('0.003', exported)

    def test_scalar_virtual_reconciliation_uses_existing_rows_with_details_disabled(self):
        observer = VirtualAccountDiagnostics()
        row = {'quantity': 2, 'entryPrice': 1}
        with patch.object(diagnostics, 'option', return_value=False):
            observer.account(SYMBOL, row, {})
            self.assertIn(SYMBOL, observer.pending)
        with patch.object(diagnostics, 'option', return_value=True):
            observer.account(SYMBOL, row, {})
            observer.check({SYMBOL: dict(row, quantity=1)})
            observer.account(SYMBOL, row, {})
            observer.check({SYMBOL: row})
        names = [(kind, args[0]) for kind, args, _ in self.calls]
        self.assertIn(('incident', 'virtual_position_mismatch'), names)
        self.assertIn(('recover', 'virtual_position_mismatch'), names)
        self.assertFalse(observer.pending)

    def test_general_fill_roundtrip_requires_flat_baseline_and_following_flat_snapshot(self):
        observer = MeasurementFills()
        observer.snapshot({'positions': [dict(symbol=SYMBOL, positionAmt='0')]}, 40, 50)
        observer.register('private-entry', symbol=SYMBOL, sent_ms=60, action='ENTRY')
        with patch.object(time, 'perf_counter_ns', return_value=1000000):
            observer.response('private-entry', 70, outcome='acknowledged')
        entry = dict(e='ORDER_TRADE_UPDATE', E=80, o=dict(c='private-entry', s=SYMBOL,
            X='FILLED', x='TRADE', t=1, S='BUY', m=True, n='0.01', N='USDT', rp='0', l='2', z='2'))
        with patch.object(time, 'perf_counter_ns', return_value=21000000):
            observer.observe(entry, 90)
        observer.observe(entry, 91)
        observer.snapshot({'positions': [dict(symbol=SYMBOL, positionAmt='2')]}, 100, 110)
        observer.register('private-exit', symbol=SYMBOL, sent_ms=120, action='CLEAR')
        exit_event = dict(e='ORDER_TRADE_UPDATE', E=130, o=dict(c='private-exit', s=SYMBOL,
            X='FILLED', x='TRADE', t=2, S='SELL', m=False, n='0.02', N='USDT', rp='1.5', l='2', z='2'))
        with patch.object(diagnostics, 'option', return_value=True):
            observer.observe(exit_event, 140)
            self.assertFalse(any(args[0] == 'order_roundtrip' for _, args, _ in self.calls))
            observer.snapshot({'positions': [dict(symbol=SYMBOL, positionAmt='0')]}, 145, 150)
            observer.snapshot({'positions': [dict(symbol=SYMBOL, positionAmt='0')]}, 160, 170)
        trips = [args for _, args, _ in self.calls if args[0] == 'order_roundtrip']
        net = [args[1] for _, args, _ in self.calls if args[0] == 'order_roundtrip_net_pnl']
        self.assertEqual(len(trips), 1)
        self.assertEqual(net, [1.47])
        self.assertEqual([args[1] for _, args, _ in self.calls if args[0] == 'order_response_to_fill_ms'], [20])
        self.assertNotIn('private-entry', repr(self.calls))
        self.assertNotIn('private-exit', repr(self.calls))

    def test_general_roundtrip_gap_foreign_fill_and_missing_currency_do_not_invent_net_pnl(self):
        for disruption in ('gap', 'foreign', 'no_baseline', 'missing_fee', 'other_currency'):
            self.calls.clear()
            observer = MeasurementFills()
            if disruption != 'no_baseline':
                observer.snapshot({'positions': [dict(symbol=SYMBOL, positionAmt='0')]}, 40, 50)
            observer.register('entry', symbol=SYMBOL, sent_ms=60, action='ENTRY')
            observer.observe(dict(e='ORDER_TRADE_UPDATE', E=80, o=dict(c='entry', s=SYMBOL,
                X='FILLED', x='TRADE', t=1, S='BUY', m=True, n='0.01', N='USDT', rp='0', l='2', z='2')), 90)
            if disruption == 'gap':
                observer.gap()
            elif disruption == 'foreign':
                observer.observe(dict(e='ORDER_TRADE_UPDATE', o=dict(c='manual', s=SYMBOL, x='TRADE')), 100)
            observer.register('exit', symbol=SYMBOL, sent_ms=120, action='CLEAR')
            with patch.object(diagnostics, 'option', return_value=True):
                observer.observe(dict(e='ORDER_TRADE_UPDATE', E=130, o=dict(c='exit', s=SYMBOL,
                    X='FILLED', x='TRADE', t=2, S='SELL', m=False,
                    n=None if disruption == 'missing_fee' else '0.02',
                    N='BNB' if disruption == 'other_currency' else 'USDT', rp='1.5', l='2', z='2')), 140)
                observer.snapshot({'positions': [dict(symbol=SYMBOL, positionAmt='0')]}, 145, 150)
            self.assertFalse(any(args[0] == 'order_roundtrip_net_pnl' for _, args, _ in self.calls), disruption)
            if disruption in ('gap', 'foreign', 'no_baseline'):
                self.assertFalse(any(args[0] == 'order_roundtrip' for _, args, _ in self.calls), disruption)

    def test_general_account_mismatch_recovers_without_capacity_eviction(self):
        observer = MeasurementFills(capacity=1)
        observer.snapshot({'positions': [dict(symbol=SYMBOL, positionAmt='0')]}, 40, 50)
        observer.register('first', symbol=SYMBOL, sent_ms=60, action='ENTRY')
        observer.observe(dict(e='ORDER_TRADE_UPDATE', E=80, o=dict(c='first', s=SYMBOL,
            X='FILLED', x='TRADE', t=1, S='BUY', m=True, n='0.01', N='USDT', rp='0', l='2', z='2')), 90)
        observer.snapshot({'positions': [dict(symbol=SYMBOL, positionAmt='3')]}, 100, 110)
        observer.snapshot({'positions': [dict(symbol=SYMBOL, positionAmt='3')]}, 120, 130)
        self.assertNotIn(('recover', 'order_account_mismatch'), [(kind, args[0]) for kind, args, _ in self.calls])
        observer.snapshot({'positions': [dict(symbol=SYMBOL, positionAmt='2')]}, 135, 138)
        self.assertIn(('incident', 'order_account_mismatch'), [(kind, args[0]) for kind, args, _ in self.calls])
        self.assertIn(('recover', 'order_account_mismatch'), [(kind, args[0]) for kind, args, _ in self.calls])
        self.assertTrue(observer.register('rejection', symbol=SYMBOL, sent_ms=140))
        observer.response('rejection', 150, observed=True, outcome='rejected')
        self.assertTrue(observer.register('replacement', symbol=SYMBOL, sent_ms=160))
        self.assertEqual(len(observer._orders), 3)

    def test_virtual_parity_separates_accounts_with_opaque_workers(self):
        first, second = VirtualAccountDiagnostics('PRIVATE_FIRST'), VirtualAccountDiagnostics('PRIVATE_SECOND')
        position = dict(quantity=1, entryPrice=10)
        first.account(SYMBOL, position, {})
        first.check({SYMBOL: dict(position, quantity=2)})
        second.account(SYMBOL, position, {})
        second.check({SYMBOL: position})
        self.assertNotEqual(first.worker, second.worker)
        incident = next(tags for kind, args, tags in self.calls
                        if kind == 'incident' and args[0] == 'virtual_position_mismatch')
        self.assertEqual(incident['worker'], first.worker)
        self.assertNotIn('PRIVATE_FIRST', repr(self.calls))
        self.assertNotIn('PRIVATE_SECOND', repr(self.calls))

    def test_virtual_configuration_and_transfer_events_have_scalar_parity(self):
        observer = VirtualAccountDiagnostics()
        position = dict(quantity=2, entryPrice=10, leverage=5, isolated=True,
                        isolatedWalletBalance=4, quoteAsset='USDT')
        observer.config(SYMBOL, position)
        observer.balance('USDT', dict(crossWalletBalance=20))
        changed = dict(position, leverage=6, isolatedWalletBalance=3)
        observer.check({SYMBOL: changed}, {'USDT': dict(crossWalletBalance=19)})
        fields = [tags for kind, args, tags in self.calls
                  if kind == 'observe' and args[0] == 'virtual_position_field_reconciliation']
        self.assertEqual({row['code'] for row in fields if row['result'] == 'mismatch'},
                         {'leverage', 'isolatedWalletBalance'})
        self.assertIn(('incident', 'virtual_wallet_mismatch'), [(kind, args[0]) for kind, args, _ in self.calls])
        observer.config(SYMBOL, position)
        observer.balance('USDT', dict(crossWalletBalance=20))
        observer.check({SYMBOL: position}, {'USDT': dict(crossWalletBalance=20)})
        names = [(kind, args[0]) for kind, args, _ in self.calls]
        self.assertIn(('recover', 'virtual_position_mismatch'), names)
        self.assertIn(('recover', 'virtual_wallet_mismatch'), names)
        self.assertNotIn('crossWalletBalance', repr([tags for _, _, tags in self.calls]))

    def test_virtual_roundtrip_counts_and_wallet_reconciliation_do_not_require_detail_export(self):
        observer = VirtualAccountDiagnostics()
        opened = dict(quantity=2, entryPrice=1, quoteAsset='USDT')
        flat = dict(quantity=0, entryPrice=None, quoteAsset='USDT')
        with patch.object(diagnostics, 'option', return_value=False):
            observer.fill(SYMBOL, 0, 2, 2, 0, .01, 'USDT', 'LIMIT')
            observer.account(SYMBOL, opened, dict(crossWalletBalance=99.99))
            observer.check({SYMBOL: opened}, {'USDT': dict(crossWalletBalance=99.99)})
            observer.fill(SYMBOL, 2, 0, 2, 1.5, .02, 'USDT', 'MARKET')
            observer.account(SYMBOL, flat, dict(crossWalletBalance=101.47))
            observer.check({SYMBOL: flat}, {'USDT': dict(crossWalletBalance=101.46)})
            observer.account(SYMBOL, flat, dict(crossWalletBalance=101.47))
            observer.check({SYMBOL: flat}, {'USDT': dict(crossWalletBalance=101.47)})
        names = [(kind, args[0]) for kind, args, _ in self.calls]
        self.assertEqual(names.count(('observe', 'order_roundtrip')), 1)
        self.assertIn(('incident', 'virtual_wallet_mismatch'), names)
        self.assertIn(('recover', 'virtual_wallet_mismatch'), names)
        self.assertNotIn(('observe', 'order_fill_realized_pnl'), names)


if __name__ == '__main__':
    unittest.main()
