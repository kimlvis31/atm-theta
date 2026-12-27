"""Offline passive paper stream integration. Run through tests/run_tests.py.

Fixtures use only in-memory accounts and deterministic random inputs. No IPC,
server, credentials, storage, network or real order boundary is constructed.
"""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from common import constants
from live.core.trading.paper.account_virtual_server import VirtualAccount


SYMBOL = 'SHADOWUSDT'
MODULE = 'live.core.trading.paper.account_virtual_server'


def make_account(localID='ORDINARY_VIRTUAL', count=1, active=0, independent_shadow=False):
    """Reusable fixture for the separate supervisor performance coverage."""
    symbols = [SYMBOL] + ['SHADOW' + str(index) + 'USDT' for index in range(1, count)]
    precisions = {'quantity': 3, 'price': 4, 'quote': 8}
    currencies = {symbol: {'quoteAsset': 'USDT', 'contractType': 'PERPETUAL',
                           'precisions': precisions.copy(), 'info_server': {'status': 'TRADING'}}
                  for symbol in symbols}
    positions = {symbol: {'quantity': 1.0 if index < active else 0,
                           'entryPrice': 100.0 if index < active else None,
                           'leverage': 10, 'isolated': True,
                           'isolatedWalletBalance': 20.0 if index < active else 0,
                           'quoteAsset': 'USDT', 'contractType': 'PERPETUAL',
                           'precisions': precisions.copy()}
                 for index, symbol in enumerate(symbols)}
    account = VirtualAccount({'print_Update': True, 'print_Warning': True, 'print_Error': True},
                             currencies, localID,
                             {'USDT': {'crossWalletBalance': 1000000.0}}, positions)
    if independent_shadow:
        from live.core.trading.paper.account_shadow_stream import PaperAccountShadow
        account._VirtualAccount__shadow = PaperAccountShadow(
            localID, account._VirtualAccount__assets, account._VirtualAccount__positions,
            account._VirtualAccount__logger)
    for symbol in symbols:
        account.onKlineStreamReceival(symbol, kline())
    return account


def kline(price=100.0, high=101.0, low=99.0, opened=1):
    result = [0] * 24
    for index, value in ((constants.KLINDEX_OPENTIME, opened),
                         (constants.KLINDEX_OPENPRICE, price),
                         (constants.KLINDEX_HIGHPRICE, high),
                         (constants.KLINDEX_LOWPRICE, low),
                         (constants.KLINDEX_CLOSEPRICE, price)):
        result[index] = value
    return result


def force_compare(account):
    bridge = account._VirtualAccount__shadow
    bridge.nextCompare = 0
    bridge.check(account.getAssets, account.getPositions)
    return bridge.lastResult


def order(account, client='test-order', kind='LIMIT', price=90.0, side='BUY', quantity=2.0):
    account.createOrder(SYMBOL, {'newClientOrderId': client, 'type': kind,
                                 'price': price, 'side': side, 'quantity': quantity}, client)


class PaperShadowTests(unittest.TestCase):
    @staticmethod
    def make_account(*args, **kwargs):
        return make_account(*args, independent_shadow=True, **kwargs)

    def setUp(self):
        diagnostics = patch('common.diagnostics.enabled', return_value=False)
        diagnostics.start()
        self.addCleanup(diagnostics.stop)
        self.random = patch(MODULE + '.random.randint', return_value=0)
        self.partial = patch(MODULE + '.random.random', return_value=0.9)
        self.random.start()
        self.partial.start()
        self.addCleanup(self.random.stop)
        self.addCleanup(self.partial.stop)

    def assertParity(self, account):
        result = force_compare(account)
        self.assertFalse(account._VirtualAccount__shadow.failed, result)
        self.assertIn('mismatches', result)
        self.assertEqual(result['mismatches'], 0, result)
        return result

    def test_diagnostics_toggle_applies_to_every_virtual_account(self):
        from live.core.trading.paper.account_diagnostics import VirtualAccountDiagnostics
        for localID in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03', 'ORDINARY_VIRTUAL'):
            with patch('common.diagnostics.enabled', return_value=False):
                self.assertIsNone(make_account(localID)._VirtualAccount__shadow)
            with patch('common.diagnostics.enabled', return_value=True):
                self.assertIsInstance(make_account(localID)._VirtualAccount__shadow, VirtualAccountDiagnostics)

    def test_order_cancel_config_and_transfer(self):
        account = self.make_account()
        account.process()
        self.assertParity(account)
        account.updateMarginType(SYMBOL, 'CROSSED', 'margin')
        account.updateLeverage(SYMBOL, 5, 'leverage')
        order(account)
        account.transferBalance('USDT', 123.25)
        account.process()
        self.assertParity(account)
        self.assertEqual(account._VirtualAccount__shadow.counts['order_events'], 1)
        account.cancelOrder(SYMBOL, 'test-order', 'cancel')
        account.process()
        self.assertParity(account)
        self.assertEqual(account._VirtualAccount__shadow.counts['order_events'], 2)

    def test_partial_then_full_fill_and_close(self):
        account = self.make_account()
        account.process()
        order(account, price=98.0)
        account.process()
        account.onKlineStreamReceival(SYMBOL, kline(low=97.0, opened=2))
        with patch(MODULE + '.random.random', return_value=0), patch(MODULE + '.random.uniform', return_value=0.5):
            account.process()
        self.assertEqual(account.getPositions()[0]['positionAmt'], 1.0)
        self.assertParity(account)
        account.process()
        self.assertEqual(account.getPositions()[0]['positionAmt'], 2.0)
        self.assertParity(account)
        order(account, client='close', kind='MARKET', side='SELL')
        account.process()
        self.assertEqual(account.getPositions()[0]['positionAmt'], 0)
        self.assertParity(account)

    def test_baseline_outputs_and_random_sequence_unchanged(self):
        baseline, observed = self.make_account(), self.make_account()
        baseline._VirtualAccount__shadow = None
        for account in (baseline, observed):
            order(account, kind='MARKET')
        before = deepcopy(observed.getPositions())
        self.assertEqual(baseline.process(), observed.process())
        self.assertEqual(baseline.getPositions(), observed.getPositions())
        self.assertEqual(baseline.getAssets(), observed.getAssets())
        self.assertNotEqual(before, observed.getPositions())
        self.assertParity(observed)

    def test_new_symbol_metadata_and_mark_are_source_driven(self):
        account = self.make_account()
        account.process()
        currency = deepcopy(account._VirtualAccount__currencies[SYMBOL])
        account._VirtualAccount__currencies['ADDEDUSDT'] = currency
        account.onNewCurrency('ADDEDUSDT')
        account.onKlineStreamReceival('ADDEDUSDT', kline())
        account.process()
        self.assertParity(account)

    def test_failed_stream_and_delist_cannot_claim_pass(self):
        account = self.make_account(active=1)
        bridge = account._VirtualAccount__shadow
        with patch.object(bridge.shadow, 'onEvent', side_effect=RuntimeError('private data')):
            account.updateLeverage(SYMBOL, 7, 'leverage')
            account.process()
        self.assertTrue(bridge.failed)
        self.assertEqual(force_compare(account)['status'], 'invalid')
        account = self.make_account(active=1)
        account._VirtualAccount__currencies[SYMBOL]['info_server']['status'] = 'REMOVED'
        account.process()
        self.assertEqual(force_compare(account)['status'], 'invalid')

    def test_liquidation_emits_source_position_and_wallet(self):
        account = self.make_account(active=1)
        account.onKlineStreamReceival(SYMBOL, kline(low=70.0))
        account.process()
        self.assertEqual(account.getPositions()[0]['positionAmt'], 0)
        self.assertGreater(account._VirtualAccount__shadow.counts['account_events'], 0)
        self.assertParity(account)

    def test_unexpected_public_hook_failure_keeps_authoritative_result(self):
        baseline, observed = self.make_account(), self.make_account()
        baseline._VirtualAccount__shadow = None
        for account in (baseline, observed):
            order(account, kind='MARKET')
        with patch.object(observed._VirtualAccount__shadow, 'account', side_effect=RuntimeError('hook')):
            self.assertEqual(baseline.process(), observed.process())
        self.assertEqual(baseline.getAssets(), observed.getAssets())
        self.assertEqual(baseline.getPositions(), observed.getPositions())
        self.assertEqual(force_compare(observed)['status'], 'invalid')

    def test_dropped_source_event_stays_a_mismatch(self):
        account = self.make_account()
        account.process()
        self.assertParity(account)
        bridge = account._VirtualAccount__shadow
        order(account, kind='MARKET')
        with patch.object(bridge, 'account', return_value=None):
            account.process()
        first = force_compare(account)
        self.assertGreater(first['mismatches'], 0, first)
        self.assertEqual(first['status'], 'mismatch')
        second = force_compare(account)
        self.assertGreater(second['mismatches'], 0, second)
        self.assertEqual(second['status'], 'mismatch')

    def test_aggregate_diagnostics_do_not_expose_payload(self):
        account = self.make_account()
        bridge = account._VirtualAccount__shadow
        records = []
        bridge.logger = lambda **kwargs: records.append(kwargs)
        account.process()
        order(account, client='SENSITIVE_CLIENT_ORDER')
        account.process()
        bridge.nextLog = 0
        bridge.check(account.getAssets, account.getPositions)
        self.assertEqual(len(records), 1)
        text = records[0]['message']
        self.assertIn('AccountShadow', text)
        self.assertNotIn('SENSITIVE_CLIENT_ORDER', text)
        self.assertNotIn('crossWalletBalance', text)
        self.assertNotIn('1000000', text)

    def test_order_status_counts_and_engine_window_deltas(self):
        account = self.make_account()
        bridge = account._VirtualAccount__shadow
        account.process()
        order(account, price=98.0)
        account.process()
        account.onKlineStreamReceival(SYMBOL, kline(low=97.0, opened=2))
        with patch(MODULE + '.random.random', return_value=0), patch(MODULE + '.random.uniform', return_value=0.5):
            account.process()
        account.process()
        order(account, client='cancel-me', side='SELL', price=110)
        account.process()
        account.cancelOrder(SYMBOL, 'cancel-me', 'cancel')
        account.process()
        records = []
        bridge.logger = lambda **kwargs: records.append(json.loads(kwargs['message'].split(' ', 1)[1]))
        counters = {'duplicates': 2, 'stale': 3, 'malformed': 4, 'invalidations': 5}
        with patch.object(bridge.shadow, 'getDiagnostics', return_value=counters):
            bridge.nextLog = 0
            bridge.check(account.getAssets, account.getPositions)
            counts = records[-1]['counts']
            self.assertEqual(counts['order_NEW'], 2)
            for status in ('PARTIALLY_FILLED', 'FILLED', 'CANCELED'):
                self.assertEqual(counts['order_' + status], 1)
            for field, count in counters.items():
                self.assertEqual(counts['stream_' + field], count)
            bridge.nextLog = 0
            bridge.check(account.getAssets, account.getPositions)
            for field in counters:
                self.assertEqual(records[-1]['counts']['stream_' + field], 0)
            counters['duplicates'] += 1
            bridge.failed = True
            bridge.nextLog = 0
            bridge.check(account.getAssets, account.getPositions)
            self.assertEqual(records[-1]['counts']['stream_duplicates'], 1)
            self.assertEqual(records[-1]['counts']['stream_invalidations'], 0)

    def test_actual_virtual_account_logger_receives_small_message(self):
        account = self.make_account()
        account.process()
        bridge = account._VirtualAccount__shadow
        bridge.nextLog = 0
        with patch('builtins.print') as output:
            bridge.check(account.getAssets, account.getPositions)
        self.assertEqual(output.call_count, 1)
        text = output.call_args.args[0]
        self.assertIn('TRADEMANAGER-VIRTUALACCOUNT', text)
        self.assertIn('AccountShadow', text)
        self.assertLess(len(text), 4096)

    def test_silent_engine_invalidation_never_reseeds_from_comparison(self):
        for event in ({'e': 'STREAM_GAP'}, {'e': 'ACCOUNT_UPDATE', 'E': 1, 'T': 1}):
            with self.subTest(event=event['e']):
                account = self.make_account()
                account.process()
                bridge = account._VirtualAccount__shadow
                bridge.shadow.onEvent(event)
                bridge.logger = lambda **kwargs: None
                bridge.nextCompare = float('inf')
                bridge.nextLog = 0
                bridge.check(account.getAssets, account.getPositions)
                with patch.object(bridge.shadow, 'compare', side_effect=AssertionError('must not reseed')) as compare:
                    self.assertEqual(force_compare(account)['status'], 'invalid')
                    self.assertEqual(force_compare(account)['status'], 'invalid')
                    compare.assert_not_called()
                self.assertTrue(bridge.failed)

    def test_missing_state_raises_warning_summary(self):
        account = self.make_account()
        account.process()
        bridge = account._VirtualAccount__shadow
        records = []
        bridge.logger = lambda **kwargs: records.append(kwargs)
        bridge.nextCompare = bridge.nextLog = 0
        report = {'status': 'mismatch', 'mismatches': 0, 'missing': 1}
        with patch.object(bridge.shadow, 'compare', return_value=report):
            bridge.check(account.getAssets, account.getPositions)
        self.assertEqual(records[-1]['logType'], 'Warning')
        self.assertEqual(json.loads(records[-1]['message'].split(' ', 1)[1])['counts']['missing'], 1)


if __name__ == '__main__':
    raise SystemExit('Run with tests/run_tests.py test_paper_shadow')
