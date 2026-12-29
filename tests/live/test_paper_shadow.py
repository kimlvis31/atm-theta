"""Offline production virtual accounts; run through tests/run_tests.py.

No server, account connection, persistence or generated source files are used.
"""
from copy import deepcopy
from pathlib import Path
import json
import random
import subprocess
import types
import unittest
from unittest.mock import patch

from common import constants, diagnostics
from common.trade_core import fees
from live.core.trading.paper import account_virtual_server as current
from live.core.trading.paper.account_diagnostics import VirtualAccountDiagnostics


SYMBOL = 'SHADOWUSDT'
MODULE = 'live.core.trading.paper.account_virtual_server'


def make_account(localID='ORDINARY_VIRTUAL', count=1, active=0, module=current):
    """Use the normal constructor and current diagnostics setting."""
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
    account = module.VirtualAccount({'print_Update': True, 'print_Warning': True, 'print_Error': True},
                                    currencies, localID,
                                    {'USDT': {'crossWalletBalance': 1000000.0}}, positions)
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
    observer = account._VirtualAccount__shadow
    observer.nextCompare = 0
    observer.check(account._VirtualAccount__positions, account._VirtualAccount__assets)
    return observer.lastResult


def order(account, client='test-order', kind='LIMIT', price=90.0, side='BUY', quantity=2.0):
    account.createOrder(SYMBOL, {'newClientOrderId': client, 'type': kind,
                                 'price': price, 'side': side, 'quantity': quantity}, client)


def original_module():
    """Compile the specified original revision unchanged and only in memory."""
    path = 'src/live/core/trading/paper/account_virtual_server.py'
    source = subprocess.check_output(['git', 'show', '0739096:' + path],
                                     cwd=Path(__file__).resolve().parents[2])
    module = types.ModuleType('virtual_account_0739096')
    exec(compile(source, '0739096:' + path, 'exec'), module.__dict__)
    return module


class PaperShadowTests(unittest.TestCase):
    make_account = staticmethod(make_account)

    def setUp(self):
        self.calls = []
        for name in ('observe', 'incident', 'recover'):
            mock = patch.object(diagnostics, name,
                side_effect=lambda *args, _kind=name, **tags: self.calls.append((_kind, args, tags)))
            mock.start()
            self.addCleanup(mock.stop)
        for target, value in (('common.diagnostics.enabled', True),
                              ('common.diagnostics.option', False),
                              (MODULE + '.random.randint', 0),
                              (MODULE + '.random.random', 0.9)):
            mock = patch(target, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def assertParity(self, account):
        result = force_compare(account)
        self.assertFalse(account._VirtualAccount__shadow.failed, result)
        self.assertEqual(result['mismatches'], 0, result)
        self.assertEqual(result['missing'], 0, result)
        return result

    def test_diagnostics_toggle_applies_to_every_virtual_account(self):
        for localID in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03', 'ORDINARY_VIRTUAL'):
            with patch.object(diagnostics, 'enabled', return_value=False):
                account = make_account(localID)
                self.assertIsNone(account._VirtualAccount__shadow)
            account.process()
            first = account._VirtualAccount__shadow
            self.assertIsInstance(first, VirtualAccountDiagnostics)
            self.assertParity(account)
            with patch.object(diagnostics, 'enabled', return_value=False), \
                 patch.object(first.shadow, 'compare', side_effect=AssertionError('disabled compare')) as compare:
                account.process()
                compare.assert_not_called()
                self.assertIsNone(account._VirtualAccount__shadow)
            account.process()
            self.assertIsNot(first, account._VirtualAccount__shadow)

    def test_order_cancel_config_and_transfer(self):
        account = make_account()
        account.process()
        self.assertParity(account)
        account.updateMarginType(SYMBOL, 'CROSSED', 'margin')
        account.updateLeverage(SYMBOL, 5, 'leverage')
        order(account)
        account.transferBalance('USDT', 123.25)
        account.process()
        self.assertParity(account)
        account.cancelOrder(SYMBOL, 'test-order', 'cancel')
        account.process()
        self.assertParity(account)
        states = [tags['stage'] for kind, args, tags in self.calls
                  if kind == 'observe' and args[0] == 'virtual_order_event']
        self.assertEqual(states, ['NEW', 'CANCELED'])

    def test_partial_then_full_fill_and_close(self):
        account = make_account()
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
        self.assertEqual(sum(args[0] == 'order_roundtrip' for _, args, _ in self.calls), 1)

    def test_new_symbol_metadata_and_mark_are_source_driven(self):
        account = make_account()
        account.process()
        account._VirtualAccount__currencies['ADDEDUSDT'] = deepcopy(account._VirtualAccount__currencies[SYMBOL])
        account.onNewCurrency('ADDEDUSDT')
        account.onKlineStreamReceival('ADDEDUSDT', kline())
        account.process()
        self.assertParity(account)
        observer = account._VirtualAccount__shadow
        self.assertEqual(observer.shadow._metadata['ADDEDUSDT'],
                         ('USDT', {'quantity': 3, 'price': 4, 'quote': 8}))
        self.assertEqual(observer.markPrices['ADDEDUSDT'], 100)

    def test_failed_stream_and_delist_cannot_claim_pass(self):
        account = make_account(active=1)
        observer = account._VirtualAccount__shadow
        with patch.object(observer.shadow, 'onEvent', side_effect=RuntimeError('private data')):
            account.updateLeverage(SYMBOL, 7, 'leverage')
            account.process()
        self.assertTrue(observer.failed)
        self.assertEqual(force_compare(account)['status'], 'invalid')
        self.assertNotIn('private data', repr(self.calls))
        account = make_account(active=1)
        account._VirtualAccount__currencies[SYMBOL]['info_server']['status'] = 'REMOVED'
        account.process()
        self.assertEqual(force_compare(account)['status'], 'invalid')

    def test_liquidation_emits_source_position_and_wallet(self):
        account = make_account(active=1)
        account.onKlineStreamReceival(SYMBOL, kline(low=70.0))
        account.process()
        self.assertEqual(account.getPositions()[0]['positionAmt'], 0)
        self.assertTrue(any(args[0] == 'virtual_account_event' and tags.get('stage') == 'INSURANCE_CLEAR'
                            for _, args, tags in self.calls))
        self.assertParity(account)

    def test_unexpected_public_hook_failure_keeps_authoritative_result(self):
        with patch.object(diagnostics, 'enabled', return_value=False):
            baseline = make_account()
        observed = make_account()
        for account in (baseline, observed):
            order(account, kind='MARKET')
        with patch.object(diagnostics, 'enabled', return_value=False):
            expected = baseline.process()
        with patch.object(observed._VirtualAccount__shadow, 'account', side_effect=RuntimeError('PRIVATE_HOOK')):
            self.assertEqual(expected, observed.process())
        self.assertEqual(baseline.getAssets(), observed.getAssets())
        self.assertEqual(baseline.getPositions(), observed.getPositions())
        self.assertEqual(force_compare(observed)['status'], 'invalid')
        self.assertNotIn('PRIVATE_HOOK', repr(self.calls))

    def test_dropped_source_event_stays_a_mismatch(self):
        account = make_account()
        account.process()
        self.assertParity(account)
        observer = account._VirtualAccount__shadow
        order(account, kind='MARKET')
        with patch.object(observer, 'account', return_value=None):
            account.process()
        for _ in range(2):
            result = force_compare(account)
            self.assertGreater(result['mismatches'], 0, result)
            self.assertEqual(result['status'], 'mismatch')
        incidents = [args[0] for kind, args, _ in self.calls if kind == 'incident']
        self.assertEqual(incidents.count('account_stream_mismatch'), 1)

    def test_aggregate_diagnostics_do_not_expose_payload(self):
        account = make_account('PRIVATE_ACCOUNT_ID')
        account.process()
        order(account, client='SENSITIVE_CLIENT_ORDER')
        account.process()
        force_compare(account)
        text = json.dumps(self.calls)
        for secret in ('SENSITIVE_CLIENT_ORDER', 'PRIVATE_ACCOUNT_ID', '1000000'):
            self.assertNotIn(secret, text)
        self.assertTrue(any(args[0] == 'account_stream_comparison_rows' for _, args, _ in self.calls))
        self.assertTrue(all(tags.get('worker') == account._VirtualAccount__shadow.worker
                            for _, args, tags in self.calls if args[0].startswith('account_stream_')))

    def test_order_status_counts_and_engine_window_deltas(self):
        account = make_account()
        account.process()
        order(account, price=98)
        account.process()
        account.onKlineStreamReceival(SYMBOL, kline(low=97, opened=2))
        with patch(MODULE + '.random.random', return_value=0), patch(MODULE + '.random.uniform', return_value=0.5):
            account.process()
        account.process()
        order(account, client='cancel-me', side='SELL', price=110)
        account.process()
        account.cancelOrder(SYMBOL, 'cancel-me', 'cancel')
        account.process()
        states = [tags['stage'] for _, args, tags in self.calls if args[0] == 'virtual_order_event']
        self.assertEqual(states, ['NEW', 'PARTIALLY_FILLED', 'FILLED', 'NEW', 'CANCELED'])
        observer = account._VirtualAccount__shadow
        event = {'e': 'ACCOUNT_UPDATE', 'E': 1, 'T': 1, 'a': {'B': [], 'P': []}}
        observer.shadow.onEvent(event)
        observer.shadow.onEvent(event)
        force_compare(account)
        force_compare(account)
        duplicateRows = [args[1] for _, args, tags in self.calls
                         if args[0] == 'account_stream_comparison_rows' and tags.get('stage') == 'duplicates']
        self.assertEqual(duplicateRows, [1])

    def test_silent_engine_invalidation_never_reseeds_from_comparison(self):
        for event in ({'e': 'STREAM_GAP'}, {'e': 'ACCOUNT_UPDATE', 'E': 1, 'T': 1}):
            with self.subTest(event=event['e']):
                account = make_account()
                account.process()
                observer = account._VirtualAccount__shadow
                observer.shadow.onEvent(event)
                with patch.object(observer.shadow, 'compare', side_effect=AssertionError('must not reseed')) as compare:
                    self.assertEqual(force_compare(account)['status'], 'invalid')
                    self.assertEqual(force_compare(account)['status'], 'invalid')
                    compare.assert_not_called()
                self.assertTrue(observer.failed)

    def test_missing_state_raises_common_incident_and_recovers_only_when_healthy(self):
        account = make_account()
        account.process()
        observer = account._VirtualAccount__shadow
        reports = [dict(status='mismatch', mismatches=0, missing=1, compared=3),
                   dict(status='mismatch', mismatches=1, missing=0, compared=3),
                   dict(status='in-flight', mismatches=0, missing=0, compared=3, inFlight=1),
                   dict(status='matched', mismatches=0, missing=0, compared=3)]
        with patch.object(observer.shadow, 'compare', side_effect=reports):
            for _ in reports:
                force_compare(account)
        transitions = [kind for kind, args, _ in self.calls if args[0] == 'account_stream_mismatch']
        self.assertEqual(transitions, ['incident', 'recover'])

    def test_initialization_failure_is_reported_once_and_trading_continues(self):
        with patch('live.core.trading.paper.account_diagnostics.VirtualAccountDiagnostics',
                   side_effect=RuntimeError('PRIVATE_INIT')) as factory:
            account = make_account()
            order(account, kind='MARKET')
            account.process()
            account.process()
            self.assertEqual(factory.call_count, 1)
        self.assertEqual(account.getPositions()[0]['positionAmt'], 2)
        self.assertEqual(sum(kind == 'incident' and args[0] == 'virtual_account_observation'
                             for kind, args, _ in self.calls), 1)
        self.assertNotIn('PRIVATE_INIT', repr(self.calls))

    def test_diagnostics_emit_failure_cannot_change_fill_outputs(self):
        with patch.object(diagnostics, 'enabled', return_value=False):
            baseline = make_account()
            order(baseline, kind='MARKET')
            responses = baseline.process()
        observed = make_account()
        order(observed, kind='MARKET')
        with patch.object(diagnostics, 'observe', side_effect=RuntimeError('PRIVATE_DIAGNOSTIC')):
            self.assertEqual(observed.process(), responses)
        self.assertEqual(observed.getAssets(), baseline.getAssets())
        self.assertEqual(observed.getPositions(), baseline.getPositions())
        self.assertTrue(observed._VirtualAccount__shadow.failed)


class OriginalVirtualAccountParity(unittest.TestCase):
    """Unchanged original/off/on engines receive the same actual RNG state."""
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.calls = []
        for name in ('observe', 'incident', 'recover'):
            mock = patch.object(diagnostics, name,
                side_effect=lambda *args, _kind=name, **tags: self.calls.append((_kind, args, tags)))
            mock.start()
            self.addCleanup(mock.stop)
        mock = patch.object(diagnostics, 'option', return_value=False)
        mock.start()
        self.addCleanup(mock.stop)
        self.original = original_module()

    @staticmethod
    def seed_for(*, partial=None, creation=False):
        for seed in range(1000):
            rng = random.Random(seed)
            if creation and rng.randint(0, 100) > 95:
                continue
            if partial is None or (rng.random() < .1) == partial:
                return seed
        raise AssertionError('deterministic seed unavailable')

    def accounts(self, active=0):
        result = []
        for module, enabled in ((self.original, False), (current, False), (current, True)):
            with patch.object(diagnostics, 'enabled', return_value=enabled):
                result.append((make_account(active=active, module=module), enabled))
        self.assertIsNone(result[0][0]._VirtualAccount__shadow)
        self.assertIsNone(result[1][0]._VirtualAccount__shadow)
        self.assertIsInstance(result[2][0]._VirtualAccount__shadow, VirtualAccountDiagnostics)
        return result

    def replay(self, accounts, operation, seed):
        results = []
        for account, enabled in accounts:
            random.seed(seed)
            with patch.object(diagnostics, 'enabled', return_value=enabled):
                operation(account)
                responses = account.process()
                if enabled:
                    report = force_compare(account)
                    self.assertFalse(report['mismatches'] or report['missing'], report)
                results.append(deepcopy((responses, account.getAssets(), account.getPositions(),
                                         account._VirtualAccount__assets, account._VirtualAccount__positions,
                                         random.getstate())))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])
        return results[0]

    def test_original_off_on_order_partial_full_close_fees_pnl_and_rng(self):
        accounts = self.accounts()
        self.replay(accounts, lambda account: None, seed=11)
        result = self.replay(accounts, lambda account: order(account, price=98),
                             seed=self.seed_for(creation=True))
        self.assertEqual(result[0][0][0]['orderResult']['status'], 'NEW')
        self.assertEqual(result[2][0]['positionAmt'], 0)
        result = self.replay(accounts,
            lambda account: account.onKlineStreamReceival(SYMBOL, kline(low=97, opened=2)),
            seed=self.seed_for(partial=True))
        self.assertEqual(result[0][0][0]['orderResult']['status'], 'PARTIALLY_FILLED')
        self.assertGreater(result[2][0]['positionAmt'], 0)
        self.assertLess(result[2][0]['positionAmt'], 2)
        partialQuantity = result[2][0]['positionAmt']
        result = self.replay(accounts, lambda account: None, seed=self.seed_for(partial=False))
        self.assertEqual(result[0][0][0]['orderResult']['status'], 'FILLED')
        self.assertEqual(result[2][0]['positionAmt'], 2)
        makerRate = fees.TRADINGFEE['PERPETUAL']['LIMIT']['USDT']
        makerFee = round(partialQuantity*98*makerRate, 8) + round((2-partialQuantity)*98*makerRate, 8)
        self.assertAlmostEqual(result[1][0]['walletBalance'], round(1000000-makerFee, 8), places=8)

        def close(account):
            account.onKlineStreamReceival(SYMBOL, kline(price=110, low=109, high=111, opened=3))
            order(account, client='close', kind='MARKET', side='SELL')

        result = self.replay(accounts, close, seed=self.seed_for(creation=True))
        closePrice = result[0][-1][0]['orderResult']['averagePrice']
        realized = round(2*(closePrice-98), 8)
        takerFee = round(2*closePrice*fees.TRADINGFEE['PERPETUAL']['MARKET']['USDT'], 8)
        self.assertGreater(realized, 0)
        self.assertGreater(takerFee, 0)
        self.assertAlmostEqual(result[1][0]['walletBalance'],
                               round(1000000-makerFee+realized-takerFee, 8), places=8)
        self.assertEqual(result[2][0]['positionAmt'], 0)
        self.assertEqual(result[2][0]['isolatedWallet'], 0)
        result = self.replay(accounts, lambda account: order(account, client='cancel', price=90),
                             seed=self.seed_for(creation=True))
        self.assertEqual(result[0][0][0]['orderResult']['status'], 'NEW')
        result = self.replay(accounts, lambda account: account.cancelOrder(SYMBOL, 'cancel', 'cancel'), seed=13)
        self.assertEqual(result[0][0][0]['orderResult']['status'], 'CANCELED')
        before = result[1][0]['walletBalance']
        result = self.replay(accounts, lambda account: account.transferBalance('USDT', 123.25), seed=17)
        self.assertEqual(result[1][0]['walletBalance'], round(before+123.25, 8))

    def test_original_off_on_liquidation_wallet_position_responses_and_rng(self):
        accounts = self.accounts(active=1)
        self.replay(accounts, lambda account: None, seed=19)
        result = self.replay(accounts,
            lambda account: account.onKlineStreamReceival(SYMBOL, kline(low=70, opened=2)), seed=23)
        self.assertEqual(result[2][0]['positionAmt'], 0)
        self.assertEqual(result[2][0]['isolatedWallet'], 0)
        self.assertNotEqual(result[1][0]['walletBalance'], 1000020)
        self.assertEqual(result[4][SYMBOL]['openOrders'], {})


if __name__ == '__main__':
    raise SystemExit('Run with tests/run_tests.py test_paper_shadow')
