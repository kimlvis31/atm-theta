"""Offline synthetic shadow comparisons; run through tests/run_tests.py."""
import copy
import json
import unittest

from live.core.trading.accounts.account_shadow import AccountShadow


def snapshot(quantity=0, wallet=1000, entry=0, isolated=False):
    assets = [dict(asset='USDT', walletBalance=wallet, crossWalletBalance=wallet,
                   availableBalance=wallet, marginBalance=wallet)]
    positions = [dict(symbol='OFFLINEUSDT', positionAmt=quantity, entryPrice=entry,
                      leverage=10, isolated=isolated, isolatedWallet=0,
                      openOrderInitialMargin=0, positionInitialMargin=0,
                      unrealizedProfit=0, quoteAsset='USDT', precisions={'quote': 8})]
    return assets, positions


def update(stamp=200, quantity=1, wallet=1000, entry=100, isolated=False):
    return dict(e='ACCOUNT_UPDATE', E=stamp, T=stamp,
                a=dict(B=[dict(a='USDT', wb=str(wallet), cw=str(wallet))],
                       P=[dict(s='OFFLINEUSDT', ps='BOTH', pa=str(quantity),
                               ep=str(entry), iw='0', mt='isolated' if isolated else 'cross')]))


def order(stamp=200, status='NEW', executed=0, identity='private-order', quantity=2, price=100):
    return dict(e='ORDER_TRADE_UPDATE', E=stamp, T=stamp,
                o=dict(s='OFFLINEUSDT', i=identity, ps='BOTH', X=status,
                       x='TRADE' if executed else 'NEW', z=str(executed),
                       q=str(quantity), p=str(price), S='BUY'))


class AccountShadowTests(unittest.TestCase):
    def seeded(self, **kwargs):
        shadow = AccountShadow(**kwargs)
        assets, positions = snapshot()
        result = shadow.compare(assets, positions)
        self.assertTrue(result['seeded'])
        self.assertEqual(result['compared'], 0)
        return shadow

    def test_passive_snapshot_and_unobservable_real_fields(self):
        shadow = self.seeded()
        assets, positions = snapshot()
        original = copy.deepcopy((assets, positions))
        result = shadow.compare(assets, positions, audit=True)
        self.assertEqual(result['mismatches'], 0)
        self.assertGreater(result['compared'], 0)
        self.assertGreater(result['notVerified'], 0)
        self.assertEqual(result['coverage']['asset.availableBalance']['compared'], 0)
        self.assertEqual((assets, positions), original)

    def test_native_update_and_mismatch_does_not_reseed(self):
        shadow = self.seeded()
        shadow.onEvent(update(quantity=2))
        assets, positions = snapshot(quantity=1, entry=100)
        first = shadow.compare(assets, positions)
        second = shadow.compare(assets, positions)
        self.assertEqual(first['mismatches'], 1)
        self.assertEqual(second['mismatches'], 1)
        self.assertEqual(first['maxAbsError'], 1)

    def test_duplicate_and_out_of_order_do_not_regress(self):
        shadow = self.seeded()
        event = update(quantity=2)
        shadow.onEvent(event, received_ms=205)
        shadow.onEvent(event, received_ms=206)
        shadow.onEvent(update(stamp=190, quantity=3))
        result = shadow.compare(*snapshot(quantity=2, entry=100))
        self.assertEqual(result['mismatches'], 0)
        self.assertEqual(result['duplicates'], 1)
        self.assertGreater(result['stale'], 0)
        self.assertEqual(result['latency']['mean_ms'], 5)

    def test_same_millisecond_updates_follow_source_order(self):
        shadow = self.seeded()
        shadow.onEvent(update(quantity=1))
        shadow.onEvent(update(quantity=2))
        shadow.onEvent(update(quantity=1))
        self.assertEqual(shadow.compare(*snapshot(quantity=1, entry=100))['mismatches'], 0)

    def test_snapshot_window_is_in_flight_then_resolves(self):
        shadow = self.seeded()
        shadow.onEvent(update(stamp=200, quantity=2))
        result = shadow.compare(*snapshot(), requestStart_ms=190, received_ms=210)
        self.assertEqual(result['mismatches'], 0)
        self.assertGreater(result['inFlight'], 0)
        result = shadow.compare(*snapshot(quantity=2, entry=100), requestStart_ms=220, received_ms=230)
        self.assertEqual(result['mismatches'], 0)
        self.assertEqual(result['inFlight'], 0)

    def test_first_snapshot_does_not_erase_racing_event(self):
        shadow = AccountShadow()
        shadow.onEvent(update(stamp=200, quantity=2))
        shadow.compare(*snapshot(), requestStart_ms=190, received_ms=210)
        result = shadow.compare(*snapshot(quantity=2, entry=100), requestStart_ms=220)
        self.assertEqual(result['mismatches'], 0)

    def test_gap_and_expiry_require_new_seed(self):
        shadow = self.seeded()
        shadow.onEvent(update(quantity=4))
        shadow.invalidate('secret-listen-key-must-not-be-logged')
        result = shadow.compare(*snapshot())
        self.assertTrue(result['seeded'])
        self.assertNotIn('secret', json.dumps(result))
        shadow.onEvent(dict(e='listenKeyExpired', listenKey='never-log-this'))
        self.assertTrue(shadow.compare(*snapshot())['seeded'])

    def test_order_partial_fill_duplicate_cancel_and_late_update(self):
        shadow = self.seeded()
        shadow.onEvent(order())
        partial = order(stamp=210, status='PARTIALLY_FILLED', executed=1)
        shadow.onEvent(partial)
        shadow.onEvent(partial)
        inFlight = shadow.compare(*snapshot())
        self.assertGreater(inFlight['inFlight'], 0)
        shadow.onEvent(update(stamp=211, quantity=1))
        shadow.onEvent(order(stamp=220, status='CANCELED', executed=1))
        shadow.onEvent(order(stamp=205))
        result = shadow.compare(*snapshot(quantity=1, entry=100))
        self.assertEqual(result['fills'], 1)
        self.assertEqual(result['duplicates'], 1)
        self.assertEqual(result['activeOrders'], 0)
        self.assertEqual(result['mismatches'], 0)
        self.assertNotIn('private-order', json.dumps(result))

    def test_configuration_updates_leverage(self):
        shadow = self.seeded()
        shadow.onEvent(dict(e='ACCOUNT_CONFIG_UPDATE', E=200, T=200,
                            ac=dict(s='OFFLINEUSDT', l=20)))
        assets, positions = snapshot()
        positions[0]['leverage'] = '20'
        self.assertEqual(shadow.compare(assets, positions)['mismatches'], 0)

    def test_missing_account_update_expires_and_virtual_is_immediate(self):
        shadow = self.seeded()
        shadow.onEvent(order(stamp=200, status='FILLED', executed=2))
        assets, positions = snapshot(quantity=2, entry=100)
        result = shadow.compare(assets, positions, requestStart_ms=1500)
        self.assertGreater(result['missing'], 0)
        self.assertGreater(result['mismatches'], 0)
        virtual = self.seeded()
        virtual.onEvent(order(stamp=200, status='FILLED', executed=2))
        result = virtual.compare(assets, positions, virtual=True,
                                 markPrices={'OFFLINEUSDT': 100})
        self.assertGreater(result['mismatches'], 0)
        self.assertEqual(result['inFlight'], 0)

    def test_hedge_side_states_are_separate(self):
        assets, positions = snapshot(quantity=1, entry=100)
        positions[0]['positionSide'] = 'LONG'
        short = dict(positions[0], positionSide='SHORT', positionAmt=-2)
        positions.append(short)
        shadow = AccountShadow()
        shadow.compare(assets, positions)
        event = update(quantity=3)
        event['a']['P'][0]['ps'] = 'SHORT'
        shadow.onEvent(event)
        positions[1]['positionAmt'] = 3
        self.assertEqual(shadow.compare(assets, positions)['mismatches'], 0)

    def test_virtual_cross_margin_pnl_and_orders_are_independent(self):
        shadow = self.seeded()
        shadow.onEvent(update(quantity=2, entry=100))
        shadow.onEvent(order(quantity=3, price=100))
        assets, positions = snapshot(quantity=2, entry=100)
        positions[0].update(positionInitialMargin=22, unrealizedProfit=20,
                            openOrderInitialMargin=30)
        assets[0].update(availableBalance=968, marginBalance=1020)
        result = shadow.compare(assets, positions, virtual=True,
                                markPrices={'OFFLINEUSDT': 110})
        self.assertEqual(result['mismatches'], 0)
        self.assertEqual(result['notVerified'], 0)
        self.assertTrue(result['orderInventoryVerified'])
        assets[0]['availableBalance'] = 999
        self.assertEqual(shadow.compare(assets, positions, virtual=True,
                                      markPrices={'OFFLINEUSDT': 110})['mismatches'], 1)

    def test_virtual_isolated_wallet_and_zero_quantity_without_mark(self):
        shadow = self.seeded()
        event = update(quantity=0, entry=0, isolated=True)
        event['a']['P'][0]['iw'] = '50'
        shadow.onEvent(event)
        assets, positions = snapshot(isolated=True)
        positions[0]['isolatedWallet'] = 50
        assets[0].update(walletBalance=1050, marginBalance=1050)
        result = shadow.compare(assets, positions, virtual=True, audit=True)
        self.assertEqual(result['mismatches'], 0)
        self.assertEqual(result['notVerified'], 0)

    def test_missing_mark_and_initial_open_orders_are_unverified(self):
        assets, positions = snapshot(quantity=1, entry=100)
        positions[0]['openOrderInitialMargin'] = 10
        shadow = AccountShadow()
        shadow.compare(assets, positions, virtual=True)
        result = shadow.compare(assets, positions, virtual=True)
        self.assertGreater(result['notVerified'], 0)
        self.assertFalse(result['orderInventoryVerified'])
        self.assertEqual(result['coverage']['asset.availableBalance']['compared'], 0)

    def test_active_history_and_safe_reason_examples(self):
        shadow = self.seeded(maxOrders=2, maxExamples=1)
        for identity in range(5):
            shadow.onEvent(order(stamp=200+identity, identity=identity))
        assets, positions = snapshot(wallet=2000, quantity=10)
        result = shadow.compare(assets, positions, virtual=True)
        self.assertLessEqual(len(result['reasons']), 1)
        self.assertEqual(result['activeOrders'], 5)
        self.assertTrue(result['orderInventoryVerified'])
        json.dumps(result, allow_nan=False)

    def test_periodic_audit_finds_idle_config_drift(self):
        shadow = self.seeded(auditInterval=2)
        assets, positions = snapshot()
        positions[0]['leverage'] = 11
        self.assertEqual(shadow.compare(assets, positions)['mismatches'], 0)
        self.assertEqual(shadow.compare(assets, positions)['mismatches'], 1)

    def test_rest_only_new_position_missing_state_follows_default_audit(self):
        fields = ('quantity', 'entryPrice', 'isolatedWalletBalance', 'isolated', 'leverage')
        for quantity in (0, 2):
            with self.subTest(quantity=quantity):
                shadow = AccountShadow()
                assets, positions = snapshot()
                seeded = shadow.compare(assets, positions)
                self.assertTrue(seeded['seeded'])
                self.assertEqual(seeded['status'], 'seeded')
                self.assertEqual(seeded['events'], 0)
                self.assertEqual(seeded['compared'], 0)
                self.assertEqual(seeded['coverage'], {})
                self.assertFalse(seeded['orderInventoryVerified'])
                positions.append(dict(positions[0], symbol='RESTONLYUSDT',
                                      positionAmt=quantity, entryPrice=100 if quantity else 0))
                for cycle in range(1, 25):
                    with self.subTest(cycle=cycle):
                        result = shadow.compare(assets, positions)
                        expected = 5 if quantity or cycle % 12 == 0 else 0
                        missing = {key: value for key, value in result['reasonCounts'].items()
                                   if key.endswith(':missing-stream-state')}
                        self.assertEqual(missing, {field+':missing-stream-state': 1
                                                   for field in fields} if expected else {})
                        self.assertEqual(result['missing'], expected)
                        self.assertEqual(result['mismatches'], 0)
                        self.assertEqual(result['status'], 'mismatch' if expected else 'partial')
                        self.assertFalse(result['seeded'])
                        self.assertEqual(result['events'], 0)
                        self.assertFalse(result['orderInventoryVerified'])

    def test_malformed_stream_event_invalidates_instead_of_partial_state(self):
        shadow = self.seeded()
        shadow.onEvent(update(wallet='nan'))
        result = shadow.compare(*snapshot())
        self.assertTrue(result['seeded'])
        self.assertEqual(result['malformed'], 1)

    def test_native_position_mapping_matches_rest_rows_and_retains_metadata(self):
        assets, positions = snapshot(quantity=2, entry=100)
        positions[0].update(positionInitialMargin=20, unrealizedProfit=0)
        assets[0]['availableBalance'] = 980
        mappedAssets = {row['asset']: dict(row) for row in assets}
        row = dict(positions[0])
        row['quantity'] = row.pop('positionAmt')
        row['isolatedWalletBalance'] = row.pop('isolatedWallet')
        row['unrealizedPNL'] = row.pop('unrealizedProfit')
        mappedPositions = {'OFFLINEUSDT': row}
        untouched = copy.deepcopy((mappedAssets, mappedPositions))
        rest, native = AccountShadow(), AccountShadow()
        rest.compare(assets, positions, virtual=True)
        native.compare(mappedAssets, mappedPositions, virtual=True)
        expected = rest.compare(assets, positions, virtual=True, markPrices={'OFFLINEUSDT': 100}, audit=True)
        result = native.compare(mappedAssets, mappedPositions, virtual=True,
                                markPrices={'OFFLINEUSDT': 100}, audit=True)
        self.assertEqual(result, expected)
        self.assertEqual(result['mismatches'], 0)
        self.assertEqual(result['notVerified'], 0)
        self.assertEqual(native._metadata['OFFLINEUSDT'], ('USDT', {'quote': 8}))
        self.assertEqual((mappedAssets, mappedPositions), untouched)


if __name__ == '__main__':
    unittest.main()
