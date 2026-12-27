"""Scalar virtual event checks; no account clone, getters, network, or trading."""
from collections import OrderedDict
from decimal import Decimal
import math
import time

from common import diagnostics


class VirtualAccountDiagnostics:
    def __init__(self, accountID=None):
        self.worker = 'a'+diagnostics.trace_id('account', accountID) if accountID is not None else None
        self.pending = OrderedDict()
        self.failed = False
        self.mismatched = set()
        self.balances = OrderedDict()
        self.balanceMismatched = set()
        self.cycles = OrderedDict()

    def _observe(self, name, *values, **tags):
        if self.worker is not None:
            tags['worker'] = self.worker
        diagnostics.observe(name, *values, **tags)

    def _incident(self, name, **tags):
        if self.worker is not None:
            tags['worker'] = self.worker
        diagnostics.incident(name, **tags)

    def _recover(self, name, **tags):
        if self.worker is not None:
            tags['worker'] = self.worker
        diagnostics.recover(name, **tags)

    def _fail(self, error):
        self.failed = True
        self._incident('virtual_account_observation', reason=type(error).__name__)

    def _position(self, symbol, position):
        if not diagnostics.enabled():
            self.pending.clear()
            return
        fields = ('quantity', 'entryPrice', 'leverage', 'isolated', 'isolatedWalletBalance')
        # Only event-authoritative fields are compared. Margins/PNL are refreshed
        # later by the ordinary mark-to-market pass and are not event snapshots.
        self.pending[symbol] = ({key: position[key] for key in fields if key in position}, time.perf_counter_ns())
        self.pending.move_to_end(symbol)
        if len(self.pending) > 2048:
            self.pending.popitem(last=False)
            self._observe('virtual_account_observation_dropped', reason='capacity')

    def _balance(self, quote, asset):
        if (not diagnostics.enabled() or type(quote) is not str or not 1 <= len(quote) <= 16
                or not quote.isascii() or not quote.isalnum() or quote != quote.upper()):
            return
        self.balances[quote] = asset.get('crossWalletBalance')
        self.balances.move_to_end(quote)
        if len(self.balances) > 32:
            self.balances.popitem(last=False)
            self._observe('virtual_account_observation_dropped', reason='asset_capacity')

    def account(self, symbol, position, asset, reason='ORDER'):
        if not diagnostics.enabled():
            self.cycles.clear()
            return
        self._observe('virtual_account_event', symbol=symbol, stage=reason)
        self._position(symbol, position)
        self._balance(position.get('quoteAsset'), asset)

    def balance(self, assetName, asset):
        self._observe('virtual_account_event', stage='balance')
        self._balance(assetName, asset)

    def config(self, symbol, position):
        self._observe('virtual_account_event', symbol=symbol, stage='configuration')
        self._position(symbol, position)

    def order(self, symbol, order, status):
        self._observe('virtual_order_event', symbol=symbol, stage=status)
        self._observe('order_stream_outcome', symbol=symbol, stage=status)

    def fill(self, symbol, previous, current, quantity, profit, fee, quote, orderType):
        """Observe the server's already computed values; never recalculate a fill."""
        if not diagnostics.enabled():
            return
        self._observe('order_fill', symbol=symbol, stage=orderType,
                            reason='maker' if orderType == 'LIMIT' else 'taker')
        values = (previous, current, quantity, profit, fee)
        if (not all(type(value) in (int, float) and math.isfinite(value) for value in values)
                or quantity <= 0 or type(quote) is not str or not 1 <= len(quote) <= 16
                or not quote.isascii() or not quote.isalnum() or quote != quote.upper()):
            self.cycles.pop(symbol, None)
            self._observe('order_fill_accounting_unavailable', symbol=symbol, reason='virtual_invalid_fill')
            return
        if diagnostics.option('accountDetails', False):
            self._observe('order_fill_realized_pnl', profit, symbol=symbol, code=quote)
            self._observe('order_fill_commission', fee, symbol=symbol, code=quote)
        self._observe('fill_realized_pnl_checked', symbol=symbol, result='observed')
        self._observe('fill_commission_checked', symbol=symbol, result='observed')
        if previous == 0:
            self.cycles[symbol] = dict(quantity=previous, pnl=Decimal(0), fees=Decimal(0), quote=quote)
            self.cycles.move_to_end(symbol)
            if len(self.cycles) > 2048:
                self.cycles.popitem(last=False)
                self._observe('virtual_account_observation_dropped', reason='roundtrip_capacity')
        cycle = self.cycles.get(symbol)
        if cycle is None:
            self._observe('order_fill_accounting_unavailable', symbol=symbol, reason='roundtrip_baseline_unverified')
            return
        if cycle['quantity'] != previous or previous*current < 0 or cycle['quote'] != quote:
            self.cycles.pop(symbol, None)
            self._observe('order_fill_accounting_unavailable', symbol=symbol, reason='roundtrip_position_disrupted')
            return
        cycle['quantity'] = current
        cycle['pnl'] += Decimal(str(profit))
        cycle['fees'] += Decimal(str(fee))

    def register(self, symbol, position, asset):
        self._observe('virtual_account_event', symbol=symbol, stage='position_registered')
        self._position(symbol, position)
        self._balance(position.get('quoteAsset'), asset)

    def mark(self, symbol, price):
        pass

    def invalidate(self, reason):
        self.pending.clear()
        self.balances.clear()
        self.cycles.clear()
        self._incident('virtual_account_observation', reason='symbol_removed')

    def check(self, positions, assets=None):
        pending, self.pending = self.pending, OrderedDict()
        balances, self.balances = self.balances, OrderedDict()
        if not diagnostics.enabled():
            return
        for symbol, (expected, started) in pending.items():
            row = positions.get(symbol)
            matched = row is not None and all(row.get(key) == value for key, value in expected.items())
            quantity = expected.get('quantity')
            for field, value in expected.items():
                self._observe('virtual_position_field_reconciliation', symbol=symbol, code=field,
                                    result='matched' if row is not None and row.get(field) == value else 'mismatch')
            self._observe('virtual_account_reconciliation', symbol=symbol, result='matched' if matched else 'mismatch')
            self._observe('virtual_event_to_snapshot_ms', (time.perf_counter_ns()-started)/1e6, symbol=symbol)
            if matched:
                if symbol in self.mismatched:
                    self.mismatched.remove(symbol)
                    self._recover('virtual_position_mismatch', symbol=symbol)
            else:
                self.cycles.pop(symbol, None)
                if symbol not in self.mismatched and len(self.mismatched) < 2048:
                    self.mismatched.add(symbol)
                    self._incident('virtual_position_mismatch', symbol=symbol)
            cycle = self.cycles.get(symbol)
            if matched and quantity == 0 and cycle is not None and cycle['quantity'] == 0:
                self.cycles.pop(symbol)
                self._observe('order_roundtrip', symbol=symbol)
                if diagnostics.option('accountDetails', False):
                    self._observe('order_roundtrip_gross_pnl', float(cycle['pnl']), symbol=symbol, code=cycle['quote'])
                    self._observe('order_roundtrip_net_pnl', float(cycle['pnl']-cycle['fees']), symbol=symbol, code=cycle['quote'])
        for quote, expected in balances.items():
            asset = assets.get(quote) if isinstance(assets, dict) else None
            if asset is None or expected is None:
                self._observe('virtual_wallet_reconciliation_unavailable', code=quote, reason='snapshot_missing')
                continue
            matched = asset.get('crossWalletBalance') == expected
            self._observe('virtual_wallet_reconciliation', code=quote, result='matched' if matched else 'mismatch')
            if matched and quote in self.balanceMismatched:
                self.balanceMismatched.remove(quote)
                self._recover('virtual_wallet_mismatch', component=quote)
            elif not matched and quote not in self.balanceMismatched and len(self.balanceMismatched) < 32:
                self.balanceMismatched.add(quote)
                self._incident('virtual_wallet_mismatch', component=quote)
