"""Scalar virtual event checks; no account clone, getters, network, or trading."""
from collections import OrderedDict
from decimal import Decimal
import math
import time

from common import diagnostics


class VirtualAccountDiagnostics:
    def __init__(self):
        self.pending = OrderedDict()
        self.failed = False
        self.mismatched = set()
        self.balances = OrderedDict()
        self.balanceMismatched = set()
        self.cycles = OrderedDict()

    def _fail(self, error):
        self.failed = True
        diagnostics.incident('virtual_account_observation', reason=type(error).__name__)

    def account(self, symbol, position, asset, reason='ORDER'):
        if not diagnostics.enabled():
            self.cycles.clear()
            return
        diagnostics.observe('virtual_account_event', symbol=symbol, stage=reason)
        if diagnostics.enabled():
            self.pending[symbol] = (position['quantity'], position['entryPrice'], time.perf_counter_ns())
            self.pending.move_to_end(symbol)
            if len(self.pending) > 2048:
                self.pending.popitem(last=False)
                diagnostics.observe('virtual_account_observation_dropped', reason='capacity')
            quote = position.get('quoteAsset')
            if type(quote) is str and 1 <= len(quote) <= 16 and quote.isascii() and quote.isalnum() and quote == quote.upper():
                self.balances[quote] = asset.get('crossWalletBalance')
                self.balances.move_to_end(quote)
                if len(self.balances) > 32:
                    self.balances.popitem(last=False)
                    diagnostics.observe('virtual_account_observation_dropped', reason='asset_capacity')

    def balance(self, assetName, asset):
        diagnostics.observe('virtual_account_event', stage='balance')

    def config(self, symbol, position):
        diagnostics.observe('virtual_account_event', symbol=symbol, stage='configuration')

    def order(self, symbol, order, status):
        diagnostics.observe('virtual_order_event', symbol=symbol, stage=status)
        diagnostics.observe('order_stream_outcome', symbol=symbol, stage=status)

    def fill(self, symbol, previous, current, quantity, profit, fee, quote, orderType):
        """Observe the server's already computed values; never recalculate a fill."""
        if not diagnostics.enabled():
            return
        diagnostics.observe('order_fill', symbol=symbol, stage=orderType,
                            reason='maker' if orderType == 'LIMIT' else 'taker')
        values = (previous, current, quantity, profit, fee)
        if (not all(type(value) in (int, float) and math.isfinite(value) for value in values)
                or quantity <= 0 or type(quote) is not str or not 1 <= len(quote) <= 16
                or not quote.isascii() or not quote.isalnum() or quote != quote.upper()):
            self.cycles.pop(symbol, None)
            diagnostics.observe('order_fill_accounting_unavailable', symbol=symbol, reason='virtual_invalid_fill')
            return
        if diagnostics.option('accountDetails', False):
            diagnostics.observe('order_fill_realized_pnl', profit, symbol=symbol, code=quote)
            diagnostics.observe('order_fill_commission', fee, symbol=symbol, code=quote)
        diagnostics.observe('fill_realized_pnl_checked', symbol=symbol, result='observed')
        diagnostics.observe('fill_commission_checked', symbol=symbol, result='observed')
        if previous == 0:
            self.cycles[symbol] = dict(quantity=previous, pnl=Decimal(0), fees=Decimal(0), quote=quote)
            self.cycles.move_to_end(symbol)
            if len(self.cycles) > 2048:
                self.cycles.popitem(last=False)
                diagnostics.observe('virtual_account_observation_dropped', reason='roundtrip_capacity')
        cycle = self.cycles.get(symbol)
        if cycle is None:
            diagnostics.observe('order_fill_accounting_unavailable', symbol=symbol, reason='roundtrip_baseline_unverified')
            return
        if cycle['quantity'] != previous or previous*current < 0 or cycle['quote'] != quote:
            self.cycles.pop(symbol, None)
            diagnostics.observe('order_fill_accounting_unavailable', symbol=symbol, reason='roundtrip_position_disrupted')
            return
        cycle['quantity'] = current
        cycle['pnl'] += Decimal(str(profit))
        cycle['fees'] += Decimal(str(fee))

    def register(self, symbol, position, asset):
        diagnostics.observe('virtual_account_event', symbol=symbol, stage='position_registered')

    def mark(self, symbol, price):
        pass

    def invalidate(self, reason):
        self.pending.clear()
        self.balances.clear()
        self.cycles.clear()
        diagnostics.incident('virtual_account_observation', reason='symbol_removed')

    def check(self, positions, assets=None):
        pending, self.pending = self.pending, OrderedDict()
        balances, self.balances = self.balances, OrderedDict()
        if not diagnostics.enabled():
            return
        for symbol, (quantity, price, started) in pending.items():
            row = positions.get(symbol)
            matched = row is not None and (row['quantity'], row['entryPrice']) == (quantity, price)
            diagnostics.observe('virtual_account_reconciliation', symbol=symbol, result='matched' if matched else 'mismatch')
            diagnostics.observe('virtual_event_to_snapshot_ms', (time.perf_counter_ns()-started)/1e6, symbol=symbol)
            if matched:
                if symbol in self.mismatched:
                    self.mismatched.remove(symbol)
                    diagnostics.recover('virtual_position_mismatch', symbol=symbol)
            else:
                self.cycles.pop(symbol, None)
                if symbol not in self.mismatched and len(self.mismatched) < 2048:
                    self.mismatched.add(symbol)
                    diagnostics.incident('virtual_position_mismatch', symbol=symbol)
            cycle = self.cycles.get(symbol)
            if matched and quantity == 0 and cycle is not None and cycle['quantity'] == 0:
                self.cycles.pop(symbol)
                diagnostics.observe('order_roundtrip', symbol=symbol)
                if diagnostics.option('accountDetails', False):
                    diagnostics.observe('order_roundtrip_gross_pnl', float(cycle['pnl']), symbol=symbol, code=cycle['quote'])
                    diagnostics.observe('order_roundtrip_net_pnl', float(cycle['pnl']-cycle['fees']), symbol=symbol, code=cycle['quote'])
        for quote, expected in balances.items():
            asset = assets.get(quote) if isinstance(assets, dict) else None
            if asset is None or expected is None:
                diagnostics.observe('virtual_wallet_reconciliation_unavailable', code=quote, reason='snapshot_missing')
                continue
            matched = asset.get('crossWalletBalance') == expected
            diagnostics.observe('virtual_wallet_reconciliation', code=quote, result='matched' if matched else 'mismatch')
            if matched and quote in self.balanceMismatched:
                self.balanceMismatched.remove(quote)
                diagnostics.recover('virtual_wallet_mismatch', component=quote)
            elif not matched and quote not in self.balanceMismatched and len(self.balanceMismatched) < 32:
                self.balanceMismatched.add(quote)
                diagnostics.incident('virtual_wallet_mismatch', component=quote)
