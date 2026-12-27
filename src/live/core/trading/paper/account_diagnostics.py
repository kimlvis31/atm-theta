"""Scalar virtual event checks; no account clone, getters, network, or trading."""
from collections import OrderedDict
import time

from common import diagnostics


class VirtualAccountDiagnostics:
    def __init__(self):
        self.pending = OrderedDict()
        self.failed = False
        self.mismatched = set()

    def _fail(self, error):
        self.failed = True
        diagnostics.incident('virtual_account_observation', reason=type(error).__name__)

    def account(self, symbol, position, asset, reason='ORDER'):
        if not diagnostics.enabled():
            return
        diagnostics.observe('virtual_account_event', symbol=symbol, stage=reason)
        if diagnostics.option('accountDetails', False):
            self.pending[symbol] = (position['quantity'], position['entryPrice'], time.perf_counter_ns())
            self.pending.move_to_end(symbol)
            if len(self.pending) > 2048:
                self.pending.popitem(last=False)
                diagnostics.observe('virtual_account_observation_dropped', reason='capacity')

    def balance(self, assetName, asset):
        diagnostics.observe('virtual_account_event', stage='balance')

    def config(self, symbol, position):
        diagnostics.observe('virtual_account_event', symbol=symbol, stage='configuration')

    def order(self, symbol, order, status):
        diagnostics.observe('virtual_order_event', symbol=symbol, stage=status)

    def register(self, symbol, position, asset):
        diagnostics.observe('virtual_account_event', symbol=symbol, stage='position_registered')

    def mark(self, symbol, price):
        pass

    def invalidate(self, reason):
        self.pending.clear()
        diagnostics.incident('virtual_account_observation', reason='symbol_removed')

    def check(self, positions):
        pending, self.pending = self.pending, OrderedDict()
        if not diagnostics.enabled():
            return
        if not diagnostics.option('accountDetails', False):
            diagnostics.observe('virtual_account_reconciliation_unavailable', reason='details_disabled')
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
                if symbol not in self.mismatched and len(self.mismatched) < 2048:
                    self.mismatched.add(symbol)
                    diagnostics.incident('virtual_position_mismatch', symbol=symbol)
