"""Passive virtual account events, scalar checks and shared reconstruction."""
from collections import OrderedDict
from decimal import Decimal
import math
import time

from common import diagnostics
from constants import KLINDEX_CLOSEPRICE
from live.core.trading.accounts.account_shadow import AccountShadow
from live.core.trading.accounts.account_diagnostics import comparisonReport, publishComparison


class VirtualAccountDiagnostics:
    def __init__(self, accountID=None, *, assets=None, positions=None):
        self.worker = 'a'+diagnostics.trace_id('account', accountID) if accountID is not None else None
        self.pending = OrderedDict()
        self.failed = False
        self.mismatched = set()
        self.balances = OrderedDict()
        self.balanceMismatched = set()
        self.cycles = OrderedDict()
        self.shadow = AccountShadow()
        self.markPrices = {}
        self.isolatedWallets = {}
        self.isolatedTotals = {}
        self.transactionTimes = {}
        self.nextCompare = time.perf_counter() + 5.0
        self.lastResult = {'status': 'unseeded'}
        self._diagnosticMismatch = False
        self._diagnosticCounts = {}
        if assets is not None and positions is not None:
            try:
                self._seed(positions, assets)
            except Exception as error:
                self._fail(error)

    def _seed(self, positions, assets):
        for symbol, position in positions.items():
            self._wallet(symbol, position)
            kline = position.get('lastValidKline')
            if kline is not None:
                self.markPrices[symbol] = kline[KLINDEX_CLOSEPRICE]
        self.lastResult = self.shadow.compare(assets, positions, virtual=True,
                                              markPrices=self.markPrices)

    def _wallet(self, symbol, position):
        if not all(field in position for field in ('quoteAsset', 'isolatedWalletBalance', 'isolated')):
            return False
        quote = position['quoteAsset']
        previous = self.isolatedWallets.get(symbol)
        if previous is not None:
            self.isolatedTotals[previous[0]] -= previous[1]
        amount = position['isolatedWalletBalance'] if position['isolated'] else 0
        self.isolatedWallets[symbol] = (quote, amount)
        self.isolatedTotals[quote] = self.isolatedTotals.get(quote, 0) + amount
        return True

    def _event(self, event):
        if self.failed:
            return
        received_ms = time.time_ns() // 1000000
        self.shadow.onEvent(event, received_ms=received_ms)
        self._observe('account_stream_event_latency_ms', max(0, received_ms-event['E']))
        counts = self.shadow.getDiagnostics()
        if counts['invalidations'] or counts['malformed']:
            self._fail(ValueError('invalid-account-event'))

    def _accountEvent(self, symbol, position, asset, reason):
        walletKnown = self._wallet(symbol, position)
        stamp = time.time_ns() // 1000000
        if reason == 'ORDER':
            self.transactionTimes[symbol] = stamp
        balance = []
        if position.get('quoteAsset') is not None and 'crossWalletBalance' in asset:
            row = {'a': position['quoteAsset'], 'cw': asset['crossWalletBalance']}
            if walletKnown:
                row['wb'] = asset['crossWalletBalance'] + self.isolatedTotals[position['quoteAsset']]
            balance.append(row)
        row = {'s': symbol, 'ps': 'BOTH'}
        for source, target in (('quantity', 'pa'), ('entryPrice', 'ep'), ('isolatedWalletBalance', 'iw')):
            if source in position:
                row[target] = (position[source] or 0) if source == 'entryPrice' else position[source]
        if 'isolated' in position:
            row['mt'] = 'isolated' if position['isolated'] else 'cross'
        self._event({'e': 'ACCOUNT_UPDATE', 'E': stamp, 'T': stamp,
                     'a': {'m': reason, 'B': balance, 'P': [row]}})

    def _checkShadow(self, positions, assets):
        if self.failed or assets is None:
            return
        now = time.perf_counter()
        if now < self.nextCompare:
            return
        self.nextCompare = now + 5.0
        counts = self.shadow.getDiagnostics()
        if counts['invalidations'] or counts['malformed']:
            self._fail(ValueError('invalid-account-state'))
            return
        self.lastResult = self.shadow.compare(assets, positions, virtual=True,
                                              markPrices=self.markPrices)
        self._diagnosticMismatch = publishComparison(comparisonReport(self.lastResult),
            self._diagnosticMismatch, worker=self.worker, counters=self._diagnosticCounts)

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
        self.lastResult = {'status': 'invalid'}
        self.shadow.invalidate('observer-failed')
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

    def _balance(self, quote, asset):
        if (not diagnostics.enabled() or type(quote) is not str or not 1 <= len(quote) <= 16
                or not quote.isascii() or not quote.isalnum() or quote != quote.upper()):
            return
        self.balances[quote] = asset.get('crossWalletBalance')
        self.balances.move_to_end(quote)

    def account(self, symbol, position, asset, reason='ORDER'):
        if not diagnostics.enabled():
            self.cycles.clear()
            return
        self._observe('virtual_account_event', symbol=symbol, stage=reason)
        self._position(symbol, position)
        self._balance(position.get('quoteAsset'), asset)
        self._accountEvent(symbol, position, asset, reason)

    def balance(self, assetName, asset):
        if not diagnostics.enabled():
            return
        self._observe('virtual_account_event', stage='balance')
        self._balance(assetName, asset)
        stamp = time.time_ns() // 1000000
        self._event({'e': 'ACCOUNT_UPDATE', 'E': stamp, 'T': stamp,
                     'a': {'m': 'DEPOSIT', 'P': [], 'B': [{'a': assetName,
                           'cw': asset['crossWalletBalance'],
                           'wb': asset['crossWalletBalance'] + self.isolatedTotals.get(assetName, 0)}]}})

    def config(self, symbol, position):
        if not diagnostics.enabled():
            return
        self._observe('virtual_account_event', symbol=symbol, stage='configuration')
        self._position(symbol, position)
        stamp = time.time_ns() // 1000000
        self._event({'e': 'ACCOUNT_CONFIG_UPDATE', 'E': stamp, 'T': stamp,
                     'ac': {'s': symbol, 'l': position['leverage']}})

    def order(self, symbol, order, status):
        if not diagnostics.enabled():
            return
        self._observe('virtual_order_event', symbol=symbol, stage=status)
        self._observe('order_stream_outcome', symbol=symbol, stage=status)
        stamp = time.time_ns() // 1000000
        transaction = self.transactionTimes.pop(symbol, stamp) if status in ('FILLED', 'PARTIALLY_FILLED') else stamp
        self._event({'e': 'ORDER_TRADE_UPDATE', 'E': stamp, 'T': transaction,
                     'o': {'s': symbol, 'i': order['clientOrderID'], 'S': order['side'],
                           'o': order['type'], 'p': order['price'], 'q': order['quantity'],
                           'z': order['executedQuantity'], 'ap': order['averagePrice'],
                           'X': status, 'x': 'TRADE' if status in ('FILLED', 'PARTIALLY_FILLED') else status,
                           'ps': 'BOTH', 'R': False}})

    def fill(self, symbol, previous, current, quantity, profit, fee, quote, orderType):
        """Observe the server's already computed values; never recalculate a fill."""
        if not diagnostics.enabled():
            return
        self._observe('virtual_fill_accounting', symbol=symbol, stage=orderType,
                      result='checked' if quantity > 0 and fee >= 0 else 'invalid')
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
        if not diagnostics.enabled():
            return
        self._observe('virtual_account_event', symbol=symbol, stage='position_registered')
        self._position(symbol, position)
        self._balance(position.get('quoteAsset'), asset)
        self.shadow.setMetadata(symbol, position['quoteAsset'], position['precisions'])
        self._accountEvent(symbol, position, asset, 'MARGIN_TYPE_CHANGE')
        self.config(symbol, position)

    def mark(self, symbol, price):
        if diagnostics.enabled():
            self.markPrices[symbol] = price

    def invalidate(self, reason):
        self.pending.clear()
        self.balances.clear()
        self.cycles.clear()
        self.failed = True
        self.lastResult = {'status': 'invalid'}
        self.shadow.invalidate(reason)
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
                if symbol not in self.mismatched:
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
            elif not matched and quote not in self.balanceMismatched:
                self.balanceMismatched.add(quote)
                self._incident('virtual_wallet_mismatch', component=quote)
        self._checkShadow(positions, assets)
