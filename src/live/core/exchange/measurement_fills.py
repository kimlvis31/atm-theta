"""Account-local observation of explicitly attributed stream fills.

No network, order decisions, estimated fees, or identifier-bearing exports.
The owner serializes access. Gaps cannot be repaired by assuming zero costs.
"""
from decimal import Decimal, InvalidOperation
import math
import time
from common import diagnostics

_TERMINAL = frozenset(('FILLED', 'CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED'))
_COMPLETED_RETENTION_NS = 24 * 60 * 60 * 1000000000


def _decimal(value):
    if type(value) not in (str, int, float) or isinstance(value, bool):
        return None
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def _duration(start, end):
    if (type(start) not in (int, float) or type(end) not in (int, float)
            or not math.isfinite(start) or not math.isfinite(end) or end < start):
        return None
    return end-start


class MeasurementFills:
    def __init__(self, capacity=4096):
        # capacity remains accepted for compatibility. Active observations and
        # their fill deduplication sets follow the order lifecycle.
        self._orders = {}
        self._rejected = 0
        self._gaps = 0
        self._sequence = 0
        self._positions = {}
        self._snapshotRows = {}
        self._snapshotReceived = None
        self._cleanupDue_ns = 0

    def prepareSnapshot(self, rows):
        """Parse bounded scalar rows on the shadow worker, outside its lock."""
        grouped = {}
        if not diagnostics.enabled() or not isinstance(rows, list):
            return grouped
        for row in rows:
            if not isinstance(row, dict):
                continue
            symbol = row.get('symbol')
            if type(symbol) is not str or not symbol:
                continue
            quantity = _decimal(row.get('positionAmt'))
            if symbol in grouped or row.get('positionSide', 'BOTH') != 'BOTH':
                quantity = None
            grouped[symbol] = quantity
        return grouped

    def snapshot(self, accountData, started_ms, received_ms, *, prepared=False):
        """Reconcile tracked symbols with a later existing REST snapshot only."""
        if not diagnostics.enabled():
            self._positions.clear()
            self._snapshotRows.clear()
            self._snapshotReceived = None
            return
        duration = _duration(started_ms, received_ms)
        if duration is None or duration > 10000:
            diagnostics.observe('order_account_reconciliation_unavailable', reason='invalid_snapshot_clock')
            return
        grouped = accountData if prepared else self.prepareSnapshot(accountData.get('positions', []))
        self._snapshotRows, self._snapshotReceived = grouped, received_ms
        for symbol in tuple(self._positions):
            state = self._positions[symbol]
            quantity = grouped.get(symbol)
            if quantity is None:
                self._positions.pop(symbol, None)
                diagnostics.observe('order_account_reconciliation_unavailable', symbol=symbol, reason='position_ambiguous')
                continue
            if state is not None:
                if not state.get('dirty'):
                    state.update(quantity=quantity, baseline=received_ms, after=received_ms)
                    continue
                after = state['after']
                if started_ms <= after:
                    diagnostics.observe('order_account_reconciliation_unavailable', symbol=symbol, reason='snapshot_precedes_fill')
                    continue
                matched = quantity == state['quantity']
                diagnostics.observe('order_account_reconciliation', symbol=symbol,
                                    result='matched' if matched else 'mismatch')
                if matched and state.get('mismatched'):
                    diagnostics.recover('order_account_mismatch', symbol=symbol)
                elif not matched and not state.get('mismatched'):
                    diagnostics.incident('order_account_mismatch', symbol=symbol)
                state['mismatched'] = not matched
                if not matched:
                    state['cycle'] = None
                elif quantity == 0 and state.get('cycle') is not None:
                    cycle = state.pop('cycle')
                    if cycle['complete']:
                        diagnostics.observe('order_roundtrip', symbol=symbol)
                        if cycle['pnlComplete'] and diagnostics.option('accountDetails', False):
                            diagnostics.observe('order_roundtrip_gross_pnl', float(cycle['pnl']), symbol=symbol, code='USDT')
                        if cycle['netComplete'] and cycle['pnlComplete'] and diagnostics.option('accountDetails', False):
                            diagnostics.observe('order_roundtrip_net_pnl', float(cycle['pnl']-cycle['fees']), symbol=symbol, code='USDT')
                        elif not cycle['netComplete'] or not cycle['pnlComplete']:
                            diagnostics.observe('order_fill_accounting_unavailable', symbol=symbol, reason='roundtrip_commission_currency')
                    else:
                        diagnostics.observe('order_fill_accounting_unavailable', symbol=symbol, reason='roundtrip_incomplete')
                # A later flat snapshot can establish a new observed cycle;
                # it never repairs the costs of an incomplete earlier cycle.
                if matched:
                    state['quantity'] = quantity
                if matched and state.get('cycle') is None:
                    state['baseline'] = received_ms
                state['after'] = received_ms
                state['dirty'] = not matched
        self._retireCompleted()

    def _accounting(self, row, order, quantity, pnl, fee, asset, received_ms):
        symbol = row['symbol']
        details = diagnostics.option('accountDetails', False)
        if pnl is not None and symbol.endswith('USDT') and details:
            diagnostics.observe('order_fill_realized_pnl', float(pnl), symbol=symbol, code='USDT')
        elif pnl is None or not symbol.endswith('USDT'):
            diagnostics.observe('order_fill_accounting_unavailable', symbol=symbol, reason='realized_pnl_missing_or_currency')
        if fee is not None and asset is not None and details:
            diagnostics.observe('order_fill_commission', float(fee), symbol=symbol, code=asset)
        elif fee is None or asset is None:
            diagnostics.observe('order_fill_accounting_unavailable', symbol=symbol, reason='commission_missing')
        state = self._positions.get(symbol)
        side = order.get('S')
        baselineAge = _duration(state.get('baseline'), row['sent']) if state is not None else None
        if (state is None or state.get('quantity') is None or state.get('mismatched') or quantity is None or quantity <= 0 or side not in ('BUY', 'SELL') or not symbol.endswith('USDT')
                or (state.get('cycle') is None and (baselineAge is None or baselineAge > 10000))):
            if state is not None:
                state['cycle'] = None
            diagnostics.observe('order_fill_accounting_unavailable', symbol=symbol, reason='roundtrip_baseline_unverified')
            return
        previous = state['quantity']
        current = previous + (quantity if side == 'BUY' else -quantity)
        if previous == 0 and row['action'] == 'ENTRY':
            if state.get('cycle') is not None:
                diagnostics.observe('order_fill_accounting_unavailable', symbol=symbol, reason='roundtrip_flat_snapshot_missing')
            state['cycle'] = dict(pnl=Decimal(0), fees=Decimal(0), complete=True, netComplete=True, pnlComplete=True)
        cycle = state.get('cycle')
        if cycle is not None:
            cycle['complete'] &= bool(row['complete'] and not (previous*current < 0))
            cycle['pnlComplete'] &= pnl is not None
            cycle['netComplete'] &= fee is not None and asset == 'USDT'
            if pnl is not None:
                cycle['pnl'] += pnl
            if fee is not None and asset == 'USDT':
                cycle['fees'] += fee
        state['quantity'] = current
        state['after'] = received_ms
        state['dirty'] = True

    def register(self, clientOrderId, *, symbol, sent_ms=None, action=None):
        if (not diagnostics.enabled() or type(symbol) is not str
                or not symbol or type(clientOrderId) is not str or not clientOrderId):
            return False
        if clientOrderId in self._orders:
            return self._orders[clientOrderId]['symbol'] == symbol
        self._retireCompleted()
        self._sequence += 1
        self._orders[clientOrderId] = dict(symbol=symbol, sent=sent_ms, response=None,
            sentMonotonic_ns=time.perf_counter_ns() if diagnostics.enabled() else None,
            sequence=self._sequence, action=action if action in ('ENTRY', 'CLEAR') else 'unknown',
            outcome='pending', status=None, completedAt_ns=None,
            responseObserved=False, requestCompleted=False, seen=set(), fills=0,
            partial=0, full=0, maker=0, taker=0, unknownLiquidity=0,
            fees={}, missingFee=0, pnl=Decimal(0), missingPNL=0,
            quantity=Decimal(0), complete=True, malformed=0, duplicates=0,
            latencySamples=0, latencyTotal=0.0)
        if symbol not in self._positions:
            quantity = self._snapshotRows.get(symbol)
            self._positions[symbol] = dict(quantity=quantity, baseline=self._snapshotReceived,
                after=self._snapshotReceived, cycle=None, mismatched=False, dirty=False)
        return True

    def _retireCompleted(self):
        now = time.perf_counter_ns()
        if now < self._cleanupDue_ns:
            return
        self._cleanupDue_ns = now + 60000000000
        cutoff = now - _COMPLETED_RETENTION_NS
        for identity, row in tuple(self._orders.items()):
            completed = row.get('completedAt_ns')
            state = self._positions.get(row['symbol'])
            if (row['status'] in _TERMINAL and completed is not None and completed < cutoff
                    and row['requestCompleted'] and (state is None or not state.get('dirty'))):
                del self._orders[identity]
                if diagnostics.enabled():
                    diagnostics.observe('fill_observer_retired')
        tracked = {row['symbol'] for row in self._orders.values()}
        for symbol, state in tuple(self._positions.items()):
            if (symbol not in tracked and state is not None and not state.get('dirty')
                    and not state.get('mismatched') and state.get('quantity') in (None, 0)
                    and state.get('cycle') is None):
                del self._positions[symbol]

    def response(self, clientOrderId, received_ms, *, observed=True, outcome=None):
        row = self._orders.get(clientOrderId)
        if row is not None and not row['requestCompleted']:
            row['requestCompleted'] = True
            row['responseObserved'] = observed is True
            row['response'] = _duration(row['sent'], received_ms) if observed is True else None
            row['responseReceived'] = received_ms if row['response'] is not None else None
            row['responseMonotonic_ns'] = time.perf_counter_ns() if observed is True and diagnostics.enabled() else None
            if row['outcome'] == 'pending':
                row['outcome'] = outcome if outcome in ('acknowledged', 'rejected', 'unknown') else 'unknown'
            if outcome == 'rejected' and row['fills'] == 0 and row['status'] is None:
                row['status'] = 'REJECTED'
                row['completedAt_ns'] = time.perf_counter_ns()
            if diagnostics.enabled():
                diagnostics.observe('order_request_outcome', symbol=row['symbol'], reason=row['outcome'])
                elapsed = _duration(row.get('sentMonotonic_ns'), row['responseMonotonic_ns'])
                if elapsed is not None:
                    diagnostics.observe('order_acknowledgement_ms', elapsed/1e6, symbol=row['symbol'])

    def gap(self):
        self._gaps += 1
        if diagnostics.enabled():
            diagnostics.incident('fill_stream_coverage', reason='stream_gap')
        for row in self._orders.values():
            row['complete'] = False
        self._positions.clear()
        self._snapshotRows.clear()
        self._snapshotReceived = None

    def observe(self, event, received_ms):
        received_ns = time.perf_counter_ns() if diagnostics.enabled() else None
        if event.get('e') != 'ORDER_TRADE_UPDATE' or not isinstance(event.get('o'), dict):
            return
        order = event['o']
        identity = order.get('c')
        row = self._orders.get(identity) if type(identity) is str else None
        if row is None or order.get('s') != row['symbol']:
            state = self._positions.get(order.get('s'))
            if state is not None and order.get('x') == 'TRADE':
                state['cycle'] = None
                state['baseline'] = None
                state['dirty'] = True
                state['after'] = received_ms
            return
        status = order.get('X')
        if order.get('x') != 'TRADE':
            if (status in ('NEW', 'CANCELED', 'REJECTED', 'EXPIRED', 'EXPIRED_IN_MATCH')
                    and row['status'] not in ('FILLED', 'CANCELED', 'REJECTED', 'EXPIRED', 'EXPIRED_IN_MATCH')):
                row['status'] = status
                if status in _TERMINAL:
                    row['completedAt_ns'] = time.perf_counter_ns()
                row['outcome'] = 'rejected' if status == 'REJECTED' else 'confirmed'
                if diagnostics.enabled():
                    diagnostics.observe('order_stream_outcome', symbol=row['symbol'], stage=status)
            return
        trade = order.get('t')
        if type(trade) is not int or trade < 0:
            row['malformed'] += 1
            row['complete'] = False
            if row['symbol'] in self._positions:
                self._positions[row['symbol']]['cycle'] = None
            return
        if trade in row['seen']:
            row['duplicates'] += 1
            if diagnostics.enabled():
                diagnostics.observe('order_fill_duplicate', symbol=row['symbol'])
            return
        row['seen'].add(trade)
        row['fills'] += 1
        if status in ('PARTIALLY_FILLED', 'FILLED') and row['status'] != 'FILLED':
            row['status'] = status
            if status in _TERMINAL:
                row['completedAt_ns'] = time.perf_counter_ns()
            row['outcome'] = 'confirmed'
        if status == 'PARTIALLY_FILLED':
            row['partial'] += 1
        elif status == 'FILLED':
            row['full'] += 1
        liquidity = order.get('m')
        row['maker' if liquidity is True else 'taker' if liquidity is False else 'unknownLiquidity'] += 1
        fee = _decimal(order.get('n'))
        asset = order.get('N')
        feeValid = (fee is not None and type(asset) is str and 1 <= len(asset) <= 16
                    and asset.isascii() and asset.isalnum() and asset == asset.upper())
        if not feeValid:
            row['missingFee'] += 1
        else:
            row['fees'][asset] = row['fees'].get(asset, Decimal(0)) + fee
        pnl = _decimal(order.get('rp'))
        if pnl is None:
            row['missingPNL'] += 1
        else:
            row['pnl'] += pnl
        quantity = _decimal(order.get('l'))
        cumulative = _decimal(order.get('z'))
        if quantity is None or quantity <= 0:
            row['complete'] = False
        else:
            row['quantity'] += quantity
            if cumulative is None or cumulative != row['quantity']:
                row['complete'] = False
        latency = _duration(event.get('E'), received_ms)
        if latency is not None:
            row['latencySamples'] += 1
            row['latencyTotal'] += latency
        if diagnostics.enabled():
            self._accounting(row, order, quantity, pnl, fee if feeValid else None,
                             asset if feeValid else None, received_ms)
            diagnostics.observe('fill_realized_pnl_checked', symbol=row['symbol'],
                                result='observed' if pnl is not None and row['symbol'].endswith('USDT') else 'missing_or_currency_unknown')
            afterResponse = _duration(row.get('responseMonotonic_ns'), received_ns)
            if afterResponse is not None:
                diagnostics.observe('order_response_to_fill_ms', afterResponse/1e6, symbol=row['symbol'])
            diagnostics.observe('order_fill', symbol=row['symbol'], stage=status,
                                reason='maker' if liquidity is True else 'taker' if liquidity is False else 'liquidity_unknown')
            if latency is not None:
                diagnostics.observe('account_fill_stream_ms', latency, symbol=row['symbol'])
            diagnostics.observe('fill_commission_checked', symbol=row['symbol'],
                                result='observed' if feeValid else 'missing')
            if not row['complete']:
                diagnostics.observe('fill_quantity_unverified', symbol=row['symbol'], reason='coverage_or_cumulative_mismatch')
                if not row.get('diagnosticMismatch'):
                    row['diagnosticMismatch'] = True
                    diagnostics.incident('fill_quantity_reconciliation', symbol=row['symbol'])
