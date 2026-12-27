"""Bounded, account-local observation of explicitly attributed stream fills.

No network, order decisions, estimated fees, or identifier-bearing exports.
The owner serializes access. Gaps cannot be repaired by assuming zero costs.
"""
from decimal import Decimal, InvalidOperation
import math
import time
from common import diagnostics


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
        self._capacity = capacity
        self._orders = {}
        self._rejected = 0
        self._gaps = 0
        self._emitted = {}
        self._emittedGaps = 0
        self._emittedRejected = 0
        self._sequence = 0
        self._positions = {}
        self._snapshotRows = {}
        self._snapshotReceived = None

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
            if symbol not in grouped and len(grouped) >= self._capacity:
                diagnostics.observe('fill_observer_rejected', reason='position_capacity')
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

    def register(self, clientOrderId, *, strategyID, symbol, sent_ms=None, action=None):
        legacy = strategyID == 'two_symbol_measurement' and symbol in ('XRPUSDT', 'RKLBUSDT')
        if ((not legacy and not diagnostics.enabled()) or type(symbol) is not str
                or not symbol or type(clientOrderId) is not str or not clientOrderId):
            return False
        if clientOrderId in self._orders:
            return self._orders[clientOrderId]['symbol'] == symbol
        if len(self._orders) >= self._capacity:
            completed = next((key for key, row in self._orders.items() if not row['legacy']
                              and row['status'] in ('FILLED', 'CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED')), None)
            if completed is not None:
                del self._orders[completed]
                if diagnostics.enabled():
                    diagnostics.observe('fill_observer_retired')
        if len(self._orders) >= self._capacity:
            self._rejected += 1
            if diagnostics.enabled():
                diagnostics.observe('fill_observer_rejected', reason='capacity')
            return False
        self._sequence += 1
        self._orders[clientOrderId] = dict(symbol=symbol, sent=sent_ms, response=None,
            sentMonotonic_ns=time.perf_counter_ns() if diagnostics.enabled() else None,
            sequence=self._sequence, action=action if action in ('ENTRY', 'CLEAR') else 'unknown',
            outcome='pending', status=None, legacy=legacy,
            responseObserved=False, requestCompleted=False, seen=set(), fills=0,
            partial=0, full=0, maker=0, taker=0, unknownLiquidity=0,
            fees={}, missingFee=0, pnl=Decimal(0), missingPNL=0,
            quantity=Decimal(0), complete=True, malformed=0, duplicates=0,
            latencySamples=0, latencyTotal=0.0)
        if symbol not in self._positions and len(self._positions) < self._capacity:
            quantity = self._snapshotRows.get(symbol)
            self._positions[symbol] = dict(quantity=quantity, baseline=self._snapshotReceived,
                after=self._snapshotReceived, cycle=None, mismatched=False, dirty=False)
        return True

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
        # Stop rather than evict dedup keys and accidentally count old fills.
        if len(row['seen']) >= self._capacity:
            row['malformed'] += 1
            row['complete'] = False
            if row['symbol'] in self._positions:
                self._positions[row['symbol']]['cycle'] = None
            return
        row['seen'].add(trade)
        row['fills'] += 1
        if status in ('PARTIALLY_FILLED', 'FILLED') and row['status'] != 'FILLED':
            row['status'] = status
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

    def checkpoint(self):
        rows = []
        for row in self._orders.values():
            # Keep the historical explicit measurement export scoped to its
            # original workflow. General diagnostics export classifications only.
            if not row['legacy']:
                continue
            completed = row['complete'] and row['status'] == 'FILLED' and row['full'] > 0
            rows.append(dict(sequence=row['sequence'], action=row['action'],
                outcome=row['outcome'], orderStatus=row['status'],
                symbol=row['symbol'], observedFills=row['fills'],
                partialFillEvents=row['partial'], fullFillEvents=row['full'],
                makerFills=row['maker'], takerFills=row['taker'],
                unknownLiquidityFills=row['unknownLiquidity'],
                observedCommissionByAsset={key: str(value) for key, value in row['fees'].items()},
                commissionComplete=completed and not row['missingFee'],
                missingCommissionFills=row['missingFee'],
                observedRealizedPNLUSDT=str(row['pnl']) if row['fills'] and row['missingPNL'] < row['fills'] else None,
                realizedPNLComplete=completed and not row['missingPNL'],
                missingRealizedPNLFills=row['missingPNL'],
                observedFillQuantity=str(row['quantity']) if row['fills'] else None,
                streamCoverageComplete=completed, duplicates=row['duplicates'],
                malformedFills=row['malformed'], responseObserved=row['responseObserved'],
                responseRoundTrip_ms=row['response'],
                eventWallDelaySamples=row['latencySamples'],
                meanEventWallDelay_ms=(row['latencyTotal']/row['latencySamples'] if row['latencySamples'] else None)))
        return dict(source='ORDER_TRADE_UPDATE', estimatedFees=False,
                    registeredOrders=len(rows), rejectedRegistrations=self._rejected,
                    streamGaps=self._gaps, orders=rows)

    def pendingSummary(self):
        """Return changed rows with numeric deltas; commit only after logging."""
        report = self.checkpoint()
        changes = []
        numeric = ('observedFills', 'partialFillEvents', 'fullFillEvents', 'makerFills',
                   'takerFills', 'unknownLiquidityFills', 'missingCommissionFills',
                   'missingRealizedPNLFills', 'duplicates', 'malformedFills', 'eventWallDelaySamples')
        for row in report['orders']:
            previous = self._emitted.get(row['sequence'])
            if row == previous:
                continue
            delta = {key: row[key] for key in ('sequence', 'action', 'outcome', 'orderStatus',
                'symbol', 'commissionComplete', 'realizedPNLComplete', 'streamCoverageComplete')}
            delta.update({key: row[key]-(previous[key] if previous else 0) for key in numeric})
            priorFees = previous['observedCommissionByAsset'] if previous else {}
            delta['commissionDeltaByAsset'] = {key: str(Decimal(value)-Decimal(priorFees.get(key, '0')))
                for key, value in row['observedCommissionByAsset'].items()
                if value != priorFees.get(key)}
            oldPNL = previous['observedRealizedPNLUSDT'] if previous else None
            delta['realizedPNLDeltaUSDT'] = (str(Decimal(row['observedRealizedPNLUSDT'])-Decimal(oldPNL or '0'))
                if row['observedRealizedPNLUSDT'] is not None else None)
            delta['responseRoundTrip_ms'] = row['responseRoundTrip_ms'] if not previous or not previous['responseObserved'] else None
            samples = delta['eventWallDelaySamples']
            previousSamples = previous['eventWallDelaySamples'] if previous else 0
            previousMean = previous['meanEventWallDelay_ms'] if previous else None
            delta['meanEventWallDelay_ms'] = ((row['meanEventWallDelay_ms']*row['eventWallDelaySamples']
                -(previousMean or 0)*previousSamples)/samples if samples else None)
            changes.append(delta)
        return dict(source='ORDER_TRADE_UPDATE', orders=changes,
                    streamGapDelta=self._gaps-self._emittedGaps,
                    rejectedRegistrationDelta=self._rejected-self._emittedRejected), report

    def commitSummary(self, report):
        self._emitted = {row['sequence']: row for row in report['orders']}
        self._emittedGaps = report['streamGaps']
        self._emittedRejected = report['rejectedRegistrations']
