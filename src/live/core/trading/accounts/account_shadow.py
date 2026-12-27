"""Passive USD-M user stream state. Never used to authorize or execute trading.

The initial REST snapshot seeds continuity; later snapshots only inspect it.
Binance supplies no sequence number or complete order inventory in account
updates, so transport gaps must call invalidate(), and real derived balances
are deliberately not claimed as verified.
"""
from collections import OrderedDict
import json
import math
import time


_ASSET_FIELDS = ('walletBalance', 'crossWalletBalance')
_POSITION_FIELDS = ('quantity', 'entryPrice', 'isolatedWalletBalance', 'isolated', 'leverage')
_DERIVED_POSITION_FIELDS = ('positionInitialMargin', 'openOrderInitialMargin', 'unrealizedPNL')
_DERIVED_ASSET_FIELDS = ('availableBalance', 'marginBalance')
_TERMINAL = frozenset(('FILLED', 'CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED'))
_COMPLETED_RETENTION_S = 24 * 60 * 60


def _number(value):
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('non-finite-number')
    return result


def _boolean(value):
    if isinstance(value, str):
        return value.lower() == 'true'
    return bool(value)


def _rows(values, identity):
    if isinstance(values, dict):
        return ((key, value) for key, value in values.items())
    return ((value[identity], value) for value in values)


class AccountShadow:
    """Small account-local comparison state, owned by one serialized caller.

    report reasons contain field names and fixed codes, never IDs or values.
    requestStart_ms/received_ms must share the exchange event clock domain;
    events during an HTTP request are classified in-flight, not mismatches.
    """

    def __init__(self, maxOrders=2048, maxExamples=8, auditInterval=12):
        # maxOrders is retained for caller compatibility; active orders are never evicted.
        self._maxExamples = max(0, int(maxExamples))
        self._auditInterval = max(1, int(auditInterval))
        self._counts = dict(events=0, orders=0, fills=0, duplicates=0,
                            stale=0, missing=0, invalidations=0, malformed=0)
        self._latency = dict(samples=0, total_ms=0.0, max_ms=0.0)
        self._metadata = {}
        self._reset()

    def _reset(self):
        self._assets = {}
        self._positions = {}
        self._stamps = {}
        self._orders = OrderedDict()
        self._seen = OrderedDict()
        self._touched = set()
        self._active = set()
        self._pending = {}
        self._lastSignature = None
        self._seeded = False
        self._compares = 0
        self._reason = 'initial-seed'
        self._orderComplete = True
        self._cleanupDue = 0

    def invalidate(self, reason='stream-gap'):
        self._reset()
        self._counts['invalidations'] += 1
        # Never copy free-form external messages (which may contain credentials).
        self._reason = 'stream-invalidated'

    def setPaperMetadata(self, symbol, quoteAsset, precisions):
        self._metadata[symbol] = (quoteAsset, dict(precisions))

    def getDiagnostics(self):
        """Return cumulative counters without inspecting or reseeding state."""
        return dict(self._counts)

    def _put(self, group, key, field, value, stamp):
        token = (group, key, field)
        previous = self._stamps.get(token, -1)
        if stamp < previous:
            self._counts['stale'] += 1
            return
        store = self._assets if group == 'asset' else self._positions
        store.setdefault(key, {})[field] = value
        self._stamps[token] = stamp
        self._touched.add((group, key))
        if group == 'position' and field == 'quantity':
            if value:
                self._active.add(key)
            else:
                self._active.discard(key)

    def onEvent(self, event, received_ms=None):
        self._retireCompleted()
        self._counts['events'] += 1
        if not isinstance(event, dict):
            self._counts['malformed'] += 1
            self.invalidate('malformed-event')
            return
        kind = event.get('e')
        if kind in ('listenKeyExpired', 'STREAM_GAP', 'DISCONNECTED'):
            self.invalidate('stream-gap')
            return
        if kind not in ('ACCOUNT_UPDATE', 'ORDER_TRADE_UPDATE', 'ACCOUNT_CONFIG_UPDATE'):
            return
        try:
            stamp = int(event.get('T', event.get('E', 0)))
            signature = json.dumps(event, sort_keys=True, separators=(',', ':'))
            if signature == self._lastSignature or (kind == 'ORDER_TRADE_UPDATE' and signature in self._seen):
                self._counts['duplicates'] += 1
                return
            self._lastSignature = signature
            if kind == 'ORDER_TRADE_UPDATE':
                self._seen[signature] = None
                if len(self._seen) > 4096:
                    self._seen.popitem(last=False)
            if received_ms is not None and event.get('E') is not None:
                latency = max(0.0, float(received_ms)-float(event['E']))
                self._latency['samples'] += 1
                self._latency['total_ms'] += latency
                self._latency['max_ms'] = max(self._latency['max_ms'], latency)
            if kind == 'ACCOUNT_UPDATE':
                account = event['a']
                for balance in account.get('B', ()):
                    for source, field in (('wb', 'walletBalance'), ('cw', 'crossWalletBalance')):
                        if source in balance:
                            self._put('asset', balance['a'], field, _number(balance[source]), stamp)
                updated = set()
                for position in account.get('P', ()):
                    key = (position['s'], position.get('ps', 'BOTH'))
                    updated.add(key)
                    for source, field in (('pa', 'quantity'), ('ep', 'entryPrice'),
                                          ('iw', 'isolatedWalletBalance')):
                        if source in position:
                            self._put('position', key, field, _number(position[source]), stamp)
                    if 'mt' in position:
                        self._put('position', key, 'isolated', position['mt'].lower() == 'isolated', stamp)
                for key in updated:
                    if stamp >= self._pending.get(key, float('inf')):
                        del self._pending[key]
            elif kind == 'ACCOUNT_CONFIG_UPDATE':
                config = event.get('ac', {})
                if 's' in config and 'l' in config:
                    keys = [key for key in self._positions if key[0] == config['s']]
                    for key in keys or [(config['s'], 'BOTH')]:
                        self._put('position', key, 'leverage', _number(config['l']), stamp)
                # Multi-asset mode changes invalidate single-asset assumptions.
                if 'ai' in event:
                    self.invalidate('account-mode-change')
            else:
                self._onOrder(event['o'], stamp)
        except (KeyError, TypeError, ValueError, OverflowError):
            self._counts['malformed'] += 1
            self.invalidate('malformed-event')

    def _onOrder(self, order, stamp):
        key = (order['s'], order['i'])
        previous = self._orders.get(key)
        executed = _number(order.get('z', 0))
        if previous is not None:
            if stamp < previous['stamp'] or executed < previous['executed']:
                self._counts['stale'] += 1
                return
            if previous['status'] in _TERMINAL and order.get('X') not in _TERMINAL:
                self._counts['stale'] += 1
                return
        self._counts['orders'] += 1
        if executed > (0 if previous is None else previous['executed']):
            self._counts['fills'] += 1
            positionKey = (order['s'], order.get('ps', 'BOTH'))
            if self._stamps.get(('position', positionKey, 'quantity'), -1) < stamp:
                self._pending[positionKey] = stamp
        completedAt = (previous.get('completedAt') if previous is not None else None)
        if order.get('X') in _TERMINAL and completedAt is None:
            completedAt = time.monotonic()
        self._orders[key] = dict(stamp=stamp, executed=executed, completedAt=completedAt,
                                  quantity=_number(order.get('q', 0)),
                                  price=_number(order.get('p', 0)),
                                  status=order.get('X'), side=order.get('ps', 'BOTH'))
        self._orders.move_to_end(key)
        self._touched.add(('position', (order['s'], order.get('ps', 'BOTH'))))

    def _retireCompleted(self):
        now = time.monotonic()
        if now < self._cleanupDue:
            return
        self._cleanupDue = now + 60
        cutoff = now - _COMPLETED_RETENTION_S
        retired = {key for key, value in self._orders.items()
                   if value['status'] in _TERMINAL and value.get('completedAt') is not None
                   and value['completedAt'] < cutoff
                   and (key[0], value['side']) not in self._pending}
        for key in retired:
            del self._orders[key]

    def _snapshot(self, assets, positions, full=True):
        assetRows = {key: {field: _number(row[field]) for field in
                          _ASSET_FIELDS+_DERIVED_ASSET_FIELDS if field in row}
                     for key, row in _rows(assets, 'asset')}
        positionRows = {}
        for symbol, row in _rows(positions, 'symbol'):
            key = (symbol, row.get('positionSide', 'BOTH'))
            if (not full and not _number(row.get('positionAmt', row.get('quantity', 0)))
                    and key not in self._active and ('position', key) not in self._touched):
                positionRows[key] = {}
                continue
            data = {}
            aliases = dict(quantity=('positionAmt', 'quantity'), entryPrice=('entryPrice',),
                           isolatedWalletBalance=('isolatedWallet', 'isolatedWalletBalance'),
                           leverage=('leverage',), positionInitialMargin=('positionInitialMargin',),
                           openOrderInitialMargin=('openOrderInitialMargin',),
                           unrealizedPNL=('unrealizedProfit', 'unrealizedPNL'))
            for field, names in aliases.items():
                for name in names:
                    if name in row:
                        data[field] = _number(row[name])
                        break
            if 'isolated' in row:
                data['isolated'] = _boolean(row['isolated'])
            if 'quoteAsset' in row and 'precisions' in row:
                self.setPaperMetadata(symbol, row['quoteAsset'], row['precisions'])
            positionRows[key] = data
        return assetRows, positionRows

    def _derive(self, markPrices, audit=False):
        derived = {}
        aggregates = {name: dict(crossMargin=0.0, crossPNL=0.0,
                                 isolatedPNL=0.0, isolatedWallet=0.0, orders=0.0)
                      for name in self._assets}
        unavailable = set()
        openOrders = {}
        for (symbol, unused), order in self._orders.items():
            if order['status'] not in _TERMINAL:
                openOrders.setdefault((symbol, order['side']), []).append(order)
        for key, position in self._positions.items():
            symbol = key[0]
            quantity = position.get('quantity')
            wallet = position.get('isolatedWalletBalance')
            if quantity == 0 and wallet == 0 and key not in openOrders and self._orderComplete:
                if audit or ('position', key) in self._touched:
                    derived[key] = dict(positionInitialMargin=0.0, unrealizedPNL=0.0,
                                        openOrderInitialMargin=0.0)
                continue
            metadata = self._metadata.get(symbol)
            if metadata is None:
                # Cannot attribute this position, so do not claim any total.
                unavailable.update(aggregates)
                continue
            asset, precisions = metadata
            if asset not in aggregates:
                continue
            leverage = position.get('leverage')
            isolated = position.get('isolated')
            mark = markPrices.get(symbol)
            if isinstance(mark, dict):
                mark = mark.get('price')
            mark = _number(mark)
            entry = position.get('entryPrice')
            if (quantity is None or not leverage or isolated is None or
                    wallet is None or (quantity and (mark is None or entry is None))):
                unavailable.add(asset)
                continue
            precision = precisions.get('quote', 8)
            pnl = 0.0 if not quantity else round((mark-entry)*quantity, precision)
            initial = 0.0 if not quantity else round(abs(quantity)*mark/leverage, precision)
            openMargin = 0.0
            complete = self._orderComplete
            for order in openOrders.get(key, ()):
                if not order['price'] or order['quantity'] is None:
                    complete = False
                    break
                openMargin += max(0, order['quantity']-order['executed'])*order['price']/leverage
            values = dict(positionInitialMargin=initial, unrealizedPNL=pnl)
            if complete:
                values['openOrderInitialMargin'] = round(openMargin, precision)
            else:
                unavailable.add(asset)
            derived[key] = values
            totals = aggregates[asset]
            totals['orders'] += round(openMargin, precision)
            if isolated:
                totals['isolatedPNL'] += pnl
                totals['isolatedWallet'] += wallet
            else:
                totals['crossPNL'] += pnl
                totals['crossMargin'] += initial
        assetDerived = {}
        for asset, totals in aggregates.items():
            cw = self._assets[asset].get('crossWalletBalance')
            if asset in unavailable or cw is None:
                continue
            wallet = round(cw+totals['isolatedWallet'], 8)
            assetDerived[asset] = dict(walletBalance=wallet,
                                      marginBalance=round(wallet+totals['crossPNL']+totals['isolatedPNL'], 8),
                                      availableBalance=round(cw-totals['crossMargin']+totals['crossPNL']-totals['orders'], 8))
        return assetDerived, derived

    def compare(self, assets, positions, requestStart_ms=None, received_ms=None,
                virtual=False, markPrices=None, audit=False):
        """Return a JSON-safe report, without mutating authoritative account data."""
        self._retireCompleted()
        audit = audit or (self._seeded and (self._compares+1) % self._auditInterval == 0)
        baselineAssets, baselinePositions = self._snapshot(assets, positions,
                                                          full=not self._seeded or audit)
        report = dict(self._counts)
        report.update(seeded=False, compared=0, mismatches=0, missing=0, inFlight=0,
                      notVerified=0, skipped=0, reasons=[], reasonCounts={}, coverage={},
                      maxAbsError=0.0, maxRelError=0.0,
                      activeOrders=sum(order['status'] not in _TERMINAL for order in self._orders.values()),
                      orderInventoryVerified=bool(virtual and self._orderComplete))
        report['latency'] = dict(samples=self._latency['samples'],
                                 mean_ms=(self._latency['total_ms']/self._latency['samples']
                                          if self._latency['samples'] else None),
                                 max_ms=self._latency['max_ms'])
        if not self._seeded:
            # Retain events that arrived after the snapshot request began.
            for group, baseline, store, fields in (
                    ('asset', baselineAssets, self._assets, _ASSET_FIELDS),
                    ('position', baselinePositions, self._positions, _POSITION_FIELDS)):
                for key, values in baseline.items():
                    for field in fields:
                        if field not in values:
                            continue
                        stamp = self._stamps.get((group, key, field), -1)
                        if requestStart_ms is not None and stamp >= requestStart_ms:
                            continue
                        store.setdefault(key, {})[field] = values[field]
                        self._stamps[(group, key, field)] = (-1 if requestStart_ms is None
                                                           else requestStart_ms-1)
            self._active = {key for key, row in self._positions.items() if row.get('quantity')}
            # An account snapshot cannot seed outstanding orders.
            self._orderComplete = not any(row.get('openOrderInitialMargin')
                                          for row in baselinePositions.values())
            self._seeded = True
            report['seeded'] = True
            report['status'] = 'seeded'
            report['orderInventoryVerified'] = bool(virtual and self._orderComplete)
            if self._maxExamples:
                report['reasons'].append(dict(reason=self._reason))
            report['reasonCounts']['state:'+self._reason] = 1
            self._touched.clear()
            return report
        self._compares += 1
        assetDerived, positionDerived = ({}, {})
        if virtual:
            assetDerived, positionDerived = self._derive(markPrices or {}, audit=audit)
        latestStamp = max(self._stamps.values(), default=-1)
        reference = requestStart_ms if requestStart_ms is not None else received_ms
        expiredPending = {key for key, stamp in self._pending.items()
                          if reference is not None and reference-stamp > 1000}
        if not virtual and expiredPending:
            report['missing'] += len(expiredPending)

        def reason(field, code):
            category = field+':'+code
            report['reasonCounts'][category] = report['reasonCounts'].get(category, 0)+1
            if len(report['reasons']) < self._maxExamples:
                report['reasons'].append(dict(field=field, reason=code))

        if not virtual and expiredPending:
            reason('quantity', 'missing-account-update')
        unresolved = self._pending.keys()-expiredPending

        for group, baseline, store, derived, fields in (
                ('asset', baselineAssets, self._assets, assetDerived,
                 _ASSET_FIELDS+_DERIVED_ASSET_FIELDS),
                ('position', baselinePositions, self._positions, positionDerived,
                 _POSITION_FIELDS+_DERIVED_POSITION_FIELDS)):
            for key, values in baseline.items():
                selected = (group == 'asset' or audit or key in self._active or
                            values.get('quantity') or (group, key) in self._touched)
                if not selected:
                    report['skipped'] += 1
                    continue
                shadow = store.get(key, {})
                for field in fields:
                    if field not in values:
                        continue
                    coverage = report['coverage'].setdefault(group+'.'+field,
                                                             dict(compared=0, notVerified=0))
                    expected = values[field]
                    supported = field in (_ASSET_FIELDS if group == 'asset' else _POSITION_FIELDS)
                    candidate = shadow.get(field)
                    if virtual and field in derived.get(key, {}):
                        supported = True
                        candidate = derived[key][field]
                    elif virtual and (field in _DERIVED_POSITION_FIELDS+_DERIVED_ASSET_FIELDS or
                                      (group == 'asset' and field == 'walletBalance')):
                        supported = False
                    stamp = self._stamps.get((group, key, field), -1)
                    # Derived values share all underlying event/snapshot clocks.
                    if virtual and field in derived.get(key, {}):
                        stamp = latestStamp
                    pending = (not virtual and ((group == 'position' and key in unresolved) or
                                                (group == 'asset' and bool(unresolved))))
                    if pending or (requestStart_ms is not None and stamp >= requestStart_ms):
                        report['inFlight'] += 1
                        reason(field, 'event-in-flight')
                        continue
                    if not supported:
                        report['notVerified'] += 1
                        coverage['notVerified'] += 1
                        reason(field, 'not-observable')
                        continue
                    if field not in shadow and field not in derived.get(key, {}):
                        report['missing'] += 1
                        reason(field, 'missing-stream-state')
                        continue
                    # REST uses 0 for closed position entry; paper uses None.
                    equivalent = candidate == expected
                    if field == 'entryPrice' and not values.get('quantity'):
                        equivalent = candidate in (0, None) and expected in (0, None)
                    if not equivalent and candidate is not None and expected is not None:
                        equivalent = math.isclose(float(candidate), float(expected), rel_tol=1e-10, abs_tol=1e-8)
                    report['compared'] += 1
                    coverage['compared'] += 1
                    if not equivalent:
                        report['mismatches'] += 1
                        if candidate is not None and expected is not None:
                            error = abs(float(candidate)-float(expected))
                            report['maxAbsError'] = max(report['maxAbsError'], error)
                            report['maxRelError'] = max(report['maxRelError'], error/max(abs(float(expected)), 1e-8))
                        reason(field, 'value-mismatch')
            # Stream-only active positions/assets are missing from full snapshots.
            for key, value in store.items():
                if key not in baseline and (group == 'asset' or value.get('quantity')):
                    report['missing'] += 1
                    reason(group, 'missing-baseline-row')
        self._counts['missing'] += report['missing']
        self._touched.clear()
        report['status'] = ('mismatch' if report['mismatches'] or report['missing'] else
                            'in-flight' if report['inFlight'] else
                            'partial' if report['notVerified'] else 'matched')
        return report
