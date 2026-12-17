"""Passive paper source events and bounded diagnostics; never controls trading."""
import json
import time

from live.core.trading.accounts.account_shadow import AccountShadow


class PaperAccountShadow:
    ACCOUNTS = ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')

    def __init__(self, localID, assets, positions, logger):
        self.localID = localID
        self.logger = logger
        self.shadow = AccountShadow()
        self.markPrices = {}
        self.isolatedWallets = {}
        self.isolatedTotals = {}
        self.transactionTimes = {}
        self.failed = False
        self.nextCompare = time.perf_counter() + 5.0
        self.nextLog = time.perf_counter() + 30.0
        self.counts = {}
        self.engineTotals = dict.fromkeys(('duplicates', 'stale', 'malformed', 'invalidations'), 0)
        self.total_ns = 0
        self.maximum_ns = 0
        self.coverage = {}
        self.reasons = {}
        self.maxAbsError = 0
        self.maxRelError = 0
        self.lastResult = {'status': 'seeded'}
        for symbol, position in positions.items():
            self._wallet(symbol, position)
        # A single startup seed is explicit. Later comparisons never seed from
        # or reconstruct events using the normal account snapshot.
        self.shadow.compare(list(assets.values()),
                            [self._position(symbol, position) for symbol, position in positions.items()],
                            virtual=True, markPrices=self.markPrices)

    @staticmethod
    def _position(symbol, position):
        return {'symbol': symbol, 'positionAmt': position['quantity'],
                'entryPrice': position['entryPrice'], 'leverage': position['leverage'],
                'isolated': position['isolated'], 'isolatedWallet': position['isolatedWalletBalance'],
                'openOrderInitialMargin': position['openOrderInitialMargin'],
                'positionInitialMargin': position['positionInitialMargin'],
                'maintMargin': position['maintenanceMargin'], 'unrealizedProfit': position['unrealizedPNL'],
                'quoteAsset': position['quoteAsset'], 'precisions': position['precisions']}

    def _count(self, name):
        self.counts[name] = self.counts.get(name, 0) + 1

    def _timing(self, start):
        elapsed = time.perf_counter_ns() - start
        self.total_ns += elapsed
        self.maximum_ns = max(self.maximum_ns, elapsed)

    def _fail(self, error):
        self.failed = True
        self._count('error_' + type(error).__name__)
        try:
            self.shadow.invalidate('paper-source-failure')
        except Exception:
            pass

    def _wallet(self, symbol, position):
        quote = position['quoteAsset']
        previous = self.isolatedWallets.get(symbol)
        if previous is not None:
            self.isolatedTotals[previous[0]] -= previous[1]
        amount = position['isolatedWalletBalance'] if position['isolated'] else 0
        self.isolatedWallets[symbol] = (quote, amount)
        self.isolatedTotals[quote] = self.isolatedTotals.get(quote, 0) + amount

    def account(self, symbol, position, asset, reason='ORDER'):
        start = time.perf_counter_ns()
        try:
            self._wallet(symbol, position)
            stamp = time.time_ns() // 1000000
            if reason == 'ORDER':
                self.transactionTimes[symbol] = stamp
            self.shadow.onEvent({'e': 'ACCOUNT_UPDATE', 'E': stamp, 'T': stamp,
                                 'a': {'m': reason,
                                       'B': [{'a': position['quoteAsset'], 'cw': asset['crossWalletBalance'],
                                              'wb': asset['crossWalletBalance'] + self.isolatedTotals[position['quoteAsset']]}],
                                       'P': [{'s': symbol, 'pa': position['quantity'],
                                              'ep': position['entryPrice'] or 0,
                                              'mt': 'isolated' if position['isolated'] else 'cross',
                                              'iw': position['isolatedWalletBalance'], 'ps': 'BOTH'}]}},
                                received_ms=time.time_ns() // 1000000)
            self._count('account_events')
        except Exception as error:
            self._fail(error)
        finally:
            self._timing(start)

    def balance(self, assetName, asset):
        start = time.perf_counter_ns()
        try:
            stamp = time.time_ns() // 1000000
            self.shadow.onEvent({'e': 'ACCOUNT_UPDATE', 'E': stamp, 'T': stamp,
                                 'a': {'m': 'DEPOSIT', 'P': [],
                                       'B': [{'a': assetName, 'cw': asset['crossWalletBalance'],
                                              'wb': asset['crossWalletBalance'] + self.isolatedTotals.get(assetName, 0)}]}},
                                received_ms=time.time_ns() // 1000000)
            self._count('balance_events')
        except Exception as error:
            self._fail(error)
        finally:
            self._timing(start)

    def config(self, symbol, position):
        start = time.perf_counter_ns()
        try:
            stamp = time.time_ns() // 1000000
            self.shadow.onEvent({'e': 'ACCOUNT_CONFIG_UPDATE', 'E': stamp, 'T': stamp,
                                 'ac': {'s': symbol, 'l': position['leverage']}},
                                received_ms=time.time_ns() // 1000000)
            self._count('config_events')
        except Exception as error:
            self._fail(error)
        finally:
            self._timing(start)

    def order(self, symbol, order, status):
        start = time.perf_counter_ns()
        try:
            stamp = time.time_ns() // 1000000
            transaction = self.transactionTimes.pop(symbol, stamp) if status in ('FILLED', 'PARTIALLY_FILLED') else stamp
            self.shadow.onEvent({'e': 'ORDER_TRADE_UPDATE', 'E': stamp, 'T': transaction,
                                 'o': {'s': symbol, 'c': order['clientOrderID'], 'i': order['clientOrderID'],
                                       'S': order['side'], 'o': order['type'], 'p': order['price'],
                                       'q': order['quantity'], 'z': order['executedQuantity'],
                                       'ap': order['averagePrice'], 'X': status,
                                       'x': 'TRADE' if status in ('FILLED', 'PARTIALLY_FILLED') else status,
                                       'ps': 'BOTH', 'R': False}},
                                received_ms=time.time_ns() // 1000000)
            self._count('order_events')
            self._count('order_' + (status if status in ('NEW', 'PARTIALLY_FILLED', 'FILLED', 'CANCELED') else 'OTHER'))
        except Exception as error:
            self._fail(error)
        finally:
            self._timing(start)

    def register(self, symbol, position, asset):
        try:
            self.shadow.setPaperMetadata(symbol, position['quoteAsset'], position['precisions'])
            self.account(symbol, position, asset, 'MARGIN_TYPE_CHANGE')
            self.config(symbol, position)
        except Exception as error:
            self._fail(error)

    def mark(self, symbol, price):
        try:
            self.markPrices[symbol] = price
        except Exception as error:
            self._fail(error)

    def invalidate(self, reason):
        # A removed symbol changes the baseline's asset membership. Native
        # account events cannot express that; stop claiming parity until restart.
        self.failed = True
        self._count(reason)
        try:
            self.shadow.invalidate(reason)
        except Exception as error:
            self._fail(error)

    def check(self, getAssets, getPositions):
        start = time.perf_counter_ns()
        try:
            now = time.perf_counter()
            if now >= self.nextCompare:
                self.nextCompare = now + 5.0
                if not self.failed:
                    diagnostics = self.shadow.getDiagnostics()
                    if any(diagnostics.get(field, 0)
                           for field in ('malformed', 'invalidations')):
                        # onEvent rejects malformed packets internally. Detect
                        # that silent reset before compare could seed a new
                        # baseline and conceal the lost stream reconstruction.
                        self.failed = True
                        self._count('stream_reset_detected')
                if self.failed:
                    self.lastResult = {'status': 'invalid'}
                    self._count('invalid_samples')
                else:
                    self.lastResult = self.shadow.compare(getAssets(), getPositions(),
                                                          virtual=True, markPrices=self.markPrices)
                    self._count('comparisons')
                    self._count('status_' + str(self.lastResult.get('status', 'unknown'))[:40])
                    for field in ('compared', 'mismatches', 'missing', 'inFlight', 'notVerified', 'skipped'):
                        self.counts[field] = self.counts.get(field, 0) + self.lastResult.get(field, 0)
                    self.maxAbsError = max(self.maxAbsError, self.lastResult.get('maxAbsError', 0))
                    self.maxRelError = max(self.maxRelError, self.lastResult.get('maxRelError', 0))
                    for field, coverage in self.lastResult.get('coverage', {}).items():
                        total = self.coverage.setdefault(field, {'compared': 0, 'notVerified': 0})
                        for key in total:
                            total[key] += coverage.get(key, 0)
                    for reason, count in self.lastResult.get('reasonCounts', {}).items():
                        self.reasons[reason] = self.reasons.get(reason, 0) + count
            if now >= self.nextLog:
                self.nextLog = now + 30.0
                engineTotals = self.shadow.getDiagnostics()
                if not self.failed and any(engineTotals.get(field, 0) for field in ('malformed', 'invalidations')):
                    self.failed = True
                    self._count('stream_reset_detected')
                for field, previous in self.engineTotals.items():
                    self.counts['stream_' + field] = max(0, engineTotals.get(field, 0) - previous)
                # Only counts and bounded classification names leave this object;
                # no balances, orders, client IDs, payloads or exception strings.
                summary = {'account': self.localID, 'counts': self.counts,
                           'elapsed_us': round(self.total_ns / 1000, 2),
                           'max_us': round(self.maximum_ns / 1000, 2),
                           'maxAbsError': self.maxAbsError, 'maxRelError': self.maxRelError,
                           'coverage': self.coverage,
                           'reasons': self.reasons,
                           'latency': self.lastResult.get('latency', {}),
                           'invalid': self.failed}
                self.logger(message='AccountShadow ' + json.dumps(summary, sort_keys=True, separators=(',', ':')),
                            logType='Warning' if (self.failed or self.counts.get('mismatches', 0) or
                                                  self.counts.get('missing', 0)) else 'Update',
                            color='light_cyan')
                self.engineTotals = {field: engineTotals.get(field, 0) for field in self.engineTotals}
                self.counts = {}
                self.coverage = {}
                self.reasons = {}
                self.maxAbsError = self.maxRelError = 0
                self.total_ns = self.maximum_ns = 0
        except Exception as error:
            self._fail(error)
        finally:
            self._timing(start)
