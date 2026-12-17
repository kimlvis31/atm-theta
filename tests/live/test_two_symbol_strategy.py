"""Test-only two-symbol strategy: 240 synthetic round trips in a virtual day.

Not stored in the production strategy directory, exported as Strategy, or registered.
No waits, network, credentials, account constructors, real IPC or output files.
The scripted fills and fees cannot establish exchange behavior or profitability.
"""
from collections import deque
from copy import deepcopy
from decimal import Decimal
import json
import types
import unittest

from common.trade_core import order_filters, order_sizing
from common.trade_core.trade_handler import TradeHandler
from common.trade_strat.strategy import TradingStrategy, evaluateStrategy
from common.trade_strat.trading_context import TradingContext

import test_live_order_reconciliation as orders
import test_master_trade_orders as master
from test_minimum_order_rehearsal import MemoryClient, SCENARIOS


D = Decimal
SYMBOLS = ('XRPUSDT', 'RKLBUSDT')
DAY, INTERVAL, HOLD = 86400, 360, 180
STRATEGY_ID = 'offline_two_symbol'


class VirtualClock:
    def __init__(self):
        self.seconds = 1_800_000_000
        self.sequence = 0

    def time(self):
        return self.seconds

    def time_ns(self):
        self.sequence += 1
        return self.seconds * 1_000_000_000 + self.sequence

    perf_counter = monotonic = time
    perf_counter_ns = monotonic_ns = time_ns


class EquityCadence:
    """Pure rolling-equity risk state shared by both synthetic symbols."""
    def __init__(self):
        self.history = []
        self.multiplier = 1
        self.next_review = None
        self.halted = False
        self.cleanup_pending = False
        self.next_entry = 0
        self.last_entry = None
        self.entry_count = 0

    @staticmethod
    def equity(initial, realized, unrealized, fees):
        # Inputs are components, not a wallet value that already contains costs.
        return initial + realized + unrealized - fees

    def observe(self, second, equity):
        if self.history and second < self.history[-1][0]:
            raise ValueError('virtual observations must be chronological')
        baseline = next((value for stamp, value in reversed(self.history)
                         if stamp <= second - 3600), self.history[0][1] if self.history else equity)
        self.history.append((second, equity))
        drop = baseline - equity
        if equity < D('40'):
            self.halted = self.cleanup_pending = True
        if not self.halted and (self.next_review is None or second >= self.next_review):
            if drop > D('0.10'):
                self.multiplier *= 2
                self.next_review = second + 3600
                if self.last_entry is not None:
                    self.next_entry = max(self.next_entry, self.last_entry + INTERVAL * self.multiplier)
            elif self.next_review is not None:
                self.multiplier = max(1, self.multiplier // 2)
                self.next_review = None if self.multiplier == 1 else second + 3600
        return {'equity': str(equity), 'recent_60m_drop': str(drop),
                'entry_interval_seconds': INTERVAL * self.multiplier,
                'halted': self.halted, 'cleanup_pending': self.cleanup_pending}

    def confirm_cleanup(self, *, entry_cancel_confirmed, fills_reconciled, remaining):
        if (not self.halted or not entry_cancel_confirmed or not fills_reconciled
                or set(remaining) != set(SYMBOLS)
                or any(not isinstance(value, Decimal) or not value.is_finite() for value in remaining.values())):
            return False
        self.cleanup_pending = any(quantity != 0 for quantity in remaining.values())
        return not self.cleanup_pending

    def can_enter(self, second, *, flat, pending, known):
        return (not self.halted and not self.cleanup_pending and flat and not pending
                and known and second >= self.next_entry)

    def record_entry(self, second):
        self.last_entry = second
        self.entry_count += 1
        self.next_entry = second + INTERVAL * self.multiplier

    def controls(self, second, positions, *, pending=False, known=True):
        flat = all(quantity == 0 for quantity in positions.values())
        return {'risk_halted': self.halted, 'cleanup_pending': self.cleanup_pending,
                'new_entry_allowed': self.can_enter(second, flat=flat, pending=pending, known=known),
                'round_trip_index': self.entry_count if flat else self.entry_count - 1,
                'entry_due': second >= self.next_entry,
                'clear_due': self.last_entry is not None and second >= self.last_entry + HOLD}

    def manual_resume(self, *, confirmed, second, entry_cancel_confirmed, fills_reconciled, remaining):
        if (confirmed is not True or not self.history or self.history[-1][1] < D('40')
                or not self.confirm_cleanup(entry_cancel_confirmed=entry_cancel_confirmed,
                                            fills_reconciled=fills_reconciled, remaining=remaining)):
            return False
        self.halted = self.cleanup_pending = False
        self.multiplier, self.next_review, self.next_entry = 1, None, second
        return True


class SyntheticTwoSymbolStrategy(TradingStrategy):
    """Clock-driven test instructions, injected directly into the real validator."""
    contextScope = 'SYMBOL'

    def evaluate(self, context, configuration, state):
        if context.symbol not in SYMBOLS:
            raise ValueError('only the two designated symbols are supported')
        if (type(configuration['leverage']) not in (int, float)
                or configuration['leverage'] != 1
                or type(context.position['leverage']) not in (int, float)
                or context.position['leverage'] != 1):
            raise ValueError('exactly one-times leverage required')
        if (configuration['margin_mode'] not in ('ISOLATED', 'CROSSED')
                or type(context.position['isolated']) is not bool
                or context.position['isolated'] != (configuration['margin_mode'] == 'ISOLATED')):
            raise ValueError('explicit, matching synthetic margin mode required')
        if context.position['maxAllocatedBalance'] != 10:
            raise ValueError('per-symbol allocation cap must equal ten')
        elapsed = context.timestamp - configuration['day_start']
        quantity = context.position['quantity']
        if context.account.get('risk_halted', False):
            order = context.orders.get(context.symbol)
            if (order and order.get('strategyID') == STRATEGY_ID
                    and order.get('logicSource') == 'ENTRY'
                    and order.get('status') not in ('FILLED', 'CANCELED', 'REJECTED', 'EXPIRED')):
                identity = order['clientOrderId']
                if state.get('halt_cancel_id') != identity:
                    state['halt_cancel_id'] = identity
                    return (TradeHandler('CANCEL', order['side']),)
                return ()
            clear_key = (context.account.get('position_revision', 0), quantity)
            if (quantity and context.account.get('state_known', False)
                    and context.account.get('entry_cancel_confirmed', False)
                    and context.account.get('fills_reconciled', False)):
                if state.get('halt_clear_key') != clear_key:
                    state['halt_clear_key'] = clear_key
                    return (TradeHandler('CLEAR', 'SELL' if quantity > 0 else 'BUY'),)
            return ()
        if not context.account.get('state_known', False) or any(context.orders.values()):
            return ()
        if context.account.get('cleanup_pending', False):
            return ()
        if not 0 <= elapsed < DAY:
            return ()
        slot, phase = divmod(int(elapsed), INTERVAL)
        slot = context.account.get('round_trip_index', slot)
        if SYMBOLS[slot % 2] != context.symbol:
            return ()
        if not context.account.get('new_entry_allowed', True) and quantity == 0:
            return ()
        if context.account.get('entry_due', phase == 0) and quantity == 0 and state.get('entered_slot') != slot:
            state['entered_slot'] = slot
            return (TradeHandler('ENTRY', configuration.get('entry_side', 'BUY'),
                                 sizeType='AMOUNT', sizeValue=10.0),)
        if (context.account.get('clear_due', phase == HOLD) and quantity != 0 and state.get('entered_slot') == slot
                and state.get('cleared_slot') != slot):
            state['cleared_slot'] = slot
            return (TradeHandler('CLEAR', 'SELL' if quantity > 0 else 'BUY'),)
        return ()


class TwoSymbolStrategyTests(master.OfflineTests):
    def setUp(self):
        super().setUp()
        self.clock = VirtualClock()
        self.account_class = master.production_class(
            master.ACCOUNT_SOURCE, 'Account', time=self.clock,
            order_filters=order_filters, order_sizing=order_sizing,
            order_formatting=types.SimpleNamespace(getFormattedOCRString=lambda **kwargs: 'OCR'),
            _TRADE_TRADEHANDLER_LIFETIME_NS=12_000_000_000)
        self.exchange_class = orders.load_class((orders.ROOT / orders.SOURCE).read_text(encoding='utf-8'))
        self.exchange_class._BinanceAPIManager__far_createOrder.__globals__['time'] = self.clock
        self.positions = dict.fromkeys(SYMBOLS, D('0'))
        self.fees = D('0')
        self.events = []
        self.strategy = SyntheticTwoSymbolStrategy()
        self.trackers = {symbol: {} for symbol in SYMBOLS}
        self.start = self.clock.seconds
        self.order_number = 0
        self.client_ids = set()

    def _configuration(self, symbol, mode, side='BUY'):
        return {'strategyType': STRATEGY_ID, 'strategyParams': {},
                'direction': 'BOTH', 'postStopLossReentry': False,
                'leverage': 1, 'margin_mode': mode, 'isolated': mode == 'ISOLATED',
                'day_start': self.start, 'entry_side': side,
                'orderType': 'MARKET' if symbol == SYMBOLS[0] else 'ADAPTIVE',
                'orderOffset': 0}

    def _context(self, symbol, mode, *, pending=None, known=True, controls=None):
        account = {'tradeStatus': True, 'state_known': known}
        account.update({} if controls is None else controls)
        return TradingContext({'symbol': symbol, 'timestamp': self.clock.seconds,
                               'position': {'quantity': float(self.positions[symbol]),
                                            'leverage': 1, 'isolated': mode == 'ISOLATED',
                                            'maxAllocatedBalance': 10, 'tradeStatus': True},
                               'account': account,
                               'orders': {} if pending is None else pending})

    def _evaluate(self, symbol, mode, **kwargs):
        side = kwargs.pop('side', 'BUY')
        return evaluateStrategy(self._context(symbol, mode, **kwargs),
                                self._configuration(symbol, mode, side), self.trackers[symbol],
                                _strategy=self.strategy)

    @staticmethod
    def _filters(symbol):
        spec = SCENARIOS[symbol]
        maxima = (spec['max_qty'], spec['market_max_qty'])
        return [{'filterType': kind, 'minQty': spec['step'], 'maxQty': maximum,
                 'stepSize': spec['step']} for kind, maximum in zip(('LOT_SIZE', 'MARKET_LOT_SIZE'), maxima)] + [
                    {'filterType': 'PRICE_FILTER', 'minPrice': spec['min_price'],
                     'maxPrice': spec['max_price'], 'tickSize': spec['tick']},
                    {'filterType': 'MIN_NOTIONAL', 'notional': '5'}]

    def _dispatch(self, symbol, handler, mode):
        """Run the unmodified Account handler and exchange response implementations."""
        self.order_number += 1
        account = master.account_fixture(self.account_class, trade_status=True)
        original = account._Account__positions[master.SYMBOL]
        account._Account__positions = {s: deepcopy(original) for s in SYMBOLS}
        account._Account__tradeConfigurations_loaded = {
            'OFFLINE_CONFIG': self._configuration(symbol, mode)}
        account._Account__currencies = {
            s: {'info_server': {'filters': self._filters(s)}} for s in SYMBOLS}
        account._Account__assets = {
            'USDT': {'availableBalance': float(D('50') - self.fees),
                     'allocatableBalance': 50.0, 'allocatedBalance': 20.0}}
        position = account._Account__positions[symbol]
        price = D(SCENARIOS[symbol]['ask'] if symbol == SYMBOLS[0] else SCENARIOS[symbol]['bid'])
        for current in account._Account__positions.values():
            current.update(quantity=0.0, allocatedBalance=10.0, assumedRatio=0.5,
                           maxAllocatedBalance=10.0, leverage=1, isolated=mode == 'ISOLATED')
        position.update(quantity=float(self.positions[symbol]),
                        entryPrice=float(price) if self.positions[symbol] else None,
                        currentPrice=float(price), reduceOnly=False,
                        tradeControlTracker={'slExited': None})
        position['precisions'].update(quantity=SCENARIOS[symbol]['precision'],
                                      price=-D(SCENARIOS[symbol]['tick']).as_tuple().exponent)
        position['_tradeHandlers'] = deque([{
            'type': handler.action, 'side': handler.side, 'sizeType': handler.sizeType,
            'sizeValue': handler.sizeValue, 'tefVal': handler.sizeValue,
            'orderType': handler.orderType, 'price': handler.price,
            'reduceOnly': handler.reduceOnly, 'strategyID': handler.strategyID,
            'tradeConfigurationCode': 'OFFLINE_CONFIG', 'expiration': handler.expiration,
            'timestamp': self.clock.seconds, 'id': self.order_number,
            'generationTime_ns': self.clock.time_ns(), 'suspendedTime_ns': 0}])
        account._Account__processTradeHandlers()
        requests = master.account_ipc(account).matching('createOrder')
        self.assertEqual(len(requests), 1)
        params = requests[0]['functionParams']['orderParams']
        self.assertNotIn(params['newClientOrderId'], self.client_ids)
        self.client_ids.add(params['newClientOrderId'])
        quantity = D(str(params['quantity']))
        clear = handler.action == 'CLEAR'
        self.assertEqual(position['_orderCreationRequest']['logicSource'], handler.action)
        self.assertEqual(params['reduceOnly'], clear)
        self.assertEqual(params['side'], handler.side)
        self.assertEqual(params['type'], 'MARKET' if clear or symbol == SYMBOLS[0] else 'LIMIT')
        if params['type'] == 'LIMIT':
            self.assertEqual(params['timeInForce'], 'GTX')
        else:
            self.assertNotIn('timeInForce', params)
            self.assertNotIn('price', params)
        if clear:
            self.assertEqual(quantity, abs(self.positions[symbol]))
        else:
            self.assertLessEqual(quantity * price, D('10'))
            self.assertGreaterEqual(quantity * price, D('5'))
        response = {'symbol': symbol, 'clientOrderId': params['newClientOrderId'],
                    'orderId': self.order_number, 'status': 'FILLED', 'type': params['type'],
                    'side': handler.side, 'origQty': str(quantity),
                    'executedQty': str(quantity), 'avgPrice': str(price)}
        manager, _, _ = orders.fixture(self.exchange_class, response, tracked=False)
        client = MemoryClient(response)
        manager._BinanceAPIManager__binance_client_users[orders.LOCAL]['accountInstance'] = client
        manager._BinanceAPIManager__far_createOrder(
            'TRADEMANAGER', 'OFFLINE_%d' % self.order_number, orders.LOCAL, symbol, params)
        self.assertEqual(len(client.requests), 1)
        outcome = manager.ipcA.results[-1]
        self.assertTrue(outcome['complete'])
        self.assertTrue(outcome['functionResult']['result'])
        parsed = outcome['functionResult']['orderResult']
        self.assertEqual(D(str(parsed['executedQuantity'])), quantity)
        self.assertEqual(D(str(parsed['averagePrice'])), price)
        self.assertFalse(orders.trackers(manager))
        fee = quantity * price * D('0.0005' if params['type'] == 'MARKET' else '0.0002')
        self.fees += fee
        self.positions[symbol] += quantity if handler.side == 'BUY' else -quantity
        event = {'second': self.clock.seconds - self.start, 'symbol': symbol,
                 'action': handler.action, 'side': handler.side, 'quantity': str(quantity),
                 'fee_usdt': str(fee), 'type': params['type'], 'terminal': True}
        self.events.append(event)
        return event

    def test_virtual_day_240_round_trips_separate_margin_modes(self):
        reports = []
        for mode in ('ISOLATED', 'CROSSED'):
            self.positions = dict.fromkeys(SYMBOLS, D('0'))
            self.trackers = {symbol: {} for symbol in SYMBOLS}
            self.fees, self.events = D('0'), []
            risk = EquityCadence()
            for slot in range(240):
                symbol = SYMBOLS[slot % 2]
                self.clock.seconds = self.start + slot * INTERVAL
                risk.observe(slot * INTERVAL, D('50') - self.fees)
                allowed = risk.can_enter(slot * INTERVAL,
                                         flat=all(q == 0 for q in self.positions.values()),
                                         pending=False, known=True)
                self.assertTrue(allowed)
                handlers = self._evaluate(symbol, mode, controls=risk.controls(slot * INTERVAL, self.positions))
                self.assertEqual(len(handlers), 1)
                self.assertEqual(handlers[0].action, 'ENTRY')
                self.assertEqual(self._evaluate(symbol, mode), ())
                self._dispatch(symbol, handlers[0], mode)
                risk.record_entry(slot * INTERVAL)
                self.assertNotEqual(self.positions[symbol], 0)
                self.clock.seconds += HOLD
                handlers = self._evaluate(symbol, mode, controls=risk.controls(slot * INTERVAL + HOLD, self.positions))
                self.assertEqual(len(handlers), 1)
                self._dispatch(symbol, handlers[0], mode)
                risk.observe(slot * INTERVAL + HOLD, D('50') - self.fees)
                self.assertEqual(risk.multiplier, 1)
                self.assertTrue(all(quantity == 0 for quantity in self.positions.values()))
                self.assertEqual(self._evaluate(symbol, mode), ())
            self.clock.seconds = self.start + DAY
            self.assertTrue(all(self._evaluate(symbol, mode) == () for symbol in SYMBOLS))
            entries = [event for event in self.events if event['action'] == 'ENTRY']
            self.assertEqual(len(self.events), 480)
            self.assertEqual([event['second'] for event in entries], list(range(0, DAY, INTERVAL)))
            hourly = [sum(hour * 3600 <= e['second'] < (hour + 1) * 3600 for e in entries)
                      for hour in range(24)]
            self.assertEqual(hourly, [10] * 24)
            self.assertEqual(sum((D(event['fee_usdt']) for event in self.events), D('0')), self.fees)
            reports.append({'margin_mode': mode, 'virtual_seconds': DAY,
                            'completed_round_trips': 240, 'filled_orders': len(self.events),
                            'round_trips_by_symbol': {s: sum(e['symbol'] == s for e in entries) for s in SYMBOLS},
                            'partial_fill_events': 0, 'cancelled_orders': 0, 'rejected_orders': 0,
                            'round_trips_per_hour': hourly, 'fee_usdt': str(self.fees),
                            'ending_equity_usdt': str(D('50') - self.fees),
                            'remaining': {s: str(q) for s, q in self.positions.items()}})
        print('TWO_SYMBOL_STRATEGY ' + json.dumps({
            'synthetic_only': True, 'real_order_allowed': False,
            'count_definition': 'entry then full CLEAR; 240 combined, 120 per symbol per virtual day',
            'independent_scenarios_not_additive': True, 'scenarios': reports,
            'limitations': ['scripted full fills and fixed prices',
                            'margin modes are synthetic configuration scenarios only',
                            'no real exchange, latency, market impact or profitability validation']},
            ensure_ascii=False, separators=(',', ':')))

    def test_strategy_boundaries_separate_from_daily_counts(self):
        mode = 'ISOLATED'
        symbol = SYMBOLS[0]
        self.assertEqual(self._evaluate(symbol, mode, known=False), ())
        self.assertEqual(self._evaluate(symbol, mode, pending={symbol: {'status': 'UNKNOWN'}}), ())
        self.positions[symbol] = D('1')
        self.assertEqual(self._evaluate(symbol, mode), ())
        self.positions[symbol] = D('0')
        handlers = self._evaluate(symbol, mode, side='SELL')
        self.assertEqual(handlers[0].side, 'SELL')
        self._dispatch(symbol, handlers[0], mode)
        self.assertLess(self.positions[symbol], 0)
        self.clock.seconds += HOLD
        clear = self._evaluate(symbol, mode)
        self.assertEqual(clear[0].side, 'BUY')
        self._dispatch(symbol, clear[0], mode)
        self.assertEqual(self.positions[symbol], 0)
        for leverage in (0, 2, True):
            config = self._configuration(symbol, mode)
            config['leverage'] = leverage
            with self.subTest(leverage=leverage), self.assertRaises(ValueError):
                evaluateStrategy(self._context(symbol, mode), config, {}, _strategy=self.strategy)
        print('TWO_SYMBOL_STRATEGY_BOUNDARIES ' + json.dumps({
            'synthetic_only': True, 'included_in_daily_counts': False,
            'confirmed': ['unknown/pending block', 'existing exposure blocks new entry',
                          'SELL entry and BUY full CLEAR', 'one-times leverage only'],
            'filled_orders': len(self.events), 'fee_usdt': str(self.fees),
            'remaining': {s: str(q) for s, q in self.positions.items()}}, separators=(',', ':')))

    def test_rolling_equity_slowdown_recovery_and_halt(self):
        risk = EquityCadence()
        records = [risk.observe(0, D('50'))]
        records.append(risk.observe(900, D('49.90')))
        self.assertEqual(risk.multiplier, 1)  # exactly .10 is permitted
        records.append(risk.observe(1800, EquityCadence.equity(D('50'), D('0'), D('-0.11'), D('0'))))
        self.assertEqual(risk.multiplier, 2)  # unrealized loss inside the first hour
        records.append(risk.observe(5400, D('49.78')))
        self.assertEqual(risk.multiplier, 4)
        records.append(risk.observe(9000, D('49.78')))
        self.assertEqual(risk.multiplier, 2)
        records.append(risk.observe(12600, D('49.78')))
        self.assertEqual(risk.multiplier, 1)
        self.assertIsNone(risk.next_review)
        records.append(risk.observe(12601, D('40')))
        self.assertFalse(risk.halted)  # exactly 40 does not trigger the stop
        records.append(risk.observe(12602, D('39.999')))
        self.assertTrue(risk.halted)
        records.append(risk.observe(12603, D('50')))
        self.assertTrue(risk.halted)  # recovery alone never resumes
        self.assertFalse(risk.confirm_cleanup(entry_cancel_confirmed=False,
                                              fills_reconciled=False, remaining={SYMBOLS[0]: D('0.1')}))
        self.assertFalse(risk.confirm_cleanup(entry_cancel_confirmed=True,
                                              fills_reconciled=True, remaining={SYMBOLS[0]: D('0.1')}))
        self.assertFalse(risk.confirm_cleanup(entry_cancel_confirmed=True,
                                              fills_reconciled=True, remaining={}))
        self.assertTrue(risk.confirm_cleanup(entry_cancel_confirmed=True,
                                             fills_reconciled=True, remaining=dict.fromkeys(SYMBOLS, D('0'))))
        self.assertTrue(risk.halted)
        flat = dict.fromkeys(SYMBOLS, D('0'))
        self.assertFalse(risk.manual_resume(confirmed=False, second=12604,
                                            entry_cancel_confirmed=True, fills_reconciled=True, remaining=flat))
        self.assertTrue(risk.manual_resume(confirmed=True, second=12604,
                                           entry_cancel_confirmed=True, fills_reconciled=True, remaining=flat))
        self.assertFalse(risk.halted)
        risk.observe(12605, D('49.6'))
        self.assertEqual(risk.multiplier, 2)  # can slow immediately after returning to base
        self.assertEqual(EquityCadence.equity(D('50'), D('1'), D('-0.2'), D('0.3')), D('50.5'))
        print('TWO_SYMBOL_STRATEGY_RISK ' + json.dumps({
            'synthetic_only': True, 'included_in_daily_counts': False,
            'observations': records, 'manual_resume_verified': True}, separators=(',', ':')))

    def test_actual_entry_cadence_and_alternation_follow_shared_risk(self):
        risk = EquityCadence()
        mode = 'ISOLATED'
        for second in range(0, 14401, 60):
            equity = D('50') if second < 1800 else D('49.89') if second < 5400 else D('49.78')
            risk.observe(second, equity)
            self.clock.seconds = self.start + second
            for symbol in SYMBOLS:
                controls = risk.controls(second, self.positions)
                handlers = self._evaluate(symbol, mode, controls=controls)
                for handler in handlers:
                    self._dispatch(symbol, handler, mode)
                    if handler.action == 'ENTRY':
                        risk.record_entry(second)
        entries = [event for event in self.events if event['action'] == 'ENTRY']
        self.clock.seconds = self.start + 14400 + HOLD
        for symbol in SYMBOLS:
            if self.positions[symbol]:
                handlers = self._evaluate(symbol, mode, controls=risk.controls(14400 + HOLD, self.positions))
                self.assertEqual([handler.action for handler in handlers], ['CLEAR'])
                self._dispatch(symbol, handlers[0], mode)
        self.assertTrue(all(quantity == 0 for quantity in self.positions.values()))
        gaps = [right['second'] - left['second'] for left, right in zip(entries, entries[1:])]
        phases = [gap for index, gap in enumerate(gaps) if index == 0 or gaps[index-1] != gap]
        self.assertEqual(phases, [360, 720, 1440, 720, 360])
        self.assertEqual([event['symbol'] for event in entries],
                         [SYMBOLS[index % 2] for index in range(len(entries))])
        print('TWO_SYMBOL_STRATEGY_CADENCE ' + json.dumps({
            'synthetic_only': True, 'included_in_daily_counts': False,
            'actual_entry_gap_phases_seconds': phases, 'filled_orders': len(self.events),
            'entry_symbols': [event['symbol'] for event in entries], 'fee_usdt': str(self.fees),
            'remaining': {s: str(q) for s, q in self.positions.items()},
            'equity_inputs': 'scripted risk path independent of recorded execution fees'}, separators=(',', ':')))

    def test_halt_cancels_only_owned_entries_and_clears_confirmed_residuals(self):
        mode = 'ISOLATED'
        # Stop processing must work outside the day and regardless of schedule.
        self.clock.seconds = self.start + DAY + 7
        self.positions = {SYMBOLS[0]: D('0.1'), SYMBOLS[1]: D('0.09')}
        risk = EquityCadence()
        risk.observe(0, D('50'))
        risk.observe(DAY + 7, D('39.999'))
        controls = risk.controls(DAY + 7, self.positions)
        controls.update(entry_cancel_confirmed=False, fills_reconciled=False)
        pending = {symbol: {'clientOrderId': 'OWN_' + symbol, 'strategyID': STRATEGY_ID,
                            'logicSource': 'ENTRY', 'status': 'PARTIALLY_FILLED', 'side': 'BUY'}
                   for symbol in SYMBOLS}
        for symbol in SYMBOLS:
            handlers = self._evaluate(symbol, mode, known=False, pending=pending, controls=controls)
            self.assertEqual([handler.action for handler in handlers], ['CANCEL'])
            self.assertEqual(self._evaluate(symbol, mode, known=False, pending=pending, controls=controls), ())
        foreign = {SYMBOLS[0]: dict(pending[SYMBOLS[0]], strategyID='manual')}
        self.assertEqual(self._evaluate(SYMBOLS[0], mode, pending=foreign, controls=controls), ())
        protective = {SYMBOLS[0]: dict(pending[SYMBOLS[0]], clientOrderId='PROTECTIVE', logicSource='CLEAR')}
        self.assertEqual(self._evaluate(SYMBOLS[0], mode, pending=protective, controls=controls), ())
        # Cancel acknowledgements alone are insufficient while fills are uncertain.
        controls['entry_cancel_confirmed'] = True
        self.assertEqual(self._evaluate(SYMBOLS[0], mode, controls=controls), ())
        controls['fills_reconciled'] = True
        clear_handlers = {}
        for symbol in SYMBOLS:
            clear_handlers[symbol] = self._evaluate(symbol, mode, controls=controls)
            self.assertEqual([handler.action for handler in clear_handlers[symbol]], ['CLEAR'])
            self.assertEqual(self._evaluate(symbol, mode, controls=controls), ())
        for symbol in SYMBOLS:
            self._dispatch(symbol, clear_handlers[symbol][0], mode)
        self.assertTrue(all(quantity == 0 for quantity in self.positions.values()))
        self.assertEqual([event['quantity'] for event in self.events], ['0.1', '0.09'])
        self.clock.seconds = self.start  # A recovered clock-slot still cannot bypass a halt.
        self.assertTrue(all(self._evaluate(symbol, mode, controls=controls) == () for symbol in SYMBOLS))
        print('TWO_SYMBOL_STRATEGY_HALT ' + json.dumps({
            'synthetic_only': True, 'included_in_daily_counts': False,
            'cancel_instructions': 2, 'scripted_cancel_acknowledgements': 2,
            'scripted_reconciled_partial_remainders': {'XRPUSDT': '0.1', 'RKLBUSDT': '0.09'},
            'partial_fill_events_executed_here': 0, 'clear_filled_orders': len(self.events),
            'foreign_and_protective_orders_untouched': True, 'duplicate_instructions_blocked': True,
            'remaining': {s: str(q) for s, q in self.positions.items()}}, separators=(',', ':')))
