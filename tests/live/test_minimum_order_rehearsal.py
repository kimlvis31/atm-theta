"""합성 50 USDT·2종목 전용 7단계 리허설. 실계좌/실주문 연결은 없습니다.

실행: python tests/run_tests.py test_minimum_order_rehearsal
XRP MARKET / RKLB ADAPTIVE(진입 LIMIT GTX, CLEAR MARKET), AMOUNT·배정상한 각10.
REST/stream/수수료는 합성 관측이며, 기존 원본 주문 함수만 메모리 클라이언트로
실행합니다. 실제 거래 준비 완료나 거래소 호환성을 입증하는 테스트가 아닙니다.
3·4단계는 종목별 1회, 5·6단계는 별도 모의 시나리오로 진입 횟수를 초기화합니다.
실거래 실행 모드, 키/설정 접근, 서비스 생성, 실제 IPC 및 파일 출력은 없습니다.
"""
from copy import deepcopy
from decimal import Decimal
import json
import time
import types
from unittest.mock import Mock

from common.trade_core import order_filters, order_sizing

import test_live_order_reconciliation as orders
import test_master_trade_orders as master
from test_minimum_order_guard import SYMBOLS, evaluate_guard, valid_state
from test_minimum_order_selection import select_candidates, _public_fixtures, preview_quantity


D = Decimal
MAKER_RATE, TAKER_RATE = D('0.0002'), D('0.0005')
SCENARIOS = {
    'XRPUSDT': {'bid': '.7639', 'ask': '.7640', 'tick': '.0001', 'step': '.1', 'precision': 1,
                'max_qty': '10000000', 'market_max_qty': '2000000', 'min_price': '.0143', 'max_price': '100000'},
    'RKLBUSDT': {'bid': '55.05', 'ask': '55.06', 'tick': '.01', 'step': '.01', 'precision': 2,
                 'max_qty': '20000', 'market_max_qty': '5700', 'min_price': '.01000', 'max_price': '20000'},
}


class MemoryClient(orders.Client):
    """Existing response-only client, with request capture; no transport exists."""
    def __init__(self, response):
        super().__init__(response)
        self.requests = []

    def futures_create_order(self, **kwargs):
        self.requests.append(deepcopy(kwargs))
        return super().futures_create_order(**kwargs)


class MinimumOrderRehearsal(master.OfflineTests):
    @classmethod
    def setUpClass(cls):
        cls.exchange = orders.load_class((orders.ROOT / orders.SOURCE).read_text(encoding='utf-8'))
        cls.account_class = master.production_class(
            master.ACCOUNT_SOURCE, 'Account', order_filters=order_filters, order_sizing=order_sizing,
            order_formatting=types.SimpleNamespace(getFormattedOCRString=lambda **kwargs: 'OCR'),
            _TRADE_TRADEHANDLER_LIFETIME_NS=12_000_000_000)

    def setUp(self):
        super().setUp()
        self.account = self._zero_account()
        self.rest_positions = dict.fromkeys(SYMBOLS, D('0'))
        self.stream_positions = dict.fromkeys(SYMBOLS, D('0'))
        self.rest_entry_cost = dict.fromkeys(SYMBOLS, D('0'))
        self.stream_entry_cost = dict.fromkeys(SYMBOLS, D('0'))
        self.rest_fees = self.stream_fees = D('0')
        self.rest_wallet = self.stream_wallet = D('50')
        self.rest_pnl = self.stream_pnl = D('0')
        self.order_observations = {}
        self.scripted_fills = {}
        self.stream_order_progress = {}
        self.entry_counts = dict.fromkeys(SYMBOLS, 0)
        self.stream_trades = {}
        self.managers = []
        self.manager_scopes = {}
        self.client_id_scopes = {}
        self.cross_account_id_collisions = 0
        self.account_sequence = 0
        self.sequence = 0
        self.unknown_orders = 0
        self.steps = []

    def _zero_account(self):
        account = master.account_fixture(self.account_class, trade_status=False)
        template = account._Account__positions[master.SYMBOL]
        account._Account__positions = {s: deepcopy(template) for s in SYMBOLS}
        for position in account._Account__positions.values():
            position['quantity'] = 0
            position.update(assumedRatio=0.5, maxAllocatedBalance=10.0, allocatedBalance=0.0)
        account._Account__assets = {
            'USDT': {'allocatableBalance': 50.0, 'allocatedBalance': 0.0, 'availableBalance': 50.0}}
        return account

    @staticmethod
    def _params(symbol, quantity, price, side, reduce_only, client_id):
        params = {'symbol': symbol, 'newClientOrderId': client_id,
                  'type': 'MARKET' if reduce_only or symbol == 'XRPUSDT' else 'LIMIT',
                  'side': side, 'quantity': str(quantity), 'reduceOnly': reduce_only}
        if params['type'] == 'LIMIT':
            params.update(timeInForce='GTX', price=str(price))
        return params

    def _response(self, symbol, client_id, quantity, price, status, executed, side, order_type):
        return {'symbol': symbol, 'clientOrderId': client_id, 'orderId': self.sequence,
                'status': status, 'type': order_type, 'side': side,
                'origQty': str(quantity), 'executedQty': str(executed), 'avgPrice': str(price)}

    def _handler_request(self, symbol, quantity, price, reduce_only):
        """Run original configuration -> handler -> memory IPC order generation."""
        account = self._zero_account()
        self.account_sequence += 1
        account._Account__localID = 'OFFLINE_REHEARSAL_%d' % self.account_sequence
        self.assertTrue(account.setAccountTradeStatus('offline', True)['pending'])
        self.assertTrue(master.complete_control(account)['result'])
        scenario = SCENARIOS[symbol]
        configuration = {'leverage': 1, 'direction': 'LONG', 'postStopLossReentry': False,
                         'orderType': 'MARKET' if symbol == 'XRPUSDT' else 'ADAPTIVE', 'orderOffset': 0}
        account._Account__tradeConfigurations_loaded = {'OFFLINE_CONFIG': configuration}
        account._Account__currencies = {
            s: {'info_server': {'filters': self.server_filters[s]}} for s in SYMBOLS}
        account._Account__assets['USDT']['availableBalance'] = float(
            self.rest_wallet - sum(self.rest_entry_cost.values()))
        position = account._Account__positions[symbol]
        position.update(quantity=float(quantity) if reduce_only else 0.0,
                        entryPrice=float(self.specs[symbol][1]) if reduce_only else None,
                        currentPrice=float(price), reduceOnly=False,
                        tradeControlTracker={'slExited': None})
        position['precisions'].update(quantity=scenario['precision'],
                                      price=max(0, -D(scenario['tick']).as_tuple().exponent))
        handler = {'type': 'CLEAR' if reduce_only else 'ENTRY',
                   'side': 'SELL' if reduce_only else 'BUY',
                   'sizeType': 'AMOUNT', 'sizeValue': 10.0, 'tefVal': 0 if reduce_only else 1,
                   'orderType': None, 'price': None, 'reduceOnly': reduce_only,
                   'strategyID': 'offline_amount', 'tradeConfigurationCode': 'OFFLINE_CONFIG',
                   'expiration': None, 'timestamp': 1000, 'id': 2,
                   'generationTime_ns': time.time_ns(), 'suspendedTime_ns': 0}
        position['_tradeHandlers'].append(handler)
        account._Account__processTradeHandlers()
        requests = master.account_ipc(account).matching('createOrder')
        self.assertEqual(len(requests), 1)
        result = {'orderParams': deepcopy(requests[0]['functionParams']['orderParams']),
                  'localID': requests[0]['functionParams']['localID'],
                  'logicSource': position['_orderCreationRequest']['logicSource']}
        self.assertEqual(result['logicSource'], 'CLEAR' if reduce_only else 'ENTRY')
        self.assertEqual(position['maxAllocatedBalance'], 10)
        self.assertLessEqual(position['allocatedBalance'], 10)
        self.assertTrue(account.setAccountTradeStatus('offline', False)['pending'])
        self.assertIs(account._Account__tradeStatus, False)
        return result

    def _record_fill(self, scope, client_id, fill):
        key = (scope, client_id)
        self.assertNotIn(key, self.scripted_fills, 'duplicate ID within one synthetic account')
        owners = self.client_id_scopes.setdefault(client_id, set())
        if owners:
            self.cross_account_id_collisions += 1
        owners.add(scope)
        self.scripted_fills[key] = fill

    def _compare_params(self, actual, expected):
        for field in ('symbol', 'type', 'side', 'reduceOnly'):
            self.assertEqual(actual[field], expected[field])
        self.assertEqual(D(str(actual['quantity'])), D(expected['quantity']))
        if expected['type'] == 'LIMIT':
            self.assertEqual(actual['timeInForce'], 'GTX')
            self.assertEqual(D(str(actual['price'])), D(expected['price']))
        else:
            self.assertNotIn('timeInForce', actual)
            self.assertNotIn('price', actual)

    def _create(self, symbol, quantity, price, *, side='BUY', reduce_only=False,
                status='FILLED', executed=None, timeout=False):
        guard = self._guard(symbol, quantity, price, side, reduce_only)
        self.assertTrue(guard['allowed'], guard['reasons'])
        self.sequence += 1
        request = self._handler_request(symbol, quantity, price, reduce_only)
        params, scope = request['orderParams'], request['localID']
        client_id = params['newClientOrderId']
        self.assertNotIn(client_id, self.client_id_scopes, 'Original Account issued a duplicate order ID')
        expected = self._params(symbol, quantity, price, side, reduce_only, client_id)
        self._compare_params(params, expected)
        executed = quantity if executed is None else executed
        fee_rate = TAKER_RATE if params['type'] == 'MARKET' else MAKER_RATE
        # This scripted exchange evidence is independent of parsed REST output.
        self._record_fill(scope, client_id, {
            'trade_id': (scope, client_id, 'synthetic_fill'), 'symbol': symbol,
            'side': side, 'quantity': executed, 'price': price,
            'fee': executed * price * fee_rate})
        response = self._response(symbol, client_id, quantity, price, status, executed, side, params['type'])
        manager, _, _ = orders.fixture(self.exchange, response, tracked=False)
        client = MemoryClient(response)
        manager._BinanceAPIManager__binance_client_users = {scope: {'accountInstance': client}}
        manager._BinanceAPIManager__binance_activatedAccounts_LocalIDs = {scope}
        self.manager_scopes[manager] = scope
        self.managers.append(manager)
        if timeout:
            client.create = TimeoutError('synthetic timeout')
        manager._BinanceAPIManager__far_createOrder(
            'TRADEMANAGER', 'SYNTH_CREATE_%d' % self.sequence, scope, symbol, params)
        self.assertEqual(len(client.requests), 1)
        if params['type'] == 'LIMIT':
            self.assertEqual(client.requests[0]['timeInForce'], 'GTX')
        else:
            self.assertNotIn('timeInForce', client.requests[0])
            self.assertNotIn('price', client.requests[0])
        self.assertEqual(client.requests[0]['reduceOnly'], reduce_only)
        return manager, client, client_id

    def _cancel(self, manager, symbol, client_id):
        manager._BinanceAPIManager__far_cancelOrder(
            'TRADEMANAGER', 'SYNTH_CANCEL', self.manager_scopes[manager], symbol, client_id)
        self.assertTrue(manager.ipcA.results[-1]['complete'])
        self.assertTrue(manager.ipcA.results[-1]['functionResult']['result'])
        self.assertFalse(orders.trackers(manager))
        return manager.ipcA.results[-1]['functionResult']['orderResult']

    def _result(self, manager):
        result = manager.ipcA.results[-1]['functionResult']
        self.assertTrue(result['result'])
        return result['orderResult']

    def _stream(self, event):
        key = event['trade_id']
        if key in self.stream_trades:
            if self.stream_trades[key] != event:
                raise ValueError('conflicting synthetic duplicate')
            return False
        self.stream_trades[key] = deepcopy(event)
        symbol, quantity, price = event['symbol'], event['quantity'], event['price']
        pnl = self._apply_fill(self.stream_positions, self.stream_entry_cost,
                               symbol, event['side'], quantity, price)
        self.stream_fees += event['fee']
        self.stream_pnl += pnl
        self.stream_wallet += pnl - event['fee']
        return True

    def _apply_fill(self, positions, entry_costs, symbol, side, quantity, price):
        """Invented one-times long futures ledger; margin is separate from wallet."""
        if side == 'BUY':
            positions[symbol] += quantity
            entry_costs[symbol] += quantity * price
            return D('0')
        self.assertGreaterEqual(positions[symbol], quantity)
        average = entry_costs[symbol] / positions[symbol]
        pnl = quantity * (price - average)
        positions[symbol] -= quantity
        entry_costs[symbol] -= quantity * average
        return pnl

    def _observe(self, symbol, result, manager):
        """Compare cumulative original-function REST result with synthetic fills."""
        key = (self.manager_scopes[manager], result['clientOrderId'])
        scripted = self.scripted_fills[key]
        executed = D(str(result['executedQuantity']))
        self.assertEqual(scripted['symbol'], symbol)
        self.assertEqual(result['side'], scripted['side'])
        self.assertEqual(executed, scripted['quantity'])
        if executed:
            self.assertEqual(D(str(result['averagePrice'])), scripted['price'])
        previous = self.order_observations.get(key, D('0'))
        self.assertGreaterEqual(executed, previous)
        delta = executed - previous
        if delta:
            price = D(str(result['averagePrice']))
            fee = delta * price * (TAKER_RATE if result['type'] == 'MARKET' else MAKER_RATE)
            if result['side'] == 'BUY' and previous == 0:
                self.entry_counts[symbol] += 1
            pnl = self._apply_fill(self.rest_positions, self.rest_entry_cost,
                                   symbol, result['side'], delta, price)
            self.rest_fees += fee
            self.rest_pnl += pnl
            self.rest_wallet += pnl - fee
        if scripted['quantity'] and key not in self.stream_order_progress:
            event = deepcopy(scripted)
            self.assertTrue(self._stream(event))
            self.assertFalse(self._stream(event))  # Stream re-delivery is idempotent.
            self.stream_order_progress[key] = scripted['quantity']
        self.order_observations[key] = executed
        self.assertEqual(self.rest_positions, self.stream_positions)
        self.assertEqual(self.rest_fees, self.stream_fees)
        self.assertEqual(self.rest_wallet, self.stream_wallet)
        self.assertEqual(self.rest_entry_cost, self.stream_entry_cost)
        self.assertEqual(self.rest_pnl, self.stream_pnl)

    def _entry_and_clear(self, symbol, quantity, price):
        manager, _, _ = self._create(symbol, quantity, price)
        self._observe(symbol, self._result(manager), manager)
        self.assertEqual(self.rest_positions[symbol], quantity)
        self._clear(symbol)

    def _clear(self, symbol):
        remaining = self.rest_positions[symbol]
        self.assertGreater(remaining, 0)
        manager, client, _ = self._create(
            symbol, remaining, self.exit_prices[symbol], side='SELL', reduce_only=True)
        self.assertEqual(D(str(client.requests[0]['quantity'])), remaining)
        self._observe(symbol, self._result(manager), manager)
        self.assertEqual(self.rest_positions[symbol], 0)

    def _step(self, number, action):
        if number in (5, 6):
            self.entry_counts = dict.fromkeys(SYMBOLS, 0)
        started = time.perf_counter_ns()
        record = {'step': number, 'passed': False}
        self.steps.append(record)
        try:
            action()
            record['passed'] = True
        finally:
            record.update(elapsed_ms=round((time.perf_counter_ns() - started) / 1e6, 3),
                          position_remaining={s: str(q) for s, q in self.rest_positions.items()},
                          open_orders=sum(len(orders.trackers(m)) for m in self.managers),
                          unknown_orders=self.unknown_orders,
                          cross_account_id_collisions=self.cross_account_id_collisions,
                          wallet_usdt=str(self.rest_wallet),
                          margin_usdt=str(sum(self.rest_entry_cost.values())),
                          available_usdt=str(self.rest_wallet - sum(self.rest_entry_cost.values())),
                          realized_pnl_usdt=str(self.rest_pnl),
                          fee_usdt=str(self.rest_fees),
                          position_error=str(sum(abs(self.rest_positions[s] - self.stream_positions[s])
                                                 for s in SYMBOLS)),
                          fee_error=str(abs(self.rest_fees - self.stream_fees)))

    def test_synthetic_seven_step_rehearsal(self):
        try:
            self._step(1, self._baseline)
            self._step(2, self._resting_cancel)
            self._step(3, lambda: self._entry_and_clear(SYMBOLS[0], *self.specs[SYMBOLS[0]]))
            self._step(4, lambda: self._entry_and_clear(SYMBOLS[1], *self.specs[SYMBOLS[1]]))
            self._step(5, self._two_symbols_held)
            self._step(6, self._partial_and_unknown)
            self._step(7, self._final_off)
        finally:
            print('MINIMUM_ORDER_REHEARSAL ' + json.dumps(
                {'synthetic_only': True, 'real_order_allowed': False,
                 'filter_reference_checked_at_kst': '2026-12-17 22:49:55',
                 'frozen_synthetic_quotes': True,
                 'initial_usdt': '50', 'steps': self.steps},
                ensure_ascii=False, separators=(',', ':')))

    def _baseline(self):
        self.assertIs(self.account._Account__tradeStatus, False)
        self.assertEqual(self.rest_positions, self.stream_positions)
        self.assertEqual(self.rest_fees, 0)
        # Selection and guard pure functions are connected below before any mock order.
        self._select_and_guard()

    def _select_and_guard(self):
        # Invented fills use frozen reference quotes; this never fetches public data.
        info, books = _public_fixtures()
        self.server_filters = {}
        for rules, book in zip(info['symbols'], books):
            symbol = rules['symbol']
            scenario = SCENARIOS[symbol]
            rules['orderTypes'] = ['MARKET', 'LIMIT']
            rules['quantityPrecision'] = scenario['precision']
            rules['filters'] = [
                {'filterType': 'PRICE_FILTER', 'minPrice': scenario['min_price'],
                 'maxPrice': scenario['max_price'], 'tickSize': scenario['tick']},
                {'filterType': 'LOT_SIZE', 'minQty': scenario['step'],
                 'maxQty': scenario['max_qty'], 'stepSize': scenario['step']},
                {'filterType': 'MARKET_LOT_SIZE', 'minQty': scenario['step'],
                 'maxQty': scenario['market_max_qty'], 'stepSize': scenario['step']},
                {'filterType': 'MIN_NOTIONAL', 'notional': '5'},
            ]
            self.server_filters[symbol] = rules['filters']
            book.update(bidPrice=scenario['bid'], askPrice=scenario['ask'])
        selected = select_candidates(info, books)
        self.assertEqual(selected['status'], 'selected')
        self.assertTrue(selected['preview_only'])
        self.assertFalse(selected['order_allowed'])
        self.candidates = {item['symbol']: item for item in selected['candidates']}
        self.assertEqual(set(self.candidates), set(SYMBOLS))
        self.specs = {}
        for symbol in SYMBOLS:
            scenario = SCENARIOS[symbol]
            price = D(scenario['ask'] if symbol == 'XRPUSDT' else scenario['bid'])
            amount = preview_quantity(symbol, price, D('50'), self.server_filters[symbol],
                                      scenario['precision'])
            self.assertEqual(amount['status'], 'valid', amount['reasons'])
            self.specs[symbol] = D(amount['quantity']), price
        self.exit_prices = {s: D(SCENARIOS[s]['bid']) for s in SYMBOLS}
        for symbol in SYMBOLS:
            self.assertTrue(self._guard(symbol, *self.specs[symbol], 'BUY', False)['allowed'])
        self.steps[-1]['amount_orders'] = {
            s: {'amount_usdt': '10', 'allocated_cap_usdt': '10', 'quantity': str(q),
                'reference_price': str(p), 'expected_notional_usdt': str(q * p)}
            for s, (q, p) in self.specs.items()}

    def _state(self, symbol, quantity, price, side, reduce_only):
        state = valid_state()
        state.update(active_symbol=symbol,
                     phase='concurrent_simulation' if self.steps[-1]['step'] == 5 else 'individual',
                     unknown_response=self.unknown_orders > 0,
                     available_balance=str(self.rest_wallet - sum(self.rest_entry_cost.values())),
                     accrued_fees=str(self.rest_fees), realized_pnl=str(self.rest_pnl),
                     unrealized_pnl=str(sum(self.rest_positions[s] * self.specs[s][1]
                                            - self.rest_entry_cost[s] for s in SYMBOLS)),
                     margin_in_use=str(sum(self.rest_entry_cost.values())))
        for current, record in state['symbols'].items():
            filters = self.candidates[current]['filters']
            lot = filters['MARKET_LOT_SIZE' if current == 'XRPUSDT'
                          or (current == symbol and reduce_only) else 'LOT_SIZE']
            record.update(min_quantity=lot['minQty'],
                          step_size=lot['stepSize'],
                          min_notional=filters['MIN_NOTIONAL']['notional'],
                          max_quantity=lot['maxQty'],
                          max_allocated_balance='10', allocated_balance='10',
                          mark_price=str(self.specs[current][1]), entry_price=str(self.specs[current][1]),
                          position_quantity=str(self.rest_positions[current]),
                          filled_quantity=str(self.rest_positions[current]),
                          entry_count=self.entry_counts[current],
                          pending_orders=sum(
                              tracker['positionSymbol'] == current
                              for manager in self.managers
                              for tracker in orders.trackers(manager).values()))
        state['request'].update(symbol=symbol, action='exit' if reduce_only else 'entry',
                                quantity=str(quantity), price=str(price), side=side,
                                reduce_only=reduce_only)
        if reduce_only or symbol == 'XRPUSDT':
            state['request']['type'] = 'MARKET'
            state['request'].pop('time_in_force', None)
        else:
            state['request'].update(type='LIMIT', time_in_force='GTX', execution_mode='ADAPTIVE')
        return state

    def _guard(self, symbol, quantity, price, side, reduce_only):
        return evaluate_guard(self._state(symbol, quantity, price, side, reduce_only))

    def _resting_cancel(self):
        symbol = 'RKLBUSDT'
        quantity, price = self.specs[symbol]
        manager, client, client_id = self._create(symbol, quantity, price, status='NEW', executed=D('0'))
        self.assertFalse(manager.ipcA.results[-1]['complete'])
        client.cancel = dict(client.response, status='CANCELED')
        result = self._cancel(manager, symbol, client_id)
        self.assertEqual(result['executedQuantity'], 0)
        self._observe(symbol, result, manager)

    def _two_symbols_held(self):
        # Confirm each fill before the next order; hold both exposures together.
        for symbol in SYMBOLS:
            quantity, price = self.specs[symbol]
            manager, _, _ = self._create(symbol, quantity, price)
            self._observe(symbol, self._result(manager), manager)
        self.assertTrue(all(self.rest_positions[s] > 0 for s in SYMBOLS))
        self.steps[-1]['concurrent_positions'] = {s: str(q) for s, q in self.rest_positions.items()}
        for symbol in SYMBOLS:
            self._clear(symbol)

    def _partial_and_unknown(self):
        symbol = 'RKLBUSDT'
        quantity, price = self.specs[symbol]
        step = D(self.candidates[symbol]['filters']['LOT_SIZE']['stepSize'])
        half = (quantity // (step * 2)) * step
        self.assertTrue(0 < half < quantity)
        self.steps[-1]['partial_symbol'] = symbol
        self.steps[-1]['partial_quantity'] = str(half)
        manager, client, client_id = self._create(
            symbol, quantity, price, status='PARTIALLY_FILLED', executed=half)
        partial = self._result(manager)
        with self.assertRaises(AssertionError):
            self._observe(symbol, dict(partial, executedQuantity=float(quantity)), manager)
        with self.assertRaises(AssertionError):
            self._observe(symbol, dict(partial, averagePrice=float(price + 1)), manager)
        self._observe(symbol, partial, manager)
        client.cancel = dict(client.response, status='CANCELED')
        self._observe(symbol, self._cancel(manager, symbol, client_id), manager)
        self.assertEqual(self.rest_positions[symbol], half)
        self._clear(symbol)  # Only filled quantity, never original quantity.
        event = next(iter(self.stream_trades.values()))
        with self.assertRaises(ValueError):
            self._stream(dict(event, fee=event['fee'] + D('1')))
        existing_key = next(iter(self.scripted_fills))
        existing_fill = deepcopy(self.scripted_fills[existing_key])
        with self.assertRaises(AssertionError):
            self._record_fill(*existing_key, deepcopy(existing_fill))
        self.assertEqual(self.scripted_fills[existing_key], existing_fill)
        self.steps[-1]['same_account_duplicate_id_rejected'] = True
        # Independent uncertain-response scenario, after confirmed partial cleanup.
        self.entry_counts = dict.fromkeys(SYMBOLS, 0)
        manager, client, client_id = self._create(symbol, quantity, price, timeout=True)
        self.assertFalse(manager.ipcA.results)
        key = (self.manager_scopes[manager], client_id)
        self.assertTrue(orders.trackers(manager)[key]['unconfirmed'])
        client.query = TimeoutError('synthetic query timeout')
        orders.poll(manager)
        client.query = orders.APIError(-2013)
        for _ in range(600):
            if not orders.trackers(manager):
                break
            orders.trackers(manager)[key]['lastCheckTime'] = 0
            orders.poll(manager)
        self.assertFalse(orders.trackers(manager))
        self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'ORDERSTATEUNKNOWN')
        self.unknown_orders += 1
        self.assertEqual(client.calls.count('create'), 1)  # Unknown never auto-retries.
        state = self._state(symbol, quantity, price, 'BUY', False)
        state['unknown_response'] = True
        decision = evaluate_guard(state)
        self.assertFalse(decision['allowed'])
        self.assertTrue(decision['manual_review_required'])
        self.steps[-1]['unknown_requires_manual_review'] = True
        duplicate = self._state(symbol, quantity, price, 'BUY', False)
        duplicate.update(unknown_response=False, duplicate_request=True)
        self.assertFalse(evaluate_guard(duplicate)['allowed'])

    def _final_off(self):
        # A separate, flat memory fixture exercises switching; the unknown case stays OFF.
        control = self._zero_account()
        self.assertTrue(control.setAccountTradeStatus('offline', True)['pending'])
        self.assertIs(control._Account__tradeStatus, False)
        self.assertTrue(master.complete_control(control)['result'])
        self.assertIs(control._Account__tradeStatus, True)
        self.assertTrue(control.setAccountTradeStatus('offline', False)['result'])
        self.assertIs(control._Account__tradeStatus, False)
        self.assertTrue(master.complete_control(control)['result'])
        self.assertIs(control._Account__tradeStatus, False)
        self.assertIs(self.account._Account__tradeStatus, False)
        self.assertFalse(self.account._Account__orderCreationRequest_generate(
            SYMBOLS[0], 'ENTRY', 'MARKET', 'BUY', 1, None,
            tradeHandlerID=42, strategyID='synthetic'))
        self.assertFalse(master.account_ipc(self.account).matching('createOrder'))
        self.assertFalse(any(orders.trackers(m) for m in self.managers))
        self.assertTrue(all(q == 0 for q in self.rest_positions.values()))
        self.assertEqual(self.rest_positions, self.stream_positions)
        self.assertEqual(self.rest_fees, self.stream_fees)
        self.assertEqual(self.rest_wallet, self.stream_wallet)
        self.assertEqual(self.cross_account_id_collisions, 0)
        self.steps[-1]['final_known_wallet_usdt'] = str(self.rest_wallet)
        self.steps[-1]['master_off'] = True
        self.steps[-1]['isolated_memory_switch_on_off'] = True
        self.steps[-1]['manual_review_required'] = self.unknown_orders > 0
        self.steps[-1]['all_exposure_proven_clear'] = self.unknown_orders == 0
        state = self._state(SYMBOLS[0], *self.specs[SYMBOLS[0]], 'BUY', False)
        state['enabled'] = False
        final = evaluate_guard(state)
        self.assertFalse(final['allowed'])
        self.assertTrue(final['manual_review_required'])

    def test_configuration_routes_original_entry_and_clear_handlers(self):
        """MARKET stays MARKET; ADAPTIVE maps ENTRY to LIMIT and CLEAR to MARKET."""
        self._step(1, self._baseline)
        for symbol in SYMBOLS:
            quantity, buy_price = self.specs[symbol]
            for reduce_only, side, price in ((False, 'BUY', buy_price),
                                             (True, 'SELL', self.exit_prices[symbol])):
                with self.subTest(symbol=symbol, reduce_only=reduce_only):
                    original = self._handler_request(symbol, quantity, price, reduce_only)
                    expected = self._params(symbol, quantity, price, side, reduce_only, 'SYNTH_REFERENCE')
                    self._compare_params(original['orderParams'], expected)

    def test_original_account_allocates_ten_each_and_caps_low_balance(self):
        """Use the unchanged allocator with two 0.5 ratios and 10 USDT caps."""
        for available, expected_each, expected_total in ((50.0, 10.0, 20.0), (12.0, 6.0, 12.0)):
            with self.subTest(allocatable_usdt=available):
                account = self._zero_account()
                asset = account._Account__assets['USDT']
                asset['allocatableBalance'] = available
                for symbol in SYMBOLS:
                    before = asset['allocatedBalance']
                    self.assertEqual(account._Account__allocateBalance(symbol, False), expected_each)
                    self.assertEqual(asset['allocatedBalance'], before)
                    self.assertEqual(account._Account__allocateBalance(symbol, True), expected_each)
                    self.assertEqual(account._Account__positions[symbol]['allocatedBalance'], expected_each)
                    if available < 20:
                        self.assertLess(expected_each, 10)
                self.assertEqual(asset['allocatedBalance'], expected_total)
                self.assertEqual(sum(p['allocatedBalance'] for p in account._Account__positions.values()),
                                 expected_total)
                self.assertLessEqual(expected_total, available)
                self.assertIs(account._Account__tradeStatus, False)
                self.assertFalse(master.account_ipc(account).matching('createOrder'))

    def test_one_manager_equal_ids_preserve_independent_orders(self):
        """Equal IDs across accounts isolate queries, fills, duplicates and cancellation."""
        self._step(1, self._baseline)
        client_id = 'ATMTHETA_SYNTHETIC_DUPLICATE'
        scopes = ('OFFLINE_COLLISION_A', 'OFFLINE_COLLISION_B')
        symbols = ('RKLBUSDT', 'XRPUSDT')
        requests = ('SYNTHETIC_FIRST', 'SYNTHETIC_SECOND')
        clients = []
        for symbol in symbols:
            quantity, price = self.specs[symbol]
            params = self._params(symbol, quantity, price, 'BUY', False, client_id)
            clients.append(MemoryClient(self._response(
                symbol, client_id, quantity, price, 'NEW', D('0'), 'BUY', params['type'])))
        manager, _, _ = orders.fixture(self.exchange, tracked=False)
        manager._BinanceAPIManager__binance_client_users = {
            scope: {'accountInstance': client} for scope, client in zip(scopes, clients)}
        manager._BinanceAPIManager__binance_activatedAccounts_LocalIDs = set(scopes)
        budget = Mock(return_value=True)
        manager._BinanceAPIManager__checkAPIRateLimit = budget
        first_snapshot = None
        for index, (scope, symbol) in enumerate(zip(scopes, symbols)):
            quantity, price = self.specs[symbol]
            params = self._params(symbol, quantity, price, 'BUY', False, client_id)
            manager._BinanceAPIManager__far_createOrder(
                'TRADEMANAGER', requests[index], scope, symbol, params)
            if index == 0:
                first_snapshot = next((deepcopy(item) for item in orders.trackers(manager).values()
                                       if item.get('IPCRID') == requests[0]
                                       and item.get('localID') == scopes[0]
                                       and item.get('positionSymbol') == symbols[0]), None)
                self.assertIsNotNone(first_snapshot)
                self.assertEqual(first_snapshot['IPCRID'], requests[0])
        tracked = list(orders.trackers(manager).values())
        first_retained = any(
            item.get('IPCRID') == requests[0] and item.get('localID') == scopes[0]
            and item.get('positionSymbol') == symbols[0] for item in tracked)
        second_retained = any(
            item.get('IPCRID') == requests[1] and item.get('localID') == scopes[1]
            and item.get('positionSymbol') == symbols[1] for item in tracked)
        self.assertTrue(first_retained)
        self.assertTrue(second_retained)
        first_unchanged_after_registration = any(item == first_snapshot for item in tracked)
        self.assertTrue(first_unchanged_after_registration)
        self.assertEqual(set(orders.trackers(manager)), {(scope, client_id) for scope in scopes})
        peer = orders.trackers(manager)[scopes[1], client_id]
        peer_before = deepcopy(peer)
        first = orders.trackers(manager)[scopes[0], client_id]
        first_before = deepcopy(first)
        spent, sent = budget.call_count, list(clients[0].calls)
        for symbol in symbols:
            quantity, price = self.specs[symbol]
            manager._BinanceAPIManager__far_createOrder(
                'TRADEMANAGER', 'SYNTHETIC_DUPLICATE', scopes[0], symbol,
                self._params(symbol, quantity, price, 'BUY', False, client_id))
            rejected = manager.ipcA.results[-1]
            self.assertTrue(rejected['complete'])
            self.assertEqual(rejected['functionResult']['failType'], 'DUPLICATECLIENTORDERID')
            self.assertEqual(clients[0].calls, sent)
            self.assertEqual(budget.call_count, spent)
            self.assertIs(orders.trackers(manager)[scopes[0], client_id], first)
            self.assertEqual(first, first_before)
        first_quantity, _ = self.specs[symbols[0]]
        partial_quantity = first_quantity / 2
        clients[0].query = dict(clients[0].response, status='PARTIALLY_FILLED',
                                executedQty=str(partial_quantity))
        manager._BinanceAPIManager__checkCreatedOrdersCompletion(localID=scopes[0])
        update = manager.ipcA.results[-1]
        self.assertEqual(update['requestID'], requests[0])
        self.assertEqual(D(str(update['functionResult']['orderResult']['executedQuantity'])), partial_quantity)
        self.assertFalse(update['complete'])
        self.assertIs(orders.trackers(manager)[scopes[1], client_id], peer)
        self.assertEqual(peer, peer_before)
        self.assertEqual(clients[1].calls, ['create'])
        clients[0].cancel = dict(clients[0].response, status='CANCELED', executedQty=str(partial_quantity))
        manager._BinanceAPIManager__far_cancelOrder(
            'TRADEMANAGER', 'SYNTHETIC_CANCEL_FIRST', scopes[0], symbols[0], client_id)
        self.assertEqual(manager.ipcA.results[-1]['functionResult']['closedCreateRequestID'], requests[0])
        self.assertNotIn((scopes[0], client_id), orders.trackers(manager))
        self.assertIs(orders.trackers(manager)[scopes[1], client_id], peer)
        self.assertEqual(peer, peer_before)
        self.assertEqual(clients[1].calls, ['create'])
        clients[1].query = dict(clients[1].response, status='FILLED',
                                executedQty=clients[1].response['origQty'])
        manager._BinanceAPIManager__checkCreatedOrdersCompletion(localID=scopes[1])
        completed = manager.ipcA.results[-1]
        self.assertEqual(completed['requestID'], requests[1])
        self.assertTrue(completed['complete'])
        self.assertFalse(orders.trackers(manager))
        self.assertEqual(clients[0].parameters[-1][0], 'cancel')
        self.assertEqual(clients[1].parameters[-1], ('query', {
            'symbol': symbols[1], 'origClientOrderId': client_id}))
        diagnostic = {
            'synthetic_only': True, 'real_order_allowed': False,
            'single_memory_manager': True, 'distinct_memory_accounts': 2,
            'symbols': list(symbols), 'same_client_id_injected': True,
            'configured_status': 'NEW', 'configured_executed_quantity': '0',
            'create_calls': [client.calls.count('create') for client in clients],
            'first_tracker_retained': first_retained,
            'first_tracker_unchanged': first_unchanged_after_registration,
            'second_tracker_retained': second_retained, 'tracker_count': len(tracked),
            'risk_detected': not first_retained,
            'same_account_duplicate_rejected_before_budget': True,
            'independent_partial_fill_cancel_and_peer_fill': True,
            'final_tracker_count': len(orders.trackers(manager)),
        }
        print('MINIMUM_ORDER_TRACKER_DIAGNOSTIC ' + json.dumps(
            diagnostic, ensure_ascii=False, separators=(',', ':')))
