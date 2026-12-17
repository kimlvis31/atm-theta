"""Pure, synthetic minimum-order safety checks. No exchange or environment access."""
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import unittest


SYMBOLS = ('XRPUSDT', 'RKLBUSDT')
ZERO = Decimal('0')


def decimal_value(value, *, signed=False):
    """Accept explicit decimal evidence only; reject floats, booleans and NaN."""
    if not isinstance(value, (str, Decimal)):
        raise ValueError('decimal evidence required')
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError('invalid decimal') from None
    if not number.is_finite() or (not signed and number < ZERO):
        raise ValueError('nonfinite or negative decimal')
    return number


def allocated_quantity(allocated, available, price, step):
    """Floor the synthetic allocation at an estimated price using exact ratios.

    A MARKET estimate never guarantees the subsequent actual execution price.
    """
    step_n, step_d = step.as_integer_ratio()
    cost_n, cost_d = min(allocated, available, Decimal('10')).as_integer_ratio()
    price_n, price_d = price.as_integer_ratio()
    cost_top = cost_n * price_d * step_d
    cost_bottom = cost_d * price_n * step_n
    units = cost_top // cost_bottom
    parts = step.as_tuple()
    coefficient = int(''.join(map(str, parts.digits))) * units
    return Decimal((0, tuple(map(int, str(coefficient))), parts.exponent))


def valid_state():
    """Return invented offline inputs for the two user-designated symbols."""
    return {
        'enabled': True, 'market': 'USD-M', 'position_mode': 'ONE_WAY',
        'phase': 'individual', 'active_symbol': SYMBOLS[0],
        'evidence_confirmed': True, 'stream_connected': True,
        'rest_consistent': True, 'rates_confirmed': True,
        'external_intervention': False, 'unknown_response': False,
        'existing_account_orders': False, 'existing_account_positions': False,
        'duplicate_request': False, 'capital_limit': '50',
        'available_balance': '50', 'margin_in_use': '0',
        'accrued_fees': '0', 'maker_rate': '0.0002', 'taker_rate': '0.0005',
        'realized_pnl': '0', 'unrealized_pnl': '0',
        'symbols': {symbol: {
            'min_quantity': '1', 'step_size': '1', 'min_notional': '5',
            'max_quantity': '100', 'max_allocated_balance': '10', 'allocated_balance': '10',
            'mark_price': '5', 'entry_price': '5',
            'leverage': 1, 'margin_type': 'ISOLATED',
            'position_quantity': '0', 'filled_quantity': '0',
            'entry_count': 0, 'entry_side': 'BUY', 'pending_orders': 0,
        } for symbol in SYMBOLS},
        'request': {'symbol': SYMBOLS[0], 'action': 'entry', 'quantity': '2',
                    'price': '5', 'type': 'MARKET',
                    'reduce_only': False, 'side': 'BUY'},
    }


def evaluate_guard(state):
    """Fail closed on missing evidence; OFF never proves an exposure is closed.

    ``manual_review_required`` means observed or unprovable exposure remains.
    This function evaluates synthetic data only and never creates order output.
    """
    reasons = []
    manual = True
    fee_budget = equity_loss = ZERO
    try:
        if not isinstance(state, dict):
            raise ValueError('state must be a mapping')
        records = state['symbols']
        if not isinstance(records, dict) or set(records) != set(SYMBOLS):
            raise ValueError('exactly the two user-designated symbols required')
        exposure = False
        pending = False
        for symbol in SYMBOLS:
            record = records[symbol]
            for key in ('min_quantity', 'step_size', 'min_notional', 'mark_price', 'entry_price',
                        'position_quantity', 'filled_quantity', 'max_quantity',
                        'max_allocated_balance', 'allocated_balance'):
                decimal_value(record[key])
            if any(decimal_value(record[key]) <= ZERO
                   for key in ('min_quantity', 'step_size', 'min_notional',
                               'mark_price', 'entry_price')):
                raise ValueError('positive symbol filters required')
            if (decimal_value(record['max_quantity']) < decimal_value(record['min_quantity'])
                    or decimal_value(record['max_allocated_balance']) != Decimal('10')
                    or decimal_value(record['allocated_balance']) > Decimal('10')):
                reasons.append('invalid symbol allocation or quantity cap')
            for key in ('entry_count', 'pending_orders'):
                if type(record[key]) is not int or record[key] < 0:
                    raise ValueError('invalid count')
            exposure |= decimal_value(record['position_quantity']) > ZERO
            pending |= record['pending_orders'] > 0
            if (decimal_value(record['position_quantity']) > decimal_value(record['filled_quantity'])
                    or (decimal_value(record['filled_quantity']) > ZERO and record['entry_count'] != 1)
                    or record['entry_count'] > 1):
                reasons.append('contradictory fill or position evidence')
            if type(record['leverage']) is not int or record['leverage'] != 1:
                reasons.append('leverage must be one')
            if record['margin_type'] != 'ISOLATED':
                reasons.append('isolated margin required')
            if record['entry_side'] not in ('BUY', 'SELL'):
                raise ValueError('invalid entry side')
        for key in ('enabled', 'evidence_confirmed', 'stream_connected',
                    'rest_consistent', 'rates_confirmed', 'external_intervention',
                    'unknown_response', 'existing_account_orders',
                    'existing_account_positions', 'duplicate_request'):
            if type(state[key]) is not bool:
                raise ValueError('explicit boolean evidence required')
        manual = (exposure or pending or state['existing_account_orders']
                  or state['existing_account_positions']
                  or not state['evidence_confirmed'] or not state['rest_consistent']
                  or not state['stream_connected'] or state['unknown_response']
                  or state['external_intervention']
                  or 'contradictory fill or position evidence' in reasons)
        for key in ('enabled', 'evidence_confirmed', 'stream_connected',
                    'rest_consistent', 'rates_confirmed'):
            if not state[key]:
                reasons.append(key)
        for key in ('external_intervention', 'unknown_response',
                    'existing_account_orders', 'existing_account_positions',
                    'duplicate_request'):
            if state[key]:
                reasons.append(key)
        if state['market'] != 'USD-M' or state['position_mode'] != 'ONE_WAY':
            reasons.append('USD-M one-way required')
        if state['phase'] not in ('individual', 'concurrent_simulation'):
            reasons.append('unapproved phase')
        if state['active_symbol'] not in SYMBOLS:
            reasons.append('invalid active symbol')

        capital, available, margin, accrued, maker, taker = (
            decimal_value(state[key]) for key in
            ('capital_limit', 'available_balance', 'margin_in_use',
             'accrued_fees', 'maker_rate', 'taker_rate'))
        if capital <= ZERO or capital > Decimal('50') or margin > capital:
            reasons.append('capital cap')
        committed = sum((decimal_value(item['position_quantity']) * decimal_value(item['entry_price'])
                         for item in records.values()), ZERO)
        if margin < committed:
            reasons.append('margin evidence below exposure')
        if maker >= Decimal('1') or taker >= Decimal('1'):
            reasons.append('invalid fee rate')
        equity_loss = max(ZERO, accrued - decimal_value(state['realized_pnl'], signed=True)
                          - decimal_value(state['unrealized_pnl'], signed=True))
        request = state['request']
        symbol = request['symbol']
        if symbol not in SYMBOLS:
            raise ValueError('unapproved symbol')
        record = records[symbol]
        quantity, price = (decimal_value(request[key]) for key in ('quantity', 'price'))
        if quantity <= ZERO or price <= ZERO:
            raise ValueError('positive request values required')
        if request['side'] not in ('BUY', 'SELL'):
            raise ValueError('invalid request side')
        if type(request['reduce_only']) is not bool:
            raise ValueError('explicit reduce_only required')
        if pending:
            reasons.append('pending order exists')
        action = request['action']
        close_reserve = sum((decimal_value(item['position_quantity'])
                             * decimal_value(item['mark_price']) * max(maker, taker)
                             for item in records.values()), ZERO)
        if action == 'entry':
            if symbol == SYMBOLS[0]:
                if request['type'] != 'MARKET' or 'time_in_force' in request:
                    reasons.append('XRP entry must be MARKET without time in force')
                entry_rate = taker
            else:
                if (request['type'] != 'LIMIT' or request.get('time_in_force') != 'GTX'
                        or request.get('execution_mode') != 'ADAPTIVE'):
                    reasons.append('RKLB entry must be ADAPTIVE GTX LIMIT')
                entry_rate = maker
            fee_budget = accrued + close_reserve + quantity * price * (entry_rate + max(maker, taker))
            step = decimal_value(record['step_size'])
            allocated = decimal_value(record['allocated_balance'])
            expected = allocated_quantity(allocated, available, price, step)
            if quantity != expected:
                reasons.append('quantity differs from allocation floor')
            q_n, q_d = quantity.as_integer_ratio()
            p_n, p_d = price.as_integer_ratio()
            n_n, n_d = decimal_value(record['min_notional']).as_integer_ratio()
            if (quantity < decimal_value(record['min_quantity'])
                    or quantity > decimal_value(record['max_quantity'])
                    or q_n * p_n * n_d < n_n * q_d * p_d):
                reasons.append('entry violates quantity or notional filter')
            if (record['entry_count'] != 0
                    or decimal_value(record['position_quantity']) > ZERO
                    or (state['phase'] == 'individual' and exposure)):
                reasons.append('additional entry forbidden')
            if request['reduce_only']:
                reasons.append('entry cannot reduce only')
            if request['side'] != record['entry_side']:
                reasons.append('entry direction differs from confirmed plan')
            if state['phase'] == 'individual' and symbol != state['active_symbol']:
                reasons.append('individual phase symbol')
            required = quantity * price + (fee_budget - accrued)
            if required > available or margin + accrued + required > capital:
                reasons.append('insufficient capital including fees')
        elif action == 'exit':
            if request['type'] != 'MARKET' or 'time_in_force' in request:
                reasons.append('CLEAR must be MARKET without time in force')
            remaining = max(ZERO, decimal_value(record['position_quantity']) - quantity)
            other_reserve = close_reserve - (decimal_value(record['position_quantity'])
                                             * decimal_value(record['mark_price'])
                                             * max(maker, taker))
            fee_budget = (accrued + other_reserve + quantity * price * max(maker, taker)
                          + remaining * decimal_value(record['mark_price']) * max(maker, taker))
            if not request['reduce_only']:
                reasons.append('exit must reduce only')
            if (quantity != decimal_value(record['position_quantity'])
                    or quantity > decimal_value(record['filled_quantity'])):
                reasons.append('CLEAR must equal all confirmed remaining exposure')
            if request['side'] == record['entry_side']:
                reasons.append('exit side does not reduce')
            if quantity % decimal_value(record['step_size']) != ZERO:
                reasons.append('exit step mismatch')
        else:
            reasons.append('invalid action')
    except (KeyError, TypeError, ValueError, InvalidOperation, ArithmeticError):
        reasons.append('missing or invalid evidence')
        manual = True
    return {'allowed': not reasons, 'manual_review_required': bool(manual),
            'reasons': tuple(reasons), 'equity_loss': equity_loss,
            'fee_budget': fee_budget}


class MinimumOrderGuardTests(unittest.TestCase):
    def test_valid_individual_and_explicit_simulation(self):
        state = valid_state()
        before = deepcopy(state)
        self.assertTrue(evaluate_guard(state)['allowed'])
        self.assertEqual(state, before)
        state['request']['symbol'] = SYMBOLS[1]
        self.assertFalse(evaluate_guard(state)['allowed'])
        state['phase'] = 'concurrent_simulation'
        state['request'].update(type='LIMIT', time_in_force='GTX', execution_mode='ADAPTIVE')
        self.assertTrue(evaluate_guard(state)['allowed'])

    def test_evidence_and_account_blocks(self):
        for key in ('enabled', 'evidence_confirmed', 'stream_connected',
                    'rest_consistent', 'rates_confirmed'):
            state = valid_state()
            state[key] = False
            with self.subTest(key=key):
                self.assertFalse(evaluate_guard(state)['allowed'])
        for key in ('external_intervention', 'unknown_response',
                    'existing_account_orders', 'existing_account_positions',
                    'duplicate_request'):
            state = valid_state()
            state[key] = True
            with self.subTest(key=key):
                self.assertFalse(evaluate_guard(state)['allowed'])

    def test_decimal_and_missing_evidence_fail_closed(self):
        for value in ('NaN', 'Infinity', '-1', 1.0, 1, True, None, ''):
            state = valid_state()
            state['available_balance'] = value
            with self.subTest(value=value):
                self.assertFalse(evaluate_guard(state)['allowed'])
        state = valid_state()
        del state['symbols'][SYMBOLS[1]]['filled_quantity']
        result = evaluate_guard(state)
        self.assertFalse(result['allowed'])
        self.assertTrue(result['manual_review_required'])

    def test_capital_checks_and_cost_recording(self):
        for key, value in (('capital_limit', '50.01'), ('available_balance', '5')):
            state = valid_state()
            state[key] = value
            with self.subTest(key=key):
                self.assertFalse(evaluate_guard(state)['allowed'])
        state = valid_state()
        state.update(realized_pnl='-0.2', unrealized_pnl='-0.299', accrued_fees='0.1')
        result = evaluate_guard(state)
        self.assertTrue(result['allowed'])
        self.assertEqual(result['equity_loss'], Decimal('0.599'))
        self.assertEqual(result['fee_budget'], Decimal('0.1100'))

    def test_allocation_floor_and_additional_entry_block(self):
        for key, value in (('quantity', '1'), ('type', 'LIMIT'),
                           ('time_in_force', 'GTC'), ('symbol', 'OTHERUSDT')):
            state = valid_state()
            state['request'][key] = value
            with self.subTest(key=key):
                self.assertFalse(evaluate_guard(state)['allowed'])
        for key, value in (('entry_count', 1), ('position_quantity', '1'),
                           ('pending_orders', 1), ('leverage', 2),
                           ('margin_type', 'CROSSED')):
            state = valid_state()
            state['symbols'][SYMBOLS[0]][key] = value
            with self.subTest(key=key):
                self.assertFalse(evaluate_guard(state)['allowed'])

    def test_reduce_only_and_stop_preserve_exposure(self):
        state = valid_state()
        record = state['symbols'][SYMBOLS[0]]
        record.update(position_quantity='1', filled_quantity='1', entry_count=1)
        state['margin_in_use'] = '5'
        state['request'].update(action='exit', quantity='1', side='SELL', reduce_only=True)
        self.assertTrue(evaluate_guard(state)['allowed'])
        self.assertTrue(evaluate_guard(state)['manual_review_required'])
        for key, value in (('quantity', '2'), ('reduce_only', False), ('side', 'BUY')):
            changed = deepcopy(state)
            changed['request'][key] = value
            with self.subTest(key=key):
                self.assertFalse(evaluate_guard(changed)['allowed'])
        state['enabled'] = False
        self.assertFalse(evaluate_guard(state)['allowed'])
        self.assertTrue(evaluate_guard(state)['manual_review_required'])
        record['position_quantity'] = '0'
        record['pending_orders'] = 1
        self.assertTrue(evaluate_guard(state)['manual_review_required'])

    def test_concurrent_stage_counts_existing_margin_and_close_reserve(self):
        state = valid_state()
        state['phase'] = 'concurrent_simulation'
        state['request'].update(symbol=SYMBOLS[1], type='LIMIT',
                                time_in_force='GTX', execution_mode='ADAPTIVE')
        state['symbols'][SYMBOLS[0]].update(
            position_quantity='1', filled_quantity='1', entry_count=1)
        state['margin_in_use'] = '5'
        self.assertTrue(evaluate_guard(state)['allowed'])
        self.assertEqual(evaluate_guard(state)['fee_budget'], Decimal('0.0095'))
        state['margin_in_use'] = '45'
        self.assertFalse(evaluate_guard(state)['allowed'])
        state['margin_in_use'] = '5'
        state['accrued_fees'] = '0.0905'
        self.assertTrue(evaluate_guard(state)['allowed'])
        state['accrued_fees'] = '0'
        state['symbols'][SYMBOLS[0]]['filled_quantity'] = '0'
        self.assertFalse(evaluate_guard(state)['allowed'])

    def test_exact_allocation_floor_filters_and_direction_phase_symbol(self):
        state = valid_state()
        state['symbols'][SYMBOLS[0]].update(
            min_quantity='0.1', step_size='0.1', allocated_balance='2.9999999999999999999999999999999999999999',
            min_notional='2')
        state['request'].update(price='10', quantity='0.2')
        self.assertTrue(evaluate_guard(state)['allowed'])
        state['request']['quantity'] = '0.3'
        self.assertFalse(evaluate_guard(state)['allowed'])
        state['symbols'][SYMBOLS[0]]['allocated_balance'] = '3'
        self.assertTrue(evaluate_guard(state)['allowed'])
        state['symbols'][SYMBOLS[0]]['min_notional'] = '3.0000000000000000000000000000000000000001'
        self.assertFalse(evaluate_guard(state)['allowed'])
        state['symbols'][SYMBOLS[0]]['min_notional'] = '2'
        for key, value in (('side', 'SELL'), ('symbol', 'OTHERUSDT')):
            changed = deepcopy(state)
            changed['request'][key] = value
            with self.subTest(key=key):
                self.assertFalse(evaluate_guard(changed)['allowed'])
        changed = deepcopy(state)
        changed['phase'] = 'concurrent_live'
        self.assertFalse(evaluate_guard(changed)['allowed'])
        changed = deepcopy(state)
        changed['symbols']['OTHERUSDT'] = deepcopy(changed['symbols'][SYMBOLS[0]])
        self.assertFalse(evaluate_guard(changed)['allowed'])

    def test_available_allocation_caps_and_market_fee(self):
        state = valid_state()
        self.assertEqual(evaluate_guard(state)['fee_budget'], Decimal('0.0100'))
        state['available_balance'] = '7'
        state['request']['quantity'] = '1'
        self.assertTrue(evaluate_guard(state)['allowed'])
        for key, value in (('allocated_balance', '11'), ('max_allocated_balance', '11'),
                           ('max_quantity', '0.5'), ('min_notional', '6')):
            changed = deepcopy(state)
            changed['symbols'][SYMBOLS[0]][key] = value
            with self.subTest(key=key):
                self.assertFalse(evaluate_guard(changed)['allowed'])

    def test_clear_allows_subminimum_remainder_and_price_above_entry_cap(self):
        state = valid_state()
        state['symbols'][SYMBOLS[0]].update(
            step_size='0.1', position_quantity='0.1', filled_quantity='0.2', entry_count=1)
        state['margin_in_use'] = '0.5'
        state['request'].update(action='exit', quantity='0.1', price='110',
                                side='SELL', reduce_only=True)
        self.assertTrue(evaluate_guard(state)['allowed'])
        state['request']['quantity'] = '0.05'
        self.assertFalse(evaluate_guard(state)['allowed'])
