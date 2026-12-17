"""Read-only minimum-order arithmetic; this module cannot submit orders."""

import copy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
from email.utils import format_datetime, parsedate_to_datetime
import http.client
import json
import os
import time
import unittest

from trade_core.order_filters import checkServerFilters
from trade_core.order_sizing import getExplicitOrderQuantity


BUDGET = Decimal('50')
MAX_AGE_MS = 60_000
SOURCE = 'https://fapi.binance.com/fapi/v1/ticker/bookTicker'
RULE_SOURCE = 'https://fapi.binance.com/fapi/v1/exchangeInfo'
PUBLIC_TARGETS = ('XRPUSDT', 'RKLBUSDT')
PUBLIC_CONTRACT_TYPES = {'XRPUSDT': ('PERPETUAL',),
                         'RKLBUSDT': ('PERPETUAL', 'TRADIFI_PERPETUAL')}
MAX_ALLOCATED_BALANCE = Decimal('10')


def preview_quantity(symbol, price, available, filters, precision):
    """Invoke production sizing/filter checks without any account or order client."""
    result = {'status': 'blocked', 'preview_only': True, 'order_allowed': False,
              'symbol': symbol, 'amount_usdt': '10', 'max_allocated_balance_usdt': '10',
              'allocated_balance_usdt': '10', 'leverage': 1, 'reasons': [],
              'quantity_source': 'trade_core.order_sizing.getExplicitOrderQuantity',
              'filter_check_source': 'trade_core.order_filters.checkServerFilters plus exact Decimal checks',
              'exit': {'order_type': 'MARKET', 'reduce_only': True},
              'market_note': 'market notional is an estimate at a public quote; fill price and final cost are unknown'}
    try:
        if symbol not in PUBLIC_TARGETS:
            raise ValueError('symbol is outside the requested pair')
        if isinstance(precision, bool) or not isinstance(precision, int) or not 0 <= precision <= 18:
            raise ValueError('invalid quantity precision')
        price, available = _number(price), _number(available)
        result['price'] = _text(price)
        if not isinstance(filters, list):
            raise ValueError('invalid filters')
        rules = {}
        for row in filters:
            if not isinstance(row, dict) or not isinstance(row.get('filterType'), str) or row['filterType'] in rules:
                raise ValueError('invalid or duplicate filter')
            rules[row['filterType']] = row
        order_type = 'MARKET' if symbol == 'XRPUSDT' else 'LIMIT'
        lot_type = 'MARKET_LOT_SIZE' if order_type == 'MARKET' else 'LOT_SIZE'
        result.update(order_type=order_type, time_in_force='GTX' if order_type == 'LIMIT' else None,
                      entry_lot_filter=lot_type, exit_lot_filter='MARKET_LOT_SIZE')
        entry_lot, exit_lot = rules[lot_type], rules['MARKET_LOT_SIZE']
        minimum_notional = _number(rules['MIN_NOTIONAL']['notional'])
        result['minimum_notional_usdt_rule'] = _text(minimum_notional)
        with localcontext() as context:
            context.prec = 300
            handler = {'type': 'ENTRY', 'sizeType': 'AMOUNT', 'sizeValue': 10,
                       'reduceOnly': False, 'price': float(price) if order_type == 'LIMIT' else None}
            position = {'quantity': 0.0, 'entryPrice': None, 'currentPrice': float(price)}
            raw = getExplicitOrderQuantity(handler, position, 10, float(available), 1, precision)
            result['production_sized_quantity'] = str(raw)
            quantity = _number(str(raw))
            for label, lot in (('entry', entry_lot), ('market exit', exit_lot)):
                minimum, maximum, step = (_number(lot[key]) for key in ('minQty', 'maxQty', 'stepSize'))
                if minimum > maximum or step > maximum:
                    raise ValueError(label + ' has inconsistent lot bounds')
                if (label == 'entry' and quantity < minimum) or quantity > maximum or quantity % step:
                    raise ValueError(label + ' quantity violates exact lot minimum/maximum/step')
            expected = quantity * price
            result['expected_notional_usdt_before_costs'] = _text(expected)
            result['notional_usdt_before_costs'] = _text(expected)
            if expected > min(MAX_ALLOCATED_BALANCE, available):
                raise ValueError('estimated notional exceeds 10 USDT allocation or available balance')
            if expected < minimum_notional:
                raise ValueError('estimated notional is below the distinct MIN_NOTIONAL rule')
            if order_type == 'LIMIT':
                price_rule = rules['PRICE_FILTER']
                lower, upper, tick = (_number(price_rule[key]) for key in ('minPrice', 'maxPrice', 'tickSize'))
                if price < lower or price > upper or price % tick:
                    raise ValueError('limit price violates exact PRICE_FILTER bounds/tick')
            entry_error = checkServerFilters(filters, order_type, float(quantity),
                float(price) if order_type == 'LIMIT' else None, float(price), True)
            result['server_filter_result'] = entry_error
            if entry_error is not None:
                raise ValueError('production entry filter rejected: ' + str(entry_error.get('type')))
            # Match Account.__processTradeHandlers CLEAR's existing expression.
            exit_raw = round(abs(float(quantity)), precision)
            exit_quantity = _number(str(exit_raw))
            if exit_quantity != quantity:
                raise ValueError('production market close would leave a quantity remainder')
            exit_error = checkServerFilters(filters, 'MARKET', float(exit_quantity), None, float(price), False)
            result['exit'].update(quantity=_text(exit_quantity), server_filter_result=exit_error,
                quantity_source='Account CLEAR: round(abs(position quantity), quantity precision)',
                minimum_notional_note='production CLEAR filter skips entry MIN_NOTIONAL and entry minQty')
            if exit_error is not None:
                raise ValueError('production market exit filter rejected: ' + str(exit_error.get('type')))
            result.update(status='valid', quantity=_text(quantity))
    except (ValueError, TypeError, KeyError, InvalidOperation, OverflowError, ZeroDivisionError) as error:
        result['reasons'].append(str(error))
    return result


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise ValueError('numeric value must be an exact decimal string or integer')
    if len(str(value)) > 80:
        raise ValueError('numeric value is too long')
    result = Decimal(value)
    if not result.is_finite() or result <= 0 or abs(result.adjusted()) > 30:
        raise ValueError('numeric value must be finite and positive')
    return result


def _text(value):
    return format(value, 'f')


def _age(timestamp, now):
    try:
        value = _number(timestamp)
        if value != value.to_integral_value():
            raise ValueError('timestamp is not an integer')
        age = now - int(value)
        if age < 0:
            return age, 'future timestamp'
        if age > MAX_AGE_MS:
            return age, 'stale timestamp'
        return age, None
    except (ValueError, InvalidOperation, TypeError):
        return None, 'missing or invalid timestamp'


def _transport_time(value):
    try:
        value = _number(value)
    except (ValueError, InvalidOperation, TypeError):
        raise ValueError('missing or invalid transport timestamp') from None
    if value != value.to_integral_value():
        raise ValueError('transport timestamp is not an integer')
    return int(value)


def _transport_metadata(info, now):
    """HTTP receipt establishes retrieval time, never rule-content freshness."""
    metadata = {'rules_source': RULE_SOURCE, 'rules_latest_guaranteed': False,
                'rules_note': 'retrieval time does not guarantee the latest rule contents',
                'exchange_server_time_reference_ms': info.get('serverTime')}
    server_age, server_issue = _age(info.get('serverTime'), now)
    metadata.update(exchange_server_time_age_ms=server_age,
                    exchange_server_time_reference_issue=server_issue)
    transport = info.get('_preview_transport')
    if info.get('_preview_source') != 'public' or not isinstance(transport, dict):
        raise ValueError('missing public HTTP retrieval metadata')
    for key in ('exchange_info', 'books'):
        row = transport.get(key)
        if not isinstance(row, dict):
            raise ValueError('missing ' + key + ' retrieval metadata')
        requested = _transport_time(row.get('requested_at_ms'))
        received = _transport_time(row.get('received_at_ms'))
        if requested > received or received > now or now - received > MAX_AGE_MS:
            raise ValueError('invalid or stale ' + key + ' request/receipt timestamp')
        metadata[key + '_requested_at_ms'] = requested
        metadata[key + '_received_at_ms'] = received
        metadata[key + '_retrieval_age_ms'] = now - received
        if key == 'exchange_info':
            raw_date = row.get('http_date')
            try:
                if not isinstance(raw_date, str):
                    raise ValueError('missing HTTP Date')
                date = parsedate_to_datetime(raw_date)
                if date.tzinfo is None or date.utcoffset().total_seconds() != 0:
                    raise ValueError('HTTP Date must specify UTC')
                if format_datetime(date, usegmt=True) != raw_date:
                    raise ValueError('HTTP Date must use the canonical HTTP date format')
                date_ms = int(date.timestamp() * 1000)
            except (ValueError, TypeError, OverflowError, AttributeError):
                raise ValueError('exchange info HTTP Date is missing or invalid') from None
            if date_ms > received or received - date_ms > MAX_AGE_MS:
                raise ValueError('exchange info HTTP Date is future or stale relative to receipt')
            metadata.update(rules_http_date=raw_date, rules_http_date_ms=date_ms,
                            rules_http_date_to_receipt_ms=received - date_ms,
                            rules_retrieved_at_ms=received,
                            rules_http_date_to_server_time_ms=None if server_age is None else date_ms - (now - server_age))
    return metadata, metadata['books_received_at_ms']


def _public_candidate(info, book, now):
    symbol = info['symbol']
    order_type = 'MARKET' if symbol == 'XRPUSDT' else 'LIMIT'
    if order_type not in info.get('orderTypes', []):
        raise ValueError(order_type + ' entry is unsupported')
    if order_type == 'LIMIT' and 'GTX' not in info.get('timeInForce', []):
        raise ValueError('GTX entry is unsupported')
    if 'MARKET' not in info.get('orderTypes', []):
        raise ValueError('MARKET exit is unsupported')
    rows = info.get('filters')
    if not isinstance(rows, list):
        raise ValueError('missing filters')
    rules = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('filterType'), str) or row['filterType'] in rules:
            raise ValueError('invalid or duplicate filter')
        rules[row['filterType']] = row
    price_rule = rules['PRICE_FILTER']
    lower, upper, tick = (_number(price_rule[key]) for key in ('minPrice', 'maxPrice', 'tickSize'))
    bid, ask = _number(book['bidPrice']), _number(book['askPrice'])
    bid_size, ask_size = _number(book['bidQty']), _number(book['askQty'])
    if bid >= ask:
        raise ValueError('locked or crossed book')
    if any(price < lower or price > upper or price % tick for price in (bid, ask)):
        raise ValueError('book violates exact PRICE_FILTER bounds/tick')
    side_prices = {'buy': ask, 'sell': bid} if order_type == 'MARKET' else {'buy': bid, 'sell': ask}
    candidate = {'symbol': symbol, 'entry_order_type': order_type,
                 'time_in_force': 'GTX' if order_type == 'LIMIT' else None,
                 'exit_order_type': 'MARKET', 'exit_reduce_only': True,
                 'max_allocated_balance_usdt': '10', 'amount_usdt': '10',
                 'price_source': SOURCE, 'price_observed_at_ms': book.get('time'),
                 'bid_quantity': _text(bid_size), 'ask_quantity': _text(ask_size),
                 'filters': {key: rules[key] for key in ('PRICE_FILTER', 'LOT_SIZE', 'MARKET_LOT_SIZE', 'MIN_NOTIONAL')},
                 'price_basis': 'BUY ask / SELL bid market estimates' if order_type == 'MARKET' else 'BUY bid / SELL ask GTX references'}
    for side, price in side_prices.items():
        sized = preview_quantity(symbol, _text(price), '50', rows, info.get('quantityPrecision'))
        candidate[side] = sized
        if sized['status'] != 'valid':
            raise ValueError(side + ': ' + '; '.join(sized['reasons']))
    candidate['expected_max_notional_usdt_before_costs'] = _text(max(
        Decimal(candidate[side]['expected_notional_usdt_before_costs']) for side in side_prices))
    candidate['price_age_ms'], candidate['timestamp_issue'] = _age(book.get('time'), now)
    return candidate


def _select_public_targets(exchange_info, books, now, result, book_received):
    """Public previews assess only the user's two symbols, without substitution."""
    result.update(selection_mode='fixed requested symbols', requested_symbols=list(PUBLIC_TARGETS),
                  selection_scope='XRPUSDT and RKLBUSDT only; no replacement symbols', target_results=[],
                  per_symbol_max_allocated_balance_usdt='10', per_symbol_amount_usdt='10', leverage=1,
                  sizing_note='production AMOUNT sizing at public quote proxies; market fills, fees and final cost are unknown')
    valid = []
    with localcontext() as context:
        context.prec = 300
        for symbol in PUBLIC_TARGETS:
            assessment = {'symbol': symbol, 'status': 'blocked', 'reasons': [],
                          'reference_note': 'API field references only; no scheduled time or trading-session conclusion'}
            result['target_results'].append(assessment)
            info_rows = [row for row in exchange_info['symbols'] if isinstance(row, dict) and row.get('symbol') == symbol]
            if len(info_rows) != 1:
                assessment['reasons'].append('contract is absent' if not info_rows else 'duplicate contract records')
            else:
                info = info_rows[0]
                assessment['contract_reference'] = {key: info.get(key) for key in
                    ('status', 'quoteAsset', 'contractType', 'underlyingType', 'underlyingSubType')}
                assessment['time_related_reference'] = {
                    key: value for key, value in info.items()
                    if any(token in str(key).lower() for token in ('time', 'date', 'session'))}
                assessment['time_related_filter_reference'] = [row for row in info.get('filters', [])
                    if isinstance(row, dict) and any(any(token in str(key).lower() for token in ('time', 'date', 'session'))
                        for key in (*row, row.get('filterType', '')))] if isinstance(info.get('filters'), list) else []
                for key, required in (('status', 'TRADING'), ('quoteAsset', 'USDT')):
                    if info.get(key) != required:
                        assessment['reasons'].append(key + '=' + str(info.get(key)) + '; required ' + required)
                if info.get('contractType') not in PUBLIC_CONTRACT_TYPES[symbol]:
                    assessment['reasons'].append('contractType=' + str(info.get('contractType')) +
                        '; allowed ' + ', '.join(PUBLIC_CONTRACT_TYPES[symbol]))
                if not assessment['reasons']:
                    result['eligible_symbol_count'] += 1
                book_rows = [row for row in books if isinstance(row, dict) and row.get('symbol') == symbol]
                if len(book_rows) != 1:
                    assessment['reasons'].append('book is absent' if not book_rows else 'duplicate book records')
                if not assessment['reasons']:
                    try:
                        candidate = _public_candidate(info, book_rows[0], now)
                        issue = candidate['timestamp_issue']
                        candidate['price_received_at_ms'] = book_received
                        candidate['reason'] = 'user-requested fixed symbol; no ranking or substitution'
                        if book_received is not None and issue != 'missing or invalid timestamp':
                            if _transport_time(book_rows[0].get('time')) > book_received:
                                issue = 'book timestamp is after HTTP receipt'
                        if issue:
                            if issue == 'stale timestamp':
                                result['excluded_stale_count'] += 1
                                result['excluded_stale_quotes'].append({'symbol': symbol,
                                    'price_observed_at_ms': candidate['price_observed_at_ms'],
                                    'price_age_ms': candidate['price_age_ms'], 'reason': issue})
                            else:
                                result['timestamp_anomalies'].append({'symbol': symbol, 'reason': issue})
                            raise ValueError(issue)
                        valid.append(candidate)
                        assessment['status'] = 'calculation_valid'
                    except (ValueError, KeyError, TypeError, InvalidOperation) as error:
                        assessment['reasons'].append('invalid rules or book: ' + str(error))
            for reason in assessment['reasons']:
                result['reasons'].append(symbol + ': ' + reason)
        result['valid_population_count'] = len(valid)
        result['population_complete'] = True
        result['calculation_examples'] = valid
        if len(valid) == 2:
            total = sum((Decimal(row['expected_max_notional_usdt_before_costs']) for row in valid), Decimal(0))
            result['total_expected_notional_usdt_before_costs'] = _text(total)
            if total > BUDGET:
                result['reasons'].append('requested pair directional maxima exceed 50 USDT')
            if not result['reasons']:
                result['status'] = 'selected'
                result['candidates'] = valid
                result['calculation_examples'] = []
    result['reasons'].append('PREVIEW ONLY: orders disabled; costs and execution constraints not evaluated')
    return result


def select_candidates(exchange_info, books):
    """Return an untradeable two-symbol preview for an assumed 50 USDT budget.

    Public previews fix XRP MARKET and RKLB LIMIT GTX at AMOUNT 10 each.
    Public quote proxies, fees and price movement are not execution approval.
    """
    now = time.time_ns() // 1_000_000
    result = {'status': 'blocked', 'preview_only': True, 'order_allowed': False,
              'budget_usdt': '50', 'observed_at': datetime.fromtimestamp(now / 1000, timezone.utc).isoformat(),
              'observed_at_ms': now, 'price_source': SOURCE, 'max_age_ms': MAX_AGE_MS,
              'candidates': [], 'calculation_examples': [], 'reasons': [],
              'eligible_symbol_count': 0, 'valid_population_count': 0,
              'excluded_stale_count': 0, 'excluded_stale_quotes': [],
              'timestamp_anomalies': [], 'population_complete': False,
              'rules_latest_guaranteed': False,
              'selection_scope': 'XRPUSDT and RKLBUSDT only; no replacement symbols'}
    try:
        if not isinstance(exchange_info, dict) or not isinstance(exchange_info.get('symbols'), list):
            raise ValueError('invalid exchange info')
        if not isinstance(books, list):
            raise ValueError('books must be a list')
        # Body serverTime is retained as a reference and is not retrieval time.
        result['exchange_observed_at_ms'] = exchange_info.get('serverTime')
        result['exchange_observed_at_note'] = 'compatibility field: body serverTime reference, not HTTP retrieval time'
        result['exchange_server_time_reference_ms'] = exchange_info.get('serverTime')
        raw_transport = exchange_info.get('_preview_transport')
        if isinstance(raw_transport, dict):
            result['retrieval_observations'] = {
                key: {field: row.get(field) for field in ('requested_at_ms', 'received_at_ms', 'http_date')}
                for key, row in raw_transport.items()
                if key in ('exchange_info', 'books') and isinstance(row, dict)}
        try:
            metadata, book_received = _transport_metadata(exchange_info, now)
            result.update(metadata)
        except (ValueError, TypeError, InvalidOperation) as error:
            if exchange_info.get('_preview_source') != 'public':
                raise
            book_received = None
            result['reasons'].append('public retrieval rejected: ' + str(error))
        return _select_public_targets(exchange_info, books, now, result, book_received)
    except (ValueError, KeyError, TypeError, InvalidOperation) as error:
        result['reasons'].append(str(error))
    return result


def _public_fixtures():
    """Synthetic fixed-pair transport metadata; performs no public request."""
    now = time.time_ns() // 1_000_000
    symbols, books = [], []
    for symbol in PUBLIC_TARGETS:
        symbols.append({'symbol': symbol, 'status': 'TRADING', 'quoteAsset': 'USDT',
                        'contractType': 'PERPETUAL', 'orderTypes': ['LIMIT', 'MARKET'], 'timeInForce': ['GTX'],
                        'quantityPrecision': 1,
                        'filters': [{'filterType': 'PRICE_FILTER', 'minPrice': '0.01', 'maxPrice': '10000', 'tickSize': '0.01'},
                                    {'filterType': 'LOT_SIZE', 'minQty': '0.1', 'maxQty': '1000', 'stepSize': '0.1'},
                                    {'filterType': 'MIN_NOTIONAL', 'notional': '5'},
                                    {'filterType': 'MARKET_LOT_SIZE', 'minQty': '0.1', 'maxQty': '1000', 'stepSize': '0.1'}]})
        books.append({'symbol': symbol, 'bidPrice': '10', 'askPrice': '10.01',
                      'bidQty': '100', 'askQty': '100', 'time': now})
    info = {'serverTime': now, 'symbols': symbols}
    info['symbols'][1]['contractType'] = 'TRADIFI_PERPETUAL'
    info['_preview_source'] = 'public'
    info['_preview_transport'] = {
        key: {'requested_at_ms': now - 10, 'received_at_ms': now,
              'http_date': format_datetime(datetime.fromtimestamp(now / 1000, timezone.utc), usegmt=True)}
        for key in ('exchange_info', 'books')}
    return info, books


class MinimumOrderSelectionTests(unittest.TestCase):
    def test_missing_or_future_timestamps_block_current_selection(self):
        for mode in ('missing', 'future'):
            with self.subTest(mode=mode):
                info, books = _public_fixtures()
                if mode == 'missing':
                    books[0].pop('time')
                else:
                    books[0]['time'] += 120_000
                result = select_candidates(info, books)
                self.assertEqual(result['status'], 'blocked')
                self.assertEqual(result['candidates'], [])

    def test_recent_public_retrieval_does_not_use_body_server_time_as_freshness(self):
        info, books = _public_fixtures()
        info['serverTime'] -= 4 * 60 * 60 * 1000
        result = select_candidates(info, books)
        self.assertEqual(result['status'], 'selected')
        self.assertFalse(result['rules_latest_guaranteed'])
        self.assertEqual(result['exchange_server_time_reference_issue'], 'stale timestamp')
        self.assertGreater(result['rules_http_date_to_server_time_ms'], 14_000_000)
        self.assertEqual(result['rules_retrieved_at_ms'], info['_preview_transport']['exchange_info']['received_at_ms'])

    def test_public_http_date_missing_stale_invalid_and_future_are_rejected(self):
        for mode in ('missing', 'stale', 'invalid', 'future'):
            with self.subTest(mode=mode):
                info, books = _public_fixtures()
                row = info['_preview_transport']['exchange_info']
                if mode == 'missing':
                    row.pop('http_date')
                elif mode == 'invalid':
                    row['http_date'] = 'not an HTTP date'
                else:
                    offset = -120_000 if mode == 'stale' else 120_000
                    row['http_date'] = format_datetime(datetime.fromtimestamp((row['received_at_ms'] + offset) / 1000, timezone.utc), usegmt=True)
                result = select_candidates(info, books)
                self.assertEqual(result['status'], 'blocked')
                self.assertTrue(any('HTTP Date' in reason for reason in result['reasons']))

    def test_missing_or_impossible_transport_timestamps_are_reported(self):
        for mode in ('missing_metadata', 'missing_receipt', 'future_receipt', 'request_after_receipt', 'stale_receipt'):
            with self.subTest(mode=mode):
                info, books = _public_fixtures()
                row = info['_preview_transport']['books']
                if mode == 'missing_metadata': info.pop('_preview_transport')
                elif mode == 'missing_receipt': row.pop('received_at_ms')
                elif mode == 'future_receipt': row['received_at_ms'] += 120_000
                elif mode == 'request_after_receipt': row['requested_at_ms'] += 120_000
                elif mode == 'stale_receipt':
                    row['requested_at_ms'] -= 120_000
                    row['received_at_ms'] -= 120_000
                result = select_candidates(info, books)
                self.assertEqual(result['status'], 'blocked')
                self.assertTrue(result['reasons'])

    def test_quote_after_receipt_is_reported_even_if_not_future_at_evaluation(self):
        info, books = _public_fixtures()
        row = info['_preview_transport']['books']
        row['received_at_ms'] -= 2_000
        row['requested_at_ms'] -= 2_000
        books[0]['time'] -= 1_000
        result = select_candidates(info, books)
        self.assertEqual(result['status'], 'blocked')
        self.assertEqual(result['timestamp_anomalies'][0]['reason'], 'book timestamp is after HTTP receipt')

    def test_public_pair_is_fixed_in_requested_order_without_cheaper_replacement(self):
        info, books = _public_fixtures()
        other_info, other_books = _public_fixtures()
        other_info['symbols'][0]['symbol'] = other_books[0]['symbol'] = 'OTHERUSDT'
        other_info['symbols'][0]['filters'][2]['notional'] = '1'
        info['symbols'].append(other_info['symbols'][0])
        books.append(other_books[0])
        # Exchange response order and unrelated contracts never alter the pair.
        info['symbols'].reverse()
        books.reverse()
        result = select_candidates(info, books)
        self.assertEqual(result['status'], 'selected')
        self.assertEqual([row['symbol'] for row in result['candidates']], list(PUBLIC_TARGETS))
        self.assertEqual(result['eligible_symbol_count'], 2)
        self.assertEqual(result['valid_population_count'], 2)

    def test_public_pair_failure_preserves_other_valid_example_without_replacement(self):
        for mode in ('absent_contract', 'not_trading', 'wrong_quote', 'no_market', 'bad_filter', 'missing_book', 'stale_book'):
            with self.subTest(mode=mode):
                info, books = _public_fixtures()
                if mode == 'absent_contract': info['symbols'].pop(0)
                elif mode == 'not_trading': info['symbols'][0]['status'] = 'PENDING_TRADING'
                elif mode == 'wrong_quote': info['symbols'][0]['quoteAsset'] = 'USDC'
                elif mode == 'no_market': info['symbols'][0]['orderTypes'] = ['LIMIT']
                elif mode == 'bad_filter': info['symbols'][0]['filters'][0]['tickSize'] = '0'
                elif mode == 'missing_book': books.pop(0)
                elif mode == 'stale_book': books[0]['time'] -= 120_000
                result = select_candidates(info, books)
                self.assertEqual(result['status'], 'blocked')
                self.assertEqual(result['candidates'], [])
                self.assertEqual([row['symbol'] for row in result['calculation_examples']], ['RKLBUSDT'])
                self.assertTrue(result['target_results'][0]['reasons'])
                self.assertEqual(result['target_results'][0]['symbol'], 'XRPUSDT')

    def test_exact_public_contract_types_and_reference_fields(self):
        info, books = _public_fixtures()
        rules = info['symbols'][1]
        rules.update(underlyingType='EQUITY', underlyingSubType=['TRADFI'], deliveryDate=1234567890000,
                     tradingSession={'source_value': 'REFERENCE_ONLY'})
        result = select_candidates(info, books)
        reference = result['target_results'][1]
        self.assertEqual(result['status'], 'selected')
        self.assertEqual(reference['contract_reference']['contractType'], 'TRADIFI_PERPETUAL')
        self.assertEqual(reference['contract_reference']['underlyingType'], 'EQUITY')
        self.assertEqual(reference['time_related_reference']['deliveryDate'], 1234567890000)
        self.assertIn('no scheduled time', reference['reference_note'])
        for index, invalid_type in ((0, 'TRADIFI_PERPETUAL'), (1, 'TRADFI_PERPETUAL'), (1, 'UNKNOWN_PERPETUAL')):
            info, books = _public_fixtures()
            info['symbols'][index]['contractType'] = invalid_type
            result = select_candidates(info, books)
            self.assertEqual(result['status'], 'blocked')
            self.assertTrue(any('contractType=' in reason for reason in result['target_results'][index]['reasons']))

    def test_configured_amount_prices_lots_and_market_close(self):
        info, books = _public_fixtures()
        for rules, book, symbol, bid, ask, tick, step, precision in (
                (info['symbols'][0], books[0], 'XRPUSDT', '0.7639', '0.7640', '0.0001', '0.1', 1),
                (info['symbols'][1], books[1], 'RKLBUSDT', '55.05', '55.06', '0.01', '0.01', 2)):
            book.update(bidPrice=bid, askPrice=ask)
            rules['quantityPrecision'] = precision
            rules['filters'][0].update(minPrice=tick, tickSize=tick)
            for row in rules['filters']:
                if row['filterType'] in ('LOT_SIZE', 'MARKET_LOT_SIZE'):
                    row.update(minQty=step, stepSize=step)
        result = select_candidates(info, books)
        self.assertEqual(result['status'], 'selected')
        xrp, rklb = result['candidates']
        self.assertEqual(xrp['entry_order_type'], 'MARKET')
        self.assertEqual(xrp['buy']['price'], '0.7640')
        self.assertEqual(xrp['sell']['price'], '0.7639')
        self.assertEqual(xrp['buy']['quantity'], '13.0')
        self.assertEqual(rklb['entry_order_type'], 'LIMIT')
        self.assertEqual(rklb['time_in_force'], 'GTX')
        self.assertEqual(rklb['buy']['price'], '55.05')
        self.assertEqual(rklb['sell']['price'], '55.06')
        self.assertEqual(rklb['buy']['quantity'], '0.18')
        for candidate in (xrp, rklb):
            for side in ('buy', 'sell'):
                sized = candidate[side]
                self.assertLessEqual(Decimal(sized['expected_notional_usdt_before_costs']), Decimal('10'))
                self.assertEqual(sized['minimum_notional_usdt_rule'], '5')
                self.assertEqual(sized['exit']['quantity'], sized['quantity'])
                self.assertEqual(sized['exit']['order_type'], 'MARKET')
                self.assertTrue(sized['exit']['reduce_only'])
                self.assertIsNone(sized['server_filter_result'])

    def test_configured_minimum_rule_and_exact_market_exit_lot_can_block(self):
        for mode in ('notional', 'market_exit_lot', 'non_decimal_step', 'missing_market_lot'):
            info, books = _public_fixtures()
            filters = info['symbols'][1]['filters']
            if mode == 'notional': filters[2]['notional'] = '11'
            elif mode == 'market_exit_lot': filters[3]['maxQty'] = '0.1'
            elif mode == 'non_decimal_step': filters[1]['stepSize'] = '0.3'
            elif mode == 'missing_market_lot': filters.pop(3)
            result = select_candidates(info, books)
            self.assertEqual(result['status'], 'blocked')
            self.assertEqual([row['symbol'] for row in result['calculation_examples']], ['XRPUSDT'])
            self.assertTrue(result['target_results'][1]['reasons'])

    def test_market_xrp_does_not_require_gtx_but_rklb_does(self):
        info, books = _public_fixtures()
        info['symbols'][0]['timeInForce'] = ['GTC']
        self.assertEqual(select_candidates(info, books)['status'], 'selected')
        info['symbols'][1]['timeInForce'] = ['GTC']
        result = select_candidates(info, books)
        self.assertEqual(result['status'], 'blocked')
        self.assertIn('GTX', str(result['target_results'][1]['reasons']))

    def test_malformed_rules_books_and_duplicates_fail_closed(self):
        for mutation in ('zero_tick', 'zero_step', 'zero_notional', 'nan', 'infinity', 'zero_qty', 'negative', 'crossed', 'off_tick',
                         'bounds', 'maximum', 'missing_book', 'duplicate_book',
                         'duplicate_symbol', 'duplicate_filter', 'no_gtx', 'float', 'missing_filter'):
            with self.subTest(mutation=mutation):
                info, books = _public_fixtures()
                symbol = info['symbols'][1]
                if mutation == 'zero_tick': symbol['filters'][0]['tickSize'] = '0'
                elif mutation == 'zero_step': symbol['filters'][1]['stepSize'] = '0'
                elif mutation == 'zero_notional': symbol['filters'][2]['notional'] = '0'
                elif mutation == 'nan': books[0]['bidPrice'] = 'NaN'
                elif mutation == 'infinity': books[0]['askPrice'] = 'Infinity'
                elif mutation == 'zero_qty': books[0]['bidQty'] = '0'
                elif mutation == 'negative': books[0]['askQty'] = '-1'
                elif mutation == 'crossed': books[0]['bidPrice'] = '11'
                elif mutation == 'off_tick': books[0]['bidPrice'] = '10.001'
                elif mutation == 'bounds': symbol['filters'][0]['maxPrice'] = '1'
                elif mutation == 'maximum': symbol['filters'][1]['maxQty'] = '0.1'
                elif mutation == 'missing_book': books.pop(1)
                elif mutation == 'duplicate_book': books.append(copy.deepcopy(books[1]))
                elif mutation == 'duplicate_symbol': info['symbols'].append(copy.deepcopy(symbol))
                elif mutation == 'duplicate_filter': symbol['filters'].append(copy.deepcopy(symbol['filters'][0]))
                elif mutation == 'no_gtx': symbol['timeInForce'] = ['GTC']
                elif mutation == 'float': books[0]['bidPrice'] = 10.0
                elif mutation == 'missing_filter': symbol['filters'].pop(2)
                self.assertEqual(select_candidates(info, books)['status'], 'blocked')

    def test_insufficient_and_invalid_payloads_block(self):
        for info, books in [(None, []), ({'symbols': []}, []),
                            ({'symbols': [None]}, []), ({'symbols': []}, None)]:
            self.assertEqual(select_candidates(info, books)['status'], 'blocked')
        info, books = _public_fixtures()
        info['symbols'] = info['symbols'][:1]
        self.assertEqual(select_candidates(info, books)['status'], 'blocked')

    def test_invalid_target_contract_blocks_without_replacement(self):
        for field, value in [('status', 'BREAK'), ('quoteAsset', 'USDC'), ('contractType', 'CURRENT_QUARTER')]:
            info, books = _public_fixtures()
            info['symbols'][0][field] = value
            result = select_candidates(info, books)
            self.assertEqual(result['status'], 'blocked')
            self.assertEqual(result['candidates'], [])
            self.assertEqual([row['symbol'] for row in result['calculation_examples']], ['RKLBUSDT'])


def _public_snapshot():
    """Exactly one GET per fixed public endpoint, with no retries or redirects."""
    payloads, transport = [], {}
    for key, path in (('exchange_info', '/fapi/v1/exchangeInfo'), ('books', '/fapi/v1/ticker/bookTicker')):
        connection = http.client.HTTPSConnection('fapi.binance.com', timeout=8)
        try:
            requested = time.time_ns() // 1_000_000
            connection.request('GET', path, headers={'Accept': 'application/json'})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError('public snapshot stopped: HTTP ' + str(response.status))
            raw = response.read(16 * 1024 * 1024 + 1)
            if len(raw) > 16 * 1024 * 1024:
                raise RuntimeError('public snapshot stopped: oversized response')
            received = time.time_ns() // 1_000_000
            dates = [value for name, value in response.getheaders() if name.lower() == 'date']
            transport[key] = {'requested_at_ms': requested, 'received_at_ms': received,
                              'http_date': dates[0] if len(dates) == 1 else None}
            payloads.append(json.loads(raw, parse_float=Decimal))
        finally:
            connection.close()
    if not isinstance(payloads[0], dict) or not isinstance(payloads[1], list):
        raise RuntimeError('public snapshot stopped: invalid payload shape')
    payloads[0]['_preview_source'] = 'public'
    payloads[0]['_preview_transport'] = transport
    return payloads


class MinimumOrderPublicPreviewTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_MINIMUM_ORDER_PREVIEW') == 'public', 'explicit public preview opt-in required')
    def test_public_preview_only(self):
        try:
            info, books = _public_snapshot()
            result = select_candidates(info, books)
        except (OSError, http.client.HTTPException, ValueError, RuntimeError) as error:
            # Never emit response bodies, headers, credentials, or local state.
            detail = str(error) if isinstance(error, RuntimeError) else type(error).__name__
            self.fail('public preview stopped without retry: ' + detail)
        print('\nPREVIEW ONLY / ORDERS DISABLED\n' + json.dumps(result, ensure_ascii=False, default=str))
        self.assertTrue(result['preview_only'])
        self.assertFalse(result['order_allowed'])
