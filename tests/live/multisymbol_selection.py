"""Select 50 live futures symbols by recorded first one-minute Kline time."""

import time

import requests


EXCHANGE_INFO_URL = 'https://fapi.binance.com/fapi/v1/exchangeInfo'
CONTRACT_TYPES = {'PERPETUAL', 'TRADIFI_PERPETUAL'}


def select_symbols(conn) -> list[tuple[str, int]]:
    """Use one public request and the caller's read-only PostgreSQL connection.

    Missing or ambiguous descriptors abort selection; listing dates never
    substitute for the recorded Kline time. No retries or redirects are made.
    """
    with requests.Session() as session:
        session.trust_env = False
        session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
        with session.get(EXCHANGE_INFO_URL, timeout=(5, 15),
                         allow_redirects=False) as response:
            if response.status_code in (429, 418):
                raise RuntimeError(f'exchangeInfo rate limit/ban HTTP {response.status_code}; stopped without retry')
            if response.status_code != 200:
                raise RuntimeError(f'exchangeInfo HTTP {response.status_code}; stopped without retry')
            try:
                payload = response.json()
            except ValueError as exc:
                raise ValueError('exchangeInfo response is not valid JSON') from exc
    if not isinstance(payload, dict) or not isinstance(payload.get('symbols'), list) or not payload['symbols']:
        raise ValueError('exchangeInfo requires a nonempty symbols list')

    candidates, seen = [], set()
    for index, item in enumerate(payload['symbols']):
        if not isinstance(item, dict) or any(
                not isinstance(item.get(field), str) or not item[field]
                for field in ('symbol', 'contractType', 'status')):
            raise ValueError(f'exchangeInfo invalid symbol entry at index {index}')
        symbol = item['symbol']
        if symbol in seen:
            raise ValueError(f'exchangeInfo duplicate symbol: {symbol}')
        seen.add(symbol)
        if item['contractType'] in CONTRACT_TYPES and item['status'] == 'TRADING':
            candidates.append(symbol)
    if len(candidates) < 50:
        raise ValueError(f'exchangeInfo has only {len(candidates)} supported TRADING symbols; requires 50')

    with conn.cursor() as cur:
        cur.execute('SELECT symbol, kline_firstopents FROM descriptors WHERE symbol = ANY(%s)',
                    (candidates,))
        rows = cur.fetchall()
    grouped = {symbol: [] for symbol in candidates}
    for symbol, first in rows:
        if symbol not in grouped:
            raise ValueError(f'descriptors returned an unexpected symbol: {symbol!r}')
        grouped[symbol].append(first)

    issues = {'missing': [], 'duplicate': [], 'NULL': [], 'invalid timestamp': []}
    now = int(time.time())
    selected = []
    for symbol, values in grouped.items():
        if not values:
            issues['missing'].append(symbol)
        elif len(values) != 1:
            issues['duplicate'].append(f'{symbol} ({len(values)} rows)')
        elif values[0] is None:
            issues['NULL'].append(symbol)
        elif type(values[0]) is not int or not 0 < values[0] <= now or values[0] % 60:
            issues['invalid timestamp'].append(f'{symbol}={values[0]!r}')
        else:
            selected.append((symbol, values[0]))
    errors = [f'{reason}: count={len(items)}, examples={items[:5]!r}'
              for reason, items in issues.items() if items]
    if errors:
        raise ValueError('Cannot determine first-Kline ranking: ' + '; '.join(errors))
    selected.sort(key=lambda item: (item[1], item[0]))
    return selected[:50]
