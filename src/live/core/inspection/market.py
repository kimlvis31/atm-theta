"""Read-only collection inspection. All public ranges use UTC seconds [start, end).

Descriptor coverage is metadata, never proof of complete rows. Minute validity
requires exactly one closed, complete fetched/streamed row. Counts of partial,
dummy and empty minutes may overlap. Pass outstanding_gaps back as previous_gaps
to recheck older holes as well as the current window, without retaining rows.
"""
import ipaddress
import json
from pathlib import Path

import psycopg2


TARGETS = ('kline', 'depth', 'aggTrade', 'metric')
TABLES = ('klines', 'depths', 'aggtrades', 'metrics')
SOURCES = ('ktype', 'dtype', 'attype', 'mtype')
FIELDS = (
    ('p_open', 'p_high', 'p_low', 'p_close', 'ntrades', 'v', 'q', 'v_tb', 'q_tb'),
    tuple(f'{side}{index}' for side in ('bids', 'asks') for index in range(6)),
    ('quantity_buy', 'quantity_sell', 'ntrades_buy', 'ntrades_sell', 'notional_buy', 'notional_sell'),
    ('open_interest', 'open_interest_value', 'long_short_ratio'))
CHUNK_SECONDS = 3600
_RANGE_CHUNK = 1024


def _window(start, end):
    if (type(start) is not int or type(end) is not int or start < 0
            or end < start or start % 60 or end % 60):
        raise ValueError('Expected nonnegative UTC integer minute boundaries with start <= end')


def _read(root, relative):
    try:
        value = json.loads((root / relative).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        raise ValueError(f'Cannot read {Path(relative).name} configuration') from None
    if not isinstance(value, dict):
        raise ValueError(f'{Path(relative).name} configuration must be an object')
    return value


def _settings(root):
    raw = _read(root, 'sys/configs/live/core/dmConfig_cSymbols.config')
    flags = {}
    for symbol, value in raw.items():
        if (not isinstance(symbol, str) or not symbol or not isinstance(value, dict)
                or any(type(value.get(key, False)) is not bool for key in
                       ('collectingHistorical', 'collectingStream'))):
            raise ValueError('Invalid collection symbol flags')
        flags[symbol] = {key: value.get(key, False) for key in
                         ('collectingHistorical', 'collectingStream')}
    config = _read(root, 'sys/configs/live/core/dmConfig.config')
    endpoint = _read(root, 'sys/configs/common/system.config').get('marketDB')
    if not isinstance(endpoint, dict):
        raise ValueError('Configured marketDB endpoint is required')
    host, port = endpoint.get('host'), endpoint.get('port')
    try:
        local = host == 'localhost' or (isinstance(host, str) and
                                      ipaddress.IPv4Address(host).is_loopback)
    except ipaddress.AddressValueError:
        local = False
    if not local or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('Invalid local marketDB endpoint')
    if any(not isinstance(config.get(key), str) or not config[key] for key in
           ('pg_dbName', 'pg_user', 'pg_password')):
        raise ValueError('Configured market database credentials are required')
    return flags, dict(host=host, port=port, dbname=config['pg_dbName'],
                       user=config['pg_user'], password=config['pg_password'])


def _merge(ranges):
    result = []
    for left, right in sorted(ranges):
        if left >= right:
            continue
        if result and left <= result[-1][1]:
            result[-1][1] = max(right, result[-1][1])
        else:
            result.append([left, right])
    return result


def _contains(ranges, minute):
    return any(left <= minute < right for left, right in ranges)


def _previous(gaps, flags):
    plans = {}
    if gaps is None:
        return plans
    if not isinstance(gaps, list):
        raise ValueError('previous_gaps must be a list of outstanding gap objects')
    for gap in gaps:
        if (not isinstance(gap, dict) or gap.get('symbol') not in flags
                or gap.get('target') not in TARGETS):
            raise ValueError('Invalid previous gap symbol or target')
        start, end = gap.get('start'), gap.get('end')
        _window(start, end)
        key = gap['symbol'], gap['target']
        plans.setdefault(key, []).append([start, end])
    return {key: _merge(ranges) for key, ranges in plans.items()}


def _history(first, available, dummy, end):
    result = {'first_open': first, 'status': 'observed', 'available_seconds': None,
              'dummy_seconds': None, 'good_seconds': None}
    if first is None:
        result['status'] = 'first_open_unknown'
        return result
    if type(first) is not int or first < 0:
        result['status'] = 'invalid_first_open'
        return result
    if available is None:
        result['status'] = 'available_unknown'
        return result
    def clip(value):
        if not isinstance(value, list):
            raise ValueError('Invalid descriptor ranges')
        for pair in value:
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(bound) is not int for bound in pair) or pair[0] > pair[1]):
                raise ValueError('Invalid descriptor range')
        return _merge((max(first, left), min(end, right + 1)) for left, right in value)
    try:
        covered, dummies = clip(available), clip(dummy if dummy is not None else [])
    except ValueError:
        result['status'] = 'invalid_or_excessive_ranges'
        return result
    available_seconds = sum(right-left for left, right in covered)
    overlap = 0
    index = 0
    for left, right in covered:
        while index < len(dummies) and dummies[index][1] <= left:
            index += 1
        cursor = index
        while cursor < len(dummies) and dummies[cursor][0] < right:
            overlap += max(0, min(right, dummies[cursor][1]) - max(left, dummies[cursor][0]))
            cursor += 1
    result.update(available_seconds=available_seconds,
                  dummy_seconds=sum(right-left for left, right in dummies),
                  good_seconds=available_seconds-overlap)
    return result


def _read_history(cursor, symbols, end):
    columns = ([f'{target.lower()}_firstopents' for target in TARGETS] +
               [f'{table}_{kind}ranges' for kind in ('available', 'dummy') for table in TABLES])
    # SQL NULL and JSON null both mean absent metadata; malformed ranges stay
    # unknown. Bound each transfer, continuing until every descriptor is read.
    rows, pending, offset = {}, list(symbols), 0
    while pending:
        expressions = columns[:4] + [
            f"CASE WHEN {name} IS NULL OR {name}='null'::jsonb THEN NULL "
            f"WHEN jsonb_typeof({name})='array' THEN "
            f"jsonb_path_query_array({name}, '$[{offset} to {offset + _RANGE_CHUNK - 1}]') "
            f"ELSE 'false'::jsonb END" for name in columns[4:]]
        cursor.execute('SELECT symbol, ' + ', '.join(expressions) +
                       ' FROM public.descriptors WHERE symbol = ANY(%s)', (pending,))
        pending = []
        for packet in cursor.fetchall():
            symbol, values = packet[0], packet[1:]
            aggregate = rows.setdefault(symbol, list(values[:4]) + [[] for _ in range(8)])
            more = False
            for index, chunk in enumerate(values[4:], 4):
                if aggregate[index] is False:
                    continue
                if chunk is None:
                    aggregate[index] = None
                    continue
                if (not isinstance(chunk, list) or any(
                        not isinstance(pair, list) or len(pair) != 2 or
                        any(type(bound) is not int for bound in pair) or pair[0] > pair[1]
                        for pair in chunk)):
                    aggregate[index] = False
                    continue
                more = more or len(chunk) == _RANGE_CHUNK
                merged = _merge((left, right + 1) for left, right in (aggregate[index] or []) + chunk)
                aggregate[index] = [[left, right - 1] for left, right in merged]
            if more:
                pending.append(symbol)
        offset += _RANGE_CHUNK
    return {symbol: {target: (_history(rows[symbol][index], rows[symbol][index+4],
                                       rows[symbol][index+8], end) if symbol in rows else
                              {'status': 'descriptor_missing', 'good_seconds': None})
                     for index, target in enumerate(TARGETS)} for symbol in symbols}


def _query(cursor, index, symbols, start, end):
    source, fields = SOURCES[index], FIELDS[index]
    complete = '(' + ' AND '.join(f'{name} IS NOT NULL' for name in fields) + ')'
    all_null = '(' + ' AND '.join(f'{name} IS NULL' for name in fields) + ')'
    time_valid = '(t_open=EXTRACT(EPOCH FROM time) AND mod(t_open,60)=0 AND t_close=t_open+59)'
    valid = f'({time_valid} AND {source} IN (0,3) AND {complete})'
    conditions = [valid, f'{source}=2', f'{source}=4', f'NOT COALESCE({time_valid},false)',
                  all_null, f'{source}=1', f'NOT COALESCE({source} IN (0,3),false)',
                  f'{valid} AND ntrades=0' if index == 0 else 'false']
    conditions += [f'{name} IS NULL' for name in fields]
    conditions += [f'NOT {complete} AND NOT {all_null}']
    cursor.execute('SELECT symbol, (floor(EXTRACT(EPOCH FROM time)/60)*60)::bigint AS minute, '
                   'count(*), ' + ', '.join(f'count(*) FILTER (WHERE {item})' for item in conditions) +
                   f' FROM public.{TABLES[index]} WHERE symbol = ANY(%s) '
                   'AND time >= to_timestamp(%s) AND time < to_timestamp(%s) '
                   'GROUP BY symbol, minute', (symbols, start, end))
    return {(row[0], int(row[1])): tuple(map(int, row[2:])) for row in cursor.fetchall()}


def _state(row, index):
    if row is None:
        return list(FIELDS[index]), ['absent']
    count, valid, dummy, incomplete, invalid_time, all_null, empty, bad_source, zero, *nulls = row
    fields = [name for name, missing in zip(FIELDS[index], nulls) if missing]
    reasons = []
    if count != 1:
        reasons.append('duplicate')
    if dummy:
        reasons.append('dummy')
    if incomplete:
        reasons.append('incomplete')
    if invalid_time:
        fields += ['t_open', 't_close']
        reasons.append('invalid_time')
    if all_null:
        reasons.append('all_null')
    elif row[-1]:
        reasons.append('partial')
    if empty:
        reasons.append('empty')
    if bad_source:
        fields.append(SOURCES[index])
        reasons.append('invalid_source')
    return sorted(set(fields)), sorted(reasons)


def _append(gaps, symbol, target, minute, fields, reasons):
    if (gaps and gaps[-1]['end'] == minute and gaps[-1]['symbol'] == symbol
            and gaps[-1]['target'] == target and gaps[-1]['missing_fields'] == fields
            and gaps[-1]['reasons'] == reasons):
        gaps[-1]['end'] = minute + 60
    else:
        gaps.append(dict(symbol=symbol, target=target, start=minute, end=minute+60,
                         missing_fields=fields, reasons=reasons))


def _summary():
    return dict(expected_minutes=0, valid_minutes=0, invalid_minutes=0, missing_minutes=0,
                partial_minutes=0, dummy_minutes=0, all_null_minutes=0, empty_minutes=0,
                incomplete_minutes=0, invalid_time_minutes=0, latest_open=None,
                latest_valid_open=None, zero_trade_minutes=0,
                expected_no_trade_minutes=0,
                aggtrade_missing_with_zero_trades_minutes=0,
                aggtrade_missing_with_trades_minutes=0, gaps=[])


def _record(summary, row, index, minute, valid, comparison):
    summary['expected_minutes'] += 1
    summary['valid_minutes' if valid else 'invalid_minutes'] += 1
    summary['missing_minutes'] += int(row is None)
    if comparison is not None:
        summary['aggtrade_missing_with_'+comparison+'_minutes'] += 1
        summary['expected_no_trade_minutes'] += int(comparison == 'zero_trades')
    if row is None:
        return
    if 'latest_open' in summary:
        summary['latest_open'] = minute
        if valid:
            summary['latest_valid_open'] = minute
    for name, condition in (('partial', row[-1]), ('dummy', row[2]), ('all_null', row[5]),
                            ('empty', row[6]), ('incomplete', row[3]), ('invalid_time', row[4])):
        summary[name+'_minutes'] += int(bool(condition))
    summary['zero_trade_minutes'] += int(index == 0 and valid and bool(row[8]))


def inspectMarket(root, start, end, *, previous_gaps=None):
    """Inspect configured market DB only; never start services or modify settings.

    ``root`` is the repository Path. ``symbols`` counts describe [start,end) only;
    latest timestamps are within that window. ``outstanding_gaps`` also preserves
    unrecovered previous gaps outside it. A valid zero-trade kline does not make
    an absent aggTrade row valid; its absence is counted separately for diagnosis
    and excluded from recovery requests when zero trades are proven by the kline.
    Errors suppress connection details. No partial result is returned on failure.
    """
    if not isinstance(root, Path):
        raise TypeError('root must be a pathlib.Path')
    _window(start, end)
    flags, connection = _settings(root)
    previous = _previous(previous_gaps, flags)
    active = sorted(symbol for symbol, value in flags.items() if any(value.values()))
    plans = {key: list(ranges) for key, ranges in previous.items()}
    for symbol in active:
        for target in TARGETS:
            key = symbol, target
            plans[key] = _merge(plans.get(key, []) + [[start, end]])
    symbols = sorted(set(active) | {symbol for symbol, target in previous})
    result = dict(window={'start': start, 'end': end},
                  collection={symbol: flags[symbol] for symbol in symbols},
                  symbols={symbol: {target: _summary() for target in TARGETS} for symbol in active},
                  status='complete', complete=True, hourly=[], outstanding_gaps=[],
                  recheck=dict(requested_minutes=sum(
                      (right-left)//60 for ranges in previous.values() for left, right in ranges),
                      recovered_minutes=0, outstanding_minutes=0, resolved_no_trade_minutes=0))
    if not active or start == end:
        result.update(status='empty_selection' if not active else 'empty_window', complete=False,
                      history={}, database_size_bytes=None,
                      outstanding_gaps=[] if previous_gaps is None else previous_gaps.copy())
        return result
    hourly = {}
    for lower in range(start // CHUNK_SECONDS * CHUNK_SECONDS, end, CHUNK_SECONDS):
        hourly[lower] = dict(start=max(start, lower), end=min(end, lower+CHUNK_SECONDS),
                            targets={target: {key: value for key, value in _summary().items()
                                              if key not in ('latest_open', 'latest_valid_open', 'gaps')}
                                     for target in TARGETS})
    result['hourly'] = list(hourly.values())
    gaps_by_key = {key: [] for key in plans}
    conn = None
    try:
        conn = psycopg2.connect(**connection, connect_timeout=3,
            options='-c default_transaction_read_only=on -c statement_timeout=10000 '
                    '-c lock_timeout=1000 -c idle_in_transaction_session_timeout=30000')
        conn.set_session(readonly=True, isolation_level='REPEATABLE READ', autocommit=False)
        with conn.cursor() as cursor:
            cursor.execute('SELECT pg_database_size(current_database())')
            result['database_size_bytes'] = int(cursor.fetchone()[0])
            result['history'] = _read_history(cursor, symbols, end)
            for left, right in _merge(pair for ranges in plans.values() for pair in ranges):
                for lower in range(left, right, CHUNK_SECONDS):
                    upper = min(right, lower+CHUNK_SECONDS)
                    rows = []
                    for index, target in enumerate(TARGETS):
                        selected = [symbol for symbol in symbols if any(
                            a < upper and b > lower for dependency in
                            ((target, 'aggTrade') if index == 0 else (target,))
                            for a, b in plans.get((symbol, dependency), []))]
                        rows.append(_query(cursor, index, selected, lower, upper) if selected else {})
                    for (symbol, target), ranges in plans.items():
                        index = TARGETS.index(target)
                        for minute in range(lower, upper, 60):
                            if not _contains(ranges, minute):
                                continue
                            row = rows[index].get((symbol, minute))
                            valid = row is not None and row[0] == row[1] == 1
                            kline = rows[0].get((symbol, minute))
                            comparison = None
                            if (target == 'aggTrade' and row is None and kline is not None
                                    and kline[0] == kline[1] == 1):
                                comparison = 'zero_trades' if kline[8] else 'trades'
                            no_trade = comparison == 'zero_trades'
                            fields, reasons = _state(row, index)
                            if not valid and not no_trade:
                                _append(gaps_by_key[(symbol, target)], symbol, target, minute, fields, reasons)
                            if _contains(previous.get((symbol, target), []), minute):
                                name = ('resolved_no_trade_minutes' if no_trade else
                                        'recovered_minutes' if valid else 'outstanding_minutes')
                                result['recheck'][name] += 1
                            if symbol not in result['symbols'] or not start <= minute < end:
                                continue
                            summary = result['symbols'][symbol][target]
                            _record(summary, row, index, minute, valid, comparison)
                            if not valid:
                                _append(summary['gaps'], symbol, target, minute, fields,
                                        ['expected_no_trades'] if no_trade else reasons)
                            bucket = hourly[minute // CHUNK_SECONDS * CHUNK_SECONDS]['targets'][target]
                            _record(bucket, row, index, minute, valid, comparison)
        for key, gaps in gaps_by_key.items():
            result['outstanding_gaps'].extend(gaps)
        return result
    except psycopg2.Error as error:
        raise RuntimeError(f'Market inspection failed ({type(error).__name__})') from None
    finally:
        if conn is not None:
            conn.close()
