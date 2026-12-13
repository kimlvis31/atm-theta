"""Stream read-only logical row-volume reconciliation while collection is stopped.

pg_column_size(row) describes visible logical row values, not table/index/WAL,
TOAST or compressed physical allocation. Compare only complete before/after runs;
the caller excludes measurement time from its throughput denominator.
"""

TABLES = ('klines', 'depths', 'aggtrades', 'metrics')
SOURCES = ('ktype', 'dtype', 'attype', 'mtype')
VALUES = (
    ('p_open', 'p_high', 'p_low', 'p_close', 'ntrades', 'v', 'q', 'v_tb', 'q_tb'),
    tuple(f'{side}{index}' for side in ('bids', 'asks') for index in range(6)),
    ('quantity_buy', 'quantity_sell', 'ntrades_buy', 'ntrades_sell', 'notional_buy', 'notional_sell'),
    ('open_interest', 'open_interest_value', 'long_short_ratio'))
DAY = 86400
CHUNK_DAYS = 7
MAX_SPAN_DAYS = 20 * 366


def iter_volume(conn, symbols, cutoff):
    """Yield metadata and day aggregates without retaining a complete scan.

    Requires an autocommit, read-only connection with a nonzero <=30s statement
    timeout. Each query has its own snapshot; collection must remain stopped.
    Failures propagate and no final ``done`` record is yielded on failure.
    Missing day records mean no visible rows, provided the full run completed.
    """
    symbols = list(symbols)
    if (type(cutoff) is not int or len(symbols) != 50
            or not all(isinstance(symbol, str) and symbol for symbol in symbols)
            or len(set(symbols)) != 50):
        raise ValueError('Expected integer cutoff and exactly 50 distinct symbols')
    if not conn.autocommit:
        raise ValueError('Volume reconciliation requires autocommit snapshots')
    symbols.sort()
    with conn.cursor() as cur:
        cur.execute("SELECT current_setting('transaction_read_only'), "
                    "EXTRACT(EPOCH FROM current_setting('statement_timeout')::interval)")
        readonly, timeout = cur.fetchone()
    if readonly != 'on' or not 0 < float(timeout) <= 30:
        raise ValueError('Requires read-only connection and statement timeout <=30 seconds')
    yield {'kind': 'meta', 'cutoff': cutoff, 'symbols': symbols, 'tables': list(TABLES),
           'row_bytes_meaning': 'logical_pg_column_size_visible_row', 'chunk_days': CHUNK_DAYS}
    for table, source, values in zip(TABLES, SOURCES, VALUES):
        # Fifty indexed endpoint lookups avoid an unbounded initial MIN/MAX scan.
        with conn.cursor() as cur:
            cur.execute(
                'SELECT EXTRACT(EPOCH FROM min(first_row.time)), '
                'EXTRACT(EPOCH FROM max(last_row.time)) '
                'FROM unnest(%s::text[]) AS selected(symbol) '
                f'LEFT JOIN LATERAL (SELECT time FROM public.{table} '
                'WHERE symbol=selected.symbol ORDER BY time LIMIT 1) first_row ON true '
                f'LEFT JOIN LATERAL (SELECT time FROM public.{table} '
                'WHERE symbol=selected.symbol ORDER BY time DESC LIMIT 1) last_row ON true',
                (symbols,))
            first, last = cur.fetchone()
        if first is None and last is None:
            yield {'kind': 'empty', 'table': table}
            yield {'kind': 'table_done', 'table': table, 'rows': 0}
            continue
        if first is None or last is None:
            raise ValueError(f'{table}: inconsistent endpoint metadata')
        lower = int(first // DAY) * DAY
        upper = (int(last // DAY) + 1) * DAY
        if lower < 0 or upper - lower > MAX_SPAN_DAYS * DAY:
            raise ValueError(f'{table}: visible time span exceeds safety bound')
        yield {'kind': 'bounds', 'table': table, 'lower': lower, 'upper': upper}
        time_valid = ('(t.t_open=EXTRACT(EPOCH FROM t.time) AND mod(t.t_open,60)=0 '
                      'AND t.t_close=t.t_open+59)')
        complete = '(' + ' AND '.join(f't.{name} IS NOT NULL' for name in values) + ')'
        any_value = '(' + ' OR '.join(f't.{name} IS NOT NULL' for name in values) + ')'
        normal = f'({time_valid} AND t.{source} IN (0,3) AND {complete})'
        partial = f'(t.{source}=4 OR ({any_value} AND NOT {complete}))'
        metric_null = f'NOT {complete}' if table == 'metrics' else 'false'
        total = 0
        for chunk_lower in range(lower, upper, CHUNK_DAYS * DAY):
            chunk_upper = min(upper, chunk_lower + CHUNK_DAYS * DAY)
            with conn.cursor() as cur:
                cur.execute(
                    'SELECT t.symbol, (floor(EXTRACT(EPOCH FROM t.time)/86400)*86400)::bigint AS day, '
                    "CASE WHEN t.time < to_timestamp(%s) THEN 'history' ELSE 'live' END AS period, "
                    'count(*), sum(pg_column_size(t))::bigint, '
                    f'count(*) FILTER (WHERE {normal}), '
                    f'count(*) FILTER (WHERE NOT COALESCE({normal},false) AND {partial}), '
                    'count(DISTINCT t.t_open), min(t.t_open), max(t.t_open), '
                    f'count(*) FILTER (WHERE NOT COALESCE({time_valid},false)), '
                    f'count(*) FILTER (WHERE {metric_null}) '
                    f'FROM public.{table} t WHERE t.symbol=ANY(%s) '
                    'AND t.time >= to_timestamp(%s) AND t.time < to_timestamp(%s) '
                    'GROUP BY t.symbol, day, period ORDER BY day, t.symbol, period',
                    (cutoff, symbols, chunk_lower, chunk_upper))
                # At most 50 symbols * 7 UTC days * 2 cutoff sides, no row payload.
                rows = cur.fetchall()
            for symbol, day, period, count, size, valid, partial_count, distinct, minimum, maximum, invalid, nulls in rows:
                day, count, valid, distinct = int(day), int(count), int(valid), int(distinct)
                total += count
                yield {'kind': 'day', 'table': table, 'symbol': symbol, 'day': day,
                       'period': period, 'rows': count, 'row_bytes': int(size),
                       'normal_rows': valid, 'partial_rows': int(partial_count),
                       'other_rows': count - valid - int(partial_count),
                       'distinct_minutes': distinct, 'min_open': minimum, 'max_open': maximum,
                       'invalid_time_rows': int(invalid), 'metric_null_rows': int(nulls),
                       'complete_day': count == valid == distinct == 1440
                                       and minimum == day and maximum == day + DAY - 60}
        yield {'kind': 'table_done', 'table': table, 'rows': total}
    yield {'kind': 'done'}
