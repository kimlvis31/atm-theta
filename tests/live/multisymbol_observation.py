"""Read-only, bounded snapshots for the multisymbol live observation.

The caller owns connection/snapshot freshness and scheduling. Recent minute records
are replacements keyed by (symbol, target, minute), never additive counters.
Historical coverage is descriptor metadata, not proof of row/value completeness.
"""

TARGETS = ('kline', 'depth', 'aggTrade', 'metric')
TABLES = ('klines', 'depths', 'aggtrades', 'metrics')
SOURCES = ('ktype', 'dtype', 'attype', 'mtype')
SOURCE_NAMES = {0: 'fetched', 1: 'empty', 2: 'dummy', 3: 'streamed', 4: 'incomplete'}
RANGE_LIMIT = 4096
RECENT_SECONDS = 300
FINALIZE_GRACE_SECONDS = 15
VALUE_COLUMNS = (
    ('p_open', 'p_high', 'p_low', 'p_close', 'ntrades', 'v', 'q', 'v_tb', 'q_tb'),
    tuple(f'{side}{index}' for side in ('bids', 'asks') for index in range(6)),
    ('quantity_buy', 'quantity_sell', 'ntrades_buy', 'ntrades_sell', 'notional_buy', 'notional_sell'),
    ('open_interest', 'open_interest_value', 'long_short_ratio'))


def _ranges(value, lower, upper):
    """Clip inclusive descriptor ranges to [lower, upper), merging overlaps."""
    merged = []
    for item in value or []:
        if (not isinstance(item, list) or len(item) != 2
                or any(type(bound) is not int for bound in item) or item[0] > item[1]):
            raise ValueError('Invalid inclusive descriptor range')
    for left, right in sorted(value or []):
        left, right = max(left, lower), min(right + 1, upper)
        if left >= right:
            continue
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return merged


def _seconds(ranges):
    return sum(right - left for left, right in ranges)


def _history(first, available, dummy, available_count, dummy_count, upper,
             available_type, dummy_type):
    result = {'first_open': first,
              'available_state': 'null' if available_count is None else
                                 'empty_array' if available_count == 0 else 'recorded',
              'dummy_state': 'null' if dummy_count is None else
                             'empty_array' if dummy_count == 0 else 'recorded'}
    for name, kind in (('available', available_type), ('dummy', dummy_type)):
        if kind not in (None, 'null', 'array'):
            result.update(status='invalid_range_type', invalid_field=name, json_type=kind)
            return result
    if (available_count or 0) > RANGE_LIMIT or (dummy_count or 0) > RANGE_LIMIT:
        result['status'] = 'range_limit_exceeded'
        return result
    lower = int(first) if first is not None else 0
    try:
        covered = _ranges(available, lower, upper)
        dummies = _ranges(dummy, lower, upper)
    except ValueError:
        result['status'] = 'invalid_range_elements'
        return result
    result.update(available_seconds=_seconds(covered), dummy_seconds=_seconds(dummies))
    if first is None:
        result['status'] = 'first_open_unknown'
        result['gap_seconds'] = None
        return result
    result['expected_seconds'] = max(0, upper - lower)
    if available_count is None:
        result.update(status='no_recorded_range', gap_seconds=None)
        return result
    cursor, gaps = lower, []
    for left, right in covered:
        if cursor < left:
            gaps.append([cursor, left - 1])
        cursor = right
    if cursor < upper:
        gaps.append([cursor, upper - 1])
    result.update(status='observed', gap_seconds=sum(b - a + 1 for a, b in gaps),
                  gap_count=len(gaps), gaps=gaps[:16], gaps_truncated=len(gaps) > 16)
    return result


def observe(conn, symbols, started_at, now, *, recent_lower=None, recent_upper=None):
    """Return one JSON-serializable snapshot; execute SELECTs only.

    ``now`` and ``started_at`` are UTC epoch seconds. The five-minute rolling
    window includes every selected symbol, including symbols with no saved rows.
    Missing rows are candidates only: no receive/commit timestamps exist here.
    Do not sum rolling snapshots; replace each minute by its key. Compare history
    seconds with the first successful snapshot to measure net progress.
    """
    if type(started_at) is not int or type(now) is not int or now < started_at:
        raise ValueError('Expected integer UTC seconds with now >= started_at')
    symbols = list(symbols)
    if len(symbols) != 50 or len(set(symbols)) != 50 or not all(
            isinstance(symbol, str) and symbol for symbol in symbols):
        raise ValueError('Expected exactly 50 distinct nonempty symbols')
    history_upper = started_at // 60 * 60
    live_lower = (started_at + 59) // 60 * 60
    upper = now // 60 * 60
    lower = max(live_lower, upper - RECENT_SECONDS)
    if recent_upper is not None:
        if type(recent_upper) is not int or recent_upper % 60 or recent_upper > upper:
            raise ValueError('recent_upper must be a closed UTC minute boundary')
        upper = recent_upper
        lower = max(live_lower, upper - RECENT_SECONDS)
    if recent_lower is not None:
        lower = recent_lower
    if (type(lower) is not int or lower % 60 or lower < live_lower
            or lower > upper or upper - lower > RECENT_SECONDS):
        # Before the first full minute closes there is simply no live window.
        if recent_lower is not None or recent_upper is not None or lower != live_lower:
            raise ValueError('Recent window must be aligned and at most five minutes')
        lower = upper
    columns = ([f'{target.lower()}_firstopents' for target in TARGETS]
               + [f'{table}_{kind}ranges' for kind in ('available', 'dummy') for table in TABLES])
    range_columns = columns[4:]
    # Lengths are returned separately so NULL, [] and safety-limit skips differ.
    lengths = [f"CASE WHEN jsonb_typeof({column})='array' THEN jsonb_array_length({column}) END"
               for column in range_columns]
    expressions = columns[:4] + [
        f'CASE WHEN ({length}) <= {RANGE_LIMIT} THEN {column} END'
        for column, length in zip(range_columns, lengths)] + lengths + [
            f'jsonb_typeof({column})' for column in range_columns]
    history = {}
    recent = {symbol: {} for symbol in symbols}
    with conn.cursor() as cur:
        cur.execute('SELECT symbol, ' + ', '.join(expressions)
                    + ' FROM public.descriptors WHERE symbol = ANY(%s)', (symbols,))
        descriptors = {row[0]: row[1:] for row in cur.fetchall()}
        for symbol in symbols:
            row = descriptors.get(symbol)
            history[symbol] = {target: {'status': 'descriptor_missing'} for target in TARGETS}
            if row is not None:
                for index, target in enumerate(TARGETS):
                    history[symbol][target] = _history(
                        row[index], row[index + 4], row[index + 8],
                        row[index + 12], row[index + 16], history_upper,
                        row[index + 20], row[index + 24])
        for target, table, source, values in zip(TARGETS, TABLES, SOURCES, VALUE_COLUMNS):
            rows = []
            if lower < upper:
                metric = (', count(*) FILTER (WHERE open_interest IS NULL), '
                          'count(*) FILTER (WHERE open_interest_value IS NULL), '
                          'count(*) FILTER (WHERE long_short_ratio IS NULL), '
                          'count(*) FILTER (WHERE (open_interest IS NOT NULL OR '
                          'open_interest_value IS NOT NULL OR long_short_ratio IS NOT NULL) '
                          'AND (open_interest IS NULL OR open_interest_value IS NULL OR '
                          'long_short_ratio IS NULL))') if target == 'metric' else ''
                time_valid = '(t_open = EXTRACT(EPOCH FROM time) AND mod(t_open, 60) = 0 AND t_close = t_open + 59)'
                complete = '(' + ' AND '.join(f'{name} IS NOT NULL' for name in values) + ')'
                all_null = '(' + ' AND '.join(f'{name} IS NULL' for name in values) + ')'
                cur.execute(
                    'SELECT symbol, (floor(EXTRACT(EPOCH FROM time)/60)*60)::bigint AS minute, '
                    f'count(*), array_agg(DISTINCT {source}), '
                    f'count(*) FILTER (WHERE {source}=4), '
                    f'count(*) FILTER (WHERE {time_valid}), '
                    f'count(*) FILTER (WHERE {time_valid} AND {source} IN (0,3) AND {complete}), '
                    f'count(*) FILTER (WHERE NOT COALESCE({time_valid},false)), '
                    f'count(*) FILTER (WHERE {all_null}), '
                    f'count(*) FILTER (WHERE NOT {complete} AND NOT {all_null})'
                    + metric + f' FROM public.{table} WHERE symbol = ANY(%s) '
                    'AND time >= to_timestamp(%s) AND time < to_timestamp(%s) '
                    'GROUP BY symbol, minute', (symbols, lower, upper))
                rows = cur.fetchall()
            by_symbol = {symbol: {} for symbol in symbols}
            for symbol, minute, count, sources, incomplete, closed, normal, invalid_time, empty, partial, *nulls in rows:
                entry = {'minute': int(minute), 'rows': int(count),
                         'sources': sorted(sources, key=lambda value: -1 if value is None else value),
                         'incomplete': int(incomplete), 'closed_rows': int(closed),
                         'normal_rows': int(normal), 'invalid_time_rows': int(invalid_time),
                         'all_null_rows': int(empty), 'partial_rows': int(partial)}
                if nulls:
                    entry['metric_nulls'] = dict(zip(
                        ('open_interest', 'open_interest_value', 'long_short_ratio', 'partial_rows'),
                        map(int, nulls)))
                by_symbol[symbol][int(minute)] = entry
            for symbol in symbols:
                minutes = by_symbol[symbol]
                expected = list(range(lower, upper, 60))
                latest = max((minute for minute, item in minutes.items()
                              if item['normal_rows']), default=None)
                recent[symbol][target] = {
                    'minutes': [minutes.get(minute, {'minute': minute, 'rows': 0,
                                                   'sources': [], 'closed_rows': 0})
                                for minute in expected],
                    'missing_candidates': [minute for minute in expected
                                           if now >= minute + 60 + FINALIZE_GRACE_SECONDS
                                           and not minutes.get(minute, {}).get('closed_rows')],
                    'abnormal_candidates': [minute for minute in expected
                                            if now >= minute + 60 + FINALIZE_GRACE_SECONDS
                                            and minutes.get(minute, {}).get('rows')
                                            and (not minutes[minute]['normal_rows']
                                                 or minutes[minute]['normal_rows'] != minutes[minute]['rows'])],
                    'pending_minutes': [minute for minute in expected
                                        if now < minute + 60 + FINALIZE_GRACE_SECONDS],
                    'latest_closed_open': latest,
                    'latest_closed_age_seconds': None if latest is None else now - (latest + 60),
                    'latest_age_lower_bound_seconds': max(0, now - lower) if latest is None and expected else None}
    return {'observed_at': now, 'started_at': started_at,
            'window': {'history_upper_exclusive': history_upper, 'recent_lower': lower,
                       'recent_upper_exclusive': upper, 'finalize_grace_seconds': FINALIZE_GRACE_SECONDS},
            'source_names': {str(key): value for key, value in SOURCE_NAMES.items()},
            'history': history, 'recent': recent}
