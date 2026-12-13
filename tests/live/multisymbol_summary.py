"""Read-only, streaming reconciliation of completed logical-row reports."""

from collections import Counter
import json
import math


TABLES = ('klines', 'depths', 'aggtrades', 'metrics')
FIELDS = ('rows', 'row_bytes', 'normal_rows', 'partial_rows', 'other_rows',
          'invalid_time_rows', 'metric_null_rows')


def _lines(path):
    with open(path, encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                value = json.loads(line)
            except (ValueError, TypeError) as exc:
                raise ValueError(f'Invalid JSONL at line {number}') from exc
            if not isinstance(value, dict):
                raise ValueError(f'Expected object at line {number}')
            yield value


def _volume(path, phase):
    header = None
    footer = meta = done = False
    finished = set()
    bounded = set()
    previous = None
    totals = {}
    days = {}
    table_rows = Counter()
    all_days = {}
    active_key, active = None, {}
    day_seen = set()

    def finish_day():
        if active_key is None:
            return
        present, complete, sizes = 0, 0, []
        for symbol, values in active.items():
            index = header['symbols'].index(symbol)
            present |= 1 << index
            if (values['rows'] == values['normal_rows'] == values['distinct'] == 1440
                    and values['minimum'] == active_key[1]
                    and values['maximum'] == active_key[1] + 86340):
                complete |= 1 << index
                sizes.append((index, values['bytes']))
        all_days[active_key] = (present, complete, sizes)
    for item in _lines(path):
        event = item.get('event')
        if footer:
            raise ValueError('Records after volume completion')
        if event == 'volume_start':
            if header is not None or item.get('phase') != phase:
                raise ValueError('Duplicate or incorrect volume header')
            symbols = item.get('symbols')
            cutoff = item.get('cutoff')
            if (not isinstance(symbols, list) or len(symbols) != 50
                    or any(not isinstance(s, str) or not s for s in symbols)
                    or len(set(symbols)) != 50 or type(cutoff) is not int or cutoff % 60):
                raise ValueError('Volume requires 50 unique symbols and minute cutoff')
            header = item
        elif event == 'volume_complete':
            if (header is None or not done or finished != set(TABLES)
                    or item.get('phase') != phase or item.get('symbols') != header['symbols']
                    or item.get('cutoff') != header['cutoff']):
                raise ValueError('Incomplete or inconsistent volume completion')
            footer = True
            header = dict(header, completed_at=item.get('completed_at'))
        elif event == 'volume_item' and header is not None and not done:
            kind = item.get('kind')
            if kind == 'meta':
                if (meta or item.get('cutoff') != header['cutoff']
                        or item.get('symbols') != sorted(header['symbols'])
                        or item.get('tables') != list(TABLES)
                        or item.get('row_bytes_meaning') != 'logical_pg_column_size_visible_row'):
                    raise ValueError('Invalid or duplicate volume metadata')
                meta = True
            elif kind == 'day' and meta:
                table, symbol, day, period = (item.get(k) for k in ('table', 'symbol', 'day', 'period'))
                if (table not in TABLES or table in finished or symbol not in header['symbols']
                        or type(day) is not int or day % 86400 or period not in ('history', 'live')):
                    raise ValueError('Invalid day identity')
                key = (TABLES.index(table), day)
                if previous is not None and key < previous:
                    raise ValueError('Unordered table/date record')
                if key != previous:
                    finish_day()
                    active_key, active, day_seen = (table, day), {}, set()
                previous = key
                if (symbol, period) in day_seen:
                    raise ValueError('Duplicate symbol/period day record')
                day_seen.add((symbol, period))
                if any(type(item.get(f)) is not int or item[f] < 0 for f in FIELDS):
                    raise ValueError('Invalid day counters')
                if item['normal_rows'] + item['partial_rows'] + item['other_rows'] != item['rows']:
                    raise ValueError('Day row classifications do not reconcile')
                if type(item.get('complete_day')) is not bool:
                    raise ValueError('Missing complete_day flag')
                complete = item['complete_day']
                if complete and not (item['rows'] == item['normal_rows'] == item.get('distinct_minutes') == 1440
                                     and item.get('min_open') == day and item.get('max_open') == day + 86340):
                    raise ValueError('Invalid complete-day claim')
                target = totals.setdefault((table, period), Counter())
                target.update({f: item[f] for f in FIELDS})
                table_rows[table] += item['rows']
                values = active.setdefault(symbol, Counter(minimum=day + 86400, maximum=day - 1))
                values.update(rows=item['rows'], normal_rows=item['normal_rows'],
                              distinct=item['distinct_minutes'], bytes=item['row_bytes'])
                if item['min_open'] is not None:
                    values['minimum'] = min(values['minimum'], item['min_open'])
                    values['maximum'] = max(values['maximum'], item['max_open'])
                bucket = days.setdefault((table, period, day), Counter())
                bucket['represented_symbol_days'] += 1
                bucket['rows'] += item['rows']
                bucket['bytes'] += item['row_bytes']
                if complete:
                    bucket['complete_symbol_days'] += 1
                    bucket['complete_rows'] += item['rows']
                    bucket['complete_bytes'] += item['row_bytes']
            elif kind in ('bounds', 'empty') and meta:
                table = item.get('table')
                if table not in TABLES or table in bounded or table in finished:
                    raise ValueError('Duplicate or invalid table bounds')
                bounded.add(table)
            elif kind == 'table_done' and meta:
                table = item.get('table')
                if table not in bounded or table in finished or item.get('rows') != table_rows[table]:
                    raise ValueError('Invalid or duplicate table completion')
                finished.add(table)
            elif kind == 'done' and meta and finished == set(TABLES):
                done = True
            else:
                raise ValueError('Unexpected volume item')
        else:
            raise ValueError('Unexpected or failed volume report')
    if not footer:
        raise ValueError('Volume report has no successful completion')
    finish_day()
    statistics = {}
    for table in TABLES:
        statistics[table] = {}
        for period in ('history', 'live'):
            buckets = [value for (t, p, _), value in days.items() if t == table and p == period]
            complete = sum(b['complete_symbol_days'] for b in buckets)
            common = [b for b in buckets if b['complete_symbol_days'] == 50]
            statistics[table][period] = {
                'complete_symbol_day_samples': complete,
                'mean_rows_per_complete_symbol_day': sum(b['complete_rows'] for b in buckets) / complete if complete else None,
                'mean_MB_per_complete_symbol_day': sum(b['complete_bytes'] for b in buckets) / 1e6 / complete if complete else None,
                'common_50_complete_date_samples': len(common),
                'mean_50_symbol_rows_per_common_date': sum(b['rows'] for b in common) / len(common) if common else None,
                'mean_50_symbol_MB_per_common_date': sum(b['bytes'] for b in common) / 1e6 / len(common) if common else None,
                'partial_symbol_day_samples': sum(b['represented_symbol_days'] - b['complete_symbol_days'] for b in buckets)}
        merged = [value for (t, _), value in all_days.items() if t == table]
        samples = sum(mask.bit_count() for _, mask, _ in merged)
        common = [sizes for _, mask, sizes in merged if mask.bit_count() == 50]
        statistics[table]['all'] = {
            'complete_symbol_day_samples': samples,
            'mean_rows_per_complete_symbol_day': 1440 if samples else None,
            'mean_MB_per_complete_symbol_day': sum(size for _, _, sizes in merged for _, size in sizes) / 1e6 / samples if samples else None,
            'common_50_complete_date_samples': len(common),
            'mean_50_symbol_rows_per_common_date': 72000 if common else None,
            'mean_50_symbol_MB_per_common_date': sum(size for sizes in common for _, size in sizes) / 1e6 / len(common) if common else None,
            'partial_symbol_day_samples': sum(p.bit_count() - c.bit_count() for p, c, _ in merged)}
    return header, totals, statistics, all_days


def summarize(before_path, after_path, monitor_path, measured_elapsed=None):
    """MB means 10**6 logical visible-row bytes; signed net changes stay signed."""
    before, old, before_stats, old_days = _volume(before_path, 'before')
    after, new, after_stats, new_days = _volume(after_path, 'after')
    if before['symbols'] != after['symbols'] or before['cutoff'] != after['cutoff']:
        raise ValueError('Before/after symbols, order or cutoff differ')
    start = end = None
    elapsed = -1
    successful = 0
    diagnostics = Counter()
    for item in _lines(monitor_path):
        event = item.get('event')
        if event == 'observation':
            successful += 1
        if event == 'logs':
            report = item.get('report', {})
            if isinstance(report, dict):
                diagnostics['log_gap_details'] += len(report.get('gaps', []))
                diagnostics['log_gap_details_omitted'] += report.get('gap_details_omitted', 0)
        if event in ('observation_error', 'monitor_error', 'configuration_error'):
            diagnostics[event] += 1
        if event == 'monitor_start':
            if start is not None:
                raise ValueError('Duplicate monitor start')
            start = item
            if item.get('symbols') != before['symbols']:
                raise ValueError('Monitor symbols/order differ')
            if type(item.get('started_at')) not in (int, float) or item['started_at'] < before['cutoff']:
                raise ValueError('Monitor starts before volume cutoff')
        if 'elapsed_seconds' in item:
            value = item['elapsed_seconds']
            if type(value) not in (int, float) or not math.isfinite(value) or value < elapsed:
                raise ValueError('Invalid or decreasing monitor elapsed time')
            elapsed = value
        if event == 'monitor_summary':
            if end is not None or start is None:
                raise ValueError('Invalid monitor completion')
            end = item
    if (start is None or end is None or start.get('mode') != 'monitor'
            or not end.get('completed_24h') or end.get('elapsed_seconds', 0) < 86400
            or successful < 1 or end.get('successful_rounds', 0) < 1):
        raise ValueError('Monitor has no completed 24-hour observation')
    seconds = end.get('elapsed_seconds') if measured_elapsed is None else measured_elapsed
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 86400:
        raise ValueError('Positive measured elapsed seconds required')
    timing_warnings = []
    if end.get('successful_rounds') != successful:
        timing_warnings.append('observation_record_count_differs_from_successful_rounds')
        diagnostics['observation_record_count_difference'] = abs(end.get('successful_rounds', 0) - successful)
    completed_before = before.get('completed_at')
    completed_monitor = end.get('completed_at')
    started_after = after.get('started_at')
    if all(type(v) in (int, float) and math.isfinite(v)
           for v in (completed_before, completed_monitor, started_after)):
        if not (int(completed_before) <= start['started_at'] <= completed_monitor <= started_after):
            timing_warnings.append('wall_clock_order_invalid_or_clock_adjusted')
    else:
        timing_warnings.append('wall_clock_order_unknown')
    for field in ('failed_rounds', 'component_errors', 'configuration_errors',
                  'delayed_rounds', 'missed_scheduled_rounds', 'consecutive_db_failures'):
        value = end.get(field)
        if type(value) is int and value >= 0:
            diagnostics[field] += value
        else:
            timing_warnings.append('missing_or_invalid_' + field)
    output = {}
    combined = Counter()
    periods = {'history': Counter(), 'live': Counter()}

    def render(values):
        return dict(values, MB=values['row_bytes'] / 1e6,
                    MB_per_second=values['row_bytes'] / 1e6 / seconds)

    for table in TABLES:
        output[table] = {}
        table_total = Counter()
        for period in ('history', 'live'):
            delta = Counter({f: new.get((table, period), {}).get(f, 0)
                              - old.get((table, period), {}).get(f, 0) for f in FIELDS})
            combined.update(delta)
            periods[period].update(delta)
            table_total.update(delta)
            output[table][period] = render(delta)
        output[table]['all'] = render(table_total)
    newly_complete = {}
    for table in TABLES:
        samples, size_sum, common_days, common_size = 0, 0, 0, 0
        for key, (_, complete, sizes) in new_days.items():
            if key[0] != table:
                continue
            new_mask = complete & ~old_days.get(key, (0, 0, []))[0]
            samples += new_mask.bit_count()
            selected_size = sum(size for index, size in sizes if new_mask & (1 << index))
            size_sum += selected_size
            if new_mask.bit_count() == 50:
                common_days += 1
                common_size += selected_size
        newly_complete[table] = {
            'complete_symbol_day_samples': samples,
            'mean_rows_per_complete_symbol_day': 1440 if samples else None,
            'mean_MB_per_complete_symbol_day': size_sum / 1e6 / samples if samples else None,
            'common_50_new_complete_date_samples': common_days,
            'mean_50_symbol_MB_per_common_date': common_size / 1e6 / common_days if common_days else None}
    return {'cutoff': before['cutoff'], 'symbols': before['symbols'],
            'elapsed_seconds': seconds,
            'elapsed_source': 'monitor_monotonic' if measured_elapsed is None else 'explicit_measured_elapsed',
            'cutoff_to_monitor_start_seconds': start['started_at'] - before['cutoff'],
            'timing_warnings': timing_warnings, 'observation_diagnostics': dict(diagnostics),
            'measurement': 'net logical pg_column_size visible rows; excludes physical compression/index size; not wire throughput',
            'ranking_validation': 'same 50 symbols and order only; first-Kline ranking evidence is in separate selection output',
            'period_meaning': 'history/live are time before/at-or-after cutoff, not original row source codes',
            'net': output, 'net_by_period': {p: render(v) for p, v in periods.items()},
            'net_total': render(combined), 'before_full_day_statistics': before_stats,
            'after_full_day_statistics': after_stats, 'newly_inserted_complete_days': newly_complete}
