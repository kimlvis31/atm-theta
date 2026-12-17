"""Opt-in bounded read-only recheck; stdout JSONL, no collector or API calls.

ATM_MULTI_RECHECK=confirm requires ATM_MULTI_SYMBOLS (50), ATM_MULTI_START and
ATM_MULTI_UNTIL (exclusive UTC minute epochs, <=6 hours). archived requires
ATM_MULTI_CORELOG pointing to the existing 2026-12-13.log. Default local port 10000.
archived_recent requires an existing logs/live/core/YYYY-MM-DD.log (or
YYYY-MM-DD.N.log with a positive integer rotation number N), explicit
ATM_MULTI_SYMBOLS (1-4), ATM_MULTI_START/UNTIL (past five-minute aligned epochs,
exclusive upper bound, <=7 days). Only matching dm warnings are compared; no
fallback to a broader window. Log reads are capped at 128 MiB/8 MiB per line.
Optional ATM_MULTI_NEXT_CORELOG names the adjacent current log for a split warning.
boundaries uses the same inputs as confirm and emits every comparable mismatch.
metric_ranges uses those inputs for one bounded descriptors-only range read.
metric_latency requires 50 ATM_MULTI_SYMBOLS, minute-aligned ATM_MULTI_START
(within the past four hours), and ATM_METRIC_LATENCY_SECONDS (60-14400).
It reads public.metrics once per 15 seconds, including initial/final samples,
and emits missing rows separately from field NULLs, without creating files.
restart_ranges uses the same inputs/window for six descriptor range fields:
aggtrades, depths and metrics available/dummy ranges, in one bounded SELECT.
compressed_coverage checks every compressed public market chunk against the
50 explicitly named symbols' descriptor ranges; catalog and descriptors only.
chunk_eof checks the catalog and saved minutes after the 04:26 ZIL backfill incident.
metric_order replays synthetic minute boundaries in memory without a DB or client.
warning_parser checks PID isolation in memory; warning_bench compares HEAD and
current warning parsers offline on ATM_MULTI_CORELOG, 21 alternating pairs.
Run only through tests/run_tests.py test_live_multisymbol_recheck.
"""
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
FIELDS = ('open_interest', 'open_interest_value', 'long_short_ratio')
RTOL, ATOL = 1e-9, 1e-8
EXAMPLES = 5


def emit(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=True, allow_nan=False), flush=True)


def finite(value):
    return value is not None and math.isfinite(float(value))


def equal(left, right):
    return finite(left) and finite(right) and math.isclose(float(left), float(right), rel_tol=RTOL, abs_tol=ATOL)


def connect():
    import psycopg2
    config = json.loads((ROOT / 'sys/configs/live/core/dmConfig.config').read_text(encoding='utf-8'))
    port = int(os.environ.get('ATM_COLLECTION_PORT', '10000'))
    if not 1 <= port <= 65535:
        raise ValueError('invalid local port')
    conn = psycopg2.connect(host='127.0.0.1', port=port, dbname=config['pg_dbName'],
                            user=config.get('pg_readUser', config['pg_user']),
                            password=config.get('pg_readPassword', config['pg_password']),
                            connect_timeout=5, options='-c default_transaction_read_only=on '
                            '-c statement_timeout=5000 -c lock_timeout=1000')
    try:
        conn.set_session(readonly=True, autocommit=True)
    except Exception:
        conn.close()
        raise
    return conn


def boundary_comparison(saved, symbols, lower, upper):
    """Differences are aggregate trade minus Kline; adjacent pairs never overlap."""
    for symbol in symbols:
        comparable = {'volume': [], 'ntrades': []}
        mismatches = {'volume': {}, 'ntrades': {}}
        for minute in range(lower, upper, 60):
            kline = saved['klines'].get((symbol, minute))
            agg = saved['aggtrades'].get((symbol, minute))
            kvals = {'volume': None if kline is None else kline[3],
                     'ntrades': None if kline is None else kline[2]}
            if agg is None and finite(kvals['volume']) and kvals['volume'] > 0:
                emit('boundary_positive_without_agg', symbol=symbol, minute=minute,
                     kline_volume=kvals['volume'], kline_ntrades=kvals['ntrades'])
            avals = {'volume': None, 'ntrades': None}
            if agg is not None:
                for metric, parts in (('volume', agg[2:4]), ('ntrades', agg[4:6])):
                    if all(map(finite, parts)):
                        avals[metric] = math.fsum(parts)
            differences = {}
            for metric in comparable:
                if finite(kvals[metric]) and finite(avals[metric]):
                    entry = (minute, float(kvals[metric]), float(avals[metric]))
                    comparable[metric].append(entry)
                    differences[metric] = avals[metric]-kvals[metric]
                    if not equal(kvals[metric], avals[metric]):
                        mismatches[metric][minute] = entry
            if any(minute in entries for entries in mismatches.values()):
                emit('boundary_difference', symbol=symbol, minute=minute,
                     kline_volume=kvals['volume'], agg_volume=avals['volume'],
                     kline_ntrades=kvals['ntrades'], agg_ntrades=avals['ntrades'],
                     agg_minus_kline=differences,
                     volume_mismatch=minute in mismatches['volume'],
                     ntrades_mismatch=minute in mismatches['ntrades'])
        for metric, entries in comparable.items():
            used, pairs = set(), []
            for minute in sorted(mismatches[metric]):
                following = minute+60
                if minute in used or following in used or following not in mismatches[metric]:
                    continue
                left, right = mismatches[metric][minute], mismatches[metric][following]
                if equal(math.fsum((left[1], right[1])), math.fsum((left[2], right[2]))):
                    pairs.append([minute, following])
                    used.update((minute, following))
            ksum = math.fsum(entry[1] for entry in entries)
            asum = math.fsum(entry[2] for entry in entries)
            emit('boundary_symbol_summary', symbol=symbol, metric=metric,
                 comparable_minutes=len(entries), expected_minutes=(upper-lower)//60,
                 mismatch_minutes=len(mismatches[metric]), kline_sum=ksum, agg_sum=asum,
                 agg_minus_kline_sum=asum-ksum,
                 comparable_sum_match=equal(ksum, asum) if entries else None,
                 full_window_comparable=len(entries) == (upper-lower)//60,
                 adjacent_cancelling_pairs=len(pairs), paired_minutes=pairs,
                 pairing='chronological greedy; consecutive mismatching minutes; no reuse within metric',
                 relative_tolerance=RTOL, absolute_tolerance=ATOL)


def confirm(conn, symbols, lower, upper, boundaries=False):
    columns = {'klines': ('ntrades', 'v'), 'depths': (),
               'aggtrades': ('quantity_buy', 'quantity_sell', 'ntrades_buy', 'ntrades_sell'),
               'metrics': FIELDS}
    saved = {}
    for table, values in columns.items():
        with conn.cursor() as cur:
            cur.execute('SELECT symbol, EXTRACT(EPOCH FROM time)::bigint, t_open, t_close'
                        + (', ' + ', '.join(values) if values else '')
                        + f' FROM public.{table} WHERE symbol = ANY(%s) '
                        'AND time >= to_timestamp(%s) AND time < to_timestamp(%s)',
                        (symbols, lower, upper))
            rows = cur.fetchall()
        saved[table] = {(row[0], int(row[1])): row[2:] for row in rows}
        invalid = sum(row[1] % 60 != 0 or row[2] != row[1] or row[3] != row[1]+59 for row in rows)
        emit('table_count', table=table, rows=len(rows), expected=len(symbols)*(upper-lower)//60,
             invalid_time_rows=invalid)
    if boundaries:
        boundary_comparison(saved, symbols, lower, upper)
    counts = defaultdict(Counter)
    examples = defaultdict(lambda: defaultdict(list))
    metric_buckets = defaultdict(Counter)
    metric_nulls = Counter()
    missing_total = Counter()
    for minute in range(lower, upper, 60):
        missing = {table: [symbol for symbol in symbols if (symbol, minute) not in rows]
                   for table, rows in saved.items()}
        for table, absent in missing.items():
            missing_total[table] += len(absent)
        metric_absent_fields = {field: [] for field in FIELDS}
        for symbol in symbols:
            key = symbol, minute
            kline, agg = saved['klines'].get(key), saved['aggtrades'].get(key)
            if agg is None:
                state = ('no_agg_zero' if kline and kline[2] == 0 and kline[3] == 0 else
                         'no_agg_positive' if kline and finite(kline[2]) and finite(kline[3])
                         and kline[2] > 0 and kline[3] > 0 else 'no_agg_unknown')
                counts[symbol][state] += 1
                if len(examples[symbol][state]) < EXAMPLES:
                    examples[symbol][state].append(minute)
            else:
                for name, kval, parts in (('volume', None if kline is None else kline[3], agg[2:4]),
                                          ('n_buy_plus_n_sell', None if kline is None else kline[2], agg[4:6])):
                    state = name + ('_unknown' if not finite(kval) or not all(map(finite, parts))
                                    else '_match' if equal(kval, sum(parts)) else '_mismatch')
                    counts[symbol][state] += 1
                    if not state.endswith('_match') and len(examples[symbol][state]) < EXAMPLES:
                        examples[symbol][state].append(minute)
            metric = saved['metrics'].get(key)
            state = 'missing' if metric is None else 'complete' if all(value is not None for value in metric[2:]) else 'all_null' if all(value is None for value in metric[2:]) else 'partial'
            metric_buckets[minute//300*300][state] += 1
            if metric is not None:
                for field, value in zip(FIELDS, metric[2:]):
                    if value is None:
                        metric_nulls[field] += 1
                        metric_absent_fields[field].append(symbol)
        emit('minute_missing', minute=minute, missing=missing, metric_null_symbols=metric_absent_fields)
    for symbol in symbols:
        emit('agg_kline_comparison', symbol=symbol, counts=dict(counts[symbol]),
             example_minutes=dict(examples[symbol]), max_examples_per_category=EXAMPLES)
    for bucket, states in sorted(metric_buckets.items()):
        start, end = max(lower, bucket), min(upper, bucket+300)
        emit('metric_bucket', bucket=bucket, observed_lower=start, observed_upper_exclusive=end,
             partial_boundary=(start != bucket or end != bucket+300), states=dict(states))
    emit('confirm_summary', missing_symbol_minutes=dict(missing_total), metric_null_fields=dict(metric_nulls),
         first_depth_minute=lower, first_depth_missing_symbols=[s for s in symbols if (s, lower) not in saved['depths']],
         relative_tolerance=RTOL, absolute_tolerance=ATOL,
         limitation='Four separate autocommit reads; no atomic snapshot or proof of permanent loss. '
                    'Metric values are stored per minute; five-minute buckets describe observed coverage only.')


def boundary_benchmark(conn, symbols, lower, upper):
    """One read-only query pass, then replay identical rows for both implementations."""
    import contextlib
    import io
    import statistics
    import subprocess

    revision = '28b93b45e781d9cfdde5743ad3f3f2fe64536a75'
    source = subprocess.run(
        ['git', 'show', revision+':tests/live/test_live_multisymbol_recheck.py'],
        cwd=ROOT, check=True, capture_output=True, encoding='utf-8').stdout
    names = ('boundary_comparison', 'confirm')
    definitions = [node for node in ast.parse(source).body
                   if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(definitions) != len(names):
        raise ValueError('baseline functions missing')
    baseline = dict(globals())
    exec(compile(ast.Module(body=definitions, type_ignores=[]), '<boundary baseline>', 'exec'), baseline)
    records = []

    class RecordingCursor:
        def __enter__(self):
            self.cursor = conn.cursor()
            return self

        def __exit__(self, *args):
            self.cursor.close()

        def execute(self, query, params):
            self.query, self.params = query, params
            self.cursor.execute(query, params)

        def fetchall(self):
            rows = self.cursor.fetchall()
            records.append((self.query, self.params, rows))
            return rows

    class RecordingConnection:
        def cursor(self):
            return RecordingCursor()

    class ReplayCursor:
        def __init__(self, record):
            self.record = record

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, query, params):
            if (query, params) != self.record[:2]:
                raise ValueError('replay query differs from recorded query')

        def fetchall(self):
            return self.record[2]

    class ReplayConnection:
        def __init__(self):
            self.index = 0

        def cursor(self):
            record = records[self.index]
            self.index += 1
            return ReplayCursor(record)

    # Preserve the normal output from the single database pass.
    confirm(RecordingConnection(), symbols, lower, upper, boundaries=True)
    tables = ('klines', 'depths', 'aggtrades', 'metrics')
    if len(records) != len(tables):
        raise ValueError('unexpected recorded query count')
    saved = {table: {(row[0], int(row[1])): row[2:] for row in record[2]}
             for table, record in zip(tables, records)}

    def run(path, version):
        output = io.StringIO()
        comparison = baseline['boundary_comparison'] if version == 'baseline' else boundary_comparison
        confirmation = baseline['confirm'] if version == 'baseline' else confirm
        start = time.perf_counter()
        with contextlib.redirect_stdout(output):
            if path == 'boundary_comparison':
                comparison(saved, symbols, lower, upper)
            else:
                replay = ReplayConnection()
                confirmation(replay, symbols, lower, upper, boundaries=True)
                if replay.index != len(records):
                    raise ValueError('replay query count differs')
        elapsed = time.perf_counter() - start
        lines = output.getvalue().splitlines()
        existing = [line for line in lines if json.loads(line)['event'] != 'boundary_positive_without_agg']
        return elapsed, existing

    for path in names:
        samples = {'baseline': [], 'modified': []}
        for pair in range(21):
            outputs = {}
            order = ('baseline', 'modified') if pair % 2 == 0 else ('modified', 'baseline')
            for version in order:
                elapsed, outputs[version] = run(path, version)
                samples[version].append(elapsed)
            if outputs['baseline'] != outputs['modified']:
                raise ValueError('existing boundary output differs: '+path)
        emit('boundary_benchmark', path=path, baseline_revision=revision, pairs=21,
             existing_output_equal=True, input='one read-only query pass; identical rows replayed',
             seconds={version: dict(mean=statistics.mean(values), median=statistics.median(values))
                      for version, values in samples.items()})


def metric_ranges(conn, symbols, lower, upper):
    """Observe descriptor markings only; no data-table or API reads."""
    with conn.cursor() as cur:
        cur.execute('SELECT d.symbol, r.field, jsonb_typeof(r.ranges), '
                    "CASE WHEN jsonb_typeof(r.ranges) = 'array' "
                    'THEN jsonb_array_length(r.ranges) END, '
                    "CASE WHEN jsonb_typeof(r.ranges) = 'array' THEN "
                    'CASE WHEN jsonb_array_length(r.ranges) <= 4096 THEN r.ranges END END '
                    'FROM public.descriptors AS d CROSS JOIN LATERAL (VALUES '
                    "('metrics_availableranges', d.metrics_availableranges), "
                    "('metrics_dummyranges', d.metrics_dummyranges)) AS r(field, ranges) "
                    'WHERE d.symbol = ANY(%s)', (symbols,))
        rows = cur.fetchall()
    descriptor_ranges(rows, symbols, ('metrics_availableranges', 'metrics_dummyranges'),
                      lower, upper, 'metric')


def metric_latency(conn, symbols, lower, duration):
    """One read-only aggregate per sample; fixed start through each closed minute."""
    started = time.monotonic()
    deadline = started+duration
    next_sample, sequence = started, 0
    expected_symbols = set(symbols)
    while True:
        wait = min(next_sample, deadline)-time.monotonic()
        if wait > 0:
            time.sleep(wait)
        final = time.monotonic() >= deadline
        observed_at = time.time()
        upper = int(observed_at)//60*60
        query_started = time.monotonic()
        try:
            with conn.cursor() as cur:
                cur.execute('SELECT EXTRACT(EPOCH FROM time)::bigint, count(*), array_agg(symbol), '
                            'array_agg(symbol) FILTER (WHERE open_interest IS NULL), '
                            'array_agg(symbol) FILTER (WHERE open_interest_value IS NULL), '
                            'array_agg(symbol) FILTER (WHERE long_short_ratio IS NULL) '
                            'FROM public.metrics WHERE symbol = ANY(%s) '
                            'AND time >= to_timestamp(%s) AND time < to_timestamp(%s) '
                            'GROUP BY time ORDER BY time', (symbols, lower, upper))
                rows = cur.fetchall()
        except Exception as error:
            emit('metric_latency_error', sequence=sequence, epoch=observed_at,
                 elapsed_seconds=round(time.monotonic()-started, 3),
                 error_type=type(error).__name__, reason='read failed; stopped; sensitive text omitted')
            raise
        query_ms = round((time.monotonic()-query_started)*1000, 3)
        saved = {int(row[0]): row[1:] for row in rows}
        missing_count, null_counts, minutes = 0, Counter(), []
        for minute in range(lower, upper, 60):
            row = saved.get(minute)
            present = set(row[1]) if row is not None else set()
            missing = sorted(expected_symbols-present)
            nulls = {field: sorted(row[index+2] or []) if row is not None else []
                     for index, field in enumerate(FIELDS)}
            missing_count += len(missing)
            null_counts.update({field: len(values) for field, values in nulls.items()})
            if missing or any(nulls.values()):
                minutes.append(dict(minute=minute, missing_rows=missing, null_symbols=nulls))
        emit('metric_latency', sequence=sequence,
             phase='final' if final else 'initial' if sequence == 0 else 'sample',
             epoch=observed_at, elapsed_seconds=round(time.monotonic()-started, 3),
             lower=lower, upper_exclusive=upper, symbols=len(symbols),
             returned_rows=sum(row[1] for row in rows), expected_rows=len(symbols)*(upper-lower)//60,
             missing_rows=missing_count, null_fields={field: null_counts[field] for field in FIELDS},
             query_ms=query_ms, minutes=minutes)
        if final:
            return
        sequence += 1
        # Skip missed sample slots instead of issuing a catch-up burst.
        next_sample = started+(int((time.monotonic()-started)//15)+1)*15


def restart_ranges(conn, symbols, lower, upper):
    """One bounded read of a fixed allowlist; current markings, not a before/after diff."""
    fields = ('aggtrades_availableranges', 'aggtrades_dummyranges',
              'depths_availableranges', 'depths_dummyranges',
              'metrics_availableranges', 'metrics_dummyranges')
    with conn.cursor() as cur:
        cur.execute('SELECT d.symbol, r.field, jsonb_typeof(r.ranges), '
                    "CASE WHEN jsonb_typeof(r.ranges) = 'array' "
                    'THEN jsonb_array_length(r.ranges) END, '
                    "CASE WHEN jsonb_typeof(r.ranges) = 'array' THEN "
                    'CASE WHEN jsonb_array_length(r.ranges) <= 4096 THEN r.ranges END END '
                    'FROM public.descriptors AS d CROSS JOIN LATERAL (VALUES '
                    "('aggtrades_availableranges', d.aggtrades_availableranges), "
                    "('aggtrades_dummyranges', d.aggtrades_dummyranges), "
                    "('depths_availableranges', d.depths_availableranges), "
                    "('depths_dummyranges', d.depths_dummyranges), "
                    "('metrics_availableranges', d.metrics_availableranges), "
                    "('metrics_dummyranges', d.metrics_dummyranges)) AS r(field, ranges) "
                    'WHERE d.symbol = ANY(%s) LIMIT 301', (symbols,))
        rows = cur.fetchall()
    if len(rows) > 300 or any(symbol not in symbols or field not in fields
                              for symbol, field, *_ in rows):
        raise ValueError('unexpected restart descriptor rows')
    descriptor_ranges(rows, symbols, fields, lower, upper, 'restart')


def descriptor_ranges(rows, symbols, fields, lower, upper, prefix):
    """Shared original 4096-range validation and inclusive-window intersections."""
    observed = {}
    for symbol, field, kind, count, ranges in rows:
        key = symbol, field
        if key in observed:
            raise ValueError('duplicate descriptor field')
        observed[key] = kind, count, ranges
    states = Counter()
    for symbol in symbols:
        for field in fields:
            item = observed.get((symbol, field))
            count, intersections = None, None
            if item is None:
                state = 'absent'
            else:
                kind, count, ranges = item
                if kind is None or kind == 'null':
                    state = 'null'
                elif kind != 'array':
                    state = 'malformed'
                elif count > 4096:
                    state = 'skipped_limit'
                elif not isinstance(ranges, list) or len(ranges) != count or any(
                        not isinstance(pair, list) or len(pair) != 2
                        or any(type(value) is not int for value in pair)
                        or pair[0] > pair[1] for pair in ranges):
                    state = 'malformed'
                else:
                    state = 'valid'
                    intersections = []
                    for start, end in ranges:
                        start, end = max(lower, start), min(upper-1, end)
                        if start <= end:
                            intersections.append(dict(
                                lower=start, upper_inclusive=end,
                                lower_utc=datetime.fromtimestamp(start, timezone.utc).isoformat(),
                                upper_inclusive_utc=datetime.fromtimestamp(end, timezone.utc).isoformat()))
            states[state] += 1
            emit(prefix+'_range_field', symbol=symbol, field=field, state=state,
                 interval_count=count,
                 intersecting_interval_count=None if intersections is None else len(intersections),
                 intersecting_intervals=intersections)
    emit(prefix+'_ranges_summary', states=dict(states), descriptor_queries=1,
         lower=lower, upper_exclusive=upper,
         lower_utc=datetime.fromtimestamp(lower, timezone.utc).isoformat(),
         upper_exclusive_utc=datetime.fromtimestamp(upper, timezone.utc).isoformat(),
         max_intervals_per_field=4096,
         limitation='Descriptor markings only; inclusive intervals clipped to [lower, upper-1]. '
                    'No data-table or API reads; cannot establish recovery dispatch or completion. '
                    'Absent, null, malformed and skipped fields are unknown, not zero.')


def warnings(path, recent=False, next_path=None):
    if not recent and path.name != '2026-12-13.log':
        raise ValueError('expected existing 2026-12-13.log')
    pending = {}
    boundary = {}
    with path.open(encoding='utf-8', errors='replace') as stream:
        consumed = 0
        lines = iter(lambda: stream.readline(8*1024*1024+1), '') if recent else stream
        for line in lines:
            if recent:
                line_bytes = len(line.encode('utf-8'))
                consumed += line_bytes
                if line_bytes > 8*1024*1024 or consumed > 128*1024*1024:
                    raise ValueError('core log read limit exceeded; comparison incomplete')
            if not line.strip():
                continue
            record = json.loads(line)
            message = record.get('message')
            if not isinstance(message, str):
                continue
            # Missing PID is a separate legacy stream; never borrow another PID's fields.
            pid = record.get('pid')
            current = pending.get(pid)
            for message_line in message.splitlines():
                if 'Unexpected Metric Detected' in message_line:
                    current = {}
                    pending[pid] = current
                elif current is not None:
                    match = re.search(r'\*\s*(Symbol|Cause|Timestamp|Metric):\s*(.*)', message_line)
                    if not match:
                        continue
                    name, value = match.groups()
                    current[name] = value.strip()
                    if name == 'Metric':
                        yield current
                        pending.pop(pid, None)
                        current = None
            if next_path is not None:
                boundary[pid] = record
    if next_path is not None:
        if not recent or len(pending) != 1:
            raise ValueError('one pending boundary warning required')
        pid, current = next(iter(pending.items()))
        if not isinstance(pid, int) or list(current) != ['Symbol'] or pid not in boundary:
            raise ValueError('invalid boundary warning')
        previous = boundary[pid]
        if not all(previous.get(key) for key in ('timestamp', 'process', 'module')):
            raise ValueError('boundary metadata missing')
        if not re.fullmatch(r'\s*\*\s*Symbol:\s*' + re.escape(current['Symbol']) + r'\s*',
                            previous.get('message', '')):
            raise ValueError('boundary symbol is not the final record')
        last_time = datetime.fromisoformat(previous['timestamp'])
        if last_time.date().isoformat() != path.name.split('.', 1)[0]:
            raise ValueError('boundary file date mismatch')
        with next_path.open(encoding='utf-8', errors='strict') as stream:
            remaining = 65536
            for field in ('Cause', 'Timestamp', 'Metric'):
                line = stream.readline(remaining+1)
                remaining -= len(line.encode('utf-8'))
                if not line or remaining < 0:
                    raise ValueError('boundary prefix limit exceeded')
                record = json.loads(line)
                if any(record.get(key) != previous.get(key) for key in ('pid', 'process', 'module')):
                    raise ValueError('boundary identity mismatch')
                stamp = datetime.fromisoformat(record['timestamp'])
                if not 0 <= (stamp-last_time).total_seconds() <= 5:
                    raise ValueError('boundary time mismatch')
                last_time = stamp
                match = re.fullmatch(r'\s*\*\s*'+field+r':\s*(.*?)\s*', record['message'])
                if not match:
                    raise ValueError('boundary field mismatch')
                current[field] = match.group(1)
        if current['Cause'] != 'dm' or not current['Timestamp'].isdigit() or int(current['Timestamp']) % 300:
            raise ValueError('invalid boundary metric key')
        current['_boundary'] = True
        yield current


def warning_bench(path):
    """Offline only: execute just HEAD's warnings definition, never its module."""
    import io
    import statistics
    import subprocess

    source = subprocess.run(
        ['git', 'show', 'HEAD:tests/live/test_live_multisymbol_recheck.py'],
        cwd=ROOT, check=True, capture_output=True, encoding='utf-8').stdout
    original = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'warnings')
    namespace = {'json': json, 're': re}
    exec(compile(ast.Module(body=[original], type_ignores=[]), '<HEAD warnings>', 'exec'), namespace)
    baseline = namespace['warnings']
    initial_stat = path.stat()
    if initial_stat.st_size > 128*1024*1024:
        raise ValueError('core log read limit exceeded')
    text = path.read_text(encoding='utf-8', errors='replace')

    class MemoryLog:
        name = path.name

        def open(self, **kwargs):
            return io.StringIO(text)

    def keys(parser):
        selected = []
        for item in parser(path, recent=True):
            if item.get('Cause') != 'dm':
                continue
            try:
                ts = int(item['Timestamp'])
                values = ast.literal_eval(item['Metric'])
                if not isinstance(values, (tuple, list)) or len(values) != 3 or any(
                        value is not None and (isinstance(value, bool) or
                        not isinstance(value, (int, float)) or not finite(value)) for value in values):
                    continue
                if ts % 300 == 0:
                    selected.append((item['Symbol'], ts, tuple(values)))
            except (ValueError, SyntaxError, KeyError):
                continue
        return selected

    samples = {stage: {name: [] for name in ('HEAD', 'current')}
               for stage in ('parser', 'read_to_five_minute_keys')}
    results = {}
    for repeat in range(21):
        parsers = [('HEAD', baseline), ('current', warnings)]
        if repeat % 2:
            parsers.reverse()
        for stage in samples:
            for name, parser in parsers:
                started = time.perf_counter()
                result = (list(parser(MemoryLog(), recent=True)) if stage == 'parser'
                          else keys(parser))
                samples[stage][name].append((time.perf_counter()-started)*1000)
                results[stage, name] = result
    final_stat = path.stat()
    if (initial_stat.st_size, initial_stat.st_mtime_ns) != (final_stat.st_size, final_stat.st_mtime_ns):
        raise ValueError('core log changed during benchmark; comparison incomplete')
    old, new = results['parser', 'HEAD'], results['parser', 'current']
    # Compare multisets by all non-symbol fields, so interleaved warning order
    # and duplicate warnings cannot inflate the symbol-correction count.
    def grouped(items):
        groups = defaultdict(Counter)
        for item in items:
            groups[tuple(item.get(field) for field in ('Cause', 'Timestamp', 'Metric'))][item.get('Symbol')] += 1
        return groups

    old_groups, new_groups = grouped(old), grouped(new)
    corrected = sum(min(sum((old_groups[key]-new_groups[key]).values()),
                        sum((new_groups[key]-old_groups[key]).values()))
                    for key in old_groups.keys() & new_groups.keys())
    for stage, versions in samples.items():
        emit('warning_benchmark', stage=stage, repeats=21, core_log=path.name,
             timings_ms={name: dict(mean=statistics.mean(values), median=statistics.median(values))
                         for name, values in versions.items()},
             result_counts={name: len(results[stage, name]) for name in versions},
             corrected_symbol_attributions=corrected, database_queries=0,
             order='alternating HEAD/current pairs; parser uses preloaded StringIO; full includes file read')


def archived(conn, path, symbols=None, lower=None, upper=None, recent=False, next_path=None):
    if not recent:
        symbols = ('KSMUSDT', 'EGLDUSDT', 'BNBUSDT', 'NEARUSDT')
        lower = int(datetime(2021, 12, 4, tzinfo=timezone.utc).timestamp())
        upper = int(datetime(2022, 1, 7, tzinfo=timezone.utc).timestamp())
    selected, skipped, malformed = [], 0, 0
    boundary_key = None
    for item in warnings(path, recent=recent, next_path=next_path):
        if item.get('Symbol') not in symbols or item.get('Cause') != 'dm':
            skipped += 1
            continue
        try:
            ts = int(item['Timestamp'])
            values = ast.literal_eval(item['Metric'])
            if not isinstance(values, (tuple, list)) or len(values) != 3:
                raise ValueError()
            if any(value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not finite(value)) for value in values):
                raise ValueError()
        except (ValueError, SyntaxError, KeyError):
            if item.get('_boundary'):
                raise ValueError('invalid boundary metric')
            malformed += 1
            continue
        if item.get('_boundary'):
            if not lower <= ts < upper or ts % 300:
                raise ValueError('boundary key outside requested window')
            boundary_key = item['Symbol'], ts
        if lower <= ts < upper and ts % 300 == 0:
            selected.append((item['Symbol'], ts, values))
            if recent and len(selected) > 20000:
                raise ValueError('warning limit exceeded; no DB query executed')
        else:
            skipped += 1
    if next_path is not None and (boundary_key is None or
            sum((symbol, ts) == boundary_key for symbol, ts, _ in selected) != 1):
        raise ValueError('boundary key missing or duplicated')
    if len(selected) > 20000:
        raise ValueError('warning limit exceeded; no DB query executed')
    if not selected:
        emit('archived_summary', matched_warnings=0, skipped=skipped, malformed=malformed,
             reason='No target JSONL warning parsed; comparison unavailable')
        raise ValueError('at least one target warning is required')
    descriptors = {}
    with conn.cursor() as cur:
        cur.execute('SELECT symbol, metrics_availableranges, metrics_dummyranges '
                    'FROM public.descriptors WHERE symbol = ANY(%s)', (list(symbols),))
        descriptors = {row[0]: row[1:] for row in cur.fetchall()}
    def membership(symbol, index, ts):
        if symbol not in descriptors:
            return 'descriptor_missing'
        ranges = descriptors[symbol][index]
        if ranges is None:
            return 'null'
        if not isinstance(ranges, list) or len(ranges) > 4096 or any(
                not isinstance(r, list) or len(r) != 2 or any(type(v) is not int for v in r) or r[0] > r[1] for r in ranges):
            return 'invalid_or_limit'
        return 'included' if any(a <= ts <= b for a, b in ranges) else 'excluded'
    rows = {}
    query_count = fetched_rows = 0
    wanted = {(symbol, ts) for symbol, ts, _ in selected}
    # At most 20 indexed symbol/time-range reads; each window is <=7 days.
    for symbol in symbols:
        for start in range(lower, upper, 7*86400):
            end = min(upper, start+7*86400)
            with conn.cursor() as cur:
                cur.execute('SELECT EXTRACT(EPOCH FROM time)::bigint, '
                            'open_interest, open_interest_value, long_short_ratio '
                            'FROM public.metrics WHERE symbol=%s '
                            'AND time >= to_timestamp(%s) AND time < to_timestamp(%s) '
                            'AND mod(EXTRACT(EPOCH FROM time)::bigint,300)=0'
                            + (' LIMIT 2017' if recent else ''),
                            (symbol, start, end))
                chunk = cur.fetchall()
            query_count += 1
            fetched_rows += len(chunk)
            if recent and len(chunk) > (end-start)//300:
                raise ValueError('unexpected metric row cardinality; comparison incomplete')
            for ts, *values in chunk:
                if (symbol, int(ts)) in wanted:
                    rows[symbol, int(ts)] = values
    states = Counter()
    for symbol, ts, values in selected:
        row = rows.get((symbol, ts))
        fields = {field: ('row_missing' if row is None else 'both_null' if logged is None and stored is None
                         else 'field_missing' if logged is None or stored is None
                         else 'match' if equal(logged, stored) else 'different')
                  for field, logged, stored in zip(FIELDS, values, row or (None, None, None))}
        state = ('row_missing' if row is None else 'some_fields_missing' if 'field_missing' in fields.values()
                 else 'different' if 'different' in fields.values() else 'both_null' if all(
                     state == 'both_null' for state in fields.values()) else 'partial_both_null' if 'both_null' in fields.values()
                 else 'complete_match')
        states[state] += 1
        detail = {}
        if recent:
            presence = {field: ('row_missing' if row is None else
                               'both_null' if logged is None and stored is None else
                               'warning_null_db_present' if logged is None else
                               'warning_present_db_null' if stored is None else 'both_present')
                        for field, logged, stored in zip(FIELDS, values, row or (None, None, None))}
            detail = {'mode': 'archived_recent', 'field_presence': presence,
                      'open_interest_pair_match': (None if row is None else
                          all(equal(values[index], row[index]) for index in (0, 1)))}
        emit('archived_comparison', symbol=symbol, timestamp=ts, state=state, fields=fields,
             warning_values=values, stored_values=row, available=membership(symbol, 0, ts),
             dummy=membership(symbol, 1, ts), **detail)
    emit('archived_summary', matched_warnings=len(selected), matched_db_rows=len(rows),
         bounded_queries=query_count, fetched_five_minute_rows=fetched_rows, skipped=skipped,
         malformed=malformed, states=dict(states), lower=lower, upper_exclusive=upper,
         relative_tolerance=RTOL, absolute_tolerance=ATOL)


def chunk_eof(conn):
    """Read only the two logged chunks and previously observed interior gaps."""
    started = time.time()
    with conn.cursor() as cur:
        cur.execute("SELECT oid, pg_filenode_relation(0, 13307685)::text "
                    "FROM pg_database WHERE datname=current_database()")
        database, relation = cur.fetchone()
        emit('eof_catalog', epoch=started, database_oid=database, current_mapping=relation,
             limitation='Current relfilenode mapping does not prove incident-time identity.')
        cur.execute("SELECT chunk_name, hypertable_name, EXTRACT(EPOCH FROM range_start)::bigint, "
                    "EXTRACT(EPOCH FROM range_end)::bigint, is_compressed "
                    "FROM timescaledb_information.chunks WHERE chunk_schema='_timescaledb_internal' "
                    "AND chunk_name IN ('_hyper_1_130_chunk','_hyper_1_131_chunk') ORDER BY chunk_name")
        chunks = cur.fetchall()
        emit('eof_chunks', epoch=time.time(), chunks=chunks)
        if len(chunks) != 2 or any(table != 'klines' for _, table, *_ in chunks):
            raise ValueError('check logged chunk mapping before row verification')
        windows = [(name, lower, upper) for name, _, lower, upper, _ in chunks]
        windows.extend([('five_day_gap', 1606694400, 1607126400), ('one_day_gap', 1759622400, 1759708800)])
        for label, lower, upper in windows:
            if not (0 < lower < upper <= int(started) and upper-lower <= 31*86400 and lower % 60 == upper % 60 == 0):
                raise ValueError('unexpected chunk bounds')
            for symbol in ('ZILUSDT', 'BTCUSDT'):
                before = time.time()
                cur.execute('SELECT count(*), count(DISTINCT time), count(*) FILTER (WHERE '
                            't_open IS DISTINCT FROM EXTRACT(EPOCH FROM time) OR mod(t_open,60) <> 0 '
                            'OR t_close IS DISTINCT FROM t_open+59) FROM public.klines '
                            'WHERE symbol=%s AND time >= to_timestamp(%s) AND time < to_timestamp(%s)',
                            (symbol, lower, upper))
                rows, minutes, invalid = cur.fetchone()
                emit('eof_coverage', epoch=time.time(), label=label, symbol=symbol, lower=lower,
                     upper_exclusive=upper, expected=(upper-lower)//60, rows=rows, distinct_times=minutes,
                     invalid_time_rows=invalid, elapsed_ms=round((time.time()-before)*1000, 2))


def compressed_coverage(conn, symbols):
    """Re-evaluate the market chunk gate for target symbols from metadata only."""
    started = time.time()
    tables = ('klines', 'depths', 'aggtrades', 'metrics')
    fields = {
        'klines': ('kline_firstopents', 'klines_availableranges', 'klines_dummyranges'),
        'depths': ('depth_firstopents', 'depths_availableranges', 'depths_dummyranges'),
        'aggtrades': ('aggtrade_firstopents', 'aggtrades_availableranges', 'aggtrades_dummyranges'),
        'metrics': ('metric_firstopents', 'metrics_availableranges', 'metrics_dummyranges'),
    }
    before = time.time()
    with conn.cursor() as cur:
        cur.execute("""SELECT hypertable_name, chunk_name,
                             EXTRACT(EPOCH FROM range_start)::bigint,
                             EXTRACT(EPOCH FROM range_end)::bigint
                      FROM timescaledb_information.chunks
                      WHERE hypertable_schema='public' AND hypertable_name=ANY(%s)
                        AND is_compressed
                      ORDER BY hypertable_name, range_start, chunk_name""", (list(tables),))
        chunks = cur.fetchall()
    chunk_query_ms = round((time.time()-before)*1000, 2)

    values = []
    for table in tables:
        first, available, dummy = fields[table]
        values.append("('"+table+"', d."+first+", d."+available+", d."+dummy+")")
    before = time.time()
    with conn.cursor() as cur:
        cur.execute("SELECT d.symbol, r.table_name, r.first_ts, "
                    "jsonb_typeof(r.available), "
                    "CASE WHEN jsonb_typeof(r.available)='array' THEN jsonb_array_length(r.available) END, "
                    "CASE WHEN jsonb_typeof(r.available)='array' AND jsonb_array_length(r.available)<=4096 "
                    "THEN r.available END, jsonb_typeof(r.dummy), "
                    "CASE WHEN jsonb_typeof(r.dummy)='array' THEN jsonb_array_length(r.dummy) END, "
                    "CASE WHEN jsonb_typeof(r.dummy)='array' AND jsonb_array_length(r.dummy)<=4096 "
                    "THEN r.dummy END "
                    "FROM public.descriptors d CROSS JOIN LATERAL (VALUES " + ','.join(values) +
                    ") AS r(table_name, first_ts, available, dummy) "
                    "WHERE d.symbol=ANY(%s)", (list(symbols),))
        descriptor_rows = cur.fetchall()
    descriptor_query_ms = round((time.time()-before)*1000, 2)
    descriptors = {}
    for row in descriptor_rows:
        symbol, table, first_ts, av_kind, av_count, av_ranges, du_kind, du_count, du_ranges = row
        key = symbol, table
        if key in descriptors:
            raise ValueError('duplicate target descriptor table')
        descriptors[key] = (first_ts, (av_kind, av_count, av_ranges),
                            (du_kind, du_count, du_ranges))

    def decode(item):
        kind, count, ranges = item
        if kind in (None, 'null'):
            return []
        if kind != 'array':
            return None, 'malformed_ranges'
        if count is None or count > 4096:
            return None, 'range_limit'
        if not isinstance(ranges, list) or len(ranges) != count or any(
                not isinstance(pair, list) or len(pair) != 2
                or any(type(value) is not int for value in pair) or pair[0] > pair[1]
                for pair in ranges):
            return None, 'malformed_ranges'
        return ranges

    def check(symbol, table, lower, upper):
        item = descriptors.get((symbol, table))
        if item is None:
            return 'indeterminate', 'descriptor_missing'
        first_ts, av_item, du_item = item
        available, error = decode(av_item), None
        if isinstance(available, tuple):
            available, error = available
        dummy, dummy_error = decode(du_item), None
        if isinstance(dummy, tuple):
            dummy, dummy_error = dummy
        if error or dummy_error:
            return 'indeterminate', error or dummy_error
        if first_ts is not None and type(first_ts) is not int:
            return 'indeterminate', 'invalid_first_open'
        observed = available + dummy
        if not observed:
            return 'unobserved', 'empty_ranges'
        first_observed = min(pair[0] for pair in observed)
        last_observed = max(pair[1] for pair in observed)
        if last_observed < lower:
            return 'unobserved', 'ranges_before_chunk'
        if first_ts is None:
            return ('active', 'missing_first_open_before_chunk_end') if first_observed < upper else ('unobserved', 'ranges_after_chunk')
        if upper <= first_ts:
            return 'unobserved', 'chunk_before_first_open'
        required_start = max(lower, first_ts)
        for start, end in dummy:
            if start < upper and required_start <= end:
                return 'applicable', 'dummy_overlap'
        covered_until = required_start
        for start, end in sorted(available, key=lambda pair: pair[0]):
            if end < covered_until:
                continue
            if covered_until < start:
                return 'applicable', 'available_gap'
            covered_until = max(covered_until, end+1)
            if upper <= covered_until:
                break
        if covered_until < upper:
            return 'applicable', 'available_gap'
        return 'applicable', 'covered'

    table_counts = Counter(row[0] for row in chunks)
    emit('compressed_coverage_catalog', compressed_chunks=dict(table_counts), total_chunks=len(chunks),
         chunk_query_ms=chunk_query_ms, descriptor_query_ms=descriptor_query_ms,
         descriptor_rows=len(descriptor_rows), symbols=len(symbols),
         max_ranges_per_field=4096, max_symbols=50, max_chunks_output=100000,
         limitation='Metadata only; target-symbol verdicts omit other descriptors read by the global gate.')
    if len(chunks) > 100000:
        emit('compressed_coverage_incomplete', reason='compressed chunk output limit exceeded',
             observed_chunks=len(chunks), limit=100000, elapsed_ms=round((time.time()-started)*1000, 2))
        raise ValueError('compressed chunk limit exceeded; coverage incomplete')

    overall = Counter()
    by_table = defaultdict(Counter)
    for table, name, lower, upper in chunks:
        if lower is None or upper is None or lower >= upper:
            emit('compressed_chunk', table=table, chunk=name, lower=lower, upper_exclusive=upper,
                 state='indeterminate', reason='invalid_chunk_bounds')
            overall['indeterminate'] += len(symbols)
            by_table[table]['indeterminate'] += len(symbols)
            continue
        states, causes, examples, classifications = Counter(), Counter(), defaultdict(list), {}
        for symbol in symbols:
            state, cause = check(symbol, table, lower, upper)
            states[state] += 1
            causes[cause] += 1
            classifications[symbol] = dict(state=state, cause=cause)
            if len(examples[cause]) < EXAMPLES:
                examples[cause].append(symbol)
        overall.update(states)
        by_table[table].update(states)
        gate = ('blocked' if causes['dummy_overlap'] or causes['available_gap'] or
                causes['missing_first_open_before_chunk_end'] else
                'indeterminate_for_targets' if states['indeterminate'] else
                'passes_for_targets' if states['applicable'] else 'not_applicable_for_targets')
        emit('compressed_chunk', table=table, chunk=name, lower=lower, upper_exclusive=upper,
             lower_utc=datetime.fromtimestamp(lower, timezone.utc).isoformat(),
             upper_exclusive_utc=datetime.fromtimestamp(upper, timezone.utc).isoformat(),
             symbol_states=dict(states), causes=dict(causes), examples=dict(examples),
             symbol_classifications=classifications,
             target_gate=gate, global_gate='indeterminate_out_of_target_descriptors_not_read')
    emit('compressed_coverage_summary', symbol_states=dict(overall), table_states={key: dict(value) for key, value in by_table.items()},
         elapsed_ms=round((time.time()-started)*1000, 2), chunk_query_ms=chunk_query_ms,
         descriptor_query_ms=descriptor_query_ms, metadata_queries=2,
         descriptor_range_limit=4096, examples_per_cause=EXAMPLES,
         limitation='No market data rows read. A target pass cannot prove the global function passes '
                    'because it iterates descriptors outside the supplied 50-symbol set.')



class LiveMultisymbolRecheck(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_MULTI_RECHECK') in ('warning_parser', 'warning_bench'),
                         'explicit warning_parser or warning_bench required')
    def test_warning_pid_isolation(self):
        import io

        class MemoryLog:
            name = '2026-12-13.log'

            def __init__(self, records):
                self.text = '\n'.join(json.dumps(record) for record in records)

            def open(self, **kwargs):
                return io.StringIO(self.text)

        def row(message, pid=None):
            return dict(message=message, **({} if pid is None else {'pid': pid}))

        header = 'Unexpected Metric Detected'
        records = [row(header, 7992), row('* Symbol: IOTAUSDT', 7992),
                   row('* Cause: dm', 7992), row('* Symbol: NEARUSDT', 13832),
                   row(header, 9000), row('* Symbol: BTCUSDT', 9000),
                   row('* Timestamp: 1640914800', 7992),
                   row('* Metric: [1, 2, None]', 7992),
                   row('* Cause: dm', 9000), row('* Timestamp: 1640915100', 9000),
                   row('* Metric: [3, 4, None]', 9000)]
        expected = [dict(Symbol='IOTAUSDT', Cause='dm', Timestamp='1640914800', Metric='[1, 2, None]'),
                    dict(Symbol='BTCUSDT', Cause='dm', Timestamp='1640915100', Metric='[3, 4, None]')]
        self.assertEqual(list(warnings(MemoryLog(records))), expected)
        legacy = [row(header), row('* Symbol: IOTAUSDT'), row('* Symbol: NEARUSDT', 13832),
                  row('* Cause: dm'), row('* Timestamp: 1640914800'), row('* Metric: [1, 2, None]')]
        self.assertEqual(list(warnings(MemoryLog(legacy))), expected[:1])
        # Older writers can also emit the whole warning in one JSON message.
        self.assertEqual(list(warnings(MemoryLog([row(header+'\n'+ '\n'.join(
            '* '+key+': '+value for key, value in expected[0].items()))]))), expected[:1])

    @unittest.skipUnless(os.environ.get('ATM_MULTI_RECHECK') == 'warning_bench',
                         'explicit warning_bench required')
    def test_warning_benchmark(self):
        path = Path(os.environ['ATM_MULTI_CORELOG']).resolve()
        if (path.parent != (ROOT / 'logs/live/core').resolve() or not path.is_file() or
                not re.fullmatch(r'\d{4}-\d{2}-\d{2}(?:\.[1-9]\d*)?\.log', path.name)):
            raise ValueError('existing core log required')
        warning_bench(path)

    @unittest.skipUnless(os.environ.get('ATM_MULTI_RECHECK') == 'metric_order', 'explicit metric_order required')
    def test_metric_order(self):
        """Compare an in-minute retry with one delivered in the next minute."""
        from edge_inputs import S, exchange, close_exchange
        bucket = 1797192300
        for late in (False, True):
            api = exchange()
            self.addCleanup(close_exchange, api)
            state = api._BinanceAPIManager__binance_TWM_StreamingData[S]['metrics']
            process = api._BinanceAPIManager__processInternalStreamMessages_Metric
            requests = api._BinanceAPIManager__binance_fetchRequests

            def event(tick, closed):
                return dict(e='metric', s=S, E=tick, a=tick+59, o=None, v=None, r=1.8409, x=closed)

            def snapshot(phase):
                emit('metric_order', epoch=time.time(), late=late, phase=phase, synthetic=True,
                     last_interval=state['lastInterval'][0], last_stream=state['lastStream'],
                     buffered=[row[0] for row in state['buffer']], waiting=state['waitingFetch'],
                     closed=[tick for tick, row in state['metrics'].items() if row[5]])

            def deliver(cause, tick):
                # Supply only completed response input; the live dispatcher drains the request.
                req = requests[S][('metric', cause)][0]
                self.assertEqual(req['fetchTargetRanges'], [(tick, tick+59)])
                ratio = [{'timestamp': bucket*1000, 'longShortRatio': '1.8409'}]
                task = dict(source='REST', status='fetched', fetchTarget=None,
                            data=((tick, tick+59), (bucket, bucket+299), [], ratio))
                req.update(_status='handleTasks', _tasks=[task])
                api._BinanceAPIManager__processSymbolFetchRequests(S)
                self.assertEqual(task['status'], 'complete')

            process(event(bucket, False))
            tick = bucket+60 if late else bucket
            api._BinanceAPIManager__addFetchRequest(S, 'metric', 'poll', {
                'requestID': None, 'fetchTargetRangeType': 'timestamp', 'fetchTargetRanges': [(tick, tick+59)]})
            state['waitingFetch'] = True
            deliver('poll', tick)
            snapshot('poll')
            if late:
                state['metrics'].clear()  # Simulate the regular announcement between poll and backfill.
                deliver('stream', bucket)
                snapshot('backfill')
                self.assertEqual([row[0] for row in state['buffer']], [bucket])
            else:
                process(event(bucket, True))
                process(event(bucket+60, False))
            for attempt in range(3):
                process(event(bucket+60, True))
                process(event(bucket+120, False))
                if ('metric', 'stream') in requests[S]:
                    deliver('stream', bucket+60)
                snapshot('next_minute_'+str(attempt))
                self.assertFalse(state['waitingFetch'])
                self.assertEqual(state['lastStream'], (bucket+120, False))
                self.assertEqual(state['lastInterval'][0], bucket+120)
                self.assertEqual(state['buffer'], [])
                self.assertEqual([tick for tick, row in state['metrics'].items() if row[5]],
                                 [bucket, bucket+60])


        # A late partial backfill must retain the older pending fields and leave
        # the current interval and stream cursor unchanged, even out of order.
        api = exchange()
        self.addCleanup(close_exchange, api)
        state = api._BinanceAPIManager__binance_TWM_StreamingData[S]['metrics']
        process = api._BinanceAPIManager__processInternalStreamMessages_Metric
        first = dict(e='metric', s=S, E=bucket, a=bucket+59, o=12.0, v=None, r=1.8409, x=False)
        process(first)
        process(dict(first, E=bucket+60, a=bucket+119), ignoreFetchWaitCheck=True)
        state['metrics'].clear()
        state['buffer'].extend([(bucket, bucket+59, None, 24.0, None, True, 0),
                                (bucket, bucket+59, None, None, None, False, 0)])
        process(dict(first, E=bucket+60, a=bucket+119, o=None, x=True), ignoreFetchWaitCheck=True)
        self.assertEqual(state['metrics'][bucket][2:6], (12.0, 24.0, 1.8409, True))
        self.assertEqual(state['lastInterval'][0], bucket+60)
        self.assertEqual(state['lastStream'], (bucket+60, True))
        self.assertEqual(state['buffer'], [])
        self.assertNotIn('pendingIntervals', state)
        before = dict(state['metrics'])
        self.assertEqual(process(dict(first, x=True)), (S, 'metric', False))
        self.assertEqual(state['metrics'], before)
        retry = state['pollingRetry']
        self.assertEqual(process(first, ignoreFetchWaitCheck=True), (S, 'metric', False))
        self.assertEqual(state['metrics'], before)
        self.assertEqual(state['pollingRetry'], retry)
        process(dict(first, E=bucket+60, a=bucket+119, o=None, x=False), ignoreFetchWaitCheck=True)
        self.assertEqual(state['lastStream'], (bucket+60, True))

    def test_read_only_recheck(self):
        mode = os.environ.get('ATM_MULTI_RECHECK')
        if mode not in ('confirm', 'boundaries', 'archived', 'archived_recent', 'metric_ranges', 'metric_latency', 'restart_ranges', 'chunk_eof', 'compression_jobs', 'compressed_coverage'):
            self.skipTest('explicit ATM_MULTI_RECHECK required')
        try:
            if mode in ('confirm', 'boundaries', 'metric_ranges', 'metric_latency', 'restart_ranges', 'compressed_coverage'):
                from test_live_multisymbol import valid_symbol
                symbols = os.environ.get('ATM_MULTI_SYMBOLS', '').split(',')
                if len(symbols) != 50 or len(set(symbols)) != 50 or not all(map(valid_symbol, symbols)):
                    raise ValueError('exactly 50 explicit symbols required')
                if mode == 'metric_latency':
                    lower = int(os.environ['ATM_MULTI_START'])
                    duration = int(os.environ['ATM_METRIC_LATENCY_SECONDS'])
                    now = int(time.time())
                    if not (0 < lower < now//60*60 and lower % 60 == 0 and 0 < now-lower <= 14400):
                        raise ValueError('closed aligned start within the past four hours required')
                    if not 60 <= duration <= 14400:
                        raise ValueError('metric latency duration must be 60-14400 seconds')
                    emit('recheck_start', mode=mode, lower=lower, symbols=symbols,
                         duration_seconds=duration, sample_interval_seconds=15, queries_per_sample=1,
                         limitation='Fixed start through each currently closed minute; NULL fields exclude absent rows.')
                elif mode == 'compressed_coverage':
                    emit('recheck_start', mode=mode, symbols=symbols, chunk_limit=100000,
                         range_limit_per_field=4096, database_queries=2,
                         limitation='Compressed chunk catalog and target descriptors only; no market data rows.')
                else:
                    lower, upper = int(os.environ['ATM_MULTI_START']), int(os.environ['ATM_MULTI_UNTIL'])
                    if not (0 < lower < upper <= int(time.time())//60*60 and lower % 60 == upper % 60 == 0 and upper-lower <= 21600):
                        raise ValueError('closed aligned window <=6h required')
                    emit('recheck_start', mode=mode, lower=lower, upper_exclusive=upper, symbols=symbols)
            elif mode == 'archived':
                path = Path(os.environ['ATM_MULTI_CORELOG'])
                if not path.is_file() or path.name != '2026-12-13.log':
                    raise ValueError('existing expected core log required')
            elif mode == 'archived_recent':
                from test_live_multisymbol import valid_symbol
                next_path = None
                symbols = os.environ.get('ATM_MULTI_SYMBOLS', '').split(',')
                if not 1 <= len(symbols) <= 4 or len(set(symbols)) != len(symbols) or not all(map(valid_symbol, symbols)):
                    raise ValueError('1-4 unique explicit symbols required')
                lower, upper = int(os.environ['ATM_MULTI_START']), int(os.environ['ATM_MULTI_UNTIL'])
                if not (0 < lower < upper <= int(time.time())//300*300 and
                        lower % 300 == upper % 300 == 0 and upper-lower <= 7*86400):
                    raise ValueError('past aligned five-minute window <=7 days required')
                path = Path(os.environ['ATM_MULTI_CORELOG']).resolve()
                if (path.parent != (ROOT / 'logs/live/core').resolve() or not path.is_file() or
                        not re.fullmatch(r'\d{4}-\d{2}-\d{2}(?:\.[1-9]\d*)?\.log', path.name)):
                    raise ValueError('existing core YYYY-MM-DD.log or YYYY-MM-DD.N.log (positive integer N) required')
                datetime.strptime(path.name.split('.', 1)[0], '%Y-%m-%d')
                if 'ATM_MULTI_NEXT_CORELOG' in os.environ:
                    next_path = Path(os.environ['ATM_MULTI_NEXT_CORELOG']).resolve()
                    rotation = re.fullmatch(r'(\d{4}-\d{2}-\d{2})\.([1-9]\d*)\.log', path.name)
                    if (not rotation or next_path.parent != path.parent or not next_path.is_file() or
                            next_path.name != rotation[1]+'.log'):
                        raise ValueError('adjacent same-date rotated/current core logs required')
                    newer = re.compile(re.escape(rotation[1])+r'\.([1-9]\d*)\.log')
                    if any((match := newer.fullmatch(p.name)) and int(match[1]) > int(rotation[2])
                           for p in path.parent.glob(rotation[1]+'.*.log')):
                        raise ValueError('rotated log is not adjacent to current log')
                emit('recheck_start', mode=mode, lower=lower, upper_exclusive=upper, symbols=symbols,
                     core_log=path.name, next_core_log=next_path.name if next_path else None,
                     warning_limit=20000, log_byte_limit=128*1024*1024,
                     limitation='Original warning order retained; only matching dm five-minute keys. '
                                'No match fails closed without widening the requested window.')
            conn = connect()
            try:
                if mode == 'compression_jobs':
                    with conn.cursor() as cur:
                        cur.execute("""SELECT hypertable_name, job_id, scheduled, schedule_interval::text,
                                              config->>'compress_after', next_start::text
                                       FROM timescaledb_information.jobs
                                       WHERE hypertable_schema='public' AND proc_name='policy_compression'
                                         AND hypertable_name IN ('klines','depths','metrics','aggtrades')
                                       ORDER BY hypertable_name, job_id""")
                        jobs = cur.fetchall()
                        cur.execute("""SELECT hypertable_name, count(*), count(*) FILTER(WHERE is_compressed)
                                       FROM timescaledb_information.chunks
                                       WHERE hypertable_schema='public'
                                         AND hypertable_name IN ('klines','depths','metrics','aggtrades')
                                       GROUP BY hypertable_name ORDER BY hypertable_name""")
                        chunks = cur.fetchall()
                        cur.execute("""SELECT config->>'table', config->>'original_policy_job_id', job_id,
                                              scheduled, schedule_interval::text, next_start::text
                                       FROM timescaledb_information.jobs
                                       WHERE proc_schema='public' AND proc_name='market_compress_complete_chunks'
                                         AND config->>'schema'='public' ORDER BY job_id""")
                        replacements = cur.fetchall()
                        current_jobs = {(row[0], str(row[1])) for row in jobs}
                        job_ids = sorted({row[1] for row in jobs} |
                                         {row[2] for row in replacements
                                          if (row[0], row[1]) in current_jobs})
                        cur.execute("""SELECT job_id, last_run_started_at::text, last_successful_finish::text,
                                              last_run_status, job_status, total_runs, total_successes,
                                              total_failures
                                       FROM timescaledb_information.job_stats
                                       WHERE job_id = ANY(%s) ORDER BY job_id""", (job_ids,))
                        job_stats = cur.fetchall()
                        cur.execute("""SELECT count(*) FILTER (WHERE pg_get_userbyid(d.relowner)=pg_get_userbyid(j.owner::oid))
                                       FROM pg_class d CROSS JOIN timescaledb_information.jobs j
                                       WHERE d.oid='public.descriptors'::regclass AND j.hypertable_schema='public'
                                         AND j.proc_name='policy_compression'
                                         AND j.hypertable_name IN ('klines','depths','metrics','aggtrades')""")
                        emit('compression_jobs', jobs=jobs, chunks=chunks, replacements=replacements,
                             job_stats=job_stats,
                             descriptor_owner_matches=cur.fetchone()[0])
                elif mode == 'chunk_eof':
                    chunk_eof(conn)
                elif mode == 'metric_ranges':
                    metric_ranges(conn, symbols, lower, upper)
                elif mode == 'metric_latency':
                    metric_latency(conn, symbols, lower, duration)
                elif mode == 'restart_ranges':
                    restart_ranges(conn, symbols, lower, upper)
                elif mode == 'compressed_coverage':
                    compressed_coverage(conn, symbols)
                elif mode in ('confirm', 'boundaries'):
                    if mode == 'boundaries' and os.environ.get('ATM_MULTI_BOUNDARY_BENCH') == '1':
                        boundary_benchmark(conn, symbols, lower, upper)
                    else:
                        confirm(conn, symbols, lower, upper, boundaries=mode == 'boundaries')
                elif mode == 'archived_recent':
                    archived(conn, path, symbols, lower, upper, recent=True, next_path=next_path)
                else:
                    archived(conn, path)
            finally:
                conn.close()
        except Exception as error:
            emit('recheck_error', error_type=type(error).__name__, reason='bounded read/input failed; sensitive text omitted; incomplete output is not zero')
            self.fail(f'recheck failed: {type(error).__name__}')
