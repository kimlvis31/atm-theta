"""Opt-in, read-only 120-second sampling; prints aggregate JSONL only.

Does not call any application code, size function, or Timescale maintenance.
Active observations are samples, not query execution counts. Database activity
is database-wide, not attributed to the observed process. Short queries can be
missed. Process CPU excludes children that exit between observations.
"""

from collections import Counter
import json
import os
from pathlib import Path
import time
import unittest


CLASSIFY = """CASE
 WHEN lower(query) LIKE '%hypertable_detailed_size%' THEN 'physical_size'
 WHEN lower(query) ~ '\\mdecompress_chunk\\M' THEN 'decompress'
 WHEN lower(query) ~ '\\m(recompress_chunk|compress_chunk)\\M' THEN 'compress_or_recompress'
 WHEN lower(query) ~ '(show_chunks|timescaledb_information.chunks|_timescaledb_catalog.chunk)' THEN 'chunk_discovery'
 WHEN lower(query) ~ '^\\s*update\\s+([^ ]+\\.)?\"?descriptors\"?\\s' THEN 'descriptor_update'
 WHEN lower(query) ~ '^\\s*insert\\s' THEN 'insert'
 WHEN lower(query) ~ '^\\s*(commit|end)(\\s|;|$)' THEN 'commit'
 ELSE 'other' END"""

ACTIVITY = """WITH activity AS MATERIALIZED (
 SELECT """ + CLASSIFY + """ AS kind, wait_event_type, wait_event,
 CASE WHEN wait_event_type='Lock' THEN cardinality(pg_blocking_pids(pid)) ELSE 0 END AS blockers
 FROM pg_stat_activity
 WHERE datname=current_database() AND pid<>pg_backend_pid() AND state='active'
), overlap AS (SELECT EXISTS(SELECT 1 FROM activity WHERE kind='physical_size') AS size_active)
SELECT kind,wait_event_type,wait_event,size_active,count(*),sum(blockers)
FROM activity CROSS JOIN overlap GROUP BY kind,wait_event_type,wait_event,size_active
"""


def _emit(event, **values):
    print(json.dumps({'event': event, **values}, ensure_ascii=False), flush=True)


def _stats(conn, schema, sql):
    with conn.cursor() as cur:
        cur.execute(sql.SQL('SELECT {},sum(calls),sum(total_exec_time) FROM {}.pg_stat_statements '
                            'WHERE dbid=(SELECT oid FROM pg_database WHERE datname=current_database()) '
                            'GROUP BY 1').format(sql.SQL(CLASSIFY), sql.Identifier(schema)))
        return {kind: (int(calls), float(duration)) for kind, calls, duration in cur.fetchall()}


class LiveMultisymbolLoad(unittest.TestCase):
    def test_public_open_interest_window(self):
        """Observe three closed public five-minute buckets with one request."""
        if os.environ.get('ATM_MULTI_OI_WINDOW') != 'confirm':
            self.skipTest('Requires explicit ATM_MULTI_OI_WINDOW=confirm')
        import math
        import re
        import requests

        symbol = os.environ.get('ATM_MULTI_OI_SYMBOL', '')
        bucket_text = os.environ.get('ATM_MULTI_OI_BUCKET', '')
        if not re.fullmatch(r'[A-Z0-9]+USDT', symbol) or not re.fullmatch(r'[0-9]{1,12}', bucket_text):
            self.fail('Invalid public observation selection')
        bucket = int(bucket_text)
        now = int(time.time())
        if bucket % 300 or bucket - 300 < now - 30 * 86400 or bucket + 600 > now:
            self.fail('Selection must contain three closed five-minute buckets within 30 days')
        keys = (bucket - 300, bucket, bucket + 300)
        observed = {key: {'present': False, 'open_interest_finite': False,
                          'value_finite': False} for key in keys}
        status = None
        retry_after = False
        try:
            with requests.Session() as session:
                session.trust_env = False
                session.auth = None
                session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
                with session.get(
                    'https://fapi.binance.com/futures/data/openInterestHist',
                    params={'symbol': symbol, 'period': '5m', 'limit': 3,
                            'startTime': keys[0] * 1000, 'endTime': (keys[-1] + 300) * 1000 - 1},
                    timeout=(3, 5), allow_redirects=False,
                ) as response:
                    status = response.status_code
                    retry_after = 'Retry-After' in response.headers
                    if 200 <= status < 300:
                        payload = response.json()
                        if not isinstance(payload, list):
                            raise ValueError()
                        for row in payload:
                            if not isinstance(row, dict) or row.get('symbol') != symbol:
                                raise ValueError()
                            stamp = row.get('timestamp')
                            if type(stamp) is not int or stamp % 1000 or stamp // 1000 not in observed:
                                continue
                            def finite(value):
                                try:
                                    return not isinstance(value, bool) and math.isfinite(float(value))
                                except (TypeError, ValueError, OverflowError):
                                    return False
                            observed[stamp // 1000] = {
                                'present': True,
                                'open_interest_finite': finite(row.get('sumOpenInterest')),
                                'value_finite': finite(row.get('sumOpenInterestValue')),
                            }
        except Exception:
            _emit('public_open_interest_window', http_status=status, retry_after_present=retry_after,
                  buckets=list(observed.values()))
            self.fail('Public observation failed; stopped without retry; details suppressed')
        _emit('public_open_interest_window', http_status=status, retry_after_present=retry_after,
              buckets=list(observed.values()))
        if not 200 <= status < 300:
            self.fail('Public request stopped without retry')

    def test_public_open_interest_history_compare(self):
        """Three public requests only; independent of the load observation mode."""
        if os.environ.get('ATM_MULTI_OI_COMPARE') != 'confirm':
            self.skipTest('Requires explicit ATM_MULTI_OI_COMPARE=confirm')
        import math
        import requests

        start, end = 1797159900, 1797173100
        expected = set(range(start, end, 300))
        with requests.Session() as session:
            session.trust_env = False
            session.auth = None
            session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
            for index, symbol in enumerate(('BTCUSDT', 'ETHUSDT', 'BNBUSDT')):
                if index:
                    time.sleep(2)
                retry_after = None
                try:
                    with session.get(
                        'https://fapi.binance.com/futures/data/openInterestHist',
                        params={'symbol': symbol, 'period': '5m', 'limit': 500,
                                'startTime': start * 1000, 'endTime': end * 1000 - 1},
                        timeout=(5, 10), allow_redirects=False,
                    ) as response:
                        retry_after = response.headers.get('Retry-After')
                        if not 200 <= response.status_code < 300:
                            raise ValueError()
                        payload = response.json()
                    if not isinstance(payload, list):
                        raise ValueError()
                    matching, finite = set(), set()
                    for row in payload:
                        if not isinstance(row, dict) or row.get('symbol') != symbol:
                            raise ValueError()
                        stamp = row.get('timestamp')
                        if type(stamp) is not int:
                            raise ValueError()
                        if stamp % 1000 or stamp // 1000 not in expected:
                            continue
                        tick = stamp // 1000
                        matching.add(tick)
                        values = (row.get('sumOpenInterest'), row.get('sumOpenInterestValue'))
                        try:
                            valid = all(not isinstance(value, bool) and
                                        math.isfinite(float(value)) for value in values)
                        except (TypeError, ValueError, OverflowError):
                            valid = False
                        if valid:
                            finite.add(tick)
                    _emit('public_open_interest_history', symbol=symbol,
                          matching_seconds=sorted(matching), finite_value_seconds=sorted(finite))
                except Exception:
                    _emit('public_open_interest_stopped', retry_after=retry_after)
                    self.fail('Public observation failed; stopped without retry; details suppressed')

    def test_observe_collection_load(self):
        if os.environ.get('ATM_MULTI_LOAD') != 'confirm':
            self.skipTest('Requires explicit ATM_MULTI_LOAD=confirm')
        conn = None
        try:
            import psutil
            import psycopg2
            from psycopg2 import sql
            port = int(os.environ['ATM_COLLECTION_PORT'])
            pid = int(os.environ['ATM_MULTI_PID'])
            created = float(os.environ['ATM_MULTI_CREATED'])
            if not 1 <= port <= 65535 or pid <= 0:
                raise ValueError()
            process = psutil.Process(pid)

            def verify():
                if not process.is_running() or abs(process.create_time()-created) > 0.01:
                    raise ValueError('Process identity changed')

            verify()
            config_path = Path(__file__).resolve().parents[2] / 'sys/configs/live/core/dmConfig.config'
            config = json.loads(config_path.read_text(encoding='utf-8'))
            conn = psycopg2.connect(
                host='127.0.0.1', port=port, dbname=config['pg_dbName'],
                user=config.get('pg_readUser', config['pg_user']),
                password=config.get('pg_readPassword', config['pg_password']),
                connect_timeout=2,
                options='-c default_transaction_read_only=on -c statement_timeout=400')
            conn.set_session(readonly=True, autocommit=True)
            with conn.cursor() as cur:
                cur.execute('SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() '
                            'AND pid<>pg_backend_pid() AND (query IS NULL OR query=\'<insufficient privilege>\')')
                hidden = int(cur.fetchone()[0])
            _emit('load_visibility', hidden_query_sessions=hidden,
                  note='Database-wide observations; hidden sessions and sub-sample queries limit coverage')
            schema = None
            baseline = None
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid=e.extnamespace "
                                "WHERE e.extname='pg_stat_statements'")
                    row = cur.fetchone()
                if row:
                    schema = row[0]
                    baseline = _stats(conn, schema, sql)
                _emit('statement_stats_available', available=baseline is not None)
            except Exception as error:
                _emit('statement_stats_unavailable', sqlstate=getattr(error, 'pgcode', None))

            previous = {}
            groups = Counter()
            cpu = Counter()
            rss_peak = Counter()
            samples = errors = 0
            started = time.monotonic()
            boundary = started + 10
            tick = started
            while time.monotonic() < started + 120:
                verify()
                for member in [process, *process.children(recursive=True)]:
                    try:
                        key = (member.pid, member.create_time())
                        role = 'parent' if member.pid == pid else 'children'
                        times = member.cpu_times()
                        total = times.user + times.system
                        if key in previous:
                            cpu[role] += max(0, total-previous[key])
                        previous[key] = total
                    except psutil.NoSuchProcess:
                        continue
                rss = Counter()
                for member in [process, *process.children(recursive=True)]:
                    try:
                        rss['parent' if member.pid == pid else 'children'] += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                for role, value in rss.items():
                    rss_peak[role] = max(rss_peak[role], value)
                try:
                    with conn.cursor() as cur:
                        cur.execute(ACTIVITY)
                        for kind, wait_type, wait, overlap, count, blockers in cur.fetchall():
                            groups[(kind, wait_type, wait, bool(overlap), 'active')] += int(count)
                            groups[(kind, wait_type, wait, bool(overlap), 'blockers')] += int(blockers)
                except psycopg2.Error as error:
                    errors += 1
                    _emit('activity_sample_failed', sqlstate=getattr(error, 'pgcode', None))
                    if conn.closed:
                        raise
                samples += 1
                now = time.monotonic()
                if now >= boundary or now + 0.5 >= started + 120:
                    _emit('load_window', elapsed_seconds=round(now-started, 3), samples=samples,
                          failed_samples=errors, cpu_seconds=dict(cpu), rss_bytes=dict(rss),
                          rss_peak_bytes=dict(rss_peak),
                          activity=[{'kind': k[0], 'wait_event_type': k[1], 'wait_event': k[2],
                                     'size_query_overlap': k[3], 'active_samples': value,
                                     'blocking_pid_samples': groups[(*k[:4], 'blockers')]}
                                    for k, value in groups.items() if k[4] == 'active'])
                    groups.clear()
                    cpu.clear()
                    rss_peak.clear()
                    samples = errors = 0
                    boundary += 10
                tick += 0.5
                time.sleep(max(0, min(tick, started+120)-time.monotonic()))
                if tick < time.monotonic()-0.5:
                    tick = time.monotonic()
            if baseline is not None:
                try:
                    ending = _stats(conn, schema, sql)
                    deltas = []
                    for kind in sorted(set(baseline) | set(ending)):
                        before = baseline.get(kind, (0, 0.0))
                        after = ending.get(kind, (0, 0.0))
                        deltas.append({'kind': kind, 'calls_delta': after[0]-before[0],
                                       'execution_ms_delta': after[1]-before[1]})
                    _emit('statement_stats_delta', groups=deltas,
                          note='Database-wide aggregate; resets/evictions and observer queries affect deltas')
                except Exception as error:
                    _emit('statement_stats_failed', sqlstate=getattr(error, 'pgcode', None))
        except Exception as error:
            _emit('load_observation_failed', sqlstate=getattr(error, 'pgcode', None))
            self.fail('Read-only observation failed; sensitive details suppressed')
        finally:
            if conn is not None:
                conn.close()
