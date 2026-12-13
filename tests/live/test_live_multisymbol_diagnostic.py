"""Opt-in observation of the existing size query; never rerun that query."""

import json
import os
from pathlib import Path
import time
import unittest


ACTIVITY = """WITH targets AS MATERIALIZED (
    SELECT pid, wait_event_type, wait_event,
           EXTRACT(EPOCH FROM clock_timestamp()-query_start) AS duration,
           cardinality(pg_blocking_pids(pid)) AS blockers
    FROM pg_stat_activity
    WHERE datname=current_database() AND pid<>pg_backend_pid()
      AND state='active' AND query LIKE '%hypertable_detailed_size%'
), blocked AS (
    SELECT count(*) AS count FROM pg_stat_activity a
    WHERE a.datname=current_database() AND a.pid<>pg_backend_pid()
      AND EXISTS (SELECT 1 FROM targets t WHERE t.pid=ANY(pg_blocking_pids(a.pid)))
)
SELECT t.wait_event_type,t.wait_event,count(*),min(t.duration),max(t.duration),
       sum(t.blockers),(SELECT count FROM blocked)
FROM targets t GROUP BY t.wait_event_type,t.wait_event
"""


def _emit(event, **values):
    print(json.dumps({'event': event, **values}, ensure_ascii=False), flush=True)


class LiveMultisymbolDiagnostic(unittest.TestCase):
    def test_observe_existing_size_query(self):
        if os.environ.get('ATM_MULTI_DIAG') != 'observe':
            self.skipTest('Requires explicit ATM_MULTI_DIAG=observe')
        conn = None
        try:
            port = int(os.environ['ATM_COLLECTION_PORT'])
            if not 1 <= port <= 65535:
                raise ValueError()
            config_path = Path(__file__).resolve().parents[2] / 'sys/configs/live/core/dmConfig.config'
            config = json.loads(config_path.read_text(encoding='utf-8'))
            import psycopg2
            conn = psycopg2.connect(
                host='127.0.0.1', port=port, dbname=config['pg_dbName'],
                user=config.get('pg_readUser', config['pg_user']),
                password=config.get('pg_readPassword', config['pg_password']),
                connect_timeout=2,
                options='-c default_transaction_read_only=on -c statement_timeout=1000')
            conn.set_session(readonly=True, autocommit=True)
        except Exception as error:
            if conn is not None:
                conn.close()
            _emit('diagnostic_connection_failed', sqlstate=getattr(error, 'pgcode', None))
            self.fail('Diagnostic connection unavailable; sensitive details suppressed')
        try:
            with conn.cursor() as cur:
                cur.execute('SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() '
                            'AND pid<>pg_backend_pid() AND query IS NULL')
                hidden = int(cur.fetchone()[0])
            _emit('diagnostic_visibility', hidden_query_sessions=hidden,
                  note='No target observed cannot exclude sessions hidden by permissions')
            deadline = time.monotonic() + 65
            observed = False
            while time.monotonic() < deadline:
                try:
                    with conn.cursor() as cur:
                        cur.execute(ACTIVITY)
                        rows = cur.fetchall()
                except Exception as error:
                    _emit('activity_diagnostic_failed', sqlstate=getattr(error, 'pgcode', None))
                    break
                if rows:
                    observed = True
                    break
                time.sleep(min(2, max(0, deadline-time.monotonic())))
            if observed:
                # Durations identify a query already in progress; sampling itself
                # lasts at most twelve seconds and never invokes the size function.
                sample_start = time.monotonic()
                sample_deadline = sample_start + 12
                while True:
                    _emit('size_query_activity', seconds=round(time.monotonic()-sample_start, 3),
                          target_count=sum(int(row[2]) for row in rows),
                          groups=[{'wait_event_type': row[0], 'wait_event': row[1],
                                   'count': int(row[2]), 'duration_min_seconds': float(row[3]),
                                   'duration_max_seconds': float(row[4]),
                                   'blocking_pid_count': int(row[5])} for row in rows],
                          other_sessions_blocked=max((int(row[6]) for row in rows), default=0))
                    if not rows:
                        _emit('size_query_disappeared', note='Completion and cancellation are indistinguishable here')
                        break
                    remaining = sample_deadline-time.monotonic()
                    if remaining <= 2:
                        break
                    time.sleep(min(1, remaining))
                    try:
                        with conn.cursor() as cur:
                            cur.execute(ACTIVITY)
                            rows = cur.fetchall()
                    except Exception as error:
                        _emit('activity_diagnostic_failed', sqlstate=getattr(error, 'pgcode', None))
                        break
            else:
                _emit('size_query_not_observed', wait_limit_seconds=65)
            for table in ('klines', 'depths', 'aggtrades', 'metrics'):
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            'SELECT count(*),sum(c.relpages::bigint), '
                            'sum(c.reltuples::double precision) FILTER (WHERE c.reltuples>=0), '
                            'count(*) FILTER (WHERE c.reltuples<0), '
                            '(SELECT count(*) FROM timescaledb_information.chunks '
                            ' WHERE hypertable_schema=%s AND hypertable_name=%s AND is_compressed) '
                            'FROM timescaledb_information.chunks ch '
                            'JOIN pg_namespace n ON n.nspname=ch.chunk_schema '
                            'JOIN pg_class c ON c.relnamespace=n.oid AND c.relname=ch.chunk_name '
                            'WHERE ch.hypertable_schema=%s AND ch.hypertable_name=%s '
                            'AND NOT ch.is_compressed', ('public', table, 'public', table))
                        count, pages, tuples, unknown, compressed = cur.fetchone()
                    _emit('catalog_estimate', table=table, chunks=int(count),
                          relpages=None if pages is None else int(pages),
                          reltuples=None if tuples is None else float(tuples),
                          unknown_reltuples_chunks=int(unknown), compressed_chunks_excluded=int(compressed),
                          note='Catalog estimate for uncompressed chunks only; not actual bytes or total rows')
                except Exception as error:
                    _emit('catalog_diagnostic_failed', table=table, sqlstate=getattr(error, 'pgcode', None))
        except Exception as error:
            _emit('diagnostic_failed', sqlstate=getattr(error, 'pgcode', None))
            self.fail('Read-only diagnostic failed; sensitive details suppressed')
        finally:
            conn.close()
