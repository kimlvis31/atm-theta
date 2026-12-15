"""Explicit, bounded external DB observer; stdout JSONL only.

Run through tests/run_tests.py test_live_multisymbol_timing with
ATM_MULTI_TIMING=observe, ATM_MULTI_SYMBOLS (50 comma-separated symbols),
ATM_MULTI_PID, ATM_MULTI_CREATED, ATM_COLLECTION_PORT and ATM_MULTI_UNTIL
(absolute UTC epoch, at most 24 hours ahead). No collector/API calls or retries.
ATM_MULTI_TIMING=stages samples sanitized query categories only, without table reads.
Lock waits add one bounded catalog-only evidence query; errors do not stop sampling.
ATM_MULTI_TIMING=locks takes one such snapshot and exits (no process/symbol inputs).
ATM_MULTI_TIMING=metric_scope takes one catalog-only writer/chunk-lock snapshot.
It requires no process/symbol inputs and never reads market rows or returns SQL.
ATM_MULTI_TIMING=metric_catalog maps sampled lock OIDs from an existing exact
ATM_MULTI_STAGE_LOG JSONL path under this repository's logs/live directory.
It reads at most the last 16 MiB/256 snapshots, requires no live writer/process,
and uses the same read-only connection/timeouts as metric_scope.
ATM_MULTI_TIMING=metric_follow tails an existing ATM_MULTI_STAGE_LOG JSONL file.
It requires ATM_MULTI_PID, ATM_MULTI_CREATED and ATM_COLLECTION_PORT, plus
ATM_MULTI_UNTIL unless ATM_MULTI_FOLLOW=1 follows the identity without a time limit.
ATM_MULTI_FOLLOW=1 removes the time limit and ATM_MULTI_UNTIL requirement,
while retaining PID/creation-time checks and stopping when that identity exits.
ATM_MULTI_TIMING=tcp independently observes Windows API-process external TCP/443
connections; requires ATM_MULTI_PID and ATM_MULTI_CREATED only. Runs until that
identity exits, or ATM_MULTI_TCP_SAMPLES positive successful/failed sample attempts.
"""
import math
import json
import os
import time
import unittest
from pathlib import Path

from test_live_multisymbol_load import ACTIVITY, CLASSIFY
from test_live_multisymbol_recheck import FIELDS, connect, emit


INTERVAL = 5.0
COLUMNS = {'klines': ('ntrades',), 'depths': (), 'metrics': FIELDS, 'aggtrades': ()}

# Classify query prefixes on the server. Never return SQL, arguments or client details.
STAGES = r"""SELECT pid, CASE
 WHEN lower(query) ~ '^\s*with\s+incoming\s*\(time,\s*symbol\)' THEN 'metric_partial_readback'
 WHEN lower(query) ~ '^\s*select count\(\*\) from metrics stored join' THEN 'metric_conflict_check'
 WHEN lower(query) ~ '^\s*select count\(\*\) from (aggtrades|depths|klines) stored join' THEN 'market_conflict_check'
 WHEN lower(query) ~ '^\s*insert into metrics' THEN 'metric_insert'
 WHEN lower(query) ~ '^\s*with\s+(bounds|target_chunks)' THEN 'storage_bounds'
 ELSE """ + CLASSIFY + """ END, wait_event_type, wait_event,
 EXTRACT(EPOCH FROM clock_timestamp()-query_start)::float8,
 EXTRACT(EPOCH FROM clock_timestamp()-xact_start)::float8
 FROM pg_stat_activity
 WHERE datname=current_database() AND pid<>pg_backend_pid() AND state='active'
 ORDER BY pid LIMIT 32"""


# SQL and application names never leave the server. Unknown values become 'other'.
# pg_blocking_pids is the source of blocker identity; lock rows are supplementary
# waiter evidence, not an inferred blocker/lock pairing. All result arrays are capped.
LOCK_EVIDENCE = r"""WITH waiting AS MATERIALIZED (
 SELECT pid, pg_blocking_pids(pid) AS blockers
 FROM unnest(%s::integer[]) AS requested(pid) LIMIT 32
), pending AS MATERIALIZED (
 SELECT pid,
 CASE WHEN locktype IN ('relation','extend','frozenid','page','tuple','transactionid',
                       'virtualxid','spectoken','object','userlock','advisory','applytransaction')
      THEN locktype ELSE 'other' END AS lock_type,
 CASE WHEN mode IN ('AccessShareLock','RowShareLock','RowExclusiveLock',
                   'ShareUpdateExclusiveLock','ShareLock','ShareRowExclusiveLock',
                   'ExclusiveLock','AccessExclusiveLock','SIReadLock')
      THEN mode ELSE 'other' END AS lock_mode,
 relation::bigint AS relation_oid
 FROM pg_locks WHERE pid=ANY(%s::integer[]) AND NOT granted LIMIT 128
)
SELECT waiting.pid, cardinality(waiting.blockers),
 COALESCE((SELECT jsonb_agg(jsonb_build_object(
   'backend', b.pid,
   'kind', CASE WHEN b.pid=0 THEN 'prepared_transaction'
                WHEN a.pid IS NULL THEN 'unavailable'
                WHEN lower(a.query) ~ '\mmarket_compress_complete_chunks\M'
                     THEN 'market_compress_complete_chunks'
                ELSE """ + CLASSIFY.replace('lower(query)', 'lower(a.query)').replace('%', '%%') + r""" END,
   'backend_type', CASE WHEN a.backend_type IN ('client backend','autovacuum worker',
           'parallel worker','background worker','logical replication worker',
           'walsender','walreceiver') THEN a.backend_type ELSE 'other' END,
   'application', CASE
     WHEN a.application_name='market_compress_complete_chunks'
       THEN 'market_compress_complete_chunks'
     WHEN a.application_name ~ '^User-Defined Action \[[0-9]+\]$'
       THEN 'timescale_user_defined_action'
     WHEN a.application_name ~ '^Compression Policy \[[0-9]+\]$'
       THEN 'timescale_compression_policy'
     ELSE 'other' END))
  FROM unnest((waiting.blockers)[1:8]) AS b(pid)
  LEFT JOIN pg_stat_activity a ON a.pid=b.pid), '[]'::jsonb),
 COALESCE((SELECT jsonb_agg(jsonb_build_object(
   'type', limited.lock_type, 'mode', limited.lock_mode, 'relation_oid', limited.relation_oid))
  FROM (SELECT lock_type, lock_mode, relation_oid FROM pending
        WHERE pending.pid=waiting.pid LIMIT 4) limited), '[]'::jsonb)
FROM waiting ORDER BY waiting.pid"""


# One bounded catalog snapshot. Relation locks accumulate for the transaction;
# they are not evidence that every locked chunk was scanned by the current query.
# Only direct public.metrics children are mapped; other relations are unattributed.
METRIC_SCOPE = r"""WITH activity AS MATERIALIZED (
 SELECT pid, leader_pid, state, wait_event_type, wait_event, query_start, xact_start,
        query, CASE
 WHEN lower(query) ~ '^\s*with\s+incoming\s*\(time,\s*symbol\)' THEN 'metric_partial_readback'
 WHEN lower(query) ~ '^\s*select count\(\*\) from metrics stored join' THEN 'metric_conflict_check'
 WHEN lower(query) ~ '^\s*insert into metrics' THEN 'metric_insert'
 END AS kind
 FROM pg_stat_activity
 WHERE datname=current_database() AND pid<>pg_backend_pid()
), leaders AS MATERIALIZED (
 SELECT * FROM activity WHERE state='active' AND leader_pid IS NULL AND kind IS NOT NULL
 ORDER BY pid LIMIT 16
), members AS MATERIALIZED (
 SELECT a.* FROM activity a JOIN leaders w ON COALESCE(a.leader_pid,a.pid)=w.pid
), public_chunks AS MATERIALIZED (
 SELECT c.oid AS original_oid, n.nspname AS original_namespace, c.relname AS original_name
 FROM pg_inherits i JOIN pg_class c ON c.oid=i.inhrelid
 JOIN pg_namespace n ON n.oid=c.relnamespace
 WHERE i.inhparent='public.metrics'::regclass
), locks AS MATERIALIZED (
 SELECT l.pid, l.relation::bigint AS relation_oid, l.mode, l.granted,
        r.original_namespace AS namespace
 FROM pg_locks l JOIN members a ON a.pid=l.pid JOIN public_chunks r ON r.original_oid=l.relation
 WHERE l.locktype='relation' AND l.database=(SELECT oid FROM pg_database WHERE datname=current_database())
), summaries AS MATERIALIZED (
 SELECT COALESCE(a.leader_pid,a.pid) AS leader, l.mode, l.granted, l.namespace,
        count(*) AS lock_count, count(DISTINCT l.relation_oid) AS relation_count
 FROM locks l JOIN members a ON a.pid=l.pid GROUP BY 1,2,3,4
), write_oids AS MATERIALIZED (
 SELECT DISTINCT COALESCE(a.leader_pid,a.pid) AS leader, l.relation_oid
 FROM locks l JOIN members a ON a.pid=l.pid
 WHERE l.mode='RowExclusiveLock' AND l.granted
), write_sample AS MATERIALIZED (
 SELECT leader, relation_oid FROM (
   SELECT *, row_number() OVER (PARTITION BY leader ORDER BY relation_oid) AS position
   FROM write_oids) s WHERE position<=64
), write_ranges AS MATERIALIZED (
 SELECT s.leader, s.relation_oid,
        EXTRACT(EPOCH FROM ch.range_start)::float8 AS range_start_epoch,
        EXTRACT(EPOCH FROM ch.range_end)::float8 AS range_end_epoch
 FROM write_sample s JOIN public_chunks c ON c.original_oid=s.relation_oid
 LEFT JOIN timescaledb_information.chunks ch
   ON ch.chunk_schema=c.original_namespace AND ch.chunk_name=c.original_name
  AND ch.hypertable_schema='public' AND ch.hypertable_name='metrics'
 WHERE EXISTS (SELECT 1 FROM write_sample)
)
SELECT jsonb_build_object(
 'leaders_limit',16,
 'metric_chunk_count',(SELECT count(*) FROM public_chunks),
 'compressed_mapping_status','not_queried_other_relations_unattributed',
 'leaders_truncated',(SELECT count(*)>16 FROM activity WHERE state='active' AND leader_pid IS NULL AND kind IS NOT NULL),
 'query_buffer_bytes',pg_size_bytes(current_setting('track_activity_query_size')),
 'writers',COALESCE((SELECT jsonb_agg(jsonb_build_object(
   'backend',w.pid, 'kind',w.kind,
   'statement_seconds',EXTRACT(EPOCH FROM clock_timestamp()-w.query_start)::float8,
   'write_chunk_count',(SELECT count(*) FROM write_oids s WHERE s.leader=w.pid),
   'write_chunks',COALESCE((SELECT jsonb_agg(to_jsonb(s)) FROM write_ranges s
                           WHERE s.leader=w.pid),'[]'::jsonb),
   'parallel_workers',(SELECT count(*) FROM members m WHERE m.leader_pid=w.pid),
   'query_visibility',CASE WHEN w.query IS NULL OR w.query='<insufficient privilege>' THEN 'unavailable'
     WHEN octet_length(w.query)>=pg_size_bytes(current_setting('track_activity_query_size'))-4
       THEN 'possibly_truncated' ELSE 'below_buffer_limit' END,
   'query_bytes',octet_length(w.query),
   'time_between_status',CASE WHEN w.query IS NULL OR w.query='<insufficient privilege>' THEN 'unavailable'
     WHEN octet_length(w.query)>=pg_size_bytes(current_setting('track_activity_query_size'))-4
       THEN 'possibly_truncated_not_extracted'
     WHEN bounds IS NULL THEN 'complete_buffer_no_supported_terminal_between'
     ELSE 'complete_buffer_terminal_between' END,
   'between_start_epoch',CASE WHEN octet_length(w.query)<pg_size_bytes(current_setting('track_activity_query_size'))-4
     THEN bounds[1]::float8 END,
   'between_end_epoch',CASE WHEN octet_length(w.query)<pg_size_bytes(current_setting('track_activity_query_size'))-4
     THEN bounds[2]::float8 END))
 FROM leaders w LEFT JOIN LATERAL regexp_match(lower(w.query),
   '\mtime\s+between\s+to_timestamp\(\s*(-?[0-9]{1,16}(?:\.[0-9]{1,9})?)\s*\)\s+and\s+to_timestamp\(\s*(-?[0-9]{1,16}(?:\.[0-9]{1,9})?)\s*\)\s*;?\s*$') AS match(bounds) ON true), '[]'::jsonb),
 'activity',COALESCE((SELECT jsonb_agg(jsonb_build_object(
   'backend',pid,'leader',COALESCE(leader_pid,pid),'parallel_worker',leader_pid IS NOT NULL,
   'active',state='active','wait_type',wait_event_type,'wait',wait_event,
   'statement_seconds',EXTRACT(EPOCH FROM clock_timestamp()-query_start)::float8,
   'transaction_seconds',EXTRACT(EPOCH FROM clock_timestamp()-xact_start)::float8)) FROM members), '[]'::jsonb),
 'lock_summary',COALESCE((SELECT jsonb_agg(to_jsonb(s)) FROM summaries s), '[]'::jsonb),
 'chunk_relation_locks',COALESCE((SELECT jsonb_agg(to_jsonb(d)) FROM (
   SELECT * FROM locks ORDER BY pid,relation_oid,mode,granted LIMIT 64) d), '[]'::jsonb),
 'chunk_relation_locks_total',(SELECT count(*) FROM locks),
 'chunk_relation_locks_truncated',(SELECT count(*)>64 FROM locks))"""


# Match only original, still-present direct metrics children; no market rows.
METRIC_CATALOG = """SELECT c.oid::bigint,
 EXTRACT(EPOCH FROM ch.range_start)::float8,
 EXTRACT(EPOCH FROM ch.range_end)::float8
 FROM unnest(%s::oid[]) requested(oid)
 JOIN pg_class c ON c.oid=requested.oid
 JOIN pg_namespace n ON n.oid=c.relnamespace
 JOIN pg_inherits i ON i.inhrelid=c.oid AND i.inhparent='public.metrics'::regclass
 LEFT JOIN timescaledb_information.chunks ch
   ON ch.chunk_schema=n.nspname AND ch.chunk_name=c.relname
  AND ch.hypertable_schema='public' AND ch.hypertable_name='metrics'"""


def write_chunk_summary(chunks, total):
    """Summarize distinct sampled original chunk intervals, never batch bounds."""
    ranges = sorted((c['range_start_epoch'], c['range_end_epoch']) for c in chunks
                    if c.get('range_start_epoch') is not None
                    and c.get('range_end_epoch') is not None)
    gaps, right = [], None
    for start, end in ranges:
        if right is not None and start > right:
            gaps.append(start-right)
        right = end if right is None else max(right, end)
    return dict(sample_count=len(chunks), relation_count=total,
                sample_truncated=total > len(chunks), mapped_range_count=len(ranges),
                min_separation_gap_seconds=min(gaps) if gaps else None,
                disjoint_write_chunk_evidence=bool(gaps), separated_gap_count=len(gaps),
                chunks=chunks,
                limitation='Distinct granted RowExclusiveLock original chunks, cumulative for the '
                           'transaction; sample count is distinct chunks, not executions. Ranges '
                           'are catalog partition bounds, not exact batch or actual written-time '
                           'bounds. No positive gap does not prove contiguous writes. '
                           'Compressed/other relations are unattributed; catalog may have changed.')


def metric_scope_evidence(evidence):
    for writer in evidence.get('writers', []):
        writer['write_chunk_scope'] = write_chunk_summary(
            writer.pop('write_chunks', []), writer.pop('write_chunk_count', 0))
    return evidence


def metric_catalog(emit):
    """Attribute bounded historical lock samples using current catalogs only."""
    from collections import deque

    path = Path(os.environ['ATM_MULTI_STAGE_LOG']).resolve(strict=True)
    recording = Path(__file__).resolve().parents[2] / 'logs' / 'live'
    if (not path.is_file() or path.suffix.lower() != '.jsonl'
            or not path.is_relative_to(recording.resolve())):
        raise ValueError('Metric catalog source must be an existing logs/live file')
    samples, oids = deque(maxlen=256), set()
    limit = 16*1024*1024
    with path.open('rb') as source:
        size = source.seek(0, os.SEEK_END)
        offset = max(0, size-limit)
        source.seek(offset)
        content = source.read(limit)
    lines = content.splitlines()
    if offset:
        lines = lines[1:]  # May start mid-record; never interpret a fragment.
    for line in lines:
        if len(line) > 256*1024:
            continue
        try:
            event = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(event, dict) or event.get('event') != 'metric_scope_snapshot':
            continue
        evidence = event.get('evidence')
        if not isinstance(evidence, dict):
            continue
        samples.append((event.get('epoch'), evidence))
    # Only sampled numeric relation identities reach SQL; no incoming SQL/data.
    for _, evidence in samples:
        for lock in (evidence.get('chunk_relation_locks') or [])[:64]:
            oid = lock.get('relation_oid') if isinstance(lock, dict) else None
            if type(oid) is int and 0 < oid < 2**32 and len(oids) < 1024:
                oids.add(oid)
    conn = None
    catalog, report = {}, None
    try:
        if oids:
            conn = connect()
            with conn.cursor() as cursor:
                cursor.execute('SET jit = off')
                cursor.execute("SET statement_timeout = '350ms'")
                cursor.execute("SET lock_timeout = '100ms'")
            end = time.monotonic()+2.0

            def deadline():
                if time.monotonic() >= end:
                    raise ObservationStopped('deadline')

            rows, report = query(conn, METRIC_CATALOG, (sorted(oids),), deadline)
            catalog = {oid: dict(relation_oid=oid, range_start_epoch=start,
                                 range_end_epoch=finish) for oid, start, finish in rows}
        for stamped, evidence in samples:
            activity = {a['backend']: a for a in (evidence.get('activity') or [])
                        if isinstance(a, dict) and type(a.get('backend')) is int}
            grouped, sampled = {}, set()
            for lock in (evidence.get('chunk_relation_locks') or [])[:64]:
                if not isinstance(lock, dict) or type(lock.get('relation_oid')) is not int:
                    continue
                oid, backend = lock['relation_oid'], lock.get('pid')
                if oid in oids:
                    sampled.add(oid)
                if (type(backend) is not int or lock.get('mode') != 'RowExclusiveLock'
                        or lock.get('granted') is not True):
                    continue
                leader = activity.get(backend, {}).get('leader', backend)
                if type(leader) is int:
                    grouped.setdefault(leader, set()).add(oid)
            writers = []
            for leader, captured in sorted(grouped.items()):
                chunks = [catalog.get(oid, dict(relation_oid=oid, range_start_epoch=None,
                                                range_end_epoch=None)) for oid in sorted(captured)]
                age = activity.get(leader, {}).get('statement_seconds')
                totals = [s.get('relation_count') for s in (evidence.get('lock_summary') or [])
                          if isinstance(s, dict) and s.get('leader') == leader
                          and s.get('mode') == 'RowExclusiveLock' and s.get('granted') is True
                          and type(s.get('relation_count')) is int]
                total = max([len(captured)] + totals)
                writers.append(dict(leader=leader,
                                    statement_seconds=age if isinstance(age, (int, float)) else None,
                                    count_source='lock_summary' if totals else 'captured_only',
                                    write_chunk_scope=write_chunk_summary(chunks, total)))
            emit('metric_catalog_snapshot', epoch=time.time(),
                 source_epoch=stamped if isinstance(stamped, (int, float)) else None,
                 writers=writers, captured_write_locks=bool(grouped),
                 sampled_locks=[catalog.get(oid, dict(relation_oid=oid, range_start_epoch=None,
                                                      range_end_epoch=None)) for oid in sorted(sampled)],
                 source_locks_truncated=evidence.get('chunk_relation_locks_truncated') is True,
                 limitation='Current catalog attribution of recorded sampled OIDs only; OIDs may '
                            'have been dropped/reused. Ranges cover captured locks only; counts '
                            'use source lock_summary when available. Source '
                            'truncation may omit write locks. Missing RowExclusiveLock entries '
                            'permit catalog-only sampled-lock mapping, no write-scope inference.')
        emit('metric_catalog_complete', epoch=time.time(), source_log=str(path),
             bytes_read=len(content), initial_offset=offset, source_bytes_at_open=size,
             snapshot_limit=256, snapshots=len(samples), oid_limit=1024, requested_oids=len(oids),
             query=report, statement_timeout_ms=350, lock_timeout_ms=100)
    finally:
        if conn is not None:
            conn.close()


class ObservationStopped(Exception):
    pass


def query(conn, sql, params, check_deadline):
    check_deadline()
    started = time.time()
    tick = time.monotonic()
    try:
        with conn.cursor() as cursor:
            cursor.execute(sql, params)
            rows = cursor.fetchall()
        return rows, {'status': 'ok', 'started_epoch': started,
                      'ended_epoch': time.time(), 'duration_ms': round((time.monotonic()-tick)*1000, 3),
                      'rows': len(rows)}
    except Exception as error:
        emit('timing_query_error', started_epoch=started, ended_epoch=time.time(),
             duration_ms=round((time.monotonic()-tick)*1000, 3), status='failed',
             error_type=type(error).__name__, sqlstate=getattr(error, 'pgcode', None),
             reason='Sensitive database error text omitted; observer stops without retry')
        raise


def metric_follow(emit):
    """Tail stage JSONL without touching the DB until a fresh metric stage appears."""
    import psutil
    from test_live_multisymbol_recheck import connect

    path = Path(os.environ['ATM_MULTI_STAGE_LOG'])
    pid = int(os.environ['ATM_MULTI_PID'])
    created = float(os.environ['ATM_MULTI_CREATED'])
    follow = os.environ.get('ATM_MULTI_FOLLOW') == '1'
    until = math.inf if follow else float(os.environ['ATM_MULTI_UNTIL'])
    now = time.time()
    if (not path.is_file() or pid <= 0 or not math.isfinite(created) or created <= 0
            or (not follow and (not math.isfinite(until) or not now < until <= now+86400))):
        raise ValueError('Invalid metric-follow inputs')

    # A named OS mutex prevents duplicate observers without creating a lock file.
    import ctypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    kernel32.CloseHandle.restype = ctypes.c_bool
    mutex_name = f'Local\\ATM_MULTI_METRIC_FOLLOW_{pid}_{int(created*1000)}'
    ctypes.set_last_error(0)
    mutex = kernel32.CreateMutexW(None, False, mutex_name)
    if not mutex:
        raise OSError('metric-follow mutex unavailable')
    if ctypes.get_last_error() == 183:
        kernel32.CloseHandle(mutex)
        raise ValueError('metric-follow observer already running for this identity')

    process = psutil.Process(pid)
    observer = psutil.Process()
    last_query = -math.inf
    last_heartbeat = time.monotonic()
    records = queries = 0
    reason = 'failed'

    def verify():
        if time.time() >= until:
            raise ObservationStopped('deadline')
        try:
            if (not process.is_running() or abs(process.create_time()-created) > 0.01
                    or (follow and process.status() == psutil.STATUS_ZOMBIE)):
                raise ObservationStopped('process_identity_changed')
        except psutil.NoSuchProcess:
            raise ObservationStopped('process_exited') from None

    def inspect_stage(event):
        nonlocal last_query, queries
        stamped = event.get('epoch')
        tree = event.get('process_tree') or {}
        if (not isinstance(stamped, (int, float)) or not math.isfinite(stamped)
                or time.time()-stamped < -1 or time.time()-stamped > 7
                or tree.get('root_pid') != pid
                or not isinstance(tree.get('root_created_epoch'), (int, float))
                or abs(tree['root_created_epoch']-created) > 0.01):
            return
        activity = event.get('activity')
        if not isinstance(activity, list) or not any(
                isinstance(item, dict) and item.get('kind') in
                ('metric_conflict_check', 'metric_partial_readback') for item in activity):
            return
        verify()
        tick = time.monotonic()
        if tick-last_query < 30:
            emit('metric_follow_skipped', epoch=time.time(), reason='minimum_query_interval',
                 seconds_until_next=round(30-(tick-last_query), 3))
            return
        last_query = tick
        conn = None
        try:
            verify()
            conn = connect()
            with conn.cursor() as cursor:
                cursor.execute('SET jit = off')
                cursor.execute("SET statement_timeout = '350ms'")
                cursor.execute("SET lock_timeout = '100ms'")
            end = time.monotonic()+2.0

            def scope_deadline():
                if time.monotonic() >= end:
                    raise ObservationStopped('deadline')

            rows, report = query(conn, METRIC_SCOPE, None, scope_deadline)
            emit('metric_scope_snapshot', epoch=report['started_epoch'], query=report,
                 source_stage_epoch=stamped, evidence=metric_scope_evidence(rows[0][0]), statement_timeout_ms=350,
                 lock_timeout_ms=100,
                 limitation='Triggered by a fresh matching stage_sample; catalog-only snapshot. '
                            'Same limits and attribution caveats as metric_scope mode.')
            queries += 1
        except Exception as error:
            emit('metric_follow_error', epoch=time.time(), error_type=type(error).__name__,
                 sqlstate=getattr(error, 'pgcode', None),
                 reason='Triggered read-only snapshot failed; sensitive text omitted; '
                        'this stage is not retried; next eligible new stage may be observed')
        finally:
            if conn is not None:
                conn.close()

    try:
        verify()
        with path.open('r', encoding='utf-8') as source:
            source.seek(0, os.SEEK_END)
            position = source.tell()
            emit('metric_follow_start', epoch=time.time(), stage_log=str(path), pid=pid,
                 process_created_epoch=created, initial_offset=position,
                 heartbeat_seconds=30, minimum_query_interval_seconds=30,
                 poll_seconds=1, follow_process=follow, until_epoch=None if follow else until,
                 observer_rss_bytes=observer.memory_info().rss)
            while True:
                verify()
                current_size = path.stat().st_size
                if current_size < position:
                    source.seek(0)
                    position = 0
                line_start = position
                line = source.readline()
                if line:
                    if not line.endswith('\n'):
                        source.seek(line_start)
                        time.sleep(1)
                        continue
                    position = source.tell()
                    records += 1
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if isinstance(event, dict) and event.get('event') == 'stage_sample':
                        inspect_stage(event)
                else:
                    source.seek(position)
                    time.sleep(1)
                tick = time.monotonic()
                if tick-last_heartbeat >= 30:
                    emit('metric_follow_heartbeat', epoch=time.time(), records=records,
                         queries=queries, offset=position,
                         observer_rss_bytes=observer.memory_info().rss)
                    last_heartbeat = tick
    except ObservationStopped as stop:
        reason = str(stop)
    finally:
        kernel32.CloseHandle(mutex)
        emit('metric_follow_stop', epoch=time.time(), reason=reason, records=records,
             queries=queries)


def lock_evidence(conn, rows, check_deadline):
    waiters = [row[0] for row in rows if row[2] == 'Lock'][:32]
    if not waiters:
        return {'status': 'no_lock_wait', 'waiters': []}
    check_deadline()
    started, tick = time.time(), time.monotonic()
    try:
        with conn.cursor() as cursor:
            cursor.execute(LOCK_EVIDENCE, (waiters, waiters))
            evidence = cursor.fetchall()
        report = {'status': 'ok', 'started_epoch': started, 'ended_epoch': time.time(),
                  'duration_ms': round((time.monotonic()-tick)*1000, 3), 'rows': len(evidence)}
    except ObservationStopped:
        raise
    except Exception as error:
        # Autocommit/read-only connection: a timeout rolls back only this SELECT.
        return {'status': 'failed', 'started_epoch': started, 'ended_epoch': time.time(),
                'duration_ms': round((time.monotonic()-tick)*1000, 3),
                'error_type': type(error).__name__, 'sqlstate': getattr(error, 'pgcode', None),
                'waiters': [], 'requested_backends': waiters}
    return {'status': 'ok', 'query': report,
            'waiters': [dict(backend=backend, blocker_count=count, blockers=blockers,
                             blockers_truncated=count > 8, pending_locks=locks)
                        for backend, count, blockers, locks in evidence],
            'limitation': 'Later than the activity sample; blockers may change or exit. '
                          'At most 32 waiters, 8 blockers per waiter and 128 pending locks '
                          '(4 per waiter); pending locks are supplementary, not blocker pairings. '
                          'No lock rows does not prove absence; permissions may hide activity. '
                          'Application categories are labels, not verified job identity.'}


def snapshot(conn, symbols, minute, phase, check_deadline, observer):
    started, tick = time.time(), time.monotonic()
    results, reports = {}, {}
    try:
        for table, columns in COLUMNS.items():
            sql = ('SELECT symbol' + (', ' + ', '.join(columns) if columns else '')
                   + f' FROM public.{table} WHERE symbol = ANY(%s) '
                   'AND time = to_timestamp(%s) LIMIT 51')
            rows, report = query(conn, sql, (symbols, minute), check_deadline)
            results[table] = {row[0]: row[1:] for row in rows}
            reports[table] = dict(report, missing_symbols=[s for s in symbols if s not in results[table]],
                                  distinct_symbols=len(results[table]))
            if len(rows) > 50 or len(rows) != len(results[table]):
                reports[table]['status'] = 'unexpected_duplicate_or_excess_rows'
                raise ValueError('Unexpected row cardinality')
    except BaseException:
        emit('timing_snapshot_incomplete', started_epoch=started, ended_epoch=time.time(),
             minute=minute, phase=phase, queries=reports,
             unfinished_tables=[table for table in COLUMNS if table not in reports],
             duration_ms=round((time.monotonic()-tick)*1000, 3),
             observer_rss_bytes=observer.memory_info().rss)
        raise
    positive = [s for s in symbols if s in results['klines']
                and results['klines'][s][0] is not None and results['klines'][s][0] > 0]
    agg_missing = [s for s in positive if s not in results['aggtrades']]
    complete = (all(not reports[t]['missing_symbols'] for t in ('klines', 'depths', 'metrics'))
                and not agg_missing)
    emit('timing_snapshot', started_epoch=started, ended_epoch=time.time(), minute=minute,
         closed_epoch=minute+60, phase=phase, age_after_close_seconds=round(started-minute-60, 3),
         duration_ms=round((time.monotonic()-tick)*1000, 3), queries=reports,
         metric_null_symbols={field: [s for s in symbols if s in results['metrics']
                                     and results['metrics'][s][index] is None]
                              for index, field in enumerate(FIELDS)},
         agg_required_symbols=positive, agg_required_missing_symbols=agg_missing,
         complete=complete, observer_rss_bytes=observer.memory_info().rss)
    return complete


def process_sample(process, created):
    """Best-effort process counters only; failures never escape into DB sampling."""
    started, tick = time.time(), time.monotonic()
    result = {'started_epoch': started, 'root_pid': process.pid,
              'root_created_epoch': created, 'members': [], 'errors': []}
    fields = ('rss_bytes', 'private_bytes', 'peak_wset_bytes', 'threads',
              'cpu_user_seconds', 'cpu_system_seconds', 'cpu_total_seconds')
    totals = dict.fromkeys(fields, 0)
    samples = dict.fromkeys(fields, 0)

    def error(pid, operation, exc):
        result['errors'].append({'pid': pid, 'operation': operation,
                                 'error_type': type(exc).__name__})

    try:
        # Never enumerate descendants of a reused MAIN PID.
        if abs(process.create_time()-created) > 0.01:
            result['errors'].append({'pid': process.pid, 'operation': 'identity',
                                     'error_type': 'ProcessIdentityChanged'})
            members = []
        else:
            members = [process]
            try:
                members.extend(process.children(recursive=True))
            except Exception as exc:
                error(process.pid, 'children', exc)
        seen = set()
        for member in members:
            if member.pid in seen:
                continue
            seen.add(member.pid)
            item = {'pid': member.pid, 'created_epoch': None, 'ppid': None,
                    **dict.fromkeys(fields)}
            result['members'].append(item)
            try:
                with member.oneshot():
                    for name, read in (('created_epoch', member.create_time),
                                       ('ppid', member.ppid), ('threads', member.num_threads)):
                        try:
                            item[name] = read()
                        except Exception as exc:
                            error(member.pid, name, exc)
                    try:
                        memory = member.memory_info()
                        item['rss_bytes'] = memory.rss
                        item['private_bytes'] = getattr(memory, 'private', None)
                        item['peak_wset_bytes'] = getattr(memory, 'peak_wset', None)
                    except Exception as exc:
                        error(member.pid, 'memory_info', exc)
                    try:
                        cpu = member.cpu_times()
                        item['cpu_user_seconds'] = cpu.user
                        item['cpu_system_seconds'] = cpu.system
                        item['cpu_total_seconds'] = cpu.user+cpu.system
                    except Exception as exc:
                        error(member.pid, 'cpu_times', exc)
            except Exception as exc:
                error(member.pid, 'oneshot', exc)
            for name in fields:
                if item[name] is not None:
                    totals[name] += item[name]
                    samples[name] += 1
    except Exception as exc:
        error(process.pid, 'process_sample', exc)
    result.update(ended_epoch=time.time(), duration_ms=round((time.monotonic()-tick)*1000, 3),
                  process_count=len(result['members']),
                  totals={name: totals[name] if samples[name] else None for name in fields},
                  contributing_processes=samples,
                  limitation='Sequential MAIN/descendant snapshot; exits or access errors may omit counters '
                             'or descendants. CPU is cumulative user+system seconds, not CPU percent. '
                             'Memory totals sum available process counters, including shared RSS pages; '
                             'sum of peak working sets is not a simultaneous tree peak. '
                             'Unsupported optional counters are null; totals may be partial.')
    return result


class LiveMultisymbolTiming(unittest.TestCase):
    def test_observe_database_timing(self):
        mode = os.environ.get('ATM_MULTI_TIMING')
        if mode == 'tcp':
            from live_tcp_observer import observe
            observe(emit)
            return
        if mode == 'metric_follow':
            metric_follow(emit)
            return
        if mode not in ('observe', 'stages', 'locks', 'metric_scope', 'metric_catalog'):
            self.skipTest('Explicit ATM_MULTI_TIMING required')
        conn = None
        reason = 'failed'
        cycles = snapshots = 0
        try:
            if mode == 'metric_catalog':
                metric_catalog(emit)
                cycles = 1
                reason = 'snapshot_complete'
                return
            if mode == 'metric_scope':
                conn = connect()
                end = time.monotonic()+2.0

                def scope_deadline():
                    if time.monotonic() >= end:
                        raise ObservationStopped('deadline')

                with conn.cursor() as cursor:
                    cursor.execute("SET jit = off")
                    cursor.execute("SET statement_timeout = '350ms'")
                    cursor.execute("SET lock_timeout = '100ms'")
                rows, report = query(conn, METRIC_SCOPE, None, scope_deadline)
                emit('metric_scope_snapshot', epoch=report['started_epoch'], query=report,
                     evidence=metric_scope_evidence(rows[0][0]), statement_timeout_ms=350, lock_timeout_ms=100,
                     limitation='Single catalog snapshot; at most 16 active metric leaders and 64 '
                                'detailed chunk relation locks. Lock summaries include all matched '
                                'relation locks for selected leaders and workers. Locks accumulate '
                                'through the transaction, not necessarily current-query scans or IO. '
                                'Chunk identities come from direct pg_inherits children of public.metrics; '
                                'At most 64 distinct granted write chunk ranges per leader are mapped '
                                'from catalogs. These are cumulative transaction locks, not exact '
                                'batch or actual written-time bounds. Workers may exit during sampling. '
                                'Below-buffer query capture plus a complete terminal time BETWEEN '
                                'permits epoch extraction; near-limit text is never parsed. '
                                'Permissions may hide writers; absent rows do not prove no writer. '
                                'Compressed and other relation access cannot be attributed; '
                                'Timescale chunk catalogs only; no market rows are read.')
                cycles = 1
                reason = 'snapshot_complete'
                return
            if mode == 'locks':
                conn = connect()
                end = time.monotonic()+2.0

                def lock_deadline():
                    if time.monotonic() >= end:
                        raise ObservationStopped('deadline')

                with conn.cursor() as cursor:
                    cursor.execute("SET statement_timeout = '350ms'")
                    cursor.execute("SET lock_timeout = '100ms'")
                rows, report = query(conn, STAGES, None, lock_deadline)
                locks = lock_evidence(conn, rows, lock_deadline)
                emit('stage_lock_snapshot', epoch=report['started_epoch'], query=report,
                     activity=[dict(backend=backend, kind=kind, wait_type=wait_type, wait=wait,
                                    statement_seconds=age, transaction_seconds=transaction)
                               for backend, kind, wait_type, wait, age, transaction in rows],
                     lock_evidence=locks)
                cycles = 1
                if locks['status'] == 'failed':
                    reason = 'lock_evidence_failed'
                    raise ValueError('Lock evidence snapshot failed')
                reason = 'snapshot_complete'
                return
            import psutil
            from test_live_multisymbol import valid_symbol
            symbols = os.environ['ATM_MULTI_SYMBOLS'].split(',')
            pid = int(os.environ['ATM_MULTI_PID'])
            created = float(os.environ['ATM_MULTI_CREATED'])
            port = int(os.environ['ATM_COLLECTION_PORT'])
            follow = os.environ.get('ATM_MULTI_FOLLOW') == '1'
            until = math.inf if follow else float(os.environ['ATM_MULTI_UNTIL'])
            now = time.time()
            if (len(symbols) != 50 or len(set(symbols)) != 50 or not all(map(valid_symbol, symbols))
                    or pid <= 0 or not math.isfinite(created) or created <= 0
                    or not 1 <= port <= 65535 or (not follow and
                        (not math.isfinite(until) or not now < until <= now+86400))):
                raise ValueError('Invalid explicit observation bounds')
            process, observer = psutil.Process(pid), psutil.Process()
            monotonic_until = time.monotonic() + (until-now)

            def deadline():
                if time.time() >= until or time.monotonic() >= monotonic_until:
                    raise ObservationStopped('deadline')

            def verify():
                deadline()
                try:
                    if (not process.is_running() or abs(process.create_time()-created) > 0.01
                            or (follow and process.status() == psutil.STATUS_ZOMBIE)):
                        raise ObservationStopped('process_identity_changed')
                except psutil.NoSuchProcess:
                    raise ObservationStopped('process_exited') from None

            verify()
            conn = connect()
            deadline()
            with conn.cursor() as cursor:
                cursor.execute("SET statement_timeout = '350ms'")
                cursor.execute("SET lock_timeout = '100ms'")
            if mode == 'stages':
                reason = 'deadline'
                emit('stage_start', epoch=time.time(), until_epoch=None if follow else until,
                     follow_process=follow, pid=pid, process_created_epoch=created,
                     interval_seconds=INTERVAL, limitation='Sampled active sessions, not execution counts or commit times')
                while True:
                    verify()
                    tick = time.monotonic()
                    rows, report = query(conn, STAGES, None, deadline)
                    locks = lock_evidence(conn, rows, deadline)
                    emit('stage_sample', epoch=report['started_epoch'], query=report,
                         lock_evidence=locks,
                         observer_rss_bytes=observer.memory_info().rss,
                         process_tree=process_sample(process, created),
                         activity=[dict(backend=backend, kind=kind, wait_type=wait_type, wait=wait,
                                        statement_seconds=age, transaction_seconds=transaction)
                                   for backend, kind, wait_type, wait, age, transaction in rows])
                    cycles += 1
                    time.sleep(max(0, min(tick+INTERVAL, monotonic_until)-time.monotonic()))
            emit('timing_start', epoch=time.time(), until_epoch=None if follow else until,
                 follow_process=follow, pid=pid,
                 process_created_epoch=created, symbols=symbols, interval_seconds=INTERVAL,
                 statement_timeout_ms=350, lock_timeout_ms=100,
                 observer_rss_bytes=observer.memory_info().rss,
                 limitation='Database-wide activity samples can miss short queries; four separate '
                            'autocommit table reads are not an atomic snapshot. NULL metrics do not '
                            'prevent row-visibility completion; missing data is not proof of loss.')
            minute, complete, previous_cycle = None, False, None
            target = time.monotonic()
            while True:
                verify()
                cycle_epoch, cycle_tick = time.time(), time.monotonic()
                gap = None if previous_cycle is None else cycle_tick-previous_cycle
                previous_cycle = cycle_tick
                rows, report = query(conn, ACTIVITY, None, deadline)
                emit('timing_activity', epoch=cycle_epoch, query=report,
                     cycle_gap_seconds=None if gap is None else round(gap, 3),
                     gap_over_interval_seconds=None if gap is None else round(max(0, gap-INTERVAL), 3),
                     activity=[{'kind': kind, 'wait_event_type': wait_type, 'wait_event': wait,
                                'size_query_overlap': bool(overlap), 'sessions': int(count),
                                'blockers': int(blockers)}
                               for kind, wait_type, wait, overlap, count, blockers in rows],
                     observer_rss_bytes=observer.memory_info().rss)
                current = int(time.time())//60*60-60
                if minute != current:
                    if minute is not None:
                        if not complete:
                            snapshot(conn, symbols, minute, 'rollover_final', deadline, observer)
                            snapshots += 1
                        if current > minute+60:
                            emit('timing_minute_gap', epoch=time.time(),
                                 first_unsampled_minute=minute+60,
                                 last_unsampled_minute=current-60,
                                 count=(current-minute)//60-1)
                        elif current < minute:
                            raise ObservationStopped('wall_clock_moved_backwards')
                    minute, complete = current, False
                if not complete:
                    complete = snapshot(conn, symbols, minute, 'poll', deadline, observer)
                    snapshots += 1
                cycles += 1
                target += INTERVAL
                # Never catch up by issuing a burst after a scheduling gap.
                if target < time.monotonic():
                    target = time.monotonic()+INTERVAL
                time.sleep(max(0, min(target-time.monotonic(), until-time.time(),
                                      monotonic_until-time.monotonic())))
        except ObservationStopped as stop:
            reason = str(stop)
        except Exception as error:
            emit('timing_error', epoch=time.time(), error_type=type(error).__name__,
                 sqlstate=getattr(error, 'pgcode', None),
                 reason='Input or read-only observation failed; sensitive text omitted; no retry')
            self.fail('Timing observation failed; see sanitized JSONL status')
        finally:
            if conn is not None:
                conn.close()
            emit('timing_stop', epoch=time.time(), reason=reason, cycles=cycles, snapshots=snapshots)
