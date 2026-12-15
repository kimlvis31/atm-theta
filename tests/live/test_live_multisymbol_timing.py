"""Explicit, bounded external DB observer; stdout JSONL only.

Run through tests/run_tests.py test_live_multisymbol_timing with
ATM_MULTI_TIMING=observe, ATM_MULTI_SYMBOLS (50 comma-separated symbols),
ATM_MULTI_PID, ATM_MULTI_CREATED, ATM_COLLECTION_PORT and ATM_MULTI_UNTIL
(absolute UTC epoch, at most 24 hours ahead). No collector/API calls or retries.
ATM_MULTI_TIMING=stages samples sanitized query categories only, without table reads.
ATM_MULTI_FOLLOW=1 removes the time limit and ATM_MULTI_UNTIL requirement,
while retaining PID/creation-time checks and stopping when that identity exits.
ATM_MULTI_TIMING=tcp independently observes Windows API-process external TCP/443
connections; requires ATM_MULTI_PID and ATM_MULTI_CREATED only. Runs until that
identity exits, or ATM_MULTI_TCP_SAMPLES positive successful/failed sample attempts.
"""
import math
import os
import time
import unittest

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
        if mode not in ('observe', 'stages'):
            self.skipTest('Explicit ATM_MULTI_TIMING required')
        conn = None
        reason = 'failed'
        cycles = snapshots = 0
        try:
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
                    emit('stage_sample', epoch=report['started_epoch'], query=report,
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
