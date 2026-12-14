"""Opt-in, read-only selection/24h observation; never starts a collector.

ATM_MULTI_MODE=select prints a selection only. monitor/snapshot require the previously
selected ATM_MULTI_SYMBOLS (exactly 50 comma-separated symbols) and an explicit
ATM_COLLECTION_PORT. Optional ATM_MULTI_PID observes only that process tree.
JSON lines go to stdout; no configuration or report files are written.
snapshot also requires ATM_MULTI_STARTED_AT (original test UTC epoch seconds).
Optional ATM_MULTI_RECENT_LOWER/UPPER select a bounded recent UTC minute window;
snapshot logs/process/disk always describe the current sampling time.
monitor ATM_MULTI_FOLLOW=1 requires ATM_MULTI_PID/ATM_MULTI_CREATED and follows
that identity without a time limit. Optional ATM_MULTI_STARTED_AT preserves the
original observation epoch; ATM_MULTI_RESOURCES_UNTIL emits only PID resources
until that epoch, then resumes normal one-minute DB/log/resource observation.
volume_before/volume_after require ATM_MULTI_CUTOFF (same UTC minute epoch),
and an externally quiesced database. summary is offline: ATM_MULTI_BEFORE,
ATM_MULTI_AFTER, ATM_MULTI_MONITOR paths; optional ATM_MULTI_ELAPSED seconds.
"""
import json
import math
import os
import shutil
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'sys/configs/live/core'
DURATION = 24 * 60 * 60
PERIOD = 60


def emit(event, **values):
    print(json.dumps({'event': event, **values}, ensure_ascii=True), flush=True)


def flags():
    data = json.loads((CONFIG / 'dmConfig_cSymbols.config').read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('symbol configuration must be an object')
    for symbol, value in data.items():
        if not isinstance(value, dict) or any(
                not isinstance(value.get(key, False), bool)
                for key in ('collectingStream', 'collectingHistorical')):
            raise ValueError('invalid collection flags')
    return {symbol: {key: value.get(key, False)
                     for key in ('collectingStream', 'collectingHistorical')}
            for symbol, value in data.items()}


def active(data, key):
    return {symbol for symbol, value in data.items() if value[key]}


def valid_symbol(symbol):
    return (isinstance(symbol, str) and 0 < len(symbol) <= 64 and
            all(not character.isspace() and character.isprintable() and character != ','
                for character in symbol))


def checkpoint(report):
    pending = missing = abnormal = inspected = 0
    anomalies, statuses, history = [], {}, {}
    for symbol, targets in report['recent'].items():
        for target, item in targets.items():
            if inspected >= 200:
                raise ValueError('checkpoint exceeds 200 symbol/type entries')
            inspected += 1
            counts = {name: len(item[name]) for name in
                      ('pending_minutes', 'missing_candidates', 'abnormal_candidates')}
            pending += counts['pending_minutes']
            missing += counts['missing_candidates']
            abnormal += counts['abnormal_candidates']
            if counts['missing_candidates'] or counts['abnormal_candidates']:
                anomalies.append({'symbol': symbol, 'target': target,
                                  'missing': counts['missing_candidates'],
                                  'abnormal': counts['abnormal_candidates']})
    for targets in report['history'].values():
        for target, item in targets.items():
            status = item['status']
            if status != 'observed':
                statuses[status] = statuses.get(status, 0) + 1
            aggregate = history.setdefault(target, {'available_seconds': 0, 'dummy_seconds': 0,
                                                    'available_samples': 0, 'dummy_samples': 0})
            for name in ('available', 'dummy'):
                value = item.get(name + '_seconds')
                if value is not None:
                    aggregate[name + '_seconds'] += value
                    aggregate[name + '_samples'] += 1
    return {'observed_at': report['observed_at'], 'inspected_symbol_types': inspected,
            'pending_minutes': pending, 'missing_candidates': missing,
            'abnormal_candidates': abnormal, 'anomalies': anomalies,
            'descriptor_abnormal_status_counts': statuses, 'history_descriptor_seconds': history,
            'limitation': 'Rolling candidates may overlap snapshots; descriptor seconds are not row counts.'}


class PhysicalVolumeSchedule:
    def __init__(self):
        self.failures = 0
        self.next_attempt = 0
        self.last_failure = None

    def poll(self, sample, clock=time.monotonic, epoch=time.time):
        beginning = clock()
        if beginning < self.next_attempt:
            return 'physical_volume_skipped', {
                'reason': 'failure_backoff; physical volume unavailable for this round',
                'query_attempted': False, 'query_elapsed_seconds': 0,
                'last_failure': self.last_failure,
                'next_attempt_at': epoch() + self.next_attempt - beginning}
        try:
            report = sample()
        except Exception as error:
            finished = clock()
            self.failures += 1
            delay = min(1800, 300 * 2 ** min(self.failures - 1, 3))
            self.next_attempt = finished + delay
            self.last_failure = {
                'error_type': type(error).__name__,
                'sqlstate': getattr(error, 'pgcode', None),
                'query_elapsed_seconds': finished - beginning}
            return 'component_error', {
                'component': 'physical_volume', **self.last_failure,
                'reason': 'physical volume sample unavailable; sensitive text omitted',
                'query_attempted': True, 'statement_timeout_ms': 10000,
                'consecutive_failures': self.failures, 'retry_after_seconds': delay,
                'next_attempt_at': epoch() + delay}
        self.failures = 0
        self.next_attempt = 0
        self.last_failure = None
        return 'physical_volume', {'report': report,
                                   'query_elapsed_seconds': clock() - beginning}


def log_sample(observer, now, initial):
    report = observer.poll(now)
    report['read_scope'] = ('initial_catch_up_since_test_start' if initial
                            else 'incremental_file_offsets')
    report['test_started_at'] = observer.started_at
    report['replay_possible'] = initial
    report['interval_semantics'] = (
        'Newly read file bytes since observer cursor; event timestamps may precede since. '
        'Initial catch-up may repeat an earlier observer; do not sum across restarts. '
        'Reported gaps remain unverified.')
    return report


class LiveMultisymbol(unittest.TestCase):
    def test_read_only_multisymbol(self):
        mode = os.environ.get('ATM_MULTI_MODE')
        if mode not in ('select', 'monitor', 'snapshot', 'volume_before', 'volume_after', 'summary', 'preflight'):
            self.skipTest('explicit ATM_MULTI_MODE required')
        if mode == 'preflight':
            import sqlite3
            try:
                path = ROOT / 'sys/data/live/core/tm/atmTheta_accounts.db'
                conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=5)
                try:
                    count = conn.execute('SELECT count(*) FROM accountDescriptions').fetchone()[0]
                finally:
                    conn.close()
                if type(count) is not int or count != 0:
                    emit('preflight', safe_to_proceed=False,
                         reason='accountDescriptions must contain exactly zero accounts')
                    self.fail('preflight blocked: accountDescriptions is not empty')
                emit('preflight', safe_to_proceed=True, account_count=0,
                     limitation='Read-only account-count gate only; no collector or trading started.')
            except self.failureException:
                raise
            except Exception as error:
                emit('preflight', safe_to_proceed=False, error_type=type(error).__name__,
                     reason='account count unavailable; fail closed')
                self.fail(f'preflight blocked: {type(error).__name__}')
            return
        if mode == 'summary':
            from multisymbol_summary import summarize
            try:
                measured = os.environ.get('ATM_MULTI_ELAPSED')
                measured = None if measured is None else float(measured)
                if measured is not None and (not math.isfinite(measured) or measured <= 0):
                    raise ValueError('positive finite elapsed seconds required')
                report = summarize(Path(os.environ['ATM_MULTI_BEFORE']),
                                   Path(os.environ['ATM_MULTI_AFTER']),
                                   Path(os.environ['ATM_MULTI_MONITOR']), measured)
                emit('summary', report=report)
            except Exception as error:
                emit('summary_error', error_type=type(error).__name__,
                     reason='offline evidence validation failed; no DB access')
                self.fail(f'offline summary failed: {type(error).__name__}')
            return
        try:
            port = int(os.environ['ATM_COLLECTION_PORT'])
            if not 1 <= port <= 65535:
                raise ValueError()
            config = json.loads((CONFIG / 'dmConfig.config').read_text(encoding='utf-8'))
            import psycopg2
        except Exception as error:
            self.fail(f'local DB input/configuration error: {type(error).__name__}')

        def connect():
            conn = psycopg2.connect(
                host='127.0.0.1', port=port, dbname=config['pg_dbName'],
                user=config.get('pg_readUser', config['pg_user']),
                password=config.get('pg_readPassword', config['pg_password']),
                connect_timeout=5,
                options='-c default_transaction_read_only=on -c statement_timeout=10000')
            try:
                conn.set_session(readonly=True, autocommit=True)
            except Exception:
                conn.close()
                raise
            return conn

        if mode == 'select':
            from multisymbol_selection import select_symbols
            try:
                conn = connect()
                try:
                    selected = select_symbols(conn)
                finally:
                    conn.close()
                self.assertEqual(len(selected), 50)
                self.assertEqual(len({row[0] for row in selected}), 50)
                self.assertEqual(selected, sorted(selected, key=lambda row: (row[1], row[0])))
                previous = flags()
                target = {row[0] for row in selected}
                for rank, (symbol, first) in enumerate(selected, 1):
                    emit('selection', rank=rank, symbol=symbol, first_epoch_seconds=first,
                         first_utc=datetime.fromtimestamp(first, timezone.utc).isoformat())
                emit('selection_summary', symbols=[row[0] for row in selected],
                     restore_flags=previous,
                     differences={key: {'enable': sorted(target - active(previous, key)),
                                        'disable': sorted(active(previous, key) - target)}
                                  for key in ('collectingStream', 'collectingHistorical')},
                     limitation='Selection only; no collector or configuration changes.')
            except Exception as error:
                message = str(error)
                safe = isinstance(error, (ValueError, RuntimeError)) and message.startswith(
                    ('exchangeInfo ', 'Cannot determine first-Kline ranking:',
                     'descriptors returned an unexpected symbol:'))
                emit('selection_error', error_type=type(error).__name__,
                     reason=message if safe else 'selection/configuration query failed; sensitive text omitted')
                self.fail(f'selection failed: {type(error).__name__}; see selection_error')
            return

        symbols = os.environ.get('ATM_MULTI_SYMBOLS', '').split(',')
        self.assertTrue(len(symbols) == 50 and len(set(symbols)) == 50 and
                        all(valid_symbol(symbol) for symbol in symbols),
                        'ATM_MULTI_SYMBOLS must contain exactly 50 unique explicit symbols')
        target = set(symbols)
        if mode in ('volume_before', 'volume_after'):
            from multisymbol_volume import iter_volume
            phase = mode.split('_', 1)[1]
            try:
                cutoff = int(os.environ['ATM_MULTI_CUTOFF'])
                self.assertTrue(0 < cutoff <= int(time.time()) and cutoff % 60 == 0,
                                'cutoff must be a past/current UTC minute boundary')
                beginning = time.monotonic()
                emit('volume_start', phase=phase, symbols=symbols, cutoff=cutoff,
                     started_at=time.time(), limitation='Externally quiesced DB required; '
                     'caller must preserve same ordered symbols and cutoff for both phases. '
                     'First-Kline ranking is evidenced by separate select output only.')
                conn = connect()
                try:
                    for row in iter_volume(conn, symbols, cutoff):
                        emit('volume_item', **row)
                finally:
                    conn.close()
                emit('volume_complete', phase=phase, symbols=symbols, cutoff=cutoff,
                     elapsed_seconds=time.monotonic()-beginning, completed_at=time.time())
            except Exception as error:
                emit('volume_error', phase=phase, error_type=type(error).__name__,
                     reason='volume query/input failed; incomplete output must not be treated as zero')
                self.fail(f'volume measurement failed: {type(error).__name__}')
            return
        from multisymbol_observation import observe
        follow = mode == 'monitor' and os.environ.get('ATM_MULTI_FOLLOW') == '1'
        resources_until = 0
        process = None
        if os.environ.get('ATM_MULTI_PID'):
            try:
                import psutil
                process = psutil.Process(int(os.environ['ATM_MULTI_PID']))
                identity = process.create_time()
                if follow:
                    expected = float(os.environ['ATM_MULTI_CREATED'])
                    if not math.isfinite(expected) or abs(identity-expected) > .01:
                        raise ValueError('explicit process creation time mismatch')
            except Exception as error:
                self.fail(f'explicit process input failed: {type(error).__name__}')
        if follow:
            self.assertIsNotNone(process, 'follow requires ATM_MULTI_PID and ATM_MULTI_CREATED')
            resources_until = float(os.environ.get('ATM_MULTI_RESOURCES_UNTIL', '0'))
            self.assertTrue(math.isfinite(resources_until) and resources_until >= 0)

        def followed_process_stopped():
            if not follow:
                return False
            try:
                return (not process.is_running() or process.create_time() != identity
                        or process.status() == psutil.STATUS_ZOMBIE)
            except psutil.NoSuchProcess:
                return True

        def resources():
            result = {}
            location = config.get('pg_directory')
            if location:
                try:
                    usage = shutil.disk_usage(location)
                    result['configured_data_disk'] = dict(zip(('total', 'used', 'free'), usage))
                except OSError as error:
                    result['configured_data_disk_error'] = type(error).__name__
            else:
                result['configured_data_disk_error'] = 'pg_directory missing'
            if process is not None:
                if not process.is_running() or process.create_time() != identity:
                    raise RuntimeError('explicit PID identity changed')
                rss = threads = 0
                details = []
                members = [process] + process.children(recursive=True)
                for member in members:
                    member_rss = member.memory_info().rss
                    member_threads = member.num_threads()
                    rss += member_rss
                    threads += member_threads
                    details.append({'pid': member.pid, 'rss_bytes': member_rss,
                                    'threads': member_threads})
                result['process_tree'] = {'rss_bytes': rss, 'threads': threads,
                                          'processes': len(members), 'members': details}
            return result

        physical_previous = None

        def physical_volume():
            nonlocal physical_previous
            conn = connect()
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT names.name, sizes.table_bytes, sizes.index_bytes, "
                                "sizes.toast_bytes, sizes.total_bytes FROM "
                                "(VALUES ('klines'), ('depths'), ('aggtrades'), ('metrics')) names(name) "
                                "CROSS JOIN LATERAL public.hypertable_detailed_size("
                                "('public.' || names.name)::regclass) sizes")
                    rows = cur.fetchall()
            finally:
                conn.close()
            measured_at = time.monotonic()
            totals = {}
            for table, table_bytes, index_bytes, toast_bytes, total_bytes in rows:
                values = (table_bytes, index_bytes, toast_bytes, total_bytes)
                if any(value is None or int(value) < 0 for value in values):
                    raise ValueError('physical size unavailable')
                if table not in totals:
                    totals[table] = dict.fromkeys(('table_bytes', 'index_bytes', 'toast_bytes', 'total_bytes'), 0)
                for key, value in zip(totals[table], values):
                    totals[table][key] += int(value)
            if set(totals) != {'klines', 'depths', 'aggtrades', 'metrics'}:
                raise ValueError('physical size table coverage incomplete')
            delta = None
            interval = None
            if physical_previous is not None:
                previous_at, previous = physical_previous
                interval = measured_at - previous_at
                delta = {table: {key: (value-previous[table][key])/1_000_000/interval
                                  for key, value in values.items()}
                         for table, values in totals.items()}
            physical_previous = (measured_at, totals)
            return {'tables': totals, 'decimal_MB_per_second': delta,
                    'interval_seconds': interval,
                    'limitation': 'Whole four tables, not selected 50 only; physical storage '
                                  'includes compression and unrelated work; decreases retained.'}

        started = int(time.time())
        recent = {}
        if mode == 'snapshot' or (follow and 'ATM_MULTI_STARTED_AT' in os.environ):
            try:
                started = int(os.environ['ATM_MULTI_STARTED_AT'])
                self.assertTrue(0 < started <= int(time.time()))
                for variable, key in (('ATM_MULTI_RECENT_LOWER', 'recent_lower'),
                                      ('ATM_MULTI_RECENT_UPPER', 'recent_upper')):
                    if variable in os.environ:
                        recent[key] = int(os.environ[variable])
                self.assertTrue(not recent or len(recent) == 2,
                                'recent lower/upper must be supplied together')
            except Exception as error:
                self.fail(f'snapshot time input error: {type(error).__name__}')
        from multisymbol_logs import LiveLogObserver
        log_observer = None if follow and time.time() < resources_until else LiveLogObserver(ROOT, started)
        initial_logs = True
        physical_schedule = PhysicalVolumeSchedule()
        beginning = time.monotonic()
        deadline = math.inf if follow else beginning + (0 if mode == 'snapshot' else DURATION)
        stop_reason = 'deadline'
        successes = failures = component_errors = configuration_errors = consecutive = missed = delayed = 0
        due = beginning
        emit('monitor_start', mode=mode, started_at=started, symbols=symbols,
             duration_seconds=None if follow else (0 if mode == 'snapshot' else DURATION),
             follow_process=follow, process_created_epoch=identity if process is not None else None,
             resources_only_until=resources_until if follow else None,
             limitation='Fixed input; read-only DB snapshots and disk/process samples only. '
                        'File flags do not prove running-core settings or end-to-end delivery. '
                        'No collection, trading, configuration changes or automatic recovery.')
        try:
            while True:
                if followed_process_stopped():
                    stop_reason = 'process_exited_or_identity_changed'
                    break
                remaining = due - time.monotonic()
                if remaining > 0:
                    time.sleep(min(1, remaining))
                    continue
                entered = time.monotonic()
                if follow and time.time() < resources_until:
                    try:
                        emit('resources', sampled_at=int(time.time()), resources_only=True,
                             report=resources())
                    except Exception as error:
                        if followed_process_stopped():
                            stop_reason = 'process_exited_or_identity_changed'
                            break
                        component_errors += 1
                        emit('component_error', component='resources', error_type=type(error).__name__,
                             reason='process sample unavailable; sensitive text omitted')
                    due = entered + PERIOD
                    continue
                if log_observer is None:
                    log_observer = LiveLogObserver(ROOT, started)
                    emit('monitor_full_observation_started', sampled_at=int(time.time()))
                final = entered >= deadline
                lag = max(0, entered - due)
                delayed += int(lag >= 1)
                try:
                    current = flags()
                    if any(active(current, key) != target
                           for key in ('collectingStream', 'collectingHistorical')):
                        emit('collection_flags_mismatch', expected=sorted(target),
                             active={key: sorted(active(current, key)) for key in
                                     ('collectingStream', 'collectingHistorical')})
                        configuration_errors += 1
                    conn = connect()
                    try:
                        observed_at = int(time.time())
                        report = observe(conn, symbols, started, observed_at, **recent)
                    finally:
                        conn.close()
                    try:
                        emit('checkpoint', elapsed_seconds=entered-beginning,
                             **checkpoint(report))
                    except Exception as error:
                        component_errors += 1
                        emit('checkpoint_error', observed_at=observed_at,
                             error_type=type(error).__name__, reason='raw observation follows')
                    emit('observation', final=final, elapsed_seconds=entered-beginning,
                         observed_at=observed_at, delay_seconds=lag, report=report)
                    successes += 1
                    consecutive = 0
                except Exception as error:
                    failures += 1
                    consecutive += 1
                    emit('observation_error', final=final, error_type=type(error).__name__,
                         reason=('active flags mismatch or malformed configuration'
                                 if isinstance(error, ValueError) else
                                 'DB/helper/resource failure; sensitive exception text omitted'),
                         consecutive_failures=consecutive, elapsed_seconds=time.monotonic()-beginning)
                physical_event, physical_values = physical_schedule.poll(physical_volume)
                if physical_event == 'component_error':
                    component_errors += 1
                emit(physical_event, sampled_at=int(time.time()), **physical_values)
                for component, sample in (('resources', resources),
                                          ('logs', lambda: log_sample(log_observer, time.time(), initial_logs))):
                    try:
                        emit(component, sampled_at=int(time.time()), report=sample())
                        if component == 'logs':
                            initial_logs = False
                    except Exception as error:
                        if follow and component == 'resources' and followed_process_stopped():
                            stop_reason = 'process_exited_or_identity_changed'
                            break
                        component_errors += 1
                        emit('component_error', component=component,
                             error_type=type(error).__name__,
                             reason=('explicit PID exited or identity changed'
                                     if component == 'resources' and isinstance(error, RuntimeError)
                                     else 'sample unavailable; sensitive exception text omitted'))
                if followed_process_stopped():
                    stop_reason = 'process_exited_or_identity_changed'
                    break
                if consecutive >= 3:
                    emit('consecutive_observation_failures', count=consecutive,
                         action='continue at most once per minute; collector unchanged')
                if final:
                    break
                next_due = due + PERIOD
                finished = time.monotonic()
                if next_due < finished:
                    skipped = int((finished-next_due)//PERIOD) + 1
                    missed += skipped
                    next_due += skipped * PERIOD
                due = min(next_due, deadline)
        finally:
            elapsed = time.monotonic() - beginning
            emit('monitor_summary', elapsed_seconds=elapsed, completed_at=time.time(),
                 follow_process=follow, stop_reason=stop_reason,
                 completed_24h=elapsed >= DURATION,
                 successful_rounds=successes, failed_rounds=failures,
                 component_errors=component_errors, configuration_errors=configuration_errors,
                 delayed_rounds=delayed, missed_scheduled_rounds=missed,
                 consecutive_db_failures=consecutive,
                 limitation='Missing samples and DB candidates are not proof of normal collection.')
        self.assertEqual(failures, 0, 'observation failures reported above')
        self.assertEqual(component_errors, 0, 'resource/log sample failures reported above')
        self.assertEqual(configuration_errors, 0, 'collection flag mismatches reported above')
        if mode == 'monitor' and not follow:
            self.assertGreaterEqual(elapsed, DURATION, '24h observation incomplete')


@unittest.skipIf(bool(os.environ.get('ATM_MULTI_MODE')),
                 'mock checks excluded from explicit live operation')
class ObservationDiagnostics(unittest.TestCase):
    def test_physical_failure_backoff_and_recovery(self):
        from unittest.mock import Mock
        schedule = PhysicalVolumeSchedule()
        class QueryCanceled(Exception):
            pgcode = '57014'
        sample = Mock(side_effect=QueryCanceled())
        clock = Mock(side_effect=[100, 110])
        event, values = schedule.poll(sample, clock, lambda: 1000)
        self.assertEqual(event, 'component_error')
        self.assertEqual(values['sqlstate'], '57014')
        self.assertEqual(values['query_elapsed_seconds'], 10)
        self.assertEqual(values['retry_after_seconds'], 300)
        self.assertEqual(values['next_attempt_at'], 1300)
        event, values = schedule.poll(sample, lambda: 170, lambda: 1060)
        self.assertEqual(event, 'physical_volume_skipped')
        self.assertFalse(values['query_attempted'])
        self.assertEqual(values['query_elapsed_seconds'], 0)
        self.assertEqual(values['next_attempt_at'], 1300)
        self.assertEqual(sample.call_count, 1)
        for delay in (600, 1200, 1800, 1800):
            due = schedule.next_attempt
            _, values = schedule.poll(sample, lambda: due, lambda: 2000)
            self.assertEqual(values['retry_after_seconds'], delay)
        # The scheduler passes measured intervals and negative storage deltas unchanged.
        report = {'interval_seconds': 3910, 'decimal_MB_per_second': {'klines': -1}}
        due = schedule.next_attempt
        event, values = schedule.poll(lambda: report, lambda: due, lambda: 3000)
        self.assertEqual(event, 'physical_volume')
        self.assertIs(values['report'], report)
        self.assertEqual(schedule.failures, 0)
        self.assertEqual(schedule.next_attempt, 0)

    def test_initial_log_scope_preserves_test_epoch(self):
        from unittest.mock import Mock
        observer = Mock()
        observer.started_at = 100
        observer.poll.side_effect = [
            {'since': 100, 'events': [{'timestamp': 120}], 'gaps': ['unverified']},
            {'since': 300, 'events': [], 'gaps': []}]
        first = log_sample(observer, 300, True)
        self.assertEqual(first['test_started_at'], 100)
        self.assertEqual(first['read_scope'], 'initial_catch_up_since_test_start')
        self.assertTrue(first['replay_possible'])
        self.assertEqual(first['events'][0]['timestamp'], 120)
        self.assertEqual(first['gaps'], ['unverified'])
        subsequent = log_sample(observer, 360, False)
        self.assertEqual(subsequent['read_scope'], 'incremental_file_offsets')
        self.assertFalse(subsequent['replay_possible'])
        self.assertEqual(observer.started_at, 100)
        self.assertEqual(observer.poll.call_args_list[0].args, (300,))
