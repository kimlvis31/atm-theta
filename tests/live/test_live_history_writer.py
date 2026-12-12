"""Opt-in isolated writer: production loop/IPC, no production DB writes.

ATM_DIAG_WRITER=1 ATM_WRITER_PORT=20000..65000 ATM_WRITER_PASSWORD=...
ATM_WRITER_ID=<32 lowercase hexadecimal characters>
Optional ATM_WRITER_DAYS=90 (30..730), ATM_WRITER_MARKERS=1 (1..10),
ATM_WRITER_DAY_INTERVAL_MS=0 (0..500), ATM_WRITER_TIMEOUT=180 (30..600).
Run: python tests/run_tests.py test_live_history_writer

The caller owns the approved ephemeral container. No files, Docker commands,
application entry points, exchange access, or permanent config writes occur.
"""

import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import inspect
import json
import linecache
import multiprocessing
import os
from pathlib import Path
import queue
import re
import sys
import textwrap
import threading
import time
import traceback
import unittest
import uuid

from test_live_history_pipeline import daily_chunks


def writer_producer(channels, chunks, markers, ready, stop, complete, counts,
                    markerSent, interval, timeout):
    """Real local IPC peer; original formatted handler and pause/continue roles."""
    from common.comm import ipc
    from live.core.exchange.binance_api import BinanceAPIManager
    assistant = ipc.IPCAssistant('BINANCEAPI', channels)
    api = BinanceAPIManager.__new__(BinanceAPIManager)
    api.ipcA = assistant
    api._BinanceAPIManager__binance_visionExecutor = None
    api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
    requests = deque()

    def fetch(requester, requestID, symbol, target, fetchTargetRanges):
        if requester != 'DATAMANAGER' or symbol != 'BTCUSDT' or target != 'kline':
            raise ValueError('Unexpected isolated fetch request')
        if requests or counts[0]:
            raise ValueError('Unexpected duplicate isolated fetch request')
        requests.append([requestID, 0])

    def marker(index):
        with markerSent.get_lock():
            markerSent[index] = time.perf_counter_ns()
        assistant.sendFAR('DATAMANAGER', 'onKlineStreamReceival',
                          {'symbol': 'BTCUSDT', 'kline': markers[index]})

    def observe_pause(frame, event, arg):
        if event == 'call' and frame.f_locals.get('requester') == 'DATAMANAGER':
            name = frame.f_code.co_name
            if name in ('__far_pauseMarketDataFetch', '__far_continueMarketDataFetch'):
                with counts.get_lock():
                    counts[2 if name == '__far_pauseMarketDataFetch' else 3] += 1

    try:
        assistant.addFARHandler('fetchData', fetch, executionThread=ipc._THREADTYPE_MT, immediateResponse=False)
        for functionID, handler in (
                ('pauseMarketDataFetch', api._BinanceAPIManager__far_pauseMarketDataFetch),
                ('continueMarketDataFetch', api._BinanceAPIManager__far_continueMarketDataFetch)):
            assistant.addFARHandler(functionID, handler, executionThread=ipc._THREADTYPE_MT,
                                    immediateResponse=False)
        ready.set()
        marker(0)  # Original Worker discovers its stream boundary and dispatches history.
        nextMarker, nextSend = 1, 0.0
        deadline = time.monotonic() + timeout
        sys.setprofile(observe_pause)
        while not stop.is_set() and time.monotonic() < deadline:
            assistant.processFARs()
            paused = api._BinanceAPIManager__binance_fetchRequests_dmCausePause
            if requests and not paused and time.monotonic() >= nextSend:
                requestID, index = requests[0]
                task = {'status': 'formatted', 'fetchTarget': (None, []), 'data': [chunks[index]]}
                api._BinanceAPIManager__handleFetchTask_VISION_kline(
                    'BTCUSDT', 'dm', task, index == len(chunks)-1, requestID)
                if task['status'] == 'complete':
                    with counts.get_lock():
                        counts[0] += len(chunks[index])
                        counts[1] += 1
                    requests[0][1] += 1
                    nextSend = time.monotonic() + interval
                    while nextMarker < len(markers) and index + 1 >= len(chunks)*nextMarker/len(markers):
                        marker(nextMarker)
                        nextMarker += 1
                    if index + 1 == len(chunks):
                        requests.popleft()
                        complete.set()
            stop.wait(0.001)
    finally:
        sys.setprofile(None)
        assistant.terminate()
        for channel in channels.values():
            channel.cancel_join_thread()
            channel.close()


def source_input(days, markerCount):
    """Only SELECTs against the explicitly fixed production port 10000."""
    import psycopg2
    from live.core.market_data import market
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / 'sys/configs/live/core/dmConfig.config').read_text(encoding='utf-8'))
    conn = psycopg2.connect(host='127.0.0.1', port=10000, dbname=config['pg_dbName'],
                            user=config['pg_user'], password=config['pg_password'], connect_timeout=5,
                            options='-c default_transaction_read_only=on -c statement_timeout=15000')
    try:
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor() as cur:
            cur.execute('SELECT t_open FROM klines WHERE symbol=%s AND ktype=%s '
                        'ORDER BY time DESC LIMIT 1', ('BTCUSDT', market.FORMATTEDDATATYPE_FETCHED))
            last = cur.fetchone()
            if not last:
                raise ValueError('No fetched source input')
            upper = int(last[0]) + 60
            columns = 't_open,t_close,p_open,p_high,p_low,p_close,ntrades,v,q,v_tb,q_tb'
            cur.execute(f'SELECT {columns} FROM klines WHERE symbol=%s AND ktype=%s '
                        'AND time >= %s AND time < %s ORDER BY time LIMIT %s',
                        ('BTCUSDT', market.FORMATTEDDATATYPE_FETCHED,
                         datetime.fromtimestamp(upper-days*86400, timezone.utc),
                         datetime.fromtimestamp(upper, timezone.utc), days*1440))
            data = cur.fetchall()
            cur.execute(f'SELECT {columns} FROM klines WHERE symbol=%s AND ktype=%s '
                        'AND time >= %s ORDER BY time LIMIT %s',
                        ('BTCUSDT', market.FORMATTEDDATATYPE_STREAMED,
                         datetime.fromtimestamp(upper, timezone.utc), markerCount))
            streamed = cur.fetchall()
        if not data or len(streamed) != markerCount:
            raise ValueError('Insufficient actual history or later actual stream markers')
        if not all(all(value is not None for value in row) for row in data + streamed):
            raise ValueError('Source input contains NULL')
        if any(streamed[index][0] != streamed[0][0]+60*index for index in range(markerCount)):
            raise ValueError('Actual source markers are not consecutive minutes')
        history = [tuple(row)+(True, market.FORMATTEDDATATYPE_FETCHED) for row in data]
        markers = [tuple(row)+(True, market.FORMATTEDDATATYPE_STREAMED) for row in streamed]
        return daily_chunks(history), markers
    finally:
        conn.close()


def guard(conn, probeID):
    with conn.cursor() as cur:
        cur.execute("SELECT current_database(),current_user,current_setting('atm.probe_id',true)")
        if cur.fetchone() != ('atm_pressure_lab', 'atm_probe', probeID):
            raise ValueError('Isolated writer database identity mismatch')
    conn.rollback()


def initialize_schema(conn, schema):
    """Extract original literal table/hypertable/index/policy DDL; no file path."""
    from psycopg2 import sql
    from live.core.market_data import market
    tree = ast.parse(textwrap.dedent(inspect.getsource(market.Worker._Worker__th_initialDBRead)))
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == 'tableName']
    if len(loops) != 1:
        raise ValueError('Original DDL loop changed; review required')
    calls = [node for node in ast.walk(loops[0]) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == 'execute'
             and isinstance(node.func.value, ast.Name) and node.func.value.id == 'pgCursor']
    statements = []
    for call in sorted(calls, key=lambda node: node.lineno):
        if len(call.args) != 1 or not isinstance(call.args[0], ast.Constant) or not isinstance(call.args[0].value, str):
            raise ValueError('Original DDL is no longer a literal; review required')
        statements.append(call.args[0].value)
    if sum(statement.lstrip().upper().startswith('CREATE TABLE ') for statement in statements) != 5:
        raise ValueError('Original five-table DDL extraction failed')
    with conn.cursor() as cur:
        cur.execute('CREATE EXTENSION IF NOT EXISTS timescaledb SCHEMA public')
        cur.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
        cur.execute(sql.SQL('SET search_path TO {},public').format(sql.Identifier(schema)))
        for statement in statements:
            cur.execute(statement)
    conn.commit()


def prepare_worker(assistant, pool, chunks):
    """Data/connection state only; all dispatch, periodic and SQL methods are original."""
    from live.core.market_data import market
    worker = market.Worker.__new__(market.Worker)
    targets = ('kline', 'depth', 'aggTrade', 'metric')
    requests = {'pending': {target: set() for target in targets},
                'active': {target: {} for target in targets}, 'pauseRequested': False,
                'validBufferLength': 0, 'lastProcessTime_ns': None}
    state = {'collecting': (True, True), '_subscribers': set()}
    for target in targets:
        state[f'{target}_firstOpenTS'] = chunks[0][0][0] if target == 'kline' else None
        state[f'{target}s_availableRanges'] = None
        state[f'{target}s_dummyRanges'] = None
        state[f'_stream_{target}s'] = {f'{target}s': [], 'ranges': [], 'firstOpenTS': None, 'lastOpenTS': None}
        for kind in ('fill', 'refetch', 'import'):
            state[f'_fetch_{target}s_{kind}'] = {'data': [], 'availableRanges': None, 'dummyRanges': None}
    status = {'lastFetched': None, 'estimatedTimeOfCompletion': None}
    for target in targets:
        status[f'remainingRanges_{target}'] = None
        status[f'fetchSpeed_{target}'] = None
    fields = {'ipcA': assistant, 'dmConfig': {'print_Error': True, 'print_Warning': True, 'print_Update': False},
              'marketData': {'BTCUSDT': state}, 'fetchRequests': requests, 'fetchStatus': status,
              'taskQueue': queue.Queue(), 'taskQueue_priority': queue.Queue(),
              'taskPool': ThreadPoolExecutor(max_workers=1), 'pgPool': pool,
              'periodicProcess_lastRun_ns': 0, 'periodicProcess_lastStreamDataSaved_s': 0}
    for name, value in fields.items():
        setattr(worker, '_Worker__'+name, value)
    conn = pool.getconn()
    conn.autocommit = False
    worker._Worker__pgConn_write = conn
    worker._Worker__pgCursor_write = conn.cursor()
    worker._Worker__taskHandlers = {
        'saveDataFetchResult': worker._Worker__th_saveDataFetchResult,
        'onDataStreamReceival': worker._Worker__th_onDataStreamReceival}
    worker._Worker__periodicProcesses = {
        'saveStreamedData': worker._Worker__pp_saveStreamedData,
        'saveFetchedData': worker._Worker__pp_saveFetchedData,
        'sendFetchRequests': worker._Worker__pp_sendFetchRequests}
    worker._Worker__wThread = threading.Thread(target=worker._Worker__processLoop, daemon=True)
    return worker


class IsolatedHistoryWriterTests(unittest.TestCase):
    def test_isolated_original_writer(self):
        if os.environ.get('ATM_DIAG_WRITER') != '1':
            self.skipTest('Requires explicit approved isolated writer environment')
        from common.comm import ipc
        from live.core.market_data import market
        import psycopg2
        from psycopg2.pool import ThreadedConnectionPool
        import psutil
        try:
            port = int(os.environ['ATM_WRITER_PORT'])
            probeID = os.environ['ATM_WRITER_ID']
            password = os.environ['ATM_WRITER_PASSWORD']
            days = int(os.environ.get('ATM_WRITER_DAYS', '90'))
            markerCount = int(os.environ.get('ATM_WRITER_MARKERS', '1'))
            interval = int(os.environ.get('ATM_WRITER_DAY_INTERVAL_MS', '0'))/1000
            timeout = int(os.environ.get('ATM_WRITER_TIMEOUT', '180'))
        except (KeyError, ValueError):
            self.fail('Missing/invalid explicit isolated writer environment; details suppressed')
        self.assertTrue(20000 <= port <= 65000 and port != 10000)
        self.assertTrue(re.fullmatch('[0-9a-f]{32}', probeID) is not None)
        self.assertTrue(password and 30 <= days <= 730 and 1 <= markerCount <= 10
                        and 0 <= interval <= .5 and 30 <= timeout <= 600)
        schema = 'probe_'+uuid.uuid4().hex
        options = f'-c statement_timeout=15000 -c lock_timeout=3000 -c search_path={schema},public'
        settings = dict(host='127.0.0.1', port=port, dbname='atm_pressure_lab', user='atm_probe',
                        password=password, connect_timeout=5, options=options)
        check = observer = pool = worker = producer = None
        assistants, channels = [], {}
        stop = None
        traceLock = threading.Lock()
        timings, markersTrace, busy = {}, {}, [0, 0]
        active = {}
        stage = 'writer_preflight_connect'

        def profile(frame, event, arg):
            name = frame.f_code.co_name
            if name in ('__far_onKlineStreamReceival', '__th_onDataStreamReceival') and event == 'call':
                row = frame.f_locals.get('kline') if name.startswith('__far_') else frame.f_locals['task']['params']['streamedData']
                with traceLock:
                    markersTrace.setdefault(row[0], {})['callback' if name.startswith('__far_') else 'handler'] = time.perf_counter_ns()
            if name in ('__pp_saveStreamedData', '__pp_saveFetchedData', '__th_saveDataFetchResult', '__checkDBBusy'):
                if event == 'call':
                    active[id(frame)] = time.perf_counter()
                elif event == 'return' and id(frame) in active:
                    elapsed = time.perf_counter()-active.pop(id(frame))
                    with traceLock:
                        values = timings.setdefault(name, [0, 0.0, 0.0])
                        values[0] += 1
                        values[1] += elapsed
                        values[2] = max(values[2], elapsed)
                        if name == '__checkDBBusy':
                            busy[0] += 1
                            busy[1] += bool(arg)
            # Observe actual psycopg C-call stages without replacing cursor/SQL.
            if event in ('c_call', 'c_return', 'c_exception') and getattr(arg, '__name__', '') in ('execute', 'executemany', 'commit', 'rollback'):
                owner = getattr(arg, '__self__', None)
                if owner is not None and type(owner).__module__.startswith('psycopg2'):
                    key = (threading.get_ident(), id(owner), arg.__name__)
                    if event == 'c_call':
                        caller = frame
                        while caller is not None and caller.f_code.co_name not in (
                                '__pp_saveStreamedData', '__pp_saveFetchedData', '__checkDBBusy'):
                            caller = caller.f_back
                        phase = caller.f_code.co_name if caller is not None else 'other'
                        if caller is not None:
                            line = linecache.getline(caller.f_code.co_filename, caller.f_lineno)
                            if 'batch_decompress_query' in line:
                                phase += '_decompress_batch'
                            elif 'compress_chunk' in line:
                                phase += '_recompress'
                            elif 'execute_values' in line:
                                phase += '_upsert'
                            elif 'executemany' in line:
                                phase += '_descriptor_ranges'
                        active[key] = (time.perf_counter(), 'PG_'+phase+'_'+arg.__name__)
                    elif key in active:
                        started, phase = active.pop(key)
                        elapsed = time.perf_counter()-started
                        with traceLock:
                            values = timings.setdefault(phase, [0, 0.0, 0.0])
                            values[0] += 1
                            values[1] += elapsed
                            values[2] = max(values[2], elapsed)

        try:
            check = psycopg2.connect(**settings)
            stage = 'writer_preflight_identity'
            guard(check, probeID)  # MUST precede any DDL/DML or Worker write connection.
            stage = 'production_SELECT_input'
            chunks, markers = source_input(days, markerCount)
            stage = 'isolated_schema_original_DDL'
            initialize_schema(check, schema)
            stage = 'isolated_descriptor_seed'
            with check.cursor() as cur:
                cur.execute('INSERT INTO descriptors(symbol,kline_firstopents) VALUES(%s,%s)',
                            ('BTCUSDT', chunks[0][0][0]))
            check.commit()
            check.close()
            check = None
            stage = 'isolated_pool_and_observer'
            pool = ThreadedConnectionPool(1, 2, **settings)
            observer = psycopg2.connect(**settings)
            guard(observer, probeID)
            observer.autocommit = True
            context = multiprocessing.get_context('spawn')
            channels = {name: context.Queue() for name in ('DATAMANAGER', 'BINANCEAPI', 'GUI')}
            ready, stop, complete = (context.Event() for _ in range(3))
            counts, sent = context.Array('q', 4), context.Array('q', markerCount)
            threading.setprofile(profile)
            dataIPC = ipc.IPCAssistant('DATAMANAGER', channels)
            assistants.append(dataIPC)
            guiIPC = ipc.IPCAssistant('GUI', channels)
            assistants.append(guiIPC)
            for notification in ('onFetchStatusUpdate', 'onCurrenciesUpdate'):
                guiIPC.addFARHandler(notification, lambda requester, **params: None,
                                     executionThread=ipc._THREADTYPE_AT, immediateResponse=True)
            worker = prepare_worker(dataIPC, pool, chunks)
            stage = 'isolated_Worker_connection_identity'
            guard(worker._Worker__pgConn_write, probeID)
            dataIPC.addFARHandler('onKlineStreamReceival', worker._Worker__far_onKlineStreamReceival,
                                  executionThread=ipc._THREADTYPE_AT, immediateResponse=False)
            stage = 'original_Worker_loop_and_producer'
            worker._Worker__wThread.start()
            threading.setprofile(None)
            producer = context.Process(target=writer_producer,
                                       args=(channels, chunks, markers, ready, stop, complete, counts,
                                             sent, interval, timeout))
            producer.start()
            deadline, began = time.monotonic()+timeout, time.perf_counter_ns()
            self.assertTrue(ready.wait(min(15, timeout)), 'Producer readiness timeout')
            mainProcess, childProcess = psutil.Process(), psutil.Process(producer.pid)
            rssBase = mainProcess.memory_info().rss
            peakRSS, peakChildRSS, peakTaskRows, peakBufferRows = rssBase, 0, 0, 0
            expected = sum(map(len, chunks))
            nextPoll, dbHistory, dbMarkers = 0.0, 0, set()
            while time.monotonic() < deadline:
                self.assertTrue(producer.is_alive(), 'Producer exited unexpectedly')
                self.assertTrue(worker._Worker__wThread.is_alive(), 'Original worker loop exited unexpectedly')
                dataIPC.processFARRs()  # Original MT affinity; no held callback mode.
                with worker._Worker__taskQueue.mutex:
                    queued = tuple(worker._Worker__taskQueue.queue)
                peakTaskRows = max(peakTaskRows, sum(len(task['params']['data']) for task in queued
                                                   if task and task['type'] == 'saveDataFetchResult'))
                peakBufferRows = max(peakBufferRows, worker._Worker__fetchRequests['validBufferLength'])
                peakRSS = max(peakRSS, mainProcess.memory_info().rss)
                peakChildRSS = max(peakChildRSS, childProcess.memory_info().rss)
                if time.monotonic() >= nextPoll:
                    stage = 'isolated_visibility_SELECT'
                    with observer.cursor() as cur:
                        cur.execute('SELECT ktype,count(*) FROM klines WHERE symbol=%s GROUP BY ktype', ('BTCUSDT',))
                        totals = dict(cur.fetchall())
                        dbHistory = totals.get(market.FORMATTEDDATATYPE_FETCHED, 0)
                        cur.execute('SELECT t_open FROM klines WHERE symbol=%s AND ktype=%s AND t_open=ANY(%s)',
                                    ('BTCUSDT', market.FORMATTEDDATATYPE_STREAMED, [marker[0] for marker in markers]))
                        visible = {row[0] for row in cur.fetchall()}
                    now = time.perf_counter_ns()
                    with traceLock:
                        for timestamp in visible-dbMarkers:
                            markersTrace.setdefault(timestamp, {})['db_visible'] = now
                    dbMarkers |= visible
                    nextPoll = time.monotonic()+.2
                    stage = 'original_Worker_observation'
                if complete.is_set() and dbHistory == expected and len(dbMarkers) == markerCount:
                    break
                time.sleep(.01)
            else:
                self.fail(f'Writer deadline exceeded: expected_history={expected} actual_history={dbHistory} '
                          f'visible_markers={len(dbMarkers)}/{markerCount}')
            with counts.get_lock():
                produced, producedChunks, pauses, resumes = counts[:]
            self.assertEqual(produced, expected)
            self.assertEqual(dbHistory, expected)
            print(f'WRITER requested_window_days={days} '
                  f'actual_extent_days={(chunks[-1][-1][1]-chunks[0][0][0]+1)/86400:.6f} '
                  f'input_rows={expected} output_history_rows={dbHistory} '
                  f'difference={dbHistory-expected} chunks={producedChunks} pause={pauses} continue={resumes} '
                  f'peak_task_rows_sampled={peakTaskRows} peak_buffer_rows_sampled={peakBufferRows} '
                  f'main_peak_RSS_delta_bytes={peakRSS-rssBase} producer_peak_RSS_bytes={peakChildRSS} '
                  f'all_rows_DB_visible_s={(time.perf_counter_ns()-began)/1e9:.6f}')
            with traceLock:
                for name, (calls, total, maximum) in sorted(timings.items()):
                    print(f'WRITER phase={name} calls={calls} total_s={total:.6f} max_s={maximum:.6f}')
                print(f'WRITER DB_busy_checks={busy[0]} DB_busy_true={busy[1]}')
                for index, marker in enumerate(markers):
                    stages = markersTrace.get(marker[0], {})
                    self.assertTrue(all(key in stages for key in ('callback', 'handler', 'db_visible')),
                                    'Marker stage trace incomplete')
                    origin = sent[index]
                    print(f'WRITER marker_open={marker[0]} '
                          f'send_to_callback_ms={(stages["callback"]-origin)/1e6:.6f} '
                          f'callback_to_handler_ms={(stages["handler"]-stages["callback"])/1e6:.6f} '
                          f'handler_to_DB_visibility_ms={(stages["db_visible"]-stages["handler"])/1e6:.6f}')
            print('Scope: real original Worker loop/periodic gates/10000-row save/pause threshold, real IPC; '
                  'constructor and config-writing initialDBRead skipped, original literal DDL extracted. '
                  'Actual source rows only, missing minutes not fabricated; fresh isolated hypertables, '
                  'not a production/compressed-history performance reproduction. Queue/memory maxima sampled; '
                  'DB visibility includes up to 200ms polling interval; profiling adds overhead. '
                  'Container owner removes all test schemas with the approved ephemeral container.')
        except self.failureException:
            raise
        except Exception as error:
            frames = traceback.extract_tb(error.__traceback__)
            location = f'{Path(frames[-1].filename).name}:{frames[-1].lineno}:{frames[-1].name}' if frames else 'unknown'
            pgcode = getattr(error, 'pgcode', None)
            pgcode = pgcode if isinstance(pgcode, str) and re.fullmatch('[A-Z0-9]{5}', pgcode) else 'none'
            raise self.failureException(f'Isolated writer failed stage={stage} location={location} '
                                        f'class={type(error).__name__} pgcode={pgcode}; details suppressed') from None
        finally:
            threading.setprofile(None)
            if stop is not None:
                stop.set()
            if producer is not None and producer.pid is not None:
                producer.join(3)
                if producer.is_alive():
                    print('WRITER watchdog: terminating producer')
                    producer.terminate()
                    producer.join(3)
                if producer.is_alive():
                    producer.kill()
                    producer.join(3)
            if worker is not None:
                # Original terminate performs its final periodic flush. Keep the
                # caller bounded without replacing Worker termination behavior.
                closer = threading.Thread(target=worker.terminate, daemon=True)
                closer.start()
                closer.join(20)
                if closer.is_alive():
                    try:
                        worker._Worker__pgConn_write.cancel()
                    except Exception:
                        pass
                    closer.join(5)
                    print('WRITER watchdog: worker shutdown exceeded bound; container owner must stop isolated DB')
            for assistant in reversed(assistants):
                assistant.terminate()
            for channel in channels.values():
                channel.cancel_join_thread()
                channel.close()
            for conn in (check, observer):
                if conn is not None:
                    conn.close()
            if pool is not None and worker is None:
                pool.closeall()
            if producer is not None and producer.pid is not None and not producer.is_alive():
                producer.close()
