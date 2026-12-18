"""Opt-in isolated writer: production loop/IPC, no production DB writes.

ATM_DIAG_WRITER=1 ATM_WRITER_PORT=20000..65000 ATM_WRITER_PASSWORD=...
ATM_WRITER_ID=<32 lowercase hexadecimal characters>
Optional ATM_WRITER_DAYS=90 (30..730), ATM_WRITER_MARKERS=1 (1..10),
ATM_WRITER_DAY_INTERVAL_MS=0 (0..500), ATM_WRITER_TIMEOUT=180 (30..600).
ATM_WRITER_LARGE=1 enables 30..2400 days (default 730) and releases the parent's
input reference after producer handoff; select 0ms pacing for data-only pressure.
ATM_WRITER_DESCRIPTORS=1 reads production descriptor symbol names only and adds
empty inactive Worker states; BTCUSDT remains the only active/written symbol.
ATM_WRITER_FINAL_READ_ONLY=1 defers observer COUNT/visibility SELECTs until all
input commits are profiled; commit completion is the comparison clock, followed
by one final verification. In this mode progress prints every 30 seconds.
Independent read-only mode: ATM_DIAG_WRITER_EXPLAIN=1 (no writer/container needed).
ATM_DIAG_STORAGE_CHUNK_BOUNDS=1 compares fc85713/current Worker SQL in
the approved isolated lab: unrelated chunk locks and interleaved timing pairs.
ATM_DIAG_STORAGE_BASELINE overrides that revision. ATM_DIAG_STORAGE_SPARSE=1
uses c1aad6f by default, two 50-symbol minutes separated by 33 weeks, and an
unrelated locked middle chunk; baseline must wait and current behavior is reported
as observed (wait or avoidance), without treating a reproduced wait as avoidance.
ATM_DIAG_STORAGE_LIVE_SHAPE=1 selects 50 symbols at 03:15/03:16 (100 rows).
ATM_DIAG_STORAGE_AA=1 uses c1aad6f for both labels to measure timing noise.
ATM_DIAG_STORAGE_THREE=1 uses b15f30e by default and three synthetic 50-symbol
minutes in 2022-01/2022-12/2026-12, all in one page. The locked unrelated chunk
is between the first two minutes, inside the interval left by a single split.
This models the observed three write chunks; it does not assert that the lab
reproduces the observed 49 reads or the production transaction's exact timings.
ATM_DIAG_STORAGE_FOUR=1 fixes baseline 8046f1d and models four observed Metric
chunk windows with 50 rows each, seven-day lab chunks and 48 balanced timing pairs.
Both variants report observed middle-lock results; baseline must wait and current
must avoid the unrelated middle lock.
Timing uses 16 randomized, balanced pairs in other modes and 48 in FOUR;
resets and verification are untimed.
ATM_DIAG_STORAGE_DYNAMIC=1 independently compares fixed 555cc1a with the real
on-disk candidate for 1/3/4/5/10/30 scattered Metric windows, 240 rows each and
16 balanced pairs per SQL path; the candidate must avoid unrelated middle locks.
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
import re
import sys
import textwrap
import threading
import time
import traceback
import unittest
import uuid

from test_live_history_pipeline import daily_chunks


def prepare_fetch_dispatch(api):
    """Use the same history flow-control callbacks as the live sender."""
    from common.comm import ipc
    api._BinanceAPIManager__initializeFetchDispatchState()
    for functionID in ('pauseMarketDataFetch', 'continueMarketDataFetch', 'acknowledgeMarketDataFetch'):
        handler = getattr(api, '_BinanceAPIManager__far_'+functionID)
        api.ipcA.addFARHandler(functionID, handler, executionThread=ipc._THREADTYPE_MT,
                              immediateResponse=False)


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
        prepare_fetch_dispatch(api)
        ready.set()
        marker(0)  # Original Worker discovers its stream boundary and dispatches history.
        nextMarker, nextSend = 1, 0.0
        task = None
        deadline = time.monotonic() + timeout
        sys.setprofile(observe_pause)
        while not stop.is_set() and time.monotonic() < deadline:
            assistant.processFARs()
            paused = api._BinanceAPIManager__binance_fetchRequests_dmCausePause
            if requests and not paused and time.monotonic() >= nextSend:
                requestID, index = requests[0]
                # Retain the real dispatch cursor while waiting for IPC capacity.
                if task is None:
                    task = {'status': 'formatted', 'fetchTarget': (None, []), 'data': [chunks[index]]}
                api._BinanceAPIManager__handleFetchTask_VISION_kline(
                    'BTCUSDT', 'dm', task, index == len(chunks)-1, requestID)
                if task['status'] == 'complete':
                    task = None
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


def source_connection():
    """An always-read-only connection to the fixed production port 10000."""
    import psycopg2
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / 'sys/configs/live/core/dmConfig.config').read_text(encoding='utf-8'))
    return psycopg2.connect(host='127.0.0.1', port=10000, dbname=config['pg_dbName'],
                           user=config['pg_user'], password=config['pg_password'], connect_timeout=5,
                           options='-c default_transaction_read_only=on -c statement_timeout=15000')


def source_input(days, markerCount):
    """Only SELECTs; preload the bounded history with periodic input/RSS progress."""
    from live.core.market_data import market
    import psutil
    conn = source_connection()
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
            history = []
            inputProcess, nextReport = psutil.Process(), time.monotonic()+5
            while True:
                batch = cur.fetchmany(10000)
                if not batch:
                    break
                if not all(all(value is not None for value in row) for row in batch):
                    raise ValueError('Source history contains NULL')
                history.extend(tuple(row)+(True, market.FORMATTEDDATATYPE_FETCHED) for row in batch)
                if time.monotonic() >= nextReport:
                    print(f'WRITER source_preload rows={len(history)} RSS_bytes={inputProcess.memory_info().rss}', flush=True)
                    nextReport = time.monotonic()+5
            cur.execute(f'SELECT {columns} FROM klines WHERE symbol=%s AND ktype=%s '
                        'AND time >= %s ORDER BY time LIMIT %s',
                        ('BTCUSDT', market.FORMATTEDDATATYPE_STREAMED,
                         datetime.fromtimestamp(upper, timezone.utc), markerCount))
            streamed = cur.fetchall()
        if not history or len(streamed) != markerCount:
            raise ValueError('Insufficient actual history or later actual stream markers')
        if not all(all(value is not None for value in row) for row in streamed):
            raise ValueError('Source input contains NULL')
        if any(streamed[index][0] != streamed[0][0]+60*index for index in range(markerCount)):
            raise ValueError('Actual source markers are not consecutive minutes')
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


def original_target_chunks_select():
    """Keep the original first CTE byte-for-byte; discard every later CTE/call."""
    from live.core.market_data import market
    tree = ast.parse(textwrap.dedent(inspect.getsource(market.Worker._Worker__decompressStorageChunks)))
    values = [node.value.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == 'batch_decompress_query'
                      for target in node.targets)
              and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)]
    if len(values) != 1:
        raise ValueError('Original batch query changed; review required')
    original = values[0]
    begin = re.match(r'\s*WITH\s+target_chunks\s+AS\s*\(', original, re.IGNORECASE)
    if begin is None:
        raise ValueError('Original first CTE changed; review required')
    depth, quote, closing = 1, None, None
    index = begin.end()
    while index < len(original):
        char = original[index]
        if quote:
            if char == quote:
                if index+1 < len(original) and original[index+1] == quote:
                    index += 1
                else:
                    quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
            if depth == 0:
                closing = index
                break
        index += 1
    if closing is None:
        raise ValueError('Original CTE boundary not found')
    query = original[:closing+1]+' SELECT * FROM target_chunks'
    if (query.count('%s') != 1 or 'VALUES %s' not in query or ';' in query
            or 'timescaledb_information.chunks' not in query
            or re.search(r'\b(decompress_chunk|compress_chunk|insert|update|delete|create|alter|drop)\b', query, re.IGNORECASE)):
        raise ValueError('Read-only target_chunks extraction safety check failed')
    return query.replace('VALUES %s', 'VALUES (%s,%s,%s)')


class MetricRecoveryDiagnosticsTests(unittest.TestCase):
    def testCompleteBufferedMetricDoesNotAnnounceRecoveryBeforeCommit(self):
        from live.core.market_data.market import Worker
        from types import SimpleNamespace
        worker = Worker.__new__(Worker)
        state = inactive_market_state()
        state['collecting'] = (True, True)
        state['metrics_availableRanges'] = [[0, 59]]
        state['metrics_dummyRanges'] = [[0, 59]]
        worker._Worker__marketData = {'BTCUSDT': state}
        worker._Worker__fetchRequests = {'active': {'metric': {}}, 'pauseRequested': False}
        calls, logs = [], []
        worker._Worker__ipcA = SimpleNamespace(sendFAR=lambda **params: calls.append(params) or len(calls))
        worker._Worker__logger = lambda **params: logs.append(params['message'])
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[0, 59]], immediate=True)
        state['_fetch_metrics_refetch']['data'] = [(0, 59, 1, 2, 3, True, 0)]
        state['_fetch_metrics_refetch']['availableRanges'] = [[0, 59]]
        self.assertFalse(worker._Worker__dispatchMarketRecoveries())
        self.assertFalse(calls)
        self.assertIn(('BTCUSDT', 'metric'), worker._Worker__fetchRequests['recovery'])
        self.assertFalse(any('event=recovered' in entry for entry in logs))
        state['_fetch_metrics_refetch']['data'].clear()
        state['_fetch_metrics_refetch']['availableRanges'] = None
        state['metrics_dummyRanges'] = None
        requests = worker._Worker__fetchRequests
        deadline, serial, symbol, target = requests['recoveryQueue'][0]
        requests['recoveryQueue'][0] = (0, serial, symbol, target)
        worker._Worker__dispatchMarketRecoveries()
        self.assertFalse(requests['recovery'])
        self.assertEqual(sum('event=recovered' in entry for entry in logs), 1)

    def testMetricMissingFieldsRemainDistinct(self):
        from live.core.market_data.market import Worker
        summary = Worker._Worker__summarizeMetricRecoveryRows([
            (0, 59, 1, 2, None, True, 0),
            (60, 119, None, None, 3, True, 0),
            (120, 179, None, None, None, True, 0),
            (180, 239, 1, 2, 3, True, 0)])
        self.assertEqual(summary, {'rows': 4, 'complete': 1, 'allMissing': 1,
                                   'openInterestMissing': 2, 'openInterestValueMissing': 2,
                                   'longShortRatioMissing': 2})

    def testMetricRecoveryLogsActualRegistrationDispatchAndRecovery(self):
        from live.core.market_data.market import Worker
        from types import SimpleNamespace
        worker = Worker.__new__(Worker)
        state = inactive_market_state()
        state['collecting'] = (True, True)
        state['metrics_dummyRanges'] = [[0, 59]]
        worker._Worker__marketData = {'BTCUSDT': state}
        worker._Worker__fetchRequests = {'active': {'metric': {}}, 'pauseRequested': False}
        worker._Worker__ipcA = SimpleNamespace(sendFAR=lambda **unused: 7)
        worker._Worker__farr_getDataFetchRequestResult = lambda *unused: None
        logs = []
        worker._Worker__logger = lambda **message: logs.append(message['message'])
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[0, 59]], immediate=True,
                                               metricRows=[(0, 59, 1, 2, None, True, 0)])
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[0, 59]])
        self.assertEqual(len(logs), 1, 'Repeated scheduling must not emit per-row logs')
        self.assertIn('event=registered', logs[0])
        self.assertIn("'longShortRatioMissing': 1", logs[0])
        self.assertTrue(worker._Worker__dispatchMarketRecoveries())
        self.assertIn('event=dispatch', logs[1])
        state['metrics_availableRanges'] = [[0, 59]]
        state['metrics_dummyRanges'] = None
        requests = worker._Worker__fetchRequests
        deadline, serial, symbol, target = requests['recoveryQueue'][0]
        requests['recoveryQueue'][0] = (0, serial, symbol, target)
        worker._Worker__dispatchMarketRecoveries()
        self.assertIn('event=recovered', logs[2])
        self.assertFalse(requests['recovery'])


class PeriodicStreamYieldTests(unittest.TestCase):
    def worker(self, handler):
        from live.core.market_data import market
        worker = market.Worker.__new__(market.Worker)
        worker._Worker__fetchRequests = {'validBufferLength': 0}
        worker._Worker__initializeFetchDispatchState()
        worker._Worker__taskHandlers = {'stream': handler}
        worker._Worker__logger = lambda **unused: None
        worker._Worker__periodicProcess_lastRun_ns = 0
        worker._Worker__taskQueue_stream.put({'type': 'stream', 'value': 1})
        worker._Worker__taskQueue_stream.put({'type': 'stream', 'value': 2})
        return worker

    def testBoundedStreamYieldBetweenSaveUnits(self):
        events = []
        worker = self.worker(lambda task: events.append(('stream', task['value'])))
        worker._Worker__periodicProcesses = {
            'saveStreamedData': lambda: events.append('stream_commit'),
            'saveFetchedData': lambda: events.append('history')}
        worker.runPeriodicProcesses(ignoreTimer=True)
        self.assertEqual(events, ['stream_commit', ('stream', 1), 'history'])
        self.assertEqual(worker._Worker__taskQueue_stream.get_nowait()['value'], 2)

    def testControlAndShutdownPreventStreamYield(self):
        events = []
        worker = self.worker(lambda task: events.append(task['value']))
        worker._Worker__taskQueue_priority.put(None)
        worker._Worker__yieldStreamTask()
        self.assertEqual(worker._Worker__taskQueue_stream.qsize(), 2)
        self.assertIsNone(worker._Worker__taskQueue_priority.get_nowait())
        worker._Worker__taskQueue.put({'type': 'control'})
        worker._Worker__yieldStreamTask()
        self.assertEqual(worker._Worker__taskQueue_stream.qsize(), 2)
        worker._Worker__taskQueue.get_nowait()
        worker._Worker__shuttingDown = True
        worker._Worker__yieldStreamTask()
        self.assertEqual(worker._Worker__taskQueue_stream.qsize(), 2)
        self.assertFalse(events)

    def testFailedYieldRestoresOriginalQueueOrder(self):
        def fail(task):
            raise RuntimeError('Expected stream handler failure')
        worker = self.worker(fail)
        with self.assertRaises(RuntimeError):
            worker._Worker__yieldStreamTask()
        pending = worker._Worker__taskQueue_stream
        self.assertEqual([pending.get_nowait()['value'], pending.get_nowait()['value']], [1, 2])


class StorageCompressionGateTests(unittest.TestCase):
    def testIsolatedCompressionGateAndPolicyMigration(self):
        if os.environ.get('ATM_DIAG_COMPRESSION_GATE') != '1':
            self.skipTest('Requires ATM_DIAG_COMPRESSION_GATE=1 and the approved isolated lab')
        import psycopg2
        from psycopg2 import sql
        from edge_inputs import lab, T
        from live.core.market_data import market
        with lab() as (settings, schema):
            conn = psycopg2.connect(**settings)
            try:
                worker = market.Worker.__new__(market.Worker)
                worker._Worker__logger = lambda **unused: None
                with conn.cursor() as cur:
                    cur.execute("SELECT job_id,scheduled,config,schedule_interval FROM timescaledb_information.jobs "
                                "WHERE hypertable_schema=%s AND proc_name='policy_compression' ORDER BY job_id", (schema,))
                    originals = cur.fetchall()
                    self.assertEqual(len(originals), 4)
                    cur.execute('SAVEPOINT customized_policy')
                    cur.execute("SELECT alter_job(%s,schedule_interval=>INTERVAL '6 hours')", (originals[0][0],))
                    worker._Worker__installStorageCompressionGate(cur)
                    cur.execute('SELECT scheduled FROM timescaledb_information.jobs WHERE job_id=%s', (originals[0][0],))
                    self.assertTrue(cur.fetchone()[0], 'An altered policy must remain untouched')
                    cur.execute('ROLLBACK TO SAVEPOINT customized_policy')
                    cur.execute('RELEASE SAVEPOINT customized_policy')
                    cur.execute('SAVEPOINT gate_migration')
                    worker._Worker__installStorageCompressionGate(cur)
                    cur.execute('ROLLBACK TO SAVEPOINT gate_migration')
                    cur.execute("SELECT job_id,scheduled,config,schedule_interval FROM timescaledb_information.jobs "
                                "WHERE hypertable_schema=%s AND proc_name='policy_compression' ORDER BY job_id", (schema,))
                    self.assertEqual(cur.fetchall(), originals, 'Rollback must preserve all original policies')
                    cur.execute('RELEASE SAVEPOINT gate_migration')
                    worker._Worker__installStorageCompressionGate(cur)
                    worker._Worker__installStorageCompressionGate(cur)
                    cur.execute("SELECT config,schedule_interval,scheduled,owner=current_user::regrole "
                                "FROM timescaledb_information.jobs WHERE proc_schema=%s "
                                "AND proc_name='market_compress_complete_chunks'", (schema,))
                    replacements = cur.fetchall()
                    self.assertEqual(len(replacements), 4, 'Repeated install must not duplicate jobs')
                    self.assertEqual({item[0]['original_policy_job_id'] for item in replacements},
                                     {item[0] for item in originals})
                    self.assertTrue(all(item[1] == originals[0][3] and item[2] and item[3] for item in replacements))
                    cur.execute("SELECT scheduled FROM timescaledb_information.jobs WHERE job_id=ANY(%s)",
                                ([item[0] for item in originals],))
                    self.assertTrue(all(not row[0] for row in cur.fetchall()))

                    old = T-60*86400
                    cur.execute('INSERT INTO descriptors(symbol) VALUES(%s)', ('GATE',))
                    catalog = {}
                    for table, source in (('klines','ktype'),('depths','dtype'),('aggtrades','attype'),('metrics','mtype')):
                        cur.execute(sql.SQL('INSERT INTO {}(time,symbol,t_open,t_close,{}) '
                                            'VALUES(to_timestamp(%s),%s,%s,%s,%s)').format(
                                                sql.Identifier(table), sql.Identifier(source)),
                                    (old, 'GATE', old, old+59, market.FORMATTEDDATATYPE_EMPTY))
                        cur.execute("SELECT format('%%I.%%I',chunk_schema,chunk_name),"
                                    "EXTRACT(EPOCH FROM range_start)::bigint,EXTRACT(EPOCH FROM range_end)::bigint "
                                    "FROM timescaledb_information.chunks WHERE hypertable_schema=%s AND hypertable_name=%s",
                                    (schema, table))
                        chunk, begin, after = cur.fetchone()
                        catalog[table] = (chunk, begin, after)
                        cur.execute(sql.SQL('UPDATE descriptors SET {}=%s,{}=%s::jsonb WHERE symbol=%s').format(
                            sql.Identifier(table[:-1]+'_firstopents'), sql.Identifier(table+'_availableranges')),
                                    (begin, json.dumps([[begin, after-1]]), 'GATE'))

                    def ready(table='klines'):
                        chunk, begin, after = catalog[table]
                        cur.execute(sql.SQL('SELECT {}.market_chunk_complete(%s,%s,%s)').format(sql.Identifier(schema)),
                                    (table, begin, after))
                        return cur.fetchone()[0]

                    self.assertTrue(all(ready(table) for table in catalog), 'Known no-trade coverage must be accepted')
                    chunk, begin, after = catalog['klines']
                    cur.execute('INSERT INTO descriptors(symbol,kline_firstopents,klines_availableranges) '
                                'VALUES(%s,%s,%s::jsonb)', ('PEER', begin, json.dumps([[begin, after-61]])))
                    self.assertFalse(ready(), 'Any applicable symbol missing its tail blocks the whole chunk')
                    cur.execute('UPDATE descriptors SET klines_availableranges=%s::jsonb WHERE symbol=%s',
                                (json.dumps([[begin, begin+59], [begin+120, after-1]]), 'PEER'))
                    self.assertFalse(ready(), 'An interior gap blocks compression')
                    cur.execute('UPDATE descriptors SET klines_availableranges=%s::jsonb,klines_dummyranges=%s::jsonb WHERE symbol=%s',
                                (json.dumps([[begin, after-1]]), json.dumps([[begin+60, begin+119]]), 'PEER'))
                    self.assertFalse(ready(), 'Dummy data blocks compression despite available coverage')
                    cur.execute('UPDATE descriptors SET klines_dummyranges=NULL,kline_firstopents=NULL WHERE symbol=%s', ('PEER',))
                    self.assertFalse(ready(), 'Unknown listing start fails closed')
                    cur.execute('UPDATE descriptors SET kline_firstopents=%s WHERE symbol=%s', (begin, 'PEER'))
                    self.assertTrue(ready())
                    eligible = worker._Worker__getCompressibleStorageChunks(cur, table='klines')
                    self.assertIn(chunk, eligible)
                    config = next(item[0] for item in replacements if item[0]['table'] == 'klines')
                    cur.execute('UPDATE descriptors SET klines_dummyranges=%s::jsonb WHERE symbol=%s',
                                (json.dumps([[begin, begin+59]]), 'PEER'))
                    cur.execute(sql.SQL('CALL {}.market_compress_complete_chunks(%s,%s::jsonb)').format(sql.Identifier(schema)),
                                (0, json.dumps(config)))
                    cur.execute('SELECT is_compressed FROM timescaledb_information.chunks WHERE '
                                'hypertable_schema=%s AND hypertable_name=%s', (schema, 'klines'))
                    self.assertFalse(cur.fetchone()[0], 'Automatic job must honor the shared gate')
                    cur.execute('UPDATE descriptors SET klines_dummyranges=NULL WHERE symbol=%s', ('PEER',))
                    cur.execute(sql.SQL('CALL {}.market_compress_complete_chunks(%s,%s::jsonb)').format(sql.Identifier(schema)),
                                (0, json.dumps(config)))
                    cur.execute('SELECT is_compressed FROM timescaledb_information.chunks WHERE '
                                'hypertable_schema=%s AND hypertable_name=%s', (schema, 'klines'))
                    self.assertTrue(cur.fetchone()[0])
                    cur.execute('SELECT decompress_chunk(%s::regclass)', (chunk,))
                    cur.execute('UPDATE descriptors SET klines_dummyranges=%s::jsonb WHERE symbol=%s',
                                (json.dumps([[begin, begin+59]]), 'PEER'))
                    details = {chunk: ('klines', begin, after)}
                    worker._Worker__recompressStorageChunks(cur, [chunk], details)
                    cur.execute('SELECT is_compressed FROM timescaledb_information.chunks WHERE '
                                'hypertable_schema=%s AND hypertable_name=%s', (schema, 'klines'))
                    self.assertFalse(cur.fetchone()[0])
                    cur.execute('UPDATE descriptors SET klines_dummyranges=NULL WHERE symbol=%s', ('PEER',))
                    worker._Worker__recompressStorageChunks(cur, [chunk], details)
                    cur.execute('SELECT is_compressed FROM timescaledb_information.chunks WHERE '
                                'hypertable_schema=%s AND hypertable_name=%s', (schema, 'klines'))
                    self.assertTrue(cur.fetchone()[0])
                conn.rollback()  # No replacement jobs or test rows escape this isolated transaction.
            finally:
                conn.close()


class StorageChunkBoundsTests(unittest.TestCase):
    def testOfflineMetricWindowReadCoverage(self):
        """Observe real read grouping/query bounds without a database or locks."""
        from collections import Counter
        from types import SimpleNamespace
        from unittest.mock import patch
        from live.core.market_data import market

        worker = market.Worker.__new__(market.Worker)
        chunk = 604800
        starts = (1641427200, 1738195200, 1744243200, 1752710400)+tuple(
            1752710400+index*20*chunk for index in range(1, 27))
        _, _, diagnostic, template = worker._Worker__storageConflictQueries('metric')
        for windows, mixed in ((3, False), (4, False), (5, False), (10, False), (30, False), (5, True)):
            with self.subTest(windows=windows, mixed=mixed):
                ordered = [(start+offset, f'OFFLINE_{symbol:02d}', start+offset, start+offset+59,
                            10., 20., 3., market.FORMATTEDDATATYPE_FETCHED)
                           for index, start in enumerate(starts[:windows])
                           for offset in ((60, 120) if mixed and index % 2 == 0 else (60,))
                           for symbol in range(min(50, 240//windows//(2 if mixed else 1)))]
                # Preserve an unsorted input, including each group's row order.
                rows = ordered[::2][::-1]+ordered[1::2]
                original = list(rows)
                pages = worker._Worker__storageReadPages(rows)
                self.assertEqual(Counter(row for page in pages for row in page), Counter(rows))
                calls = []
                intervals = []
                cursor = SimpleNamespace(fetchone=lambda: (len(calls[-1][0]),))

                def observe_values(*, cur, sql, argslist, template, page_size):
                    self.assertIs(cur, cursor)
                    self.assertIs(argslist, rows, 'UNION ALL must use the original whole input page')
                    self.assertEqual(template, expected_template)
                    self.assertEqual(page_size, 1000)
                    self.assertIn('stored JOIN (VALUES %s)', sql)
                    self.assertIn('FROM metrics', sql)
                    bounds = [tuple(map(int, pair)) for pair in re.findall(
                        r'(?<![\w.])(?:stored\.)?time BETWEEN to_timestamp\((\d+)\) AND to_timestamp\((\d+)\)', sql)]
                    bounds.extend((int(tick), int(tick)) for tick in re.findall(
                        r'(?<![\w.])(?:stored\.)?time\s*=\s*to_timestamp\((\d+)\)', sql))
                    self.assertTrue(bounds)
                    intervals.extend(bounds)
                    first, last = min(low for low, high in bounds), max(high for low, high in bounds)
                    self.assertEqual((first, last),
                                     (min(row[0] for row in argslist), max(row[0] for row in argslist)))
                    self.assertTrue(all(any(low <= row[0] <= high for low, high in bounds) for row in argslist))
                    calls.append((list(argslist), first, last))

                expected_template = template
                # Replace only database I/O; execute the actual diagnostic reader,
                # production query builder and production page splitter unchanged.
                with patch.object(market, 'execute_values', side_effect=observe_values):
                    count = worker._Worker__storageDiagnosticCount(
                        cursor, 'metric', diagnostic, template, rows)
                self.assertEqual(count, len(rows), 'Every mocked per-row conflict must be accumulated')
                # UNION ALL represents every read group in one original-page query.
                self.assertEqual(len(calls), 1)
                self.assertEqual(sorted(intervals), sorted(
                    (min(row[0] for row in page), max(row[0] for row in page)) for page in pages))
                self.assertEqual(Counter(row for page, _, _ in calls for row in page), Counter(rows))
                self.assertEqual(rows, original)
                for page in pages:
                    keys = {row[0] for row in page}
                    self.assertEqual(page, [row for row in rows if row[0] in keys])
                candidates = range(starts[0], starts[windows-1]+chunk, chunk)
                covered = {start for start in candidates
                           if any(first < start+chunk and last >= start for first, last in intervals)}
                middle = sorted(covered-set(starts[:windows]))
                self.assertFalse(middle, 'Disjoint windows must avoid intermediate chunks')
                self.assertEqual(covered, set(starts[:windows]))
                if mixed:
                    self.assertTrue(any(len({row[0] for row in page}) > 1 for page in pages))
                    self.assertTrue(all(any(start+60 <= first <= last <= start+120
                                            for start in starts[:windows]) for first, last in intervals),
                                    'Mixed multi-time ranges must not swallow any intervening gap')
                groups = [[next(index+1 for index, start in enumerate(starts) if start <= tick < start+chunk)
                           for tick in sorted({row[0] for row in page})]
                          for page, _, _ in calls]
                print(f'OFFLINE_METRIC windows={windows} mixed_multi_time={mixed} input_rows={len(rows)} '
                      f'groups={groups} query_count={len(calls)} covered_chunks={len(covered)} '
                      f'covered_middle_chunks={len(middle)} middle_chunk_starts={middle} '
                      f'input_preserved={rows == original} all_rows_visited={count == len(rows)}; '
                      'synthetic query bounds only; no DB plan, lock wait or timing claim', flush=True)

        for label, ticks in (('seven_days', (0, chunk)), ('seven_days_plus_one', (0, chunk+1)),
                             ('thirty_windows', tuple(index*2*chunk for index in range(30)))):
            rows = [(1641427200+tick, f'ORDER_{index}') for index, tick in enumerate(ticks)]
            rows = rows[::-1]+rows[::2]  # Duplicate timestamps and rows retain multiplicity.
            original = list(rows)
            pages = worker._Worker__storageReadPages(rows)
            self.assertEqual(Counter(row for page in pages for row in page), Counter(rows))
            self.assertEqual(rows, original)
            for page in pages:
                keys = {row[0] for row in page}
                self.assertEqual(page, [row for row in rows if row[0] in keys])
            if label == 'seven_days':
                self.assertEqual(len(pages), 1)
                self.assertIs(pages[0], rows)
            else:
                self.assertEqual(len(pages), 2 if label == 'seven_days_plus_one' else 30)
            print(f'OFFLINE_METRIC boundary={label} rows={len(rows)} groups={len(pages)} '
                  'all_rows_preserved=True order_preserved=True', flush=True)

    @staticmethod
    def diagnostic_count(worker, cursor, target, rows):
        """Call the production reader when present; retain baseline paging."""
        _, _, diagnostic, template = worker._Worker__storageConflictQueries(target)
        reader = getattr(worker, '_Worker__storageDiagnosticCount', None)
        total = 0
        from psycopg2.extras import execute_values
        for offset in range(0, len(rows), 1000):
            page = rows[offset:offset+1000]
            if reader is not None:
                total += reader(cursor, target, diagnostic, template, page)
            else:
                bound = getattr(worker, '_Worker__storageTimeBoundedQuery', None)
                bounded = bound(diagnostic, 'stored.time', page) if bound is not None else diagnostic
                execute_values(cursor, bounded, page, template=template, page_size=1000)
                total += cursor.fetchone()[0]
        return total

    def testDynamicStorageQueriesAgainstFixedBaseline(self):
        if os.environ.get('ATM_DIAG_STORAGE_DYNAMIC') != '1':
            self.skipTest('Requires ATM_DIAG_STORAGE_DYNAMIC=1 and the approved isolated lab')
        import random
        import statistics
        import subprocess
        import types
        import psycopg2
        from psycopg2 import sql
        from psycopg2.extras import execute_values
        from edge_inputs import lab
        from live.core.market_data import market

        source = Path(market.__file__).resolve()
        root = Path(subprocess.check_output(
            ['git', '-C', str(source.parent), 'rev-parse', '--show-toplevel'], text=True).strip())
        revision = subprocess.check_output(
            ['git', '-C', str(root), 'rev-parse', '555cc1a^{commit}'], text=True).strip()
        baseline = subprocess.check_output(['git', '--no-replace-objects', '-C', str(root), 'show',
                                            revision+':'+source.relative_to(root).as_posix()])
        original = types.ModuleType('_storage_dynamic_fixed_baseline')
        original.__file__ = str(source)
        exec(compile(baseline, str(source)+'@'+revision, 'exec'), original.__dict__)
        variants = {'old': original, 'new': market}
        chunk, base, count, pairs = 604800, 1641427200, 240, 16
        symbols = [f'DYNAMIC_{index:03d}' for index in range(count)]
        symbols[0] = 'DYNAMIC_"quote\'_%_한글'
        decoy_symbol = 'DYNAMIC_UNREQUESTED'
        test_case = self

        class CheckedReadbackCursor(psycopg2.extensions.cursor):
            def fetchall(cursor):
                rows = super().fetchall()
                test_case.assertFalse(any(row and row[0] == decoy_symbol for row in rows),
                                      'Metric readback returned an unrequested decoy symbol')
                return rows

        paths = ('metric_conflict', 'metric_readback', 'write_metric')
        fetched, partial = market.FORMATTEDDATATYPE_FETCHED, market.FORMATTEDDATATYPE_INCOMPLETE
        with lab() as (settings, schema):
            conn, locker = psycopg2.connect(**settings), psycopg2.connect(**settings)
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT job_id FROM timescaledb_information.jobs WHERE hypertable_schema=%s "
                                "AND proc_name='policy_compression'", (schema,))
                    for job, in cur.fetchall():
                        cur.execute('SELECT alter_job(%s,scheduled=>false)', (job,))
                    cur.execute("SELECT set_chunk_time_interval('metrics'::regclass, INTERVAL '7 days')")
                    # A real unrelated chunk in every gap, including the last
                    # gap retained by the fixed baseline's three-split cap.
                    execute_values(cur, 'INSERT INTO metrics(time,symbol) VALUES %s',
                                   [(base+(2*index+1)*chunk+60, 'DYNAMIC_MIDDLE') for index in range(29)],
                                   template='(to_timestamp(%s),%s)')
                conn.commit()
                for windows in (1, 3, 4, 5, 10, 30):
                    ticks = [base+2*index*chunk+60 for index in range(windows)]
                    per_window = count//windows
                    coordinates = [(tick, symbols[index]) for tick in ticks for index in range(per_window)]
                    seed, incoming = [], []
                    for index, (tick, symbol) in enumerate(coordinates):
                        prefix = (tick, symbol, tick, tick+59)
                        seed.append(prefix+((10., None, None, partial), (10., 20., None, partial),
                                             (None, None, None, market.FORMATTEDDATATYPE_EMPTY),
                                             (10., 20., 3., fetched))[index % 4])
                        incoming.append(prefix+((None, 20., 3., partial), (99., None, None, partial),
                                                 (None, None, 3., partial), (99., None, 9., partial))[index % 4])
                    incoming = incoming[::2][::-1]+incoming[1::2]
                    pristine = list(incoming)
                    decoys = [(tick, decoy_symbol, tick, tick+59, 10., None, None, partial) for tick in ticks]
                    workers = {}
                    for name, module in variants.items():
                        worker = module.Worker.__new__(module.Worker)
                        worker._Worker__logger = lambda **unused: None
                        worker._Worker__marketData = {
                            symbol: {'metrics_dummyRanges': [[tick, tick+59] for tick in ticks]}
                            for symbol in symbols[:per_window]}
                        workers[name] = worker

                    def reset():
                        with conn.cursor() as cur:
                            cur.execute('DELETE FROM metrics WHERE symbol=ANY(%s)', (symbols+[decoy_symbol],))
                            execute_values(cur, market.PGQUERY_FETCHSAVE_DATA['metric'], seed+decoys,
                                           template=market.PGTEMPLATE_FETCHSAVE_DATA['metric'], page_size=1000)
                        conn.commit()

                    def operation(name, path, verify_readback=False):
                        worker, updates = workers[name], {}
                        # Inspect actual SQL rows only in untimed correctness
                        # runs; both variants' measured cursor paths stay equal.
                        with conn.cursor(cursor_factory=CheckedReadbackCursor if verify_readback else None) as cur:
                            if path == 'metric_conflict':
                                result = self.diagnostic_count(worker, cur, 'metric', incoming)
                            else:
                                rows, status = incoming, {}
                                if path == 'write_metric':
                                    rows = worker._Worker__writeStorageRows(cur, 'metric', incoming, status)
                                worker._Worker__refreshMetricDummyRanges(cur, rows, updates, status.get('fresh', False))
                                result = updates
                        conn.commit()
                        return result

                    # Full committed rows plus recovery updates must agree for
                    # every path, before timings are accepted as comparable.
                    for path in paths:
                        snapshots = {}
                        for name in variants:
                            reset()
                            result = operation(name, path, verify_readback=True)
                            with conn.cursor() as cur:
                                cur.execute('SELECT * FROM metrics WHERE symbol=ANY(%s) ORDER BY time,symbol', (symbols,))
                                disk = cur.fetchall()
                                cur.execute('SELECT extract(epoch FROM range_start)::bigint, '
                                            'extract(epoch FROM range_end)::bigint FROM timescaledb_information.chunks '
                                            'WHERE hypertable_schema=%s AND hypertable_name=\'metrics\'', (schema,))
                                bounds = cur.fetchall()
                            conn.rollback()
                            self.assertEqual(len(disk), count)
                            self.assertTrue(all(high-low == chunk for low, high in bounds))
                            for tick in ticks:
                                self.assertIn((tick-60, tick-60+chunk), bounds)
                            if path == 'metric_conflict':
                                self.assertEqual(result, count//2)
                            snapshots[name] = (disk, result)
                            self.assertEqual(incoming, pristine)
                        self.assertEqual(snapshots['old'], snapshots['new'],
                                         f'Dynamic {windows}/{path}: stored rows or recovery updates differ')
                        print(f'DYNAMIC correctness windows={windows} path={path} rows={count} '
                              'all_disk_columns_and_updates=identical input_preserved=True '
                              'quoted_percent_unicode_symbol=True unrequested_readback_decoys_excluded=True', flush=True)

                        # Reset outside the held lock separately for each label;
                        # an avoiding writer must not alter its peer's input.
                        lock_start = base+(2*max(0, windows-2)+1)*chunk
                        for name in variants:
                            reset()
                            with locker.cursor() as cur:
                                cur.execute('SELECT chunk_schema,chunk_name FROM timescaledb_information.chunks '
                                            'WHERE hypertable_schema=%s AND hypertable_name=\'metrics\' '
                                            'AND range_start=to_timestamp(%s)', (schema, lock_start))
                                locked = cur.fetchone()
                                self.assertIsNotNone(locked)
                                cur.execute(sql.SQL('LOCK TABLE {}.{} IN ACCESS EXCLUSIVE MODE').format(
                                    sql.Identifier(locked[0]), sql.Identifier(locked[1])))
                            began, code = time.perf_counter(), None
                            try:
                                with conn.cursor() as cur:
                                    cur.execute("SET LOCAL lock_timeout='150ms'")
                                    cur.execute("SET LOCAL statement_timeout='2000ms'")
                                try:
                                    operation(name, path)
                                except psycopg2.Error as error:
                                    code = error.pgcode
                                    conn.rollback()
                                print(f'DYNAMIC lock windows={windows} path={path} variant={name} '
                                      f'pgcode={code} elapsed_s={time.perf_counter()-began:.6f} '
                                      f'chunk={locked[0]}.{locked[1]} avoided={code is None}', flush=True)
                                if name == 'old':
                                    self.assertEqual(code, '55P03' if windows > 4 else None,
                                                     'Fixed 555cc1a baseline lock outcome changed')
                                else:
                                    self.assertIsNone(code, 'Dynamic candidate must avoid unrelated middle chunks')
                            finally:
                                conn.rollback()
                                locker.rollback()

                        samples = {'old': [], 'new': []}
                        for name in variants:
                            reset()
                            operation(name, path)
                        order_seed = 20261218+windows
                        orders = [('old', 'new')]*(pairs//2)+[('new', 'old')]*(pairs//2)
                        random.Random(order_seed).shuffle(orders)
                        for order in orders:
                            for name in order:
                                reset()
                                began = time.perf_counter_ns()
                                operation(name, path)
                                samples[name].append((time.perf_counter_ns()-began)/1e6)
                        for name, values in samples.items():
                            print(f'DYNAMIC performance windows={windows} path={path} variant={name} '
                                  f'n={len(values)} mean_ms={statistics.mean(values):.6f} '
                                  f'median_ms={statistics.median(values):.6f} samples_ms={values}', flush=True)
                        ratios = [new/old for old, new in zip(samples['old'], samples['new'])]
                        deltas = [new-old for old, new in zip(samples['old'], samples['new'])]
                        print(f'DYNAMIC paired windows={windows} path={path} order_seed={order_seed} '
                              f'first_labels={[order[0] for order in orders]} '
                              f'new_over_old_median={statistics.median(ratios):.6f} '
                              f'new_minus_old_mean_ms={statistics.mean(deltas):.6f} ratios={ratios} deltas_ms={deltas}', flush=True)
                print(f'DYNAMIC baseline={revision} windows=1,3,4,5,10,30 rows_per_case={count} pairs={pairs} '
                      'scope=isolated_uncompressed_real_SQL_actual_disk_candidate; no_runtime_logic_patch; '
                      'timings_include_commit; resets_correctness_lock_probes_excluded; '
                      'one_warmup_per_variant_path; balanced_order; raw_samples_describe_run_noise; '
                      'production_cumulative_locks_do_not_establish_cause', flush=True)
            finally:
                locker.rollback()
                locker.close()
                conn.close()

    def testMetricRangeSubtractionMatchesOriginal(self):
        import subprocess
        import types
        from live.core.market_data import market

        subtract = getattr(market.Worker.__new__(market.Worker), '_Worker__subtractMetricRanges', None)
        if subtract is None:
            self.skipTest('Worker does not implement __subtractMetricRanges')
        source = Path(market.__file__).resolve()
        root = Path(subprocess.check_output(
            ['git', '-C', str(source.parent), 'rev-parse', '--show-toplevel'], text=True).strip())
        baseline = subprocess.check_output(
            ['git', '--no-replace-objects', '-C', str(root), 'show',
             'fc85713:'+source.relative_to(root).as_posix()])
        original = types.ModuleType('_metric_range_subtraction_baseline')
        original.__file__ = str(source)
        exec(compile(baseline, str(source)+'@fc85713', 'exec'), original.__dict__)
        cases = (
            ('empty', [], []),
            ('empty_previous', [], [[0, 3]]),
            ('empty_recovered', [[0, 3]], []),
            ('singleton_retained', [[3, 3]], [[4, 4]]),
            ('singleton_removed', [[3, 3]], [[3, 3]]),
            ('overlapping', [[0, 10]], [[-2, 2], [8, 12]]),
            ('contiguous', [[0, 2], [3, 5]], [[2, 3]]),
            ('split', [[0, 10]], [[3, 5]]),
            ('negative_bounds', [[-10, -1], [2, 7]], [[-8, -4], [-1, 3]]),
            ('unordered_previous', [[20, 30], [-10, -1], [2, 7]], [[-5, 4], [22, 24]]),
            ('unordered_recovered', [[-10, -1], [2, 7], [20, 30]], [[22, 24], [-5, 4]]),
        )
        for name, previous, recovered in cases:
            with self.subTest(case=name):
                expected = original.subtractRangesFromRanges(
                    [row[:] for row in previous], [row[:] for row in recovered])
                actual = subtract([row[:] for row in previous], [row[:] for row in recovered])
                self.assertEqual(actual, expected)

    def testOriginalAndBoundedQueriesUnderUnrelatedChunkLock(self):
        if os.environ.get('ATM_DIAG_STORAGE_CHUNK_BOUNDS') != '1':
            self.skipTest('Requires ATM_DIAG_STORAGE_CHUNK_BOUNDS=1 and the approved isolated lab')
        import statistics
        import random
        import subprocess
        import types
        import psycopg2
        from psycopg2 import sql
        from psycopg2.extras import execute_values
        from edge_inputs import lab, T
        from live.core.market_data import market

        source = Path(market.__file__).resolve()
        root = Path(subprocess.check_output(
            ['git', '-C', str(source.parent), 'rev-parse', '--show-toplevel'], text=True).strip())
        sparse = os.environ.get('ATM_DIAG_STORAGE_SPARSE') == '1'
        three = os.environ.get('ATM_DIAG_STORAGE_THREE') == '1'
        four = os.environ.get('ATM_DIAG_STORAGE_FOUR') == '1'
        aa = os.environ.get('ATM_DIAG_STORAGE_AA') == '1'
        self.assertFalse(four and (three or sparse or aa), 'Four-window mode must be selected separately')
        self.assertFalse(three and (sparse or aa), 'Three-window mode must be selected separately from sparse/A/A')
        baseline_ref = os.environ.get('ATM_DIAG_STORAGE_BASELINE') or (
            '8046f1d' if four else ('b15f30e' if three else ('c1aad6f' if sparse or aa else 'fc85713')))
        self.assertIn(baseline_ref, ('fc85713', 'c1aad6f', 'b15f30e', '8046f1d'), 'Only fixed reviewed baseline revisions are allowed')
        if four:
            self.assertEqual(baseline_ref, '8046f1d', 'Four-window mode requires fixed baseline 8046f1d')
        if aa:
            self.assertEqual(baseline_ref, 'c1aad6f', 'A/A requires the same c1aad6f baseline for both labels')
        revision = subprocess.check_output(
            ['git', '-C', str(root), 'rev-parse', baseline_ref+'^{commit}'], text=True).strip()
        baseline = subprocess.check_output(
            ['git', '--no-replace-objects', '-C', str(root), 'show',
             revision+':'+source.relative_to(root).as_posix()])
        original = types.ModuleType('_storage_chunk_bounds_baseline')
        original.__file__ = str(source)
        exec(compile(baseline, str(source)+'@'+revision, 'exec'), original.__dict__)
        variants = {'old': original, 'new': original if aa else market}
        live_shape = four or three or sparse or os.environ.get('ATM_DIAG_STORAGE_LIVE_SHAPE') == '1'
        count, pairs = (200 if four else (150 if three else (100 if live_shape else 1001))), (48 if four else 16)
        symbols = tuple(f'BOUNDS_{index:02d}' for index in range(50)) if live_shape else ('BOUNDS_A', 'BOUNDS_B')
        three_ticks = tuple(int(datetime(year, month, 1, 9, 13, tzinfo=timezone.utc).timestamp())
                            for year, month in ((2022, 1), (2022, 12), (2026, 12)))
        four_starts = (1641427200, 1738195200, 1744243200, 1752710400)
        four_ticks = tuple(tick+60 for tick in four_starts)
        start = T if sparse else (T+3*3600+15*60 if live_shape else T)
        end = start+(33*7*86400 if sparse else (60 if live_shape else (count-1)*60))+59
        if three:
            start, end = three_ticks[0], three_ticks[-1]+59
        if four:
            start, end = four_ticks[0], four_ticks[-1]+59

        def coordinates(index):
            if four:
                return (four_ticks[index//50], symbols[index % 50])
            if three:
                return (three_ticks[index//50], symbols[index % 50])
            if sparse:
                return (T+(index//50)*33*7*86400, symbols[index % 50])
            return (start+(index//50)*60, symbols[index % 50]) if live_shape else (T+index*60, symbols[index % 2])
        # Reversed evens followed by odds: neither page endpoint bounds the page.
        order = list(range(0, count, 2))[::-1]+list(range(1, count, 2))
        targets = ('metric',) if four else ('kline', 'metric')
        seed, incoming = ({target: [] for target in targets} for unused in range(2))
        fetched, empty = market.FORMATTEDDATATYPE_FETCHED, market.FORMATTEDDATATYPE_EMPTY
        partial = market.FORMATTEDDATATYPE_INCOMPLETE
        metric_seed = ((10., None, None, partial), (10., 20., None, partial),
                       (None, None, None, empty), (10., 20., 3., fetched))
        metric_input = ((None, 20., 3., partial), (99., None, None, partial),
                        (None, None, 3., partial), (99., None, 9., partial))
        for index in order:
            tick, symbol = coordinates(index)
            if not four:
                seed['kline'].append((tick, symbol, tick, tick+59, 1000.+index, 3., 1.,
                                      None if index % 2 else 2., 5, 2., 4., 1., 2.,
                                      empty if index % 2 else fetched))
                incoming['kline'].append((tick, symbol, tick, tick+59, 2000.+index,
                                          3., 1., 8., 5, 2., 4., 1., 2., fetched))
            seed['metric'].append((tick, symbol, tick, tick+59)+metric_seed[index % 4])
            incoming['metric'].append((tick, symbol, tick, tick+59)+metric_input[index % 4])

        with lab() as (settings, schema):
            conn, locker = psycopg2.connect(**settings), psycopg2.connect(**settings)
            try:
                # Disable only this test schema's policies, keeping synthetic old
                # chunks uncompressed throughout lock and timing comparisons.
                with conn.cursor() as cur:
                    cur.execute("SELECT job_id FROM timescaledb_information.jobs "
                                "WHERE hypertable_schema=%s AND proc_name='policy_compression'", (schema,))
                    for job, in cur.fetchall():
                        cur.execute('SELECT alter_job(%s,scheduled=>false)', (job,))
                    for target in seed:
                        table = target+'s'
                        if four:
                            cur.execute('SELECT set_chunk_time_interval(%s::regclass, INTERVAL \'7 days\')', (table,))
                        ancient = ([(four_starts[1]+week*604800, 'BOUNDS_MIDDLE') for week in range(1, 10)]
                                   if four else
                                   [(start+(week+1)*7*86400, 'BOUNDS_MIDDLE') for week in range(32)]
                                   if three else
                                   [(T+(week+1)*7*86400, 'BOUNDS_MIDDLE') for week in range(32)]
                                   if sparse else [(T-(week+4)*7*86400, 'BOUNDS_OLD') for week in range(32)])
                        execute_values(cur, sql.SQL('INSERT INTO {}(time,symbol) VALUES %s').format(
                            sql.Identifier(table)).as_string(cur), ancient,
                            template='(to_timestamp(%s),%s)')
                conn.commit()

                def reset(target):
                    # Untimed reset makes every variant see identical conflicts
                    # and missing fields, including repairs made by the prior run.
                    with conn.cursor() as cur:
                        cur.execute(sql.SQL('DELETE FROM {} WHERE time>=to_timestamp(%s) '
                                            'AND time<=to_timestamp(%s) AND symbol=ANY(%s)').format(sql.Identifier(target+'s')),
                                    (start, end, list(symbols)))
                        execute_values(cur, market.PGQUERY_FETCHSAVE_DATA[target], seed[target],
                                       template=market.PGTEMPLATE_FETCHSAVE_DATA[target], page_size=1000)
                    conn.commit()

                def worker_for(module):
                    worker = module.Worker.__new__(module.Worker)
                    worker._Worker__logger = lambda **unused: None
                    worker._Worker__marketData = {
                        symbol: {'metrics_dummyRanges': [[coordinates(i)[0], coordinates(i)[0]+59]
                                                         for i in range(count) if coordinates(i)[1] == symbol]}
                        for symbol in symbols}
                    return worker

                workers = {module: worker_for(module) for module in variants.values()}

                def operation(label, module):
                    worker, updates = workers[module], {}
                    with conn.cursor() as cur:
                        if label == 'metric_conflict':
                            result = self.diagnostic_count(worker, cur, 'metric', incoming['metric'])
                        elif label == 'metric_readback':
                            worker._Worker__refreshMetricDummyRanges(cur, incoming['metric'], updates, False)
                            result = updates
                        else:
                            target = label.removeprefix('write_')
                            status = {}
                            rows = worker._Worker__writeStorageRows(cur, target, incoming[target], status)
                            if target == 'metric':
                                worker._Worker__refreshMetricDummyRanges(cur, rows, updates, status.get('fresh', False))
                            result = updates
                    conn.commit()
                    return result

                labels = (('metric_conflict', 'metric_readback', 'write_metric') if sparse or three or four else
                          ('write_kline', 'metric_conflict', 'metric_readback', 'write_metric'))
                snapshots = {}
                for name, module in variants.items():
                    split = getattr(workers[module], '_Worker__storageReadPages', None)
                    if split is not None:
                        for offset in range(0, count, 1000):
                            page = incoming['metric'][offset:offset+1000]
                            groups = split(page)
                            if four:
                                self.assertEqual(sorted(row for group in groups for row in group), sorted(page),
                                                 'Four-window splitting must retain every input row')
                                spans = [(min(row[0] for row in group), max(row[0] for row in group))
                                         for group in groups]
                                covered_middle = [tick for tick in range(four_starts[1]+604800, four_starts[2], 604800)
                                                  if any(low < tick+604800 and high >= tick for low, high in spans)]
                                print(f'CHUNK_BOUNDS four_windows variant={name} groups={len(groups)} '
                                      f'spans={spans} covered_middle_chunks={len(covered_middle)} '
                                      f'middle_chunk_starts={covered_middle}', flush=True)
                            elif three:
                                flattened = [row for group in groups for row in group]
                                self.assertEqual(sorted(flattened), sorted(page), 'Splitting must retain every row')
                                spans = [(min(row[0] for row in group), max(row[0] for row in group))
                                         for group in groups]
                                residual = any(low <= three_ticks[0] and high >= three_ticks[1]
                                               for low, high in spans)
                                if name == 'old' and baseline_ref == 'b15f30e':
                                    self.assertEqual(len(groups), 2)
                                    self.assertTrue(residual, 'Single split must retain the first interval')
                                if name == 'new' and baseline_ref == 'b15f30e':
                                    self.assertEqual(len(groups), 3)
                                    self.assertFalse(residual, 'Three-window splitting must remove the first interval')
                                print(f'CHUNK_BOUNDS three_windows variant={name} groups={len(groups)} '
                                      f'spans={spans} first_gap_retained={residual}', flush=True)
                            else:
                                self.assertEqual(len(groups), 2 if sparse else 1)
                            if not sparse and not three and not four:
                                self.assertIs(groups[0], page, 'Dense and live input must retain the original page')
                    reset('metric')
                    self.assertEqual(operation('metric_conflict', module),
                                     sum(index % 4 in (1, 3) for index in range(count)),
                                     'Conflict SELECT must count every matching incoming row across all pages')
                    for target in seed:
                        reset(target)
                        updates = operation('write_'+target, module)
                        with conn.cursor() as cur:
                            columns = 't_open,symbol,p_open,p_close,ktype' if target == 'kline' else (
                                't_open,symbol,open_interest,open_interest_value,long_short_ratio,mtype')
                            cur.execute(sql.SQL('SELECT '+columns+' FROM {} WHERE time>=to_timestamp(%s) '
                                                'AND time<=to_timestamp(%s) AND symbol=ANY(%s) ORDER BY time,symbol').format(
                                                    sql.Identifier(target+'s')), (start, end, list(symbols)))
                            rows = cur.fetchall()
                            if four:
                                cur.execute(sql.SQL('SELECT * FROM {} WHERE symbol=ANY(%s) ORDER BY time,symbol').format(
                                    sql.Identifier(target+'s')), (list(symbols),))
                                snapshots[name, target, 'full_disk'] = cur.fetchall()
                                self.assertEqual(len(snapshots[name, target, 'full_disk']), count)
                                cur.execute('SELECT extract(epoch FROM range_start)::bigint, '
                                            'extract(epoch FROM range_end)::bigint FROM timescaledb_information.chunks '
                                            'WHERE hypertable_schema=%s AND hypertable_name=%s ORDER BY range_start',
                                            (schema, target+'s'))
                                chunk_bounds = cur.fetchall()
                                self.assertTrue(all(high-low == 604800 for low, high in chunk_bounds))
                                for tick in four_starts:
                                    self.assertIn((tick, tick+604800), chunk_bounds,
                                                  'Lab chunks must match the observed seven-day boundaries')
                        conn.rollback()
                        self.assertEqual(len(rows), count)
                        for index, row in enumerate(rows):
                            tick, symbol = coordinates(index)
                            expected = ((tick, symbol, 1000.+index,
                                         8. if index % 2 else 2., fetched) if target == 'kline' else
                                        (tick, symbol)+
                                        ((10., 20., 3., fetched), (10., 20., None, partial),
                                         (None, None, 3., partial), (10., 20., 3., fetched))[index % 4])
                            self.assertEqual(row, expected)
                        snapshots[name, target] = (rows, updates)
                    self.assertEqual(snapshots[name, 'metric'][1], {
                        symbol: ([[coordinates(i)[0], coordinates(i)[0]+59] for i in range(count)
                                  if coordinates(i)[1] == symbol and i % 4 in (1, 2)] or None) for symbol in symbols})
                for target in seed:
                    self.assertEqual(snapshots['old', target], snapshots['new', target])
                    if four:
                        self.assertEqual(snapshots['old', target, 'full_disk'], snapshots['new', target, 'full_disk'],
                                         'All on-disk columns must be identical after real writes')

                # An actual unrelated chunk lock, not a sleep or substituted SQL.
                for label in labels:
                    target = 'metric' if 'metric' in label else 'kline'
                    reset(target)
                    with locker.cursor() as lockcur:
                        if four:
                            lockcur.execute('SELECT chunk_schema,chunk_name FROM timescaledb_information.chunks '
                                            'WHERE hypertable_schema=%s AND hypertable_name=%s '
                                            'AND range_start>=to_timestamp(%s) AND range_end<=to_timestamp(%s) '
                                            'ORDER BY range_start LIMIT 1',
                                            (schema, target+'s', four_starts[1]+604800, four_starts[2]))
                        elif sparse or three:
                            lockcur.execute('SELECT chunk_schema,chunk_name FROM timescaledb_information.chunks '
                                            'WHERE hypertable_schema=%s AND hypertable_name=%s '
                                            'AND range_start>to_timestamp(%s) AND range_end<to_timestamp(%s) '
                                            'ORDER BY range_start LIMIT 1',
                                            (schema, target+'s', start, three_ticks[1] if three else end))
                        else:
                            lockcur.execute('SELECT chunk_schema,chunk_name FROM timescaledb_information.chunks '
                                            'WHERE hypertable_schema=%s AND hypertable_name=%s '
                                            'AND range_end<to_timestamp(%s) ORDER BY range_start LIMIT 1',
                                            (schema, target+'s', T-7*86400))
                        chunk = lockcur.fetchone()
                        self.assertIsNotNone(chunk, 'Unrelated ancient chunk required')
                        lockcur.execute(sql.SQL('LOCK TABLE {}.{} IN ACCESS EXCLUSIVE MODE').format(
                            sql.Identifier(chunk[0]), sql.Identifier(chunk[1])))
                    try:
                        for name, module in variants.items():
                            with conn.cursor() as cur:
                                cur.execute("SET LOCAL lock_timeout='350ms'")
                                cur.execute("SET LOCAL statement_timeout='2000ms'")
                            began, code = time.perf_counter(), None
                            try:
                                operation(label, module)
                            except psycopg2.Error as error:
                                code = error.pgcode
                                conn.rollback()
                            elapsed = time.perf_counter()-began
                            print(f'CHUNK_BOUNDS lock path={label} variant={name} pgcode={code} '
                                  f'elapsed_s={elapsed:.6f} chunk={chunk[0]}.{chunk[1]}', flush=True)
                            if four:
                                self.assertIn(code, (None, '55P03'), 'Unexpected four-window SQL error')
                                observed = 'lock_wait_reproduced' if code == '55P03' else 'lock_avoided'
                                print(f'CHUNK_BOUNDS four_observation path={label} variant={name} '
                                      f'observed={observed} lock_avoidance_success={code is None}; '
                                      'isolated synthetic lock; production cumulative locks do not establish cause', flush=True)
                                if name == 'old':
                                    self.assertEqual(code, '55P03', 'Fixed 8046f1d baseline must reproduce the middle chunk wait')
                                else:
                                    self.assertIsNone(code, 'Current four-window paths must avoid the middle chunk')
                            elif sparse or three:
                                if three and baseline_ref == 'b15f30e' and name == 'new':
                                    self.assertIsNone(code, 'Current three-window paths must avoid the middle chunk')
                                if sparse and baseline_ref == 'b15f30e':
                                    self.assertIsNone(code, 'Both b15f30e/current two-window variants must avoid the middle chunk')
                                elif name == 'old' or aa:
                                    self.assertEqual(code, '55P03', 'Baseline must reproduce the middle chunk wait')
                                else:
                                    self.assertIn(code, (None, '55P03'), 'Current sparse diagnostic must complete or reproduce the lock wait')
                                observed = 'lock_wait_reproduced' if code == '55P03' else 'lock_avoided'
                                print(f'CHUNK_BOUNDS sparse_observation path={label} variant={name} '
                                      f'observed={observed} lock_avoidance_success={code is None}', flush=True)
                            elif baseline_ref in ('c1aad6f', 'b15f30e'):
                                self.assertIsNone(code, 'Both bounded dense/live variants must avoid unrelated ancient chunks')
                            elif name == 'old' and live_shape:
                                self.assertIn(code, (None, '55P03'),
                                              'Original live shape may prune naturally; unexpected errors must fail')
                            else:
                                self.assertEqual(code, '55P03' if name == 'old' else None,
                                                 'Original must reproduce lock wait; bounded query must avoid it')
                    finally:
                        conn.rollback()
                        locker.rollback()

                for label in labels:
                    target = 'metric' if 'metric' in label else 'kline'
                    samples = {'old': [], 'new': []}
                    # One unmeasured warmup each, then reproducibly randomized
                    # pairs with equally many starts per label for every shape.
                    for name in variants:
                        reset(target)
                        operation(label, variants[name])
                    order_seed = 20261216
                    pair_order = [('old', 'new')]*(pairs//2)+[('new', 'old')]*(pairs//2)
                    random.Random(order_seed).shuffle(pair_order)
                    for order in pair_order:
                        for name in order:
                            reset(target)
                            began = time.perf_counter_ns()
                            operation(label, variants[name])
                            elapsed = (time.perf_counter_ns()-began)/1e6
                            samples[name].append(elapsed)
                    for name, values in samples.items():
                        print(f'CHUNK_BOUNDS performance path={label} variant={name} n={len(values)} '
                              f'mean_ms={statistics.mean(values):.6f} median_ms={statistics.median(values):.6f} '
                              f'samples_ms={values}', flush=True)
                    ratios = [new/old for old, new in zip(samples['old'], samples['new'])]
                    deltas = [new-old for old, new in zip(samples['old'], samples['new'])]
                    print(f'CHUNK_BOUNDS paired path={label} aa={aa} order_seed={order_seed} '
                          f'first_labels={[order[0] for order in pair_order]} '
                          f'new_over_old_median={statistics.median(ratios):.6f} '
                          f'new_minus_old_mean_ms={statistics.mean(deltas):.6f} '
                          f'ratios={ratios} deltas_ms={deltas}', flush=True)
                # Untimed real-SQL cases retain duplicate JOIN multiplicity,
                # partial repairs and the existing unusual-timestamp fallback.
                from decimal import Decimal
                case_symbols = ['BOUNDS_CASE_A', 'BOUNDS_CASE_B', 'BOUNDS_CASE_C']
                for case, convert in (('scattered_duplicates', int),
                                      ('fractional_fallback', lambda tick: float(tick)+.25),
                                      ('decimal_fallback', lambda tick: Decimal(tick)+Decimal('.25'))):
                    ticks = (T+60, T+33*7*86400+60, T+120)
                    case_seed = [
                        (convert(ticks[0]), case_symbols[0], ticks[0], ticks[0]+59, 10., None, None, partial),
                        (convert(ticks[1]), case_symbols[1], ticks[1], ticks[1]+59, None, 20., None, partial),
                        (convert(ticks[2]), case_symbols[2], ticks[2], ticks[2]+59, 10., 20., 3., fetched)]
                    def case_row(index, values):
                        return case_seed[index][:4]+values+(partial,)
                    case_input = [case_row(1, (99., 40., None)), case_row(0, (None, 30., None)),
                                  case_row(2, (99., None, None)), case_row(1, (None, None, None)),
                                  case_row(0, (99., None, 4.))]
                    case_snapshots = {}
                    for name, module in variants.items():
                        worker = module.Worker.__new__(module.Worker)
                        worker._Worker__logger = lambda **unused: None
                        worker._Worker__marketData = {
                            symbol: {'metrics_dummyRanges': [[tick, tick+59]]}
                            for symbol, tick in zip(case_symbols, ticks)}
                        split = getattr(worker, '_Worker__storageReadPages', None)
                        if split is not None:
                            groups = split(case_input)
                            self.assertEqual(len(groups), 2 if case == 'scattered_duplicates' else 1)
                            if case != 'scattered_duplicates':
                                self.assertIs(groups[0], case_input, 'Fallback must retain the original page')
                            else:
                                self.assertEqual(groups[0], [row for row in case_input if row[0] != ticks[1]])
                                self.assertEqual(groups[1], [row for row in case_input if row[0] == ticks[1]])
                        with conn.cursor() as cur:
                            cur.execute('DELETE FROM metrics WHERE symbol=ANY(%s)', (case_symbols,))
                            execute_values(cur, module.PGQUERY_FETCHSAVE_DATA['metric'], case_seed,
                                           template=module.PGTEMPLATE_FETCHSAVE_DATA['metric'], page_size=1000)
                            self.assertEqual(self.diagnostic_count(worker, cur, 'metric', case_input), 3,
                                             f'{case}/{name}: actual conflict count lost duplicate or partial rows')
                            status, updates = {}, {}
                            saved = worker._Worker__writeStorageRows(cur, 'metric', case_input, status)
                            self.assertEqual(len(saved), 3)
                            worker._Worker__refreshMetricDummyRanges(cur, saved, updates, status.get('fresh', False))
                            cur.execute('SELECT t_open,symbol,open_interest,open_interest_value,long_short_ratio,mtype '
                                        'FROM metrics WHERE symbol=ANY(%s) ORDER BY symbol', (case_symbols,))
                            rows = cur.fetchall()
                        conn.commit()
                        self.assertEqual(rows, [
                            (ticks[0], case_symbols[0], 10., 30., 4., fetched),
                            (ticks[1], case_symbols[1], 99., 20., None, partial),
                            (ticks[2], case_symbols[2], 10., 20., 3., fetched)])
                        self.assertEqual(updates, {case_symbols[0]: None,
                                                  case_symbols[1]: [[ticks[1], ticks[1]+59]],
                                                  case_symbols[2]: None})
                        case_snapshots[name] = (rows, updates)
                    self.assertEqual(case_snapshots['old'], case_snapshots['new'])
                    print(f'CHUNK_BOUNDS correctness case={case} actual_conflicts=3 '
                          'saved_unique_rows=3 duplicate_partial_repairs_and_dummy_ranges=identical', flush=True)

                print(f'CHUNK_BOUNDS baseline={revision} recent_rows={count} symbols={len(symbols)} '
                      f'live_shape={live_shape} sparse={sparse} three={three} four={four} aa={aa} '
                      f'unrelated_chunks_per_table={9 if four else 32} '
                      'correctness=identical_unordered_null_repairs_and_dummy_ranges '
                      'scope=isolated_uncompressed_synthetic_SQL_no_live_loop_or_production_DB; '
                      'full_write timings include conflict diagnosis, repair, optional partial metric readback, commit; '
                      'one warmup per label; randomized balanced paired ordering; resets/verification excluded; '
                      'aa uses the same baseline module and SQL on both labels; '
                      f'{pairs} pairs describe this run and do not eliminate cache/thermal/shared-server noise', flush=True)
            finally:
                locker.rollback()
                locker.close()
                conn.close()


class OriginalTargetChunksExplainTests(unittest.TestCase):
    def test_readonly_original_target_chunks_explain(self):
        if os.environ.get('ATM_DIAG_WRITER_EXPLAIN') != '1':
            self.skipTest('Requires ATM_DIAG_WRITER_EXPLAIN=1; no container needed')
        from live.core.market_data import market
        conn = None
        stage = 'extract_original_target_chunks'
        try:
            query = original_target_chunks_select()
            stage = 'read_only_production_connect'
            conn = source_connection()
            conn.set_session(readonly=True, autocommit=True)
            with conn.cursor() as cur:
                cur.execute("SELECT current_setting('track_commit_timestamp')")
                print(f'EXPLAIN track_commit_timestamp={cur.fetchone()[0]} '
                      '(current setting only; historical commit-time availability is not established)')
                cur.execute('SELECT t_open FROM klines WHERE symbol=%s AND ktype=%s '
                            'ORDER BY time DESC LIMIT 1', ('BTCUSDT', market.FORMATTEDDATATYPE_FETCHED))
                latest = cur.fetchone()
                self.assertIsNotNone(latest, 'No actual fetched kline input')
                upper = int(latest[0])+60
                cur.execute('SELECT t_open FROM klines WHERE symbol=%s AND ktype=%s '
                            'AND time >= %s AND time < %s ORDER BY time LIMIT 43200',
                            ('BTCUSDT', market.FORMATTEDDATATYPE_FETCHED,
                             datetime.fromtimestamp(upper-30*86400, timezone.utc),
                             datetime.fromtimestamp(upper, timezone.utc)))
                ticks = [int(row[0]) for row in cur.fetchall()]
                days = {}
                for tick in ticks:
                    days.setdefault(tick//86400, []).append(tick)
                day = next((values for values in days.values() if len(values) == 1440
                            and values[0] % 86400 == 0
                            and all(tick == values[0]+index*60 for index, tick in enumerate(values))), None)
                self.assertIsNotNone(day, 'No complete actual UTC day available in 30-day input window')
                self.assertGreaterEqual(len(ticks), 10000, 'Need 10000 actual fetched rows')
                for label, sample in (('UTC_day_1440', day), ('original_save_batch_10000', ticks[:10000])):
                    stage = 'EXPLAIN_'+label
                    began = time.perf_counter()
                    # Analyze executes only the extracted SELECT. No write,
                    # compression, SET, additional lookup, or retry is included.
                    cur.execute('EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) '+query,
                                ('klines', min(sample), max(sample)+1))
                    result = cur.fetchone()[0]
                    if isinstance(result, str):
                        result = json.loads(result)
                    report = result[0]
                    plan = report['Plan']
                    self.assertEqual(plan['Actual Loops'], 1)
                    print(f'EXPLAIN sample={label} input_rows={len(sample)} '
                          f'unique_chunks={plan["Actual Rows"]} execution_ms={report["Execution Time"]} '
                          f'planning_ms={report.get("Planning Time")} client_elapsed_s={time.perf_counter()-began:.6f}')

                    def nodes(node, path='0'):
                        buffers = {key: value for key, value in node.items()
                                   if key.endswith('Blocks') or key.endswith('Read Time') or key.endswith('Write Time')}
                        print(f'EXPLAIN node={path} type={node["Node Type"]} '
                              f'rows_per_loop={node.get("Actual Rows")} loops={node.get("Actual Loops")} '
                              f'actual_total_time_ms_per_loop={node.get("Actual Total Time")} '
                              f'buffers={json.dumps(buffers, sort_keys=True)}')
                        for index, child in enumerate(node.get('Plans', [])):
                            nodes(child, f'{path}.{index}')
                    nodes(plan)
                    stage = 'readonly_chunk_catalog_comparison_'+label
                    cur.execute('SELECT chunk_schema,chunk_name::text,range_start,range_end,is_compressed '
                                'FROM timescaledb_information.chunks '
                                'WHERE hypertable_name=%s AND hypertable_schema=%s '
                                'AND range_start <= %s AND range_end > %s ORDER BY range_start',
                                ('klines', 'public', datetime.fromtimestamp(max(sample), timezone.utc),
                                 datetime.fromtimestamp(min(sample), timezone.utc)))
                    catalog = cur.fetchall()
                    self.assertEqual(plan['Actual Rows'], sum(row[4] for row in catalog))
                    print(f'EXPLAIN sample={label} overlapping_catalog_chunks={len(catalog)}')
                    for chunkSchema, chunkName, start, end, compressed in catalog:
                        print(f'EXPLAIN catalog_chunk schema={chunkSchema} name={chunkName} '
                              f'start={start.isoformat()} end={end.isoformat()} compressed={compressed}')
                    if catalog:
                        chunkSchema, chunkName, start, end, compressed = catalog[0]
                        cur.execute("SELECT show_chunks('klines', newer_than => %s::timestamptz - INTERVAL '1 second', "
                                    "older_than => %s::timestamptz + INTERVAL '1 second')::text", (start, end))
                        names = [row[0] for row in cur.fetchall()]
                        print(f'EXPLAIN widened_one_chunk_show_chunks={json.dumps(names)} '
                              f'schema_qualified={json.dumps(["." in name for name in names])} '
                              f'matches_catalog_chunk_name_text={json.dumps([name == chunkName for name in names])} '
                              f'catalog_chunk_schema={chunkSchema} catalog_chunk_name={chunkName}')
            print('EXPLAIN scope: original first target_chunks CTE only, actual timestamp arguments; '
                  '15s statement limit, no timeout retry, no decompression/compression or production writes. '
                  'Node rows/time are per-loop PostgreSQL values; buffers may overlap across plan ancestors.')
        except self.failureException:
            raise
        except Exception as error:
            pgcode = getattr(error, 'pgcode', None)
            pgcode = pgcode if isinstance(pgcode, str) and re.fullmatch('[A-Z0-9]{5}', pgcode) else 'none'
            raise self.failureException(f'Read-only EXPLAIN failed stage={stage} '
                                        f'class={type(error).__name__} pgcode={pgcode}; no retry; details suppressed') from None
        finally:
            if conn is not None:
                conn.close()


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


def source_symbol_names():
    """Public market names only; original descriptor read has no ORDER BY."""
    conn = source_connection()
    try:
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor() as cur:
            cur.execute('SELECT symbol FROM descriptors LIMIT 5001')
            symbols = [row[0] for row in cur.fetchall()]
        if (not symbols or len(symbols) > 5000 or 'BTCUSDT' not in symbols
                or len(set(symbols)) != len(symbols)
                or not all(isinstance(symbol, str) and symbol for symbol in symbols)):
            raise ValueError('Invalid/bounded public descriptor name set')
        return symbols
    finally:
        conn.close()


def inactive_market_state():
    """Empty shape from original initialDBRead; metadata is intentionally unread."""
    state = {key: None for key in ('contractType', 'precisions', 'baseAsset', 'quoteAsset', 'info_server')}
    state.update(collecting=(False, False), _subscribers=set())
    for target in ('kline', 'depth', 'aggTrade', 'metric'):
        state[f'{target}_firstOpenTS'] = None
        state[f'{target}s_availableRanges'] = None
        state[f'{target}s_dummyRanges'] = None
        state[f'_stream_{target}s'] = {f'{target}s': [], 'ranges': [], 'firstOpenTS': None, 'lastOpenTS': None}
        for kind in ('fill', 'refetch', 'import'):
            buffer = {'data': [], 'availableRanges': None}
            if kind == 'fill':
                buffer['dummyRanges'] = None
            state[f'_fetch_{target}s_{kind}'] = buffer
    return state


def prepare_worker(assistant, pool, chunks, symbolNames=None):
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
              'taskPool': ThreadPoolExecutor(max_workers=1), 'pgPool': pool,
              'periodicProcess_lastRun_ns': 0, 'periodicProcess_lastStreamDataSaved_s': 0}
    for name, value in fields.items():
        setattr(worker, '_Worker__'+name, value)
    worker._Worker__initializeFetchDispatchState()
    from common.comm import ipc
    assistant.addFARHandler('probeMarketDataFetchDispatches', worker._Worker__far_probeMarketDataFetchDispatches,
                            executionThread=ipc._THREADTYPE_AT, immediateResponse=False)
    if symbolNames is not None:
        worker._Worker__marketData = {symbol: state if symbol == 'BTCUSDT' else inactive_market_state()
                                     for symbol in symbolNames}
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
            large = os.environ.get('ATM_WRITER_LARGE') == '1'
            finalReadOnly = os.environ.get('ATM_WRITER_FINAL_READ_ONLY') == '1'
            port = int(os.environ['ATM_WRITER_PORT'])
            probeID = os.environ['ATM_WRITER_ID']
            password = os.environ['ATM_WRITER_PASSWORD']
            days = int(os.environ.get('ATM_WRITER_DAYS', '730' if large else '90'))
            markerCount = int(os.environ.get('ATM_WRITER_MARKERS', '1'))
            interval = int(os.environ.get('ATM_WRITER_DAY_INTERVAL_MS', '0'))/1000
            timeout = int(os.environ.get('ATM_WRITER_TIMEOUT', '180'))
            pollSeconds = float(os.environ.get('ATM_WRITER_POLL_SECONDS', '2' if large else '.2'))
        except (KeyError, ValueError):
            self.fail('Missing/invalid explicit isolated writer environment; details suppressed')
        self.assertTrue(20000 <= port <= 65000 and port != 10000)
        self.assertTrue(re.fullmatch('[0-9a-f]{32}', probeID) is not None)
        self.assertTrue(password and 30 <= days <= (2400 if large else 730) and 1 <= markerCount <= 10
                        and 0 <= interval <= .5 and 30 <= timeout <= 600 and .2 <= pollSeconds <= 30)
        schema = 'probe_'+uuid.uuid4().hex
        options = f'-c statement_timeout=15000 -c lock_timeout=3000 -c search_path={schema},public'
        settings = dict(host='127.0.0.1', port=port, dbname='atm_pressure_lab', user='atm_probe',
                        password=password, connect_timeout=5, options=options)
        check = observer = pool = worker = producer = None
        assistants, channels = [], {}
        stop = None
        traceLock = threading.Lock()
        timings, markersTrace, busy = {}, {}, [0, 0]
        writeStages = {}
        active = {}
        saveStarts, commitMeta = {}, {}
        savedRows, commitRows = {}, {}
        writerStats = dict(saved_calls=0, ge100ms=0, streak1440=0, max_streak1440=0,
                           commits=0, queued_rows_total=0, queued_rows_max=0,
                           buffer_before_max=0, waiting_pause_false=0, same_worker_next_tasks=0,
                           next_task_gap_max_ms=0.0, gate_calls=0, gate_runs=0, gate_skips=0)
        writerStats.update(transaction_streak1440=0, max_transaction_streak1440=0)
        writerStats.update(successful_history_committed=0, history_last_commit_ns=0)
        lastCommit = [None, None]
        stage = 'writer_preflight_connect'

        def profile(frame, event, arg):
            name = frame.f_code.co_name
            if event == 'call' and name in ('__th_saveDataFetchResult', '__th_onDataStreamReceival'):
                now = time.perf_counter_ns()
                with traceLock:
                    if lastCommit[0] is not None and lastCommit[1] == threading.get_ident():
                        writerStats['same_worker_next_tasks'] += 1
                        writerStats['next_task_gap_max_ms'] = max(
                            writerStats['next_task_gap_max_ms'], (now-lastCommit[0])/1e6)
                        lastCommit[0] = None
            if name in ('__pp_saveStreamedData', '__pp_saveFetchedData'):
                if event == 'call':
                    saveStarts[id(frame)] = time.perf_counter_ns()
                elif event == 'return':
                    entered = saveStarts.pop(id(frame), None)
                    if entered is not None and name == '__pp_saveFetchedData' and frame.f_locals.get('dbUpdated'):
                        actual = frame.f_locals.get('nSaved_total', 0)
                        with traceLock:
                            savedRows[actual] = savedRows.get(actual, 0)+1
                            writerStats['saved_calls'] += 1
                            writerStats['ge100ms'] += time.perf_counter_ns()-entered >= market._PERIODICPROCESSINTERVAL_NS
                            writerStats['streak1440'] = writerStats['streak1440']+1 if actual == 1440 else 0
                            writerStats['max_streak1440'] = max(writerStats['max_streak1440'], writerStats['streak1440'])
            if name == 'runPeriodicProcesses' and event == 'return':
                original = frame.f_locals.get('self')
                current = frame.f_locals.get('t_current_ns')
                with traceLock:
                    writerStats['gate_calls'] += 1
                    ran = current is not None and original._Worker__periodicProcess_lastRun_ns == current
                    writerStats['gate_runs'] += ran
                    writerStats['gate_skips'] += not ran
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
                            if '__decompressStorageChunks' in line:
                                phase += '_decompress_batch'
                            elif '__recompressStorageChunks' in line:
                                phase += '_recompress'
                            elif '__writeStorageRows' in line:
                                phase += '_upsert'
                            elif 'executemany' in line:
                                phase += '_descriptor_ranges'
                            if arg.__name__ == 'commit' and caller.f_code.co_name in ('__pp_saveFetchedData', '__pp_saveStreamedData'):
                                original = caller.f_locals['self']
                                with original._Worker__taskQueue_fetch.mutex:
                                    queued = original._Worker__taskQueue_fetch.queue
                                    queuedRows = sum(len(task['params']['data']) for task in queued
                                                     if task and task['type'] == 'saveDataFetchResult')
                                pending = original._Worker__fetchRequests
                                params = caller.f_locals.get('pgParams_data', caller.f_locals.get('sqlParams_data_total', {}))
                                actual = sum(len(rows) for rows in params.values())
                                now = time.perf_counter_ns()
                                markerTicks = []
                                if caller.f_code.co_name == '__pp_saveStreamedData':
                                    markerTicks = [row[0] for rows in params.values() for row in rows
                                                   if row[1] == 'BTCUSDT' and row[0] in markersTrace]
                                with traceLock:
                                    writerStats['commits'] += 1
                                    commitLabel = (caller.f_code.co_name, actual)
                                    commitRows[commitLabel] = commitRows.get(commitLabel, 0)+1
                                    writerStats['queued_rows_total'] += queuedRows
                                    writerStats['queued_rows_max'] = max(writerStats['queued_rows_max'], queuedRows)
                                    writerStats['buffer_before_max'] = max(writerStats['buffer_before_max'], pending['validBufferLength'])
                                    writerStats['waiting_pause_false'] += queuedRows > 0 and not pending['pauseRequested']
                                    for tick in markerTicks:
                                        markersTrace[tick]['save_begin'] = saveStarts.get(id(caller), now)
                                        markersTrace[tick]['commit_begin'] = now
                                historyRows = (len(params.get('kline', []))
                                               if caller.f_code.co_name == '__pp_saveFetchedData' else 0)
                                commitMeta[key] = (actual, markerTicks, threading.get_ident(), historyRows)
                        active[key] = (time.perf_counter(), 'PG_'+phase+'_'+arg.__name__)
                    elif key in active:
                        started, phase = active.pop(key)
                        elapsed = time.perf_counter()-started
                        with traceLock:
                            values = timings.setdefault(phase, [0, 0.0, 0.0])
                            values[0] += 1
                            values[1] += elapsed
                            values[2] = max(values[2], elapsed)
                            if phase.endswith('_upsert_execute'):
                                # Keep the original aggregate and split its time by SQL operation.
                                # Discard SQL text and parameter values; only the operation is reported.
                                query = owner.query or b''
                                prefix = query[:48].split(None, 1)
                                op = prefix[0].upper() if prefix else b''
                                if op == b'INSERT':
                                    suffix = query[-2048:].upper()
                                    kind = ('repair' if b'DO UPDATE' in suffix else
                                            'insert_ignore' if b'DO NOTHING' in suffix else 'insert')
                                elif op in (b'SAVEPOINT', b'RELEASE', b'ROLLBACK'):
                                    kind = 'savepoint'
                                else:
                                    kind = 'diagnostic' if op == b'SELECT' else 'other'
                                stageKey = (phase, kind)
                                stageStats = writeStages.setdefault(stageKey, [0, 0., 0])
                                stageStats[0] += 1
                                stageStats[1] += elapsed
                                stageStats[2] += event == 'c_exception'
                            metadata = commitMeta.pop(key, None)
                            if metadata is not None and event == 'c_return':
                                now = time.perf_counter_ns()
                                writerStats['successful_history_committed'] += metadata[3]
                                if metadata[3]:
                                    writerStats['history_last_commit_ns'] = now
                                writerStats['transaction_streak1440'] = (writerStats['transaction_streak1440']+1
                                                                         if metadata[0] == 1440 else 0)
                                writerStats['max_transaction_streak1440'] = max(
                                    writerStats['max_transaction_streak1440'], writerStats['transaction_streak1440'])
                                lastCommit[:] = [now, metadata[2]]
                                for tick in metadata[1]:
                                    markersTrace[tick]['commit_end'] = now

        try:
            check = psycopg2.connect(**settings)
            stage = 'writer_preflight_identity'
            guard(check, probeID)  # MUST precede any DDL/DML or Worker write connection.
            stage = 'production_SELECT_input'
            chunks, markers = source_input(days, markerCount)
            symbolNames = source_symbol_names() if os.environ.get('ATM_WRITER_DESCRIPTORS') == '1' else None
            expected = sum(map(len, chunks))
            firstOpen, lastClose = chunks[0][0][0], chunks[-1][-1][1]
            actualDays = len({chunk[0][0]//86400 for chunk in chunks})
            actualChunks = len(chunks)
            preloadRSS = psutil.Process().memory_info().rss
            print(f'WRITER preload_complete mode={"large" if large else "original"} '
                  f'requested_days={days} actual_UTC_days={actualDays} rows={expected} chunks={actualChunks} '
                  f'actual_extent_days={(lastClose-firstOpen+1)/86400:.6f} '
                  f'preload_parent_RSS_bytes={preloadRSS}; input included in this baseline', flush=True)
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
            worker = prepare_worker(dataIPC, pool, chunks, symbolNames)
            print(f'WRITER Worker_market_states={len(worker._Worker__marketData)} '
                  f'inactive={len(worker._Worker__marketData)-1} active_symbol=BTCUSDT '
                  f'BTCUSDT_iteration_position={list(worker._Worker__marketData).index("BTCUSDT")} '
                  'optional descriptors read symbol only; metadata/history absent, source unordered names '
                  'do not prove the historical 961-symbol ordering', flush=True)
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
            if large:
                del chunks  # Spawn owns its independent input; main only needs metadata now.
            deadline, began = time.monotonic()+timeout, time.perf_counter_ns()
            self.assertTrue(ready.wait(min(15, timeout)), 'Producer readiness timeout')
            mainProcess, childProcess = psutil.Process(), psutil.Process(producer.pid)
            rssBase = mainProcess.memory_info().rss
            childBase = childProcess.memory_info().rss
            print(f'WRITER handoff_baseline parent_RSS_bytes={rssBase} '
                  f'producer_input_inclusive_RSS_bytes={childBase} '
                  f'parent_input_reference_released={large} '
                  f'parent_change_since_preload_bytes={rssBase-preloadRSS}', flush=True)
            peakRSS, peakChildRSS, peakTaskRows, peakBufferRows = rssBase, 0, 0, 0
            nextPoll, dbHistory, dbMarkers = 0.0, 0, set()
            finalVerified = False
            nextProgress, countMax, markerPollMax, countTotal, countCalls = 0.0, 0.0, 0.0, 0.0, 0
            while time.monotonic() < deadline:
                self.assertTrue(producer.is_alive(), 'Producer exited unexpectedly')
                self.assertTrue(worker._Worker__wThread.is_alive(), 'Original worker loop exited unexpectedly')
                dataIPC.processFARRs()  # Original MT affinity; no held callback mode.
                with worker._Worker__taskQueue_fetch.mutex:
                    queued = tuple(worker._Worker__taskQueue_fetch.queue)
                peakTaskRows = max(peakTaskRows, sum(len(task['params']['data']) for task in queued
                                                   if task and task['type'] == 'saveDataFetchResult'))
                peakBufferRows = max(peakBufferRows, worker._Worker__fetchRequests['validBufferLength'])
                peakRSS = max(peakRSS, mainProcess.memory_info().rss)
                peakChildRSS = max(peakChildRSS, childProcess.memory_info().rss)
                with traceLock:
                    committedHistory = writerStats['successful_history_committed']
                    allMarkerCommits = all('commit_end' in markersTrace.get(marker[0], {}) for marker in markers)
                finalReady = committedHistory >= expected and allMarkerCommits
                if ((not finalReadOnly and time.monotonic() >= nextPoll)
                        or (finalReadOnly and finalReady and not finalVerified)):
                    stage = 'isolated_visibility_SELECT'
                    with observer.cursor() as cur:
                        countStarted = time.perf_counter()
                        cur.execute('SELECT ktype,count(*) FROM klines WHERE symbol=%s GROUP BY ktype', ('BTCUSDT',))
                        totals = dict(cur.fetchall())
                        countElapsed = time.perf_counter()-countStarted
                        countMax, countTotal, countCalls = max(countMax, countElapsed), countTotal+countElapsed, countCalls+1
                        dbHistory = totals.get(market.FORMATTEDDATATYPE_FETCHED, 0)
                        markerPollStarted = time.perf_counter()
                        cur.execute('SELECT t_open FROM klines WHERE symbol=%s AND ktype=%s AND t_open=ANY(%s)',
                                    ('BTCUSDT', market.FORMATTEDDATATYPE_STREAMED, [marker[0] for marker in markers]))
                        visible = {row[0] for row in cur.fetchall()}
                        markerPollMax = max(markerPollMax, time.perf_counter()-markerPollStarted)
                    now = time.perf_counter_ns()
                    with traceLock:
                        for timestamp in visible-dbMarkers:
                            markersTrace.setdefault(timestamp, {})['db_visible'] = now
                    dbMarkers |= visible
                    if finalReadOnly:
                        finalVerified = True
                        self.assertEqual(dbHistory, expected, 'Final-only history count mismatch')
                        self.assertEqual(len(dbMarkers), markerCount, 'Final-only marker visibility mismatch')
                    nextPoll = time.monotonic()+pollSeconds
                    stage = 'original_Worker_observation'
                if time.monotonic() >= nextProgress:
                    with dataIPC._IPCAssistant__requestLock:
                        waiting = tuple(dataIPC._IPCAssistant__FARRs_MT)
                    pendingRows = sum(len(item[3]['data']) for item in waiting)
                    taskRows = sum(len(task['params']['data']) for task in queued
                                   if task and task['type'] == 'saveDataFetchResult')
                    with counts.get_lock():
                        dispatched, dispatchedChunks, pausesNow, resumesNow = counts[:]
                    print(f'WRITER progress elapsed_s={(time.perf_counter_ns()-began)/1e9:.3f} '
                          f'dispatched_rows={dispatched}/{expected} chunks={dispatchedChunks}/{actualChunks} '
                          f'pending_FARR_rows={pendingRows} task_count={len(queued)} task_rows={taskRows} '
                          f'buffer_rows={worker._Worker__fetchRequests["validBufferLength"]} '
                          f'history_rows_successfully_committed={committedHistory} '
                          f'db_rows_last_observed={dbHistory} pause={pausesNow} continue={resumesNow} '
                          f'parent_RSS_bytes={mainProcess.memory_info().rss} '
                          f'parent_RSS_delta_handoff_bytes={mainProcess.memory_info().rss-rssBase} '
                          f'producer_input_inclusive_RSS_bytes={childProcess.memory_info().rss} '
                          f'count_query_max_s={countMax:.6f}', flush=True)
                    nextProgress = time.monotonic()+(30 if finalReadOnly else 5)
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
                  f'actual_UTC_days={actualDays} actual_extent_days={(lastClose-firstOpen+1)/86400:.6f} '
                  f'input_rows={expected} output_history_rows={dbHistory} '
                  f'difference={dbHistory-expected} chunks={producedChunks} pause={pauses} continue={resumes} '
                  f'peak_task_rows_sampled={peakTaskRows} peak_buffer_rows_sampled={peakBufferRows} '
                  f'main_peak_RSS_delta_bytes={peakRSS-rssBase} producer_peak_RSS_bytes={peakChildRSS} '
                  f'all_rows_DB_visible_s={(time.perf_counter_ns()-began)/1e9:.6f}')
            print(f'WRITER observer_count_calls={countCalls} total_count_s={countTotal:.6f} '
                  f'max_count_and_MT_pump_block_s={countMax:.6f} max_marker_poll_s={markerPollMax:.6f} '
                  f'poll_after_completion_interval_s={pollSeconds}; observer SELECTs consume DB resources '
                  'and block this observer thread MT callback pumping while they execute')
            with traceLock:
                if finalReadOnly:
                    historyEnd = writerStats['history_last_commit_ns']
                    allEnd = max([historyEnd]+[markersTrace[marker[0]]['commit_end'] for marker in markers])
                    print(f'WRITER FINAL_READ_ONLY comparison_basis=successful_original_commit_return '
                          f'history_commit_completion_s={(historyEnd-began)/1e9:.6f} '
                          f'all_input_commit_completion_s={(allEnd-began)/1e9:.6f} '
                          f'final_verified_history_rows={dbHistory} final_verified_markers={len(dbMarkers)} '
                          f'observer_COUNT_batches={countCalls}; no observer query during input writes; '
                          'final COUNT/visibility time is excluded from commit completion', flush=True)
                for name, (calls, total, maximum) in sorted(timings.items()):
                    print(f'WRITER phase={name} calls={calls} total_s={total:.6f} max_s={maximum:.6f}')
                for (phase, kind), (calls, total, errors) in sorted(writeStages.items()):
                    print(f'WRITER sql_parent={phase} operation={kind} calls={calls} total_s={total:.6f} errors={errors}')
                print(f'WRITER DB_busy_checks={busy[0]} DB_busy_true={busy[1]}')
                print(f'WRITER original_gate_ns={market._PERIODICPROCESSINTERVAL_NS} '
                      f'actual_successful_saved_rows_histogram={savedRows} '
                      f'precommit_phase_rowcount_histogram={commitRows} stats={writerStats} '
                      f'successful_save_ge_gate_fraction={writerStats["ge100ms"]/max(1, writerStats["saved_calls"]):.6f} '
                      'cost includes original save through range/buffer updates and profiler overhead; '
                      'commit queue snapshots scan task references, not row contents')
                for index, marker in enumerate(markers):
                    stages = markersTrace.get(marker[0], {})
                    self.assertTrue(all(key in stages for key in ('callback', 'handler', 'db_visible')),
                                    'Marker stage trace incomplete')
                    origin = sent[index]
                    print(f'WRITER marker_open={marker[0]} '
                          f'send_to_callback_ms={(stages["callback"]-origin)/1e6:.6f} '
                          f'callback_to_handler_ms={(stages["handler"]-stages["callback"])/1e6:.6f} '
                          f'handler_to_DB_visibility_ms={(stages["db_visible"]-stages["handler"])/1e6:.6f}')
                    if all(key in stages for key in ('save_begin', 'commit_begin', 'commit_end')):
                        print(f'WRITER marker_open={marker[0]} '
                              f'handler_to_save_begin_ms={(stages["save_begin"]-stages["handler"])/1e6:.6f} '
                              f'save_begin_to_commit_begin_ms={(stages["commit_begin"]-stages["save_begin"])/1e6:.6f} '
                              f'commit_ms={(stages["commit_end"]-stages["commit_begin"])/1e6:.6f} '
                              f'send_to_commit_end_ms={(stages["commit_end"]-origin)/1e6:.6f}')
            print('Scope: real original Worker loop/periodic gates/10000-row save/pause threshold, real IPC; '
                  'constructor and config-writing initialDBRead skipped, original literal DDL extracted. '
                  'Actual source rows only, missing minutes not fabricated; fresh isolated hypertables, '
                  'not a production/compressed-history performance reproduction. Queue/memory maxima sampled; '
                  'DB visibility includes polling/query time; profiling adds overhead. '
                  'Parent handoff RSS baseline follows source preloading and optional input-reference release; '
                  'libpq/Python allocator retention or later release can distort signed RSS deltas. '
                  'Producer RSS includes its complete input copy; memory deltas are not pure queue memory. '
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
