"""Opt-in logical pipeline diagnostic using production methods and local SELECTs.

ATM_DIAG_PIPELINE=1 ATM_COLLECTION_PORT=<port>
python tests/run_tests.py test_live_history_pipeline

Logical mode uses a recording IPC boundary and starts no managers or IPC threads.
Pressure mode: ATM_DIAG_PRESSURE=1 ATM_COLLECTION_PORT=<port>, optionally
ATM_PRESSURE_DAYS=30..120 and ATM_PRESSURE_PUMP=held|continuous. It starts a
separate input producer and real local IPC threads/queues, with minimal Worker
data state; no Worker constructor, loop, settings writes, DB flush or trading.
Both modes SELECT input only and do not reproduce live-service performance.
"""

from collections import deque
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import queue
import sys
import time
import unittest


def daily_chunks(formatted):
    """Continuous UTC-day chunks; missing source rows are never fabricated."""
    chunks = []
    for row in formatted:
        if int(row[1]) - int(row[0]) != 59:
            raise ValueError('Expected production 1-minute kline bounds')
        if (not chunks or row[0] // 86400 != chunks[-1][-1][0] // 86400
                or row[0] != chunks[-1][-1][1] + 1):
            chunks.append([])
        chunks[-1].append(row)
    return chunks


def minimal_worker(ipcA):
    """Initialize data-only state; constructor, worker loop and flush never run."""
    from live.core.market_data import market
    worker = market.Worker.__new__(market.Worker)
    worker._Worker__ipcA = ipcA
    worker._Worker__taskQueue = queue.Queue()
    targets = ('kline', 'depth', 'aggTrade', 'metric')
    requests = {'active': {target: {} for target in targets},
                'pauseRequested': False, 'validBufferLength': 0}
    worker._Worker__fetchRequests = requests
    worker._Worker__fetchStatus = {f'fetchSpeed_{target}': None for target in targets}
    buffer = {'data': [], 'availableRanges': None, 'dummyRanges': None}
    worker._Worker__marketData = {'BTCUSDT': {'klines_availableRanges': None,
                                            '_fetch_klines_fill': buffer}}
    return worker, requests, buffer


def pressure_producer(queues, chunks, ready, finished, stop, paused, counters):
    """Separate process: real IPC, production formatted dispatch and pause."""
    from common.comm import ipc
    from live.core.exchange.binance_api import BinanceAPIManager
    from live.core.market_data import market
    assistant = ipc.IPCAssistant('BINANCEAPI', queues)
    api = BinanceAPIManager.__new__(BinanceAPIManager)
    api.ipcA = assistant
    api._BinanceAPIManager__binance_visionExecutor = None
    api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False

    def send(requester, requestID, symbol, target, fetchTargetRanges):
        if requester != 'DATAMANAGER' or symbol != 'BTCUSDT' or target != 'kline':
            raise ValueError('Unexpected diagnostic request')
        try:
            for index, chunk in enumerate(chunks):
                if stop.is_set():
                    break
                task = {'status': 'formatted', 'fetchTarget': (None, []), 'data': [chunk]}
                api._BinanceAPIManager__handleFetchTask_VISION_kline('BTCUSDT', 'dm', task, False, requestID)
                if task['status'] != 'complete':
                    break
                with counters.get_lock():
                    counters[0] += len(chunk)
                    counters[1] += 1
                if index + 1 == max(1, len(chunks) // 2):
                    marker = chunks[-1][-1][:-1] + (market.FORMATTEDDATATYPE_STREAMED,)
                    with counters.get_lock():
                        counters[2] = time.perf_counter_ns()
                    assistant.sendFAR('DATAMANAGER', 'onKlineStreamReceival',
                                      {'symbol': 'BTCUSDT', 'kline': marker})
        finally:
            finished.set()

    try:
        assistant.addFARHandler('fetchData', send, executionThread=ipc._THREADTYPE_MT,
                                immediateResponse=False)
        assistant.addFARHandler('pauseMarketDataFetch', api._BinanceAPIManager__far_pauseMarketDataFetch,
                                executionThread=ipc._THREADTYPE_MT, immediateResponse=False)
        ready.set()
        deadline = time.monotonic() + 60
        while not stop.is_set() and time.monotonic() < deadline:
            assistant.processFARs()
            if api._BinanceAPIManager__binance_fetchRequests_dmCausePause:
                paused.set()
            stop.wait(0.01)
    finally:
        assistant.terminate()
        # The test parent may abort with undelivered diagnostic messages. Never
        # let multiprocessing feeder-thread flushing block child shutdown.
        for channel in queues.values():
            channel.cancel_join_thread()
            channel.close()


def unique_bytes(value):
    """Recursive sys.getsizeof sum with shared Python identities counted once."""
    seen = set()

    def size(item):
        if id(item) in seen:
            return 0
        seen.add(id(item))
        total = sys.getsizeof(item)
        if isinstance(item, dict):
            total += sum(size(key) + size(val) for key, val in item.items())
        elif isinstance(item, (list, tuple, deque)):
            total += sum(size(val) for val in item)
        return total

    return size(value)


class RecordingIPC:
    """Only the IPC boundary is substituted; no production method is replaced."""
    def __init__(self):
        self.results = deque()
        self.pause = deque()

    def sendFARR(self, targetProcess, functionResult, requestID, complete):
        if targetProcess != 'DATAMANAGER':
            raise AssertionError('Unexpected IPC result target')
        # Production IPC serializes remote/process payloads. Keep an independent
        # deserialized graph here without opening a real IPC connection.
        result = pickle.loads(pickle.dumps(functionResult, protocol=pickle.HIGHEST_PROTOCOL))
        self.results.append((requestID, result))

    def sendFAR(self, targetProcess, functionID, functionParams, farrHandler):
        if (targetProcess, functionID) == ('BINANCEAPI', 'pauseMarketDataFetch'):
            self.pause.append('DATAMANAGER')
        elif (targetProcess, functionID) != ('GUI', 'onFetchStatusUpdate'):
            raise AssertionError('Unexpected IPC command')

    def sendPRDEDIT(self, targetProcess, prdAddress, prdContent):
        if (targetProcess, prdAddress) != ('GUI', 'FETCHSTATUS'):
            raise AssertionError('Unexpected IPC state update')


class LiveHistoryPipelineTests(unittest.TestCase):
    def test_logical_history_pipeline(self):
        if os.environ.get('ATM_DIAG_PIPELINE') != '1':
            self.skipTest('Requires ATM_DIAG_PIPELINE=1 and ATM_COLLECTION_PORT')
        try:
            port = int(os.environ['ATM_COLLECTION_PORT'])
        except (KeyError, ValueError):
            self.fail('ATM_COLLECTION_PORT must be an explicit integer')
        self.assertTrue(1 <= port <= 65535)

        from live.core.exchange.binance_api import BinanceAPIManager
        from live.core.market_data import market
        import psycopg2

        conn = None
        try:
            path = Path(__file__).resolve().parents[2] / 'sys/configs/live/core/dmConfig.config'
            config = json.loads(path.read_text(encoding='utf-8'))
            conn = psycopg2.connect(
                host='127.0.0.1', port=port, dbname=config['pg_dbName'],
                user=config['pg_user'], password=config['pg_password'], connect_timeout=5,
                options='-c default_transaction_read_only=on -c statement_timeout=10000')
            conn.set_session(readonly=True, autocommit=True)
            with conn.cursor() as cur:
                cur.execute('SELECT t_open FROM klines WHERE symbol=%s AND ktype=%s '
                            'ORDER BY time DESC LIMIT 1', ('BTCUSDT', market.FORMATTEDDATATYPE_FETCHED))
                latest = cur.fetchone()
                if latest is None:
                    self.fail('No fetched BTCUSDT kline rows available')
                upper = int(latest[0]) + 60
                lower = upper - 30 * 86400
                cur.execute('SELECT t_open,t_close,p_open,p_high,p_low,p_close,ntrades,v,q,v_tb,q_tb '
                            'FROM klines WHERE symbol=%s AND ktype=%s AND time >= %s AND time < %s '
                            'ORDER BY time LIMIT 43200',
                            ('BTCUSDT', market.FORMATTEDDATATYPE_FETCHED,
                             datetime.fromtimestamp(lower, timezone.utc),
                             datetime.fromtimestamp(upper, timezone.utc)))
                rows = cur.fetchall()
                self.assertTrue(rows, 'No rows in the bounded 30-day window')
                self.assertTrue(all(all(value is not None for value in row) for row in rows),
                                'Fetched rows contain NULL; cannot construct faithful formatted input')
                # Only numeric cumulative statistics for the production batch
                # query, restricted to this database. Query texts/user IDs never
                # leave PostgreSQL; parameters also avoid matching this SELECT.
                try:
                    cur.execute('SELECT stats_reset FROM pg_stat_statements_info')
                    statsReset = cur.fetchone()[0]
                    cur.execute('SELECT coalesce(sum(calls),0), coalesce(sum(total_exec_time),0), '
                                'sum(total_exec_time)/nullif(sum(calls),0), '
                                'min(min_exec_time), max(max_exec_time), coalesce(sum(rows),0) '
                                'FROM pg_stat_statements '
                                'WHERE dbid=(SELECT oid FROM pg_database WHERE datname=current_database()) '
                                'AND strpos(lower(query),%s)>0 AND strpos(lower(query),%s)>0 '
                                'AND strpos(lower(query),%s)>0',
                                ('show_chunks', 'decompress_chunk(', 'target_chunks'))
                    stats = cur.fetchone()
                    print(f'production_batch cumulative: calls={stats[0]} total_exec_time_ms={stats[1]} '
                          f'mean_exec_time_ms_weighted={stats[2]} min_exec_time_ms={stats[3]} '
                          f'max_exec_time_ms={stats[4]} rows={stats[5]} stats_reset={statsReset}')
                except Exception:
                    print('pg_stat_statements: unsupported or unavailable; continuing')

                # Only target_chunks from the production pre-write lookup.
                # Repeat each successful SELECT three times, never retry errors.
                days = {}
                for row in rows:
                    days.setdefault(int(row[0]) // 86400, []).append(row)
                fullDay = next((day for day in days.values()
                                if len(day) == 1440
                                and int(day[0][0]) % 86400 == 0
                                and all(int(row[0]) == int(day[0][0]) + index * 60
                                        for index, row in enumerate(day))), None)
                inputs = ((1440, fullDay), (10000, rows[:10000] if len(rows) >= 10000 else None))
                stopped = False
                for count, candidate in inputs:
                    if stopped:
                        break
                    if candidate is None:
                        print(f'target_chunks SELECT input={count} skipped: insufficient actual rows/full UTC day')
                        continue
                    for repeat in range(1, 4):
                        began = time.perf_counter()
                        try:
                            cur.execute('WITH target_chunks AS ('
                                        'SELECT DISTINCT show_chunks(h_name::regclass, '
                                        'newer_than => to_timestamp(ts_val - 1), '
                                        'older_than => to_timestamp(ts_val + 1))::text AS c_name '
                                        'FROM (SELECT unnest(%s::text[]) AS h_name, '
                                        'unnest(%s::bigint[]) AS ts_val) AS s) '
                                        'SELECT c_name FROM target_chunks',
                                        (['klines'] * count, [int(row[0]) for row in candidate]))
                            candidates = cur.fetchall()
                            print(f'target_chunks SELECT: input={count} repeat={repeat}/3 '
                                  f'chunks={len(candidates)} elapsed_s={time.perf_counter() - began:.6f}')
                        except Exception as error:
                            print(f'target_chunks SELECT stopped ({type(error).__name__}); '
                                  f'input={count} repeat={repeat}/3 '
                                  f'elapsed_s={time.perf_counter() - began:.6f}; no retry; details suppressed')
                            stopped = True
                            break
        except self.failureException:
            raise
        except Exception as error:
            raise self.failureException(f'Local read-only DB input unavailable ({type(error).__name__}); '
                                        'details suppressed') from None
        finally:
            if conn is not None:
                conn.close()

        # Preserve real values and ordering, add production closed/source fields.
        formatted = [tuple(row) + (True, market.FORMATTEDDATATYPE_FETCHED) for row in rows]
        self.assertGreaterEqual(len(formatted), market._FETCHPAUSETHRESHOLD + 1,
                                'Need more actual rows than the unchanged production pause threshold')
        # Daily Vision ZIPs normally contribute one formatted chunk. Split at
        # UTC date boundaries and actual gaps; do not fabricate absent minutes.
        chunks = daily_chunks(formatted)
        print(f'Actual DB input: rows={len(formatted)} chunks={len(chunks)} '
              f'window_limit_days=30 first_open={formatted[0][0]} last_open={formatted[-1][0]} '
              f'formatted_unique_python_bytes={unique_bytes(formatted)} '
              f'production_pause_threshold={market._FETCHPAUSETHRESHOLD}')
        boundary = RecordingIPC()
        api = BinanceAPIManager.__new__(BinanceAPIManager)
        api.ipcA = boundary
        api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
        # DBVF reads this field even for formatted status; no executor is created.
        api._BinanceAPIManager__binance_visionExecutor = None
        worker, requests, buffer = minimal_worker(boundary)
        request = {'type': 'FILL', 'symbol': 'BTCUSDT', 'fetchedRanges': [],
                   'fetchTargetRanges': [[formatted[0][0], formatted[-1][1]]]}
        requests['active']['kline'][7] = request
        taskQueue = worker._Worker__taskQueue

        def report(stage):
            queued = list(taskQueue.queue)  # Single-threaded diagnostic, no concurrent mutation.
            queuedRows = sum(len(task['params']['data']) for task in queued
                             if task['type'] == 'saveDataFetchResult')
            ipcRows = sum(len(result['data']) for _, result in boundary.results)
            print(f'{stage}: IPC_rows={ipcRows} task_rows={queuedRows} '
                  f'buffer_rows={len(buffer["data"])} validBufferLength={requests["validBufferLength"]} '
                  f'pauseRequested={requests["pauseRequested"]} '
                  f'api_pause={api._BinanceAPIManager__binance_fetchRequests_dmCausePause} '
                  f'IPC_task_buffer_unique_python_bytes='
                  f'{unique_bytes((boundary.results, queued, buffer))}')

        for chunk in chunks:
            fetchTask = {'status': 'formatted', 'fetchTarget': (None, []), 'data': [chunk]}
            api._BinanceAPIManager__handleFetchTask_VISION_kline('BTCUSDT', 'dm', fetchTask, False, 7)
            self.assertEqual(fetchTask['status'], 'complete')
        self.assertEqual(len(boundary.results), len(chunks))
        self.assertEqual(requests['validBufferLength'], 0)
        self.assertFalse(requests['pauseRequested'])
        report('after_original_dispatch_before_callbacks')
        streamAfter = len(chunks) // 2
        for index in range(len(chunks)):
            requestID, result = boundary.results.popleft()
            worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', requestID, result)
            if index + 1 == streamAfter:
                streamMarker = formatted[-1][:-1] + (market.FORMATTEDDATATYPE_STREAMED,)
                worker._Worker__far_onKlineStreamReceival('BINANCEAPI', 'BTCUSDT', streamMarker)
        self.assertEqual(requests['validBufferLength'], 0)
        self.assertFalse(requests['pauseRequested'])
        report('after_callbacks_before_save_handlers')

        pauseAt = None
        streamPosition = None
        position = 0
        while not taskQueue.empty():
            task = taskQueue.get_nowait()
            position += 1
            if task['type'] == 'onDataStreamReceival':
                streamPosition = position
                # Observe actual FIFO dequeue; do not execute downstream stream
                # handling, periodic DB flushes, or any DB-writing method.
                continue
            worker._Worker__th_saveDataFetchResult(task)
            if requests['pauseRequested'] and pauseAt is None:
                pauseAt = position
                report('pause_requested_before_pause_callback')
                self.assertEqual(len(boundary.pause), 1)
                api._BinanceAPIManager__far_pauseMarketDataFetch(boundary.pause.popleft())
                report('after_original_pause_callback')
                blocked = {'status': 'formatted', 'fetchTarget': (None, []), 'data': [chunks[-1]]}
                api._BinanceAPIManager__handleFetchTask_VISION_kline('BTCUSDT', 'dm', blocked, False, 7)
                self.assertEqual(blocked['status'], 'formatted')
                self.assertFalse(boundary.results)
        self.assertEqual(streamPosition, streamAfter + 1)
        self.assertIsNotNone(pauseAt)
        self.assertEqual(requests['validBufferLength'], len(formatted))
        self.assertEqual(len(buffer['data']), len(formatted))
        report('after_all_save_handlers')
        print(f'FIFO: history_tasks={len(chunks)} stream_dequeue_position={streamPosition} '
              f'history_tasks_ahead_of_stream={streamAfter} pause_requested_at_position={pauseAt}')
        print('Scope: deterministic delayed IPC delivery; original methods/threshold unchanged. '
              'Memory is unique Python object size, excluding allocator/RSS, wire buffers and other processes. '
              'No real-time latency, throughput, full manager loop, or DB-write performance claim.')


class LiveHistoryPressureTests(unittest.TestCase):
    def test_real_local_ipc_pressure(self):
        """Original local IPC to save handler only; no Worker loop or DB writes."""
        if os.environ.get('ATM_DIAG_PRESSURE') != '1':
            self.skipTest('Requires ATM_DIAG_PRESSURE=1 and ATM_COLLECTION_PORT')
        try:
            port = int(os.environ['ATM_COLLECTION_PORT'])
            days = int(os.environ.get('ATM_PRESSURE_DAYS', '30'))
        except (KeyError, ValueError):
            self.fail('Explicit integer PORT required; optional DAYS must be an integer')
        self.assertTrue(1 <= port <= 65535 and 30 <= days <= 120)
        pumpMode = os.environ.get('ATM_PRESSURE_PUMP', 'held')
        self.assertIn(pumpMode, ('held', 'continuous'))
        from common.comm import ipc
        from live.core.market_data import market
        import psycopg2
        import psutil

        conn = None
        try:
            path = Path(__file__).resolve().parents[2] / 'sys/configs/live/core/dmConfig.config'
            config = json.loads(path.read_text(encoding='utf-8'))
            conn = psycopg2.connect(
                host='127.0.0.1', port=port, dbname=config['pg_dbName'],
                user=config['pg_user'], password=config['pg_password'], connect_timeout=5,
                options='-c default_transaction_read_only=on -c statement_timeout=10000')
            conn.set_session(readonly=True, autocommit=True)
            with conn.cursor() as cur:
                cur.execute('SELECT t_open FROM klines WHERE symbol=%s AND ktype=%s '
                            'ORDER BY time DESC LIMIT 1', ('BTCUSDT', market.FORMATTEDDATATYPE_FETCHED))
                latest = cur.fetchone()
                self.assertIsNotNone(latest, 'No fetched BTCUSDT input')
                upper = int(latest[0]) + 60
                cur.execute('SELECT t_open,t_close,p_open,p_high,p_low,p_close,ntrades,v,q,v_tb,q_tb '
                            'FROM klines WHERE symbol=%s AND ktype=%s AND time >= %s AND time < %s '
                            'ORDER BY time LIMIT %s',
                            ('BTCUSDT', market.FORMATTEDDATATYPE_FETCHED,
                             datetime.fromtimestamp(upper - days * 86400, timezone.utc),
                             datetime.fromtimestamp(upper, timezone.utc), days * 1440))
                rows = cur.fetchall()
        except self.failureException:
            raise
        except Exception as error:
            raise self.failureException(f'Read-only local input failed ({type(error).__name__}); '
                                        'details suppressed') from None
        finally:
            if conn is not None:
                conn.close()
        self.assertTrue(all(all(value is not None for value in row) for row in rows),
                        'Fetched rows contain NULL')
        formatted = [tuple(row) + (True, market.FORMATTEDDATATYPE_FETCHED) for row in rows]
        del rows
        self.assertGreater(len(formatted), market._FETCHPAUSETHRESHOLD + 1440,
                           'Actual input must leave a further chunk after unchanged production pause threshold')
        chunks = daily_chunks(formatted)
        print(f'PRESSURE input: bounded_days={days} actual_rows={len(formatted)} UTC_chunks={len(chunks)}')

        context = multiprocessing.get_context('spawn')
        queues = {name: context.Queue() for name in ('DATAMANAGER', 'BINANCEAPI', 'GUI')}
        ready, finished, stop, paused = (context.Event() for _ in range(4))
        counters = context.Array('q', 3)  # Dispatch rows/chunks and marker-send clock.
        producer = context.Process(target=pressure_producer,
                                   args=(queues, chunks, ready, finished, stop, paused, counters))
        assistants = []
        deadline = time.monotonic() + 60
        exitCode = None
        try:
            dataIPC = ipc.IPCAssistant('DATAMANAGER', queues)
            assistants.append(dataIPC)
            guiIPC = ipc.IPCAssistant('GUI', queues)
            assistants.append(guiIPC)
            guiIPC.addFARHandler('onFetchStatusUpdate', lambda requester: None,
                                 executionThread=ipc._THREADTYPE_AT, immediateResponse=True)
            worker, requests, buffer = minimal_worker(dataIPC)
            tasks = worker._Worker__taskQueue
            dataIPC.addFARHandler('onKlineStreamReceival', worker._Worker__far_onKlineStreamReceival,
                                  executionThread=ipc._THREADTYPE_AT, immediateResponse=False)
            producer.start()
            self.assertTrue(ready.wait(max(0, deadline - time.monotonic())), 'Producer readiness timeout')
            mainProcess, childProcess = psutil.Process(), psutil.Process(producer.pid)
            mainBase, childBase = mainProcess.memory_info().rss, childProcess.memory_info().rss
            observationStart = time.perf_counter()

            def pending():
                with dataIPC._IPCAssistant__requestLock:
                    return tuple(dataIPC._IPCAssistant__FARRs_MT)

            def queued_tasks():
                with tasks.mutex:
                    return list(tasks.queue)

            def report(stage):
                callbacks = pending()
                queued = queued_tasks()
                pendingRows = sum(len(item[3]['data']) for item in callbacks)
                taskRows = sum(len(task['params']['data']) for task in queued
                               if task['type'] == 'saveDataFetchResult')
                with counters.get_lock():
                    sentRows, sentChunks = counters[:2]
                # qsize is platform-dependent and approximate. Row accounting
                # includes feeder/pipe/receiver transit, not just the receive queue.
                try:
                    receiving = queues['DATAMANAGER'].qsize()
                except (NotImplementedError, OSError):
                    receiving = 'unavailable'
                sample = buffer['data'][:128]
                if not sample and callbacks:
                    sample = callbacks[0][3]['data'][:128]
                if not sample:
                    sample = next((task['params']['data'][:128] for task in queued
                                   if task['type'] == 'saveDataFetchResult'), [])
                meanBytes = unique_bytes(sample) / len(sample) if sample else 0
                observedRows = pendingRows + taskRows + len(buffer['data'])
                print(f'PRESSURE {stage}: controlled_elapsed_s={time.perf_counter()-observationStart:.6f} '
                      f'callback_pump={pumpMode} sent_rows={sentRows} sent_chunks={sentChunks} '
                      f'receive_queue_qsize_approx={receiving} pending_FARR={len(callbacks)} '
                      f'pending_FARR_rows={pendingRows} task_count={len(queued)} task_rows={taskRows} '
                      f'buffer_rows={len(buffer["data"])} validBufferLength={requests["validBufferLength"]} '
                      f'transit_rows_estimate={max(0, sentRows-observedRows)} '
                      f'pauseRequested={requests["pauseRequested"]} original_api_pause={paused.is_set()} '
                      f'main_RSS_delta_bytes={mainProcess.memory_info().rss-mainBase} '
                      f'producer_RSS_delta_bytes={childProcess.memory_info().rss-childBase} '
                      f'sampled_rows={len(sample)} estimated_observed_row_python_bytes={int(meanBytes*observedRows)}')

            requestID = dataIPC.sendFAR('BINANCEAPI', 'fetchData',
                                       {'symbol': 'BTCUSDT', 'target': 'kline',
                                        'fetchTargetRanges': [[formatted[0][0], formatted[-1][1]]]},
                                       farrHandler=worker._Worker__farr_getDataFetchRequestResult)
            self.assertIsNotNone(requestID)
            requests['active']['kline'][requestID] = {
                'type': 'FILL', 'symbol': 'BTCUSDT', 'fetchedRanges': [],
                'fetchTargetRanges': [[formatted[0][0], formatted[-1][1]]]}
            # Optional continuous pumping keeps the actual MT callback affinity;
            # save handlers still run only in the separate observation phase.
            reportedTransit = False
            while time.monotonic() < deadline:
                self.assertTrue(producer.is_alive(), 'Producer exited before observation completed')
                if pumpMode == 'continuous':
                    dataIPC.processFARRs()
                with counters.get_lock():
                    sentRows = counters[0]
                queued = queued_tasks()
                accounted = (sum(len(item[3]['data']) for item in pending())
                             + sum(len(task['params']['data']) for task in queued
                                   if task['type'] == 'saveDataFetchResult'))
                if sentRows and not reportedTransit:
                    report('during_actual_local_IPC_delivery')
                    reportedTransit = True
                if (finished.is_set() and accounted == sentRows
                        and any(task['type'] == 'onDataStreamReceival' for task in queued)):
                    break
                time.sleep(0.01)
            else:
                self.fail('Bounded IPC delivery timeout')
            report('received_before_MT_callback_pump')
            self.assertEqual(requests['validBufferLength'], 0)
            dataIPC.processFARRs()
            report('after_original_MT_callbacks')
            streamPosition, pausePosition, position, afterPauseRows = None, None, 0, 0
            while not tasks.empty():
                self.assertLess(time.monotonic(), deadline, 'Save-handler observation timeout')
                task = tasks.get_nowait()
                position += 1
                if task['type'] == 'onDataStreamReceival':
                    streamPosition = position
                    with counters.get_lock():
                        markerSent = counters[2]
                    print(f'PRESSURE controlled_marker_send_to_task_dequeue_ms='
                          f'{(time.perf_counter_ns()-markerSent)/1e6:.6f}')
                    continue  # Observe ordering only: never start stream writes.
                if pausePosition is not None:
                    afterPauseRows += len(task['params']['data'])
                worker._Worker__th_saveDataFetchResult(task)
                if requests['pauseRequested'] and pausePosition is None:
                    pausePosition = position
                    report('threshold_before_original_pause_delivery')
                    self.assertTrue(paused.wait(max(0, deadline - time.monotonic())),
                                    'Original API pause callback not observed within deadline')
                    report('after_original_pause_callback')
            self.assertIsNotNone(streamPosition)
            self.assertIsNotNone(pausePosition)
            self.assertGreater(afterPauseRows, 0, 'Need queued rows remaining after the pause threshold')
            self.assertEqual(requests['validBufferLength'], len(formatted))
            report('all_queued_history_reached_save_buffer')
            print(f'PRESSURE FIFO: actual_stream_task_position={streamPosition} '
                  f'pause_threshold_task_position={pausePosition} prequeued_rows_processed_after_pause={afterPauseRows}')
            print(f'Scope: separate-process real local IPC; callback pump={pumpMode}; '
                  'minimal Worker state and manually invoked save handlers only. Worker constructor, '
                  'settings, production loop, periodic scheduling, DB flush/DDL/DML never run. '
                  'DB access was SELECT-only input. RSS is observed process memory; Python size is '
                  'sample-based estimate excluding wire/allocator overhead. Not live-service performance reproduction.')
        finally:
            stop.set()
            if producer.pid is not None:
                producer.join(3)
                if producer.is_alive():
                    print('PRESSURE cleanup: producer did not stop normally; terminating within watchdog bound')
                    producer.terminate()
                    producer.join(3)
                if producer.is_alive():
                    print('PRESSURE cleanup: termination incomplete; killing producer within watchdog bound')
                    producer.kill()
                    producer.join(3)
            for assistant in reversed(assistants):
                assistant.terminate()
            for channel in queues.values():
                channel.cancel_join_thread()
                channel.close()
            if producer.pid is not None and not producer.is_alive():
                exitCode = producer.exitcode
                producer.close()
        self.assertEqual(exitCode, 0, 'Producer required forced shutdown or exited abnormally')
