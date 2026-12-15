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
    from common.comm import ipc
    worker = market.Worker.__new__(market.Worker)
    worker._Worker__ipcA = ipcA
    targets = ('kline', 'depth', 'aggTrade', 'metric')
    requests = {'active': {target: {} for target in targets},
                'pauseRequested': False, 'validBufferLength': 0}
    worker._Worker__fetchRequests = requests
    worker._Worker__initializeFetchDispatchState()
    worker._Worker__dmConfig = {'print_Update': False, 'print_Warning': False, 'print_Error': False}
    if hasattr(ipcA, 'addFARHandler'):
        ipcA.addFARHandler('probeMarketDataFetchDispatches', worker._Worker__far_probeMarketDataFetchDispatches,
                           executionThread=ipc._THREADTYPE_AT, immediateResponse=False)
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
    api._BinanceAPIManager__initializeFetchDispatchState()
    pendingRequests = deque()

    def send(requester, requestID, symbol, target, fetchTargetRanges):
        if requester != 'DATAMANAGER' or symbol != 'BTCUSDT' or target != 'kline':
            raise ValueError('Unexpected diagnostic request')
        pendingRequests.append([requestID, 0])

    try:
        assistant.addFARHandler('fetchData', send, executionThread=ipc._THREADTYPE_MT,
                                immediateResponse=False)
        for functionID in ('pauseMarketDataFetch', 'continueMarketDataFetch', 'acknowledgeMarketDataFetch'):
            assistant.addFARHandler(functionID, getattr(api, '_BinanceAPIManager__far_'+functionID),
                                    executionThread=ipc._THREADTYPE_MT, immediateResponse=False)
        ready.set()
        deadline = time.monotonic() + 60
        while not stop.is_set() and time.monotonic() < deadline:
            assistant.processFARs()
            if api._BinanceAPIManager__binance_fetchRequests_dmCausePause:
                paused.set()
                finished.set()
            if pendingRequests and not finished.is_set():
                requestID, index = pendingRequests[0]
                task = {'status': 'formatted', 'fetchTarget': (None, []), 'data': [chunks[index]]}
                api._BinanceAPIManager__handleFetchTask_VISION_kline('BTCUSDT', 'dm', task, False, requestID)
                if task['status'] == 'complete':
                    with counters.get_lock():
                        counters[0] += len(chunks[index])
                        counters[1] += 1
                    pendingRequests[0][1] += 1
                    if index == 0:
                        marker = chunks[-1][-1][:-1] + (market.FORMATTEDDATATYPE_STREAMED,)
                        with counters.get_lock():
                            counters[2] = time.perf_counter_ns()
                        assistant.sendFAR('DATAMANAGER', 'onKlineStreamReceival',
                                          {'symbol': 'BTCUSDT', 'kline': marker})
                    if index+1 == len(chunks):
                        pendingRequests.popleft()
                        finished.set()
                if api._BinanceAPIManager__fetchDispatchRows >= 14400:
                    finished.set()
                elif task['status'] != 'complete' and api._BinanceAPIManager__fetchDispatchRows:
                    finished.set()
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


def backlog_producer(queues, limits, ready, finished, stop, slots, counters, result, deadline):
    """Read one UTC day at a time; never transfer preloaded history at spawn."""
    import psutil
    import psycopg2
    from multiprocessing.reduction import ForkingPickler
    from common.comm import ipc
    from live.core.exchange.binance_api import BinanceAPIManager
    assistant = ipc.IPCAssistant('BINANCEAPI', queues)
    process = psutil.Process()
    api = BinanceAPIManager.__new__(BinanceAPIManager)
    api.ipcA = assistant
    api._BinanceAPIManager__binance_visionExecutor = None
    api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
    api._BinanceAPIManager__initializeFetchDispatchState()
    layouts = (
        ('kline', 'klines', '2019-09-08', 'ktype',
         't_open,t_close,p_open,p_high,p_low,p_close,ntrades,v,q,v_tb,q_tb'),
        ('depth', 'depths', '2023-01-01', 'dtype',
         't_open,t_close,bids5,bids4,bids3,bids2,bids1,bids0,asks0,asks1,asks2,asks3,asks4,asks5'),
        ('aggTrade', 'aggtrades', '2019-12-31', 'attype',
         't_open,t_close,quantity_buy,quantity_sell,ntrades_buy,ntrades_sell,notional_buy,notional_sell'))
    reason = 'not_started'
    conn = None

    def permitted():
        nonlocal reason
        if stop.is_set():
            reason = 'parent_stop'
        elif time.monotonic() >= deadline:
            reason = '300s_limit'
        elif psutil.virtual_memory().available < 8 * 1024**3:
            reason = 'available_memory_below_8GiB'
        elif process.memory_info().rss >= 1024**3:
            reason = 'producer_RSS_1GiB'
        else:
            return True
        return False

    def send(requester, requestID):
        nonlocal conn, reason
        try:
            config = json.loads((Path(__file__).resolve().parents[2] /
                                 'sys/configs/live/core/dmConfig.config').read_text(encoding='utf-8'))
            conn = psycopg2.connect(host='127.0.0.1', port=10000, dbname=config['pg_dbName'],
                                    user=config['pg_user'], password=config['pg_password'], connect_timeout=5,
                                    options='-c default_transaction_read_only=on -c statement_timeout=10000')
            conn.set_session(readonly=True)
            upper = int(datetime(2026, 12, 13, tzinfo=timezone.utc).timestamp())
            for index, (target, table, start, source, columns) in enumerate(layouts):
                if not limits[index]:
                    continue
                sampled = False
                lower = int(datetime.strptime(start, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp())
                handler = getattr(api, '_BinanceAPIManager__handleFetchTask_VISION_' + target)
                while lower < upper and permitted():
                    with counters.get_lock():
                        remaining = limits[index] - counters[index]
                    if remaining <= 0:
                        break
                    with conn.cursor(name='backlog_day') as cur:
                        cur.itersize = 1440
                        cur.execute(f'SELECT {columns},{source} FROM {table} '
                                    f'WHERE symbol=%s AND time >= %s AND time < %s AND {source} IN (0,1) '
                                    'ORDER BY time LIMIT %s',
                                    ('BTCUSDT', datetime.fromtimestamp(lower, timezone.utc),
                                     datetime.fromtimestamp(min(lower + 86400, upper), timezone.utc),
                                     min(1440, remaining)))
                        rows = cur.fetchmany(1440)
                    conn.commit()  # End the read-only day transaction/cursor.
                    formatted = [tuple(row[:-1]) + (True, row[-1]) for row in rows]
                    del rows
                    for chunk in daily_chunks(formatted):
                        while permitted() and not slots.acquire(timeout=0.1):
                            pass
                        if not permitted():
                            break
                        task = {'status': 'formatted', 'fetchTarget': (None, []), 'data': [chunk]}
                        if not sampled:
                            envelope = ('BINANCEAPI', ipc._MESSAGETYPE_FARR,
                                        ({'target': target, 'fetchedRange': [chunk[0][0], chunk[-1][1]],
                                          'status': 'fetching', 'data': chunk}, requestID, False))
                            wire_size = len(ForkingPickler.dumps(envelope))
                            print(f'BACKLOG producer_sample PID={os.getpid()} target={target} rows={len(chunk)} '
                                  f'source0={sum(row[-1] == 0 for row in chunk)} '
                                  f'source1={sum(row[-1] == 1 for row in chunk)} '
                                  f'actual_queue_envelope_pickle_bytes={wire_size} '
                                  f'chunk_unique_python_bytes={unique_bytes(chunk)} '
                                  f'producer_RSS={process.memory_info().rss}', flush=True)
                            del envelope
                            sampled = True
                        while permitted():
                            assistant.processFARs()
                            handler('BTCUSDT', 'dm', task, False, requestID)
                            if task['status'] == 'complete':
                                break
                            if api._BinanceAPIManager__binance_fetchRequests_dmCausePause:
                                reason = 'history_paused_at_receiver_threshold'
                                return
                            stop.wait(0.01)
                        if task['status'] != 'complete':
                            return
                        with counters.get_lock():
                            counters[index] += len(chunk)
                            counters[3] += 1
                    lower += 86400
                if not permitted():
                    break
            if permitted():
                reason = 'actual_data_exhausted_or_requested_limits_reached'
        except Exception as error:
            reason = 'producer_error_' + type(error).__name__
        finally:
            if conn is not None:
                conn.close()
            result.put(reason)
            finished.set()

    try:
        assistant.addFARHandler('backlogFetch', send, executionThread=ipc._THREADTYPE_MT,
                                immediateResponse=False)
        for functionID in ('pauseMarketDataFetch', 'continueMarketDataFetch', 'acknowledgeMarketDataFetch'):
            assistant.addFARHandler(functionID, getattr(api, '_BinanceAPIManager__far_'+functionID),
                                    executionThread=ipc._THREADTYPE_MT, immediateResponse=False)
        ready.set()
        while not stop.is_set() and time.monotonic() < deadline:
            assistant.processFARs()
            stop.wait(0.01)
    finally:
        assistant.terminate()
        for channel in queues.values():
            channel.cancel_join_thread()
            channel.close()


class RecordingIPC:
    """Only the IPC boundary is substituted; no production method is replaced."""
    def __init__(self):
        self.results = deque()
        self.pause = deque()
        self.commands = deque()
        self.probes = deque()

    def addFARHandler(self, *args, **kwargs):
        pass

    def sendFARR(self, targetProcess, functionResult, requestID, complete):
        if targetProcess != 'DATAMANAGER':
            raise AssertionError('Unexpected IPC result target')
        # Production IPC serializes remote/process payloads. Keep an independent
        # deserialized graph here without opening a real IPC connection.
        result = pickle.loads(pickle.dumps(functionResult, protocol=pickle.HIGHEST_PROTOCOL))
        self.results.append((requestID, result))

    def sendFAR(self, targetProcess, functionID, functionParams, farrHandler):
        if targetProcess == 'BINANCEAPI':
            if functionID == 'pauseMarketDataFetch':
                self.pause.append('DATAMANAGER')
            self.commands.append((functionID, functionParams or {}))
        elif (targetProcess, functionID) == ('DATAMANAGER', 'probeMarketDataFetchDispatches'):
            self.probes.append(functionParams)
        elif (targetProcess, functionID) != ('GUI', 'onFetchStatusUpdate'):
            raise AssertionError('Unexpected IPC command')

    def sendPRDEDIT(self, targetProcess, prdAddress, prdContent):
        if (targetProcess, prdAddress) != ('GUI', 'FETCHSTATUS'):
            raise AssertionError('Unexpected IPC state update')


class LiveHistoryFlowControlTests(unittest.TestCase):
    def loop_worker(self):
        from concurrent.futures import ThreadPoolExecutor
        from edge_dispatch import _worker
        worker, _ = _worker()
        worker._Worker__marketData = {}
        worker._Worker__periodicProcesses = {}
        worker._Worker__periodicProcess_lastRun_ns = 0
        worker._Worker__taskPool = ThreadPoolExecutor(max_workers=1)
        worker._Worker__pgCursor_write = None
        worker._Worker__pgConn_write = None
        class Pool:
            def closeall(self):
                pass
        worker._Worker__pgPool = Pool()
        return worker

    def api(self):
        from live.core.exchange.binance_api import BinanceAPIManager
        api = BinanceAPIManager.__new__(BinanceAPIManager)
        api.ipcA = RecordingIPC()
        api._BinanceAPIManager__binance_visionExecutor = None
        api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
        api._BinanceAPIManager__initializeFetchDispatchState()
        return api

    def test_bounded_lossless_dispatch_pause_resume(self):
        from edge_inputs import kline, T
        api = self.api()
        rows = [kline(T+60*index) for index in range(30001)]
        task = {'status': 'formatted', 'data': [rows], 'fetchTarget': (None, [])}
        dispatch = api._BinanceAPIManager__handleFetchTask_VISION_kline
        for _ in range(11):
            dispatch('BTCUSDT', 'dm', task, True, 7)
        self.assertEqual(api._BinanceAPIManager__fetchDispatchRows, 14400)
        self.assertEqual(len(api.ipcA.results), 10)
        self.assertEqual(task['_dispatchRow'], 14400)
        api._BinanceAPIManager__far_pauseMarketDataFetch('DATAMANAGER')
        dispatch('BTCUSDT', 'dm', task, True, 7)
        self.assertEqual(task['_dispatchRow'], 14400)
        observed = []
        while api.ipcA.results:
            _, result = api.ipcA.results.popleft()
            observed.extend(result['data'])
            api._BinanceAPIManager__far_acknowledgeMarketDataFetch('DATAMANAGER', [result['dispatchID']])
        api._BinanceAPIManager__far_continueMarketDataFetch('DATAMANAGER')
        completions = []
        for _ in range(30):
            if task['status'] == 'complete':
                break
            dispatch('BTCUSDT', 'dm', task, True, 7)
            while api.ipcA.results:
                _, result = api.ipcA.results.popleft()
                self.assertLessEqual(len(result['data']), 1440)
                observed.extend(result['data'])
                completions.append(result['status'])
                api._BinanceAPIManager__far_acknowledgeMarketDataFetch('DATAMANAGER', [result['dispatchID']])
        self.assertEqual(task['status'], 'complete')
        self.assertEqual(observed, rows)
        self.assertEqual(completions.count('complete'), 1)

    def test_queued_rows_pause_before_save_and_ack_probe(self):
        from edge_inputs import kline, T
        api = self.api()
        worker, requests, buffer = minimal_worker(api.ipcA)
        task = {'status': 'formatted', 'data': [[kline(T+60*i) for i in range(14400)]], 'fetchTarget': (None, [])}
        for _ in range(10):
            api._BinanceAPIManager__handleFetchTask_VISION_kline('BTCUSDT', 'dm', task, True, 7)
        for requestID, result in api.ipcA.results:
            worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', requestID, result)
        self.assertEqual(requests['queuedRows'], 14400)
        self.assertEqual(requests['validBufferLength'], 0)
        self.assertEqual(buffer['data'], [])
        self.assertTrue(requests['pauseRequested'])
        api.ipcA.commands.clear()  # Model lost ACKs at the recording transport boundary.
        api._BinanceAPIManager__fetchDispatches = {
            key: (count, time.monotonic()-2) for key, (count, _) in api._BinanceAPIManager__fetchDispatches.items()}
        api._BinanceAPIManager__probeFetchDispatches()
        worker._Worker__far_probeMarketDataFetchDispatches('BINANCEAPI', **api.ipcA.probes.popleft())
        functionID, params = api.ipcA.commands.popleft()
        api._BinanceAPIManager__far_acknowledgeMarketDataFetch('DATAMANAGER', **params)
        self.assertEqual(api._BinanceAPIManager__fetchDispatchRows, 0)

    def test_stream_history_fifo_and_control_priority(self):
        worker = self.loop_worker()
        seen = []
        worker._Worker__taskHandlers = {'record': lambda task: seen.append(task['label'])}
        for target, labels in ((worker._Worker__taskQueue_priority, ('control1', 'control2')),
                               (worker._Worker__taskQueue, ('normal',)),
                               (worker._Worker__taskQueue_stream, ('stream1', 'stream2')),
                               (worker._Worker__taskQueue_fetch, ('history1', 'history2'))):
            for label in labels:
                target.put({'type': 'record', 'label': label})
        worker._Worker__shuttingDown = True
        worker._Worker__processLoop()
        self.assertEqual(seen, ['control1', 'control2', 'normal', 'stream1', 'history1', 'stream2', 'history2'])

    def test_every_queue_put_wakes_worker(self):
        worker = self.loop_worker()
        try:
            for name in ('taskQueue_priority', 'taskQueue', 'taskQueue_stream', 'taskQueue_fetch'):
                pending = getattr(worker, '_Worker__'+name)
                for put in (pending.put, pending.put_nowait):
                    worker._Worker__taskWakeEvent.clear()
                    task = {'type': 'record'}
                    put(task)
                    self.assertTrue(worker._Worker__taskWakeEvent.is_set())
                    self.assertIs(pending.get_nowait(), task)
        finally:
            worker._Worker__taskPool.shutdown(wait=True)

    def test_enqueue_after_empty_check_keeps_wakeup(self):
        import threading
        from live.core.market_data.market import _WorkerTaskQueue
        worker = self.loop_worker()
        class WakeEvent:
            def __init__(self):
                self.event = threading.Event()
                self.signaledWaits = []
            def set(self):
                self.event.set()
            def clear(self):
                self.event.clear()
            def wait(self, timeout):
                self.signaledWaits.append(self.event.is_set())
                return self.event.wait(timeout)
        wake = WakeEvent()
        class QueueAfterEmpty(_WorkerTaskQueue):
            armed = True
            def get_nowait(self):
                try:
                    return super().get_nowait()
                except queue.Empty:
                    if self.armed:
                        self.armed = False
                        self.put_nowait({'type': 'record'})
                    raise
        worker._Worker__taskWakeEvent = wake
        for name in ('taskQueue_priority', 'taskQueue', 'taskQueue_stream'):
            setattr(worker, '_Worker__'+name, _WorkerTaskQueue(wake))
        worker._Worker__taskQueue_fetch = QueueAfterEmpty(wake)
        worker._Worker__periodicProcess_lastRun_ns = time.perf_counter_ns()
        seen = []
        def record(task):
            seen.append(task['type'])
            worker._Worker__shuttingDown = True
        worker._Worker__taskHandlers = {'record': record}
        worker._Worker__processLoop()
        self.assertEqual(seen, ['record'])
        self.assertEqual(wake.signaledWaits, [True])

    def test_periodic_error_waits_until_next_deadline(self):
        worker = self.loop_worker()
        waits = []
        class WakeEvent:
            def clear(self):
                pass
            def wait(self, timeout):
                waits.append(timeout)
                if timeout > 0:
                    worker._Worker__shuttingDown = True
        worker._Worker__taskWakeEvent = WakeEvent()
        worker._Worker__taskHandlers = {}
        def failed():
            raise RuntimeError('Expected periodic failure')
        worker._Worker__periodicProcesses = {'failed': failed}
        worker._Worker__processLoop()
        self.assertEqual(len(waits), 2)
        self.assertEqual(waits[0], 0)
        self.assertGreater(waits[1], 0)
        self.assertLessEqual(waits[1], .1)

    def test_fetch_classification_preserves_mixed_sources_and_import_filter(self):
        from edge_dispatch import _worker, _row
        from edge_inputs import T, S
        from live.core.market_data import market
        sources = (market.FORMATTEDDATATYPE_FETCHED, market.FORMATTEDDATATYPE_DUMMY,
                   market.FORMATTEDDATATYPE_INCOMPLETE, market.FORMATTEDDATATYPE_EMPTY,
                   market.FORMATTEDDATATYPE_INCOMPLETE, market.FORMATTEDDATATYPE_STREAMED)
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            for kind in ('FILL', 'REFETCH'):
                worker, state = _worker()
                base = _row(target)
                rows = [(T+60*index, T+60*index+59, *base[2:-2], True, source)
                        for index, source in enumerate(sources)]
                if target == 'metric':
                    rows[2] = (T+120, T+179, 1.0, None, None, True, market.FORMATTEDDATATYPE_INCOMPLETE)
                rows[4] = (T+240, T+299, *([None]*len(base[2:-2])), True, market.FORMATTEDDATATYPE_INCOMPLETE)
                if kind == 'REFETCH':
                    state[f'_fetch_{target}s_import']['availableRanges'] = [[T+180, T+239]]
                requests = worker._Worker__fetchRequests
                requests['active'][target][7] = {'symbol': S, 'type': kind, 'fetchedRanges': [], 'fetchTargetRanges': [[T, T+359]]}
                worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', 7,
                    {'target': target, 'fetchedRange': [T, T+359], 'status': 'complete', 'data': rows, 'dispatchID': 42})
                worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
                buffer = state[f'_fetch_{target}s_{kind.lower()}']
                expectedIndexes = ([0, 2, 5] if target == 'metric' else [0, 5]) if kind == 'REFETCH' else list(range(6))
                self.assertEqual(buffer['data'], [rows[index] for index in expectedIndexes])
                self.assertEqual(requests['validBufferLength'], (4 if target == 'metric' else 3) if kind == 'FILL' else len(expectedIndexes))
                self.assertEqual(requests['queuedRows'], 0)
                self.assertEqual(requests['bufferedRows'], len(expectedIndexes))
                self.assertFalse(requests['active'][target])
                if kind == 'FILL':
                    self.assertEqual(buffer['dummyRanges'], [[T+60, T+119], [T+240, T+299]] if target == 'metric'
                                     else [[T+60, T+179], [T+240, T+299]])
                acknowledgements = [kwargs for method, args, kwargs in worker._Worker__ipcA.calls
                                    if method == 'sendFAR' and kwargs.get('functionID') == 'acknowledgeMarketDataFetch']
                self.assertEqual(len(acknowledgements), 1)

    def test_empty_completion_and_partial_metric_refetch(self):
        from edge_dispatch import _worker
        from edge_inputs import T, S
        from live.core.market_data import market
        api = self.api()
        empty = {'status': 'formatted', 'data': [[], []], 'fetchTarget': (None, [])}
        api._BinanceAPIManager__handleFetchTask_VISION_kline(S, 'dm', empty, True, 7)
        self.assertEqual(api.ipcA.results[0][1]['status'], 'complete')
        worker, state = _worker()
        requests = worker._Worker__fetchRequests
        requests['active']['metric'][7] = {'symbol': S, 'type': 'REFETCH', 'fetchedRanges': [], 'fetchTargetRanges': [[T, T+59]]}
        partial = (T, T+59, 1.0, None, None, True, market.FORMATTEDDATATYPE_INCOMPLETE)
        worker._Worker__th_saveDataFetchResult({'params': {'requestID': 7, 'target': 'metric', 'fetchedRange': [T, T+59], 'status': 'complete', 'data': [partial]}})
        self.assertEqual(state['_fetch_metrics_refetch']['data'], [partial])
        self.assertEqual(requests['validBufferLength'], 1)

    def test_late_metric_poll_rows_survive_newer_stream_minute(self):
        from edge_dispatch import _worker
        from edge_inputs import T, S
        from live.core.market_data import market
        for flushed in (False, True):
            with self.subTest(previous_stream_flushed=flushed):
                worker, state = _worker()
                stream = state['_stream_metrics']
                def receive(row):
                    worker._Worker__far_onMetricStreamReceival('BINANCEAPI', S, row)
                    worker._Worker__th_onDataStreamReceival(worker._Worker__taskQueue_stream.get_nowait())
                empty = [(T+offset, T+offset+59, None, None, None, True, market.FORMATTEDDATATYPE_EMPTY)
                         for offset in (0, 60)]
                for row in empty:
                    receive(row)
                newer = (T+120, T+179, 12.0, 1200.0, 1.2, True, market.FORMATTEDDATATYPE_STREAMED)
                receive(newer)
                if flushed:
                    # A committed flush clears rows/ranges but retains stream anchors.
                    stream['metrics'].clear()
                    stream['ranges'].clear()
                    state['metrics_availableRanges'] = [[T, T+179]]
                    state['metrics_dummyRanges'] = [[T, T+119]]
                completed = [(T+offset, T+offset+59, 10.0, 1000.0, 1.1, True, market.FORMATTEDDATATYPE_STREAMED)
                             for offset in (0, 60)]
                for row in completed:
                    receive(row)
                self.assertEqual(stream['metrics'][-2:], completed)
                self.assertEqual(stream['ranges'], [[T, T+119]] if flushed else [[T, T+179]])
                self.assertEqual(stream['firstOpenTS'], T)
                self.assertEqual(stream['lastOpenTS'], T+120)
                self.assertIn((S, 'metric'), worker._Worker__fetchRequests['recovery'])
                following = (T+180, T+239, 13.0, 1300.0, 1.3, True, market.FORMATTEDDATATYPE_STREAMED)
                receive(following)
                self.assertEqual(stream['metrics'][-1], following)
                self.assertEqual(stream['lastOpenTS'], T+180)

    def test_late_metric_partial_duplicates_use_existing_storage_merge(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from edge_dispatch import _worker
        from edge_inputs import T, S
        from live.core.market_data import market
        worker, state = _worker()
        stream = state['_stream_metrics']
        stream.update(firstOpenTS=T, lastOpenTS=T+120)
        rows = [(T, T+59, None, None, 1.1, True, market.FORMATTEDDATATYPE_INCOMPLETE),
                (T, T+59, 10.0, 1000.0, None, True, market.FORMATTEDDATATYPE_INCOMPLETE),
                (T, T+59, 99.0, 9900.0, 9.9, True, market.FORMATTEDDATATYPE_STREAMED),
                (T, T+59, None, None, None, True, market.FORMATTEDDATATYPE_EMPTY)]
        for row in rows:
            worker._Worker__th_onDataStreamReceival({'params': {'symbol': S, 'streamType': 'metric', 'streamedData': row}})
        self.assertEqual(stream['metrics'], rows[:3])
        self.assertEqual(stream['ranges'], [[T, T+59]])
        self.assertEqual(stream['lastOpenTS'], T+120)
        recovery = worker._Worker__fetchRequests['recovery'][(S, 'metric')]
        self.assertEqual(recovery['ranges'], [[T, T+59]])
        formatted = [(row[0], S, *row[:5], row[-1]) for row in stream['metrics']]
        cursor, writes = SimpleNamespace(rowcount=0), []
        def record_write(cur, sql, argslist, **kwargs):
            writes.append((sql, list(argslist)))
            cur.rowcount = len(argslist)
        # Replace only the external SQL boundary; production deduplication and
        # writer execute unchanged. No database or network is opened.
        with patch.object(market, 'execute_values', record_write):
            saved = worker._Worker__writeStorageRows(cursor, 'metric', formatted)
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0][4:7], (10.0, 1000.0, 1.1))
        self.assertNotIn(saved[0][-1], (market.FORMATTEDDATATYPE_EMPTY, market.FORMATTEDDATATYPE_INCOMPLETE))
        self.assertEqual(writes[0][1], saved)
        repair = worker._Worker__storageConflictQueries('metric')[1]
        for name in ('open_interest', 'open_interest_value', 'long_short_ratio'):
            self.assertIn(f'{name}=COALESCE(metrics.{name}, EXCLUDED.{name})', repair)

    def test_late_nonmetric_stream_rows_keep_existing_disposal(self):
        from edge_dispatch import _worker, _row
        from edge_inputs import T, S
        for target in ('kline', 'depth', 'aggTrade'):
            worker, state = _worker()
            stream = state[f'_stream_{target}s']
            stream.update(firstOpenTS=T, lastOpenTS=T+120)
            worker._Worker__th_onDataStreamReceival({'params': {'symbol': S, 'streamType': target, 'streamedData': _row(target)}})
            self.assertFalse(stream[f'{target}s'])
            self.assertEqual(stream['lastOpenTS'], T+120)

    def test_isolated_late_metric_sql_preserves_original_fields(self):
        """Opt-in real SQL writer against a rollback-only local lab TEMP table.

        ATM_DIAG_LATE_METRIC_SQL=1 plus approved ATM_WRITER_PORT/ID/PASSWORD.
        Uses production receipt, deduplication, upsert and dummy refresh methods;
        excludes periodic flush/commit, compression and Worker construction.
        """
        if os.environ.get('ATM_DIAG_LATE_METRIC_SQL') != '1':
            self.skipTest('Requires ATM_DIAG_LATE_METRIC_SQL=1 and the approved isolated lab')
        import re
        import psycopg2
        from edge_dispatch import _worker
        from edge_inputs import T, S
        from test_live_history_writer import guard
        from live.core.market_data import market
        port = int(os.environ['ATM_WRITER_PORT'])
        probeID = os.environ['ATM_WRITER_ID']
        if not 20000 <= port <= 65000 or not re.fullmatch('[0-9a-f]{32}', probeID):
            raise ValueError('Invalid lab port or identity')
        conn = psycopg2.connect(host='127.0.0.1', port=port, dbname='atm_pressure_lab', user='atm_probe',
                               password=os.environ['ATM_WRITER_PASSWORD'], connect_timeout=5,
                               options='-c statement_timeout=15000 -c lock_timeout=3000 -c search_path=pg_temp')
        try:
            guard(conn, probeID)
            worker, state = _worker()
            stream = state['_stream_metrics']
            with conn.cursor() as cur:
                cur.execute("SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname='timescaledb')")
                self.assertTrue(cur.fetchone()[0], 'Approved TimescaleDB lab required')
                cur.execute('CREATE TEMP TABLE metrics ('
                            'time TIMESTAMPTZ NOT NULL, symbol TEXT NOT NULL, t_open BIGINT, t_close BIGINT, '
                            'open_interest DOUBLE PRECISION, open_interest_value DOUBLE PRECISION, '
                            'long_short_ratio DOUBLE PRECISION, mtype INTEGER, PRIMARY KEY(time,symbol)) ON COMMIT DROP')
                cur.execute("SELECT relnamespace=pg_my_temp_schema(),relpersistence FROM pg_class "
                            "WHERE oid='metrics'::regclass")
                self.assertEqual(cur.fetchone(), (True, 't'), 'Writer must resolve only the session TEMP table')

                def receive(offset, oi, value, ratio, source):
                    row = (T+offset, T+offset+59, oi, value, ratio, True, source)
                    worker._Worker__far_onMetricStreamReceival('BINANCEAPI', S, row)
                    worker._Worker__th_onDataStreamReceival(worker._Worker__taskQueue_stream.get_nowait())

                def write_pending():
                    rows = [(row[0], S, *row[:5], row[-1]) for row in stream['metrics']
                            if worker._Worker__isSavableMarketRow('metric', row)]
                    status, updates = {}, {}
                    saved = worker._Worker__writeStorageRows(cur, 'metric', rows, status)
                    worker._Worker__refreshMetricDummyRanges(cur, saved, updates, status['fresh'])
                    stream['metrics'].clear()
                    stream['ranges'].clear()
                    return saved, updates

                def stored(offset):
                    cur.execute('SELECT open_interest,open_interest_value,long_short_ratio,mtype '
                                'FROM metrics WHERE time=to_timestamp(%s) AND symbol=%s', (T+offset, S))
                    return cur.fetchone()

                receive(0, None, None, None, market.FORMATTEDDATATYPE_EMPTY)
                receive(60, None, None, None, market.FORMATTEDDATATYPE_EMPTY)
                receive(120, 12.0, 1200.0, 1.2, market.FORMATTEDDATATYPE_STREAMED)
                initial, unused = write_pending()
                self.assertEqual(len(initial), 3)
                self.assertEqual(stored(0), (None, None, None, market.FORMATTEDDATATYPE_EMPTY))
                state['metrics_dummyRanges'] = [[T, T+119]]
                for offset in (0, 60):
                    receive(offset, 10.0, 1000.0, 1.1, market.FORMATTEDDATATYPE_STREAMED)
                self.assertEqual(len(stream['metrics']), 2)
                repaired, updates = write_pending()
                self.assertEqual(len(repaired), 2)
                self.assertFalse(updates[S], 'Actual complete upserts must clear the original missing range')
                for offset in (0, 60):
                    self.assertEqual(stored(offset), (10.0, 1000.0, 1.1, market.FORMATTEDDATATYPE_STREAMED))
                self.assertEqual(stream['lastOpenTS'], T+120)

                receive(180, 20.0, 2000.0, None, market.FORMATTEDDATATYPE_INCOMPLETE)
                receive(240, 24.0, 2400.0, 1.24, market.FORMATTEDDATATYPE_STREAMED)
                partial, updates = write_pending()
                self.assertEqual(len(partial), 2)
                self.assertEqual(stored(180), (20.0, 2000.0, None, market.FORMATTEDDATATYPE_INCOMPLETE))
                self.assertIn([T+180, T+239], updates[S])
                state['metrics_dummyRanges'] = [[T+180, T+239]]
                receive(180, None, None, 1.4, market.FORMATTEDDATATYPE_INCOMPLETE)
                for unused in range(2):
                    receive(180, 999.0, 99900.0, 9.9, market.FORMATTEDDATATYPE_STREAMED)
                receive(0, 99.0, 9900.0, 9.9, market.FORMATTEDDATATYPE_STREAMED)
                receive(180, None, None, None, market.FORMATTEDDATATYPE_EMPTY)
                self.assertEqual(len(stream['metrics']), 4, 'Late empty row must not enter the SQL batch')
                combined, updates = write_pending()
                self.assertEqual(len(combined), 2, 'Duplicate keys must reach actual upsert only once')
                self.assertEqual(stored(180), (20.0, 2000.0, 1.4, market.FORMATTEDDATATYPE_STREAMED))
                self.assertEqual(stored(0), (10.0, 1000.0, 1.1, market.FORMATTEDDATATYPE_STREAMED))
                self.assertFalse(updates[S], 'Actual partial repair must clear the missing range')
                self.assertEqual(stream['lastOpenTS'], T+240)
                cur.execute('SELECT count(*) FROM metrics')
                self.assertEqual(cur.fetchone()[0], 5)
                print('LATE_METRIC_SQL: local guarded TimescaleDB TEMP table; original receipt/writer '
                      'verified late complete repair, partial merge, duplicate-key upsert, existing value '
                      'preservation and dummy refresh; transaction rollback only, no periodic commit')
        finally:
            try:
                conn.rollback()
            finally:
                conn.close()

    def test_failed_ipc_response_releases_active_and_retries_missing_only(self):
        from edge_dispatch import _worker
        from edge_inputs import kline, T, S
        for failure in ('#TIMEOUT#', '#INVALIDFUNCTIONID#', '#DELIVERYUNKNOWN#', {'result': False}):
            worker, state = _worker()
            state['klines_availableRanges'] = [[T, T+59]]
            state['kline_firstOpenTS'] = T
            state['_stream_klines']['firstOpenTS'] = T+180
            state['_fetch_klines_fill'].update(data=[kline(T+60)], availableRanges=[[T+60, T+119]])
            requests = worker._Worker__fetchRequests
            requests['bufferedRows'] = requests['validBufferLength'] = 1
            requests['pending']['kline'].add(S)
            requests['active']['kline'][7] = {'symbol': S, 'type': 'FILL', 'fetchedRanges': [[T, T+119]],
                                             'fetchTargetRanges': [[T, T+179]]}
            worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', 7, failure)
            worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
            self.assertFalse(requests['active']['kline'])
            self.assertEqual(requests['recovery'][(S, 'kline')]['ranges'], [[T+120, T+179]])
            self.assertGreater(requests['recovery'][(S, 'kline')]['deadline'], time.time())
            self.assertEqual(state['klines_availableRanges'], [[T, T+59]])
            self.assertEqual(requests['queuedRows'], 0)
            self.assertEqual(requests['bufferedRows'], 1)
            self.assertNotIn(S, requests['pending']['kline'])

    def test_failed_dispatch_has_no_none_active_and_uses_backoff(self):
        from edge_dispatch import _worker, _calls
        from edge_inputs import IPC, T, S
        class UnavailableIPC(IPC):
            def sendFAR(self, *args, **kwargs):
                result = super().sendFAR(*args, **kwargs)
                return None if kwargs.get('functionID') == 'fetchData' else result
        for recovery in (False, True):
            worker, state = _worker()
            worker._Worker__ipcA = UnavailableIPC()
            requests = worker._Worker__fetchRequests
            state['kline_firstOpenTS'] = T
            state['_stream_klines']['firstOpenTS'] = T+120
            if recovery:
                state['klines_availableRanges'] = [[T, T+119]]
                state['klines_dummyRanges'] = [[T, T+119]]
                worker._Worker__scheduleMarketRecovery(S, 'kline', immediate=True)
            else:
                requests['pending']['kline'].add(S)
            worker._Worker__pp_sendFetchRequests()
            self.assertFalse(requests['active']['kline'])
            self.assertGreater(requests['recovery'][(S, 'kline')]['deadline'], time.time())
            self.assertEqual(len(_calls(worker, 'fetchData')), 1)
            worker._Worker__pp_sendFetchRequests()
            self.assertEqual(len(_calls(worker, 'fetchData')), 1)

    def test_empty_available_ranges_dispatches_initial_fill(self):
        from edge_dispatch import _worker, _calls
        from edge_inputs import T, S
        worker, state = _worker()
        state['klines_availableRanges'] = []
        state['kline_firstOpenTS'] = T
        state['_stream_klines']['firstOpenTS'] = T+120
        worker._Worker__fetchRequests['pending']['kline'].add(S)
        worker._Worker__pp_sendFetchRequests()
        self.assertEqual(_calls(worker, 'fetchData')[0]['functionParams']['fetchTargetRanges'], [(T, T+119)])

    def test_gap_and_manual_refetch_dispatch_failure_do_not_register_none(self):
        from edge_dispatch import _worker
        from edge_inputs import IPC, kline, T, S
        class UnavailableIPC(IPC):
            def sendFAR(self, *args, **kwargs):
                result = super().sendFAR(*args, **kwargs)
                return None if kwargs.get('functionID') == 'fetchData' else result
        worker, state = _worker()
        worker._Worker__ipcA = UnavailableIPC()
        state['_stream_klines'].update(firstOpenTS=T-180, lastOpenTS=T-180,
                                       klines=[kline(T-180, source=3)], ranges=[[T-180, T-121]])
        worker._Worker__th_onDataStreamReceival({'params': {'symbol': S, 'streamType': 'kline', 'streamedData': kline(T, source=3)}})
        self.assertFalse(worker._Worker__fetchRequests['active']['kline'])
        self.assertIn((S, 'kline'), worker._Worker__fetchRequests['recovery'])
        state['klines_dummyRanges'] = [[T-120, T-61]]
        worker._Worker__th_refetchDummyMarketData({'requester': 'GUI', 'requestID': 91, 'params': {'symbols': [S]}})
        self.assertFalse(worker._Worker__fetchRequests['active']['kline'])
        responses = [kwargs['functionResult'] for method, args, kwargs in worker._Worker__ipcA.calls if method == 'sendFARR']
        self.assertFalse(responses[-1]['result'])

    def test_head_retry_can_start_with_nineteen_formatted_tasks(self):
        from concurrent.futures import Future
        from edge_inputs import kline, T, S
        api = self.api()
        class Executor:
            def __init__(self):
                self.submissions = []
            def submit(self, function, **kwargs):
                self.submissions.append(kwargs)
                return Future()
        executor = Executor()
        api._BinanceAPIManager__binance_visionExecutor = executor
        head = {'source': 'VISION', 'status': 'pending', 'fetchTarget': ('first.zip', [[T, T+59]]), 'data': None}
        tasks = [head]+[{'source': 'VISION', 'status': 'formatted', 'fetchTarget': (None, []),
                        'data': [[kline(T+60*(index+1))]]} for index in range(19)]
        api._BinanceAPIManager__binance_fetchRequests = {S: {('kline', 'dm'): deque([
            {'requestID': 7, '_status': 'handleTasks', '_tasks': tasks}])}}
        api._BinanceAPIManager__binance_fetchRequests_currentTarget = None
        api._BinanceAPIManager__binance_fetchTaskHandlers = {('VISION', 'kline'): api._BinanceAPIManager__handleFetchTask_VISION_kline}
        api._BinanceAPIManager__processSymbolFetchRequests(S)
        self.assertEqual(len(executor.submissions), 1)
        self.assertEqual(head['status'], 'waitingResult')
        self.assertFalse(api.ipcA.results)
        self.assertLessEqual(sum(task['status'] != 'pending' for task in tasks), 20)

    def test_empty_dm_task_list_completes_worker_request(self):
        from edge_dispatch import _worker
        from edge_inputs import T, S
        api = self.api()
        api._BinanceAPIManager__binance_fetchRequests = {S: {('kline', 'dm'): deque([
            {'requestID': 7, '_status': 'handleTasks', '_tasks': []}])}}
        api._BinanceAPIManager__binance_fetchRequests_currentTarget = None
        api._BinanceAPIManager__processSymbolFetchRequests(S)
        self.assertFalse(api._BinanceAPIManager__binance_fetchRequests[S])
        worker, _ = _worker()
        worker._Worker__fetchRequests['active']['kline'][7] = {'symbol': S, 'type': 'FILL', 'fetchedRanges': [],
                                                              'fetchTargetRanges': [[T, T+59]]}
        requestID, result = api.ipcA.results.popleft()
        worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', requestID, result)
        worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
        self.assertFalse(worker._Worker__fetchRequests['active']['kline'])


class LiveHistoryPipelineTests(unittest.TestCase):
    def test_public_depth_restart(self):
        """Fresh public connection/state per attempt; no DB or constructor."""
        if os.environ.get('ATM_DIAG_DEPTH_RESTART') != '1':
            return
        import asyncio
        import re
        import traceback
        import requests
        from websockets.legacy.client import connect
        from live.core.exchange import binance_api
        from live.core.market_data import market
        modes = os.environ.get('ATM_DEPTH_RESTART_OFFSETS', 'now').split(',')
        try:
            offsets = [None if value.strip() == 'now' else float(value) for value in modes]
            seconds = int(os.environ.get('ATM_DEPTH_RESTART_SECONDS', '90'))
            self.assertTrue(1 <= len(offsets) <= 3 and all(value is None or -1 <= value <= 59 for value in offsets))
            self.assertTrue(65 <= seconds <= 120)
        except ValueError:
            raise self.failureException('Depth offsets: now or float -1..59 seconds-before-minute; duration 65..120') from None
        endpoint = 'wss://fstream.binance.com/public/stream?streams=btcusdt@depth'
        print(f'\nDEPTH_RESTART endpoint={endpoint} attempts={len(offsets)} '
              f'observation_limit_s={seconds} websocket<=3 REST_snapshot<=3 no retries; '
              'fresh state per connection, precision example=price2/qty3/quote8', flush=True)
        print('공식 경로 확인: https://developers.binance.com/en/docs/products/'
              'derivatives-trading-usds-futures/websocket-market-streams/Connect; '
              '운영과 동일한 public/stream 경로 및 @depth 기본속도입니다.', flush=True)

        async def run_attempt(index, offset):
            if offset is not None:
                boundary_time = (int(time.time()) // 60 + 1) * 60
                target = boundary_time - offset
                if target <= time.time():
                    boundary_time += 60
                    target += 60
                print(f'DEPTH planned local_boundary={datetime.fromtimestamp(boundary_time, timezone.utc).isoformat()} '
                      f'offset={offset} connect_start_target={datetime.fromtimestamp(target, timezone.utc).isoformat()} '
                      '(scheduling only; no clock/event alteration)', flush=True)
                while time.time() < target:
                    await asyncio.sleep(min(15, max(0, target - time.time())))
            logs, announced, emitted, first_states = [], set(), [], set()
            worker = None

            def logger(message, logType='Update', **kwargs):
                category = ('Skip' if 'Buffer Skip' in message else 'Discontinuity'
                            if 'Buffer Discontinuity' in message else logType)
                logs.append(category)
                print(f'DEPTH original_log={category} UTC={datetime.now(timezone.utc).isoformat()}', flush=True)

            class Boundary:
                def sendFAR(self, targetProcess, functionID, functionParams, farrHandler=None):
                    if functionID == 'onDepthStreamReceival':
                        row = functionParams['depth']
                        key = (targetProcess, row[0], row[14], row[15])
                        if key not in announced:
                            announced.add(key)
                            print(f'DEPTH dispatch UTC={datetime.now(timezone.utc).isoformat()} '
                                  f'target={targetProcess} open={row[0]} closed={row[14]} source={row[15]}', flush=True)
                        if targetProcess == 'DATAMANAGER':
                            worker._Worker__far_onDepthStreamReceival('BINANCEAPI', 'BTCUSDT', row)
                            task = worker._Worker__taskQueue_stream.get_nowait()
                            before = len(worker._Worker__marketData['BTCUSDT']['_stream_depths']['depths'])
                            worker._Worker__th_onDataStreamReceival(task)
                            accepted = len(worker._Worker__marketData['BTCUSDT']['_stream_depths']['depths']) > before
                            eligible = accepted and row[15] not in market._FORMATTEDDATATYPE_NOSAVE
                            emitted.append((row[0], row[14], row[15], accepted, eligible))
                            print(f'DEPTH Worker accepted={accepted} original_source_filter_save_candidate={eligible} '
                                  f'open={row[0]} source={row[15]} UTC={datetime.now(timezone.utc).isoformat()}', flush=True)
                    else:
                        print(f'DEPTH additional_IPC={targetProcess}/{functionID}; network not dispatched', flush=True)
                    return None

            boundary = Boundary()
            worker, _, _ = minimal_worker(boundary)
            worker._Worker__logger = logger
            worker._Worker__marketData['BTCUSDT'].update({
                'collecting': (True, False), 'depth_firstOpenTS': None,
                '_stream_depths': {'depths': [], 'ranges': [], 'firstOpenTS': None, 'lastOpenTS': None}})
            api = binance_api.BinanceAPIManager.__new__(binance_api.BinanceAPIManager)
            api.ipcA = boundary
            api._BinanceAPIManager__logger = logger
            api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols = {
                'BTCUSDT': {'pricePrecision': 2, 'quantityPrecision': 3, 'quotePrecision': 8}}
            api._BinanceAPIManager__binance_TWM_StreamingData = {}
            api._BinanceAPIManager__binance_TWM_StreamingData_SubscriptionsBackUp = {}
            api._BinanceAPIManager__initializeStreamingDataForSymbol('BTCUSDT')
            api._BinanceAPIManager__binance_fetchRequests = {}
            api._BinanceAPIManager__binance_fetchRequests_ByStreamPoll = set()
            api._BinanceAPIManager__binance_fetchRequests_SymbolsByPriority = {0: set(), 1: set(), 2: set()}
            api._BinanceAPIManager__binance_fetchRequests_currentTarget = None
            api._BinanceAPIManager__binance_visionExecutor = None
            api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
            api._BinanceAPIManager__initializeFetchDispatchState()
            api._BinanceAPIManager__binance_fetchTaskHandlers = {
                ('REST', 'depth'): api._BinanceAPIManager__handleFetchTask_REST_depth}
            api._BinanceAPIManager__binance_TWM_StreamHandlers = {
                'depthUpdate': api._BinanceAPIManager__processTWMStreamMessages_DepthUpdate}
            connection = {'connectionID': index, 'buffer': deque()}
            api._BinanceAPIManager__binance_TWM_Connections = {index: connection}
            depth = api._BinanceAPIManager__binance_TWM_StreamingData['BTCUSDT']['depths']
            incoming = asyncio.Queue(maxsize=1800)
            snapshot, pending_snapshot, first_minute, updates = None, None, None, 0
            snapshot_received, first_received, first_event_t, valid_first_minute = None, None, None, None
            removed_by_minute = {}
            fetched_without_match, last_stall_report = 0, 0.0
            before_u = None
            start = time.monotonic()

            def fetch_snapshot():
                with requests.Session() as session:
                    session.trust_env = False
                    session.auth = None
                    session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
                    with session.get('https://fapi.binance.com/fapi/v1/depth',
                                     params={'symbol': 'BTCUSDT', 'limit': 1000}, timeout=(5, 10),
                                     allow_redirects=False) as response:
                        if not 200 <= response.status_code < 300:
                            raise self.failureException(f'Depth snapshot HTTP={response.status_code}; all attempts stopped')
                        value = response.json()
                        if not all(key in value for key in ('lastUpdateId', 'bids', 'asks')):
                            raise self.failureException('Depth snapshot invalid; all attempts stopped')
                        return value, time.time()

            def snapshot_path_result(request, before_buffer, force=False):
                nonlocal valid_first_minute
                remaining = {id(row) for row in depth['buffer']}
                removed = [row for row in before_buffer if id(row) not in remaining]
                for row in removed:
                    removed_by_minute[row[0]] = removed_by_minute.get(row[0], 0) + 1
                complete = request['_tasks'][0]['status'] == 'complete' and not depth['waitingFetch']
                if complete and valid_first_minute is None:
                    valid_first_minute = depth['buffer'][0][0] if depth['buffer'] else None
                if force or complete or removed:
                    print(f'DEPTH original_snapshot_result status={request["_tasks"][0]["status"]} '
                          f'waitingFetch={depth["waitingFetch"]} buffer_before={len(before_buffer)} '
                          f'buffer_after={len(depth["buffer"])} removed_buffer_by_minute={removed_by_minute} '
                          f'removed_first_minute={removed_by_minute.get(first_minute, 0)} '
                          f'valid_first_minute_after_complete={valid_first_minute}', flush=True)

            async with connect(endpoint, open_timeout=5, close_timeout=2, ping_interval=None,
                               max_size=1024 * 1024, max_queue=32) as websocket:
                print(f'DEPTH connected attempt={index} UTC={datetime.now(timezone.utc).isoformat()} '
                      f'seconds_to_boundary={60-time.time()%60:.3f}', flush=True)

                async def receive():
                    async for message in websocket:
                        incoming.put_nowait((json.loads(message), time.time()))

                receiver = asyncio.create_task(receive())
                try:
                    while time.monotonic() - start < seconds and updates < 1500:
                        if receiver.done():
                            receiver.result()
                            break
                        try:
                            message, received = await asyncio.wait_for(incoming.get(), timeout=0.2)
                        except asyncio.TimeoutError:
                            continue
                        data = message.get('data', message)
                        if data.get('e') != 'depthUpdate' or data.get('s') != 'BTCUSDT':
                            raise self.failureException('Unexpected public depth payload; stopped')
                        updates += 1
                        if first_minute is None:
                            first_minute = int(data['T']) // 60000 * 60
                            first_received, first_event_t = received, int(data['T'])
                        if updates <= 3 or before_u is not None and data['pu'] != before_u:
                            print(f'DEPTH received UTC={datetime.fromtimestamp(received, timezone.utc).isoformat()} '
                                  f'E={data.get("E")} T={data["T"]} U={data["U"]} u={data["u"]} pu={data["pu"]} '
                                  f'receive_minus_T_s={received-int(data["T"])/1000:.6f} '
                                  f'previous_u={before_u} buffer_before={len(depth["buffer"])}', flush=True)
                        before_u = data['u']
                        connection['buffer'].append({'data': data})
                        api._BinanceAPIManager__processTWMStreamMessages()
                        if pending_snapshot is None and snapshot is None:
                            pending_snapshot = asyncio.create_task(asyncio.to_thread(fetch_snapshot))
                        if pending_snapshot is not None and pending_snapshot.done():
                            snapshot, snapshot_received = pending_snapshot.result()
                            snapshot_t = snapshot.get('T')
                            print(f'DEPTH snapshot receivedUTC={datetime.fromtimestamp(snapshot_received, timezone.utc).isoformat()} '
                                  f'E={snapshot.get("E")} T={snapshot_t} U={snapshot.get("U")} '
                                  f'lastUpdateId={snapshot["lastUpdateId"]} '
                                  f'local_receive_crossed_minute={int(snapshot_received)//60 > int(first_received)//60} '
                                  f'event_T_crossed_minute={int(snapshot_t)//60000 > first_event_t//60000 if snapshot_t is not None else None} '
                                  f'first_event_to_snapshot_receive_crossed={int(snapshot_received)//60 > first_minute//60} '
                                  f'buffer_before={len(depth["buffer"])} '
                                  f'buffer_first_Uu={(depth["buffer"][0][1:4]) if depth["buffer"] else None} '
                                  f'buffer_last_Uu={(depth["buffer"][-1][1:4]) if depth["buffer"] else None}', flush=True)
                            # Transport boundary supplies the real REST response in
                            # fetched status. The original scheduler completes it
                            # and clears waitingFetch; no parser logic is replaced.
                            request = api._BinanceAPIManager__binance_fetchRequests['BTCUSDT'][('depth', 'stream')][0]
                            request['_tasks'] = api._BinanceAPIManager__generateFetchTasks('depth', None, 'snapshot', [])
                            request['_tasks'][0].update(status='fetched', data=snapshot)
                            request['_status'] = 'handleTasks'
                            before_buffer = list(depth['buffer'])
                            api._BinanceAPIManager__processSymbolFetchRequests('BTCUSDT')
                            snapshot_path_result(request, before_buffer, force=True)
                            pending_snapshot = None
                        elif snapshot is not None and depth['waitingFetch']:
                            requests_for_symbol = api._BinanceAPIManager__binance_fetchRequests['BTCUSDT']
                            if ('depth', 'stream') in requests_for_symbol:
                                request = requests_for_symbol[('depth', 'stream')][0]
                                if request['_tasks'][0]['status'] == 'pending':
                                    print('DEPTH original requested another snapshot; no retry, unresolved', flush=True)
                                    raise self.failureException('Original snapshot requested retry; all attempts stopped')
                                before_buffer = list(depth['buffer'])
                                api._BinanceAPIManager__processSymbolFetchRequests('BTCUSDT')
                                snapshot_path_result(request, before_buffer)
                                task_status = request['_tasks'][0]['status']
                                if task_status == 'fetched' and depth['waitingFetch']:
                                    fetched_without_match += 1
                                    if time.monotonic() - last_stall_report >= 5:
                                        candidate = next((row for row in depth['buffer']
                                                          if row[2] >= snapshot['lastUpdateId']), None)
                                        relation = (None if candidate is None else
                                                    snapshot['lastUpdateId'] < candidate[1])
                                        print(f'DEPTH unresolved_fetched_wait UTC={datetime.now(timezone.utc).isoformat()} '
                                              f'checks={fetched_without_match} buffer={len(depth["buffer"])} '
                                              f'snapshotUID={snapshot["lastUpdateId"]} '
                                              f'first_u_ge_snapshot_Uu_pu={candidate[1:4] if candidate else None} '
                                              f'snapshot_less_than_firstU={relation} '
                                              'original empty-valid-buffer return precedes Skip retry handling', flush=True)
                                        last_stall_report = time.monotonic()
                        interval = depth['lastInterval']
                        state = tuple((interval[i] for i in (0, 14, 15))) if interval is not None else None
                        if state not in first_states:
                            first_states.add(state)
                            print(f'DEPTH original_interval(open,closed,source)={state} '
                                  f'buffer={len(depth["buffer"])} waitingFetch={depth["waitingFetch"]}', flush=True)
                        if any(row[0] == first_minute and row[1] for row in emitted):
                            break
                        if (not any(row[0] == first_minute for row in emitted)
                                and any(row[0] == first_minute + 60 and row[1] for row in emitted)):
                            print('DEPTH attempt complete: first minute absent, next minute closed received', flush=True)
                            break
                        if any(kind in ('Error', 'Warning', 'Discontinuity', 'Skip') for kind in logs):
                            raise self.failureException('Original depth path reported an abnormal state; all attempts stopped')
                finally:
                    receiver.cancel()
                    await asyncio.gather(receiver, return_exceptions=True)
                    if pending_snapshot is not None:
                        await pending_snapshot  # Bounded HTTP request; no abandoned retry.
            print(f'DEPTH result attempt={index} first_received_minute={first_minute} '
                  f'updates={updates} seconds={time.monotonic()-start:.3f} '
                  f'fetched_waiting_checks={fetched_without_match} final_waitingFetch={depth["waitingFetch"]} '
                  f'final_buffer={len(depth["buffer"])} '
                  f'removed_buffer_by_minute={removed_by_minute} valid_first_minute={valid_first_minute} '
                  f'first_minute_dispatch={[row for row in emitted if row[0] == first_minute]} '
                  f'all_Worker_results={emitted}; absent/None=unresolved, not proof of a missing DB row', flush=True)

        try:
            for index, offset in enumerate(offsets, 1):
                asyncio.run(run_attempt(index, offset))
                if index < len(offsets):
                    time.sleep(1.1)
        except Exception as error:
            positions = [(entry.filename, entry.lineno, entry.name)
                         for entry in traceback.extract_tb(error.__traceback__)[-3:]]
            status = getattr(error, 'status_code', None)
            if not isinstance(status, int):
                match = re.search(r'HTTP=(\d{3})', str(error)) if isinstance(error, self.failureException) else None
                status = int(match.group(1)) if match else None
            print(f'DEPTH_EXCEPTION last_three_positions={positions} HTTP_status={status}', flush=True)
            raise self.failureException('Depth restart stopped; no retry; details suppressed') from None
        print('DEPTH scope: original initialization/parser/snapshot scheduler/closed-only announcement/Worker receival; '
              'recording IPC boundary, original NOSAVE source predicate only, no DB save/IO-busy/overlap SQL path executed. '
              'Original code closes a created first interval at the next interval; snapshot UID pruning can leave '
              'the first received minute uncreated. Observation alone must distinguish these cases.', flush=True)

    def test_controlled_receiver_backlog(self):
        if os.environ.get('ATM_DIAG_BACKLOG') != '1':
            return
        import psutil
        from common.comm import ipc
        caps = (3820000, 2080000, 3660000)
        names = ('ATM_BACKLOG_KLINES', 'ATM_BACKLOG_DEPTHS', 'ATM_BACKLOG_AGGTRADES')
        try:
            limits = tuple(int(os.environ.get(name, default))
                           for name, default in zip(names, ('100000', '100000', '0')))
        except ValueError:
            raise self.failureException('Backlog row limits must be integers') from None
        self.assertTrue(all(0 <= value <= cap for value, cap in zip(limits, caps))
                        and 0 < sum(limits) <= 7300000, 'Per-type/total backlog row limits exceeded')
        self.assertGreaterEqual(psutil.virtual_memory().available, 8 * 1024**3,
                                'Available memory below 8GiB: experiment not started')
        context = multiprocessing.get_context('spawn')
        queues = {name: context.Queue() for name in ('DATAMANAGER', 'BINANCEAPI', 'GUI')}
        ready, finished, stop = (context.Event() for _ in range(3))
        slots = context.BoundedSemaphore(4)
        counters = context.Array('q', 4)
        result = context.Queue()
        deadline = time.monotonic() + 300
        producer = context.Process(target=backlog_producer,
                                   args=(queues, limits, ready, finished, stop, slots, counters, result, deadline))
        assistant = None
        reason, acknowledged, received_rows = 'not_started', 0, 0
        reports_at = 0
        exit_code = None
        try:
            assistant = ipc.IPCAssistant('DATAMANAGER', queues)
            worker, _, _ = minimal_worker(assistant)
            tasks = worker._Worker__taskQueue_fetch
            consumer = psutil.Process()
            baseline = consumer.memory_info().rss
            producer.start()
            child = psutil.Process(producer.pid)
            print(f'BACKLOG controlled receiver={consumer.pid} producer={producer.pid} port=10000 '
                  f'row_limits={dict(zip(names, limits))} in_flight_chunks<=4 '
                  'range_end=2026-12-13T00:00:00Z(exclusive); main has no history preload; '
                  'original callbacks enqueue tasks, save handlers never run', flush=True)
            while not ready.is_set():
                if time.monotonic() >= deadline or not producer.is_alive():
                    raise self.failureException('Backlog producer readiness failed')
                time.sleep(0.05)
            assistant.sendFAR('BINANCEAPI', 'backlogFetch', {},
                              farrHandler=worker._Worker__farr_getDataFetchRequestResult)
            while True:
                assistant.processFARRs()  # Original Worker callback only.
                with tasks.mutex:
                    chunk_count = len(tasks.queue)
                    arrived = list(tasks.queue)[acknowledged:]
                received_rows += sum(len(task['params']['data']) for task in arrived)
                for _ in range(chunk_count - acknowledged):
                    slots.release()  # Only acknowledge completed receiver callbacks.
                acknowledged = chunk_count
                with counters.get_lock():
                    sent = tuple(counters[:])
                rss = consumer.memory_info().rss
                child_rss = child.memory_info().rss if producer.is_alive() else 0
                if received_rows >= reports_at or finished.is_set():
                    with assistant._IPCAssistant__requestLock:
                        pending = tuple(assistant._IPCAssistant__FARRs_MT)
                    pending_rows = sum(len(item[3]['data']) for item in pending if isinstance(item[3], dict))
                    sample = arrived[0]['params']['data'][:128] if arrived else []
                    print(f'BACKLOG received_rows={received_rows} stored_task_chunks={chunk_count} '
                          f'pending_callback_rows={pending_rows} sent_by_type={sent[:3]} '
                          f'transit_rows_estimate={max(0, sum(sent[:3]) - received_rows - pending_rows)} '
                          f'consumer_PID={consumer.pid} consumer_RSS={rss} consumer_RSS_delta={rss-baseline} '
                          f'consumer_peak_wset={getattr(consumer.memory_info(), "peak_wset", None)} '
                          f'producer_PID={producer.pid} producer_RSS={child_rss} '
                          f'available_memory={psutil.virtual_memory().available} '
                          f'sample_rows={len(sample)} sample_python_bytes={unique_bytes(sample)}', flush=True)
                    reports_at = received_rows + 100000
                if rss >= 4 * 1024**3:
                    reason = 'consumer_RSS_4GiB'
                elif child_rss >= 1024**3:
                    reason = 'producer_RSS_1GiB'
                elif psutil.virtual_memory().available < 8 * 1024**3:
                    reason = 'available_memory_below_8GiB'
                elif time.monotonic() >= deadline:
                    reason = '300s_limit'
                elif finished.is_set() and received_rows == sum(sent[:3]):
                    reason = result.get(timeout=1)
                elif not producer.is_alive():
                    reason = 'producer_exited_before_delivery_completed'
                else:
                    time.sleep(0.02)
                    continue
                break
            print(f'BACKLOG stop={reason} receiver_pending_rows={received_rows}; '
                  'controlled no-save receiver experiment, not production writing or PID5132 replay. '
                  'No reverse fitting to 2.7GB; envelope sizes are actual sampled serialization, '
                  'Python sample size and RSS include different allocation/IPC costs.', flush=True)
        finally:
            stop.set()
            if producer.pid is not None:
                producer.join(3)
                if producer.is_alive():
                    producer.terminate()
                    producer.join(3)
                if producer.is_alive():
                    producer.kill()
                    producer.join(3)
                exit_code = producer.exitcode
                if not producer.is_alive():
                    producer.close()
            if assistant is not None:
                assistant.terminate()
            for channel in (*queues.values(), result):
                channel.cancel_join_thread()
                channel.close()
        self.assertFalse(reason.startswith('producer_error_') or reason.startswith('producer_exited'), reason)

    def test_original_vision_aggtrade_memory(self):
        """One real Vision day through the unchanged fetched-stage formatter."""
        if os.environ.get('ATM_DIAG_VISION_MEMORY') != '1':
            return
        import hashlib
        import inspect
        import io
        import zipfile
        import requests
        import psutil
        import polars
        from live.core.exchange.binance_api import BinanceAPIManager
        date = os.environ.get('ATM_VISION_DATE', '2026-12-06')
        try:
            day = datetime.strptime(date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
            self.assertLess(day.timestamp(), int(time.time()) // 86400 * 86400,
                            'ATM_VISION_DATE must be a completed past UTC day')
        except ValueError:
            raise self.failureException('ATM_VISION_DATE must be YYYY-MM-DD') from None
        process = psutil.Process()
        started = time.perf_counter()
        observations = []

        def observe(stage, frame=None, result=None, extra=None):
            memory = process.memory_info()
            frames = {}
            if frame is not None:
                for name, value in frame.f_locals.items():
                    if isinstance(value, polars.DataFrame):
                        frames[name] = {'rows': value.height, 'estimated_bytes': value.estimated_size()}
            if isinstance(result, polars.DataFrame):
                frames['returned_dataframe'] = {'rows': result.height, 'estimated_bytes': result.estimated_size()}
            entry = {'stage': stage, 'seconds': round(time.perf_counter() - started, 6),
                     'rss': memory.rss, 'peak_wset': getattr(memory, 'peak_wset', None),
                     'line': frame.f_lineno if frame else None, 'dataframes': frames, 'extra': extra}
            observations.append(entry)
            print(f'VISION_MEMORY {entry}', flush=True)

        url = ('https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/'
               f'daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{date}.zip')
        observe('before_download', extra={'date': date})
        try:
            with requests.Session() as session:
                session.trust_env = False
                session.auth = None
                session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
                with session.get(url + '.CHECKSUM', timeout=(5, 10), allow_redirects=False,
                                 stream=True) as response:
                    if not 200 <= response.status_code < 300:
                        raise self.failureException(f'Vision CHECKSUM HTTP={response.status_code}; stopped')
                    checksum_bytes = response.raw.read(4097)
                    if len(checksum_bytes) > 4096:
                        raise self.failureException('Vision CHECKSUM size limit exceeded')
                    checksum = checksum_bytes.decode('ascii').split()[0]
                    if len(checksum) != 64 or any(c not in '0123456789abcdefABCDEF' for c in checksum):
                        raise self.failureException('Vision CHECKSUM format invalid')
                time.sleep(1.1)
                output = io.BytesIO()
                with session.get(url, timeout=(5, 30), allow_redirects=False, stream=True) as response:
                    if not 200 <= response.status_code < 300:
                        raise self.failureException(f'Vision ZIP HTTP={response.status_code}; stopped')
                    for chunk in response.iter_content(1024 * 1024):
                        if output.tell() + len(chunk) > 200 * 1024 * 1024:
                            raise self.failureException('Vision compressed 200MiB limit exceeded')
                        output.write(chunk)
                payload = output.getvalue()
                output.close()
                del output, chunk
            if hashlib.sha256(payload).hexdigest().lower() != checksum.lower():
                raise self.failureException('Vision SHA256 mismatch')
            # Metadata-only preflight; no CSV decompression or parsing here.
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                entries = [entry for entry in archive.infolist() if not entry.is_dir()]
                if (len(entries) != 1 or not entries[0].filename.lower().endswith('.csv')
                        or entries[0].file_size > 1536 * 1024 * 1024):
                    raise self.failureException('Vision single CSV / 1.5GiB expanded limit violated')
                expanded_size = entries[0].file_size
            compressed_size = len(payload)
            observe('verified_compressed_bytes', extra={'compressed_bytes': compressed_size,
                                                       'declared_csv_bytes': expanded_size})
        except self.failureException:
            raise
        except Exception as error:
            raise self.failureException(f'Vision input unavailable ({type(error).__name__}); details suppressed') from None

        class Boundary:
            rows = 0
            calls = 0

            def sendFARR(self, targetProcess, functionResult, requestID, complete):
                if targetProcess != 'DATAMANAGER' or functionResult['target'] != 'aggTrade':
                    raise AssertionError('Unexpected original dispatch boundary')
                self.rows += len(functionResult['data'])
                self.calls += 1
                observe('original_dispatch_boundary', extra={'rows': self.rows, 'calls': self.calls})

        boundary = Boundary()
        api = BinanceAPIManager.__new__(BinanceAPIManager)
        api.ipcA = boundary
        api._BinanceAPIManager__binance_visionExecutor = None
        api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
        api._BinanceAPIManager__initializeFetchDispatchState()
        # Explicit formatting metadata matches the BTCUSDT example embedded in
        # binance_api.py; this is not a current exchangeInfo validation.
        api._BinanceAPIManager__binance_TWM_StreamingData = {
            'BTCUSDT': {'quantityPrecision': 3, 'quotePrecision': 8}}
        lower = int(day.timestamp())
        task = {'status': 'fetched', 'dummyFill': False,
                'fetchTarget': (None, [(lower, lower + 86400 - 1)]), 'data': payload}
        del payload  # Task owns the sole retained diagnostic ZIP reference.
        handler = api._BinanceAPIManager__handleFetchTask_VISION_aggTrade
        lines, first_line = inspect.getsourcelines(handler)
        markers = ('with zipfile.ZipFile', 'fetchedAggTrades = polars.read_csv',
                   'if not fetchedAggTrades.is_empty()', 'fetchedAggTrades = (fetchedAggTrades.lazy()',
                   'aggTrades_dict = {', 'del fetchedAggTrades',
                   "fetchTask['status'] = 'formatted'", 'self.ipcA.sendFARR')
        selected = {first_line + index: text.strip() for index, text in enumerate(lines)
                    if any(marker in text for marker in markers)}
        seen = set()

        def trace(frame, event, arg):
            if frame.f_code is not handler.__func__.__code__:
                return None
            if event == 'line' and frame.f_lineno in selected and frame.f_lineno not in seen:
                seen.add(frame.f_lineno)
                observe('original_line: ' + selected[frame.f_lineno], frame)
            return trace

        def profile(frame, event, arg):
            module = frame.f_globals.get('__name__', '')
            name = frame.f_code.co_name
            if event == 'return' and module == 'zipfile' and name == 'read' and isinstance(arg, bytes):
                observe('zipfile.read_return', frame, extra={'expanded_bytes': len(arg)})
            elif module.startswith('polars') and name in ('read_csv', 'collect'):
                if event == 'call' or (event == 'return' and isinstance(arg, polars.DataFrame)):
                    observe(f'original_polars_{name}_{event}', frame, arg)

        previous_trace, previous_profile = sys.gettrace(), sys.getprofile()
        observe('before_original_fetched_stage')
        try:
            sys.settrace(trace)
            sys.setprofile(profile)
            handler('BTCUSDT', 'dm', task, True, 1)
        finally:
            sys.setprofile(previous_profile)
            sys.settrace(previous_trace)
            observe('after_original_handler', extra={'task_status': task['status'],
                                                     'dispatch_rows': boundary.rows})
        self.assertEqual(task['status'], 'complete')
        print('VISION_MEMORY scope: real one-day ZIP and unchanged production ZipFile/read_csv/collect/format/dispatch. '
              'Only IPC boundary records counts without payload duplication; no DB, manager constructor, GC calls, '
              'algorithm substitution or files. Precision metadata=3/8 from embedded example; not current exchangeInfo. '
              'RSS is current process memory; peak_wset is process lifetime high-water (None if unsupported); '
              'DataFrame estimated_size excludes Python/allocator/native overhead. Trace/profile add timing overhead; '
              'not a complete running-service reproduction.', flush=True)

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
        api._BinanceAPIManager__initializeFetchDispatchState()
        # DBVF reads this field even for formatted status; no executor is created.
        api._BinanceAPIManager__binance_visionExecutor = None
        worker, requests, buffer = minimal_worker(boundary)
        request = {'type': 'FILL', 'symbol': 'BTCUSDT', 'fetchedRanges': [],
                   'fetchTargetRanges': [[formatted[0][0], formatted[-1][1]]]}
        requests['active']['kline'][7] = request
        taskQueue = worker._Worker__taskQueue_fetch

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

        index, fetchTask, acceptedRows = 0, None, 0
        for _ in range(len(chunks)+30):
            if fetchTask is None:
                fetchTask = {'status': 'formatted', 'fetchTarget': (None, []), 'data': [chunks[index]]}
            before = len(boundary.results)
            api._BinanceAPIManager__handleFetchTask_VISION_kline('BTCUSDT', 'dm', fetchTask, False, 7)
            if fetchTask['status'] == 'complete':
                index += 1
                fetchTask = None
            if len(boundary.results) == before or index == len(chunks):
                report('bounded_dispatch_before_callbacks')
                self.assertLessEqual(api._BinanceAPIManager__fetchDispatchRows, 14400)
                while boundary.results:
                    requestID, result = boundary.results.popleft()
                    acceptedRows += len(result['data'])
                    worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', requestID, result)
                while boundary.commands:
                    functionID, params = boundary.commands.popleft()
                    getattr(api, '_BinanceAPIManager__far_'+functionID)('DATAMANAGER', **params)
                if requests['pauseRequested'] or index == len(chunks):
                    break
        self.assertTrue(requests['pauseRequested'])
        self.assertTrue(api._BinanceAPIManager__binance_fetchRequests_dmCausePause)
        self.assertLessEqual(acceptedRows, market._FETCHPAUSETHRESHOLD+14400)
        self.assertEqual(requests['queuedRows'], acceptedRows)
        streamMarker = formatted[-1][:-1] + (market.FORMATTEDDATATYPE_STREAMED,)
        worker._Worker__far_onKlineStreamReceival('BINANCEAPI', 'BTCUSDT', streamMarker)
        streamTask = worker._Worker__taskQueue_stream.get_nowait()
        self.assertEqual(streamTask['params']['streamedData'], streamMarker)
        report('queued_history_paused_stream_ready')
        while not taskQueue.empty():
            worker._Worker__th_saveDataFetchResult(taskQueue.get_nowait())
        self.assertEqual(requests['queuedRows'], 0)
        self.assertEqual(requests['bufferedRows'], acceptedRows)
        self.assertEqual(requests['validBufferLength'], acceptedRows)
        self.assertEqual(len(buffer['data']), acceptedRows)
        report('accepted_history_reached_save_buffer')
        print(f'Bounded logical pipeline: accepted_rows={acceptedRows} source_rows={len(formatted)} '
              f'unsent_source_rows={len(formatted)-acceptedRows}; stream queue immediately readable. '
              'Original sender/callback/save-buffer methods only, with delayed recording transport. '
              'No DB flush, real-time latency, throughput, or full manager performance claim.')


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
            tasks = worker._Worker__taskQueue_fetch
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
                    history = list(tasks.queue)
                with worker._Worker__taskQueue_stream.mutex:
                    return list(worker._Worker__taskQueue_stream.queue)+history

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
            if not requests['pauseRequested']:
                finished.clear()
                while time.monotonic() < deadline:
                    dataIPC.processFARRs()
                    if requests['pauseRequested'] and paused.is_set():
                        break
                    time.sleep(0.01)
                else:
                    self.fail('Receiver pause threshold not reached after releasing dispatch credit')
            self.assertTrue(paused.wait(max(0, deadline-time.monotonic())))
            while time.monotonic() < deadline:
                dataIPC.processFARRs()
                with counters.get_lock():
                    sentRows = counters[0]
                if requests['queuedRows'] == sentRows:
                    break
                time.sleep(0.01)
            else:
                self.fail('Final in-transit history did not reach the paused receiver')
            streamTask = worker._Worker__taskQueue_stream.get_nowait()
            self.assertEqual(streamTask['type'], 'onDataStreamReceival')
            streamPosition, pausePosition, position, afterPauseRows = 1, 0, 0, 0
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
            with counters.get_lock():
                sentRows = counters[0]
            self.assertEqual(requests['validBufferLength'], sentRows)
            self.assertLessEqual(sentRows, 28800)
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
