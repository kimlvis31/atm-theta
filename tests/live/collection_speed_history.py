"""Fixed-day opt-in VISION -> real IPC -> original Worker/lab commit timing.

Discovered through test_live_collection_speed. ATM_DIAG_HISTORY_SPEED=1 and
the approved ATM_WRITER_* lab identity are mandatory. ATM_SPEED_TARGET selects
depth, aggTrade or metric; unset runs those three sequentially. No files,
service constructors, production DB connections or trading are used.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
import multiprocessing
import os
import queue
import sys
import threading
import time
from types import SimpleNamespace
import unittest
import uuid
import zipfile

from collection_speed_source import DAY, VISION_BASE, _get
from test_live_history_writer import guard, initialize_schema, prepare_fetch_dispatch, prepare_worker


class _BoundedVisionSession:
    """Bound transport only; original downloader still verifies SHA256 itself."""

    def __init__(self, session, filename, stop, clock):
        self.session, self.filename, self.stop, self.clock = session, filename, stop, clock
        self.calls = 0

    def get(self, url, timeout):
        expected = VISION_BASE + self.filename + ('.CHECKSUM' if self.calls == 0 else '')
        if self.calls >= 2 or url != expected or self.stop.is_set():
            raise ValueError('Unexpected public request; no retry')
        if self.calls:
            if self.stop.wait(1.1):
                raise RuntimeError('Public source stopped')
        checksum = self.calls == 0
        self.calls += 1
        payload, began, ended = _get(self.session, url, 4096 if checksum else 200 * 1024**2)
        self.clock['checksum' if checksum else 'zip'] = [began, ended, len(payload)]
        if not checksum:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                entries = archive.infolist()
                if (len(entries) != 1 or entries[0].is_dir()
                        or not entries[0].filename.endswith('.csv')
                        or entries[0].file_size > 1536 * 1024**2):
                    raise ValueError('Public single CSV / 1.5GiB expanded bound violated')
            self.clock['declared_csv_bytes'] = entries[0].file_size
        return SimpleNamespace(status_code=200, content=payload,
                               text=payload.decode('ascii') if checksum else '')


class HistorySpeedTests(unittest.TestCase):
    def test_public_other_history_to_original_commits(self):
        if os.environ.get('ATM_DIAG_HISTORY_SPEED') != '1':
            self.skipTest('Requires ATM_DIAG_HISTORY_SPEED=1 and approved ATM_WRITER_* lab')
        selected = os.environ.get('ATM_SPEED_TARGET')
        self.assertIn(selected, (None, 'depth', 'aggTrade', 'metric'))
        for target in ((selected,) if selected else ('depth', 'aggTrade', 'metric')):
            # No subTest: any error stops all remaining targets and requests.
            self._measure_target(target)

    def _measure_target(self, target):
        from common.comm import ipc
        from live.core.exchange.binance_api import BinanceAPIManager
        from live.core.market_data import market
        import psycopg2
        from psycopg2.pool import ThreadedConnectionPool
        import requests

        try:
            port = int(os.environ['ATM_WRITER_PORT'])
            probeID = os.environ['ATM_WRITER_ID']
            password = os.environ['ATM_WRITER_PASSWORD']
            timeout = int(os.environ.get('ATM_SPEED_TIMEOUT', '300'))
        except (KeyError, ValueError):
            self.fail('Explicit valid ATM_WRITER_* identity and timeout required')
        self.assertTrue(20000 <= port <= 65000 and port != 10000)
        self.assertRegex(probeID, '^[0-9a-f]{32}$')
        self.assertTrue(password and 30 <= timeout <= 600)
        lower = int(datetime(2026, 12, 6, tzinfo=timezone.utc).timestamp())
        upper = lower + 86400
        folder = {'depth': 'bookDepth', 'aggTrade': 'aggTrades', 'metric': 'metrics'}[target]
        filename = f'data/futures/um/daily/{folder}/BTCUSDT/BTCUSDT-{folder}-{DAY}.zip'
        schema = 'probe_'+uuid.uuid4().hex
        settings = dict(host='127.0.0.1', port=port, dbname='atm_pressure_lab',
                        user='atm_probe', password=password, connect_timeout=5,
                        options=f'-c statement_timeout=15000 -c lock_timeout=3000 -c search_path={schema},public')
        worker = pool = check = session = executor = api = None
        assistants, channels = [], {}
        sourceRequests = queue.Queue()
        stop = threading.Event()
        traces, saves, commits, clock, errors = {}, {}, {}, {}, []
        lock = threading.Lock()
        oldMain, oldThreads = sys.getprofile(), threading.getprofile()
        stage = 'guarded_lab_connect'
        task = None

        def mark(rows, label, stamp):
            with lock:
                for row in rows:
                    trace = traces.setdefault((row[-1], row[0]), {})
                    trace.setdefault(label, stamp)
                    if label == 'ipc_send_ns':
                        trace['expected_write'] = (row[-1] not in market._FORMATTEDDATATYPE_NOSAVE
                            or (target == 'metric' and row[-1] == market.FORMATTEDDATATYPE_INCOMPLETE
                                and any(value is not None for value in row[2:5])))

        formatHandlerName = '__handleFetchTask_VISION_'+target
        callNames = frozenset(('__pp_sendFetchRequests', '__farr_getDataFetchRequestResult',
                               '__th_saveDataFetchResult', '__pp_saveFetchedData',
                               '__logger', 'sendFARR', 'sendFAR', formatHandlerName))

        def profile(frame, event, arg):
            name = frame.f_code.co_name
            if event == 'call':
                if name not in callNames:
                    return
                values = frame.f_locals
                owner = values.get('self')
                if owner is worker and worker is not None:
                    if name == '__pp_sendFetchRequests':
                        if 'worker_fetch_begin_ns' not in clock:
                            clock['worker_fetch_begin_ns'] = time.perf_counter_ns()
                    elif name == '__farr_getDataFetchRequestResult':
                        mark(values['functionResult']['data'], 'callback_ns', time.perf_counter_ns())
                    elif name == '__th_saveDataFetchResult':
                        mark(values['task']['params']['data'], 'handler_ns', time.perf_counter_ns())
                    elif name == '__pp_saveFetchedData':
                        saves[id(frame)] = time.perf_counter_ns()
                if name == '__logger' and (owner is worker or owner is api) and owner is not None:
                    if values.get('logType') in ('Error', 'Warning'):
                        errors.append('Original '+type(owner).__name__+' reported '+values['logType'])
                        stop.set()
                if (name == 'sendFARR' and owner is getattr(api, 'ipcA', None)
                        and values.get('targetProcess') == 'DATAMANAGER'):
                    result = values['functionResult']
                    if result.get('target') == target:
                        mark(result['data'], 'ipc_send_ns', time.perf_counter_ns())
                if (worker is not None and name == 'sendFAR'
                        and owner is worker._Worker__ipcA
                        and values.get('functionID') == 'fetchData'
                        and 'fetch_request_ns' not in clock):
                    clock['fetch_request_ns'] = time.perf_counter_ns()
                if owner is api and name == formatHandlerName and 'format_begin_ns' not in clock:
                    current = values['fetchTask']
                    if current['status'] == 'waitingResult' and current['future'].done():
                        clock['format_begin_ns'] = time.perf_counter_ns()
                return
            if name != '__pp_saveFetchedData' or worker is None:
                return
            if event == 'return':
                if frame.f_locals.get('self') is worker:
                    saves.pop(id(frame), None)
                return
            if (event in ('c_call', 'c_return', 'c_exception')
                    and getattr(arg, '__name__', '') == 'commit'
                    and getattr(arg, '__self__', None) is worker._Worker__pgConn_write
                    and frame.f_locals.get('self') is worker):
                now = time.perf_counter_ns()
                if event == 'c_call':
                    rows = frame.f_locals['pgParams_data'][target]
                    ticks = [(row[-1], row[0]) for row in rows if row[1] == 'BTCUSDT']
                    commits[id(frame)] = ticks
                    with lock:
                        for tick in ticks:
                            trace = traces.setdefault(tick, {})
                            trace['save_begin_ns'] = saves[id(frame)]
                            trace['commit_begin_ns'] = now
                elif event == 'c_return':
                    with lock:
                        for tick in commits.pop(id(frame), []):
                            traces[tick]['commit_end_ns'] = now
                else:
                    errors.append('Original lab commit raised an exception')
                    stop.set()
        def fetch(requester, requestID, symbol, target, fetchTargetRanges):
            if (requester != 'DATAMANAGER' or symbol != 'BTCUSDT' or target != selectedTarget
                    or fetchTargetRanges != [(lower, upper-1)] or not sourceRequests.empty() or task is not None):
                errors.append('Unexpected or duplicate original Worker fetch request')
                stop.set()
                return
            sourceRequests.put(requestID)

        selectedTarget = target
        try:
            check = psycopg2.connect(**settings)
            guard(check, probeID)
            stage = 'original_schema_and_descriptor'
            initialize_schema(check, schema)
            # Target comes only from the literal validated allowlist above.
            with check.cursor() as cur:
                cur.execute(f'INSERT INTO descriptors(symbol,{target.lower()}_firstopents) VALUES(%s,%s)',
                            ('BTCUSDT', lower))
            check.commit()
            check.close()
            check = None
            pool = ThreadedConnectionPool(1, 2, **settings)
            context = multiprocessing.get_context('spawn')
            channels = {name: context.Queue() for name in ('DATAMANAGER', 'BINANCEAPI', 'GUI')}
            threading.setprofile(profile)
            sys.setprofile(profile)
            dataIPC = ipc.IPCAssistant('DATAMANAGER', channels)
            sourceIPC = ipc.IPCAssistant('BINANCEAPI', channels)
            guiIPC = ipc.IPCAssistant('GUI', channels)
            assistants.extend((dataIPC, sourceIPC, guiIPC))
            for notification in ('onFetchStatusUpdate', 'onCurrenciesUpdate'):
                guiIPC.addFARHandler(notification, lambda requester, **params: None,
                                     executionThread=ipc._THREADTYPE_AT, immediateResponse=True)
            sourceIPC.addFARHandler('fetchData', fetch, executionThread=ipc._THREADTYPE_MT,
                                    immediateResponse=False)
            worker = prepare_worker(dataIPC, pool, [[(lower,)]])
            guard(worker._Worker__pgConn_write, probeID)
            state = worker._Worker__marketData['BTCUSDT']
            state['kline_firstOpenTS'] = None
            state[f'{target}_firstOpenTS'] = lower
            state[f'_stream_{target}s']['firstOpenTS'] = upper
            worker._Worker__fetchRequests['pending'][target].add('BTCUSDT')
            api = BinanceAPIManager.__new__(BinanceAPIManager)
            api.ipcA = sourceIPC
            api.config_BinanceAPI = {'print_Error': True, 'print_Warning': True, 'print_Update': False}
            api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
            prepare_fetch_dispatch(api)
            api._BinanceAPIManager__binance_TWM_StreamingData = {
                'BTCUSDT': {'quantityPrecision': 3, 'quotePrecision': 8}}
            executor = ThreadPoolExecutor(max_workers=1)
            api._BinanceAPIManager__binance_visionExecutor = executor
            session = requests.Session()
            session.trust_env = False
            session.auth = None
            session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
            api._BinanceAPIManager__binance_visionSession = _BoundedVisionSession(
                session, filename, stop, clock)
            handler = getattr(api, '_BinanceAPIManager__handleFetchTask_VISION_'+target)
            stage = 'original_Worker_fetch_to_public_archive_to_commit'
            deadline, nextReport = time.monotonic()+timeout, time.monotonic()+30
            worker._Worker__wThread.start()
            requestID = None
            while time.monotonic() < deadline:
                self.assertFalse(errors, '; '.join(errors))
                self.assertTrue(worker._Worker__wThread.is_alive(), 'Original Worker loop exited')
                sourceIPC.processFARs()
                dataIPC.processFARRs()
                if task is None:
                    try:
                        requestID = sourceRequests.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        task = {'status': 'pending', 'dummyFill': False,
                                'fetchTarget': (filename, [(lower, upper-1)]), 'data': None}
                if task is not None and task['status'] != 'complete':
                    if task['status'] == 'waitingResult' and task['future'].done():
                        # Original DBVF otherwise retries None. Stop before that branch.
                        self.assertIsNotNone(task['future'].result(), 'Original public download failed; no retry')
                    handler('BTCUSDT', 'dm', task, True, requestID)
                if task is not None and task['status'] == 'complete':
                    with lock:
                        stored = [trace for trace in traces.values() if trace.get('expected_write')]
                        done = bool(stored) and all('commit_end_ns' in trace for trace in stored)
                    if done:
                        break
                if time.monotonic() >= nextReport:
                    print('HISTORY_SPEED '+json.dumps(dict(target=target, event='progress',
                          status=task['status'] if task else 'awaiting_original_fetch')), flush=True)
                    nextReport = time.monotonic()+30
                stop.wait(.005)
            else:
                self.fail('Bounded history deadline exceeded before original successful commits')
            self.assertFalse(errors, '; '.join(errors))
            stage = 'final_guarded_count_verification'
            check = psycopg2.connect(**settings)
            guard(check, probeID)
            check.set_session(readonly=True, autocommit=True)
            sourceColumn = {'depth': 'dtype', 'aggTrade': 'attype', 'metric': 'mtype'}[target]
            with check.cursor() as cur:
                cur.execute(f'SELECT {sourceColumn},COUNT(*),MIN(t_open),MAX(t_open) FROM {target.lower()}s '
                            'WHERE symbol=%s GROUP BY '+sourceColumn, ('BTCUSDT',))
                actual = cur.fetchall()
            with lock:
                expected = {}
                for (source, tick), trace in traces.items():
                    if not trace['expected_write']:
                        continue
                    self.assertTrue(lower <= tick < upper)
                    self.assertTrue(all(label in trace for label in
                        ('ipc_send_ns', 'callback_ns', 'handler_ns', 'save_begin_ns', 'commit_begin_ns', 'commit_end_ns')))
                    expected.setdefault(source, []).append(tick)
                self.assertEqual(sorted(actual), sorted((source, len(ticks), min(ticks), max(ticks))
                                 for source, ticks in expected.items()))
                allTraces = [trace for trace in traces.values() if trace['expected_write']]
                end = max(trace['commit_end_ns'] for trace in allTraces)
                durations = {}
                for label, begin, finish in (
                    ('ipc_to_callback', 'ipc_send_ns', 'callback_ns'),
                    ('callback_to_handler', 'callback_ns', 'handler_ns'),
                    ('handler_to_save', 'handler_ns', 'save_begin_ns'),
                    ('save_to_commit_begin', 'save_begin_ns', 'commit_begin_ns'),
                    ('commit', 'commit_begin_ns', 'commit_end_ns'),
                    ('ipc_to_commit', 'ipc_send_ns', 'commit_end_ns')):
                    values = [(trace[finish]-trace[begin])/1e6 for trace in allTraces]
                    durations[label+'_ms'] = {'min': min(values), 'max': max(values)}
            report = dict(target=target, day=DAY, verified_rows=len(allTraces),
                          request_to_commit_ms=(end-clock['fetch_request_ns'])/1e6,
                          checksum_download_ms=(clock['checksum'][1]-clock['checksum'][0])/1e6,
                          zip_download_ms=(clock['zip'][1]-clock['zip'][0])/1e6,
                          download_clock_ns=clock, stage_ranges=durations,
                          formatter_to_first_ipc_ms=(min(t['ipc_send_ns'] for t in allTraces)-clock['format_begin_ns'])/1e6,
                          execution='same-process real multiprocessing queues/IPCAssistants; original Worker loop',
                          precision='embedded BTCUSDT example quantity=3 quote=8; no exchangeInfo validation',
                          observer='sys/thread profile adds overhead; fixed one day, no sustained-service claim')
            print('HISTORY_SPEED '+json.dumps(report, sort_keys=True), flush=True)
        except self.failureException:
            raise
        except Exception as error:
            origin = error.__traceback__
            while origin.tb_next is not None:
                origin = origin.tb_next
            raise self.failureException(f'History speed stopped target={target} stage={stage} '
                                        f'class={type(error).__name__} at {origin.tb_frame.f_code.co_name}:'
                                        f'{origin.tb_lineno}; no public retry') from None
        finally:
            stop.set()
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
            if worker is not None:
                closer = threading.Thread(target=worker.terminate, daemon=True)
                closer.start()
                closer.join(20)
                if closer.is_alive():
                    worker._Worker__pgConn_write.cancel()
                    closer.join(5)
                    print('HISTORY_SPEED Worker shutdown exceeded bound; lab owner must stop isolated DB', flush=True)
            for assistant in reversed(assistants):
                assistant.terminate()
            for channel in channels.values():
                channel.cancel_join_thread()
                channel.close()
            if check is not None:
                check.close()
            if pool is not None and worker is None:
                pool.closeall()
            if session is not None:
                session.close()
            sys.setprofile(oldMain)
            threading.setprofile(oldThreads)
