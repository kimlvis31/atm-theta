"""Opt-in public-input -> original IPC/Worker -> guarded lab commit timing.

Run: python tests/run_tests.py test_live_collection_speed
Requires ATM_DIAG_COLLECTION_SPEED=1 and the approved isolated writer's
ATM_WRITER_PORT, ATM_WRITER_ID and ATM_WRITER_PASSWORD environment variables.
ATM_SPEED_MODE=history (default) measures the exact UTC day 2026-12-06;
ATM_SPEED_MODE=stream measures ATM_SPEED_SAMPLES=3 (2..3) real closed minutes.
ATM_SPEED_TIMEOUT=300 (30..600) bounds the complete run. No app entry point,
production database, trading, file cache, Docker command or retry is used.
The existing guarded lab/container is kept and reused; no schema is removed.
"""

from datetime import datetime, timezone
import json
import multiprocessing
import os
import queue
import re
import sys
import threading
import time
import traceback
import unittest
import uuid

from collection_speed_source import producer
from collection_speed_history import HistorySpeedTests
from test_live_history_writer import guard, initialize_schema, prepare_worker


class CollectionSpeedTests(unittest.TestCase):
    def test_public_collection_to_original_commit(self):
        if os.environ.get('ATM_DIAG_COLLECTION_SPEED') != '1':
            self.skipTest('Requires explicit approved collection-speed environment')
        from common.comm import ipc
        from live.core.market_data import market
        import psycopg2
        from psycopg2.pool import ThreadedConnectionPool

        try:
            port = int(os.environ['ATM_WRITER_PORT'])
            probeID = os.environ['ATM_WRITER_ID']
            password = os.environ['ATM_WRITER_PASSWORD']
            mode = os.environ.get('ATM_SPEED_MODE', 'history')
            samples = int(os.environ.get('ATM_SPEED_SAMPLES', '3'))
            timeout = int(os.environ.get('ATM_SPEED_TIMEOUT', '300'))
        except (KeyError, ValueError):
            self.fail('Missing/invalid explicit isolated writer environment; details suppressed')
        self.assertTrue(20000 <= port <= 65000 and port != 10000)
        self.assertTrue(re.fullmatch('[0-9a-f]{32}', probeID) is not None)
        self.assertTrue(password and mode in ('history', 'stream') and 2 <= samples <= 3
                        and 30 <= timeout <= 600)
        day = '2026-12-06'
        schema = 'probe_'+uuid.uuid4().hex
        settings = dict(host='127.0.0.1', port=port, dbname='atm_pressure_lab', user='atm_probe',
                        password=password, connect_timeout=5,
                        options=f'-c statement_timeout=15000 -c lock_timeout=3000 -c search_path={schema},public')
        check = pool = worker = source = None
        channels, assistants = {}, []
        reports = stop = None
        traces, saves, commits, received = {}, {}, {}, {}
        historyRequests = []
        sourceSummary = {}
        traceLock = threading.Lock()
        oldMainProfile, oldThreadProfile = sys.getprofile(), threading.getprofile()
        stage = 'isolated_preflight_connect'

        def remember(rows, label, now):
            with traceLock:
                for row in rows:
                    traces.setdefault((row[-1], row[0]), {}).setdefault(label, now)

        def profile(frame, event, arg):
            """Observe originals; do not wrap methods, cursors, SQL or gates."""
            name = frame.f_code.co_name
            if name == 'sendFAR':
                if mode == 'history' and event == 'call' and worker is not None:
                    now = time.perf_counter_ns()
                    values = frame.f_locals
                    params = values.get('functionParams') or {}
                    if (values.get('self') is worker._Worker__ipcA
                            and values.get('functionID') == 'fetchData'
                            and params.get('symbol') == 'BTCUSDT' and params.get('target') == 'kline'):
                        with traceLock:
                            historyRequests.append(now)
                return
            if name not in ('__far_onKlineStreamReceival', '__farr_getDataFetchRequestResult',
                            '__th_onDataStreamReceival', '__th_saveDataFetchResult',
                            '__pp_saveStreamedData', '__pp_saveFetchedData'):
                return
            if (event not in ('call', 'return')
                    and getattr(arg, '__name__', '') != 'commit'):
                return
            if frame.f_locals.get('self') is not worker or worker is None:
                return
            now = time.perf_counter_ns()
            if event == 'call':
                if name == '__far_onKlineStreamReceival':
                    remember([frame.f_locals['kline']], 'callback_ns', now)
                elif name == '__farr_getDataFetchRequestResult':
                    remember(frame.f_locals['functionResult']['data'], 'callback_ns', now)
                elif name == '__th_onDataStreamReceival':
                    remember([frame.f_locals['task']['params']['streamedData']], 'handler_ns', now)
                elif name == '__th_saveDataFetchResult':
                    remember(frame.f_locals['task']['params']['data'], 'handler_ns', now)
                elif name in ('__pp_saveStreamedData', '__pp_saveFetchedData'):
                    saves[id(frame)] = now
            if (event in ('c_call', 'c_return', 'c_exception')
                    and getattr(arg, '__name__', '') == 'commit'
                    and getattr(arg, '__self__', None) is worker._Worker__pgConn_write
                    and name in ('__pp_saveStreamedData', '__pp_saveFetchedData')):
                key = (threading.get_ident(), id(frame))
                if event == 'c_call':
                    params = frame.f_locals.get('pgParams_data', frame.f_locals.get('sqlParams_data_total', {}))
                    ticks = [(row[-1], row[0]) for row in params.get('kline', []) if row[1] == 'BTCUSDT']
                    commits[key] = ticks
                    with traceLock:
                        for tick in ticks:
                            trace = traces.setdefault(tick, {})
                            trace['save_begin_ns'] = saves[id(frame)]
                            trace['commit_begin_ns'] = now
                else:
                    ticks = commits.pop(key, [])
                    if event == 'c_return':
                        with traceLock:
                            for tick in ticks:
                                traces[tick]['commit_end_ns'] = now
            if event == 'return' and name in ('__pp_saveStreamedData', '__pp_saveFetchedData'):
                saves.pop(id(frame), None)

        def read_reports():
            setup = None
            while True:
                try:
                    message = reports.get_nowait()
                except queue.Empty:
                    break
                if message['type'] == 'error':
                    self.fail('Public source failed: '+json.dumps(message, sort_keys=True))
                if message['type'] == 'setup':
                    setup = message
                elif message['type'] == 'sample':
                    self.assertNotIn(message['sample_id'], received, 'Duplicate source sample')
                    self.assertTrue(message['rows'], 'Empty public sample')
                    received[message['sample_id']] = message
                elif message['type'] == 'source_summary':
                    self.assertFalse(sourceSummary, 'Duplicate public source summary')
                    sourceSummary.update(message)
            return setup

        try:
            check = psycopg2.connect(**settings)
            stage = 'isolated_identity_guard'
            guard(check, probeID)  # Before source access, DDL/DML or Worker connection.
            stage = 'isolated_original_DDL'
            initialize_schema(check, schema)
            context = multiprocessing.get_context('spawn')
            channels = {name: context.Queue() for name in ('DATAMANAGER', 'BINANCEAPI', 'GUI')}
            reports = context.Queue()
            ready, start, stop, complete = (context.Event() for _ in range(4))
            source = context.Process(target=producer,
                                     args=(channels, reports, ready, start, stop, complete,
                                           mode, day, samples, timeout))
            stage = 'public_source_setup'
            deadline = time.monotonic()+timeout
            source.start()
            setup = None
            while setup is None and time.monotonic() < deadline:
                setup = read_reports()
                self.assertTrue(source.is_alive(), 'Public source exited before setup')
                if setup is None:
                    stop.wait(.01)
            self.assertIsNotNone(setup, 'Public source setup deadline exceeded')
            firstOpen = setup['first_open']
            self.assertTrue(isinstance(firstOpen, int) and firstOpen % 60 == 0)
            if mode == 'history':
                self.assertEqual(firstOpen, int(datetime(2026, 12, 6, tzinfo=timezone.utc).timestamp()))
            stage = 'isolated_descriptor_seed'
            with check.cursor() as cur:
                cur.execute('INSERT INTO descriptors(symbol,kline_firstopents) VALUES(%s,%s)',
                            ('BTCUSDT', firstOpen))
            check.commit()
            check.close()
            check = None
            pool = ThreadedConnectionPool(1, 2, **settings)
            threading.setprofile(profile)
            sys.setprofile(profile)
            dataIPC = ipc.IPCAssistant('DATAMANAGER', channels)
            guiIPC = ipc.IPCAssistant('GUI', channels)
            assistants.extend((dataIPC, guiIPC))
            for notification in ('onFetchStatusUpdate', 'onCurrenciesUpdate'):
                guiIPC.addFARHandler(notification, lambda requester, **params: None,
                                     executionThread=ipc._THREADTYPE_AT, immediateResponse=True)
            worker = prepare_worker(dataIPC, pool, [[(firstOpen,)]])
            stage = 'isolated_Worker_identity_guard'
            guard(worker._Worker__pgConn_write, probeID)
            dataIPC.addFARHandler('onKlineStreamReceival', worker._Worker__far_onKlineStreamReceival,
                                  executionThread=ipc._THREADTYPE_AT, immediateResponse=False)
            worker._Worker__wThread.start()
            start.set()
            stage = 'original_Worker_collection'
            nextProgress = time.monotonic()+30
            while time.monotonic() < deadline:
                read_reports()
                dataIPC.processFARRs()  # Original main-thread response affinity.
                self.assertTrue(worker._Worker__wThread.is_alive(), 'Original Worker loop exited')
                self.assertTrue(source.is_alive() or complete.is_set(), 'Public source exited unexpectedly')
                expectedSamples = 2 if mode == 'history' else samples
                if (complete.is_set() and len(received) == expectedSamples
                        and (mode == 'history' or sourceSummary)):
                    with traceLock:
                        done = all('commit_end_ns' in traces.get((row[-1], row[0]), {})
                                   for sample in received.values() for row in sample['rows'])
                    if done:
                        break
                if time.monotonic() >= nextProgress:
                    with traceLock:
                        committed = sum('commit_end_ns' in trace for trace in traces.values())
                    print('COLLECTION_SPEED '+json.dumps(dict(event='progress', mode=mode,
                          samples_received=len(received), successfully_committed_rows=committed)), flush=True)
                    nextProgress = time.monotonic()+30
                stop.wait(.01)
            else:
                self.fail('Collection deadline exceeded before all original successful commits')

            # One final observer connection/read after writes; no query/poll in the measured path.
            stage = 'isolated_final_read'
            check = psycopg2.connect(**settings)
            guard(check, probeID)
            check.set_session(readonly=True, autocommit=True)
            with check.cursor() as cur:
                cur.execute('SELECT ktype,count(*) FROM klines WHERE symbol=%s GROUP BY ktype', ('BTCUSDT',))
                actualCounts = dict(cur.fetchall())
                cur.execute('SELECT t_open,t_close,p_open,p_high,p_low,p_close,ntrades,v,q,v_tb,q_tb,ktype '
                            'FROM klines WHERE symbol=%s ORDER BY ktype,t_open', ('BTCUSDT',))
                actualRows = cur.fetchall()
            expectedRows, expectedCounts = {}, {}
            for sample in received.values():
                for row in sample['rows']:
                    key = (row[-1], row[0])
                    self.assertNotIn(key, expectedRows, 'Duplicate public input row')
                    self.assertTrue(row[-2], 'Public input is not closed')
                    expectedRows[key] = tuple(row[:11])+(row[-1],)
                    expectedCounts[row[-1]] = expectedCounts.get(row[-1], 0)+1
            self.assertEqual(actualCounts, expectedCounts, 'Final SQL source counts mismatch')
            self.assertEqual(len(actualRows), len(expectedRows), 'Final SQL row count mismatch')
            for row in actualRows:
                expected = expectedRows[(row[-1], row[0])]
                self.assertEqual(tuple(float(value) for value in row[:-1]),
                                 tuple(float(value) for value in expected[:-1]), 'Final SQL candle content mismatch')
            if mode == 'history':
                history = [sample for sample in received.values() if sample['kind'] == 'history']
                self.assertEqual(len(history), 1)
                self.assertEqual([row[0] for row in history[0]['rows']],
                                 list(range(firstOpen, firstOpen+86400, 60)))
                self.assertEqual(len(history[0]['rows']), 1440)
            else:
                ticks = sorted(row[0] for row in expectedRows.values())
                self.assertEqual(ticks, list(range(firstOpen, firstOpen+60*samples, 60)))
                self.assertEqual(expectedCounts.get(market.FORMATTEDDATATYPE_STREAMED), samples)

            stage = 'measurement_report'
            for sample in received.values():
                with traceLock:
                    stages = [dict(traces[(row[-1], row[0])]) for row in sample['rows']]
                required = ('callback_ns', 'handler_ns', 'save_begin_ns', 'commit_begin_ns', 'commit_end_ns')
                self.assertTrue(all(all(key in trace for key in required) for trace in stages),
                                'Original Worker stage trace incomplete')
                stamps = dict(sample['stamps'])
                for key in required:
                    stamps[key] = (max if key == 'commit_end_ns' else min)(trace[key] for trace in stages)
                chain = ('source_start_ns', 'receive_ns', 'transform_begin_ns', 'transform_end_ns',
                         'ipc_send_ns', 'callback_ns', 'handler_ns', 'save_begin_ns',
                         'commit_begin_ns', 'commit_end_ns')
                self.assertTrue(all(key in stamps for key in chain), 'Public source timing trace incomplete')
                self.assertTrue(all(stamps[a] <= stamps[b] for a, b in zip(chain, chain[1:])),
                                'Non-monotonic full-path timing trace')
                elapsed = (stamps['commit_end_ns']-stamps['source_start_ns'])/1e9
                durations = {a.removesuffix('_ns')+'_to_'+b.removesuffix('_ns')+'_ms':
                             (stamps[b]-stamps[a])/1e6 for a, b in zip(chain, chain[1:])}
                requestTiming = {}
                if sample['kind'] == 'history':
                    self.assertEqual(len(historyRequests), 1, 'Original history fetch request trace incomplete')
                    stamps['fetch_request_ns'] = historyRequests[0]
                    self.assertLessEqual(historyRequests[0], stamps['source_start_ns'])
                    requestTiming = dict(fetch_request_ns=historyRequests[0],
                                         fetch_request_to_commit_ms=(stamps['commit_end_ns']-historyRequests[0])/1e6)
                print('COLLECTION_SPEED '+json.dumps(dict(event='sample', mode=mode,
                      sample_id=sample['sample_id'], kind=sample['kind'], rows=len(sample['rows']),
                      first_open=sample['rows'][0][0], last_open=sample['rows'][-1][0],
                      source=sample.get('source', {}),
                      source_bytes=sample.get('source_bytes'), ipc_pickle_bytes=sample.get('ipc_pickle_bytes'),
                      monotonic_ns=stamps, durations_ms=durations, end_to_end_s=elapsed,
                      rows_per_s=len(sample['rows'])/elapsed,
                      final_sql_content_verified=True, **requestTiming), sort_keys=True), flush=True)
            if sourceSummary:
                print('COLLECTION_SPEED '+json.dumps(dict(sourceSummary, event='source_summary', mode=mode),
                                                    sort_keys=True), flush=True)
            print('COLLECTION_SPEED '+json.dumps(dict(event='scope', mode=mode,
                  clock='cross-process perf_counter_ns', commit='successful original psycopg2 commit return',
                  final_counts=actualCounts, stream_save_interval_s=market._STREAMDATASAVEINTERVAL_S,
                  periodic_gate_ns=market._PERIODICPROCESSINTERVAL_NS,
                  notes='Original transforms/IPC/Worker/gates/SQL; fresh lab hypertables; profiler overhead included; '
                        'stream setup wait included in first sample; final SQL verification excluded; '
                        'existing guarded lab kept and reused')), flush=True)
        except self.failureException:
            raise
        except Exception as error:
            frames = traceback.extract_tb(error.__traceback__)
            location = f'{frames[-1].name}:{frames[-1].lineno}' if frames else 'unknown'
            pgcode = getattr(error, 'pgcode', None)
            pgcode = pgcode if isinstance(pgcode, str) and re.fullmatch('[A-Z0-9]{5}', pgcode) else 'none'
            raise self.failureException(f'Collection speed failed stage={stage} location={location} '
                                        f'class={type(error).__name__} pgcode={pgcode}; details suppressed') from None
        finally:
            sys.setprofile(oldMainProfile)
            threading.setprofile(oldThreadProfile)
            if stop is not None:
                stop.set()
            if source is not None and source.pid is not None:
                source.join(3)
                if source.is_alive():
                    source.terminate()
                    source.join(3)
                if source.is_alive():
                    source.kill()
                    source.join(3)
            if worker is not None:
                closer = threading.Thread(target=worker.terminate, daemon=True)
                closer.start()
                closer.join(20)
                if closer.is_alive():
                    try:
                        worker._Worker__pgConn_write.cancel()
                    except Exception:
                        pass
                    closer.join(5)
                    print('COLLECTION_SPEED watchdog: Worker shutdown exceeded bound; lab owner must stop isolated DB')
            for assistant in reversed(assistants):
                assistant.terminate()
            for channel in (*channels.values(), reports):
                if channel is not None:
                    channel.cancel_join_thread()
                    channel.close()
            if check is not None:
                check.close()
            if pool is not None and worker is None:
                pool.closeall()
            if source is not None and source.pid is not None and not source.is_alive():
                source.close()
