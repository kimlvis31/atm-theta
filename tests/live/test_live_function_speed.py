"""Explicit BTCUSDT synthetic benchmarks, before changing the 35 functions.

Use tests/run_tests.py test_live_function_speed with ATM_DIAG_FUNCTION_SPEED=1.
ATM_EDGE_GROUP=dispatch|exchange|storage optionally selects a single group.
Storage requires the previously verified local ATM_WRITER_* test database.
Only function calls are timed. Fixture creation, validation, cleanup and the
initial trace verifying the original function are excluded from each sample.
"""

from collections import Counter
from contextlib import redirect_stdout
import importlib
import inspect
import io
import json
import os
import statistics
import sys
import time
import unittest


TARGETS = {
    'storage': {
        'Worker': ('__init__', '__processLoop', 'terminate', '__pp_saveStreamedData',
                   '__pp_saveFetchedData', '__th_initialDBRead', '__th_setMarketDataCollection',
                   '__th_resetMarketData', '__th_refetchDummyMarketData')},
    'dispatch': {
        'Worker': ('__far_onKlineStreamReceival', '__far_onDepthStreamReceival',
                   '__far_onAggTradeStreamReceival', '__far_onMetricStreamReceival',
                   '__farr_getDataFetchRequestResult', '__th_saveDataFetchResult',
                   '__th_onDataStreamReceival', '__pp_sendFetchRequests'),
        'BinanceAPIManager': ('__init__', '__processSymbolFetchRequests',
                              '__far_pauseMarketDataFetch', '__far_continueMarketDataFetch',
                              '__generateFetchTasks', '__initializeStreamingDataForSymbol')},
    'exchange': {
        'BinanceAPIManager': ('__handleFetchTask_VISION_kline', '__handleFetchTask_VISION_depth',
                              '__handleFetchTask_VISION_aggTrade', '__handleFetchTask_VISION_metric',
                              '__handleFetchTask_REST_kline', '__handleFetchTask_REST_depth',
                              '__handleFetchTask_REST_aggTrade', '__handleFetchTask_REST_metric',
                              '__processInternalStreamMessages_Metric', '__generateInternalStreamMessages',
                              '__processTWMStreamMessages_DepthUpdate', '__processTWMStreamMessages_AggTrade')}}


class LiveFunctionSpeed(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_STAGE_SPEED') == 'final_drain',
                         'Opt-in isolated original final-drain comparison')
    def test_final_drain(self):
        from pathlib import Path
        import psycopg2
        from psycopg2.pool import ThreadedConnectionPool
        from test_live_stage_speed import select_source
        root = select_source()
        from edge_inputs import S, T, IPC, kline, lab
        from test_live_history_writer import prepare_worker, guard
        from live.core.market_data import market
        self.assertTrue(Path(market.__file__).resolve().is_relative_to(root))
        count = 1440
        after_tick = os.environ.get('ATM_DRAIN_AFTER_TICK') == '1'
        fetched = [(T+i*60, T+i*60+59, 10., 1000., 1.2, True, market.FORMATTEDDATATYPE_FETCHED)
                   for i in range(count)]
        streamed = [(T+(count+i)*60, T+(count+i)*60+59, 10., 1000., 1.2, True,
                     market.FORMATTEDDATATYPE_STREAMED) for i in range(count)]
        observations = {}
        with lab() as (settings, schema):
            for scenario in ('stream', 'fetch', 'mixed'):
                samples = []
                for iteration in range(8):
                    prepare_started = time.perf_counter()
                    pool = ThreadedConnectionPool(1, 3, **settings)
                    worker = prepare_worker(IPC(), pool, [[kline()]])
                    conn = worker._Worker__pgConn_write
                    observer = None
                    try:
                        guard(conn, os.environ['ATM_WRITER_ID'])
                        with conn.cursor() as cur:
                            cur.execute('SELECT current_schema()')
                            self.assertEqual(cur.fetchone(), (schema,))
                            cur.execute('DELETE FROM metrics WHERE symbol=%s', (S,))
                            cur.execute('DELETE FROM descriptors WHERE symbol=%s', (S,))
                            cur.execute('INSERT INTO descriptors(symbol,kline_firstopents) VALUES(%s,%s)', (S, T))
                        conn.commit()
                        observer = psycopg2.connect(**settings)
                        guard(observer, os.environ['ATM_WRITER_ID'])
                        with observer.cursor() as cur:
                            cur.execute("SELECT count(*) FROM pg_stat_activity WHERE wait_event_type='IO'")
                            self.assertEqual(cur.fetchone()[0], 0, 'Real IO wait present; equal no-IO comparison unavailable')
                        observer.rollback()
                        state = worker._Worker__marketData[S]
                        empty_tick_seconds = None
                        empty_tick_finished = None
                        if after_tick:
                            self.assertEqual(worker._Worker__pendingFetchRows(), 0)
                            self.assertTrue(all(not state[f'_stream_{target}s'][target+'s'] and
                                                not state[f'_stream_{target}s']['ranges']
                                                for target in ('kline', 'depth', 'aggTrade', 'metric')))
                            tick_started = time.perf_counter()
                            with redirect_stdout(io.StringIO()):
                                worker.runPeriodicProcesses()
                            empty_tick_finished = time.perf_counter()
                            empty_tick_seconds = empty_tick_finished-tick_started
                        with redirect_stdout(io.StringIO()):
                            if scenario in ('fetch', 'mixed'):
                                worker._Worker__fetchRequests['active']['metric'][77] = dict(
                                    symbol=S, type='FILL', fetchedRanges=[], fetchTargetRanges=[[T, T+count*60-1]])
                                worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', 77,
                                    dict(target='metric', fetchedRange=[T, T+count*60-1],
                                         status='complete', data=fetched.copy()))
                                worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
                            if scenario in ('stream', 'mixed'):
                                for row in streamed:
                                    worker._Worker__far_onMetricStreamReceival('BINANCEAPI', S, row)
                                    worker._Worker__th_onDataStreamReceival(worker._Worker__taskQueue_stream.get_nowait())
                        state = worker._Worker__marketData[S]
                        expected_stream = count if scenario in ('stream', 'mixed') else 0
                        expected_fetch = count if scenario in ('fetch', 'mixed') else 0
                        self.assertEqual(len(state['_stream_metrics']['metrics']), expected_stream)
                        self.assertEqual(len(state['_fetch_metrics_fill']['data']), expected_fetch)
                        # Use the real stop sentinel and unchanged producer/final-save/close sequence.
                        worker._Worker__taskQueue_priority.put(None)
                        prepare_seconds = time.perf_counter()-prepare_started
                        calls, busy_checks, entered = [], [], {}
                        methods = {
                            market.Worker._Worker__pp_saveStreamedData.__code__: 'stream',
                            market.Worker._Worker__pp_saveFetchedData.__code__: 'fetch'}
                        busy_code = market.Worker._Worker__checkDBBusy.__code__

                        def profile(frame, event, arg):
                            kind = methods.get(frame.f_code)
                            if kind is not None and frame.f_locals.get('self') is worker:
                                if event == 'call':
                                    parent = frame.f_back
                                    phase = 'final_fetch_tail'
                                    while parent is not None:
                                        if parent.f_code is market.Worker.runPeriodicProcesses.__code__:
                                            phase = 'forced_periodic' if parent.f_locals.get('ignoreTimer', False) else 'ordinary_periodic'
                                            break
                                        parent = parent.f_back
                                    entered[id(frame)] = (time.perf_counter(),
                                        bool(getattr(worker, '_Worker__finalStorageDrain', False)),
                                        len(state['_stream_metrics']['metrics']) if kind == 'stream' else worker._Worker__pendingFetchRows(), phase)
                                elif event == 'return':
                                    start, final, rows, phase = entered.pop(id(frame))
                                    calls.append(dict(kind=kind, seconds=time.perf_counter()-start,
                                        phase=phase, final_storage_drain=final, rows_before=rows,
                                        rows_after=len(state['_stream_metrics']['metrics']) if kind == 'stream' else worker._Worker__pendingFetchRows()))
                            elif frame.f_code is busy_code and event == 'return' and frame.f_locals.get('self') is worker:
                                busy_checks.append(dict(returned_busy=bool(arg),
                                    final_storage_drain=bool(getattr(worker, '_Worker__finalStorageDrain', False)),
                                    check_error=bool(getattr(worker, '_Worker__dbBusyCheckError', False))))

                        previous_profile = sys.getprofile()
                        with redirect_stdout(io.StringIO()):
                            sys.setprofile(profile)
                            start = time.perf_counter()
                            tick_to_shutdown_seconds = None if empty_tick_finished is None else start-empty_tick_finished
                            try:
                                worker._Worker__processLoop()
                            finally:
                                ended = time.perf_counter()
                                sys.setprofile(previous_profile)
                        self.assertIsNone(worker._Worker__shutdownError)
                        self.assertFalse(state['_stream_metrics']['ranges'])
                        self.assertEqual(worker._Worker__pendingFetchRows(), 0)
                        self.assertEqual(worker._Worker__fetchRequests['queuedRows'], 0)
                        self.assertEqual(worker._Worker__fetchRequests['bufferedRows'], 0)
                        self.assertEqual(worker._Worker__fetchRequests['validBufferLength'], 0)
                        self.assertTrue(all(not item['returned_busy'] and not item['check_error'] for item in busy_checks),
                                        'Observed busy/check-error path is outside the equal no-IO benchmark')
                        read_started = time.perf_counter()
                        with observer.cursor() as cur:
                            cur.execute('SELECT mtype,count(*),min(t_open),max(t_open),'
                                        'bool_and(COALESCE(t_close=t_open+59 AND open_interest=10 AND '
                                        'open_interest_value=1000 AND long_short_ratio=1.2,false)) '
                                        'FROM metrics WHERE symbol=%s GROUP BY mtype ORDER BY mtype', (S,))
                            rows = cur.fetchall()
                        observer.rollback()
                        read_seconds = time.perf_counter()-read_started
                        expected = []
                        if expected_fetch:
                            expected.append((market.FORMATTEDDATATYPE_FETCHED, count, T, T+(count-1)*60, True))
                        if expected_stream:
                            expected.append((market.FORMATTEDDATATYPE_STREAMED, count, T+count*60, T+(2*count-1)*60, True))
                        self.assertEqual(rows, sorted(expected))
                        self.assertTrue(any(call['kind'] == 'stream' for call in calls))
                        self.assertTrue(any(call['kind'] == 'fetch' for call in calls))
                        if iteration:
                            samples.append(dict(shutdown_seconds=ended-start,
                                stream_save_seconds=sum(call['seconds'] for call in calls if call['kind'] == 'stream'),
                                fetch_save_seconds=sum(call['seconds'] for call in calls if call['kind'] == 'fetch'),
                                prepare_seconds=prepare_seconds, readback_seconds=read_seconds,
                                empty_tick_seconds=empty_tick_seconds,
                                tick_to_shutdown_seconds=tick_to_shutdown_seconds,
                                ordinary_periodic_save_calls=sum(call['phase'] == 'ordinary_periodic' for call in calls),
                                forced_stream_save_seconds=sum(call['seconds'] for call in calls
                                    if call['kind'] == 'stream' and call['phase'] == 'forced_periodic'),
                                forced_fetch_save_seconds=sum(call['seconds'] for call in calls
                                    if call['kind'] == 'fetch' and call['phase'] in ('forced_periodic', 'final_fetch_tail')),
                                save_calls=calls, busy_checks=busy_checks,
                                committed_rows=expected_stream+expected_fetch))
                    finally:
                        if observer is not None:
                            observer.close()
                        worker._Worker__taskPool.shutdown(wait=True)
                        if not conn.closed:
                            worker._Worker__pgCursor_write.close()
                            conn.rollback()
                        if not pool.closed:
                            pool.closeall()
                observations[scenario] = samples
        print('ATM_STAGE_SPEED_JSON '+json.dumps(dict(source=str(root), stage='final_drain',
            after_empty_periodic_tick=after_tick,
            rows_per_buffer=count, warmups_per_scenario=1, samples_per_scenario=7,
            observations=observations, external_requests=0,
            scope='Unchanged original processLoop stop-sentinel path: producer shutdown, forced saves and pool close. '
                  'Real buffers populated through original handlers; no fake busy, timer patch or sleeps. '
                  'Profiling observes save calls without substituting methods; preparation and independent DB readback '
                  'are outside shutdown timing. An ordinary shutdown periodic save may precede the final forced save; '
                  'per-call phase, rows and finalStorageDrain flag disclose this. ATM_DRAIN_AFTER_TICK=1 '
                  'runs one real empty-buffer periodic tick before inputs arrive; preparation tick is outside timing. '
                  'All seven measured samples remain included even if a normal periodic tick becomes due. '
                  'No IO-wait scenario is claimed.')))

    @unittest.skipUnless(os.environ.get('ATM_STAGE_SPEED') == 'metric_cursor',
                         'Opt-in isolated Metric cursor comparison')
    def test_metric_cursor(self):
        """Separate cursor coverage evidence from equal-work dispatch/DB timings."""
        from pathlib import Path
        from test_live_stage_speed import select_source, save_until_drained
        root = select_source()
        import hashlib
        from live.core.market_data import market
        baseline = os.environ.get('ATM_METRIC_BASELINE')
        market_path = Path(market.__file__).resolve()
        if baseline is not None:
            if baseline != 'HEAD':
                self.fail('ATM_METRIC_BASELINE only accepts HEAD')
            import subprocess
            import types
            import linecache
            import live.core.market_data as market_package
            source_bytes = subprocess.run(
                ['git', 'show', 'HEAD:src/live/core/market_data/market.py'], cwd=str(root),
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10).stdout
            original_market = market
            market = types.ModuleType(original_market.__name__)
            market.__file__ = original_market.__file__
            market.__package__ = original_market.__package__
            market.__spec__ = original_market.__spec__
            market.__loader__ = original_market.__loader__
            baseline_filename = '<metric_cursor_git_HEAD_market_' + hashlib.sha256(source_bytes).hexdigest() + '>'
            previous_cache = linecache.cache.get(baseline_filename)
            baseline_text = source_bytes.decode('utf-8')
            linecache.cache[baseline_filename] = (len(source_bytes), None,
                                                  baseline_text.splitlines(keepends=True), baseline_filename)
            def restore_market():
                sys.modules[original_market.__name__] = original_market
                market_package.market = original_market
                if previous_cache is None:
                    linecache.cache.pop(baseline_filename, None)
                else:
                    linecache.cache[baseline_filename] = previous_cache
            self.addCleanup(restore_market)
            sys.modules[market.__name__] = market
            market_package.market = market
            # Execute the complete Git blob unchanged; only the module binding is scoped to this test.
            exec(compile(source_bytes, baseline_filename, 'exec'), market.__dict__)
        else:
            source_bytes = market_path.read_bytes()
        normalized_source = source_bytes.replace(b'\r\n', b'\n').replace(b'\r', b'\n')
        market_sha256 = hashlib.sha256(normalized_source).hexdigest()
        from edge_inputs import S, IPC, kline, exchange, close_exchange, lab
        from test_live_history_writer import prepare_worker, guard
        from live.core.exchange import binance_api
        from psycopg2.pool import ThreadedConnectionPool
        self.assertTrue(Path(market.__file__).resolve().is_relative_to(root))
        self.assertTrue(Path(binance_api.__file__).resolve().is_relative_to(root))
        base = int(time.time())//86400*86400-2*86400
        ranges = [[base, base+59], [base+300, base+359]]
        old = [base-90*86400, base-89*86400-1]

        def dispatch_fixture(cursor, historical_refetch=False):
            worker = market.Worker.__new__(market.Worker)
            state = {'collecting': (True, True), 'metrics_availableRanges': None,
                     'metrics_dummyRanges': None, '_stream_metrics': {'metrics': []}}
            for kind in ('fill', 'refetch', 'import'):
                state['_fetch_metrics_'+kind] = dict(data=[], availableRanges=None, dummyRanges=None)
            worker._Worker__marketData = {S: state}
            worker._Worker__ipcA = IPC()
            worker._Worker__dmConfig = dict(print_Error=True, print_Warning=True, print_Update=False)
            worker._Worker__fetchRequests = dict(active={'metric': {-1: dict(
                symbol=S, type='FILL', automatic=True, fetchedRanges=[], fetchTargetRanges=[old.copy()])}},
                pauseRequested=False)
            if historical_refetch:
                worker._Worker__fetchRequests['active']['metric'].clear()
                worker._Worker__scheduleMarketRecovery(S, 'metric', [old.copy()], immediate=True)
                self.assertTrue(worker._Worker__dispatchMarketRecoveries())
            worker._Worker__scheduleMarketRecovery(S, 'metric', [item.copy() for item in ranges], immediate=True)
            worker._Worker__fetchRequests['recovery'][S, 'metric']['recentNextTS'] = cursor
            if historical_refetch:
                recovery = worker._Worker__fetchRequests['recovery'][S, 'metric']
                recovery['deadline'] = 0
                worker._Worker__fetchRequests['recoveryQueue'] = [(0, recovery['serial'], S, 'metric')]
                worker._Worker__ipcA.calls.clear()
            return worker

        def selected(worker):
            messages = [kwargs for name, args, kwargs in worker._Worker__ipcA.calls
                        if name == 'sendFAR' and kwargs['functionID'] == 'fetchData']
            self.assertEqual(len(messages), 1)
            return messages[0]['functionParams']['fetchTargetRanges']

        with redirect_stdout(io.StringIO()):
            feature = dispatch_fixture(ranges[1][0])
            self.assertTrue(feature._Worker__dispatchMarketRecoveries())
            feature_ranges = selected(feature)
            self.assertTrue(feature_ranges in ([ranges[1]], ranges), 'Unexpected cursor selection')
            history_feature = dispatch_fixture(base, historical_refetch=True)
            history_active = history_feature._Worker__fetchRequests['active']['metric']
            history_ids = list(history_active)
            history_marker = history_active[history_ids[0]].get('recoveryMode')
            history_dispatched = history_feature._Worker__dispatchMarketRecoveries()
            history_messages = [kwargs['functionParams'] for name, args, kwargs in history_feature._Worker__ipcA.calls
                                if name == 'sendFAR' and kwargs['functionID'] == 'fetchData']
            history_feature_state = dict(dispatched=bool(history_dispatched),
                historical_request_ids=history_ids, active_request_ids=list(history_active),
                historical_recovery_mode=history_marker,
                selected_ranges=[params['fetchTargetRanges'] for params in history_messages],
                fixture='Original automatic historical dispatch remains active; ordinary recovery deadline is due. '
                        'Deadline/heap represent the elapsed-wait input; no clock or method replacement, not timed.')
            dispatch_seconds = []
            batch_size = 256
            for iteration in range(8):
                workers = [dispatch_fixture(ranges[0][0]) for unused in range(batch_size)]
                start = time.perf_counter()
                dispatched = [worker._Worker__dispatchMarketRecoveries() for worker in workers]
                elapsed = time.perf_counter()-start
                self.assertTrue(all(dispatched))
                for worker in workers:
                    self.assertEqual(selected(worker), ranges, 'Equal-work dispatch must select both minutes')
                if iteration:
                    dispatch_seconds.append(elapsed)
        oi = [dict(timestamp=stamp*1000, sumOpenInterest='10', sumOpenInterestValue='1000')
              for stamp in (base, base+300)]
        ls = [dict(timestamp=row['timestamp'], longShortRatio='1.2') for row in oi]
        responses = [dict(source='REST', status='fetched', fetchTarget=None,
                          data=(tuple(extent), tuple(extent), oi, ls)) for extent in ranges]
        full_seconds, commit_seconds = [], []
        response_seconds, rest_seconds, worker_seconds, save_commit_seconds = [], [], [], []
        recovery_after_commit = []
        with lab() as (settings, schema):
            pool = ThreadedConnectionPool(1, 3, **settings)
            try:
                for iteration in range(8):
                    api = exchange()
                    worker = prepare_worker(IPC(), pool, [[kline()]])
                    conn = worker._Worker__pgConn_write
                    try:
                        guard(conn, os.environ['ATM_WRITER_ID'])
                        with conn.cursor() as cur:
                            cur.execute('SELECT current_schema()')
                            self.assertEqual(cur.fetchone(), (schema,))
                            cur.execute('DELETE FROM metrics WHERE symbol=%s', (S,))
                            cur.execute('DELETE FROM descriptors WHERE symbol=%s', (S,))
                            cur.execute('INSERT INTO descriptors(symbol,kline_firstopents) VALUES(%s,%s)', (S, old[0]))
                        conn.commit()
                        state = worker._Worker__marketData[S]
                        state['metric_firstOpenTS'] = old[0]
                        state['_stream_metrics']['firstOpenTS'] = old[1]+1
                        worker._Worker__fetchRequests['pending']['metric'].add(S)
                        with redirect_stdout(io.StringIO()):
                            worker._Worker__pp_sendFetchRequests()
                        requests = worker._Worker__fetchRequests
                        fill_id, = requests['active']['metric']
                        self.assertTrue(requests['active']['metric'][fill_id]['automatic'])
                        # Seed the previous cursor before timing; no request/range changes inside measurement.
                        requests['recovery'][S, 'metric']['recentNextTS'] = base
                        worker._Worker__ipcA.calls.clear()
                        api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
                        tasks = [dict(response) for response in responses]
                        observer = pool.getconn()
                        try:
                            guard(observer, os.environ['ATM_WRITER_ID'])
                            with redirect_stdout(io.StringIO()):
                                start = time.perf_counter()
                                worker._Worker__scheduleMarketRecovery(S, 'metric',
                                    [extent.copy() for extent in ranges], immediate=True)
                                self.assertTrue(worker._Worker__dispatchMarketRecoveries())
                                chosen = selected(worker)
                                self.assertEqual(chosen, ranges)
                                request_id, = set(requests['active']['metric'])-{fill_id}
                                self.assertTrue(requests['active']['metric'][request_id]['parallelFill'])
                                params, = [kwargs['functionParams'] for name, args, kwargs in worker._Worker__ipcA.calls
                                           if name == 'sendFAR' and kwargs['functionID'] == 'fetchData']
                                api._BinanceAPIManager__far_addFetchRequestQueue('DATAMANAGER', request_id, **params)
                                request = api._BinanceAPIManager__binance_fetchRequests[S][('metric', 'dm')][0]
                                # Existing recovery_paths received-response boundary, with original REST handlers.
                                request.update(_status='handleTasks', _tasks=tasks)
                                response_started = time.perf_counter()
                                api._BinanceAPIManager__processFetchRequests()
                                rest_ended = time.perf_counter()
                                messages = [kwargs for name, args, kwargs in api.ipcA.calls if name == 'sendFARR']
                                for message in messages:
                                    worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', message['requestID'], message['functionResult'])
                                    worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
                                response_ended = time.perf_counter()
                                save_until_drained(self, worker, market, 'fetch', 'metric_cursor')
                                committed = time.perf_counter()
                                with observer.cursor() as cur:
                                    cur.execute('SELECT t_open,open_interest,open_interest_value,long_short_ratio '
                                                'FROM metrics WHERE symbol=%s ORDER BY t_open', (S,))
                                    rows = cur.fetchall()
                                ended = time.perf_counter()
                            observer.rollback()
                        finally:
                            pool.putconn(observer)
                        self.assertEqual(rows, [(base, 10., 1000., 1.2), (base+300, 10., 1000., 1.2)])
                        self.assertEqual([message['requestID'] for message in messages], [request_id]*2)
                        self.assertEqual([message['functionResult']['fetchedRange'] for message in messages], ranges)
                        self.assertEqual(messages[-1]['functionResult']['status'], 'complete')
                        self.assertEqual(state['metrics_availableRanges'], ranges)
                        self.assertEqual(set(requests['active']['metric']), {fill_id})
                        self.assertEqual(requests['queuedRows'], 0)
                        self.assertEqual(requests['bufferedRows'], 0)
                        self.assertEqual(requests['validBufferLength'], 0)
                        recovery_state = requests.get('recovery', {}).get((S, 'metric'), {})
                        fresh_after = recovery_state.get('freshAfterTS')
                        committed_state = dict(
                            freshAfterTS=fresh_after if type(fresh_after) in (int, float) else None,
                            parallelCommitProof_present='parallelCommitProof' in recovery_state,
                            deadline=recovery_state.get('deadline'), attempts=recovery_state.get('attempts'))
                        for name, args, kwargs in worker._Worker__ipcA.calls:
                            if name == 'sendFAR' and kwargs['functionID'] == 'acknowledgeMarketDataFetch':
                                api._BinanceAPIManager__far_acknowledgeMarketDataFetch('DATAMANAGER', **kwargs['functionParams'])
                        self.assertFalse(api._BinanceAPIManager__fetchDispatches)
                        if iteration:
                            full_seconds.append(ended-start)
                            commit_seconds.append(committed-start)
                            response_seconds.append(response_ended-response_started)
                            rest_seconds.append(rest_ended-response_started)
                            worker_seconds.append(response_ended-rest_ended)
                            save_commit_seconds.append(committed-response_ended)
                            recovery_after_commit.append(committed_state)
                    finally:
                        close_exchange(api)
                        worker._Worker__taskPool.shutdown(wait=True)
                        worker._Worker__pgCursor_write.close()
                        conn.rollback()
                        pool.putconn(conn)
            finally:
                pool.closeall()
        print('ATM_STAGE_SPEED_JSON '+json.dumps(dict(source=str(root), stage='metric_cursor',
            market_source='git_HEAD' if baseline == 'HEAD' else 'checkout',
            market_source_sha256=market_sha256, source_hash_newlines='LF',
            functional_cursor=ranges[1][0], functional_requested_ranges=ranges,
            functional_selected_ranges=feature_ranges, earlier_residual_selected=ranges[0] in feature_ranges,
            historical_refetch_feature=history_feature_state,
            fair_cursor=base, fair_ranges=ranges, fair_rows_per_request=2,
            dispatch_batch_size=batch_size, dispatch_samples_seconds=dispatch_seconds,
            dispatch_seconds_per_call=[value/batch_size for value in dispatch_seconds],
            full_path_samples_seconds=full_seconds, through_commit_samples_seconds=commit_seconds,
            success_response_samples_seconds=response_seconds, rest_response_samples_seconds=rest_seconds,
            worker_response_samples_seconds=worker_seconds, save_commit_samples_seconds=save_commit_seconds,
            recovery_after_commit=recovery_after_commit,
            warmups=1, samples=7, external_requests=0,
            scope='Coverage difference reported separately; timings always process identical two-minute ranges. '
                  'Dispatch fixtures/registration excluded from batch timings. Full path includes recovery registration, '
                  'dispatch, received synthetic REST formatting, IPC boundary, worker, commit and independent guarded lab read. '
                  'Success-response timing starts at API processing and ends at worker buffering; save/commit starts there '
                  'and ends when the existing drain helper returns. HEAD baseline, when explicitly selected, executes '
                  'the unchanged in-memory Git market.py blob and restores the module binding after this test. '
                  'Historical automatic FILL remains active as input; no network or trading.')))

    @unittest.skipUnless(os.environ.get('ATM_STAGE_SPEED') in ('metric_interleave', 'metric_refetch_interleave'),
                         'Opt-in isolated Metric interleave validation')
    def test_metric_interleave(self):
        """Recent recovery crosses an automatic same-symbol historical FILL head."""
        from pathlib import Path
        from test_live_stage_speed import select_source, save_until_drained
        root = select_source()
        from edge_inputs import S, IPC, kline, exchange, close_exchange, lab
        from test_live_history_writer import prepare_worker, guard
        from live.core.market_data import market
        from live.core.exchange import binance_api
        from psycopg2.pool import ThreadedConnectionPool
        self.assertTrue(Path(market.__file__).resolve().is_relative_to(root))
        self.assertTrue(Path(binance_api.__file__).resolve().is_relative_to(root))
        historical_refetch = os.environ['ATM_STAGE_SPEED'] == 'metric_refetch_interleave'
        today = int(time.time()) // 86400 * 86400
        recent = [today-2*86400, today-86400-1]
        historical = [today-93*86400, today-90*86400-1]
        if historical_refetch:
            historical = [historical[0], historical[0]+86400-1]
        self.assertLess(historical[1], recent[0])
        self.assertGreaterEqual(recent[0], int(time.time())-28*86400)
        self.assertLess(recent[1], time.time())

        def received(extent):
            oi = [dict(timestamp=stamp*1000, sumOpenInterest='10', sumOpenInterestValue='1000')
                  for stamp in range(extent[0], extent[1]+1, 300)]
            ls = [dict(timestamp=row['timestamp'], longShortRatio='1.2') for row in oi]
            return dict(source='REST', status='fetched', fetchTarget=None,
                        data=(tuple(extent), tuple(extent), oi, ls))

        with lab() as (settings, schema):
            pool = ThreadedConnectionPool(1, 3, **settings)
            api = worker = None
            try:
                api = exchange()
                worker = prepare_worker(IPC(), pool, [[kline()]])
                conn = worker._Worker__pgConn_write
                guard(conn, os.environ['ATM_WRITER_ID'])
                with conn.cursor() as cur:
                    cur.execute('SELECT current_schema()')
                    self.assertEqual(cur.fetchone(), (schema,))
                    cur.execute('INSERT INTO descriptors(symbol,kline_firstopents) VALUES(%s,%s)',
                                (S, historical[0]))
                conn.commit()
                md = worker._Worker__marketData[S]
                requests = worker._Worker__fetchRequests
                if historical_refetch:
                    worker._Worker__scheduleMarketRecovery(S, 'metric', [historical.copy()], immediate=True)
                    self.assertTrue(worker._Worker__dispatchMarketRecoveries())
                else:
                    md['metric_firstOpenTS'] = historical[0]
                    md['_stream_metrics']['firstOpenTS'] = historical[1]+1
                    requests['pending']['metric'].add(S)
                    worker._Worker__pp_sendFetchRequests()
                fill_id, = requests['active']['metric']
                fill = requests['active']['metric'][fill_id]
                self.assertEqual(fill['type'], 'REFETCH' if historical_refetch else 'FILL')
                if historical_refetch:
                    self.assertIn('recoverySerial', fill)
                    self.assertEqual(fill['recoveryMode'], 'historical')
                    self.assertEqual(fill['fetchTargetRanges'], [historical])
                else:
                    self.assertTrue(fill['automatic'])
                    self.assertEqual(fill['fetchTargetRanges'], [tuple(historical)])
                fetches = [kwargs for name, args, kwargs in worker._Worker__ipcA.calls
                           if name == 'sendFAR' and kwargs['functionID'] == 'fetchData']
                self.assertEqual(len(fetches), 1)
                api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
                api._BinanceAPIManager__far_addFetchRequestQueue(
                    'DATAMANAGER', fill_id, **fetches[0]['functionParams'])
                queue = api._BinanceAPIManager__binance_fetchRequests[S][('metric', 'dm')]
                head = queue[0]
                self.assertEqual(head['requestID'], fill_id)
                # Received responses only: every task is past the network stage.
                fill_tasks = [received([begin, begin+86400-1])
                              for begin in range(historical[0], historical[1]+1, 86400)]
                head.update(_status='handleTasks', _tasks=fill_tasks)
                worker._Worker__scheduleMarketRecovery(S, 'metric', [recent.copy()], immediate=True)
                if historical_refetch:
                    # Fixture represents a long-active historical request after its normal retry deadline.
                    waiting = requests['recovery'][S, 'metric']
                    waiting['deadline'] = 0
                    requests['recoveryQueue'] = [(0, waiting['serial'], S, 'metric')]
                self.assertTrue(worker._Worker__dispatchMarketRecoveries())
                recovery_id, = set(requests['active']['metric'])-{fill_id}
                recovery = requests['active']['metric'][recovery_id]
                self.assertNotEqual(fill_id, recovery_id)
                self.assertEqual(recovery['type'], 'REFETCH')
                if historical_refetch:
                    self.assertTrue(recovery['parallelHistory'])
                    self.assertFalse(recovery['parallelFill'])
                    self.assertEqual(recovery['recoveryMode'], 'recent')
                else:
                    self.assertTrue(recovery['parallelFill'])
                self.assertEqual(recovery['fetchTargetRanges'], [recent])
                fetches = [kwargs for name, args, kwargs in worker._Worker__ipcA.calls
                           if name == 'sendFAR' and kwargs['functionID'] == 'fetchData']
                self.assertEqual(len(fetches), 2)
                self.assertTrue(fetches[-1]['functionParams']['recentRecovery'])
                api._BinanceAPIManager__far_addFetchRequestQueue(
                    'DATAMANAGER', recovery_id, **fetches[-1]['functionParams'])
                self.assertEqual([request['requestID'] for request in queue], [fill_id, recovery_id])
                queue[-1].update(_status='handleTasks', _tasks=[received(recent)])
                dispatched = []

                def deliver():
                    messages = [kwargs for name, args, kwargs in api.ipcA.calls if name == 'sendFARR']
                    api.ipcA.calls.clear()
                    boundary_start = len(worker._Worker__ipcA.calls)
                    for message in messages:
                        request_id, result = message['requestID'], message['functionResult']
                        dispatched.append(request_id)
                        self.assertEqual(result['target'], 'metric')
                        self.assertEqual(len(result['data']), 1440)
                        self.assertTrue(all(tuple(row[2:5]) == (10., 1000., 1.2) for row in result['data']))
                        worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', request_id, result)
                        worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
                    for name, args, kwargs in worker._Worker__ipcA.calls[boundary_start:]:
                        if name == 'sendFAR' and kwargs['functionID'] == 'acknowledgeMarketDataFetch':
                            api._BinanceAPIManager__far_acknowledgeMarketDataFetch(
                                'DATAMANAGER', **kwargs['functionParams'])
                    save_until_drained(self, worker, market, 'fetch', 'metric_interleave')
                    return messages

                def readback(extent):
                    observer = pool.getconn()
                    try:
                        guard(observer, os.environ['ATM_WRITER_ID'])
                        with observer.cursor() as cur:
                            cur.execute('SELECT count(*),min(t_open),max(t_open),min(open_interest),'
                                        'max(open_interest_value),min(long_short_ratio) FROM metrics '
                                        'WHERE symbol=%s AND t_open BETWEEN %s AND %s', (S, *extent))
                            values = cur.fetchone()
                        observer.rollback()
                        return values
                    finally:
                        pool.putconn(observer)

                begin = time.perf_counter()
                api._BinanceAPIManager__processFetchRequests()
                self.assertIs(queue[0], head)
                self.assertEqual([task['status'] for task in fill_tasks], ['fetched']*len(fill_tasks))
                if historical_refetch:
                    self.assertIs(requests['active']['metric'][fill_id], fill)
                    self.assertIs(head['_tasks'], fill_tasks)
                    self.assertEqual(head['requestID'], fill_id)
                    self.assertEqual(head['fetchTargetRanges'], [historical])
                    self.assertEqual(fill['fetchTargetRanges'], [historical])
                    self.assertEqual(fill['recoveryMode'], 'historical')
                recent_messages = deliver()
                self.assertEqual([item['requestID'] for item in recent_messages], [recovery_id])
                self.assertEqual(recent_messages[0]['functionResult']['fetchedRange'], recent)
                self.assertEqual(readback(recent), (1440, recent[0], recent[1]-59, 10., 1000., 1.2))
                self.assertEqual(readback(historical)[0], 0)
                self.assertIn(fill_id, requests['active']['metric'])
                self.assertNotIn(recovery_id, requests['active']['metric'])
                api._BinanceAPIManager__processFetchRequests()
                fill_messages = deliver()
                self.assertEqual([item['requestID'] for item in fill_messages], [fill_id]*len(fill_tasks))
                self.assertEqual([item['functionResult']['fetchedRange'] for item in fill_messages],
                                 [[begin, begin+86400-1] for begin in range(historical[0], historical[1]+1, 86400)])
                self.assertEqual(fill_messages[-1]['functionResult']['status'], 'complete')
                historical_count = (historical[1]-historical[0]+1)//60
                self.assertEqual(readback(historical),
                                 (historical_count, historical[0], historical[1]-59, 10., 1000., 1.2))
                if historical_refetch:
                    observer = pool.getconn()
                    try:
                        guard(observer, os.environ['ATM_WRITER_ID'])
                        with observer.cursor() as cur:
                            cur.execute('SELECT t_open,open_interest,open_interest_value,long_short_ratio '
                                        'FROM metrics WHERE symbol=%s ORDER BY t_open', (S,))
                            saved = cur.fetchall()
                            cur.execute('SELECT count(*),count(DISTINCT t_open) FROM metrics WHERE symbol=%s', (S,))
                            key_counts = cur.fetchone()
                        observer.rollback()
                    finally:
                        pool.putconn(observer)
                    wanted = [(stamp, 10., 1000., 1.2) for extent in (historical, recent)
                              for stamp in range(extent[0], extent[1]+1, 60)]
                    self.assertEqual(saved, wanted)
                    self.assertEqual(key_counts, (len(wanted), len(wanted)))
                self.assertEqual(md['metrics_availableRanges'], [historical, recent])
                self.assertFalse(md['metrics_dummyRanges'])
                self.assertFalse(requests['active']['metric'])
                self.assertFalse(worker._Worker__taskQueue_fetch.qsize())
                self.assertEqual(requests['queuedRows'], 0)
                self.assertEqual(requests['bufferedRows'], 0)
                self.assertEqual(requests['validBufferLength'], 0)
                self.assertTrue(all(not md[f'_fetch_metrics_{kind}']['data']
                                    for kind in ('fill', 'refetch', 'import')))
                self.assertNotIn(S, api._BinanceAPIManager__binance_fetchRequests)
                self.assertEqual(getattr(api, '_BinanceAPIManager__recentRecoveryPending', 0), 0)
                self.assertFalse(api._BinanceAPIManager__fetchDispatches)
                self.assertEqual(api._BinanceAPIManager__fetchDispatchRows, 0)
                print('ATM_STAGE_SPEED_JSON '+json.dumps(dict(source=str(root), stage=os.environ['ATM_STAGE_SPEED'],
                      schema=schema, request_order=dispatched, fill_request_id=fill_id,
                      recovery_request_id=recovery_id, historical_range=historical, recent_range=recent,
                      historical_request_type=fill['type'],
                      committed_rows=historical_count+1440, elapsed_seconds=time.perf_counter()-begin,
                      scope='received synthetic REST responses; original dispatch, IPC boundary, worker and isolated DB readback; no network')))
            finally:
                if api is not None:
                    close_exchange(api)
                if worker is not None:
                    worker._Worker__taskPool.shutdown(wait=True)
                    worker._Worker__pgCursor_write.close()
                    worker._Worker__pgConn_write.rollback()
                    pool.putconn(worker._Worker__pgConn_write)
                pool.closeall()

    @unittest.skipUnless(os.environ.get('ATM_STAGE_SPEED') == 'chunk_paths', 'Opt-in isolated chunk comparison')
    def test_chunk_paths(self):
        """Same old compressed chunk, same streamed overlap, independent DB readback."""
        from test_live_stage_speed import select_source, summary
        root = select_source()
        from live.core.market_data.market import Worker
        import edge_worker_storage
        observed = {}

        def measure(name, label, prepare, **kwargs):
            if name != 'Worker.__pp_saveStreamedData' or not label.startswith('격리 schema'):
                return
            primary, full = [], []
            for sample in range(10):
                call, verify, cleanup = prepare()
                try:
                    self.assertIs(call.__func__, Worker._Worker__pp_saveStreamedData)
                    start = time.perf_counter()
                    result = call()
                    commit = time.perf_counter()
                    status = verify(result)
                    end = time.perf_counter()
                    if sample:
                        primary.append(commit-start)
                        full.append(end-start)
                finally:
                    cleanup()
            observed[label] = dict(save_commit=summary(primary, 1), full_path=summary(full, 1), checks=status)

        edge_worker_storage.run(measure)
        self.assertEqual(len(observed), 2)
        print('ATM_STAGE_SPEED_JSON '+json.dumps(dict(source=str(root), stage='chunk_paths',
              observations=observed, scope='stream save through commit and independent verification of rows and chunk state')))

    @unittest.skipUnless(os.environ.get('ATM_STAGE_SPEED') in ('metric_paths', 'recovery_paths'), 'Opt-in isolated Metric comparison')
    def test_metric_paths(self):
        """Time real rate-window checks, REST formatting, archive filtering and DB visibility."""
        from test_live_stage_speed import select_source, summary, save_until_drained
        root = select_source()
        from edge_inputs import S, T, IPC, kline, exchange, close_exchange, lab
        from edge_exchange import _vision_bytes, _results
        from live.core.market_data import market
        from test_live_history_writer import prepare_worker, guard
        from psycopg2.pool import ThreadedConnectionPool
        recovery = os.environ['ATM_STAGE_SPEED'] == 'recovery_paths'
        payload = _vision_bytes('metric', 1440, 'bulk')
        oi = [dict(timestamp=(T+i*300)*1000, sumOpenInterest='10', sumOpenInterestValue='1000') for i in range(288)]
        ls = [dict(timestamp=item['timestamp'], longShortRatio='1.2') for item in oi]
        stats = {}
        with lab() as (settings, schema):
            pool = ThreadedConnectionPool(1, 3, **settings)
            try:
                for route in (('rest',) if recovery else ('rest', 'vision')):
                    size = 1440 if route == 'rest' else 720
                    extent = [T, T+size*60-1]
                    full, fast, limiter, lines = [], [], [], []
                    for sample in range(12):
                        api = exchange()
                        worker = prepare_worker(IPC(), pool, [[kline()]])
                        conn = worker._Worker__pgConn_write
                        try:
                            guard(conn, os.environ['ATM_WRITER_ID'])
                            with conn.cursor() as cur:
                                cur.execute('SELECT current_schema()')
                                self.assertEqual(cur.fetchone(), (schema,))
                                cur.execute('DELETE FROM metrics WHERE symbol=%s', (S,))
                                cur.execute('DELETE FROM descriptors WHERE symbol=%s', (S,))
                                cur.execute('INSERT INTO descriptors(symbol,kline_firstopents) VALUES(%s,%s)', (S,T))
                            conn.commit()
                            api.config_BinanceAPI.update(print_Warning=True, print_Error=True)
                            api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
                            if route == 'rest':
                                api._BinanceAPIManager__binance_MarketExchangeInfo_RateLimits = {
                                    'REQUEST_WEIGHT': [dict(interval_sec=60, limit=2400, tracker_usedLimit=0,
                                                            tracker_intervalN=int(time.time()/60))]}
                                update = api._BinanceAPIManager__updateAPIRateLimiter
                                begin = time.perf_counter()
                                for _ in range(20000):
                                    update()
                                elapsed = time.perf_counter()-begin
                                if sample:
                                    limiter.append(elapsed)
                                task = dict(status='fetched', fetchTarget=None, data=(tuple(extent), tuple(extent), oi, ls))
                                handle = api._BinanceAPIManager__handleFetchTask_REST_metric
                            else:
                                task = dict(status='fetched', fetchTarget=('synthetic.zip', [tuple(extent)]),
                                            data=payload, dummyFill=False)
                                handle = api._BinanceAPIManager__handleFetchTask_VISION_metric
                            if not recovery:
                                worker._Worker__fetchRequests['active']['metric'][77] = dict(
                                    symbol=S, type='FILL', fetchedRanges=[], fetchTargetRanges=[extent.copy()])
                            with redirect_stdout(io.StringIO()) as log:
                                begin = time.perf_counter()
                                if recovery:
                                    worker._Worker__scheduleMarketRecovery(S, 'metric', [extent.copy()], immediate=True)
                                    self.assertTrue(worker._Worker__dispatchMarketRecoveries())
                                    request_id, = worker._Worker__fetchRequests['active']['metric']
                                    params, = [item['functionParams'] for name, args, item in worker._Worker__ipcA.calls
                                               if name == 'sendFAR' and item['functionID'] == 'fetchData']
                                    self.assertEqual(params['fetchTargetRanges'], [extent])
                                    api._BinanceAPIManager__far_addFetchRequestQueue('DATAMANAGER', request_id, **params)
                                    # Seed an already received response. No exchange connections or substituted handlers.
                                    request = api._BinanceAPIManager__binance_fetchRequests[S][('metric', 'dm')][0]
                                    request.update(_status='handleTasks', _tasks=[dict(task, source='REST')])
                                    api._BinanceAPIManager__processFetchRequests()
                                else:
                                    request_id = 77
                                    handle(S, 'dm', task, True, request_id)
                                processed = time.perf_counter()
                                result, = _results(api)
                                worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', request_id, result)
                                worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
                                save_until_drained(self, worker, market, 'fetch', route)
                                observer = pool.getconn()
                                try:
                                    with observer.cursor() as cur:
                                        cur.execute('SELECT count(*),min(open_interest),max(open_interest_value),'
                                                    'min(long_short_ratio) FROM metrics WHERE symbol=%s', (S,))
                                        counts = cur.fetchone()
                                    end = time.perf_counter()
                                    observer.rollback()
                                finally:
                                    pool.putconn(observer)
                            self.assertEqual(counts, (size, 10., 1000., 1.2))
                            self.assertEqual(result['fetchedRange'], extent)
                            self.assertEqual(len(result['data']), size)
                            self.assertEqual(worker._Worker__marketData[S]['metrics_availableRanges'], [extent])
                            if sample:
                                full.append(end-begin)
                                fast.append(processed-begin)
                                lines.append(len(log.getvalue().splitlines()))
                        finally:
                            close_exchange(api)
                            worker._Worker__taskPool.shutdown(wait=True)
                            worker._Worker__pgCursor_write.close()
                            conn.rollback()
                            pool.putconn(conn)
                    stats[route] = dict(handler=summary(fast, size), full_path=summary(full, size), lines=lines)
                    if limiter:
                        stats['rate_checks'] = summary(limiter, 20000)
            finally:
                pool.closeall()
        print('ATM_STAGE_SPEED_JSON '+json.dumps(dict(source=str(root), stage=os.environ['ATM_STAGE_SPEED'],
              observations=stats, scope='synthetic REST responses and Vision zip to isolated DB, no network')))

    def test_synthetic_edges(self):
        if os.environ.get('ATM_DIAG_FUNCTION_SPEED') != '1':
            self.skipTest('Requires explicit ATM_DIAG_FUNCTION_SPEED=1')
        if not __debug__:
            self.fail('Run with assertions enabled')
        from live.core.market_data.market import Worker
        from live.core.exchange.binance_api import BinanceAPIManager

        selection = os.environ.get('ATM_EDGE_GROUP')
        self.assertIn(selection, (None, *TARGETS))
        caseFilter = os.environ.get('ATM_EDGE_CASE')
        if caseFilter:
            self.assertIn(selection, TARGETS, 'Select an edge group for a single-case diagnostic')
        classes = {cls.__name__: cls for cls in (Worker, BinanceAPIManager)}
        counts, cases = Counter(), set()
        functions = {}
        for group, spec in TARGETS.items():
            if selection and group != selection:
                continue
            for owner, names in spec.items():
                for name in names:
                    attr = '_'+owner+name if name.startswith('__') and not name.endswith('__') else name
                    key = owner+'.'+name
                    self.assertNotIn(key, functions)
                    functions[key] = getattr(classes[owner], attr)
        if not selection:
            self.assertEqual(len(functions), 35)

        def bench(name, label, prepare, repeats=11, raises=None):
            self.assertIn(name, functions)
            if caseFilter and label != caseFilter:
                return
            self.assertNotIn((name, label), cases)
            self.assertTrue(3 <= repeats <= 1001)
            original = functions[name]
            measured, outputs = [], set()
            called = False

            def trace(frame, event, arg):
                nonlocal called
                if event == 'call' and frame.f_code is original.__code__:
                    called = True

            try:
                for i in range(repeats+1):
                    with redirect_stdout(io.StringIO()):
                        call, check, cleanup = prepare()
                        try:
                            old = sys.getprofile()
                            if i == 0:
                                sys.setprofile(trace)
                            try:
                                start = time.perf_counter_ns()
                                try:
                                    value = call()
                                except Exception as error:
                                    elapsed = time.perf_counter_ns()-start
                                    if raises is None or not isinstance(error, raises):
                                        raise
                                    value = error
                                else:
                                    elapsed = time.perf_counter_ns()-start
                                    if raises is not None:
                                        self.fail('Expected a raised exception')
                            finally:
                                if i == 0:
                                    sys.setprofile(old)
                            self.assertTrue(called, 'Original function was not called during warmup')
                            result = check(value)
                            self.assertIsInstance(result, str)
                            self.assertTrue(result.strip())
                            if i:
                                measured.append(elapsed)
                                outputs.add(result)
                        finally:
                            if cleanup is not None:
                                cleanup()
            except Exception as error:
                print('EDGE_FAILED', name, label, type(error).__name__, flush=True)
                raise
            cases.add((name, label))
            counts[name] += 1
            print('EDGE_RESULT '+json.dumps(dict(
                name=name, line=original.__code__.co_firstlineno,
                signature=str(inspect.signature(original)), case=label, output=sorted(outputs),
                samples_ns=measured, median_ns=statistics.median(measured)),
                ensure_ascii=False, separators=(',', ':')), flush=True)

        for group in TARGETS:
            if not selection or group == selection:
                module = 'edge_worker_storage' if group == 'storage' else 'edge_'+group
                importlib.import_module(module).run(bench)
        if caseFilter:
            self.assertEqual(len(cases), 1, 'Expected one matching case in the selected group')
        else:
            self.assertEqual(set(counts), set(functions))
            self.assertTrue(min(counts.values()) >= 2, str(counts))
        print(f'EDGE_COMPLETE functions={len(counts)} cases={len(cases)}', flush=True)
