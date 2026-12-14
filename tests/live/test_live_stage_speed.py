"""Opt-in real-path timings; run only this module in a fresh interpreter.

ATM_STAGE_SPEED=stream|storage|contention|restart ATM_STAGE_SOURCE=<absolute checkout>
Requires existing ATM_WRITER_PORT/PASSWORD/ID isolated lab credentials.
One schema per invocation is retained for the ephemeral lab owner's cleanup.
No exchange requests, production DB access, algorithm replacement or clock patch.
"""
import json
import os
from pathlib import Path
import statistics
import sys
import time
import unittest


def select_source():
    raw = os.environ.get('ATM_STAGE_SOURCE', '')
    root = Path(raw)
    if not raw or not root.is_absolute() or not (root / 'src/live/core/market_data/market.py').is_file():
        raise ValueError('ATM_STAGE_SOURCE must be an absolute ATM checkout')
    if any(name == 'live' or name.startswith('live.') for name in sys.modules):
        raise ValueError('Run test_live_stage_speed alone in a fresh interpreter')
    root = root.resolve()
    sys.path[:0] = [str(root / 'src'), str(root / 'src/common'), str(root / 'sys'), str(root)]
    return root


def summary(samples, rows):
    median = statistics.median(samples)
    return dict(raw_seconds=samples, median_seconds=median,
                rows_per_sample=rows, median_rows_per_second=rows / median)


class LiveStageSpeedTests(unittest.TestCase):
    def test_real_stage_speed(self):
        stage = os.environ.get('ATM_STAGE_SPEED')
        if stage not in ('stream', 'storage', 'contention', 'restart'):
            self.skipTest('Set ATM_STAGE_SPEED=stream, storage, contention or restart explicitly')
        root = select_source()
        from edge_inputs import exchange, close_exchange, lab, IPC, T, S, kline
        from test_live_history_writer import prepare_worker, guard
        from live.core.exchange import binance_api
        from live.core.market_data import market
        from psycopg2.pool import ThreadedConnectionPool
        self.assertTrue(Path(market.__file__).resolve().is_relative_to(root))
        self.assertTrue(Path(binance_api.__file__).resolve().is_relative_to(root))
        if stage == 'contention':
            run_contention(self, root)
            return
        if stage == 'restart':
            run_restart(self, root)
            return
        observations = {}
        if stage == 'stream':
            samples = []
            for repeat in range(8):
                api = exchange()
                try:
                    handler = api._BinanceAPIManager__processInternalStreamMessages_Metric
                    state = api._BinanceAPIManager__binance_TWM_StreamingData[S]['metrics']
                    messages = [dict(s=S, E=T+i*60, a=T+i*60+59, o=10., v=1000., r=1.2, x=True)
                                for i in range(10000)]
                    start = time.perf_counter()
                    for message in messages:
                        result = handler(message)
                        if result != (S, 'metric', True):
                            self.fail('Normal continuous metric handler rejected fixture')
                    elapsed = time.perf_counter()-start
                    self.assertEqual(len(state['metrics']), len(messages))
                    self.assertEqual(tuple(state['metrics'][T][2:5]), (10., 1000., 1.2))
                    if repeat:
                        samples.append(elapsed)
                finally:
                    close_exchange(api)
            observations['normal_metric_hot_batch'] = summary(samples, 10000)

        with lab() as (settings, schema):
            pool = ThreadedConnectionPool(1, 2, **settings)
            try:
                scenarios = ('stream_batch',) if stage == 'stream' else ('partial_empty', 'partial_overlap', 'full_history')
                for scenario in scenarios:
                    samples, saves, save_status = [], [], []
                    count = 1440 if stage == 'stream' else 4320
                    for repeat in range(6):
                        assistant = IPC()
                        worker = prepare_worker(assistant, pool, [[kline()]])
                        conn = worker._Worker__pgConn_write
                        try:
                            guard(conn, os.environ['ATM_WRITER_ID'])
                            with conn.cursor() as cur:
                                cur.execute('SELECT current_schema()')
                                self.assertEqual(cur.fetchone(), (schema,))
                                cur.execute('DELETE FROM metrics WHERE symbol=%s', (S,))
                                cur.execute('DELETE FROM descriptors WHERE symbol=%s', (S,))
                                cur.execute('INSERT INTO descriptors(symbol,kline_firstopents) VALUES(%s,%s)', (S, T))
                            conn.commit()
                            md = worker._Worker__marketData[S]
                            extent = [T, T+count*60-1]
                            seed_status = None
                            source = market.FORMATTEDDATATYPE_FETCHED
                            if scenario == 'partial_overlap':
                                seed = [(T+i*60, T+i*60+59, 10., None, None, True,
                                         market.FORMATTEDDATATYPE_INCOMPLETE) for i in range(count)]
                                buffer = md['_fetch_metrics_fill']
                                buffer.update(data=seed, availableRanges=[extent.copy()], dummyRanges=[extent.copy()])
                                worker._Worker__fetchRequests['validBufferLength'] = count
                                worker._Worker__fetchRequests['bufferedRows'] = count
                                seed_status = save_until_drained(self, worker, market, 'fetch', scenario+'_seed')
                                seed_observer = pool.getconn()
                                try:
                                    with seed_observer.cursor() as cur:
                                        cur.execute('SELECT count(*),count(open_interest),count(open_interest_value),'
                                                    'count(long_short_ratio),min(open_interest),max(open_interest) '
                                                    'FROM metrics WHERE symbol=%s', (S,))
                                        self.assertEqual(cur.fetchone(), (count, count, 0, 0, 10., 10.))
                                    seed_observer.rollback()
                                finally:
                                    pool.putconn(seed_observer)
                                # Actual refetch recovers complementary values while preserving existing OI.
                                values = (None, 1000., 1.2)
                            else:
                                values = (10., None, 1.2) if scenario == 'partial_empty' else (10., 1000., 1.2)
                            if scenario.startswith('partial'):
                                source = market.FORMATTEDDATATYPE_INCOMPLETE
                            data = [(T+i*60, T+i*60+59, *values, True, source) for i in range(count)]
                            api = exchange() if scenario == 'stream_batch' else None
                            try:
                                started = time.perf_counter()
                                if api is not None:
                                    handler = api._BinanceAPIManager__processInternalStreamMessages_Metric
                                    stream_state = api._BinanceAPIManager__binance_TWM_StreamingData[S]['metrics']
                                    for row in data:
                                        self.assertEqual(handler(dict(s=S, E=row[0], a=row[1], o=row[2], v=row[3], r=row[4], x=True)), (S, 'metric', True))
                                        worker._Worker__far_onMetricStreamReceival('BINANCEAPI', S, stream_state['metrics'][row[0]])
                                        worker._Worker__th_onDataStreamReceival(worker._Worker__taskQueue_stream.get_nowait())
                                    saving = time.perf_counter()
                                    result_status = save_until_drained(self, worker, market, 'stream', scenario)
                                else:
                                    worker._Worker__fetchRequests['active']['metric'][77] = dict(symbol=S,
                                        type='REFETCH' if scenario == 'partial_overlap' else 'FILL',
                                        fetchedRanges=[], fetchTargetRanges=[extent.copy()])
                                    worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', 77,
                                        dict(target='metric', fetchedRange=extent.copy(), status='complete', data=data))
                                    worker._Worker__th_saveDataFetchResult(worker._Worker__taskQueue_fetch.get_nowait())
                                    saving = time.perf_counter()
                                    result_status = save_until_drained(self, worker, market, 'fetch', scenario)
                                ended = time.perf_counter()
                                save_status.append(dict(warmup=repeat == 0, save=result_status, seed=seed_status))
                            finally:
                                if api is not None:
                                    close_exchange(api)
                            # The production save commits internally. A separate connection verifies visibility.
                            observer = pool.getconn()
                            try:
                                with observer.cursor() as cur:
                                    cur.execute('SELECT count(*),count(open_interest),count(open_interest_value),'
                                                'count(long_short_ratio),min(open_interest),max(open_interest),'
                                                'min(open_interest_value),max(long_short_ratio) FROM metrics WHERE symbol=%s', (S,))
                                    actual = cur.fetchone()
                                observer.rollback()
                            finally:
                                pool.putconn(observer)
                            expected = (count, count, 0, count, 10., 10., None, 1.2) if scenario == 'partial_empty' else (count, count, count, count, 10., 10., 1000., 1.2)
                            self.assertEqual(actual, expected)
                            self.assertEqual(md['metrics_availableRanges'], [extent])
                            expected_dummy = [extent] if scenario == 'partial_empty' else None
                            self.assertEqual(md['metrics_dummyRanges'], expected_dummy)
                            if repeat:
                                samples.append(ended-started)
                                saves.append(ended-saving)
                        finally:
                            worker._Worker__taskPool.shutdown(wait=True)
                            worker._Worker__pgCursor_write.close()
                            conn.rollback()
                            pool.putconn(conn)
                    observations[scenario] = dict(full_path=summary(samples, count), save_commit=summary(saves, count),
                                                  save_status=save_status, checks='visible rows, all field counts/extrema, available and dummy ranges')
            finally:
                pool.closeall()
        print('ATM_STAGE_SPEED_JSON '+json.dumps(dict(stage=stage, source=str(root), warmup_samples=1,
              observations=observations, scope='synchronous real callbacks/queue ingest/save/commit; deferred saves retry at real periodic interval/stream gate with waits included; no IPC transport; one retained ephemeral lab schema'), sort_keys=True), flush=True)


def run_restart(test, root):
    """Same persisted anchor, two-minute gap and 1440 live rows for both sources.

    The original Worker thread consumes the actual stream queue and commits with
    its natural periodic gates. Read-only profiling times the first handler and
    all 1440 handler calls; independent SELECTs establish persistence before stop.
    A recording IPC boundary retains recovery dispatches without an exchange peer.
    The baseline may lack A-02; common saved data must still match exactly.
    """
    import threading
    import psycopg2
    from psycopg2.pool import ThreadedConnectionPool
    from edge_inputs import lab, IPC, T, S, kline
    from test_live_history_writer import prepare_worker, guard
    from live.core.market_data import market

    count, gap_minutes = 1440, 2
    anchor = (T-60, T-1, 2., 3., 4, 5, 6., 7., True, market.FORMATTEDDATATYPE_STREAMED)
    live_begin = T+gap_minutes*60
    live = [(live_begin+i*60, live_begin+i*60+59, 2., 3., 4, 5, 6., 7.,
             True, market.FORMATTEDDATATYPE_STREAMED) for i in range(count)]
    live_extent = [live_begin, live[-1][1]]
    expected_available = [[anchor[0], anchor[1]], live_extent]
    gap = [T, live_begin-1]
    has_hook = hasattr(market.Worker, '_Worker__scheduleAggTradeRestartRecovery')
    samples = []
    with lab() as (settings, schema):
        for repeat in range(8):
            pool = ThreadedConnectionPool(1, 2, **settings)
            assistant = IPC()
            worker = prepare_worker(assistant, pool, [[kline()]])
            conn = worker._Worker__pgConn_write
            observer = None
            started_thread = False
            old_profile = threading.getprofile()
            starts, handled, saves = {}, [], []

            def profile(frame, event, arg):
                if event not in ('call', 'return'):
                    return
                name = frame.f_code.co_name
                if name not in ('__th_onDataStreamReceival', '__pp_saveStreamedData'):
                    return
                if frame.f_locals.get('self') is not worker:
                    return
                if event == 'call':
                    starts[id(frame)] = time.perf_counter()
                    return
                beginning = starts.pop(id(frame), None)
                if beginning is None:
                    return
                ended = time.perf_counter()
                if name == '__pp_saveStreamedData':
                    saves.append(ended-beginning)
                else:
                    params = frame.f_locals.get('tParams', {})
                    row = params.get('streamedData')
                    if row is not None and params.get('streamType') == 'aggTrade':
                        handled.append((row[0], beginning, ended))

            try:
                guard(conn, os.environ['ATM_WRITER_ID'])
                with conn.cursor() as cur:
                    cur.execute('SELECT current_schema()')
                    test.assertEqual(cur.fetchone(), (schema,))
                    cur.execute('DELETE FROM aggtrades WHERE symbol=%s', (S,))
                    cur.execute('DELETE FROM descriptors WHERE symbol=%s', (S,))
                    cur.execute('INSERT INTO descriptors(symbol,aggtrades_availableranges) VALUES(%s,%s::jsonb)',
                                (S, json.dumps([[anchor[0], anchor[1]]])))
                    cur.execute('INSERT INTO aggtrades(time,symbol,t_open,t_close,quantity_buy,quantity_sell,'
                                'ntrades_buy,ntrades_sell,notional_buy,notional_sell,attype) '
                                'VALUES(to_timestamp(%s),%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)',
                                (anchor[0], S, *anchor[:8], anchor[-1]))
                conn.commit()
                state = worker._Worker__marketData[S]
                state['aggTrades_availableRanges'] = [[anchor[0], anchor[1]]]
                # No get-first-open response or historical backlog is injected.
                # This isolates recovery of the persisted restart tail itself.
                test.assertIsNone(state['aggTrade_firstOpenTS'])
                observer = psycopg2.connect(**settings)
                guard(observer, os.environ['ATM_WRITER_ID'])
                observer.set_session(readonly=True, autocommit=True)
                assistant.calls.clear()
                queued = time.perf_counter()
                for row in live:
                    worker._Worker__far_onAggTradeStreamReceival('BINANCEAPI', S, row)
                test.assertEqual(worker._Worker__taskQueue_stream.qsize(), count)
                threading.setprofile(profile)
                worker._Worker__wThread.start()
                started_thread = True
                threading.setprofile(old_profile)
                deadline = time.monotonic()+30
                polls = 0
                while time.monotonic() < deadline:
                    test.assertTrue(worker._Worker__wThread.is_alive(), 'Original restart Worker exited')
                    with observer.cursor() as cur:
                        cur.execute('SELECT count(*) FROM aggtrades WHERE symbol=%s', (S,))
                        visible = cur.fetchone()[0]
                    polls += 1
                    if (visible == count+1 and len(handled) == count
                            and not state['_stream_aggTrades']['ranges']
                            and state['aggTrades_availableRanges'] == expected_available):
                        persisted = time.perf_counter()
                        break
                    time.sleep(.05)
                else:
                    test.fail('Restart rows not independently visible before deadline; shutdown flush excluded')
                test.assertEqual([row[0] for row in handled], [row[0] for row in live])
                test.assertTrue(worker._Worker__taskQueue_stream.empty())
                test.assertFalse(state['_stream_aggTrades']['aggTrades'])
                test.assertFalse(state['_stream_aggTrades']['ranges'])
                test.assertEqual(state['aggTrades_availableRanges'], expected_available)
                test.assertIsNone(state['aggTrades_dummyRanges'])
                with observer.cursor() as cur:
                    cur.execute('SELECT EXTRACT(EPOCH FROM time)::bigint,t_open,t_close,quantity_buy,quantity_sell,ntrades_buy,ntrades_sell,'
                                'notional_buy,notional_sell,attype FROM aggtrades WHERE symbol=%s ORDER BY time', (S,))
                    saved = cur.fetchall()
                    test.assertEqual(saved, [(row[0],)+row[:8]+(row[-1],) for row in [anchor, *live]])
                    cur.execute('SELECT aggtrades_availableranges,aggtrades_dummyranges '
                                'FROM descriptors WHERE symbol=%s', (S,))
                    test.assertEqual(cur.fetchone(), (expected_available, None))
                    cur.execute('SELECT count(*) FROM aggtrades WHERE symbol=%s '
                                'AND time>=to_timestamp(%s) AND time<=to_timestamp(%s)', (S, *gap))
                    test.assertEqual(cur.fetchone(), (0,), 'Unknown restart gap must not be fabricated')
                dispatches = [params['functionParams'] for method, args, params in list(assistant.calls)
                              if method == 'sendFAR' and params.get('functionID') == 'fetchData']
                if has_hook:
                    test.assertEqual(dispatches, [dict(symbol=S, target='aggTrade', fetchTargetRanges=[gap])])
                else:
                    test.assertEqual(dispatches, [], 'Baseline without A-02 should not discover this tail')
                durations = [ended-began for minute, began, ended in handled]
                sample = dict(first_live_handler_seconds=durations[0],
                    all_live_handlers_seconds=sum(durations),
                    first_handler_to_all_handled_seconds=handled[-1][2]-handled[0][1],
                    first_handler_to_committed_visible_seconds=persisted-handled[0][1],
                    enqueue_to_committed_visible_seconds=persisted-queued,
                    raw_save_call_seconds=list(saves), observer_polls=polls,
                    gap_fetch_dispatches=dispatches, saved_rows=len(saved),
                    available_ranges=expected_available, dummy_ranges=None)
                if repeat:
                    samples.append(sample)
            finally:
                threading.setprofile(old_profile)
                if observer is not None:
                    observer.close()
                if started_thread:
                    closer = threading.Thread(target=worker.terminate, daemon=True)
                    closer.start()
                    closer.join(10)
                    if closer.is_alive():
                        conn.cancel()
                        closer.join(5)
                    test.assertFalse(closer.is_alive(), 'Restart Worker cleanup stuck; stop isolated lab externally')
                    test.assertIsNone(worker._Worker__shutdownError)
                else:
                    worker._Worker__taskPool.shutdown(wait=True)
                    worker._Worker__pgCursor_write.close()
                    conn.rollback()
                    pool.putconn(conn)
                    pool.closeall()
    print('ATM_STAGE_SPEED_JSON '+json.dumps(dict(stage='restart', source=str(root),
        warmup_samples=1, measured_samples=7, has_restart_recovery_hook=has_hook,
        live_rows=count, anchor_minutes=1, restart_gap_minutes=gap_minutes, restart_gap=gap,
        observations=samples,
        first_live_handler=summary([sample['first_live_handler_seconds'] for sample in samples], 1),
        hot_path_1440_rows=summary([sample['all_live_handlers_seconds'] for sample in samples], count),
        process_to_commit_visibility=summary([sample['first_handler_to_committed_visible_seconds'] for sample in samples], count),
        checks='exact 1441 saved rows and values, chronological keys, committed descriptor ranges, no fabricated gap, baseline hook absence allowed',
        scope='original Worker thread/actual queues/periodic gates/save/commit; 1 warmup + 7 samples; '
              'read-only profiling and 50ms independent visibility polling add overhead; natural stream gate retained; '
              'gap recovery dispatch recorded without an exchange peer or fabricated response; persistence observed before shutdown; '
              'one retained ephemeral lab schema'), sort_keys=True), flush=True)


def run_contention(test, root):
    """Read-only profiling observes real loop scheduling; no handler replacement.

    Queue history before starting the original thread, then enqueue a stream
    burst as soon as an original history save with >=10000 buffered rows is entered. Independent
    DB polling measures visibility before stopping, so the final shutdown flush
    cannot make the reported completion look faster. Natural stream gate stays
    at five seconds; expect roughly 20-30 seconds for 1 warmup + 3 samples.
    """
    import threading
    import psycopg2
    from psycopg2.pool import ThreadedConnectionPool
    from edge_inputs import lab, IPC, T, S, kline
    from test_live_history_writer import prepare_worker, guard
    from live.core.market_data import market

    history_count, burst_count, chunk_size = 172800, 256, 1440
    history = [kline(T+i*60, source=market.FORMATTEDDATATYPE_FETCHED) for i in range(history_count)]
    stream_begin = T+history_count*60
    burst = [(stream_begin+i*60, stream_begin+i*60+59, 10., 1000., 1.2,
              True, market.FORMATTEDDATATYPE_STREAMED) for i in range(burst_count)]
    samples = []
    with lab() as (settings, schema):
        for repeat in range(4):
            setup = psycopg2.connect(**settings)
            try:
                guard(setup, os.environ['ATM_WRITER_ID'])
                with setup.cursor() as cur:
                    cur.execute('SELECT current_schema()')
                    test.assertEqual(cur.fetchone(), (schema,))
                    cur.execute('DELETE FROM klines WHERE symbol=%s', (S,))
                    cur.execute('DELETE FROM metrics WHERE symbol=%s', (S,))
                    cur.execute('DELETE FROM descriptors WHERE symbol=%s', (S,))
                    cur.execute('INSERT INTO descriptors(symbol,kline_firstopents) VALUES(%s,%s)', (S, T))
                setup.commit()
            finally:
                setup.close()
            pool = ThreadedConnectionPool(1, 2, **settings)
            worker = prepare_worker(IPC(), pool, [[history[0]]])
            worker._Worker__marketData[S]['collecting'] = (True, False)
            guard(worker._Worker__pgConn_write, os.environ['ATM_WRITER_ID'])
            observer = psycopg2.connect(**settings)
            guard(observer, os.environ['ATM_WRITER_ID'])
            observer.set_session(readonly=True, autocommit=True)
            entered_save = threading.Event()
            starts, periodic, history_saves, handled = {}, [], [], []
            history_inflight = threading.Event()
            target_save = {}
            old_profile = threading.getprofile()
            stream_enqueues = []

            def profile(frame, event, arg):
                if event not in ('call', 'return'):
                    return
                name = frame.f_code.co_name
                if name not in ('runPeriodicProcesses', '__pp_saveFetchedData', '__th_onDataStreamReceival'):
                    return
                if frame.f_locals.get('self') is not worker:
                    return
                if name in ('runPeriodicProcesses', '__pp_saveFetchedData'):
                    if event == 'call':
                        starts[id(frame)] = time.perf_counter()
                        if name == '__pp_saveFetchedData' and worker._Worker__fetchRequests['validBufferLength']:
                            history_inflight.set()
                            buffered = worker._Worker__fetchRequests['validBufferLength']
                            if buffered >= 10000 and not target_save:
                                target_save.update(frame_id=id(frame), save_number=len(history_saves)+1,
                                                   buffered_rows_at_entry=buffered, elapsed_seconds=None)
                                entered_save.set()
                    elif event == 'return':
                        began = starts.pop(id(frame), None)
                        if began is not None:
                            elapsed = time.perf_counter()-began
                            (periodic if name == 'runPeriodicProcesses' else history_saves).append(elapsed)
                        if name == '__pp_saveFetchedData':
                            if (target_save.get('frame_id') == id(frame) and began is not None
                                    and target_save.get('elapsed_seconds') is None):
                                target_save['elapsed_seconds'] = elapsed
                            history_inflight.clear()
                elif name == '__th_onDataStreamReceival' and event == 'return':
                    params = frame.f_locals.get('tParams', {})
                    row = params.get('streamedData')
                    if row is not None and params.get('streamType') == 'metric':
                        handled.append((row[0], time.perf_counter()))

            stop_started = False
            try:
                # Real callback queues every chunk; status/request IDs follow production contract.
                worker._Worker__fetchRequests['active']['kline'][77] = dict(
                    symbol=S, type='FILL', fetchedRanges=[], fetchTargetRanges=[[T, T+history_count*60-1]])
                beginning = time.perf_counter()
                for offset in range(0, history_count, chunk_size):
                    chunk = history[offset:offset+chunk_size]
                    worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', 77,
                        dict(target='kline', fetchedRange=[chunk[0][0], chunk[-1][1]],
                             status='complete' if offset+len(chunk) == history_count else 'fetching', data=chunk))
                threading.setprofile(profile)
                worker._Worker__wThread.start()
                threading.setprofile(old_profile)
                test.assertTrue(entered_save.wait(10), 'Real history save with >=10000 buffered rows did not start')
                test.assertGreaterEqual(target_save['buffered_rows_at_entry'], 10000)
                queued_during_save = history_inflight.is_set()
                for row in burst:
                    stream_enqueues.append(time.perf_counter())
                    worker._Worker__far_onMetricStreamReceival('BINANCEAPI', S, row)
                deadline = time.monotonic()+40
                stream_visible = history_visible = None
                polls = 0
                while time.monotonic() < deadline:
                    test.assertTrue(worker._Worker__wThread.is_alive(), 'Original Worker thread exited')
                    with observer.cursor() as cur:
                        # Extent and exact values are checked once after both paths complete.
                        cur.execute('SELECT (SELECT count(*) FROM klines WHERE symbol=%s), '
                                    '(SELECT count(*) FROM metrics WHERE symbol=%s)', (S, S))
                        saved_history, saved_stream = cur.fetchone()
                    polls += 1
                    now = time.perf_counter()
                    if saved_stream == burst_count and stream_visible is None:
                        stream_visible = now
                    if saved_history == history_count and history_visible is None:
                        history_visible = now
                    if stream_visible is not None and history_visible is not None:
                        break
                    time.sleep(.05)
                else:
                    test.fail('Contention writes not visible before deadline; shutdown flush excluded')
                persisted = max(stream_visible, history_visible)
                test.assertTrue(queued_during_save, 'Burst missed first historical save; comparison invalid')
                test.assertEqual(len(handled), burst_count)
                test.assertEqual([row[0] for row in handled], [row[0] for row in burst])
                with observer.cursor() as cur:
                    cur.execute('SELECT count(*),min(t_open),max(t_open),bool_and(COALESCE('
                                't_close=t_open+59 AND p_open=100 AND p_high=103 AND p_low=98 AND p_close=101 '
                                'AND ntrades=5 AND v=2 AND q=201 AND v_tb=1 AND q_tb=100 AND ktype=%s,false)) '
                                'FROM klines WHERE symbol=%s', (market.FORMATTEDDATATYPE_FETCHED, S))
                    test.assertEqual(cur.fetchone(), (history_count, T, T+(history_count-1)*60, True))
                    cur.execute('SELECT count(*),min(t_open),max(t_open),bool_and(COALESCE('
                                't_close=t_open+59 AND open_interest=10 AND open_interest_value=1000 '
                                'AND long_short_ratio=1.2 AND mtype=%s,false)) FROM metrics WHERE symbol=%s',
                                (market.FORMATTEDDATATYPE_STREAMED, S))
                    test.assertEqual(cur.fetchone(), (burst_count, stream_begin, stream_begin+(burst_count-1)*60, True))
                test.assertIsNotNone(target_save['elapsed_seconds'], 'Target history save return was not observed')
                before_stop = dict(periodic=list(periodic), history_saves=list(history_saves))
                # Original graceful stop only after observed persistence; it cannot define timings.
                stop_started = True
                closer = threading.Thread(target=worker.terminate, daemon=True)
                closer.start()
                closer.join(10)
                test.assertFalse(closer.is_alive(), 'Original graceful shutdown exceeded deadline')
                test.assertIsNone(worker._Worker__shutdownError)
                test.assertEqual(worker._Worker__fetchRequests['validBufferLength'], 0)
                test.assertEqual(worker._Worker__fetchRequests['queuedRows'], 0)
                test.assertEqual(worker._Worker__fetchRequests['bufferedRows'], 0)
                for target in ('kline', 'depth', 'aggTrade', 'metric'):
                    state = worker._Worker__marketData[S]
                    test.assertFalse(worker._Worker__fetchRequests['active'][target])
                    test.assertFalse(state[f'_stream_{target}s']['ranges'])
                    for kind in ('fill', 'refetch', 'import'):
                        test.assertFalse(state[f'_fetch_{target}s_{kind}']['data'])
                for name in ('priority', 'stream', 'fetch'):
                    test.assertTrue(getattr(worker, '_Worker__taskQueue_'+name).empty())
                test.assertTrue(worker._Worker__taskQueue.empty())
                latency = [done-sent for (_, done), sent in zip(handled, stream_enqueues)]
                sample = dict(enqueue_to_all_persisted_seconds=persisted-beginning,
                    burst_enqueue_to_all_visible_seconds=stream_visible-stream_enqueues[0],
                    burst_enqueue_to_handled_seconds=latency,
                    burst_handled_median_seconds=statistics.median(latency),
                    burst_handled_max_seconds=max(latency), observer_polls=polls,
                    raw_periodic_seconds=before_stop['periodic'],
                    raw_history_save_seconds=before_stop['history_saves'],
                    periodic_over_100ms=sum(value >= .1 for value in before_stop['periodic']),
                    burst_queued_during_history_save=queued_during_save,
                    target_history_save={key: value for key, value in target_save.items() if key != 'frame_id'})
                if repeat:
                    samples.append(sample)
            finally:
                threading.setprofile(old_profile)
                observer.close()
                if not stop_started:
                    closer = threading.Thread(target=worker.terminate, daemon=True)
                    closer.start()
                    closer.join(10)
                    if closer.is_alive():
                        worker._Worker__pgConn_write.cancel()
                        closer.join(5)
                        test.assertFalse(closer.is_alive(), 'Worker cleanup stuck; stop isolated lab externally')
    print('ATM_STAGE_SPEED_JSON '+json.dumps(dict(stage='contention', source=str(root), warmup_samples=1,
        history_rows=history_count, history_chunk_rows=chunk_size, stream_burst_rows=burst_count,
        observations=samples,
        median_enqueue_to_all_persisted_seconds=statistics.median(s['enqueue_to_all_persisted_seconds'] for s in samples),
        median_burst_enqueue_to_all_visible_seconds=statistics.median(s['burst_enqueue_to_all_visible_seconds'] for s in samples),
        median_burst_handled_median_seconds=statistics.median(s['burst_handled_median_seconds'] for s in samples),
        scope='real Worker loop/queues/periodic gates/save/commit; read-only profiler and 50ms observer polling add overhead; natural 5s stream gate; persistence observed before graceful stop; one retained ephemeral lab schema'), sort_keys=True), flush=True)


def save_until_drained(test, worker, market, kind, label):
    """Retry only silent deferred original saves, retaining real gates and waits.

    A retained buffer plus a production retry/error flag or emitted diagnostic
    fails immediately. Diagnostic text is deliberately excluded from JSON;
    sanitized connection/counter fields remain available for investigation.
    """
    from contextlib import redirect_stdout
    import io
    import re

    started = time.perf_counter()
    deadline = started+20
    interval = market._PERIODICPROCESSINTERVAL_NS/1e9
    stream_interval = market._STREAMDATASAVEINTERVAL_S
    method = (worker._Worker__pp_saveStreamedData if kind == 'stream'
              else worker._Worker__pp_saveFetchedData)
    retry_field = '_Worker__streamStorageRetry' if kind == 'stream' else '_Worker__fetchedStorageRetry'
    attempts, deferred = 0, []
    initial = None

    def pending():
        states = worker._Worker__marketData.values()
        if kind == 'stream':
            return sum(len(state[f'_stream_{target}s'][target+'s'])
                       for state in states for target in ('kline', 'depth', 'aggTrade', 'metric'))
        return sum(len(state[f'_fetch_{target}s_{variant}']['data']) for state in states
                   for target in ('kline', 'depth', 'aggTrade', 'metric')
                   for variant in ('fill', 'refetch', 'import'))

    def status(remaining, diagnostic):
        conn = worker._Worker__pgConn_write
        return dict(label=label, kind=kind, attempt=attempts, retained_rows=remaining,
                    elapsed_seconds=time.perf_counter()-started,
                    valid_buffer_rows=worker._Worker__fetchRequests.get('validBufferLength'),
                    buffered_rows=worker._Worker__fetchRequests.get('bufferedRows'),
                    queued_rows=worker._Worker__fetchRequests.get('queuedRows'),
                    production_storage_retry=bool(getattr(worker, retry_field, False)),
                    connection_closed=bool(conn.closed), connection_status=conn.status,
                    transaction_status=conn.get_transaction_status() if not conn.closed else None,
                    production_diagnostic_emitted=bool(diagnostic.strip()))

    initial = pending()
    while True:
        attempts += 1
        captured = io.StringIO()
        try:
            with redirect_stdout(captured):
                method()
        except Exception as error:
            code = getattr(error, 'pgcode', None)
            code = code if isinstance(code, str) and re.fullmatch('[A-Z0-9]{5}', code) else None
            test.fail('Original save raised '+json.dumps(dict(label=label, kind=kind,
                      attempt=attempts, retained_rows=pending(), error_class=type(error).__name__, pgcode=code), sort_keys=True))
        remaining = pending()
        diagnostic = captured.getvalue()
        current = status(remaining, diagnostic)
        if current['production_storage_retry'] or (remaining and diagnostic.strip()):
            test.fail('Original save retained/error diagnostic; no performance retry: '+json.dumps(current, sort_keys=True))
        if not remaining:
            return dict(attempts=attempts, retries=attempts-1, initial_rows=initial,
                        elapsed_seconds=time.perf_counter()-started, deferred=deferred)
        deferred.append(current)
        print('ATM_STAGE_SAVE_DEFER '+json.dumps(current, sort_keys=True), flush=True)
        # Each actual save remains responsible for its original busy check and
        # stream gate. Never mutate last-save timestamps to force eligibility.
        wait = interval
        if kind == 'stream':
            wait = max(wait, worker._Worker__periodicProcess_lastStreamDataSaved_s
                       +stream_interval-time.perf_counter())
        if time.perf_counter()+wait > deadline:
            test.fail('Original save deadline exceeded with retained rows: '+json.dumps(current, sort_keys=True))
        time.sleep(wait)
