"""Original Worker storage/lifecycle timings with synthetic inputs in the lab.

No method replacement, clock change, external request, production configuration
write or public market-table write is used. The initialized schema is reused;
initialDBRead needs a fresh empty generated schema for each original DDL call.
Its duplicate-table edge is an isolated-schema artifact: the original method
checks the public catalog while its CREATE TABLE follows the search path.
"""

from contextlib import ExitStack, closing, redirect_stdout
import io
import json

from edge_inputs import IPC, config_io, lab, kline, T, S
from test_live_history_writer import guard, inactive_market_state


TABLES = ('klines', 'depths', 'aggtrades', 'metrics')
CONFIG = 'dmConfig_cSymbols.config'


def run(bench):
    from live.core.market_data import market
    import os
    import time
    import psycopg2
    from psycopg2 import sql

    def dm_config(settings):
        return dict(pg_dbName=settings['dbname'], pg_user=settings['user'],
                    pg_password=settings['password'], print_Error=False,
                    print_Warning=True, print_Update=False)

    def verify_connection(conn, schema, initialized=True):
        guard(conn, os.environ['ATM_WRITER_ID'])
        with conn.cursor() as cur:
            cur.execute('SELECT current_schema()')
            assert cur.fetchone() == (schema,), 'Worker 연결이 격리 schema를 사용하지 않습니다'
            if initialized:
                for table in ('descriptors', *TABLES):
                    cur.execute('SELECT n.nspname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace '
                                'WHERE c.oid=%s::regclass', (table,))
                    assert cur.fetchone() == (schema,), '시장 테이블이 격리 schema에 없습니다'
        conn.rollback()

    def rows(settings):
        with closing(psycopg2.connect(**settings)) as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT t_open,t_close,p_close,ktype FROM klines WHERE symbol=%s ORDER BY time', (S,))
                return cur.fetchall()

    def response(ipcA):
        return [kwargs['functionResult'] for method, args, kwargs in ipcA.calls
                if method == 'sendFARR'][-1]

    def far(ipcA, functionID):
        return [kwargs for method, args, kwargs in ipcA.calls
                if method == 'sendFAR' and kwargs.get('functionID') == functionID]

    def task(kind, **params):
        return dict(type=kind, requester='GUI', requestID=91, params=params)

    def stream(worker, candles):
        state = worker._Worker__marketData[S]['_stream_klines']
        state.update(klines=list(candles), ranges=[[candles[0][0], candles[-1][1]]],
                     firstOpenTS=candles[0][0], lastOpenTS=candles[-1][0])

    def fetched(worker, candles):
        state = worker._Worker__marketData[S]['_fetch_klines_fill']
        state.update(data=list(candles), availableRanges=[[candles[0][0], candles[-1][1]]], dummyRanges=None)
        worker._Worker__fetchRequests['validBufferLength'] = len(candles)

    def seed_row(worker, schema, timestamp=T):
        row = kline(timestamp)
        with worker._Worker__pgConn_write.cursor() as cur:
            cur.execute(sql.SQL('INSERT INTO {}.klines '
                        '(time,symbol,t_open,t_close,p_open,p_high,p_low,p_close,ntrades,v,q,v_tb,q_tb,ktype) '
                        'VALUES(to_timestamp(%s),%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)').format(sql.Identifier(schema)),
                        (timestamp, S, *row[:11], row[-1]))
        worker._Worker__pgConn_write.commit()

    def fixture(settings, schema, clear=True):
        stack = ExitStack()
        try:
            mapping = {CONFIG: {S: dict(collectingStream=True, collectingHistorical=True)}}
            path = stack.enter_context(config_io(mapping))
            output = io.StringIO()
            stack.enter_context(redirect_stdout(output))
            ipcA = IPC()
            # Only for untimed fixture preparation, reuse the validated IPv4 address.
            # Measured __init__ below uses the application's own localhost resolution.
            previous = os.environ.get('PGHOSTADDR')
            os.environ['PGHOSTADDR'] = settings['host']
            try:
                worker = market.Worker(path, dm_config(settings), ipcA, settings['port'], ('GUI', 'ANALYZER0'))
            finally:
                if previous is None:
                    os.environ.pop('PGHOSTADDR', None)
                else:
                    os.environ['PGHOSTADDR'] = previous
            try:
                verify_connection(worker._Worker__pgConn_write, schema, initialized=clear)
                if clear:
                    with worker._Worker__pgConn_write.cursor() as cur:
                        for table in TABLES:
                            cur.execute(sql.SQL('DELETE FROM {}.{} WHERE symbol=%s').format(
                                sql.Identifier(schema), sql.Identifier(table)), (S,))
                        cur.execute(sql.SQL('DELETE FROM {}.descriptors WHERE symbol=%s').format(sql.Identifier(schema)), (S,))
                        cur.execute(sql.SQL('INSERT INTO {}.descriptors(symbol,kline_firstopents) VALUES(%s,%s)').format(
                            sql.Identifier(schema)), (S, T))
                    worker._Worker__pgConn_write.commit()
                    state = inactive_market_state()
                    state.update(collecting=(True, True), kline_firstOpenTS=T, _subscribers={'ANALYZER0'})
                    worker._Worker__marketData[S] = state
                ipcA.calls.clear()
            except Exception:
                worker.terminate()
                raise
        except Exception:
            stack.close()
            raise

        def cleanup():
            try:
                if not worker._Worker__pgPool.closed:
                    worker.terminate()
            finally:
                stack.close()
        return worker, ipcA, mapping, output, cleanup

    with lab() as (settings, schema):
        def prepare_init(edge=False):
            stack = ExitStack()
            mapping = {CONFIG: {S: dict(collectingStream=not edge, collectingHistorical=True)}}
            if edge:
                mapping[CONFIG]['BROKEN'] = ['잘못된 설정 타입']
            path = stack.enter_context(config_io(mapping))
            ipcA, created = IPC(), []

            config = dm_config(settings)

            def call():
                return market.Worker(path, config, ipcA, settings['port'], ('GUI', 'ANALYZER0'))

            def check(result):
                assert isinstance(result, market.Worker)
                created.append(result)
                verify_connection(result._Worker__pgConn_write, schema)
                expected = dict(collectingStream=not edge, collectingHistorical=not edge)
                assert result._Worker__collectingSymbols == {S: expected}
                assert mapping[CONFIG] == {S: expected}
                assert result._Worker__baseSubscribers == {'ANALYZER0'}
                assert result._Worker__marketData == {} and not result.initialTaskComplete()
                assert len([entry for entry in ipcA.calls if entry[0] == 'addFARHandler']) >= 16
                return '격리 연결·핸들러 등록 완료, '+('과거 단독 수집 해제·잘못된 타입 제거' if edge else '수집 설정 1종목 보존')

            def cleanup():
                try:
                    for worker in created:
                        worker.terminate()
                finally:
                    stack.close()
            return call, check, cleanup

        bench('Worker.__init__', '정상 수집 설정·수신자 2개·격리 DB 연결', prepare_init, repeats=5)
        bench('Worker.__init__', 'stream=false/history=true 및 잘못된 설정 타입', lambda: prepare_init(True), repeats=5)

        def prepare_loop(edge=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            incoming = task('onDataStreamReceival', symbol=S, streamType='kline',
                            streamedData=kline(source=market.FORMATTEDDATATYPE_STREAMED))
            worker._Worker__taskQueue.put(incoming)
            if edge:
                worker._Worker__taskQueue_priority.put(None)
            else:
                worker._Worker__taskQueue.put(None)

            def check(result):
                assert result is None and worker._Worker__pgPool.closed
                assert rows(settings) == [(T, T+59, 101.0, market.FORMATTEDDATATYPE_STREAMED)]
                assert worker._Worker__taskQueue.qsize() == 0
                return '우선 종료 전 접수한 일반 작업도 DB 저장·queue drain·pool 종료' if edge else 'closed 1분봉 처리·실제 DB 1행·pool 종료'
            return worker._Worker__processLoop, check, cleanup

        bench('Worker.__processLoop', 'closed 1분봉 작업 뒤 일반 종료 sentinel', prepare_loop, repeats=5)
        bench('Worker.__processLoop', '일반 작업보다 우선순위 종료 sentinel 선행', lambda: prepare_loop(True), repeats=5)

        def prepare_terminate(edge=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            if not edge:
                worker._Worker__taskQueue.put(task('onDataStreamReceival', symbol=S, streamType='kline',
                                                 streamedData=kline(source=market.FORMATTEDDATATYPE_STREAMED)))
                worker._Worker__wThread.start()

            def check(result):
                assert result is None and not worker._Worker__wThread.is_alive()
                assert worker._Worker__pgPool.closed and worker._Worker__pgCursor_write.closed
                assert rows(settings) == ([] if edge else [(T, T+59, 101.0, market.FORMATTEDDATATYPE_STREAMED)])
                return '시작 전 종료·DB 0행·cursor/pool 해제' if edge else '실행 중 작업 1행 저장 후 thread/cursor/pool 종료'
            return worker.terminate, check, cleanup

        bench('Worker.terminate', '실행 중 원본 worker에 closed 작업 1개', prepare_terminate, repeats=5)
        bench('Worker.terminate', 'worker thread를 시작하기 전 종료', lambda: prepare_terminate(True), repeats=5)

        def prepare_stream_save(edge=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            candle = kline(source=market.FORMATTEDDATATYPE_STREAMED)
            stream(worker, [candle, candle] if edge else [candle])

            def check(result):
                assert result is None
                state = worker._Worker__marketData[S]
                assert not state['_stream_klines']['klines'] and not state['_stream_klines']['ranges']
                if edge:
                    assert rows(settings) == [(T, T+59, 101.0, market.FORMATTEDDATATYPE_STREAMED)]
                    assert 'UniqueViolation' not in output.getvalue()
                    assert state['klines_availableRanges'] == [[T, T+59]]
                    return '동일 stream 2행을 DB 1행으로 멱등 저장·commit 후 버퍼 소진'
                assert rows(settings) == [(T, T+59, 101.0, market.FORMATTEDDATATYPE_STREAMED)]
                assert state['klines_availableRanges'] == [[T, T+59]]
                return 'closed 1분봉 DB 1행·가용범위 60초·버퍼 0행'
            return worker._Worker__pp_saveStreamedData, check, cleanup

        bench('Worker.__pp_saveStreamedData', '중복 없는 closed stream 1행', prepare_stream_save, repeats=5)
        bench('Worker.__pp_saveStreamedData', '같은 open timestamp인 stream 2행', lambda: prepare_stream_save(True), repeats=5)

        def prepare_fetch_save(edge=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            candle = kline()
            fetched(worker, [candle, candle] if edge else [candle])

            def check(result):
                assert result is None
                state = worker._Worker__marketData[S]
                buffer = state['_fetch_klines_fill']['data']
                if edge:
                    assert rows(settings) == [(T, T+59, 101.0, market.FORMATTEDDATATYPE_FETCHED)]
                    assert not buffer and worker._Worker__fetchRequests['validBufferLength'] == 0
                    assert state['klines_availableRanges'] == [[T, T+59]]
                    assert 'UniqueViolation' not in output.getvalue()
                    return '동일 fetched 2행을 DB 1행으로 멱등 저장·버퍼/유효 개수 정상 차감'
                assert rows(settings) == [(T, T+59, 101.0, market.FORMATTEDDATATYPE_FETCHED)]
                assert not buffer and worker._Worker__fetchRequests['validBufferLength'] == 0
                assert state['klines_availableRanges'] == [[T, T+59]]
                return 'fetched DB 1행·가용범위 60초·버퍼/유효 개수 0행'
            return worker._Worker__pp_saveFetchedData, check, cleanup

        bench('Worker.__pp_saveFetchedData', '중복 없는 fetched 1행', prepare_fetch_save, repeats=5)
        bench('Worker.__pp_saveFetchedData', '같은 open timestamp인 fetched 2행', lambda: prepare_fetch_save(True), repeats=5)

        def prepare_recent_save(streamed=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            recent = int(time.time()//60)*60-600
            source = market.FORMATTEDDATATYPE_STREAMED if streamed else market.FORMATTEDDATATYPE_FETCHED
            candle = kline(recent, source=source)
            if streamed:
                stream(worker, [candle])
                save = worker._Worker__pp_saveStreamedData
            else:
                fetched(worker, [candle])
                save = worker._Worker__pp_saveFetchedData

            def check(result):
                assert rows(settings) == [(recent,recent+59,101.0,source)]
                state = worker._Worker__marketData[S]
                assert state['klines_availableRanges'] == [[recent,recent+59]]
                assert not (state['_stream_klines']['klines'] if streamed else state['_fetch_klines_fill']['data'])
                return '현재 시각 10분 전 closed 1행 저장·7일 이내 압축 카탈로그 조회 생략 경로'
            return save, check, cleanup

        bench('Worker.__pp_saveStreamedData', '현재 분 기준 10분 전 정상 closed stream 1행', lambda: prepare_recent_save(True), repeats=5)
        bench('Worker.__pp_saveFetchedData', '현재 분 기준 10분 전 정상 closed fetched 1행', prepare_recent_save, repeats=5)

        def prepare_storage_retry(streamed=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            state = worker._Worker__marketData[S]
            source = market.FORMATTEDDATATYPE_STREAMED if streamed else market.FORMATTEDDATATYPE_FETCHED
            good = kline(source=source)
            invalid = list(good)
            invalid[market.KLINDEX_NTRADES] = 2**40  # PostgreSQL INTEGER rejects this input.
            if streamed:
                stream(worker, [tuple(invalid)])
                save = worker._Worker__pp_saveStreamedData
                buffer = state['_stream_klines']['klines']
            else:
                fetched(worker, [tuple(invalid)])
                save = worker._Worker__pp_saveFetchedData
                buffer = state['_fetch_klines_fill']['data']

            def call():
                save()
                assert rows(settings) == [] and buffer == [tuple(invalid)]
                assert state['klines_availableRanges'] is None
                if not streamed:
                    assert worker._Worker__fetchRequests['validBufferLength'] == 1
                buffer[0] = good
                worker._Worker__periodicProcess_lastStreamDataSaved_s = 0
                save()

            def check(result):
                assert rows(settings) == [(T, T+59, 101.0, source)]
                assert not (state['_stream_klines']['klines'] if streamed else state['_fetch_klines_fill']['data'])
                assert state['klines_availableRanges'] == [[T, T+59]]
                assert 'NumericValueOutOfRange' in output.getvalue()
                return '실제 INTEGER 범위 오류 rollback·버퍼/범위 유지·입력 복구 후 같은 버퍼 재저장'
            return call, check, cleanup

        bench('Worker.__pp_saveStreamedData', 'DB 저장 실패 후 stream 버퍼 재시도', lambda: prepare_storage_retry(True), repeats=3)
        bench('Worker.__pp_saveFetchedData', 'DB 저장 실패 후 fetched 버퍼 재시도', prepare_storage_retry, repeats=3)

        def prepare_storage_overlap(compressed=False, complete=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            seed_row(worker, schema)
            state = worker._Worker__marketData[S]
            state['klines_availableRanges'] = [[T, T+59]]
            if compressed:
                # Keep a distinct recent chunk in this fixture even when this
                # case is selected alone; its compression state must not change.
                recent = int(time.time()//60)*60-600
                seed_row(worker, schema, recent)
                chunk_state_query = (
                    'SELECT c.chunk_schema,c.chunk_name,c.range_start,c.range_end,c.is_compressed '
                    'FROM timescaledb_information.chunks c '
                    'WHERE c.hypertable_schema=%s AND c.hypertable_name=%s '
                    'AND c.range_start <= to_timestamp(%s) AND to_timestamp(%s) < c.range_end')
                with worker._Worker__pgConn_write.cursor() as cur:
                    gated = hasattr(worker, '_Worker__installStorageCompressionGate')
                    if gated:
                        worker._Worker__installStorageCompressionGate(cur)
                    elif os.environ.get('ATM_STAGE_SPEED') != 'chunk_paths':
                        raise AssertionError('Missing chunk coverage gate')
                    cur.execute('DELETE FROM klines WHERE symbol=%s AND time=to_timestamp(%s)', (S, recent))
                    cur.execute('SELECT tableoid::regclass::text FROM klines WHERE symbol=%s AND time=to_timestamp(%s)', (S, T))
                    chunk = cur.fetchone()[0]
                    if complete:
                        cur.execute(chunk_state_query, (schema, 'klines', T, T))
                        after = int(cur.fetchone()[3].timestamp())
                        # Genuine synthetic no-trade rows cover the rest of this
                        # chunk; no production behavior or clock is substituted.
                        cur.execute('INSERT INTO klines(time,symbol,t_open,t_close,ktype) '
                                    'SELECT to_timestamp(t),%s,t,t+59,%s FROM generate_series(%s::bigint,%s::bigint,60) t',
                                    (S, market.FORMATTEDDATATYPE_EMPTY, T+60, after-60))
                        state['klines_availableRanges'] = [[T, after-1]]
                        cur.execute('UPDATE descriptors SET klines_availableranges=%s::jsonb WHERE symbol=%s',
                                    (json.dumps(state['klines_availableRanges']), S))
                    cur.execute('SELECT compress_chunk(%s::regclass)', (chunk,))
                    cur.execute(chunk_state_query, (schema, 'klines', T, T))
                    compressed_before = cur.fetchall()
                    assert len(compressed_before) == 1 and compressed_before[0][-1] is True
                    cur.execute(chunk_state_query, (schema, 'klines', recent, recent))
                    recent_before = cur.fetchall()
                    assert len(recent_before) == 1 and recent_before[0][:2] != compressed_before[0][:2]
                worker._Worker__pgConn_write.commit()
            conflict = list(kline(source=market.FORMATTEDDATATYPE_STREAMED))
            conflict[market.KLINDEX_CLOSEPRICE] = 999.0
            second = kline(T+60, source=market.FORMATTEDDATATYPE_STREAMED)
            stream(worker, [tuple(conflict), second, second])

            def check(result):
                saved = rows(settings)
                expected = [(T, T+59, 101.0, market.FORMATTEDDATATYPE_FETCHED),
                            (T+60, T+119, 101.0, market.FORMATTEDDATATYPE_STREAMED)]
                if complete:
                    assert saved[:2] == expected and len(saved) == (after-T)//60
                    assert all(row[2] is None and row[3] == market.FORMATTEDDATATYPE_EMPTY for row in saved[2:])
                else:
                    assert saved == expected
                assert state['klines_availableRanges'] == [[T, after-1] if complete else [T, T+119]]
                assert not state['_stream_klines']['klines']
                assert 'Conflicting Stored Rows' in output.getvalue()
                if compressed:
                    with worker._Worker__pgConn_write.cursor() as cur:
                        cur.execute(chunk_state_query, (schema, 'klines', T, T))
                        changed = cur.fetchall()
                        assert [row[:-1] for row in changed] == [row[:-1] for row in compressed_before], '대상 과거 청크의 식별자·범위가 달라졌습니다'
                        assert changed[0][-1] is (complete or not gated), '재압축 결과가 대상 버전의 조건과 일치하지 않습니다'
                        cur.execute(chunk_state_query, (schema, 'klines', recent, recent))
                        assert cur.fetchall() == recent_before, '별도 최근 청크의 식별자·범위·압축 상태가 달라졌습니다'
                    worker._Worker__pgConn_write.rollback()
                return '기존 값 보존·새 분봉 저장·중복 제거·겹친 범위 병합'+(
                    '·전체 범위 청크 재압축 확인' if complete else
                    '·부분 청크 재압축 보류 확인' if compressed and gated else '·기존 재압축 확인' if compressed else '')
            return worker._Worker__pp_saveStreamedData, check, cleanup

        bench('Worker.__pp_saveStreamedData', '기존 DB 값 충돌과 새 분봉·배치 중복 혼합', prepare_storage_overlap, repeats=3)
        bench('Worker.__pp_saveStreamedData', '격리 schema 압축 청크의 기존 값 충돌과 새 분봉', lambda: prepare_storage_overlap(True), repeats=3)
        bench('Worker.__pp_saveStreamedData', '격리 schema 전체 범위·확정 무거래 청크 재압축', lambda: prepare_storage_overlap(True, True), repeats=3)

        def prepare_metric_recovery():
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            state = worker._Worker__marketData[S]
            request = worker._Worker__fetchRequests
            first = (T, T+59, 10.0, None, 2.0, True, market.FORMATTEDDATATYPE_INCOMPLETE)
            refill = (T, T+59, 999.0, 100.0, None, True, market.FORMATTEDDATATYPE_INCOMPLETE)
            empty = (T, T+59, None, None, None, True, market.FORMATTEDDATATYPE_EMPTY)

            def put(row, kind):
                state[f'_fetch_metrics_{kind}'].update(data=[row], availableRanges=[[T,T+59]])
                if kind == 'fill':
                    state[f'_fetch_metrics_{kind}']['dummyRanges'] = [[T,T+59]]
                request['bufferedRows'] = 1
                request['validBufferLength'] = 1

            def metric_row():
                with worker._Worker__pgConn_write.cursor() as cur:
                    cur.execute('SELECT open_interest,open_interest_value,long_short_ratio,mtype FROM metrics WHERE symbol=%s', (S,))
                    result = cur.fetchone()
                worker._Worker__pgConn_write.rollback()
                return result

            def call():
                put(empty, 'fill')
                worker._Worker__pp_saveFetchedData()
                assert metric_row() == (None, None, None, market.FORMATTEDDATATYPE_EMPTY)
                assert state['metrics_dummyRanges'] == [[T,T+59]]
                put(first, 'fill')
                worker._Worker__pp_saveFetchedData()
                actual = metric_row()
                assert actual == (10.0, None, 2.0, market.FORMATTEDDATATYPE_INCOMPLETE), (actual, output.getvalue())
                assert state['metrics_dummyRanges'] == [[T,T+59]], repr(state['metrics_dummyRanges'])
                put(refill, 'refetch')
                worker._Worker__pp_saveFetchedData()

            def check(result):
                assert metric_row() == (10.0, 100.0, 2.0, market.FORMATTEDDATATYPE_FETCHED)
                assert state['metrics_dummyRanges'] is None
                assert not state['_fetch_metrics_refetch']['data'] and request['bufferedRows'] == 0
                assert 'Conflicting Stored Rows' in output.getvalue()
                return 'EMPTY/partial Metric dummy 유지·유효 필드 저장·refetch NULL만 보충·실제 완성 후 dummy 해제'
            return call, check, cleanup

        bench('Worker.__pp_saveFetchedData', 'Metric partial 저장 후 상충 refetch의 NULL 필드 복구', prepare_metric_recovery, repeats=3)

        def prepare_empty_recovery(in_batch=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            empty = list(kline(source=market.FORMATTEDDATATYPE_EMPTY))
            empty[2:11] = [None]*9
            good = kline()
            fetched(worker, [tuple(empty), good] if in_batch else [tuple(empty)])

            def call():
                worker._Worker__pp_saveFetchedData()
                if not in_batch:
                    assert rows(settings) == [(T,T+59,None,market.FORMATTEDDATATYPE_EMPTY)]
                    fetched(worker, [good])
                    worker._Worker__pp_saveFetchedData()

            def check(result):
                assert rows(settings) == [(T,T+59,101.0,market.FORMATTEDDATATYPE_FETCHED)]
                assert worker._Worker__fetchRequests['validBufferLength'] == 0
                return ('배치 내' if in_batch else '기존 DB')+' EMPTY placeholder의 NULL 필드와 source를 정상행으로 보완'
            return call, check, cleanup

        bench('Worker.__pp_saveFetchedData', '배치 내 EMPTY와 정상 kline의 동일 PK', lambda: prepare_empty_recovery(True), repeats=3)
        bench('Worker.__pp_saveFetchedData', '기존 DB EMPTY와 정상 kline의 동일 PK', prepare_empty_recovery, repeats=3)

        def prepare_bulk():
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            limit = market._FETCHSAVECHUNKSIZE
            candles = [kline(T+60*i) for i in range(limit+1)]
            fetched(worker, candles)
            worker._Worker__fetchRequests['pauseRequested'] = True

            def check(result):
                assert result is None
                actual = rows(settings)
                assert [r[0] for r in actual] == [c[0] for c in candles[:-1]]
                assert worker._Worker__marketData[S]['_fetch_klines_fill']['data'] == candles[-1:]
                assert worker._Worker__fetchRequests['validBufferLength'] == 1
                assert not worker._Worker__fetchRequests['pauseRequested']
                assert len(far(ipcA, 'continueMarketDataFetch')) == 1
                return f'DB {limit:,}행, 버퍼 1행 유지, 수집 재개 1회'
            return worker._Worker__pp_saveFetchedData, check, cleanup

        bench('Worker.__pp_saveFetchedData', '저장 상한 + 1행, 일시정지 상태', prepare_bulk, repeats=5)

        def prepare_late_bulk_conflict(existing=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            count = market._STORAGEINSERT_PLAIN_MINROWS
            candles = [kline(T+60*index) for index in range(count)]
            if existing:
                conflict_ts = T+60*count
                seed_row(worker, schema, conflict_ts)
                worker._Worker__marketData[S]['klines_availableRanges'] = [[conflict_ts,conflict_ts+59]]
                duplicate = list(kline(conflict_ts))
            else:
                duplicate = list(candles[0])
            duplicate[market.KLINDEX_CLOSEPRICE] = 999.0
            candles.append(tuple(duplicate))
            fetched(worker, candles)

            def check(result):
                actual = rows(settings)
                expected_count = count+int(existing)
                assert actual == [(T+60*index,T+60*index+59,101.0,market.FORMATTEDDATATYPE_FETCHED)
                                  for index in range(expected_count)]
                state = worker._Worker__marketData[S]
                assert not state['_fetch_klines_fill']['data']
                assert state['klines_availableRanges'] == [[T,T+60*expected_count-1]]
                assert worker._Worker__fetchRequests['validBufferLength'] == 0
                assert 'Conflicting Stored Rows' in output.getvalue() if existing else 'Conflicting Duplicate Rows' in output.getvalue()
                if not existing:
                    assert 'Conflicting Stored Rows' not in output.getvalue(), 'savepoint 이전 페이지가 rollback되지 않았습니다'
                return '일반 INSERT 첫 페이지 이후 PK 충돌·전체 batch savepoint rollback·기존 안전 경로로 무손실 복구'
            return worker._Worker__pp_saveFetchedData, check, cleanup

        bench('Worker.__pp_saveFetchedData', '일반 INSERT 두 번째 페이지의 배치 내부 PK 충돌', prepare_late_bulk_conflict, repeats=3)
        bench('Worker.__pp_saveFetchedData', '일반 INSERT 두 번째 페이지의 기존 DB PK 충돌', lambda: prepare_late_bulk_conflict(True), repeats=3)

        def prepare_idle_save(streamed=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            cursor = worker._Worker__pgCursor_write
            cursor.execute('SELECT 42')
            previous_query = cursor.query
            save = worker._Worker__pp_saveStreamedData if streamed else worker._Worker__pp_saveFetchedData

            def check(result):
                assert result is None and cursor.query == previous_query
                worker._Worker__pgConn_write.rollback()
                return '빈 버퍼 주기 호출에서 DB busy 검사와 SQL 없이 반환'
            return save, check, cleanup

        bench('Worker.__pp_saveStreamedData', '빈 stream 버퍼의 DB 질의 생략', lambda: prepare_idle_save(True), repeats=3)
        bench('Worker.__pp_saveFetchedData', '빈 fetched 버퍼의 DB 질의 생략', prepare_idle_save, repeats=3)

        def prepare_initial(edge=False):
            extra = ExitStack()
            try:
                dbSettings, dbSchema = (settings, schema) if edge else extra.enter_context(lab(initialize=False))
                worker, ipcA, mapping, output, closeWorker = fixture(dbSettings, dbSchema, clear=edge)
                extra.callback(closeWorker)
                if edge:
                    seed_row(worker, dbSchema)
                    with worker._Worker__pgConn_write.cursor() as cursor:
                        cursor.execute('UPDATE descriptors SET metrics_dummyranges=%s::jsonb WHERE symbol=%s',
                                       ('[[%d,%d]]' % (T, T+59), S))
                    worker._Worker__pgConn_write.commit()
            except Exception:
                extra.close()
                raise

            def check(result):
                if edge:
                    assert result is None and worker.initialTaskComplete()
                    assert S in worker._Worker__marketData
                    assert worker._Worker__marketData[S]['kline_firstOpenTS'] == T
                    assert (S, 'metric') in worker._Worker__fetchRequests['recovery']
                    assert rows(dbSettings) == [(T, T+59, 101.0, market.FORMATTEDDATATYPE_FETCHED)]
                    verify_connection(worker._Worker__pgConn_write, dbSchema)
                    return '현재 schema의 기존 테이블 재사용·기존 행 보존·지표 누락 복구 예약'
                assert result is None and worker.initialTaskComplete()
                verify_connection(worker._Worker__pgConn_write, dbSchema)
                assert worker._Worker__marketData == {}
                with worker._Worker__pgConn_write.cursor() as cur:
                    cur.execute('SELECT count(*) FROM information_schema.tables WHERE table_schema=%s '
                                'AND table_name=ANY(%s)', (dbSchema, ['descriptors', *TABLES]))
                    assert cur.fetchone() == (5,)
                worker._Worker__pgConn_write.rollback()
                return '빈 격리 schema에 원본 테이블 5개 생성·초기 읽기 완료·통화 0개'
            request = task('initialDBRead')
            return lambda: worker._Worker__th_initialDBRead(request), check, extra.close

        bench('Worker.__th_initialDBRead', '빈 격리 schema·빈 public 시장 카탈로그', prepare_initial, repeats=3)
        bench('Worker.__th_initialDBRead', '기존 격리 테이블 재시작·지표 누락 복구',
              lambda: prepare_initial(True), repeats=5)

        def prepare_collection(edge=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            state = worker._Worker__marketData[S]
            if edge:
                stream(worker, [kline(source=market.FORMATTEDDATATYPE_STREAMED)])
                worker._Worker__fetchRequests['pending']['kline'].add(S)
                worker._Worker__fetchRequests['active']['kline'][7] = dict(
                    symbol=S, type='FILL', fetchedRanges=[], fetchTargetRanges=[[T, T+59]])
            else:
                state['collecting'] = (False, False)
                worker._Worker__collectingSymbols[S] = dict(collectingStream=False, collectingHistorical=False)
                state['_stream_klines']['firstOpenTS'] = T+60
            mode = (False, True) if edge else (True, True)

            def check(result):
                assert result is None and response(ipcA)['result'] is True
                expected = (False, False) if edge else (True, True)
                assert state['collecting'] == expected
                assert mapping[CONFIG][S] == dict(collectingStream=expected[0], collectingHistorical=expected[1])
                assert far(ipcA, 'onSymbolCollectionUpdate')[-1]['functionParams']['updates'] == [(S, *expected)]
                if edge:
                    assert not state['_stream_klines']['klines'] and state['_stream_klines']['firstOpenTS'] is None
                    assert not worker._Worker__fetchRequests['active']['kline']
                    assert S not in worker._Worker__fetchRequests['pending']['kline']
                    return '과거 단독 요청을 모두 false로 보정·실시간 및 수집 요청 해제·설정 저장'
                assert S in worker._Worker__fetchRequests['pending']['kline']
                return '실시간·과거 활성화, 과거 요청 대기 등록, 설정과 IPC 응답 일치'
            request = task('setMarketDataCollection', symbols=[S], mode=mode)
            return lambda: worker._Worker__th_setMarketDataCollection(request), check, cleanup

        bench('Worker.__th_setMarketDataCollection', '정지 상태에서 stream/history 함께 활성화', prepare_collection, repeats=5)
        bench('Worker.__th_setMarketDataCollection', '활성 작업 중 stream=false/history=true 요청', lambda: prepare_collection(True), repeats=5)

        def prepare_reset(edge=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            seed_row(worker, schema)
            fetched(worker, [kline(t=T+60)])
            worker._Worker__fetchRequests['bufferedRows'] = 1
            stream(worker, [kline(t=T+120, source=market.FORMATTEDDATATYPE_STREAMED)])
            request = worker._Worker__fetchRequests
            request['pending']['kline'].add(S)
            request['active']['kline'][7] = dict(symbol=S, type='FILL', fetchedRanges=[], fetchTargetRanges=[[T, T+59]])
            request['pauseRequested'] = True
            target = 'MISSING' if edge else S

            def check(result):
                assert result is None and response(ipcA)['result'] is (not edge)
                state = worker._Worker__marketData[S]
                if edge:
                    assert target not in mapping[CONFIG]
                    assert rows(settings) == [(T, T+59, 101.0, market.FORMATTEDDATATYPE_FETCHED)]
                    assert state['kline_firstOpenTS'] == T and state['collecting'] == (True, True)
                    assert len(state['_fetch_klines_fill']['data']) == 1 and 7 in request['active']['kline']
                    assert not far(ipcA, 'getFirstOpenTS')
                    return '미등록 종목 실패 응답, 기존 DB/설정/버퍼/요청 보존'
                assert mapping[CONFIG][target] == dict(collectingStream=False, collectingHistorical=False)
                assert rows(settings) == [] and state['kline_firstOpenTS'] is None
                assert state['collecting'] == (False, False)
                assert not state['_fetch_klines_fill']['data'] and not state['_stream_klines']['klines']
                assert request['validBufferLength'] == 0 and not request['pauseRequested']
                assert request['bufferedRows'] == 0 and request['queuedRows'] == 0
                assert not request['active']['kline'] and not request['pending']['kline']
                assert len(far(ipcA, 'continueMarketDataFetch')) == 1 and len(far(ipcA, 'getFirstOpenTS')) == 4
                with worker._Worker__pgConn_write.cursor() as cur:
                    cur.execute('SELECT kline_firstopents,klines_availableranges FROM descriptors WHERE symbol=%s', (S,))
                    assert cur.fetchone() == (None, None)
                worker._Worker__pgConn_write.rollback()
                return 'BTC DB/범위/버퍼/요청 초기화·pause 해제·firstOpenTS 검색 4개'
            resetTask = task('resetMarketData', symbols=[target])
            return lambda: worker._Worker__th_resetMarketData(resetTask), check, cleanup

        bench('Worker.__th_resetMarketData', 'DB 1행·미저장 2행·활성/pending/pause 상태', prepare_reset, repeats=5)
        bench('Worker.__th_resetMarketData', '기존 BTC를 유지한 채 미등록 종목 reset', lambda: prepare_reset(True), repeats=5)

        def prepare_refetch(edge=False):
            worker, ipcA, mapping, output, cleanup = fixture(settings, schema)
            state = worker._Worker__marketData[S]
            state['klines_dummyRanges'] = [[T, T+59]]
            target = 'MISSING' if edge else S

            def check(result):
                request = worker._Worker__fetchRequests
                if edge:
                    assert result is None and response(ipcA)['result'] is False
                    assert not far(ipcA, 'fetchData') and not request['active']['kline']
                    assert target not in mapping[CONFIG] and state['klines_dummyRanges'] == [[T, T+59]]
                    return '미등록 종목 실패 응답·기존 설정/누락범위 보존·fetch 생성 없음'
                assert result is None and response(ipcA)['result'] is True
                calls = far(ipcA, 'fetchData')
                assert len(calls) == 1 and calls[0]['functionParams']['fetchTargetRanges'] == [[T, T+59]]
                active = list(request['active']['kline'].values())
                assert len(active) == 1 and active[0]['type'] == 'REFETCH'
                assert active[0]['fetchTargetRanges'] == [[T, T+59]]
                assert active[0]['fetchTargetRanges'][0] is not state['klines_dummyRanges'][0]
                assert worker._Worker__fetchStatus['remainingRanges_kline'] == 60
                return 'dummy 60초를 복사해 REFETCH 1개 등록·남은 범위 60초·성공 응답'
            request = task('refetchDummyMarketData', symbols=[target])
            return lambda: worker._Worker__th_refetchDummyMarketData(request), check, cleanup

        bench('Worker.__th_refetchDummyMarketData', 'BTC kline dummy 범위 60초 1개', prepare_refetch, repeats=5)
        bench('Worker.__th_refetchDummyMarketData', '미등록 종목 dummy refetch 요청', lambda: prepare_refetch(True), repeats=5)
