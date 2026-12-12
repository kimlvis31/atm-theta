"""Opt-in observation of an already running collector; no collector startup.

ATM_COLLECTION_PORT, ATM_BINANCE_PID and ATM_RATE_SECONDS are all required.
Uses localhost read-only SQL and Windows counters; explicit gap diagnostics
may also make bounded public requests without authentication or retries.
"""
import json
import os
from pathlib import Path
import subprocess
import time
import unittest
from datetime import datetime, timezone


TARGETS = ('kline', 'depth', 'aggtrade', 'metric')
PLURALS = ('klines', 'depths', 'aggtrades', 'metrics')


def covered_seconds(ranges, lower, upper):
    """Union of inclusive descriptor intervals clipped to [lower, upper)."""
    merged = []
    for start, end in sorted(ranges or []):
        start, end = max(int(start), lower), min(int(end) + 1, upper)
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


class LiveHistoryRate(unittest.TestCase):
    def test_gap_archive_diagnostic(self):
        """Bounded sample diagnosis; explicitly opt in to one public target."""
        if os.environ.get('ATM_DIAG_GAPS') != '1':
            self.skipTest('명시 실행 필요: ATM_DIAG_GAPS=1')
        target = os.environ.get('ATM_DIAG_TARGET')
        self.assertIn(target, TARGETS + ('local', 'depthdays'),
                      'ATM_DIAG_TARGET=kline/depth/metric/aggtrade/local/depthdays 필수')
        try:
            port = int(os.environ['ATM_COLLECTION_PORT'])
        except (KeyError, ValueError):
            self.fail('ATM_COLLECTION_PORT 정수 필수')
        self.assertTrue(1 <= port <= 65535)
        import csv
        import hashlib
        import io
        import zipfile
        import psycopg2
        import requests

        def utc(tick):
            return datetime.fromtimestamp(tick, timezone.utc).isoformat()

        restart = int(datetime(2026, 12, 12, 9, 2, tzinfo=timezone.utc).timestamp())
        sources = ('ktype', 'dtype', 'attype', 'mtype')
        conn = None
        samples = {}
        try:
            config = json.loads((Path(__file__).resolve().parents[2]
                                 / 'sys/configs/live/core/dmConfig.config').read_text(encoding='utf-8'))
            conn = psycopg2.connect(
                host='127.0.0.1', port=port, dbname=config['pg_dbName'],
                user=config['pg_user'], password=config['pg_password'], connect_timeout=5,
                options=('-c default_transaction_read_only=on -c statement_timeout='
                         + ('10000' if target == 'local' else '5000')))
            conn.set_session(readonly=True, isolation_level='REPEATABLE READ')
            with conn.cursor() as cur:
                cols = [f'{name}_{kind}ranges' for kind in ('dummy', 'available') for name in PLURALS]
                cur.execute('SELECT ' + ', '.join(f'coalesce(jsonb_array_length({col}),0)' for col in cols)
                            + ' FROM descriptors WHERE symbol=%s', ('BTCUSDT',))
                lengths = cur.fetchone()
                self.assertIsNotNone(lengths, 'BTCUSDT descriptor 없음')
                if max(lengths) > 4096:
                    self.skipTest('안전 제한: descriptor 열별 4096구간 초과')
                cur.execute('SELECT ' + ', '.join(cols) + ' FROM descriptors WHERE symbol=%s', ('BTCUSDT',))
                descriptors = cur.fetchone()
                if target == 'depthdays':
                    depth_dummy = sorted(descriptors[1] or [])
                    depth_days = []
                    for date in ('2023-02-08', '2023-02-09', '2024-04-18', '2026-10-08'):
                        lower = int(datetime.strptime(date, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp())
                        cursor = lower
                        for left, right in depth_dummy:
                            if left > cursor:
                                break
                            if right >= cursor:
                                cursor = right + 1
                            if cursor >= lower + 86400:
                                break
                        covered = cursor >= lower + 86400
                        print(f'depth UTC일={date} DB dummy 하루전체포함={covered}', flush=True)
                        if covered:
                            depth_days.append(date)
                else:
                    depth_days = None
                if target == 'local':
                    # Release descriptor snapshot before the bounded chunk queries.
                    conn.rollback()
                    conn.set_session(readonly=True, autocommit=True)
                    started = time.monotonic()
                    end = (int(time.time()) // 86400 + 1) * 86400
                    print('로컬 전용 EMPTY=1 UTC일 집계: 외부 요청 없음; '
                          'descriptor 기록의 최초 구간부터 현재 UTC일까지 30일씩 조회. '
                          '쿼리당10초/전체120초 제한, 각 쿼리 독립 읽기 스냅샷입니다.', flush=True)
                    for index, (name, table, source) in enumerate(zip(TARGETS, PLURALS, sources)):
                        ranges = (descriptors[index] or []) + (descriptors[index + 4] or [])
                        if not ranges:
                            print(f'{name}: descriptor 구간 없음; 집계 범위 확정 불가', flush=True)
                            continue
                        lower = min(item[0] for item in ranges) // 86400 * 86400
                        initial_lower = lower
                        days = []
                        complete = True
                        while lower < end:
                            if time.monotonic() - started >= 120:
                                complete = False
                                break
                            upper = min(lower + 30 * 86400, end)
                            try:
                                remaining_ms = int((120 - (time.monotonic() - started)) * 1000)
                                if remaining_ms <= 0:
                                    complete = False
                                    break
                                cur.execute("SELECT set_config('statement_timeout', %s, false)",
                                            (str(min(10000, remaining_ms)),))
                                cur.execute(
                                    f"SELECT (t_open / 86400) * 86400 AS utc_day, count(*), "
                                    'count(*) FILTER (WHERE mod(t_open, 86400) >= 86040) '
                                    f'FROM {table} WHERE symbol=%s AND {source}=1 '
                                    'AND time >= %s AND time < %s GROUP BY 1 ORDER BY 1',
                                    ('BTCUSDT', datetime.fromtimestamp(lower, timezone.utc),
                                     datetime.fromtimestamp(upper, timezone.utc)))
                                days.extend(cur.fetchall())
                            except psycopg2.errors.QueryCanceled:
                                print(f'{name}: 쿼리 제한(최대10초/전체잔여시간) 초과; [{utc(lower)}, {utc(upper)}) '
                                      '미집계, 이 자료형 추가 조회 중단', flush=True)
                                complete = False
                                break
                            lower = upper
                        total = sum(row[1] for row in days)
                        last_six = sum(row[2] for row in days)
                        print(f'{name}: 완료={complete} 조회범위=[{utc(initial_lower)}, {utc(lower)}) '
                              f'EMPTY발생일수={len(days)} EMPTY총행/분수={total} '
                              f'UTC마지막6분(23:54~23:59)={last_six} '
                              f'비율={(last_six / total * 100) if total else 0:.2f}%', flush=True)
                        render = lambda rows: [(utc(int(day)), count, tail) for day, count, tail in rows]
                        print(f'  최초8일(UTC일,EMPTY분,마지막6분)={render(days[:8])}', flush=True)
                        print(f'  최후3일(UTC일,EMPTY분,마지막6분)={render(days[-3:])}', flush=True)
                        if not complete:
                            print('  부분 집계입니다. 미조회 구간을 EMPTY 없음으로 해석하지 않습니다.', flush=True)
                        if time.monotonic() - started >= 120:
                            print('전체120초 제한 도달; 남은 자료형 조회 중단', flush=True)
                            break
                    print('로컬 요약은 저장 행의 source=1 분포이며 원본 누락 원인을 확정하지 않습니다.', flush=True)
                    return
                print('표본 진단 전용; 시각은 UTC. 재시작 비교=[2026-12-12T09:02:00Z,09:04:00Z) '
                      '(KST 18:02~18:03 두 분). dummy=2와 EMPTY=1은 서로 다릅니다.', flush=True)
                for index, (name, table, source) in enumerate(zip(TARGETS, PLURALS, sources)):
                    if target == 'depthdays':
                        break
                    dummy, available = descriptors[index] or [], descriptors[index + 4] or []
                    print(f'{name} dummy 정확구간 수={len(dummy)}', flush=True)
                    for lower, upper in dummy:
                        overlap = max(0, min(upper + 1, restart + 120) - max(lower, restart))
                        print(f'  [{utc(lower)}, {utc(upper)}] 양끝포함 재시작중첩={overlap}초 '
                              f'재시작전체포함={lower <= restart and upper >= restart + 119}', flush=True)
                    # Inspect at most six explicit UTC days, never scan full history.
                    dates = []
                    override = os.environ.get('ATM_DIAG_DATE')
                    if override:
                        dates.append(int(datetime.strptime(override, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()))
                    else:
                        for lower, upper in available[:3]:
                            for tick in (lower, lower + 86400, upper):
                                day = tick // 86400 * 86400
                                if day < restart // 86400 * 86400 - 7 * 86400 and day not in dates:
                                    dates.append(day)
                    chosen = None
                    for day in dates[:6]:
                        cur.execute(f'SELECT {source}, count(*) FROM {table} WHERE symbol=%s '
                                    f'AND time >= %s AND time < %s GROUP BY {source}',
                                    ('BTCUSDT', datetime.fromtimestamp(day, timezone.utc),
                                     datetime.fromtimestamp(day + 86400, timezone.utc)))
                        counts = dict(cur.fetchall())
                        print(f'  {name} 후보UTC일={utc(day)} source행수={counts}', flush=True)
                        if counts.get(1):
                            chosen = (day, counts)
                            if counts.get(0) or counts.get(3):
                                break
                    if chosen:
                        day, counts = chosen
                        cur.execute(f'SELECT t_open FROM {table} WHERE symbol=%s AND {source}=1 '
                                    'AND time >= %s AND time < %s ORDER BY time LIMIT 10',
                                    ('BTCUSDT', datetime.fromtimestamp(day, timezone.utc),
                                     datetime.fromtimestamp(day + 86400, timezone.utc)))
                        ticks = [row[0] for row in cur.fetchall()]
                        samples[name] = (day, ticks)
                        print(f'  {name} EMPTY표본(최대10분)='
                              f'{[(utc(t), utc(t + 59)) for t in ticks]}', flush=True)
                    else:
                        print(f'  {name}: 최대6개 후보일 내 EMPTY 표본 없음; 전체 이력 검색 생략.', flush=True)
            if conn is not None:
                conn.close()
                conn = None
            with requests.Session() as session:
                session.trust_env = False
                session.auth = None
                session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
                last_request = None

                def request(method, url, limit, params=None):
                    nonlocal last_request
                    if last_request is not None:
                        time.sleep(1)
                    last_request = time.monotonic()
                    with session.request(method, url, params=params, timeout=(5, 20),
                                         allow_redirects=False, stream=True) as response:
                        print(f'공개 {method} {url} HTTP={response.status_code}', flush=True)
                        if response.status_code != 200:
                            if response.status_code != 404:
                                self.skipTest('공개 응답 비정상; 추가 요청 없이 중단')
                            return None
                        if method == 'HEAD':
                            return b''
                        if int(response.headers.get('Content-Length', 0)) > limit:
                            self.skipTest('공개 파일 크기 상한 초과; 다운로드 중단')
                        data = bytearray()
                        for chunk in response.iter_content(65536):
                            data.extend(chunk)
                            if len(data) > limit:
                                self.skipTest('공개 파일 수신 크기 상한 초과; 다운로드 중단')
                        return bytes(data)

                if target == 'depthdays':
                    base = ('https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/'
                            'data/futures/um/daily/bookDepth/BTCUSDT/')
                    for date in depth_days:
                        request('HEAD', f'{base}BTCUSDT-bookDepth-{date}.zip', 0)
                    print(f'depthdays: DB에서 하루 전체 dummy로 확인한 {len(depth_days)}일만 '
                          'HEAD 각1회 완료; HTTP404는 해당 공개경로 부재 관측값입니다.', flush=True)
                    return
                if target == 'kline':
                    tick = int(datetime(2019, 9, 8, 19, tzinfo=timezone.utc).timestamp())
                    payload = request('GET', 'https://fapi.binance.com/fapi/v1/klines', 100000,
                                      {'symbol': 'BTCUSDT', 'interval': '1m', 'startTime': (tick - 120) * 1000,
                                       'endTime': (tick + 180) * 1000 - 1, 'limit': 5})
                    if payload is not None:
                        rows = json.loads(payload)
                        self.assertIsInstance(rows, list)
                        print(f'kline REST 원본 19:00UTC 주변5분 open시각='
                              f'{[utc(int(row[0]) // 1000) for row in rows]}; '
                              f'19:00존재={any(int(row[0]) == tick * 1000 for row in rows)}', flush=True)
                    return
                base = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/'
                archive_type = {'depth': 'bookDepth', 'aggtrade': 'aggTrades', 'metric': 'metrics'}[target]

                def archive_url(day):
                    date = datetime.fromtimestamp(day, timezone.utc).strftime('%Y-%m-%d')
                    return f'{base}data/futures/um/daily/{archive_type}/BTCUSDT/BTCUSDT-{archive_type}-{date}.zip'

                if target in ('depth', 'aggtrade'):
                    request('HEAD', archive_url(restart), 0)
                if target not in samples:
                    self.skipTest('선택 자료형에 bounded EMPTY 표본 없음; 아카이브 요청 생략')
                day, ticks = samples[target]
                archive_date = os.environ.get('ATM_DIAG_ARCHIVE_DATE')
                archive_day = (int(datetime.strptime(archive_date, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp())
                               if archive_date else day)
                url = archive_url(archive_day)
                print(f'DB표본UTC일={utc(day)} 대조파일UTC일={utc(archive_day)}', flush=True)
                checksum = request('GET', url + '.CHECKSUM', 4096)
                if checksum is None:
                    self.skipTest('표본 날짜 CHECKSUM HTTP404; 해당 날짜 비교 불가')
                expected = checksum.decode('ascii').split()[0].lower()
                self.assertTrue(len(expected) == 64 and all(c in '0123456789abcdef' for c in expected),
                                'CHECKSUM 형식 오류')
                payload = request('GET', url, 30_000_000)
                if payload is None:
                    self.skipTest('표본 날짜 ZIP HTTP404; 해당 날짜 비교 불가')
                self.assertEqual(hashlib.sha256(payload).hexdigest(), expected, 'SHA256 불일치')
                print(f'CHECKSUM SHA256 일치, 압축bytes={len(payload)}; 메모리에서만 CSV 읽기', flush=True)
                wanted = {tick // (300 if target == 'metric' else 60)
                          * (300 if target == 'metric' else 60) for tick in ticks}
                matched = {tick: 0 for tick in wanted}
                row_count = 0
                first_stamp = last_stamp = None
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    members = archive.infolist()
                    self.assertTrue(len(members) == 1 and members[0].filename.endswith('.csv'), 'ZIP 멤버 형식 오류')
                    if members[0].file_size > 256_000_000:
                        self.skipTest('안전 제한: 압축해제 크기 256MB 초과')
                    with archive.open(members[0]) as binary, io.TextIOWrapper(binary, encoding='utf-8-sig') as stream:
                        for row in csv.reader(stream):
                            row_count += 1
                            if row_count > 2_000_000:
                                self.skipTest('안전 제한: CSV 200만행 초과; 부분 결과 미판정')
                            try:
                                stamp = (int(row[5]) // 1000 if target == 'aggtrade' else
                                         int(datetime.strptime(row[0], '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()))
                            except (ValueError, IndexError):
                                if row_count == 1:
                                    continue
                                raise
                            width = 300 if target == 'metric' else 60
                            first_stamp = stamp if first_stamp is None else min(first_stamp, stamp)
                            last_stamp = stamp if last_stamp is None else max(last_stamp, stamp)
                            minute = stamp // width * width
                            if minute in matched:
                                matched[minute] += 1
                print(f'ZIP 원본 최소UTC={utc(first_stamp) if first_stamp is not None else None} '
                      f'최대UTC={utc(last_stamp) if last_stamp is not None else None} '
                      f'읽은행수(헤더포함)={row_count}', flush=True)
                for tick in ticks:
                    width = 300 if target == 'metric' else 60
                    key = tick // width * width
                    print(f'{target} DB EMPTY={utc(tick)} 원본기준={utc(key)} '
                          f'원본행수={matched[key]} 존재={matched[key] > 0}', flush=True)
                print('표본 파일·표본 분에 한정한 대조입니다. metric은 운영과 동일한 5분 버킷을 비교합니다. '
                      'dummy와 재시작의 시각 중첩만으로 인과관계를 확정하지 않습니다.', flush=True)
        except (self.failureException, unittest.SkipTest):
            raise
        except Exception as exc:
            self.fail(f'gap 표본 진단 실패 ({type(exc).__name__}); 연결/자격증명 상세 출력 생략')
        finally:
            if conn is not None:
                conn.close()

    def test_history_db_payload_rate(self):
        """New historical availability, measured as fetched PostgreSQL row bytes."""
        if not (os.environ.get('ATM_HISTORY_PAYLOAD_SECONDS')
                and os.environ.get('ATM_COLLECTION_PORT')):
            self.skipTest('명시 실행 필요: ATM_HISTORY_PAYLOAD_SECONDS 및 ATM_COLLECTION_PORT')
        try:
            duration = int(os.environ['ATM_HISTORY_PAYLOAD_SECONDS'])
            port = int(os.environ['ATM_COLLECTION_PORT'])
        except ValueError:
            self.fail('관측 초/PORT는 정수여야 합니다.')
        self.assertTrue(30 <= duration <= 120 and 1 <= port <= 65535,
                        '관측 시간은 30..120초, 포트는 1..65535여야 합니다.')
        import psycopg2

        def normalize(ranges):
            merged = []
            for lower, upper in sorted(ranges or []):
                self.assertTrue(isinstance(lower, int) and isinstance(upper, int)
                                and 0 <= lower <= upper, 'descriptor 구간 형식 오류')
                lower, upper = ((lower + 59) // 60) * 60, min(((upper + 1) // 60) * 60, boundary)
                if lower >= upper:
                    continue
                if merged and lower <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], upper)
                else:
                    merged.append([lower, upper])
            return merged

        def subtract(ranges, excluded):
            result = []
            for lower, upper in ranges:
                cursor = lower
                for left, right in excluded:
                    if right <= cursor:
                        continue
                    if left >= upper:
                        break
                    if cursor < left:
                        result.append([cursor, left])
                    cursor = max(cursor, right)
                    if cursor >= upper:
                        break
                if cursor < upper:
                    result.append([cursor, upper])
            return result

        conn = None
        try:
            config_path = Path(__file__).resolve().parents[2] / 'sys/configs/live/core/dmConfig.config'
            config = json.loads(config_path.read_text(encoding='utf-8'))
            conn = psycopg2.connect(
                host='127.0.0.1', port=port, dbname=config['pg_dbName'],
                user=config['pg_user'], password=config['pg_password'], connect_timeout=5,
                options='-c default_transaction_read_only=on -c statement_timeout=5000')
            conn.set_session(readonly=True, isolation_level='REPEATABLE READ')
            boundary = int(time.time()) // 60 * 60
            columns = ([f'{name}_availableranges' for name in PLURALS]
                       + [f'{name}_dummyranges' for name in PLURALS])

            def snapshot():
                with conn.cursor() as cur:
                    # Bound descriptor materialization before transferring JSON.
                    cur.execute('SELECT ' + ', '.join(
                        f'coalesce(jsonb_array_length({name}), 0)' for name in columns)
                        + ' FROM descriptors WHERE symbol=%s', ('BTCUSDT',))
                    lengths = cur.fetchone()
                    self.assertIsNotNone(lengths, 'BTCUSDT descriptor 없음')
                    if any(length > 4096 for length in lengths):
                        self.skipTest('안전 제한: descriptor 구간이 열별 4096개를 초과합니다.')
                    cur.execute('SELECT ' + ', '.join(columns)
                                + ' FROM descriptors WHERE symbol=%s', ('BTCUSDT',))
                    return tuple(normalize(value) for value in cur.fetchone())

            print(f'BTCUSDT 과거 DB 행 기준 관측 시작: {duration}초, 고정경계={boundary}; '
                  '다운로드 전송 바이트가 아니며 decimal MB=1,000,000 bytes입니다.', flush=True)
            start = time.monotonic()
            before = snapshot()
            conn.rollback()
            for table, ranges in zip(PLURALS, before[:4]):
                print(f'  초기 {table}: available={sum(b - a for a, b in ranges) / 60:.0f}분', flush=True)
            # No transaction remains open during the observation interval.
            deadline = start + duration
            while time.monotonic() < deadline:
                time.sleep(max(0, min(1, deadline - time.monotonic())))
            after = snapshot()
            elapsed = time.monotonic() - start
            additions = [subtract(subtract(after[index], before[index]), after[index + 4])
                         for index in range(4)]
            query_width = 7 * 86400
            query_count = sum((upper - lower + query_width - 1) // query_width
                              for ranges in additions for lower, upper in ranges)
            minutes = sum((upper - lower) // 60
                          for ranges in additions for lower, upper in ranges)
            if query_count > 128 or minutes > 1000000:
                self.skipTest(f'안전 제한: 새 과거구간 {minutes}분/7일단위 쿼리 {query_count}개 '
                              '(최대 1000000분/128개); 집계하지 않았습니다.')
            total_bytes = total_rows = 0
            query_start = time.monotonic()
            for table, source, ranges in zip(PLURALS, ('ktype', 'dtype', 'attype', 'mtype'), additions):
                table_bytes = table_rows = 0
                with conn.cursor() as cur:
                    for lower, upper in ranges:
                        while lower < upper:
                            if time.monotonic() - query_start > 30:
                                self.skipTest('안전 제한: 전체 집계 조회 30초 초과; 부분 결과는 최종 속도로 사용하지 않습니다.')
                            end = min(lower + query_width, upper)
                            cur.execute(f'SELECT count(*), coalesce(sum(pg_column_size(payload)), 0) '
                                        f'FROM {table} AS payload WHERE symbol=%s AND {source}=0 '
                                        'AND time >= %s AND time < %s',
                                        ('BTCUSDT', datetime.fromtimestamp(lower, timezone.utc),
                                         datetime.fromtimestamp(end, timezone.utc)))
                            count, size = cur.fetchone()
                            table_rows += count
                            table_bytes += int(size)
                            lower = end
                total_rows += table_rows
                total_bytes += table_bytes
                print(f'  {table}: 새가용과거={sum(b - a for a, b in ranges) / 60:.0f}분 '
                      f'fetched행={table_rows} 행bytes={table_bytes} 경과={elapsed:.3f}s '
                      f'DB행기준={table_bytes / elapsed / 1e6:.9f}MB/s', flush=True)
            print(f'과거 DB행 합계: fetched행={total_rows} bytes={total_bytes} '
                  f'경과={elapsed:.3f}s DB행기준={total_bytes / elapsed / 1e6:.9f}MB/s; '
                  '시작 이전 완전한 분의 새 available 중 dummy 제외·source=0만 집계했습니다. '
                  '인덱스/페이지/WAL/네트워크 바이트 및 기존 가용구간 재다운로드는 포함하지 않습니다.', flush=True)
        except (self.failureException, unittest.SkipTest):
            raise
        except Exception as exc:
            self.fail(f'과거 DB행 관측 실패 ({type(exc).__name__}); 연결/자격증명 상세 출력 생략')
        finally:
            if conn is not None:
                conn.close()

    def test_existing_collector_history_rate(self):
        keys = ('ATM_COLLECTION_PORT', 'ATM_BINANCE_PID', 'ATM_RATE_SECONDS')
        if not all(os.environ.get(key) for key in keys):
            self.skipTest('명시 실행 필요: PORT, BINANCE_PID, RATE_SECONDS')
        if os.name != 'nt':
            self.skipTest('Windows 전용 프로세스 I/O 관측')
        try:
            port, pid, duration = (int(os.environ[key]) for key in keys)
        except ValueError:
            self.fail('PORT/PID/SECONDS는 정수여야 합니다.')
        self.assertTrue(1 <= port <= 65535 and pid > 0 and 1 <= duration <= 3600,
                        '포트/PID 또는 관측 시간(1..3600초) 오류')
        import psutil
        import psycopg2

        conn = None
        try:
            process = psutil.Process(pid)
            identity = process.create_time()
            # Query interface names only; never inspect other processes.
            result = subprocess.run(
                ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                 'ConvertTo-Json -Compress -InputObject @(Get-NetAdapter -Physical | Select-Object -ExpandProperty Name)'],
                capture_output=True, text=True, check=True, timeout=10,
                creationflags=subprocess.CREATE_NO_WINDOW)
            names = json.loads(result.stdout)
            self.assertTrue(isinstance(names, list) and names, '물리 NIC 식별 실패')
            names = tuple(names)
            config_path = Path(__file__).resolve().parents[2] / 'sys/configs/live/core/dmConfig.config'
            config = json.loads(config_path.read_text(encoding='utf-8'))
            conn = psycopg2.connect(
                host='127.0.0.1', port=port, dbname=config['pg_dbName'],
                user=config['pg_user'], password=config['pg_password'], connect_timeout=5,
                options='-c default_transaction_read_only=on -c statement_timeout=5000')
            conn.set_session(readonly=True, autocommit=True)
            boundary = int(time.time()) // 60 * 60
            columns = ', '.join(
                [f'{target}_firstopents' for target in TARGETS]
                + [f'{plural}_availableranges' for plural in PLURALS]
                + [f'{plural}_dummyranges' for plural in PLURALS])
            baseline = None

            def database_snapshot(elapsed):
                nonlocal baseline
                with conn.cursor() as cur:
                    if os.environ.get('ATM_SKIP_DB_SIZE') == '1':
                        size = None
                    else:
                        cur.execute('SELECT pg_database_size(current_database())')
                        size = cur.fetchone()[0]
                    cur.execute(f'SELECT {columns} FROM descriptors WHERE symbol=%s', ('BTCUSDT',))
                    row = cur.fetchone()
                self.assertIsNotNone(row, 'BTCUSDT descriptor 없음')
                horizon = int(time.time()) // 60 * 60
                values = []
                for index, target in enumerate(TARGETS):
                    first, available, dummy = row[index], row[index + 4], row[index + 8]
                    history = covered_seconds(available, 0, boundary) / 60
                    recent = covered_seconds(available, boundary, horizon) / 60
                    dummy_history = covered_seconds(dummy, 0, boundary) / 60
                    remaining = None if first is None else max(
                        0, (boundary - int(first) - covered_seconds(available, int(first), boundary)) / 60)
                    values.append((history, recent))
                    previous = baseline[1][index] if baseline else (history, recent)
                    print(f'  {target}: firstOpenTS={first} 역사available={history:.1f}분 '
                          f'증가={history - previous[0]:+.1f}분 '
                          f'경계이후available={recent:.1f}분 증가={recent - previous[1]:+.1f}분 '
                          f'역사dummy={dummy_history:.1f}분 잔여={remaining}', flush=True)
                if baseline is None:
                    baseline = (size, values)
                if size is None:
                    print(f'DB t={elapsed:.1f}s (크기 미측정)', flush=True)
                else:
                    print(f'DB t={elapsed:.1f}s 전체={size / 1e6:.3f}MB '
                          f'증가={(size - baseline[0]) / 1e6:+.3f}MB', flush=True)

            def counters():
                self.assertEqual(process.create_time(), identity, 'PID 재사용 감지')
                nic = psutil.net_io_counters(pernic=True, nowrap=True)
                self.assertTrue(all(name in nic for name in names), '관측 NIC 사라짐')
                cpu = process.cpu_times()
                return (process.io_counters().read_bytes,
                        sum(nic[name].bytes_recv for name in names),
                        cpu.user + cpu.system, process.memory_info().rss)

            print(f'관측 시작 PID={pid} 기간={duration}s NIC={names} decimal MB=1,000,000 bytes', flush=True)
            print('프로세스 read_bytes는 파일/파이프 등 전체 읽기이며 순수 네트워크 수신량이 아닙니다. '
                  '물리 NIC 수신은 호스트 전체 대리지표입니다. DB 크기도 전체 DB 값입니다.', flush=True)
            print(f'역사 고정경계={boundary}; available은 streamed/dummy 포함, '
                  '이후 구간도 streamed만을 증명하지 않으며 신규행/원본 전송량과 다릅니다.', flush=True)
            database_snapshot(0)
            start = previous_time = time.monotonic()
            initial = previous = counters()
            samples = []
            next_report = 15
            while previous_time - start < duration:
                time.sleep(max(0, min(previous_time + 1, start + duration) - time.monotonic()))
                current = counters()
                now = time.monotonic()
                dt = now - previous_time
                self.assertTrue(current[0] >= previous[0] and current[1] >= previous[1], '카운터 감소')
                samples.append((dt, current[0] - previous[0], current[1] - previous[1]))
                elapsed = now - start
                cpu = (current[2] - initial[2]) / elapsed * 100
                if elapsed >= next_report or elapsed >= duration:
                    window = samples[-15:]
                    width = sum(item[0] for item in window)
                    print(f't={elapsed:.1f}s process={samples[-1][1] / dt / 1e6:.6f}MB/s '
                          f'NIC={samples[-1][2] / dt / 1e6:.6f}MB/s '
                          f'최근최대15표본평균 process={sum(x[1] for x in window) / width / 1e6:.6f} '
                          f'NIC={sum(x[2] for x in window) / width / 1e6:.6f}MB/s '
                          f'CPU누적평균={cpu:.2f}% RSS={current[3] / 1e6:.1f}MB', flush=True)
                    database_snapshot(elapsed)
                    next_report = (int(elapsed) // 15 + 1) * 15
                previous, previous_time = current, now
            elapsed = previous_time - start
            for index, label in ((1, 'process read'), (2, 'physical NIC recv')):
                mean = sum(item[index] for item in samples) / elapsed / 1e6
                peak = max(item[index] / item[0] for item in samples) / 1e6
                print(f'요약 {label}: 평균={mean:.6f}MB/s 1초표본최대={peak:.6f}MB/s '
                      f'시간={elapsed:.2f}s', flush=True)
                for seconds in (15, 60, 300):
                    window = []
                    width = 0
                    for sample in reversed(samples):
                        window.append(sample)
                        width += sample[0]
                        if width >= seconds:
                            break
                    print(f'  마지막 약{seconds}초({width:.2f}s) 평균='
                          f'{sum(item[index] for item in window) / width / 1e6:.6f}MB/s', flush=True)
        except self.failureException:
            raise
        except Exception as exc:
            self.fail(f'관측 실패 ({type(exc).__name__}); 연결/자격증명 상세 출력 생략')
        finally:
            if conn is not None:
                conn.close()
