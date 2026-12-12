"""Opt-in observation of an already running collector; no collector startup.

ATM_COLLECTION_PORT, ATM_BINANCE_PID and ATM_RATE_SECONDS are all required.
Only localhost read-only SQL and Windows counter queries are performed.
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
