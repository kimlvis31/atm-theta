"""Explicit local DB snapshot; never starts the collector or contacts Binance.

PowerShell: set ATM_COLLECTION_FROM (UTC Unix seconds), ATM_COLLECTION_PORT,
and optionally ATM_COLLECTION_UNTIL (exclusive), then run:
    python tests/run_tests.py test_live_collection
The selected window must be at most two hours. Repeat externally for monitoring.
"""
import json
import math
import os
import time
import unittest
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


# Production references: common/constants.py KLINTERVAL_S=60;
# market_data/market.py __periodicProcess_saveStreamData saves every 5 seconds;
# binance_api.py __processInternalStreamGeneration polls metrics on 5m boundaries
# after 3 seconds and emits reused values in 1m intervals. Depth and aggTrade
# are also 1m aggregates, not individual websocket messages/trades.
INTERVAL = 60
TAIL_ALLOWANCE = 15  # Explicit observation policy, not a delivery guarantee.
TABLES = {'klines': 'ktype', 'depths': 'dtype',
          'aggtrades': 'attype', 'metrics': 'mtype'}
CONTENT_COLUMNS = {
    'klines': ('p_open', 'p_high', 'p_low', 'p_close', 'ntrades', 'v', 'q', 'v_tb', 'q_tb'),
    'depths': tuple(f'bids{i}' for i in range(5, -1, -1)) + tuple(f'asks{i}' for i in range(6)),
    'aggtrades': ('quantity_buy', 'quantity_sell', 'ntrades_buy', 'ntrades_sell',
                  'notional_buy', 'notional_sell'),
    'metrics': ('open_interest', 'open_interest_value', 'long_short_ratio'),
}


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def exact_ranges(ticks):
    """Lossless compact rendering of every missing minute, with no truncation."""
    ranges = []
    for tick in sorted(ticks):
        if ranges and ranges[-1][1] + INTERVAL == tick:
            ranges[-1][1] = tick
        else:
            ranges.append([tick, tick])
    return ', '.join(utc(a) if a == b else f'{utc(a)}..{utc(b)} (60s)'
                     for a, b in ranges) or '-'


class LiveCollectionSnapshot(unittest.TestCase):
    def test_optional_history_audit(self):
        """Explicit bounded-chunk aggregate audit; no historical rows returned."""
        if not (os.environ.get('ATM_HISTORY_AUDIT_UNTIL') and os.environ.get('ATM_COLLECTION_PORT')):
            return
        try:
            end = int(os.environ['ATM_HISTORY_AUDIT_UNTIL'])
            port = int(os.environ['ATM_COLLECTION_PORT'])
        except ValueError:
            raise self.failureException('HISTORY_AUDIT_UNTIL/PORT는 정수여야 합니다.') from None
        self.assertTrue(0 < end <= time.time() and end % INTERVAL == 0,
                        'HISTORY_AUDIT_UNTIL은 미래가 아닌 양수 UTC 분경계(배타적)여야 합니다.')
        self.assertTrue(1 <= port <= 65535, '잘못된 로컬 DB 포트')
        path = Path(__file__).resolve().parents[2] / 'sys/configs/live/core/dmConfig.config'
        try:
            config = json.loads(path.read_text(encoding='utf-8'))
            import psycopg2
            conn = psycopg2.connect(host='127.0.0.1', port=port,
                                    dbname=config['pg_dbName'], user=config['pg_user'],
                                    password=config['pg_password'], connect_timeout=5,
                                    options='-c default_transaction_read_only=on -c statement_timeout=10000')
        except Exception as exc:
            raise self.failureException(f'과거감사 로컬 DB 설정/연결 실패 ({type(exc).__name__}); '
                                        '상세정보 생략') from None
        print(f'\nBTCUSDT 과거 집계 감사: 고정 배타적 종료={utc(end)}, 14일 청크, SELECT당 10초 제한')
        try:
            # Each SELECT has a fresh snapshot: avoid retaining a long-running
            # historical snapshot while the live collector continues writing.
            conn.set_session(readonly=True, autocommit=True)
            with conn.cursor() as cur:
                cur.execute('SELECT kline_firstopents, depth_firstopents, '
                            'aggtrade_firstopents, metric_firstopents '
                            'FROM descriptors WHERE symbol=%s', ('BTCUSDT',))
                firsts = cur.fetchone()
                if firsts is None:
                    raise self.failureException('BTCUSDT descriptor가 없어 과거 시작점을 확인할 수 없습니다.')
                for (table, source), start in zip(TABLES.items(), firsts):
                    if start is None or start < 0 or start >= end:
                        print(f'{table}: descriptor 시작={start}, 유효한 과거 범위 없음; 집계 불가')
                        continue
                    null = '(' + ' OR '.join(f't.{column} IS NULL' for column in CONTENT_COLUMNS[table]) + ')'
                    expressions = ['count(*)']
                    expressions += [f'count(*) FILTER (WHERE t.{source}={value})' for value in range(5)]
                    expressions += [f'count(*) FILTER (WHERE {null})']
                    expressions += [f'count(*) FILTER (WHERE {null} AND t.{source}={value})'
                                    for value in range(5)]
                    expressions += ['coalesce(sum(pg_column_size(t)),0)']
                    totals = [0] * len(expressions)
                    chunks = 0
                    for lower in range(start, end, 14 * 86400):
                        upper = min(lower + 14 * 86400, end)
                        cur.execute(f'SELECT {", ".join(expressions)} FROM {table} AS t '
                                    'WHERE t.symbol=%s AND t.time >= %s AND t.time < %s',
                                    ('BTCUSDT', datetime.fromtimestamp(lower, timezone.utc),
                                     datetime.fromtimestamp(upper, timezone.utc)))
                        totals = [a + int(b) for a, b in zip(totals, cur.fetchone())]
                        chunks += 1
                    expected = (end - start + INTERVAL - 1) // INTERVAL
                    print(f'{table}: 시작={utc(start)} 종료={utc(end)} 청크={chunks} '
                          f'기대분수={expected} 실제행={totals[0]} 차이(실제-기대)={totals[0] - expected} '
                          f'source0..4={dict(enumerate(totals[1:6]))} '
                          f'기타source={totals[0] - sum(totals[1:6])} '
                          f'수치NULL행={totals[6]} source별NULL0..4={dict(enumerate(totals[7:12]))} '
                          f'기타sourceNULL={totals[6] - sum(totals[7:12])} '
                          f'전체행pg_column_size합_bytes={totals[12]} '
                          f'시작분경계={start % INTERVAL == 0}')
        except self.failureException:
            raise
        except Exception as exc:
            raise self.failureException(f'과거감사 집계 실패 ({type(exc).__name__}); '
                                        '추가 조회 중단, 상세정보 생략') from None
        finally:
            conn.close()
        print('한계: 기대분수는 descriptor 시작부터 매 60초를 가정한 산술값입니다. '
              '행수 일치만으로 개별 분 연속성·값 정확성을 증명하지 않으며 차이/NULL은 진단으로 표시합니다.')
        print('각 청크는 별도 읽기 시점이므로 동시 과거 채움/수정 시 전체가 단일 스냅샷은 아닙니다. '
              '크기는 pg_column_size(전체행) 합계이며 압축·인덱스·TOAST를 포함한 실제 디스크 사용량이 아닙니다.')

    def test_public_metric_poll_compare(self):
        """Two public requests only on explicit opt-in; no collector/client setup."""
        if os.environ.get('ATM_COLLECTION_POLL_COMPARE') != '1':
            return
        try:
            tick = int(os.environ['ATM_COLLECTION_POLL_TS'])
        except (KeyError, ValueError):
            raise self.failureException('ATM_COLLECTION_POLL_TS 정수 UTC 초가 필요합니다.') from None
        now = time.time()
        self.assertTrue(tick % 300 == 0 and 0 <= now - tick <= 900,
                        'POLL_TS는 미래가 아닌 최근 15분 내 UTC 5분 경계여야 합니다.')
        # binance/base_client.py FUTURES_DATA_URL with default tld=com;
        # binance/client.py futures_open_interest_hist/global_longshort_ratio.
        # Same range and limit as binance_api.py metric REST poll, without auth.
        import requests
        params = {'symbol': 'BTCUSDT', 'period': '5m', 'startTime': tick * 1000,
                  'endTime': (tick + 299) * 1000, 'limit': 500}
        endpoints = (
            ('openInterestHist', ('timestamp', 'sumOpenInterest', 'sumOpenInterestValue')),
            ('globalLongShortAccountRatio', ('timestamp', 'longShortRatio')),
        )
        with requests.Session() as session:
            session.trust_env = False  # No environment proxy or .netrc credentials.
            session.auth = None
            session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
            for endpoint, keys in endpoints:
                sent = time.time()
                try:
                    with session.get(f'https://fapi.binance.com/futures/data/{endpoint}',
                                     params=params, timeout=(5, 10), allow_redirects=False) as response:
                        status = response.status_code
                        if not 200 <= status < 300:
                            print(f'공개 metric poll UTC={utc(sent)} t기준={sent - tick:.3f}s '
                                  f'{endpoint} HTTP={status}; 추가 요청 중단')
                            raise self.failureException('공개 metric HTTP 오류; 재시도 없이 중단')
                        payload = response.json()
                except self.failureException:
                    raise
                except Exception as exc:
                    raise self.failureException(f'공개 metric 요청/응답 실패 ({type(exc).__name__}); '
                                                '추가 요청 중단, 상세정보 생략') from None
                if not isinstance(payload, list):
                    raise self.failureException('공개 metric 응답 형식 오류; 추가 요청 중단')
                matching = [row for row in payload if isinstance(row, dict)
                            and row.get('timestamp') == tick * 1000
                            and row.get('symbol') == 'BTCUSDT']
                available = {key: sum(key in row and row[key] is not None for row in matching)
                             for key in keys}
                print(f'공개 metric poll UTC={utc(sent)} t기준={sent - tick:.3f}s '
                      f'{endpoint} HTTP={status} 일치행={len(matching)} '
                      f'필수키가용행수={available}')

    def _check_content(self, cur, table, expected):
        """Opt-in numeric checks on mature full minutes in the same DB snapshot.

        Columns follow market.py table/save mappings. Depth buckets are quantities,
        aggTrades are per-minute sums; repeated metrics follow 5m polling above.
        Zero activity and repeated vectors are observations, not asserted bugs.
        """
        if not expected:
            print(f'{table} 값점검: 성숙한 완전 구간 없음')
            return []
        columns = CONTENT_COLUMNS[table]
        cur.execute(f'SELECT t_open, {", ".join(columns)} FROM {table} '
                    'WHERE symbol=%s AND time >= %s AND time < %s ORDER BY time',
                    ('BTCUSDT', datetime.fromtimestamp(min(expected), timezone.utc),
                     datetime.fromtimestamp(max(expected) + INTERVAL, timezone.utc)))
        rows = [(tick, values) for tick, *values in cur.fetchall() if tick in expected]
        errors = {}
        clean = []
        for tick, values in rows:
            reasons = []
            reasons.extend(f'NULL:{column}' for column, value in zip(columns, values)
                           if value is None)
            if any(v is not None and not math.isfinite(v) for v in values):
                reasons.append('nonfinite')
            if any(v is not None and math.isfinite(v) and v < 0 for v in values):
                reasons.append('음수')
            if not reasons:
                if table == 'klines':
                    op, high, low, close, trades, volume, quote, buy, buy_quote = values
                    if not (0 < low <= min(op, close) <= max(op, close) <= high):
                        reasons.append('OHLC범위')
                    if buy > volume + 1e-9 * max(1, volume) or buy_quote > quote + 1e-9 * max(1, quote):
                        reasons.append('매수량>전체량')
                    if trades != int(trades):
                        reasons.append('체결수비정수')
                elif table == 'aggtrades' and any(values[i] != int(values[i]) for i in (2, 3)):
                    reasons.append('체결수비정수')
            if not reasons:
                clean.append((tick, tuple(values)))
            for reason in reasons:
                errors.setdefault(reason, set()).add(tick)
        print(f'{table} 값점검: distinct분={len({tick for tick, _ in rows})}/{len(expected)} '
              f'숫자정상행={len(clean)}')
        if table == 'klines' and clean:
            print(f'  시세범위={min(v[2] for _, v in clean)}..{max(v[1] for _, v in clean)} '
                  f'체결합={sum(v[4] for _, v in clean)} 거래량합={sum(v[5] for _, v in clean)} '
                  f'무체결분={sum(v[4] == 0 for _, v in clean)}')
        elif table == 'aggtrades' and clean:
            print(f'  매수/매도체결합={sum(v[2] for _, v in clean)}/{sum(v[3] for _, v in clean)} '
                  f'수량합={sum(v[0] + v[1] for _, v in clean)} '
                  f'무체결분={sum(v[2] + v[3] == 0 for _, v in clean)}')
        elif table in ('depths', 'metrics'):
            previous = None
            run = longest = changes = comparisons = 0
            for tick, values in clean:
                adjacent = previous is not None and tick == previous[0] + INTERVAL
                same = adjacent and values == previous[1]
                if adjacent:
                    comparisons += 1
                    changes += not same
                run = run + 1 if same else 1
                longest = max(longest, run)
                previous = (tick, values)
            print(f'  distinct값벡터={len({values for _, values in clean})} '
                  f'인접분변화={changes}/{comparisons} 최장동일값연속={longest}분 '
                  '(반복/0활동은 관측값이며 오류로 단정하지 않음)')
        for reason, ticks in errors.items():
            print(f'  값오류 {reason}={len(ticks)} [{exact_ranges(ticks)}]')
        if table in ('klines', 'aggtrades'):
            self._content_activity[table] = dict(clean)
        return [f'{table}: 값오류 {reason} {len(ticks)}' for reason, ticks in errors.items()]

    def _compare_activity(self):
        klines = self._content_activity.get('klines', {})
        trades = self._content_activity.get('aggtrades', {})
        common = klines.keys() & trades.keys()
        groups = {}
        for tick in sorted(common):
            kline, trade = klines[tick], trades[tick]
            quantity = trade[0] + trade[1]
            count = trade[2] + trade[3]
            observation = (kline[5], quantity, kline[5] - quantity,
                           kline[4], count, kline[4] - count)
            groups.setdefault(observation, set()).add(tick)
        print(f'Kline/aggTrades 분별 활동 비교(진단 전용): 양쪽 값정상={len(common)}분 '
              f'Kline만 정상=[{exact_ranges(klines.keys() - trades.keys())}] '
              f'aggTrades만 정상=[{exact_ranges(trades.keys() - klines.keys())}]')
        for (volume, quantity, volume_diff, kcount, acount, count_diff), ticks in groups.items():
            print(f'  [{exact_ranges(ticks)}] Kline.v={volume} agg.quantity합={quantity} '
                  f'차이(K-A)={volume_diff} Kline.ntrades={kcount} '
                  f'agg.ntrades합={acount} 체결수차이(K-A)={count_diff}')
        print('  자료원/집계 경계·체결 빈도 차이 가능성이 있어 위 차이 자체로 실패 판정하지 않습니다.')

    def test_btcusdt_collection_snapshot(self):
        if not os.environ.get('ATM_COLLECTION_FROM'):
            self.skipTest('명시 실행 필요: ATM_COLLECTION_FROM 및 ATM_COLLECTION_PORT')
        try:
            start = int(os.environ['ATM_COLLECTION_FROM'])
            port = int(os.environ['ATM_COLLECTION_PORT'])
            now = int(time.time())
            end = int(os.environ.get('ATM_COLLECTION_UNTIL', now))
        except (ValueError, KeyError):
            self.fail('FROM/PORT/UNTIL은 정수여야 하며 FROM 및 PORT는 필수입니다.')
        self.assertTrue(1 <= port <= 65535, '잘못된 로컬 DB 포트')
        self.assertTrue(0 <= start < end <= now and end - start <= 7200,
                        '조회 범위는 과거/현재 UTC의 양수 구간이며 최대 2시간입니다.')
        # Start inside a minute: that first partial interval is reported separately.
        first_full = ((start + INTERVAL - 1) // INTERVAL) * INTERVAL
        closed_end = (end // INTERVAL) * INTERVAL
        # A fixed historical end can mature as wall time advances.
        mature_end = min(closed_end, ((now - TAIL_ALLOWANCE) // INTERVAL) * INTERVAL)
        expected = set(range(first_full, mature_end, INTERVAL))
        pending = set(range(max(first_full, mature_end), closed_end, INTERVAL))
        lower = datetime.fromtimestamp(start - start % INTERVAL, timezone.utc)
        upper = datetime.fromtimestamp(end, timezone.utc)
        config_path = Path(__file__).resolve().parents[2] / 'sys/configs/live/core/dmConfig.config'
        try:
            config = json.loads(config_path.read_text(encoding='utf-8'))
            import psycopg2
            conn = psycopg2.connect(host='127.0.0.1', port=port,
                                    dbname=config['pg_dbName'], user=config['pg_user'],
                                    password=config['pg_password'], connect_timeout=5,
                                    options='-c default_transaction_read_only=on -c statement_timeout=10000')
        except Exception as exc:
            # Exception text can contain connection parameters; do not print it.
            raise self.failureException(f'로컬 DB 설정/연결 실패 ({type(exc).__name__}); 자격증명 출력 생략') from None
        problems = []
        self._content_activity = {}
        print(f'\n수집 스냅샷 UTC={utc(now)} 범위=[{utc(start)}, {utc(end)}) BTCUSDT')
        print(f'60초 집계; 종료 처리 유예={TAIL_ALLOWANCE}s; 성숙 구간={len(expected)}, '
              f'유예 구간={exact_ranges(pending)}')
        print(f'시작 부분구간={utc(start - start % INTERVAL) if start % INTERVAL else "-"}; '
              f'끝 진행구간={utc(closed_end) if end % INTERVAL else "-"}')
        print('주의: DB time=t_open입니다. 행 수는 저장된 구간 수이며 이번 실행의 신규 수신량을 증명하지 않습니다.')
        print('metric은 5분 원본을 1분으로 재사용합니다. 원본 5분값 갱신 여부는 이 검사의 범위 밖입니다.')
        try:
            conn.set_session(readonly=True, isolation_level='REPEATABLE READ')
            with conn.cursor() as cur:
                for table, source_col in TABLES.items():
                    # Fixed allowlisted identifiers; bounded time predicate permits
                    # Timescale chunk pruning and the (symbol,time) index.
                    cur.execute(f'SELECT t_open, t_close, {source_col}, time FROM {table} '
                                'WHERE symbol=%s AND time >= %s AND time < %s ORDER BY time',
                                ('BTCUSDT', lower, upper))
                    rows = cur.fetchall()
                    counts = Counter(row[2] for row in rows)
                    valid = {a for a, b, source, stamp in rows
                             if a is not None and a % INTERVAL == 0
                             and b == a + INTERVAL - 1 and source in (0, 3)
                             and stamp.timestamp() == a}
                    bad = [a for a, b, source, stamp in rows
                           if a not in valid]
                    missing = expected - valid
                    print(f'{table}: rows={len(rows)} streamed={counts[3]} fetched={counts[0]} '
                          f'other_source={dict((k, v) for k, v in counts.items() if k not in (0, 3))} '
                          f'first={utc(rows[0][0]) if rows and rows[0][0] is not None else "-"} '
                          f'last={utc(rows[-1][0]) if rows and rows[-1][0] is not None else "-"} '
                          f'missing={len(missing)} [{exact_ranges(missing)}] '
                          f'pending_missing=[{exact_ranges(pending - valid)}] invalid={bad}')
                    if missing or bad:
                        problems.append(f'{table}: 누락 {len(missing)}, 비정상 {len(bad)}')
                    if os.environ.get('ATM_COLLECTION_CONTENT') == '1':
                        problems.extend(self._check_content(cur, table, expected))
                    # Event-time based other-symbol check, not insert-time proof.
                    cur.execute(f'SELECT symbol, count(*), min(t_open), max(t_open) FROM {table} '
                                'WHERE time >= %s AND time < %s AND symbol <> %s '
                                'GROUP BY symbol ORDER BY symbol',
                                (datetime.fromtimestamp(start, timezone.utc), upper, 'BTCUSDT'))
                    other = cur.fetchall()
                    print(f'{table}: 시작 이후 다른 심볼(이벤트 시각 기준)={other or "-"}')
                    if other:
                        problems.append(f'{table}: 다른 심볼 저장 관측')
                if os.environ.get('ATM_COLLECTION_CONTENT') == '1':
                    self._compare_activity()
        except Exception as exc:
            raise self.failureException(f'읽기 전용 조회 실패 ({type(exc).__name__}); 연결 세부정보 출력 생략') from None
        finally:
            conn.close()
        self.assertFalse(problems, '; '.join(problems))
        if not expected:
            self.skipTest('초기 시작/종료 유예: 아직 검증할 성숙한 완전 구간이 없습니다.')
        print('판정: 네 자료형 각각의 성숙한 완전 UTC 구간 연속성 확인 완료')
