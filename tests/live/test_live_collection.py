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
    def test_optional_original_trade_diagnostic(self):
        """Original three minutes, using public access only and bounded memory."""
        if os.environ.get('ATM_DIAG_TRADE_ORIGINAL') != '1':
            return
        import csv
        import hashlib
        import io
        import zipfile
        import requests
        from decimal import Decimal
        from bisect import bisect_left, bisect_right
        targets = (1797062520, 1797062580, 1797063180)
        archiveOnly = os.environ.get('ATM_ORIGINAL_ARCHIVE_ONLY') == '1'
        archiveAggregate = None
        archiveAvailability = '미확인'
        archiveFailed = False
        archiveResults = {}
        rawPayloads, aggPayloads = {}, {}
        rawDuplicates, rawConflicts, aggDuplicates, aggConflicts = (Counter() for _ in range(4))

        def track_duplicate(identifier, payload, timestamp, payloads, duplicates, conflicts, timeIndex):
            """Count before dictionary overwrite, including affected retained context."""
            previous = payloads.get(identifier)
            if previous is not None:
                oldTimestamp = int(previous[timeIndex])
                for tick in targets:
                    if any(tick*1000-60000 <= value < (tick+60)*1000+60000
                           for value in (oldTimestamp, timestamp)):
                        duplicates[tick] += 1
                        if previous != payload:
                            conflicts[tick] += 1
            payloads[identifier] = payload
        budget, last_finished = 32, None
        source, archived = None, {}
        session = requests.Session()
        session.trust_env = False
        session.auth = None
        session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))

        def request(url, params=None, head=False, cap=None, allowed=()):
            nonlocal budget, last_finished
            if not budget:
                raise self.failureException('기존분 진단: 32요청 상한; 추가 요청 중단')
            if last_finished is not None:
                time.sleep(max(0, 1.1 - (time.monotonic() - last_finished)))
            budget -= 1
            try:
                with session.request('HEAD' if head else 'GET', url, params=params,
                                     timeout=(5, 30 if cap else 10), stream=True,
                                     allow_redirects=False) as response:
                    status = response.status_code
                    if status in allowed:
                        return status, None
                    if not 200 <= status < 300:
                        raise self.failureException(f'기존분 진단 HTTP={status}; 전체 요청 중단')
                    if head:
                        size = int(response.headers.get('Content-Length', 0))
                        if size > 200 * 1024 * 1024:
                            raise self.failureException('공개ZIP 압축200MiB 상한 초과; 중단')
                        return status, None
                    if cap is None:
                        result = response.json()
                        if not isinstance(result, list):
                            raise self.failureException('기존분 공개 응답 형식 오류; 중단')
                        return status, result
                    output = io.BytesIO()
                    for chunk in response.iter_content(1024 * 1024):
                        if output.tell() + len(chunk) > cap:
                            raise self.failureException('공개자료 크기 상한 초과; 중단')
                        output.write(chunk)
                    output.seek(0)
                    return status, output
            finally:
                last_finished = time.monotonic()

        def rest(endpoint, params, allowed=()):
            if archiveOnly and endpoint == 'historicalTrades':
                raise self.failureException('archive-only: historicalTrades 호출 금지')
            return request('https://fapi.binance.com/fapi/v1/' + endpoint,
                           {'symbol': 'BTCUSDT', **params}, allowed=allowed)

        print('\n기존08:02/03/13 UTC 공개 raw 증거 진단: 최대32요청/무인증/무우회', flush=True)
        try:
            url = ('https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/'
                   'daily/trades/BTCUSDT/BTCUSDT-trades-2026-12-12.zip')
            listed = {}
            if archiveOnly:
                import xml.etree.ElementTree as ET
                namespace = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
                listingURL = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/'
                for kind in ('trades', 'aggTrades', 'bookDepth', 'metrics'):
                    prefix = f'data/futures/um/daily/{kind}/BTCUSDT/BTCUSDT-{kind}-2026-12'
                    _, listing = request(listingURL, params={'prefix': prefix, 'marker': '', 'max-keys': 1000},
                                         cap=256*1024)
                    try:
                        root = ET.fromstring(listing.getvalue())
                    finally:
                        listing.close()
                    truncated = root.find('s3:IsTruncated', namespace)
                    if truncated is not None and truncated.text and truncated.text.lower() == 'true':
                        raise self.failureException('월별S3목록 잘림: 단일GET만허용하므로 공개여부 미확정·중단')
                    objects = {}
                    for item in root.findall('s3:Contents', namespace):
                        key = item.findtext('s3:Key', default='', namespaces=namespace)
                        if not key.startswith(prefix) or not key.endswith('.zip'):
                            continue
                        modified = item.findtext('s3:LastModified', default='', namespaces=namespace)
                        size = int(item.findtext('s3:Size', default='-1', namespaces=namespace))
                        modifiedUTC = datetime.fromisoformat(modified.replace('Z', '+00:00')).astimezone(timezone.utc)
                        self.assertGreaterEqual(size, 0, 'S3 size 형식 오류')
                        objects[key] = (modifiedUTC, size)
                    listed[kind] = objects
                    newest = max(objects, default=None)
                    print(f'공개S3 월목록 kind={kind} month=2026-12 ZIP수={len(objects)} '
                          f'최신공개일={newest[-14:-4] if newest else None} '
                          f'최신key={newest} '
                          f'LastModified_UTC={objects[newest][0].isoformat() if newest else None} '
                          f'bytes={objects[newest][1] if newest else None}', flush=True)
                tradeKey = 'data/futures/um/daily/trades/BTCUSDT/BTCUSDT-trades-2026-12-12.zip'
                if tradeKey not in listed['trades']:
                    archiveAvailability = '미공개'
                    print('12-12 trades ZIP 미공개: 월목록4GET만으로 종료; historicalTrades/다른 raw 우회 없음.', flush=True)
                    return
                if listed['trades'][tradeKey][1] > 200*1024*1024:
                    raise self.failureException('공개trades ZIP 압축200MiB 상한 초과; 중단')
                status = 200
                archiveAvailability = '공개'
                print(f'12-12 trades ZIP 목록확인 LastModified_UTC={listed["trades"][tradeKey][0].isoformat()} '
                      f'bytes={listed["trades"][tradeKey][1]}; historicalTrades 금지', flush=True)
            else:
                status, _ = request(url, head=True, allowed=(404,))
                print(f'당일 trades ZIP HEAD HTTP={status}', flush=True)
            if status == 200:
                _, checksum_data = request(url + '.CHECKSUM', cap=4096)
                checksum = checksum_data.getvalue().decode('ascii').split()[0]
                if len(checksum) != 64 or any(c not in '0123456789abcdefABCDEF' for c in checksum):
                    raise self.failureException('CHECKSUM 형식 오류; 중단')
                _, data = request(url, cap=200 * 1024 * 1024)
                if hashlib.sha256(data.getbuffer()).hexdigest().lower() != checksum.lower():
                    raise self.failureException('기존분 ZIP SHA256 불일치; 중단')
                with zipfile.ZipFile(data) as archive:
                    entries = [entry for entry in archive.infolist() if not entry.is_dir()]
                    if (len(entries) != 1 or not entries[0].filename.lower().endswith('.csv')
                            or entries[0].file_size > 1536 * 1024 * 1024):
                        raise self.failureException('ZIP CSV/해제1.5GiB 상한 위반; 중단')
                    with archive.open(entries[0]) as stream:
                        for row in csv.reader(io.TextIOWrapper(stream, encoding='utf-8-sig', newline='')):
                            if not row or not row[0].isdigit():
                                continue
                            timestamp = int(row[4])
                            if (any(t * 1000 - 60000 <= timestamp < (t + 60) * 1000 + 60000 for t in targets)
                                    or archiveOnly and int(row[0]) in rawPayloads):
                                if archiveOnly:
                                    track_duplicate(int(row[0]), tuple(row), timestamp, rawPayloads,
                                                    rawDuplicates, rawConflicts, 4)
                                archived[int(row[0])] = (Decimal(row[2]), timestamp)
                                if archiveOnly and len(archived) > 250000:
                                    raise self.failureException('raw문맥250000행 메모리상한 초과; 중단')
                data.close()
                source = 'SHA256검증된당일trades아카이브'
                print(f'공개ZIP 검증/CSV순회 완료; 대상±1분 raw문맥행={len(archived)}', flush=True)
            else:
                # Exactly one unauthenticated access probe; no credential or
                # alternative-host fallback when access requires authentication.
                status, probe = rest('historicalTrades', {'limit': 1}, allowed=(401, 403))
                print(f'당일ZIP미공개; historicalTrades 무인증 접근 HTTP={status}', flush=True)
                if status in (401, 403):
                    print('공개 raw 접근 불가: 인증 요청/우회 없이 즉시 종료. 기존3분 개별체결 원인 미확정.', flush=True)
                    return
                if not probe or not all(key in probe[0] for key in ('id', 'qty', 'time')):
                    raise self.failureException('historicalTrades 공개 probe 형식 오류; 중단')
                source = '무인증historicalTrades'
            if archiveOnly:
                aggregateKey = 'data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2026-12-12.zip'
                if aggregateKey in listed['aggTrades']:
                    if listed['aggTrades'][aggregateKey][1] > 200*1024*1024:
                        raise self.failureException('공개aggTrades ZIP 압축200MiB 상한 초과; 중단')
                    aggregateURL = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/'+aggregateKey
                    _, checksumData = request(aggregateURL+'.CHECKSUM', cap=4096)
                    checksum = checksumData.getvalue().decode('ascii').split()[0]
                    checksumData.close()
                    if len(checksum) != 64 or any(c not in '0123456789abcdefABCDEF' for c in checksum):
                        raise self.failureException('agg CHECKSUM 형식 오류; 중단')
                    _, data = request(aggregateURL, cap=200*1024*1024)
                    try:
                        if hashlib.sha256(data.getbuffer()).hexdigest().lower() != checksum.lower():
                            raise self.failureException('agg ZIP SHA256 불일치; 중단')
                        archiveAggregate = {}
                        with zipfile.ZipFile(data) as archive:
                            entries = [entry for entry in archive.infolist() if not entry.is_dir()]
                            if (len(entries) != 1 or not entries[0].filename.lower().endswith('.csv')
                                    or entries[0].file_size > 1536*1024*1024):
                                raise self.failureException('agg ZIP CSV/해제1.5GiB 상한 위반; 중단')
                            with archive.open(entries[0]) as stream:
                                for row in csv.reader(io.TextIOWrapper(stream, encoding='utf-8-sig', newline='')):
                                    if not row or not row[0].isdigit():
                                        continue
                                    timestamp = int(row[5])
                                    if (any(t*1000-60000 <= timestamp < (t+60)*1000+60000 for t in targets)
                                            or int(row[0]) in aggPayloads):
                                        track_duplicate(int(row[0]), tuple(row), timestamp, aggPayloads,
                                                        aggDuplicates, aggConflicts, 5)
                                        archiveAggregate[int(row[0])] = {
                                            'a': int(row[0]), 'q': row[2], 'f': int(row[3]),
                                            'l': int(row[4]), 'T': timestamp}
                                        if len(archiveAggregate) > 250000:
                                            raise self.failureException('agg문맥250000행 메모리상한 초과; 중단')
                        print(f'aggTrades ZIP 순차SHA256/CSV검증 완료; 문맥행={len(archiveAggregate)}; '
                              '해당3분 aggTrades REST 대신 재사용', flush=True)
                    finally:
                        data.close()
                else:
                    print('12-12 aggTrades ZIP 미공개: 기존 공개aggTrades REST 상한 내 대조만 사용; '
                          'historicalTrades는 호출하지 않습니다.', flush=True)
            _, candle_rows = rest('klines', {'interval': '1m', 'startTime': targets[0] * 1000,
                                            'endTime': (targets[-1] + 60) * 1000 - 1, 'limit': 500})
            candles = {int(row[0]) // 1000: row for row in candle_rows}
            for tick in targets:
                begin, end = tick * 1000, (tick + 60) * 1000
                aggregate = {}
                params = {'startTime': begin - 1000, 'endTime': end + 999, 'limit': 1000}
                after = False
                if archiveAggregate is not None:
                    aggregate = {key: row for key, row in archiveAggregate.items()
                                 if begin-1000 <= int(row['T']) < end+1000}
                    after = any(int(row['T']) >= end for row in aggregate.values())
                else:
                    for _ in range(4):
                        if not budget:
                            break
                        _, page = rest('aggTrades', params)
                        if not page:
                            break
                        aggregate.update((int(row['a']), row) for row in page)
                        if any(int(row['T']) >= end for row in page):
                            after = True
                            break
                        if len(page) < 1000:
                            break
                        next_id = max(int(row['a']) for row in page) + 1
                        if 'fromId' in params and next_id <= params['fromId']:
                            raise self.failureException('agg ID페이지 진행 없음; 중단')
                        params = {'fromId': next_id, 'limit': 1000}
                rows = [aggregate[key] for key in sorted(aggregate)]
                selected = [row for row in rows if begin <= int(row['T']) < end]
                context = [row for row in rows if begin - 1000 <= int(row['T']) < end + 1000]
                if not context:
                    if archiveOnly:
                        archiveResults[tick] = (False, '대상 agg 문맥 없음/부분취득')
                    print(f'{utc(tick)} agg자료 없음/요청상한: 원인 미확정', flush=True)
                    continue
                raw = {key: value for key, value in archived.items()
                       if begin - 60000 <= value[1] < end + 60000}
                full_raw = source == 'SHA256검증된당일trades아카이브'
                if not full_raw:
                    lower = min(int(row['f']) for row in context)
                    upper = max(int(row['l']) for row in context)
                    next_id = lower
                    for _ in range(11):
                        if not budget:
                            break
                        _, page = rest('historicalTrades', {'fromId': next_id, 'limit': 1000})
                        if not page:
                            break
                        raw.update((int(row['id']), (Decimal(row['qty']), int(row['time']))) for row in page)
                        last_id = max(int(row['id']) for row in page)
                        if last_id >= upper:
                            full_raw = True
                            break
                        if last_id < next_id:
                            raise self.failureException('raw ID페이지 진행 없음; 중단')
                        next_id = last_id + 1
                ids = sorted(raw)
                minute = [key for key in ids if begin <= raw[key][1] < end]
                evidence, crossing, quantity_diff = [], [], []
                uncoveredRanges = []
                for row in context:
                    first_id, last_id = int(row['f']), int(row['l'])
                    members = ids[bisect_left(ids, first_id):bisect_right(ids, last_id)]
                    covered = full_raw and (source == '무인증historicalTrades' or
                                             bool(ids and ids[0] <= first_id <= last_id <= ids[-1]))
                    if covered:
                        gaps, cursor = [], first_id
                        for key in members:
                            if cursor < key:
                                gaps.append((cursor, key - 1))
                            cursor = key + 1
                        if cursor <= last_id:
                            gaps.append((cursor, last_id))
                        if gaps:
                            evidence.append((row['a'], first_id, last_id, row['T'], gaps))
                        total = sum((raw[key][0] for key in members), Decimal(0))
                        if total != Decimal(row['q']):
                            quantity_diff.append((row['a'], str(Decimal(row['q']) - total)))
                    elif archiveOnly:
                        uncoveredRanges.append((row['a'], first_id, last_id))
                    times = [raw[key][1] for key in members]
                    if times and (min(times) < begin <= max(times) or min(times) < end <= max(times)):
                        crossing.append((row['a'], first_id, last_id, row['T'], min(times), max(times)))
                candle = candles.get(tick)
                if archiveOnly:
                    prior = {targets[0]: (1735, Decimal('46.500')),
                             targets[1]: (1080, Decimal('36.246')),
                             targets[2]: (9642, Decimal('1415.703'))}[tick]
                    print(f'{utc(tick)} 이전분봉참조(n,v)={prior} '
                          f'현재공개candle={(candle[8], candle[5]) if candle else None} '
                          f'이전참조와candle일치='
                          f'{(int(candle[8]), Decimal(candle[5])) == prior if candle else "미확정"} '
                          f'이전참조와raw일치='
                          f'{(len(minute), sum((raw[key][0] for key in minute), Decimal(0))) == prior}', flush=True)
                raw_qty = sum((raw[key][0] for key in minute), Decimal(0))
                agg_qty = sum((Decimal(row['q']) for row in selected), Decimal(0))
                agg_count = sum(int(row['l']) - int(row['f']) + 1 for row in selected)
                gaps = [(a['a'], b['a']) for a, b in zip(rows, rows[1:]) if int(b['a']) != int(a['a']) + 1]
                raw_gaps = [(a + 1, b - 1) for a, b in zip(minute, minute[1:]) if b != a + 1]
                if archiveOnly:
                    overlaps = [(a['a'], a['f'], a['l'], b['a'], b['f'], b['l'])
                                for a, b in zip(rows, rows[1:])
                                if int(b['f']) <= int(a['l']) and int(a['f']) <= int(b['l'])]
                    invalidRanges = [(row['a'], row['f'], row['l']) for row in rows
                                     if int(row['f']) > int(row['l'])]
                    blockers = []
                    if archiveAggregate is None:
                        blockers.append('해당일 agg ZIP 미확보/REST 부분취득 가능')
                    if not minute or not selected:
                        blockers.append('해당분 raw/agg 행 미확보')
                    if not candle:
                        blockers.append('candle 미확보')
                    if uncoveredRanges:
                        blockers.append('agg ID범위 raw 문맥 부분취득')
                    if rawDuplicates[tick] or aggDuplicates[tick]:
                        blockers.append('원본 동일ID 중복 발견')
                    if rawConflicts[tick] or aggConflicts[tick]:
                        blockers.append('상이 payload ID충돌')
                    if invalidRanges:
                        blockers.append('유효하지 않은 agg f/l 범위')
                    agrees = bool(candle and int(candle[8]) == len(minute) == agg_count
                                  and Decimal(candle[5]) == raw_qty == agg_qty
                                  and not evidence and not crossing and not quantity_diff
                                  and not raw_gaps and not gaps and not overlaps)
                    complete = not blockers
                    verdict = ('대조완료·일치' if agrees else '대조완료·차이관측') if complete else '미완료'
                    archiveResults[tick] = (complete, verdict if complete else '; '.join(blockers))
                    print(f'archive-only UTC분판정={utc(tick)} 판정={verdict} '
                          f'raw동일ID중복={rawDuplicates[tick]} raw상이payload충돌={rawConflicts[tick]} '
                          f'agg동일ID중복={aggDuplicates[tick]} agg상이payload충돌={aggConflicts[tick]} '
                          f'인접agg범위겹침={overlaps} invalid_f_l={invalidRanges} '
                          f'부분raw문맥ID범위={uncoveredRanges} blockers={blockers}; '
                          '중복/충돌은 해당UTC분±1분 원본문맥 기준, 충돌은 중복의 부분집합', flush=True)
                minute_complete = full_raw and (source == 'SHA256검증된당일trades아카이브' or
                                                (any(int(r['T']) < begin for r in rows) and after and not gaps))
                print(f'{utc(tick)} source={source} raw범위취득={full_raw} '
                      f'agg앞뒤경계={any(int(r["T"]) < begin for r in rows)}/{after} aggID불연속={gaps} '
                      f'candle(n,v)={(candle[8], candle[5]) if candle else None} '
                      f'raw(고유ID수,q)=({len(minute)},{raw_qty}) agg(span수,q)=({agg_count},{agg_qty}) '
                      f'rawID범위={(minute[0], minute[-1]) if minute else None} '
                      f'raw분내ID불연속={raw_gaps} '
                      f'candle수=raw수={int(candle[8]) == len(minute) if candle and minute_complete else "미확정"}', flush=True)
                print(f'  agg범위내raw누락(a,f,l,T,ID범위)={evidence} '
                      f'경계걸침={crossing} 개별q합과aggq차이={quantity_diff}', flush=True)
                print('  미재현/취득불완전은 누락 없음의 증거가 아닙니다. 사후 REST/아카이브와 당시 stream 증거를 구분합니다.', flush=True)
        except self.failureException:
            if archiveOnly:
                archiveFailed = True
            raise
        except Exception as exc:
            if archiveOnly:
                archiveFailed = True
            raise self.failureException(f'기존분 공개 진단 실패 ({type(exc).__name__}); 추가 요청 중단') from None
        finally:
            session.close()
            if archiveOnly:
                for tick in targets:
                    done, verdict = archiveResults.get(tick, (False, f'공개상태={archiveAvailability}; 대조 미도달/중단'))
                    print(f'archive-only 최종UTC분={utc(tick)} 대조완료={done} 판정={verdict} '
                          f'raw중복={rawDuplicates[tick]} raw충돌={rawConflicts[tick]} '
                          f'agg중복={aggDuplicates[tick]} agg충돌={aggConflicts[tick]}', flush=True)
                allDone = not archiveFailed and all(archiveResults.get(tick, (False,))[0] for tick in targets)
                print(f'archive-only 전체3분대조완료={allDone} '
                      f'완료분수={sum(archiveResults.get(tick, (False,))[0] for tick in targets)}/3 '
                      f'원본공개상태={archiveAvailability} 전체중단오류={archiveFailed}; '
                      '미공개/부분취득/중복/충돌/미도달 분은 완료로 판정하지 않습니다.', flush=True)
            print(f'기존분 공개 진단 종료: 요청={32 - budget}/32; 키/인증/프록시/임시파일 사용 없음', flush=True)

    def test_optional_archive_count_diagnostic(self):
        if os.environ.get('ATM_DIAG_ARCHIVE_COUNT') != '1':
            return
        import csv
        import hashlib
        import io
        import zipfile
        from bisect import bisect_left, bisect_right
        from decimal import Decimal
        import requests
        date = os.environ.get('ATM_COUNT_DATE', '2026-12-06')
        try:
            day = datetime.strptime(date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
            port = int(os.environ['ATM_COLLECTION_PORT'])
            if not 1 <= port <= 65535:
                raise ValueError()
            config = json.loads((Path(__file__).resolve().parents[2] /
                                 'sys/configs/live/core/dmConfig.config').read_text(encoding='utf-8'))
            import psycopg2
            conn = psycopg2.connect(host='127.0.0.1', port=port,
                                    dbname=config['pg_dbName'], user=config['pg_user'],
                                    password=config['pg_password'], connect_timeout=5,
                                    options='-c default_transaction_read_only=on -c statement_timeout=10000')
        except Exception as exc:
            raise self.failureException(f'아카이브 진단 날짜/로컬설정 실패 ({type(exc).__name__})') from None
        try:
            conn.set_session(readonly=True, autocommit=True)
            with conn.cursor() as cur:
                cur.execute('SELECT k.t_open, k.ntrades, k.v, '
                            'a.ntrades_buy+a.ntrades_sell, a.quantity_buy+a.quantity_sell '
                            'FROM klines k JOIN aggtrades a ON a.symbol=k.symbol AND a.time=k.time '
                            'WHERE k.symbol=%s AND k.time >= %s AND k.time < %s '
                            'AND a.time >= %s AND a.time < %s AND k.ktype=0 AND a.attype=0 ORDER BY k.time',
                            ('BTCUSDT', day, datetime.fromtimestamp(day.timestamp() + 86400, timezone.utc),
                             day, datetime.fromtimestamp(day.timestamp() + 86400, timezone.utc)))
                common = cur.fetchall()
        except Exception as exc:
            raise self.failureException(f'아카이브 진단 DB조회 실패 ({type(exc).__name__})') from None
        finally:
            conn.close()
        samples = [row for row in common if all(v is not None for v in row)
                   and row[1] - row[3] == -1
                   and math.isclose(row[2], row[4], rel_tol=0, abs_tol=1e-8)]
        print(f'\n일별 count 진단 {date}: source0 공통={len(common)}/1440 '
              f'Kline-agg=-1/거래량동일(절대오차1e-8)={len(samples)}분 '
              f'전체해당분=[{exact_ranges(row[0] for row in samples)}]', flush=True)
        if not samples:
            print('대상 없음: 공개 다운로드하지 않습니다.', flush=True)
            return
        samples = samples[:20]
        targets = {row[0]: row for row in samples}
        raw, aggregate = {}, []
        last_finished = None
        session = requests.Session()
        session.trust_env = False
        session.auth = None
        session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))

        def download(url, cap):
            nonlocal last_finished
            if last_finished is not None:
                time.sleep(max(0, 1.1 - (time.monotonic() - last_finished)))
            output = io.BytesIO()
            try:
                with session.get(url, timeout=(5, 30), allow_redirects=False, stream=True) as response:
                    if not 200 <= response.status_code < 300:
                        raise self.failureException(f'아카이브 HTTP={response.status_code}; 전체 중단')
                    for chunk in response.iter_content(1024 * 1024):
                        if output.tell() + len(chunk) > cap:
                            raise self.failureException('아카이브 다운로드 크기 제한 초과; 전체 중단')
                        output.write(chunk)
            finally:
                last_finished = time.monotonic()
            output.seek(0)
            return output

        def relevant(timestamp):
            minute = timestamp // 60000 * 60
            return (minute in targets or (timestamp % 60000 >= 59000 and minute + 60 in targets)
                    or (timestamp % 60000 < 1000 and minute - 60 in targets))

        try:
            for kind in ('trades', 'aggTrades'):
                name = f'BTCUSDT-{kind}-{date}.zip'
                url = f'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/daily/{kind}/BTCUSDT/{name}'
                checksum = download(url + '.CHECKSUM', 4096).getvalue().decode('ascii').split()[0]
                if len(checksum) != 64 or any(c not in '0123456789abcdefABCDEF' for c in checksum):
                    raise self.failureException('CHECKSUM 형식 오류; 전체 중단')
                data = download(url, 200 * 1024 * 1024)
                if hashlib.sha256(data.getbuffer()).hexdigest().lower() != checksum.lower():
                    raise self.failureException('ZIP SHA256 불일치; 전체 중단')
                with zipfile.ZipFile(data) as archive:
                    entries = [entry for entry in archive.infolist() if not entry.is_dir()]
                    if (len(entries) != 1 or not entries[0].filename.lower().endswith('.csv')
                            or entries[0].file_size > 1536 * 1024 * 1024):
                        raise self.failureException('ZIP CSV/해제1.5GB 제한 위반; 전체 중단')
                    with archive.open(entries[0]) as stream:
                        for row in csv.reader(io.TextIOWrapper(stream, encoding='utf-8-sig', newline='')):
                            if not row or not row[0].isdigit():
                                continue  # Archive header.
                            timestamp = int(row[4] if kind == 'trades' else row[5])
                            if relevant(timestamp):
                                if kind == 'trades':
                                    raw[int(row[0])] = (Decimal(row[2]), timestamp)
                                else:
                                    aggregate.append((int(row[0]), Decimal(row[2]), int(row[3]), int(row[4]), timestamp))
                print(f'{kind}: SHA256검증 완료, 압축bytes={data.getbuffer().nbytes}, '
                      f'CSVbytes={entries[0].file_size}', flush=True)
                data.close()
        except self.failureException:
            raise
        except Exception as exc:
            raise self.failureException(f'아카이브 진단 실패 ({type(exc).__name__}); 상세정보 생략') from None
        finally:
            session.close()
        ids = sorted(raw)
        classifications = Counter()
        examples = []
        for tick, dbrow in targets.items():
            minute_ids = [key for key in ids if tick * 1000 <= raw[key][1] < (tick + 60) * 1000]
            context_ids = [key for key in ids if tick * 1000 - 1000 <= raw[key][1] < (tick + 60) * 1000 + 1000]
            minute_agg = [row for row in aggregate if tick * 1000 <= row[4] < (tick + 60) * 1000]
            missing, crossing, quantities = [], [], []
            for aid, qty, first_id, last_id, timestamp in minute_agg:
                members = context_ids[bisect_left(context_ids, first_id):bisect_right(context_ids, last_id)]
                covered = bool(context_ids and context_ids[0] <= first_id <= last_id <= context_ids[-1])
                if covered:
                    cursor = first_id
                    gaps = []
                    for key in members:
                        if cursor < key:
                            gaps.append((cursor, key - 1))
                        cursor = key + 1
                    if cursor <= last_id:
                        gaps.append((cursor, last_id))
                    if gaps:
                        missing.append((aid, first_id, last_id, gaps, timestamp))
                    total = sum((raw[key][0] for key in members), Decimal(0))
                    if total != qty:
                        quantities.append((aid, str(qty - total)))
                times = [raw[key][1] for key in members]
                if times and (min(times) < tick * 1000 or max(times) >= (tick + 60) * 1000):
                    crossing.append((aid, first_id, last_id, timestamp, min(times), max(times)))
            raw_qty = sum((raw[key][0] for key in minute_ids), Decimal(0))
            agg_qty = sum((row[1] for row in minute_agg), Decimal(0))
            agg_count = sum(row[3] - row[2] + 1 for row in minute_agg)
            labels = []
            if missing:
                labels.append('agg범위내rawID누락')
            if crossing:
                labels.append('분경계걸침')
            if quantities:
                labels.append('agg수량불일치')
            if len(minute_ids) != dbrow[1]:
                labels.append('candle/raw수불일치')
            if agg_count != dbrow[3]:
                labels.append('DB/archiveagg수불일치')
            classifications.update(labels or ['위증거로미설명'])
            if len(examples) < 3:
                examples.append((tick, len(minute_ids), dbrow[1], agg_count, str(raw_qty), str(agg_qty),
                                 missing, crossing, quantities, labels))
        print(f'집중표본={len(targets)}분 (선별순 첫20분) 원인별증거분수={dict(classifications)}', flush=True)
        for example in examples:
            print(f'  예시 UTC={utc(example[0])} '
                  f'(raw수,candle수,aggspan합,rawq,aggq,누락(a,f,l,ID범위,T),경계,수량차이,분류)={example[1:]}', flush=True)
        print('한계: 이 날짜의 공개 아카이브 증거이며 기존17시3분의 직접 증거는 아닙니다. '
              '누락은 선택 분±1초 raw문맥이 범위 양끝을 덮을 때만 계산하며 분류는 복수 집계됩니다.', flush=True)

    def test_optional_raw_trade_diagnostic(self):
        """Overlapping recent public trades in memory; no account/historical API."""
        if os.environ.get('ATM_DIAG_RAW_RECHECK') == '1':
            import requests
            start = int(datetime(2026, 12, 12, 12, 18, tzinfo=timezone.utc).timestamp())
            end = int(datetime(2026, 12, 12, 12, 34, tzinfo=timezone.utc).timestamp())
            try:
                with requests.Session() as session:
                    session.trust_env = False
                    session.auth = None
                    session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
                    with session.get('https://fapi.binance.com/fapi/v1/klines',
                                     params={'symbol': 'BTCUSDT', 'interval': '1m',
                                             'startTime': start * 1000, 'endTime': end * 1000 - 1,
                                             'limit': 100}, timeout=(5, 10), allow_redirects=False) as response:
                        if not 200 <= response.status_code < 300:
                            raise self.failureException(f'봉 사후확인 HTTP={response.status_code}; 중단')
                        rows = response.json()
                        if not isinstance(rows, list):
                            raise self.failureException('봉 사후확인 응답 형식 오류')
                        for row in rows:
                            tick = int(row[0]) // 1000
                            if start <= tick < end:
                                print(f'{utc(tick)} n={row[8]} v={row[5]}', flush=True)
            except self.failureException:
                raise
            except Exception as exc:
                raise self.failureException(f'봉 사후확인 실패 ({type(exc).__name__}); 상세정보 생략') from None
            return
        if os.environ.get('ATM_DIAG_RAW') != '1':
            return
        import requests
        from decimal import Decimal
        from bisect import bisect_left, bisect_right
        started = time.monotonic()
        deadline = started + 900
        budget, mismatches, complete = 130, 0, 0
        last_finished = None
        segment, previous, examined = {}, set(), set()
        overlap_counts, disjoint_pages = [], 0
        failure = None
        session = requests.Session()
        session.trust_env = False
        session.auth = None
        session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))

        def get(endpoint, params):
            nonlocal budget, last_finished
            if budget <= 0 or time.monotonic() >= deadline:
                return None
            if last_finished is not None:
                time.sleep(max(0, 1.1 - (time.monotonic() - last_finished)))
            if time.monotonic() >= deadline:
                return None
            budget -= 1
            try:
                with session.get('https://fapi.binance.com/fapi/v1/' + endpoint,
                                 params={'symbol': 'BTCUSDT', **params},
                                 timeout=(5, 10), allow_redirects=False) as response:
                    if not 200 <= response.status_code < 300:
                        raise self.failureException(f'HTTP={response.status_code}; 전체 요청 중단')
                    result = response.json()
                    if not isinstance(result, list):
                        raise self.failureException('응답 형식 오류; 전체 요청 중단')
                    return result
            finally:
                last_finished = time.monotonic()

        def aggregate_evidence(tick, raw):
            begin, end = tick * 1000, (tick + 60) * 1000
            aggregate = {}
            params = {'startTime': begin - 1000, 'endTime': end + 999, 'limit': 1000}
            seen_after = False
            calls = 0
            for _ in range(6):
                page = get('aggTrades', params)
                if page is None:
                    break
                calls += 1
                if not page:
                    break
                aggregate.update((int(row['a']), row) for row in page)
                if any(int(row['T']) >= end for row in page):
                    seen_after = True
                    break
                if len(page) < 1000:
                    break
                next_id = max(int(row['a']) for row in page) + 1
                if 'fromId' in params and next_id <= params['fromId']:
                    raise self.failureException('aggTrade 페이지 ID 진행 없음; 전체 요청 중단')
                params = {'fromId': next_id, 'limit': 1000}
            ordered = [aggregate[key] for key in sorted(aggregate)]
            selected = [row for row in ordered if begin <= int(row['T']) < end]
            context = [row for row in ordered if begin - 1000 <= int(row['T']) <= end + 999]
            before = any(int(row['T']) < begin for row in context)
            id_gaps = [(int(a['a']), int(b['a'])) for a, b in zip(ordered, ordered[1:])
                       if int(b['a']) != int(a['a']) + 1]
            raw_ids = sorted(raw)
            missing, crossings, volume_differences = [], [], []
            for row in context:
                first_id, last_id = int(row['f']), int(row['l'])
                members = [raw[key] for key in raw_ids[bisect_left(raw_ids, first_id):bisect_right(raw_ids, last_id)]]
                known = {int(item['id']) for item in members}
                # A range is fully testable only when raw context brackets both
                # endpoints. Otherwise a boundary truncation is not an ID hole.
                covered = bool(raw_ids and raw_ids[0] <= first_id <= last_id <= raw_ids[-1])
                absent = []
                if covered:
                    cursor = first_id
                    for key in sorted(known):
                        if cursor < key:
                            absent.append((cursor, key - 1))
                        cursor = key + 1
                    if cursor <= last_id:
                        absent.append((cursor, last_id))
                if absent:
                    missing.append((row['a'], first_id, last_id, absent))
                times = [int(item['time']) for item in members]
                if times and (min(times) < begin <= max(times) or min(times) < end <= max(times)):
                    crossings.append((row['a'], first_id, last_id, row['T'], min(times), max(times)))
                quantity = sum((Decimal(item['qty']) for item in members), Decimal(0))
                if covered and quantity != Decimal(row['q']):
                    volume_differences.append((row['a'], str(Decimal(row['q']) - quantity)))
            count = sum(int(row['l']) - int(row['f']) + 1 for row in selected)
            quantity = sum((Decimal(row['q']) for row in selected), Decimal(0))
            print(f'  agg진단: 요청={calls}/6 rows={len(selected)} Σ(l-f+1)={count} q={quantity} '
                  f'앞뒤경계={before}/{seen_after} aggID불연속={id_gaps} '
                  f'ID범위={(selected[0]["f"], selected[-1]["l"]) if selected else None}', flush=True)
            print(f'  raw로검증된범위내ID누락={missing} '
                  f'분경계걸침(a,f,l,aggT,raw최소T,raw최대T)={crossings} '
                  f'온전한agg범위의q차이={volume_differences}', flush=True)
            print('  한계: raw 문맥이 agg 범위 양끝을 덮지 않으면 범위 내부 누락을 판정하지 않습니다. '
                  '앞뒤경계/ID연속 미충족 또는 6회 제한에서는 agg 완전취득을 주장하지 않습니다.', flush=True)

        print(f'\nraw 체결 진단 시작 UTC={utc(time.time())}: 최근1000건 약10초 간격, '
              '최대15분/130요청, 불일치3분이면 종료; 공개·무인증·메모리 전용', flush=True)
        try:
            while time.monotonic() < deadline and budget > 0 and mismatches < 3:
                cycle = time.monotonic()
                page = get('trades', {'limit': 1000})
                if page is None:
                    break
                if not page:
                    raise self.failureException('raw trades 빈 응답; 전체 요청 중단')
                current = {int(row['id']): row for row in page}
                overlap = previous & current.keys()
                if previous and not overlap:
                    disjoint_pages += 1
                    print(f'raw 페이지 겹침 없음: 이전문맥 폐기, 해당 분 제외; '
                          f'새ID범위={min(current)}..{max(current)}', flush=True)
                    segment = {}
                elif previous:
                    overlap_counts.append(len(overlap))
                    changed = [key for key in overlap if segment.get(key) != current[key]]
                    if changed:
                        raise self.failureException('동일 raw ID의 응답 내용 변경; 전체 요청 중단')
                segment.update(current)
                previous = set(current)
                first_time = min(int(row['time']) for row in segment.values())
                last_time = max(int(row['time']) for row in segment.values())
                # Strictly earlier context and a trade at/after the exclusive end.
                first_tick = (first_time // 60000 + 1) * 60
                for tick in range(first_tick, last_time // 60000 * 60, 60):
                    if tick in examined:
                        continue
                    examined.add(tick)
                    rows = [row for row in segment.values() if tick * 1000 <= int(row['time']) < (tick + 60) * 1000]
                    if not rows:
                        continue
                    complete += 1
                    ids = sorted(int(row['id']) for row in rows)
                    quantity = sum((Decimal(row['qty']) for row in rows), Decimal(0))
                    candles = get('klines', {'interval': '1m', 'startTime': tick * 1000,
                                             'endTime': (tick + 60) * 1000 - 1, 'limit': 1})
                    if candles is None:
                        break
                    if len(candles) != 1 or int(candles[0][0]) != tick * 1000:
                        raise self.failureException('대상 candle 부재/경계 불일치; 전체 요청 중단')
                    candle = candles[0]
                    difference = (int(candle[8]) != len(ids) or len(ids) != ids[-1] - ids[0] + 1
                                  or Decimal(candle[5]) != quantity)
                    print(f'{utc(tick)} raw완전분: candle_n={candle[8]} raw고유ID={len(ids)} '
                          f'IDspan={ids[-1] - ids[0] + 1} ID범위={ids[0]}..{ids[-1]} '
                          f'시간범위ms={min(int(r["time"]) for r in rows)}..{max(int(r["time"]) for r in rows)} '
                          f'raw_q={quantity} candle_q차이={Decimal(candle[5]) - quantity} '
                          f'불일치={difference}', flush=True)
                    if difference:
                        mismatches += 1
                        aggregate_evidence(tick, segment)
                    if mismatches >= 3:
                        break
                # Keep enough context for the next minute and page-overlap proof.
                keep_after = (last_time // 60000 - 1) * 60000
                segment = {key: row for key, row in segment.items()
                           if int(row['time']) >= keep_after or key in previous}
                pause = min(10 - (time.monotonic() - cycle), deadline - time.monotonic())
                if pause > 0 and mismatches < 3 and budget:
                    time.sleep(pause)
        except Exception as exc:
            failure = str(exc) if isinstance(exc, self.failureException) else type(exc).__name__
            print(f'raw 진단 중단: {failure}; 재시도 없음', flush=True)
        finally:
            session.close()
            print(f'raw 진단 종료: 완전분={complete} 불일치분={mismatches}/3 '
                  f'요청={130 - budget}/130 경과={time.monotonic() - started:.1f}s; '
                  f'겹침검증페이지={len(overlap_counts)} 최소겹침ID={min(overlap_counts) if overlap_counts else None} '
                  f'겹침없어문맥폐기={disjoint_pages}; '
                  '같은 현상의 새 표본이며 과거3분의 직접 증거는 아닙니다.', flush=True)
        if failure:
            raise self.failureException(f'raw 진단 실패: {failure}') from None

    def test_optional_metric_latency_distribution(self):
        """Scheduled, opt-in public observations; no collector or DB access."""
        if os.environ.get('ATM_DIAG_LATENCY') != '1':
            return
        try:
            count = int(os.environ.get('ATM_LATENCY_BUCKETS', '6'))
        except ValueError:
            raise self.failureException('ATM_LATENCY_BUCKETS는 1~12 정수여야 합니다.') from None
        self.assertTrue(1 <= count <= 12, 'ATM_LATENCY_BUCKETS는 1~12여야 합니다.')
        import requests
        first = (int(time.time()) // 300 + 1) * 300
        offsets = (3, 10, 20, 40, 65, 95, 125, 180, 240, 285)
        endpoints = {'openInterestHist': ('sumOpenInterest', 'sumOpenInterestValue'),
                     'globalLongShortAccountRatio': ('longShortRatio',)}
        samples = []
        requests_count = 0
        last_finished = None
        failure = None

        def wait_until(deadline):
            while True:
                remaining = deadline - time.time()
                if remaining <= 0:
                    return
                time.sleep(min(30, remaining))

        print(f'\nmetric 지연 실측 시작 UTC={utc(time.time())} 첫버킷={utc(first)} '
              f'계획표본={count} 관측offset={offsets} 최대요청={count * len(offsets) * 2}', flush=True)
        print('운영 REST_metric과 동일: BTCUSDT/5m, startTime=t*1000, '
              'endTime=(t+299)*1000, limit=500. 확인된 endpoint는 해당 버킷에서 더 요청하지 않습니다.', flush=True)
        try:
            with requests.Session() as session:
                session.trust_env = False
                session.auth = None
                session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
                for tick in range(first, first + count * 300, 300):
                    state = {name: {'last_missing': None, 'first_seen': None, 'requests': 0}
                             for name in endpoints}
                    samples.append((tick, state))
                    params = {'symbol': 'BTCUSDT', 'period': '5m', 'startTime': tick * 1000,
                              'endTime': (tick + 299) * 1000, 'limit': 500}
                    for offset in offsets:
                        if all(value['first_seen'] is not None for value in state.values()):
                            break
                        wait_until(tick + offset)
                        for endpoint, keys in endpoints.items():
                            item = state[endpoint]
                            if item['first_seen'] is not None:
                                continue
                            if last_finished is not None:
                                remaining = 1.05 - (time.monotonic() - last_finished)
                                if remaining > 0:
                                    time.sleep(remaining)
                            sent = time.time()
                            requests_count += 1
                            item['requests'] += 1
                            try:
                                with session.get(f'https://fapi.binance.com/futures/data/{endpoint}',
                                                 params=params, timeout=(5, 10),
                                                 allow_redirects=False) as response:
                                    if not 200 <= response.status_code < 300:
                                        raise self.failureException(f'HTTP={response.status_code}; 전체 요청 즉시 중단')
                                    payload = response.json()
                                    if not isinstance(payload, list):
                                        raise self.failureException('응답 형식 오류; 전체 요청 즉시 중단')
                                    received = time.time()
                            finally:
                                last_finished = time.monotonic()
                            matches = [row for row in payload if isinstance(row, dict)
                                       and row.get('symbol') == 'BTCUSDT'
                                       and row.get('timestamp') == tick * 1000]
                            present = False
                            for row in matches:
                                try:
                                    present |= all(math.isfinite(float(row[key])) for key in keys)
                                except (KeyError, TypeError, ValueError):
                                    pass
                            if present:
                                item['first_seen'] = received - tick
                            else:
                                item['last_missing'] = received - tick
                            print(f'{utc(tick)} {endpoint} 계획=+{offset}s '
                                  f'전송=+{sent - tick:.3f}s 수신UTC={utc(received)} '
                                  f'수신=+{received - tick:.3f}s 일치행={len(matches)} 유효값={present} '
                                  f'직전미관측={item["last_missing"]} 최초확인={item["first_seen"]} '
                                  f'누적요청={requests_count}', flush=True)
                    print(f'버킷완료 {utc(tick)} 확인endpoint='
                          f'{sum(value["first_seen"] is not None for value in state.values())}/2', flush=True)
        except Exception as exc:
            failure = str(exc) if isinstance(exc, self.failureException) else type(exc).__name__
            print(f'실측중단: {failure}; 재시도/후속요청 없음', flush=True)
        finally:
            print(f'지연실측 집계: 시작표본={len(samples)}/{count} 총요청={requests_count}', flush=True)
            for endpoint in endpoints:
                confirmed = []
                for tick, state in samples:
                    item = state[endpoint]
                    if item['first_seen'] is not None:
                        confirmed.append(item['first_seen'])
                    label = ('최초관측부터가용' if item['first_seen'] is not None and item['last_missing'] is None
                             else '구간내최초확인' if item['first_seen'] is not None
                             else '최종관측까지미확인' if item['last_missing'] is not None and item['last_missing'] >= 285
                             else '중단으로미확인' if failure else '최종관측까지미확인')
                    print(f'  {endpoint} {utc(tick)} {label} '
                          f'(직전미관측s,최초확인s]=({item["last_missing"]},{item["first_seen"]}] '
                          f'요청={item["requests"]}', flush=True)
                print(f'  {endpoint} 확인표본={len(confirmed)}/{len(samples)} '
                      f'최초수신offsets={confirmed}', flush=True)
            print('한계: 관측 간격으로 제한한 클라이언트 수신 기준 구간이며 서버의 정확한 게시 시각은 아닙니다. '
                  'timeout/직렬 요청으로 계획시각보다 늦을 수 있고 미확인 표본은 지연 상한으로 간주하지 않습니다.', flush=True)
        if failure:
            raise self.failureException(f'지표 지연 실측 중단: {failure}') from None

    def test_optional_metric_late_diagnostic(self):
        if os.environ.get('ATM_DIAG_METRIC_LATE') != '1':
            return
        import requests
        fields = ('open_interest', 'open_interest_value', 'long_short_ratio')
        try:
            port = int(os.environ['ATM_COLLECTION_PORT'])
            if not 1 <= port <= 65535:
                raise ValueError()
            path = Path(__file__).resolve().parents[2] / 'sys/configs/live/core/dmConfig.config'
            config = json.loads(path.read_text(encoding='utf-8'))
            import psycopg2
            conn = psycopg2.connect(host='127.0.0.1', port=port,
                                    dbname=config['pg_dbName'], user=config['pg_user'],
                                    password=config['pg_password'], connect_timeout=5,
                                    options='-c default_transaction_read_only=on -c statement_timeout=10000')
        except Exception as exc:
            raise self.failureException(f'지연 metric 로컬 설정/연결 실패 ({type(exc).__name__})') from None
        try:
            conn.set_session(readonly=True, autocommit=True)
            with conn.cursor() as cur:
                cur.execute('SELECT t_open, open_interest, open_interest_value, long_short_ratio '
                            'FROM metrics WHERE symbol=%s AND mtype=3 AND time >= %s AND time < %s '
                            'ORDER BY time', ('BTCUSDT', datetime.fromtimestamp(1797062520, timezone.utc),
                                             datetime.fromtimestamp(1797066120, timezone.utc)))
                rows = cur.fetchall()
        except Exception as exc:
            raise self.failureException(f'지연 metric 로컬 조회 실패 ({type(exc).__name__})') from None
        finally:
            conn.close()
        # binance_api.py metric formatting: floor(openTS/300)*300 lookup,
        # float(sumOpenInterest), float(sumOpenInterestValue), float(longShortRatio).
        params = {'symbol': 'BTCUSDT', 'period': '5m', 'startTime': 1797062400000,
                  'endTime': 1797066119000, 'limit': 100}
        raw = []
        try:
            with requests.Session() as session:
                session.trust_env = False
                session.auth = None
                session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
                for index, endpoint in enumerate(('openInterestHist', 'globalLongShortAccountRatio')):
                    if index:
                        time.sleep(1.05)
                    with session.get(f'https://fapi.binance.com/futures/data/{endpoint}', params=params,
                                     timeout=(5, 10), allow_redirects=False) as response:
                        if not 200 <= response.status_code < 300:
                            raise self.failureException(f'지연 metric HTTP={response.status_code}; 즉시 중단')
                        payload = response.json()
                        if not isinstance(payload, list):
                            raise self.failureException('지연 metric 응답 형식 오류; 즉시 중단')
                        raw.append({int(row['timestamp']) // 1000: row for row in payload
                                    if row.get('symbol') == 'BTCUSDT'})
        except self.failureException:
            raise
        except Exception as exc:
            raise self.failureException(f'지연 metric 공개조회 실패 ({type(exc).__name__}); 상세정보 생략') from None
        available = {}
        print(f'\n지연 metric 대조 UTC={utc(time.time())}: DB source=3 {len(rows)}/60분; '
              '비교허용오차 rel_tol=1e-9, abs_tol=1e-9 (float 변환 후)')
        for bucket in range(1797062400, 1797066120, 300):
            oi, ls = raw[0].get(bucket, {}), raw[1].get(bucket, {})
            values = (oi.get('sumOpenInterest'), oi.get('sumOpenInterestValue'), ls.get('longShortRatio'))
            try:
                converted = tuple(float(value) for value in values)
                complete = all(math.isfinite(value) for value in converted)
            except (ValueError, TypeError):
                converted, complete = None, False
            if complete:
                available[bucket] = converted
            print(f'  {utc(bucket)} openInterestHist키가용='
                  f'{all(oi.get(key) is not None for key in ("sumOpenInterest", "sumOpenInterestValue"))} '
                  f'longShortRatio키가용={ls.get("longShortRatio") is not None} 두자료유효={complete}')
        nulls, filled, unavailable, compared, mismatched = set(), set(), set(), set(), set()
        differences = {field: set() for field in fields}
        for tick, *values in rows:
            latest = available.get(tick // 300 * 300)
            if any(value is None for value in values):
                nulls.add(tick)
                if latest is not None:
                    filled.add(tick)
                continue
            if latest is None:
                unavailable.add(tick)
                continue
            compared.add(tick)
            for field, old, new in zip(fields, values, latest):
                if not math.isfinite(old) or not math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-9):
                    differences[field].add(tick)
                    mismatched.add(tick)
        print(f'당시DB_NULL={len(nulls)}분 현재양쪽유효={len(filled)}분 [{exact_ranges(filled)}]; '
              f'NULL중현재미가용=[{exact_ranges(nulls - filled)}]')
        print(f'DB비NULL대조={len(compared)}분 불일치={len(mismatched)}분 '
              f'[{exact_ranges(mismatched)}] 현재미가용=[{exact_ranges(unavailable)}]')
        for field, ticks in differences.items():
            print(f'  {field} 불일치={len(ticks)} [{exact_ranges(ticks)}]')
        print('진단 전용: 현재 공개자료의 사후 가용성은 당시 요청 시점의 가용성·지연 원인 자체를 증명하지 않습니다.')

    def test_optional_trade_count_diagnostic(self):
        """Bounded public/local evidence only; no inference from a count delta alone."""
        if os.environ.get('ATM_DIAG_COUNTS') != '1':
            return
        from decimal import Decimal
        import requests
        targets = (1797062520, 1797062580, 1797063180)
        try:
            port = int(os.environ['ATM_COLLECTION_PORT'])
            if not 1 <= port <= 65535:
                raise ValueError()
            path = Path(__file__).resolve().parents[2] / 'sys/configs/live/core/dmConfig.config'
            config = json.loads(path.read_text(encoding='utf-8'))
            import psycopg2
            conn = psycopg2.connect(host='127.0.0.1', port=port,
                                    dbname=config['pg_dbName'], user=config['pg_user'],
                                    password=config['pg_password'], connect_timeout=5,
                                    options='-c default_transaction_read_only=on -c statement_timeout=10000')
        except Exception as exc:
            raise self.failureException(f'체결수 진단 로컬 설정/연결 실패 ({type(exc).__name__})') from None
        db = {}
        controls = {tick + delta for tick in targets for delta in (-60, 60)} - set(targets)
        try:
            conn.set_session(readonly=True, autocommit=True)
            with conn.cursor() as cur:
                for table, columns in (
                        ('klines', 'ntrades, v, ktype'),
                        ('aggtrades', 'ntrades_buy+ntrades_sell, quantity_buy+quantity_sell, attype')):
                    cur.execute(f'SELECT t_open, {columns} FROM {table} '
                                'WHERE symbol=%s AND time >= %s AND time < %s ORDER BY time',
                                ('BTCUSDT', datetime.fromtimestamp(min(targets) - 60, timezone.utc),
                                 datetime.fromtimestamp(max(targets) + 120, timezone.utc)))
                    db[table] = {row[0]: row[1:] for row in cur.fetchall()}
        except Exception as exc:
            raise self.failureException(f'체결수 진단 DB 조회 실패 ({type(exc).__name__})') from None
        finally:
            conn.close()
        budget = 12
        last_request = None
        session = requests.Session()
        session.trust_env = False
        session.auth = None
        session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))

        def get(endpoint, params):
            nonlocal budget, last_request
            if budget == 0:
                return None
            if last_request is not None:
                time.sleep(max(0, 1.05 - (time.monotonic() - last_request)))
            budget -= 1
            try:
                with session.get('https://fapi.binance.com/fapi/v1/' + endpoint,
                                 params=params, allow_redirects=False, timeout=(5, 10)) as response:
                    if not 200 <= response.status_code < 300:
                        raise self.failureException(f'공개 체결수 진단 HTTP={response.status_code}; 즉시 중단')
                    payload = response.json()
                    if not isinstance(payload, list):
                        raise self.failureException('공개 체결수 진단 응답 형식 오류; 즉시 중단')
                    return payload
            except self.failureException:
                raise
            except Exception as exc:
                raise self.failureException(f'공개 체결수 진단 실패 ({type(exc).__name__}); 즉시 중단') from None
            finally:
                last_request = time.monotonic()

        print('\n체결수 진단: Kline=n, aggTrades=Σ(l-f+1); ID 범위 크기가 실제 체결수와 같은지는 별도 증거가 필요합니다.')
        try:
            candles = get('klines', {'symbol': 'BTCUSDT', 'interval': '1m',
                                    'startTime': (min(targets) - 60) * 1000,
                                    'endTime': (max(targets) + 120) * 1000 - 1, 'limit': 500})
            candles = {int(row[0]) // 1000: row for row in candles}
            for tick in sorted(set(targets) | controls):
                candle = candles.get(tick)
                print(f'{utc(tick)} {"대상" if tick in targets else "인접대조"}: '
                      f'REST_candle(n,v)={(candle[8], candle[5]) if candle else None} '
                      f'DB_kline(n,v,source)={db["klines"].get(tick)} '
                      f'DB_agg(n,q,source)={db["aggtrades"].get(tick)}')
            for tick in targets:
                begin, end = tick * 1000, (tick + 60) * 1000
                params = {'symbol': 'BTCUSDT', 'startTime': begin - 1000,
                          'endTime': end + 999, 'limit': 1000}
                records = {}
                duplicates = 0
                exhausted = False
                while budget:
                    page = get('aggTrades', params)
                    if not page:
                        exhausted = True
                        break
                    for row in page:
                        aggregate_id = int(row['a'])
                        duplicates += aggregate_id in records
                        records[aggregate_id] = row
                    if any(int(row['T']) >= end for row in page):
                        break
                    if len(page) < 1000:
                        exhausted = True
                        break
                    next_id = max(int(row['a']) for row in page) + 1
                    if 'fromId' in params and next_id <= params['fromId']:
                        raise self.failureException('aggTrade ID 페이지 진행 없음; 즉시 중단')
                    params = {'symbol': 'BTCUSDT', 'fromId': next_id, 'limit': 1000}
                ordered = [records[key] for key in sorted(records)]
                selected = [row for row in ordered if begin <= int(row['T']) < end]
                before = [row for row in ordered if int(row['T']) < begin]
                after = [row for row in ordered if int(row['T']) >= end]
                relevant = before[-1:] + selected + after[:1]
                agg_gaps = [(int(a['a']), int(b['a'])) for a, b in zip(relevant, relevant[1:])
                            if int(b['a']) != int(a['a']) + 1]
                holes = [(int(a['l']), int(b['f'])) for a, b in zip(relevant, relevant[1:])
                         if int(b['f']) != int(a['l']) + 1]
                invalid = [int(row['a']) for row in selected if int(row['l']) < int(row['f'])]
                backwards = sum(int(b['T']) < int(a['T']) for a, b in zip(ordered, ordered[1:]))
                count = sum(int(row['l']) - int(row['f']) + 1 for row in selected)
                volume = sum((Decimal(row['q']) for row in selected), Decimal(0))
                candle = candles.get(tick)
                boundary = lambda row: (row['a'], row['T'], row['f'], row['l'])
                print(f'{utc(tick)} REST_agg: rows={len(selected)} Σ(l-f+1)={count} '
                      f'quantity={volume} candle_n차이={int(candle[8]) - count if candle else None} '
                      f'candle_v차이={Decimal(candle[5]) - volume if candle else None} '
                      f'직전경계={boundary(before[-1]) if before else None} '
                      f'첫행={boundary(selected[0]) if selected else None} '
                      f'마지막행={boundary(selected[-1]) if selected else None} '
                      f'직후경계={boundary(after[0]) if after else None}')
                print(f'  aggID불연속={agg_gaps} 개별tradeID구멍/겹침(이전l,다음f)={holes} '
                      f'역전범위={invalid} 페이지중복={duplicates} timestamp역행={backwards} '
                      f'앞뒤경계관측={bool(before and after)} 요청잔여={budget} 빈/짧은끝페이지={exhausted}')
                print('  한계: 앞뒤경계 미관측/요청예산 소진 시 완전취득을 증명하지 못합니다. '
                      'ID가 연속이어도 각 범위 내부 실제 trade 존재는 이 API로 검증할 수 없습니다.')
            print(f'공개요청수={12 - budget}/12; REST/DB 차이와 ID 증거는 진단이며 차이만으로 원인을 확정하지 않습니다.')
        except self.failureException:
            raise
        except Exception as exc:
            raise self.failureException(f'체결수 진단 처리 실패 ({type(exc).__name__}); 상세정보 생략') from None
        finally:
            session.close()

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


class PublicMetricPollPathTests(unittest.TestCase):
    def test_actual_public_response_poll_path(self):
        """Next real UTC bucket, public responses and unchanged production handlers."""
        if os.environ.get('ATM_DIAG_POLL_PATH') != '1':
            self.skipTest('명시 실행 필요: ATM_DIAG_POLL_PATH=1')
        extended = os.environ.get('ATM_POLL_PATH_EXTENDED') == '1'
        rawEnabled = os.environ.get('ATM_POLL_PATH_RAW') == '1'
        traceEnabled = os.environ.get('ATM_POLL_PATH_TRACE') == '1'
        maximum = 12 if extended else 3
        try:
            buckets = int(os.environ.get('ATM_POLL_PATH_BUCKETS', '1'))
        except ValueError:
            self.fail(f'ATM_POLL_PATH_BUCKETS는 1..{maximum} 정수여야 합니다.')
        self.assertTrue(1 <= buckets <= maximum,
                        '버킷 4..12회는 ATM_POLL_PATH_EXTENDED=1이 필요합니다.')
        import requests
        from live.core.exchange.binance_api import BinanceAPIManager

        endpoints = (
            ('openInterestHist', ('sumOpenInterest', 'sumOpenInterestValue')),
            ('globalLongShortAccountRatio', ('longShortRatio',)),
        )
        first = (int(time.time()) // 300 + 1) * 300
        deadline = time.monotonic() + (buckets + 1) * 300 + 60
        lastSent, requestsCount = {}, {name: 0 for name, _ in endpoints}
        trace = None
        print(f'실제 poll 경로: 다음 UTC버킷={utc(first)} 버킷상한={buckets}; '
              '원본 int(time.time()) > tick+3 조건(최초 +4초) 후 OI→LS 순서, '
              '부재한 endpoint만 버킷+30/90/180/270초 재확인합니다.', flush=True)

        def trace_elapsed():
            if trace is None or trace['done']:
                return
            # This production function reads time.time() itself and retains its
            # original one-second gate. No clock argument or handler is replaced.
            trace['api']._BinanceAPIManager__generateInternalStreamMessages()
            actual = trace['metrics']['metrics']
            signature = tuple((tick, tuple(actual[tick])) for tick in sorted(actual))
            if signature != trace['last']:
                for tick, row in signature:
                    print(f'원본 실제초경과 metric UTC={utc(time.time())} '
                          f'bucket={utc(trace["bucket"])} minute={utc(tick)} '
                          f'values={row[2:5]} closed={row[-2]} source={row[-1]} '
                          f'all_NULL={all(value is None for value in row[2:5])}', flush=True)
                trace['last'] = signature
            nextMinute = actual.get(trace['bucket']+60)
            if nextMinute is not None and nextMinute[-2] is True:
                trace['done'] = True
                print(f'원본 실제초경과 다음1분 닫힘 확인 UTC={utc(time.time())} '
                      f'minute={utc(trace["bucket"]+60)} values={nextMinute[2:5]} '
                      f'source={nextMinute[-1]}', flush=True)

        def wait_until(timestamp):
            nextReport = time.monotonic() + 30
            while time.time() < timestamp:
                self.assertLess(time.monotonic(), deadline, 'poll 경로 전체 관측 제한시간 초과')
                trace_elapsed()
                if time.monotonic() >= nextReport:
                    print(f'poll 경로 대기 UTC={utc(time.time())} 목표={utc(timestamp)}', flush=True)
                    nextReport = time.monotonic() + 30
                time.sleep(min(1, max(.01, timestamp-time.time())))
            trace_elapsed()

        def run_original(bucket, responses, label):
            # A fresh data-only object isolates each actual-response snapshot.
            # No constructor/client, request scheduler, DB, or app is started.
            api = BinanceAPIManager.__new__(BinanceAPIManager)
            api.config_BinanceAPI = {'print_Error': True, 'print_Warning': False, 'print_Update': False}
            metrics = {'buffer': [], 'metrics': {}, 'lastInterval': None,
                       'lastStream': None, 'waitingFetch': True, 'pollingStandBy': None}
            api._BinanceAPIManager__isg_last_check = None
            api._BinanceAPIManager__binance_TWM_StreamingData = {
                'BTCUSDT': {'metrics': metrics, 'updatedTypes': 0}}
            task = {'status': 'fetched', 'fetchTarget': None,
                    'data': ((bucket, bucket+59), (bucket, bucket+299),
                             responses['openInterestHist'], responses['globalLongShortAccountRatio'])}
            api._BinanceAPIManager__handleFetchTask_REST_metric('BTCUSDT', 'poll', task, True, 7)
            self.assertEqual(task['status'], 'complete', '원본 poll formatter 처리 미완료')
            produced = metrics['metrics'].get(bucket)
            self.assertIsNotNone(produced, '원본 poll→internal stream 결과 없음')
            formatted = task['data'][0]
            print(f'실제응답 원본경로 {label} bucket={utc(bucket)} '
                  f'formatted_source={formatted[-1]} formatted_values={formatted[2:5]} '
                  f'stream_source={produced[-1]} stream_values={produced[2:5]} '
                  f'stream_has_all_values={all(value is not None for value in produced[2:5])} '
                  f'closed={produced[-2]}', flush=True)
            return api, metrics

        with requests.Session() as session:
            session.trust_env = False  # No environment proxy/.netrc authentication.
            session.auth = None
            session.proxies.clear()
            session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))

            def fetch(endpoint, keys, bucket, label):
                # Per-endpoint monotonic spacing, including all correction GETs.
                while endpoint in lastSent and time.monotonic()-lastSent[endpoint] < 10:
                    self.assertLess(time.monotonic(), deadline, 'endpoint 간격 대기 제한시간 초과')
                    time.sleep(max(0, min(.25, 10-(time.monotonic()-lastSent[endpoint]))))
                self.assertLess(time.monotonic(), deadline, '공개 GET 전 관측 제한시간 초과')
                sent = time.time()
                lastSent[endpoint] = time.monotonic()
                requestsCount[endpoint] += 1
                params = {'symbol': 'BTCUSDT', 'period': '5m', 'startTime': bucket*1000,
                          'endTime': (bucket+299)*1000, 'limit': 500}
                try:
                    with session.get(f'https://fapi.binance.com/futures/data/{endpoint}',
                                     params=params, timeout=(5, 10), allow_redirects=False) as response:
                        received = time.time()
                        if response.status_code != 200:
                            if rawEnabled:
                                print(f'공개응답상태 endpoint={endpoint} sent_UTC={utc(sent)} '
                                      f'received_UTC={utc(received)} HTTP={response.status_code}', flush=True)
                            raise self.failureException(
                                f'공개 GET 즉시 중단 endpoint={endpoint} HTTP={response.status_code}; 재시도 없음')
                        data = response.json()
                        if rawEnabled:
                            print(f'공개JSON원문 endpoint={endpoint} sample={label} '
                                  f'sent_UTC={utc(sent)} received_UTC={utc(received)} HTTP=200', flush=True)
                            print(response.text, flush=True)
                    if not isinstance(data, list):
                        raise ValueError('Response must be a list')
                    for row in data:
                        if (not isinstance(row, dict) or not isinstance(row.get('timestamp'), int)
                                or any(key not in row or not math.isfinite(float(row[key])) for key in keys)):
                            raise ValueError('Malformed public response row')
                except self.failureException:
                    raise
                except Exception as error:
                    raise self.failureException(
                        f'공개 GET 즉시 중단 endpoint={endpoint} class={type(error).__name__}; '
                        '추가요청/재시도 없음, 상세정보 생략') from None
                present = any(row['timestamp'] == bucket*1000 for row in data)
                print(f'실제공개응답 {label} endpoint={endpoint} UTC={utc(sent)} '
                      f'bucket_offset_s={sent-bucket:.3f} elapsed_s={received-sent:.3f} '
                      f'rows={len(data)} current_bucket_present={present} '
                      f'timestamps={[row["timestamp"] for row in data]}', flush=True)
                return data, present, received

            delayedBucket = None
            for index in range(buckets):
                bucket = first + index*300
                wait_until(bucket+4)
                self.assertGreater(int(time.time()), bucket+3, '원본 poll 시간조건 미충족')
                responses, present, receivedAt = {}, {}, {}
                for endpoint, keys in endpoints:
                    responses[endpoint], present[endpoint], receivedAt[endpoint] = fetch(
                        endpoint, keys, bucket, 'initial_poll')
                initialAPI, initialMetrics = run_original(bucket, responses, 'initial_poll')
                if all(present.values()):
                    print(f'poll bucket={utc(bucket)} 최초 양쪽 가용; 이 버킷 추가요청 없음', flush=True)
                    continue
                delayedBucket = bucket
                if traceEnabled:
                    # Production request completion releases waitingFetch at
                    # binance_api.py __processFetchRequests; reproduce that data
                    # state only, then leave the original generator untouched.
                    initialMetrics['waitingFetch'] = False
                    trace = {'api': initialAPI, 'metrics': initialMetrics, 'bucket': bucket,
                             'last': None, 'done': False}
                    print('원본 실제초경과 추적 시작: 최초 결측응답 상태를 보존하고 '
                          '다음1분 닫힘까지 관측합니다. 보정응답은 별도 fresh snapshot에만 적용합니다.', flush=True)
                    trace_elapsed()
                for offset in (30, 90, 180, 270):
                    wait_until(bucket+offset)
                    for endpoint, keys in endpoints:
                        if present[endpoint]:
                            continue
                        responses[endpoint], present[endpoint], receivedAt[endpoint] = fetch(
                            endpoint, keys, bucket, f'correction_+{offset}s')
                    print(f'poll 보정대조 bucket={utc(bucket)} planned_offset={offset} '
                          f'endpoint_present={present} '
                          f'response_snapshot_age_s='
                          f'{ {name: round(time.time()-receivedAt[name], 3) for name, _ in endpoints} }', flush=True)
                    run_original(bucket, responses, f'correction_+{offset}s')
                    if all(present.values()):
                        print(f'poll 지연표본 보정가능 최초관측 bucket={utc(bucket)} '
                              f'offset_s={time.time()-bucket:.3f}; 추가요청 중단', flush=True)
                        break
                if traceEnabled:
                    while not trace['done']:
                        self.assertLess(time.time(), bucket+130,
                                        '원본 다음1분 닫힘 실제시간 관측 제한 초과')
                        wait_until(time.time()+.5)
                    lateRows = [initialMetrics['metrics'][tick] for tick in sorted(initialMetrics['metrics'])
                                if bucket <= tick <= bucket+60]
                    print(f'원본 초기결측 보존 vs 늦은실제응답 대조: '
                          f'초기상태닫힌분={[(row[0], row[-2], row[-1], row[2:5]) for row in lateRows]} '
                          f'늦은응답양쪽가용={all(present.values())}; '
                          '후속 GET 결과로 초기객체를 강제덮어쓰지 않았습니다.', flush=True)
                print(f'poll 지연표본 최종 bucket={utc(bucket)} endpoint_present={present}; '
                      '해당 버킷 보정관측 완료 후 전체 종료', flush=True)
                break
        print(f'poll 경로 요약 endpoint_GET횟수={requestsCount} '
              f'지연버킷={utc(delayedBucket) if delayedBucket is not None else "관측없음"}', flush=True)
        print('한계: 현재 실제 공개응답으로 원본 fetched→poll→internal stream 경로만 관측합니다. '
              '보정 시 이미 정상인 endpoint는 이전 실제응답을 유지하며 응답 시각 차이를 표시합니다. '
              '보정 GET은 이 진단에만 있는 가용시각 조사이며 운영 poll의 자동 재요청을 뜻하지 않습니다. '
              '다른 프로세스/실앱/DB/인증/프록시/주문 및 시계·타이머 변경은 하지 않습니다.', flush=True)
        if traceEnabled:
            print('추적한계: 최초 결측 실제응답과 정상 request-completion 상태를 준비한 메모리 객체에서 '
                  '원본 internal 생성 함수의 실제 시간 경과만 관측했습니다. '
                  '전체 운영 스케줄러/후속 자동poll/DB저장을 실행한 실앱 관측은 아닙니다.', flush=True)
