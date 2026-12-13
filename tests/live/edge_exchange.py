"""Pre-fix exchange method benchmarks with bounded synthetic in-memory inputs."""

from datetime import datetime, timezone
import io
import time
import zipfile

from edge_inputs import exchange, close_exchange, S, T
from live.core.exchange import binance_api as module


def _method(api, name):
    return getattr(api, '_BinanceAPIManager' + name)


def _state(api, target):
    return api._BinanceAPIManager__binance_TWM_StreamingData[S][target + 's']


def _results(api):
    return [kwargs.get('functionResult', args[1] if len(args) > 1 else None)
            for method, args, kwargs in api.ipcA.calls if method == 'sendFARR']


def _zip(lines):
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('synthetic.csv', '\n'.join(lines) + '\n')
    return output.getvalue()


def _date(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')


def _raw_kline(timestamp):
    return [timestamp * 1000, '100', '110', '90', '105', '4',
            (timestamp + 60) * 1000 - 1, '400', 8, '2', '200', '0']


def _raw_trade(identifier=101, timestamp=T):
    return {'a': identifier, 'p': '100', 'q': '0.5', 'm': False,
            'f': identifier * 2, 'l': identifier * 2 + 1, 'T': timestamp * 1000}


def _vision_bytes(target, minutes, variant):
    if variant == 'dummy':
        return None
    if variant == 'badzip':
        return b'not-a-zip'
    if target == 'kline':
        lines = ['open_time,open,high,low,close,volume,close_time,quote_volume,trades,tb,tq,ignore']
        lines += [','.join(map(str, _raw_kline(T + index * 60)))
                  for index in range(minutes) if variant != 'gap' or index != 1]
    elif target == 'depth':
        lines = ['timestamp,percentage,depth,notional']
        for index in range(minutes):
            if variant == 'gap' and index == 1:
                continue
            for percentage in (-5, -4, -3, -2, -1, -0.2, 0.2, 1, 2, 3, 4, 5):
                lines.append(f'{_date(T + index * 60)},{percentage},1,{abs(percentage) * 1000}')
    elif target == 'aggTrade':
        lines = ['agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker']
        trades_per_minute = 100 if variant == 'bulk' else 2
        for index in range(minutes):
            if variant == 'gap' and index == 1:
                continue
            for trade in range(trades_per_minute):
                identifier = index * trades_per_minute + trade
                first_id, last_id = identifier*2, identifier*2+1
                if variant == 'invalid_ids' and index == 0 and trade == 1:
                    first_id, last_id = 5, 4
                lines.append(f'{identifier},100,0.5,{first_id},{last_id},'
                             f'{(T + index*60)*1000 + trade},{str(bool(trade % 2)).lower()}')
    else:
        lines = ['create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,'
                 'sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio']
        rows = [f'{_date(T + index*300)},{S},10,1000,1.1,1.1,1.2,1.1'
                for index in range((minutes + 4) // 5)]
        if variant == 'incomplete':
            rows[0] = rows[0].replace(',10,', ',invalid,')
        elif variant == 'all_null_dummy':
            rows = [f'{_date(T + index*300)},{S},invalid,invalid,1.1,1.1,invalid,1.1'
                    for index in range((minutes + 4) // 5)]
        if variant == 'duplicates':
            rows = list(reversed(rows)) + rows
        lines += rows
    return _zip(lines)


def _vision_prepare(target, variant):
    def prepare():
        api = exchange()
        minutes = (120 if target in ('depth', 'aggTrade') else 1440) if variant == 'bulk' else 3
        if variant == 'duplicates':
            minutes = 15
        payload = _vision_bytes(target, minutes, variant)
        task = {'status': 'fetched', 'fetchTarget': ('synthetic.zip', [(T, T + minutes*60-1)]),
                'data': payload, 'dummyFill': variant in ('dummy', 'all_null_dummy')}
        api._BinanceAPIManager__binance_fetchRequests_dmCausePause = variant == 'pause'
        handler = _method(api, '__handleFetchTask_VISION_' + target)
        call = lambda: handler(S, 'dm', task, True, 7)

        def check(result):
            if variant == 'badzip':
                assert isinstance(result, zipfile.BadZipFile)
                return '손상 ZIP은 BadZipFile 발생, 외부 I/O 없음'
            assert result is None
            if variant == 'pause':
                assert task['status'] == 'formatted' and not _results(api)
                rows = task['data'][0]
            else:
                responses = _results(api)
                assert len(responses) == 1 and task['status'] == 'complete'
                assert responses[0]['status'] == 'complete' and responses[0]['target'] == target
                rows = responses[0]['data']
                assert responses[0]['fetchedRange'] == [T, T + minutes*60-1]
            assert len(rows) == minutes
            assert [row[0] for row in rows] == list(range(T, T + minutes*60, 60))
            assert all(row[1] == row[0] + 59 and row[-2] is True for row in rows)
            if variant in ('dummy', 'all_null_dummy'):
                expected = module.FORMATTEDDATATYPE_EMPTY if target == 'kline' else module.FORMATTEDDATATYPE_DUMMY
                assert all(row[-1] == expected and row[2] is None for row in rows)
                if variant == 'all_null_dummy':
                    assert all(row[2:5] == (None, None, None) for row in rows)
            elif variant == 'incomplete':
                assert all(row[-1] == module.FORMATTEDDATATYPE_INCOMPLETE and row[2:5] == (None, 1000., 1.2) for row in rows)
            elif variant == 'invalid_ids':
                assert rows[0][-1] == module.FORMATTEDDATATYPE_INCOMPLETE and rows[0][2:8] == (None,)*6
                assert all(row[-1] == module.FORMATTEDDATATYPE_FETCHED for row in rows[1:])
                assert all(row[2:8] == (0.5, 0.5, 2, 2, 50., 50.) for row in rows[1:])
            else:
                if variant == 'gap':
                    assert rows[1][-1] == module.FORMATTEDDATATYPE_EMPTY and rows[1][2] is None
                else:
                    assert all(row[-1] == module.FORMATTEDDATATYPE_FETCHED for row in rows)
                first = rows[0]
                if target == 'kline':
                    assert first[2:11] == (100., 110., 90., 105., 8, 4., 400., 2., 200.)
                elif target == 'depth':
                    assert sum(first[2:8]) == 5000 and sum(first[8:14]) == 5000
                elif target == 'aggTrade':
                    factor = 50 if variant == 'bulk' else 1
                    assert first[2:8] == (0.5*factor, 0.5*factor, 2*factor, 2*factor, 50.*factor, 50.*factor)
                else:
                    assert first[2:5] == (10., 1000., 1.2)
            return f'{target}: 입력 ZIP {len(payload) if payload else 0}바이트, {len(rows)}행, 상태={task["status"]}'

        return call, check, lambda: close_exchange(api)
    return prepare


def _rest_prepare(target, variant):
    def prepare():
        api = exchange()
        state = _state(api, target)
        cause = 'stream' if variant == 'buffer' or target in ('depth', 'aggTrade') else 'dm'
        task = {'status': 'fetched', 'fetchTarget': None}
        api._BinanceAPIManager__binance_fetchRequests_dmCausePause = variant == 'pause'
        if target == 'kline':
            rows = [_raw_kline(T + index*60) for index in range(3) if variant != 'gap' or index != 1]
            task['data'] = ((T, T+179), rows)
        elif target == 'depth':
            task['data'] = {'lastUpdateId': 100, 'bids': [['99', '2']], 'asks': [['101', '3']]}
            state['buffer'] = [(T, 99, 101, 98, [['99', '2']], [['101', '3']])]
            if variant == 'empty':
                state['buffer'] = []
            elif variant == 'skip':
                state['buffer'][0] = (T, 102, 103, 101, [], [])
            elif variant == 'cross_minute':
                state['buffer'].insert(0, (T-60, 92, 98, 91, [['98', '1']], []))
            elif variant == 'discontinuity':
                state['buffer'].append((T, 104, 105, 103, [], []))
            elif variant == 'missing':
                task['data'].pop('lastUpdateId')
        elif target == 'aggTrade':
            task['data'] = [_raw_trade(101 + index) for index in range(10000 if variant in ('bulk', 'tail_invalid') else 3)]
            if variant == 'empty':
                task['data'] = []
            elif variant == 'missing':
                task['data'][0].pop('q')
            elif variant == 'buffer':
                state['buffer'] = [(200, 100., 1., False, 1, float(T))]
            elif variant == 'reversed_ids':
                task['data'][0].update(f=204, l=202)
            elif variant == 'negative_ids':
                task['data'][0]['f'] = -1
            elif variant == 'string_ids':
                task['data'][0]['a'] = '101'
            elif variant == 'float_ids':
                task['data'][0]['l'] = 203.0
            elif variant == 'bool_ids':
                task['data'][0]['f'] = True
            elif variant == 'tail_invalid':
                task['data'][-1]['f'] = -1
        else:
            oi = [{'timestamp': T*1000, 'sumOpenInterest': '10', 'sumOpenInterestValue': '1000'}]
            ls = [{'timestamp': T*1000, 'longShortRatio': '1.2'}]
            if variant == 'oi_value_missing':
                oi[0].pop('sumOpenInterestValue')
            elif variant == 'oi_invalid':
                oi[0]['sumOpenInterest'] = 'NaN'
            elif variant == 'complementary':
                oi = [dict(oi[0], sumOpenInterestValue=None), dict(oi[0], sumOpenInterest=None)]
            task['data'] = ((T, T+179), (T, T+299), [] if variant in ('oi_missing', 'empty') else oi,
                            [] if variant in ('gap', 'empty') else ls)
        handler = _method(api, '__handleFetchTask_REST_' + target)
        call = lambda: handler(S, cause, task, True, 7)

        def check(result):
            assert result is None
            if target == 'depth':
                if variant in ('empty', 'skip', 'missing'):
                    assert task['status'] == ('fetched' if variant == 'empty' else 'pending')
                    assert state['dMap_bids'] == {} and state['dMap_asks'] == {}
                elif variant == 'discontinuity':
                    assert task['status'] == 'pending' and task['data'] is None and not state['buffer']
                else:
                    assert task['status'] == 'complete'
                    assert state['dMap_bids'] == {'99': 2.} and state['dMap_asks'] == {'101': 3.}
                    assert state['dMap_bids_plMax'] == 99. and state['dMap_asks_plMin'] == 101.
                    if variant == 'cross_minute':
                        assert [r[0] for r in state['buffer']] == [T] and not state['depths']
                        return '스냅샷보다 오래된 이전 분 폐기, 현재 분 버퍼 1건, 이전 분 출력 없음'
                return f'depth: 상태={task["status"]}, 보존 버퍼={len(state["buffer"])}'
            if target == 'aggTrade':
                if variant in ('missing', 'reversed_ids', 'negative_ids', 'string_ids', 'float_ids', 'bool_ids', 'tail_invalid'):
                    assert task['status'] == 'pending' and not state['buffer']
                    assert task['data'] == [] and task['retryAttempts'] == 1 and task['retryAfter'] > time.time()
                    return '잘못된 필드·ID 범위 합산 거부, backoff 후 재조회'
                assert task['status'] == 'complete'
                expected = 0 if variant == 'empty' else 10000 if variant == 'bulk' else 3
                assert len(state['buffer']) == expected + (variant == 'buffer')
                if expected:
                    assert state['buffer'][0] == (101, 100., 0.5, False, 2, float(T))
                if variant == 'buffer':
                    assert state['buffer'][-1][0] == 200
                return f'aggTrade: 포맷 버퍼 {len(state["buffer"])}건, 상태=complete'
            if variant == 'pause':
                assert task['status'] == 'formatted' and not _results(api)
                rows = task['data']
            elif variant == 'buffer':
                assert task['status'] == 'complete' and not _results(api)
                rows = state['buffer']
            else:
                assert task['status'] == 'complete' and len(_results(api)) == 1
                rows = _results(api)[0]['data']
            assert len(rows) == 3 and [row[0] for row in rows] == [T, T+60, T+120]
            if target == 'metric' and variant in ('gap', 'oi_missing', 'oi_value_missing', 'oi_invalid'):
                expected = {'gap': (10., 1000., None), 'oi_missing': (None, None, 1.2),
                            'oi_value_missing': (10., None, 1.2), 'oi_invalid': (None, 1000., 1.2)}[variant]
                assert all(row[2:5] == expected and row[-1] == module.FORMATTEDDATATYPE_INCOMPLETE for row in rows)
                return '누락된 지표만 NULL, 정상 지표 보존·INCOMPLETE 유형'
            if variant in ('gap', 'empty'):
                missing = rows[1:2] if target == 'kline' else rows
                missingType = module.FORMATTEDDATATYPE_INCOMPLETE if target == 'metric' else module.FORMATTEDDATATYPE_EMPTY
                assert all(row[-1] == missingType and row[2] is None for row in missing)
                if target == 'metric':
                    assert all(row[2:5] == (None, None, None) for row in rows)
                    return '3분 전부 미결제약정·가치·롱숏 비율 NULL, INCOMPLETE 유형'
            else:
                assert all(row[-1] == module.FORMATTEDDATATYPE_FETCHED for row in rows)
            return f'{target}: 3개 분봉, 상태={task["status"]}, IPC={len(_results(api))}'

        return call, check, lambda: close_exchange(api)
    return prepare


def _stream_prepare(target, variant):
    cold_sequence = 0

    def prepare():
        nonlocal cold_sequence
        api = exchange()
        state = _state(api, target)
        if target == 'metric':
            data = {'e': 'metric', 's': S, 'E': T, 'a': T+59, 'o': 10., 'v': 1000., 'r': 1.2, 'x': True}
            method = '__processInternalStreamMessages_Metric'
            closed_index, source_index = 5, 6
            previous = [T-120, T-61, 10., 1000., 1.2, True, module.FORMATTEDDATATYPE_STREAMED]
        elif target == 'aggTrade':
            data = dict(_raw_trade(), s=S, e='aggTrade')
            state['lastStream'] = 100
            method = '__processTWMStreamMessages_AggTrade'
            closed_index, source_index = 8, 9
            previous = [T-120, T-61, 0., 0., 0, 0, 0., 0., False, module.FORMATTEDDATATYPE_STREAMED]
        else:
            data = {'e': 'depthUpdate', 's': S, 'T': T*1000, 'U': 101, 'u': 102, 'pu': 100,
                    'b': [['99', '2']], 'a': [['101', '3']]}
            state.update({'lastStream': 100, 'dMap_bids': {'99': 1.}, 'dMap_asks': {'101': 1.},
                          'dMap_bids_plMax': 99., 'dMap_asks_plMin': 101.})
            method = '__processTWMStreamMessages_DepthUpdate'
            closed_index, source_index = 14, 15
            previous = [T-120, T-61] + [0.]*12 + [False, module.FORMATTEDDATATYPE_STREAMED]
        if variant == 'first':
            state['lastStream'] = None
        elif variant == 'gap':
            state['lastStream'] = (T-120, True) if target == 'metric' else 90
        elif variant == 'duplicate':
            state['lastStream'] = (T, True) if target == 'metric' else 101
        elif variant == 'missing':
            data.pop('r' if target == 'metric' else 'T')
        elif variant == 'gapfill':
            state['lastInterval'] = previous
        elif variant == 'reverse':
            previous[0:2] = [T+60, T+119]
            state['lastInterval'] = previous
        elif variant == 'waiting':
            state['waitingFetch'] = True
        elif variant == 'price_text':
            data['b'], data['a'] = [['99.00', '2']], [['101.00', '3']]
        elif variant in ('bulk', 'bulk_cold'):
            state.update(dMap_bids={'99': 1.}, dMap_asks={'101': 1.})
            data['b'] = [[f'{99-index/100:.2f}', '2'] for index in range(1000)]
            data['a'] = [[f'{101+index/100:.2f}', '3'] for index in range(1000)]
            if variant == 'bulk_cold':
                cold_sequence += 1
                offset = cold_sequence/1000000
                api._BinanceAPIManager__binance_TWM_StreamingData[S]['pricePrecision'] = 8
                data['b'] = [[f'{99-index/100+offset:.8f}', '2'] for index in range(1000)]
                data['a'] = [[f'{101+index/100+offset:.8f}', '3'] for index in range(1000)]
                state.update(dMap_bids={data['b'][0][0].rstrip('0').rstrip('.'): 1.},
                             dMap_asks={data['a'][0][0].rstrip('0').rstrip('.'): 1.},
                             dMap_bids_plMax=99+offset, dMap_asks_plMin=101+offset)
                cold_misses = _method(api, '__normalizeDepthPrice').cache_info().misses
        handler = _method(api, method)
        call = lambda: handler(data)

        def check(result):
            if variant == 'missing':
                assert result[0] == (None if target == 'metric' else S) and result[2] is False
                assert state['lastInterval'] is None and not state['buffer']
                return f'{target}: 필수 필드 누락 → 원본 오류 반환 {result}'
            deferred = variant in ('gap', 'waiting') or variant == 'first' and target != 'metric'
            if deferred:
                assert result == (S, target, False) and state['waitingFetch'] and len(state['buffer']) == 1
                if variant != 'waiting':
                    requests = api._BinanceAPIManager__binance_fetchRequests[S][(target, 'stream')]
                    assert len(requests) == 1 and requests[0]['_status'] == 'pending'
                return f'{target}: 수집 대기=True, 버퍼=1, 반환={result}'
            if variant in ('duplicate', 'reverse'):
                assert result == (S, target, False) and not state[target+'s']
                return f'{target}: {variant} 거부, 출력=0'
            assert result == (S, target, True)
            row = state[target+'s'][T]
            assert row[0:2] == (T, T+59) and row[source_index] == module.FORMATTEDDATATYPE_STREAMED
            if target == 'metric':
                assert row[2:5] == (10., 1000., 1.2) and row[closed_index] is True
            elif target == 'aggTrade':
                assert row[2:8] == (0.5, 0, 2, 0, 50., 0) and row[closed_index] is False
            elif variant == 'price_text':
                assert state['dMap_bids'] == {'99': 2.}
                assert state['dMap_asks'] == {'101': 3.}
                assert sum(row[2:8]) == 198. and sum(row[8:14]) == 303.
                return '동일 가격 문자열 통합, 매수 합 198·매도 합 303'
            elif variant not in ('bulk', 'bulk_cold'):
                assert sum(row[2:8]) == 198. and sum(row[8:14]) == 303.
            else:
                assert len(state['dMap_bids']) == 1000 and len(state['dMap_asks']) == 1000
                assert sum(row[2:8]) > 0 and sum(row[8:14]) > 0
                if variant == 'bulk_cold':
                    cache_info = _method(api, '__normalizeDepthPrice').cache_info()
                    assert cache_info.misses-cold_misses == 2000
                    assert cache_info.maxsize == 8192 and cache_info.currsize <= 8192
            if variant == 'gapfill':
                assert state[target+'s'][T-60][source_index] == module.FORMATTEDDATATYPE_DUMMY
                if target != 'metric':
                    assert state[target+'s'][T-120][closed_index] is True
            return f'{target}: 원본 집계 {len(state[target+"s"])}행, 반환={result}'

        return call, check, lambda: close_exchange(api)
    return prepare


def _generate_prepare(variant):
    def prepare():
        api = exchange()
        state = _state(api, 'metric')
        if variant == 'waiting':
            state['waitingFetch'] = True
        elif variant == 'throttle':
            # A real recent check is fixture state; no clock is substituted.
            api._BinanceAPIManager__isg_last_check = time.time()
        elif variant == 'standby':
            old = int(time.time()) // 300 * 300 - 300
            state['lastInterval'] = [old, old+59, 10., 1000., 1.2, True, module.FORMATTEDDATATYPE_STREAMED]
            state['pollingStandBy'] = (old, old+59)
        elif variant == 'rollover':
            # Deliberately choose a non-final minute within a past five-minute bucket.
            old = int(time.time()) // 300 * 300 - 240
            state['lastInterval'] = [old, old+59, 10., 1000., 1.2, False, module.FORMATTEDDATATYPE_STREAMED]
            state['lastStream'] = (old, False)
        call = _method(api, '__generateInternalStreamMessages')

        def check(result):
            assert result is None
            requests = api._BinanceAPIManager__binance_fetchRequests
            if variant in ('waiting', 'throttle'):
                assert not requests and not state['metrics']
                return '실제 대기/최근 점검 조건: 추가 요청·출력 0'
            if variant == 'rollover':
                assert state['metrics'][old][5] is True and state['metrics'][old+60][5] is False
                assert state['lastInterval'][0] == old+60 and not requests
                return '원본 내부 생성: 이전 분 닫힘 + 다음 분 열림 2행'
            request = requests[S][('metric', 'poll')][0]
            assert request['_status'] == 'pending' and state['waitingFetch']
            if variant == 'standby':
                assert request['fetchTargetRanges'] == [(old, old+59)] and state['pollingStandBy'] is None
            else:
                left, right = request['fetchTargetRanges'][0]
                assert left % 60 == 0 and right-left == 59
            return f'원본 polling 요청 1개, 범위={request["fetchTargetRanges"]}'

        return call, check, lambda: close_exchange(api)
    return prepare


def _recovery_prepare(variant):
    def prepare():
        api = exchange()

        def call():
            if variant == 'metric_bucket_cache':
                oi = [{'timestamp': T*1000, 'sumOpenInterest': '10', 'sumOpenInterestValue': '1000'},
                      {'timestamp': (T+300)*1000, 'sumOpenInterest': '20', 'sumOpenInterestValue': None}]
                ls = [{'timestamp': T*1000, 'longShortRatio': '1.2'},
                      {'timestamp': (T+300)*1000, 'longShortRatio': '2.4'}]
                original_oi, original_ls = [row.copy() for row in oi], [row.copy() for row in ls]
                task = {'status': 'fetched', 'fetchTarget': None, 'data': ((T,T+599), (T,T+599), oi, ls)}
                api._BinanceAPIManager__binance_fetchRequests_dmCausePause = True
                _method(api, '__handleFetchTask_REST_metric')(S, 'dm', task, True, 7)
                rows = task['data']
                assert task['status'] == 'formatted' and len(rows) == 10
                assert all(row[2:5] == (10.,1000.,1.2) and row[-1] == module.FORMATTEDDATATYPE_FETCHED for row in rows[:5])
                assert all(row[2:5] == (20.,None,2.4) and row[-1] == module.FORMATTEDDATATYPE_INCOMPLETE for row in rows[5:])
                assert oi == original_oi and ls == original_ls
                return '5분 버킷 내 값 재사용·다음 버킷 독립 필드·원본 응답 보존'
            if variant.startswith('metric'):
                state = _state(api, 'metric')
                process = _method(api, '__processInternalStreamMessages_Metric')
                if variant == 'metric_boundary':
                    current = int(time.time())//300*300
                    previous = current-60
                    state['lastInterval'] = [previous, previous+59, 10., 1000., 1.2, False, module.FORMATTEDDATATYPE_STREAMED]
                    state['lastStream'] = (previous, False)
                    _method(api, '__generateInternalStreamMessages')()
                    assert state['metrics'][previous][2:5] == (10., 1000., 1.2)
                    assert state['metrics'][current][2:5] == (None, None, None)
                    assert state['metrics'][current][-1] == module.FORMATTEDDATATYPE_INCOMPLETE
                    assert state['pollingStandBy'] == (current, current+59)
                else:
                    timestamp = int(time.time())//60*60
                    data = {'e': 'metric', 's': S, 'E': timestamp, 'a': timestamp+59,
                            'o': 10., 'v': None, 'r': 1.2, 'x': False}
                    process(data, ignoreFetchWaitCheck=True)
                    assert state['lastInterval'][2:5] == [10., None, 1.2]
                    assert state['pollingRetry'][1] == 1
                    if variant == 'metric_recovery':
                        process(dict(data, o=999., v=1000., r=None), ignoreFetchWaitCheck=True)
                        assert state['lastInterval'][2:5] == [10., 1000., 1.2]
                        assert state['pollingRetry'] is None
                        process(dict(data, x=True), ignoreFetchWaitCheck=True)
                        assert state['lastInterval'][2:6] == [10., 1000., 1.2, True]
                    else:
                        for unused in range(3):
                            process(data, ignoreFetchWaitCheck=True)
                        assert state['pollingRetry'][1] == 4
                        bucket, attempts, deadline = state['pollingRetry']
                        state['pollingRetry'] = (bucket, attempts, 0)
                        _method(api, '__generateInternalStreamMessages')()
                        assert not api._BinanceAPIManager__binance_fetchRequests
                return '지표 필드 보존·복구, 5분 경계 초기화·재시도 상한 확인'

            state = _state(api, 'depth')
            process = _method(api, '__processTWMStreamMessages_DepthUpdate')
            if variant == 'depth_delete':
                state.update(lastStream=100, dMap_bids={'99': 1.}, dMap_asks={'101': 1.},
                             dMap_bids_plMax=99., dMap_asks_plMin=101.)
                result = process({'s': S, 'T': T*1000, 'U': 101, 'u': 102, 'pu': 100,
                                  'b': [['99.000', '0']], 'a': [['101.00', '0']]})
                assert result == (S, 'depth', True)
                assert not state['dMap_bids'] and not state['dMap_asks']
                assert state['dMap_bids_plMax'] is None and state['dMap_asks_plMin'] is None
                return '동일 가격 표기 삭제·빈 호가 지도 처리'
            if variant == 'depth_restart':
                state['lastInterval'] = [T-60, T-1]+[1.]*12+[False, module.FORMATTEDDATATYPE_STREAMED]
                state['lastStream'] = 90
            first = {'s': S, 'T': (T+5)*1000, 'U': 99, 'u': 101, 'pu': 98,
                     'b': [['99.00', '2']], 'a': [['101.00', '3']]}
            assert process(first) == (S, 'depth', False)
            task = {'status': 'fetched', 'fetchTarget': None,
                    'data': {'lastUpdateId': 100, 'bids': [['99.000', '1']], 'asks': [['101.000', '1']]}}
            _method(api, '__handleFetchTask_REST_depth')(S, 'stream', task, True, 7)
            assert task['status'] == 'complete'
            state['waitingFetch'] = False
            assert process(dict(first, T=(T+10)*1000, U=102, u=103, pu=101)) == (S, 'depth', True)
            assert state['depths'][T][-1] == module.FORMATTEDDATATYPE_INCOMPLETE
            process(dict(first, T=(T+60)*1000, U=104, u=105, pu=103))
            assert state['depths'][T][-2:] == (True, module.FORMATTEDDATATYPE_INCOMPLETE)
            assert state['depths'][T+60][-1] == module.FORMATTEDDATATYPE_STREAMED
            assert state['dMap_bids'] == {'99': 2.} and state['dMap_asks'] == {'101': 3.}
            if variant == 'depth_restart':
                assert state['depths'][T-60][-1] == module.FORMATTEDDATATYPE_INCOMPLETE
            return '스냅샷 경계·UID 단절 분은 INCOMPLETE, 다음 연속 분 정상 복구'

        def check(result):
            assert isinstance(result, str)
            return result

        return call, check, lambda: close_exchange(api)
    return prepare


def run(bench):
    for variant in ('metric_recovery', 'metric_retry_limit', 'metric_boundary', 'metric_bucket_cache', 'depth_initial', 'depth_restart', 'depth_delete'):
        # These scenarios exercise multiple methods. Keep them out of single-call timings.
        call, check, cleanup = _recovery_prepare(variant)()
        try:
            print('EDGE_RECOVERY', variant, check(call()), flush=True)
        finally:
            cleanup()
    for target in ('kline', 'depth', 'aggTrade', 'metric'):
        variants = [('normal', '헤더 포함 정상 ZIP 3분'), ('bulk', '대량 유효 ZIP 집계'),
                    ('pause', 'DM pause 중 포맷 완료·전송 보류'), ('dummy', '원본 누락 데이터 채움'),
                    ('badzip', '손상 ZIP 경계')]
        variants += [('incomplete', '지표 숫자 필드 불완전')] if target == 'metric' else [('gap', '가운데 1분 누락')]
        if target == 'metric':
            variants += [('duplicates', '역순·동일 지표 중복 ZIP'), ('all_null_dummy', '실제 NULL 지표 행·dummyFill source 보존')]
        elif target == 'aggTrade':
            variants += [('invalid_ids', '일부 역전 ID 분은 불완전·나머지 분 집계 보존')]
        for variant, label in variants:
            options = {'raises': zipfile.BadZipFile} if variant == 'badzip' else {}
            bench('BinanceAPIManager.__handleFetchTask_VISION_' + target, label,
                  _vision_prepare(target, variant), repeats=11, **options)
    rest = {'kline': ('normal', 'gap', 'pause', 'buffer'),
            'depth': ('normal', 'empty', 'skip', 'discontinuity', 'missing', 'cross_minute'),
            'aggTrade': ('normal', 'bulk', 'empty', 'buffer', 'missing', 'reversed_ids', 'negative_ids', 'string_ids', 'float_ids', 'bool_ids', 'tail_invalid'),
            'metric': ('normal', 'gap', 'oi_missing', 'oi_value_missing', 'oi_invalid', 'complementary', 'empty', 'pause', 'buffer')}
    labels = {'normal': '정상 fetched 입력', 'gap': '누락 구간', 'pause': 'DM pause 중단점',
              'buffer': '기존 버퍼 순서 보존', 'empty': '빈 입력·버퍼', 'skip': '첫 depth UID 건너뜀',
              'discontinuity': '후속 depth UID 불연속', 'missing': '필수 필드 누락', 'bulk': '대량 10000거래',
              'cross_minute': '분 경계를 넘은 호가 스냅샷, 이전 UID 98·스냅샷 100',
              'reversed_ids': '첫 체결 ID 204, 마지막 202', 'oi_missing': '미결제약정 누락·롱숏 비율 정상',
              'negative_ids': '음수 체결 ID', 'string_ids': '문자열 집계 ID', 'float_ids': '실수 체결 ID', 'bool_ids': '불리언 체결 ID',
              'tail_invalid': '10000번째 불량 ID·앞선 정상 거래 부분 삽입 금지',
              'oi_value_missing': '미결제약정 가치만 누락', 'oi_invalid': '미결제약정 NaN', 'complementary': '지표 중복행의 정상 필드 병합'}
    for target, variants in rest.items():
        for variant in variants:
            options = {}
            label = '미결제약정 정상·롱숏 비율 누락' if target == 'metric' and variant == 'gap' else labels[variant]
            bench('BinanceAPIManager.__handleFetchTask_REST_' + target, label,
                  _rest_prepare(target, variant), repeats=11, **options)
    for target, method in [('metric', '__processInternalStreamMessages_Metric'),
                           ('depth', '__processTWMStreamMessages_DepthUpdate'),
                           ('aggTrade', '__processTWMStreamMessages_AggTrade')]:
        for variant, label in [('normal', '연속 정상 입력'), ('first', '최초 메시지'), ('gap', '연속성 gap'),
                               ('duplicate', '이미 처리된 입력'), ('missing', '필수 필드 누락'),
                               ('gapfill', '미수집 1분 dummy 채움'), ('reverse', '미래 상태와 과거 입력'),
                               ('waiting', '수집 대기 중 버퍼 보존')]:
            bench('BinanceAPIManager.' + method, label, _stream_prepare(target, variant), repeats=11)
        if target == 'depth':
            bench('BinanceAPIManager.' + method, '동일 가격에 다른 문자열 표기 99/99.00, 101/101.00',
                  _stream_prepare(target, 'price_text'), repeats=11)
            bench('BinanceAPIManager.' + method, '매수·매도 각 1000개 호가',
                  _stream_prepare(target, 'bulk'), repeats=11)
            bench('BinanceAPIManager.' + method, '매회 다른 가격·캐시 미적중 각 1000개 호가',
                  _stream_prepare(target, 'bulk_cold'), repeats=11)
    for variant, label in [('initial', '지표 최초 polling'), ('waiting', '기존 수집 대기'),
                           ('throttle', '실제 1초 점검 제한'), ('standby', '경과한 5분 polling 대기'),
                           ('rollover', '지난 실제 시각 상태의 분 전환')]:
        bench('BinanceAPIManager.__generateInternalStreamMessages', label,
              _generate_prepare(variant), repeats=11)
