"""Synthetic dispatch/state benchmarks; every timed call is one original method."""

from collections import deque
from concurrent.futures import Future
from datetime import datetime, timezone
import queue

from edge_inputs import IPC, config_io, exchange, close_exchange, kline, T, S


TARGETS = ('kline', 'depth', 'aggTrade', 'metric')


def _worker():
    from live.core.market_data.market import Worker
    worker = Worker.__new__(Worker)
    state = {'collecting': (True, True), '_subscribers': set()}
    for target in TARGETS:
        state[f'{target}_firstOpenTS'] = T-120
        state[f'{target}s_availableRanges'] = None
        state[f'{target}s_dummyRanges'] = None
        state[f'_stream_{target}s'] = {f'{target}s': [], 'ranges': [],
                                      'firstOpenTS': None, 'lastOpenTS': None}
        for kind in ('fill', 'refetch', 'import'):
            state[f'_fetch_{target}s_{kind}'] = {'data': [], 'availableRanges': None,
                                              'dummyRanges': None}
    worker._Worker__ipcA = IPC()
    worker._Worker__marketData = {S: state}
    worker._Worker__taskQueue = queue.Queue()
    worker._Worker__fetchRequests = {
        'pending': {target: set() for target in TARGETS},
        'active': {target: {} for target in TARGETS},
        'pauseRequested': False, 'validBufferLength': 0, 'lastProcessTime_ns': None}
    worker._Worker__initializeFetchDispatchState()
    worker._Worker__fetchStatus = {'lastFetched': None, 'estimatedTimeOfCompletion': None}
    for target in TARGETS:
        worker._Worker__fetchStatus[f'remainingRanges_{target}'] = None
        worker._Worker__fetchStatus[f'fetchSpeed_{target}'] = None
    worker._Worker__dmConfig = {'print_Error': False, 'print_Warning': False, 'print_Update': False}
    return worker, state


def _returned(ret):
    assert ret is None, f'Unexpected original return: {ret!r}'


def _calls(worker, function):
    return [kwargs for method, args, kwargs in worker._Worker__ipcA.calls
            if method == 'sendFAR' and kwargs.get('functionID') == function]


def _row(target):
    if target == 'kline':
        return kline(source=3)
    if target == 'depth':
        return (T, T+59, *([100.0]*12), True, 3)
    if target == 'aggTrade':
        return (T, T+59, 1.0, 2.0, 1, 2, 100.0, 200.0, True, 3)
    return (T, T+59, 100.0, 10000.0, 1.1, True, 3)


def _stream_callback(target, requester):
    worker, _ = _worker()
    row = _row(target)
    method = getattr(worker, '_Worker__far_on'+target[0].upper()+target[1:]+'StreamReceival')

    def check(ret):
        _returned(ret)
        tasks = list(worker._Worker__taskQueue_stream.queue)
        if requester == 'BINANCEAPI':
            assert tasks == [{'type': 'onDataStreamReceival', 'requester': requester,
                              'requestID': None, 'params': {'symbol': S, 'streamType': target,
                                                            'streamedData': row}}]
            assert tasks[0]['params']['streamedData'] is row
        else:
            assert tasks == []
        return f'{target} 원본 데이터 참조 보존, 작업 1건' if tasks else '발신자 불일치로 작업 등록 0건'
    return lambda: method(requester, S, row), check, lambda: None


def _fetch_callback(status):
    worker, _ = _worker()
    data = [kline()] if status == 'complete' else []
    result = {'target': 'kline', 'fetchedRange': [T, T+59], 'status': status, 'data': data}

    def check(ret):
        _returned(ret)
        task = worker._Worker__taskQueue_fetch.get_nowait()
        assert worker._Worker__taskQueue_fetch.empty()
        assert task == {'type': 'saveDataFetchResult', 'requester': None, 'requestID': None,
                        'params': {'requestID': 7, **result}}
        assert task['params']['data'] is data
        return f'{status} 응답을 저장 작업 1건으로 전달, requestID=7'
    return lambda: worker._Worker__farr_getDataFetchRequestResult('BINANCEAPI', 7, result), check, lambda: None


def _save_fetch(case):
    from live.core.market_data.market import _FETCHPAUSETHRESHOLD
    worker, state = _worker()
    requests = worker._Worker__fetchRequests
    request = {'symbol': S, 'type': 'FILL', 'fetchedRanges': [], 'fetchTargetRanges': [(T, T+59)]}
    requests['active']['kline'][7] = request
    if case == 'below':
        requests['validBufferLength'] = _FETCHPAUSETHRESHOLD-2
    elif case in ('threshold', 'paused'):
        requests['validBufferLength'] = _FETCHPAUSETHRESHOLD-1
        requests['pauseRequested'] = case == 'paused'
    elif case == 'overlap':
        state['klines_availableRanges'] = [[T, T+59]]
    elif case == 'unknown':
        requests['active']['kline'].clear()
    requests['bufferedRows'] = requests['validBufferLength']
    data = [kline(source=2 if case == 'dummy' else 0)]
    task = {'params': {'requestID': 7, 'target': 'kline', 'fetchedRange': [T, T+59],
                       'status': 'complete', 'data': data}}
    before = requests['validBufferLength']

    def check(ret):
        _returned(ret)
        buffer = state['_fetch_klines_fill']
        assert not requests['active']['kline']
        if case in ('overlap', 'unknown'):
            assert not buffer['data'] and requests['validBufferLength'] == before
            assert requests['pending']['kline'] == ({S} if case == 'overlap' else set())
        else:
            assert buffer['data'] == data and buffer['availableRanges'] == [[T, T+59]]
            assert buffer['dummyRanges'] == ([[T, T+59]] if case == 'dummy' else [])
            assert requests['validBufferLength'] == before+(0 if case == 'dummy' else 1)
            assert request['fetchedRanges'] == [[T, T+59]]
        pauses = _calls(worker, 'pauseMarketDataFetch')
        assert len(pauses) == (1 if case == 'threshold' else 0)
        assert requests['pauseRequested'] == (case in ('threshold', 'paused'))
        return (f'유효 버퍼={requests["validBufferLength"]}, pause 전송={len(pauses)}, '
                f'재요청 대기={len(requests["pending"]["kline"])}')
    return lambda: worker._Worker__th_saveDataFetchResult(task), check, lambda: None


def _stream_handler(case):
    worker, state = _worker()
    stream = state['_stream_klines']
    row = kline(source=3, closed=case != 'open')
    if case in ('gap', 'reverse'):
        previous = T-180 if case == 'gap' else T
        stream.update(firstOpenTS=previous, lastOpenTS=previous)
        stream['klines'] = [kline(t=previous, source=3)]
        stream['ranges'] = [[previous, previous+59]]
    task = {'params': {'symbol': S, 'streamType': 'kline', 'streamedData': row}}
    previousRows = list(stream['klines'])

    def check(ret):
        _returned(ret)
        requests = worker._Worker__fetchRequests
        fetches = _calls(worker, 'fetchData')
        if case in ('open', 'reverse'):
            assert stream['klines'] == previousRows and not fetches
            assert not requests['pending']['kline']
        else:
            assert stream['klines'] == previousRows+[row]
            assert stream['lastOpenTS'] == T and stream['ranges'][-1] == [T, T+59]
            if case == 'gap':
                assert len(fetches) == 1
                assert fetches[0]['functionParams'] == {
                    'symbol': S, 'target': 'kline', 'fetchTargetRanges': [(T-120, T-1)]}
                active = list(requests['active']['kline'].values())
                assert len(active) == 1 and active[0]['fetchTargetRanges'] == [(T-120, T-1)]
            else:
                assert stream['firstOpenTS'] == T and requests['pending']['kline'] == {S}
                assert not fetches
        return f'스트림 버퍼={len(stream["klines"])}, 누락 구간 요청={len(fetches)}'
    return lambda: worker._Worker__th_onDataStreamReceival(task), check, lambda: None


def _send_fetch(case):
    worker, state = _worker()
    requests = worker._Worker__fetchRequests
    state['kline_firstOpenTS'] = T
    state['_stream_klines']['firstOpenTS'] = T+300
    requests['pending']['kline'].add(S)
    if case in ('active', 'missing_ts'):
        if case == 'active':
            requests['active']['kline'][7] = dict(symbol=S, type='REFETCH', fetchedRanges=[], fetchTargetRanges=[[T,T+59]])
        else:
            state['kline_firstOpenTS'] = None
        expected = []
    elif case in ('recovery', 'recovery_roundrobin', 'stopped', 'shutdown'):
        requests['pending']['kline'].clear()
        state['klines_availableRanges'] = [[T,T+5*86400-1]]
        state['klines_dummyRanges'] = ([[T,T+2*86400-1], [T+4*86400,T+4*86400+59]]
                                      if case == 'recovery_roundrobin' else [[T+60,T+119]])
        worker._Worker__scheduleMarketRecovery(S, 'kline', immediate=True)
        if case == 'recovery_roundrobin':
            requests['recovery'][(S,'kline')]['nextTS'] = T+86400
            expected = [[T+86400,T+2*86400-1]]
        elif case in ('stopped', 'shutdown'):
            if case == 'stopped':
                state['collecting'] = (False,False)
            else:
                worker._Worker__shuttingDown = True
            expected = []
        else:
            expected = [[T+60,T+119]]
    elif case == 'gaps':
        state['klines_availableRanges'] = [[T+60, T+119], [T+180, T+239]]
        expected = [(T, T+59), (T+120, T+179), (T+240, T+299)]
    elif case == 'covered':
        state['klines_availableRanges'] = [[T, T+299]]
        expected = []
    else:
        expected = [(T, T+299)]

    def check(ret):
        _returned(ret)
        fetches = _calls(worker, 'fetchData')
        if case in ('active', 'missing_ts'):
            assert requests['pending']['kline'] == {S} and not fetches
            return '활성 요청·첫 시각 대기 중 pending 보존·중복 전송 없음'
        assert not requests['pending']['kline']
        if expected:
            assert len(fetches) == 1
            assert fetches[0]['functionParams'] == {
                'symbol': S, 'target': 'kline', 'fetchTargetRanges': expected}
            active = list(requests['active']['kline'].values())
            assert len(active) == 1 and active[0] == {
                'symbol': S, 'type': 'REFETCH' if case.startswith('recovery') else 'FILL',
                'fetchedRanges': [], 'fetchTargetRanges': expected}
            assert worker._Worker__fetchStatus['remainingRanges_kline'] == sum(b-a+1 for a, b in expected)
        else:
            assert fetches == [] and requests['active']['kline'] == {}
        if case in ('stopped', 'shutdown'):
            assert not requests['recovery']
        if case.startswith('recovery'):
            recovery = requests['recovery'][(S,'kline')]
            assert recovery['attempts'] == 1 and recovery['nextTS'] == expected[-1][1]+1
            worker._Worker__pp_sendFetchRequests()
            assert len(_calls(worker, 'fetchData')) == 1
            if case == 'recovery_roundrobin':
                requests['active']['kline'].clear()
                requests['recoveryQueue'][0] = (0, recovery['serial'], S, 'kline')
                worker._Worker__pp_sendFetchRequests()
                assert _calls(worker, 'fetchData')[-1]['functionParams']['fetchTargetRanges'] == [[T+4*86400,T+4*86400+59]]
        return f'누락 범위={expected}, fetchData 전송={len(fetches)}'
    return lambda: worker._Worker__pp_sendFetchRequests(), check, lambda: None


def _constructor(invalid):
    from live.core.exchange.binance_api import BinanceAPIManager
    supplied = {'rateLimitIPSharingNumber': 99 if invalid else 5,
                'print_Update': 'invalid' if invalid else False,
                'print_Warning': False, 'print_Error': False}
    mapping = {'binanceAPIConfig.config': supplied}
    context = config_io(mapping)
    path = context.__enter__()
    assistant = IPC()
    api = BinanceAPIManager.__new__(BinanceAPIManager)

    def check(ret):
        _returned(ret)
        expected = dict(supplied, rateLimitIPSharingNumber=1 if invalid else 5,
                        print_Update=True if invalid else False)
        assert api.config_BinanceAPI == expected
        assert mapping['binanceAPIConfig.config'] == expected
        handlers = [args[0] for method, args, kwargs in assistant.calls if method == 'addFARHandler']
        assert len(handlers) == 16 and len(set(handlers)) == 16
        assert {'fetchData', 'pauseMarketDataFetch', 'continueMarketDataFetch'} <= set(handlers)
        assert api._BinanceAPIManager__binance_fetchRequests == {}
        assert api._BinanceAPIManager__binance_TWM is None
        assert api._BinanceAPIManager__binance_visionExecutor._max_workers == 20
        return f'설정 공유 수={expected["rateLimitIPSharingNumber"]}, 원본 FAR 등록={len(handlers)}'

    def cleanup():
        try:
            if hasattr(api, '_BinanceAPIManager__binance_visionSession'):
                close_exchange(api)
        finally:
            context.__exit__(None, None, None)
    return lambda: BinanceAPIManager.__init__(api, path, assistant), check, cleanup


def _pause_continue(pause, authorized):
    api = exchange()
    api._BinanceAPIManager__binance_fetchRequests_dmCausePause = not pause
    method = api._BinanceAPIManager__far_pauseMarketDataFetch if pause else api._BinanceAPIManager__far_continueMarketDataFetch

    def check(ret):
        _returned(ret)
        expected = pause if authorized else not pause
        assert api._BinanceAPIManager__binance_fetchRequests_dmCausePause is expected
        return f'요청자={"DATAMANAGER" if authorized else "GUI"}, pause={expected}'
    return lambda: method('DATAMANAGER' if authorized else 'GUI'), check, lambda: close_exchange(api)


def _initialize(backup):
    api = exchange()
    prior = api._BinanceAPIManager__binance_TWM_StreamingData.pop(S)
    prior['klines']['buffer'].append(kline())
    subscriptions = [{'subscriber': 'DIAGNOSTIC', 'subscriptionID': 7}]
    if backup:
        api._BinanceAPIManager__binance_TWM_StreamingData_SubscriptionsBackUp[S] = subscriptions

    def check(ret):
        _returned(ret)
        state = api._BinanceAPIManager__binance_TWM_StreamingData[S]
        assert state is not prior
        assert [state[key] for key in ('pricePrecision', 'quantityPrecision', 'quotePrecision')] == [2, 3, 8]
        for target in TARGETS:
            stream = state[target+'s']
            assert stream['buffer'] == [] and stream[target+'s'] == {} and not stream['waitingFetch']
        if backup:
            assert state['subscriptions'] is subscriptions
            assert S not in api._BinanceAPIManager__binance_TWM_StreamingData_SubscriptionsBackUp
        else:
            assert [item['subscriber'] for item in state['subscriptions']] == ['DATAMANAGER', 'TRADEMANAGER']
        return f'4종 스트림 상태 초기화, 구독 {len(state["subscriptions"])}건'
    return lambda: api._BinanceAPIManager__initializeStreamingDataForSymbol(S), check, lambda: close_exchange(api)


def _process_symbol(case):
    api = exchange()
    requests = api._BinanceAPIManager__binance_fetchRequests
    if case == 'empty':
        requests[S] = {}
    else:
        task = {'source': 'VISION', 'status': 'formatted',
                'fetchTarget': (None, [(T, T+59)]), 'data': [[kline()]]}
        request = {'requestID': 7, '_status': 'GBVF_waiting' if case == 'waiting' else 'handleTasks',
                   '_tasks': [task], '_GBVFFuture': Future() if case == 'waiting' else None}
        requests[S] = {('kline', 'dm'): deque([request])}
        if case == 'priority':
            streamRequest = {'requestID': None, '_status': 'handleTasks',
                             '_tasks': [{'source': 'REST', 'status': 'complete'}]}
            requests[S][('kline', 'stream')] = deque([streamRequest])
            api._BinanceAPIManager__binance_TWM_StreamingData[S]['klines']['waitingFetch'] = True

    def check(ret):
        _returned(ret)
        if case in ('empty', 'formatted'):
            assert requests[S] == {}
            if case == 'formatted':
                sent = [kwargs for method, args, kwargs in api.ipcA.calls if method == 'sendFARR']
                assert len(sent) == 1 and sent[0]['requestID'] == 7
                assert sent[0]['complete'] is True and sent[0]['functionResult']['data'] == [kline()]
                assert task['status'] == 'complete'
        elif case == 'priority':
            assert set(requests[S]) == {('kline', 'dm')}
            assert requests[S][('kline', 'dm')][0] is request
            assert not api._BinanceAPIManager__binance_TWM_StreamingData[S]['klines']['waitingFetch']
            assert task['status'] == 'formatted'
        else:
            assert request['_status'] == 'GBVF_waiting' and not request['_GBVFFuture'].done()
            assert task['status'] == 'formatted'
        status = {'empty': '처리할 요청 없음', 'formatted': '전송 완료 1건',
                  'priority': '실시간 우선 처리, 과거 수집 대기', 'waiting': '파일 목록 대기 유지'}
        return f'남은 요청 분류={len(requests[S])}, {status[case]}'
    return lambda: api._BinanceAPIManager__processSymbolFetchRequests(S), check, lambda: close_exchange(api)


def _generate(case):
    api = exchange()
    date = datetime.fromtimestamp(T, timezone.utc).strftime('%Y-%m-%d')
    file = f'BTCUSDT-1m-{date}.zip'
    if case == 'coverage':
        target, files, kind, ranges = 'kline', [file], 'timestamp', [(T, T+86459)]
    elif case == 'missing':
        target, files, kind, ranges = 'depth', ['not-an-archive.zip'], 'timestamp', [(T, T+59)]
    elif case == 'ids':
        target, files, kind, ranges = 'aggTrade', None, 'aggTID', [(123, 125)]
    elif case == 'metric':
        target, files, kind, ranges = 'metric', [file], 'timestamp', [(T, T+299)]
    else:
        target, files, kind, ranges = 'kline', [], 'timestamp', []

    def check(ret):
        assert isinstance(ret, list), repr(ret)
        if case == 'coverage':
            assert len(ret) == 2
            assert ret[0]['source'] == 'VISION' and ret[0]['status'] == 'pending'
            assert ret[0]['fetchTarget'] == (file, [[T, T+86399]])
            assert ret[1] == {'source': 'REST', 'status': 'pending', 'fetchTarget': [T+86400, T+86459], 'data': None}
        elif case == 'missing':
            assert ret == [{'source': 'VISION', 'status': 'fetched', 'dummyFill': True,
                            'fetchTarget': (None, [[T, T+59]]), 'data': []}]
        elif case == 'ids':
            assert ret == [{'source': 'REST', 'status': 'pending',
                            'fetchTarget': ('aggTID', [123, 125]), 'data': []}]
        elif case == 'metric':
            assert len(ret) == 1 and ret[0]['source'] == 'VISION' and not ret[0]['dummyFill']
            assert ret[0]['fetchTarget'] == (file, [[T, T+299]])
        else:
            assert ret == []
        return f'원본 작업 {len(ret)}건, 소스={[task["source"] for task in ret]}'
    return lambda: api._BinanceAPIManager__generateFetchTasks(target, files, kind, ranges), check, lambda: close_exchange(api)


def run(bench):
    for target in TARGETS:
        name = 'Worker.__far_on'+target[0].upper()+target[1:]+'StreamReceival'
        for requester, label in (('BINANCEAPI', '정상 BINANCEAPI 입력 1건'), ('GUI', '다른 요청자 경계: 입력 폐기')):
            bench(name, label, lambda target=target, requester=requester: _stream_callback(target, requester), repeats=11)
    for status in ('complete', 'terminate'):
        bench('Worker.__farr_getDataFetchRequestResult', f'{status} 응답과 데이터 참조 보존',
              lambda status=status: _fetch_callback(status), repeats=11)
    labels = {'below': 'pause 임계값 바로 아래', 'threshold': 'pause 임계값 정확히 도달',
              'paused': '기존 pause 상태에서 중복 전송 방지', 'dummy': '더미 데이터와 유효 행 수 구분',
              'overlap': '이미 저장된 범위 중복: 재요청 대기', 'unknown': '만료된 requestID 경계'}
    for case, label in labels.items():
        bench('Worker.__th_saveDataFetchResult', label, lambda case=case: _save_fetch(case), repeats=11)
    for case, label in (('first', '첫 닫힌 봉: 히스토리 대기 등록'), ('gap', '두 분 누락: 정확한 보충 범위'),
                        ('reverse', '역방향 중복 봉 폐기'), ('open', '미완료 봉 폐기')):
        bench('Worker.__th_onDataStreamReceival', label, lambda case=case: _stream_handler(case), repeats=11)
    for case, label in (('initial', '가용 이력 없음: 전체 범위 요청'), ('gaps', '선두·내부·후미 누락 3개'),
                        ('covered', '완전 수집된 범위: 전송 없음'), ('active', '활성 refetch 중 pending 유지'),
                        ('missing_ts', '첫 시각 조회 중 pending 유지'), ('recovery', '미게시 원본 후속 재시도·즉시 중복 금지'),
                        ('recovery_roundrobin', '하루 상한·복구 cursor 순환'), ('stopped', '수집 비활성 복구 취소'),
                        ('shutdown', '종료 중 복구 취소')):
        bench('Worker.__pp_sendFetchRequests', label, lambda case=case: _send_fetch(case), repeats=11)
    for invalid in (False, True):
        bench('BinanceAPIManager.__init__', '잘못된 설정 기본값 복원' if invalid else '정상 설정 및 FAR 16개 등록',
              lambda invalid=invalid: _constructor(invalid), repeats=3)
    for pause in (True, False):
        name = 'BinanceAPIManager.__far_'+('pause' if pause else 'continue')+'MarketDataFetch'
        for authorized in (True, False):
            bench(name, 'DATAMANAGER 플래그 변경' if authorized else '권한 없는 요청자 경계',
                  lambda pause=pause, authorized=authorized: _pause_continue(pause, authorized), repeats=11)
    for backup in (False, True):
        bench('BinanceAPIManager.__initializeStreamingDataForSymbol', '기존 구독 백업 복원' if backup else '기본 스트림·구독 생성',
              lambda backup=backup: _initialize(backup), repeats=11)
    for case, label in (('formatted', '포맷 완료 데이터의 원본 IPC 전달·요청 종료'),
                        ('priority', 'stream 요청 우선 완료, dm 보존'),
                        ('waiting', '완료되지 않은 실제 Future 대기'), ('empty', '빈 요청 목록 경계')):
        bench('BinanceAPIManager.__processSymbolFetchRequests', label,
              lambda case=case: _process_symbol(case), repeats=11)
    for case, label in (('coverage', 'VISION 하루와 누락 REST 1분 분리'), ('missing', 'depth 파일 없음: 더미 작업'),
                        ('ids', 'aggTrade ID 경계 보존'), ('metric', 'metric 파일 가용 범위'),
                        ('empty', '빈 수집 범위 경계')):
        bench('BinanceAPIManager.__generateFetchTasks', label, lambda case=case: _generate(case), repeats=11)
