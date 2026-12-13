"""Bounded public BTCUSDT source for the opt-in collection speed diagnostic.

No service constructor, credentials, retry, file, database or trading access.
Profiling observes original methods; it never replaces a production method.
"""

from collections import deque
from datetime import datetime, timezone
import asyncio
import hashlib
import io
import json
from multiprocessing.reduction import ForkingPickler
import sys
import time
import zipfile


DAY = '2026-12-06'
VISION_BASE = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/'
STREAM_URL = ('wss://fstream.binance.com/market/stream?streams='
              'btcusdt_perpetual@continuousKline_1m')


def _get(session, url, limit, params=None):
    """Single public GET, bounded response, no redirect or retry."""
    began = time.perf_counter_ns()
    with session.get(url, params=params, timeout=(5, 20),
                     stream=True, allow_redirects=False) as response:
        if response.status_code != 200:
            raise RuntimeError(f'Public HTTP {response.status_code}; no retry')
        data = bytearray()
        for part in response.iter_content(65536):
            if len(data) + len(part) > limit:
                raise ValueError('Public response byte limit exceeded')
            data.extend(part)
    return bytes(data), began, time.perf_counter_ns()


def _measure(assistant, callback, stamps, kind, sample_id, reports, source_bytes, source=None):
    """Record exact original IPC call/return; serialize size outside its timing."""
    from common.comm import ipc
    from live.core.exchange.binance_api import FORMATTEDDATATYPE_FETCHED, FORMATTEDDATATYPE_STREAMED
    captured = []
    send_far = type(assistant).sendFAR.__code__
    send_farr = type(assistant).sendFARR.__code__
    current = {}

    def profile(frame, event, arg):
        code = frame.f_code
        if event == 'return' and code.co_name == '__processTWMStreamMessages_Kline':
            stamps['transform_end_ns'] = time.perf_counter_ns()
        if code not in (send_far, send_farr):
            return
        if event == 'call' and frame.f_locals.get('targetProcess') == 'DATAMANAGER':
            values = frame.f_locals
            item = dict(stamps)
            item['ipc_send_ns'] = time.perf_counter_ns()
            item.setdefault('transform_end_ns', item['ipc_send_ns'])
            if code is send_farr:
                result = values['functionResult']
                rows = result['data']
                envelope = ('BINANCEAPI', ipc._MESSAGETYPE_FARR,
                            (result, values['requestID'], values['complete']))
            else:
                params = values['functionParams']
                rows = [params['kline']]
                envelope = ('BINANCEAPI', ipc._MESSAGETYPE_FAR,
                            (values['functionID'], params, None))
            current[id(frame)] = (item, rows, envelope)
        elif event == 'return' and id(frame) in current:
            item, rows, envelope = current.pop(id(frame))
            item['ipc_enqueued_ns'] = time.perf_counter_ns()
            captured.append((item, rows, envelope))

    previous = sys.getprofile()
    try:
        sys.setprofile(profile)
        callback()
    finally:
        sys.setprofile(previous)
    if len(captured) != 1:
        raise RuntimeError(f'Expected one original {kind} IPC dispatch, got {len(captured)}')
    item, rows, envelope = captured[0]
    if not rows or any(not row[11] or row[12] not in
                       (FORMATTEDDATATYPE_FETCHED, FORMATTEDDATATYPE_STREAMED) for row in rows):
        raise ValueError('Original closed source rows invalid')
    reports.put({'type': 'sample', 'kind': kind, 'sample_id': sample_id,
                 'rows': list(rows), 'stamps': item, 'source_bytes': source_bytes,
                 'ipc_pickle_bytes': len(ForkingPickler.dumps(envelope)),
                 'count': len(rows), 'source': source or {},
                 'timing_observer': 'sys.setprofile'})
    return item


def producer(channels, reports, ready, start, stop, complete,
             mode, day, samples, timeout):
    """Spawn target. Main supplies real IPC queues and explicit start/stop gates."""
    from common.comm import ipc
    from live.core.exchange.binance_api import BinanceAPIManager
    from live.core.exchange.binance_api import _BINANCE_TWM_STREAMDATATYPE_FLAGS
    assistant = None
    stage = 'configuration'
    deadline = time.monotonic() + timeout

    def permitted():
        if stop.is_set():
            raise RuntimeError('Parent stopped source')
        if time.monotonic() >= deadline:
            raise TimeoutError('Public source observation deadline')

    def wait_start():
        while not start.wait(0.02):
            permitted()

    try:
        if mode not in ('history', 'stream') or day != DAY or samples not in (2, 3):
            raise ValueError('Only fixed BTCUSDT day and 2..3 public stream closes supported')
        if not 30 <= timeout <= 600:
            raise ValueError('Source deadline must be 30..600 seconds')
        assistant = ipc.IPCAssistant('BINANCEAPI', channels)
        api = BinanceAPIManager.__new__(BinanceAPIManager)
        api.ipcA = assistant
        api.config_BinanceAPI = {'print_Update': True, 'print_Warning': True, 'print_Error': True}
        api._BinanceAPIManager__binance_visionExecutor = None
        api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
        from test_live_history_writer import prepare_fetch_dispatch
        prepare_fetch_dispatch(api)
        api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols = {
            'BTCUSDT': {'pricePrecision': 2, 'quantityPrecision': 3, 'quotePrecision': 8}}
        api._BinanceAPIManager__binance_TWM_StreamingData = {}
        api._BinanceAPIManager__binance_TWM_StreamingData_SubscriptionsBackUp = {}
        api._BinanceAPIManager__initializeStreamingDataForSymbol('BTCUSDT')
        state = api._BinanceAPIManager__binance_TWM_StreamingData['BTCUSDT']
        # Isolated diagnostic has only a DATAMANAGER subscriber and no trader.
        state['subscriptions'] = [sub for sub in state['subscriptions']
                                  if sub['subscriber'] == 'DATAMANAGER']
        connection = {'connectionID': 1, 'buffer': deque()}
        api._BinanceAPIManager__binance_TWM_Connections = {1: connection}
        api._BinanceAPIManager__binance_TWM_StreamHandlers = {
            'continuous_kline': api._BinanceAPIManager__processTWMStreamMessages_Kline}

        def announce_boundary(row, stamps, byte_count):
            # This real, REST-formatted closed row seeds the announcement state.
            # Its FETCHED source is preserved; it is never relabeled STREAMED.
            state['klines']['klines'][row[0]] = row
            state['updatedTypes'] = _BINANCE_TWM_STREAMDATATYPE_FLAGS['continuous_kline']
            _measure(assistant, api._BinanceAPIManager__processTWMStreamMessages,
                     stamps, 'boundary', 'boundary', reports, byte_count)

        if mode == 'history':
            import requests
            lower = int(datetime(2026, 12, 6, tzinfo=timezone.utc).timestamp())
            stage = 'public_boundary_download'
            file = f'data/futures/um/daily/klines/BTCUSDT/1m/BTCUSDT-1m-{DAY}.zip'
            with requests.Session() as session:
                session.trust_env = False
                session.auth = None
                session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
                permitted()
                raw, seed_begin, seed_received = _get(
                    session, 'https://fapi.binance.com/fapi/v1/klines', 8192,
                    {'symbol': 'BTCUSDT', 'interval': '1m', 'startTime': (lower + 86400) * 1000,
                     'endTime': (lower + 86400 + 59) * 1000, 'limit': 1})
            seed = json.loads(raw)
            if (len(seed) != 1 or seed[0][0] != (lower + 86400) * 1000
                    or seed[0][6] != (lower + 86400 + 60) * 1000 - 1):
                raise ValueError('Public boundary is not the exact next closed minute')
            seed_task = {'status': 'fetched', 'fetchTarget': None,
                         'data': ((lower + 86400, lower + 86400 + 59), seed)}
            seed_stamps = {'source_start_ns': seed_begin, 'receive_ns': seed_received,
                           'transform_begin_ns': time.perf_counter_ns()}
            api._BinanceAPIManager__handleFetchTask_REST_kline(
                'BTCUSDT', 'stream', seed_task, True, None)
            seed_stamps['transform_end_ns'] = time.perf_counter_ns()
            boundary = state['klines']['buffer'].pop()
            reports.put({'type': 'setup', 'first_open': lower, 'mode': mode,
                         'archive_url': VISION_BASE + file, 'boundary_open': boundary[0]})

            failures = []

            def send_history(requester, requestID, symbol, target, fetchTargetRanges):
                nonlocal stage
                stage = 'public_history_download'
                if requester != 'DATAMANAGER' or symbol != 'BTCUSDT' or target != 'kline':
                    raise ValueError('Unexpected original Worker history request')
                if list(map(tuple, fetchTargetRanges)) != [(lower, lower + 86399)]:
                    raise ValueError('Original Worker requested a different fixed-day range')
                permitted()
                with requests.Session() as session:
                    session.trust_env = False
                    session.auth = None
                    session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
                    checksum, _, _ = _get(session, VISION_BASE + file + '.CHECKSUM', 4096)
                    permitted()
                    stop.wait(1.1)
                    permitted()
                    payload, began, received = _get(session, VISION_BASE + file, 2 * 1024**2)
                if hashlib.sha256(payload).hexdigest() != checksum.decode('ascii').split()[0]:
                    raise ValueError('Public archive checksum mismatch')
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    entries = archive.infolist()
                    if (len(entries) != 1 or entries[0].file_size > 4 * 1024**2
                            or not entries[0].filename.endswith('.csv')):
                        raise ValueError('Public kline archive metadata exceeds bounds')
                stage = 'original_history_dispatch'
                task = {'status': 'fetched', 'fetchTarget': (file, [(lower, lower + 86399)]),
                        'data': payload}
                stamps = {'source_start_ns': began, 'receive_ns': received,
                          'transform_begin_ns': time.perf_counter_ns()}
                _measure(assistant, lambda: api._BinanceAPIManager__handleFetchTask_VISION_kline(
                    'BTCUSDT', 'dm', task, True, requestID), stamps,
                    'history', 'history', reports, len(payload),
                    {'url': VISION_BASE + file, 'zip_bytes': len(payload),
                     'download_s': (received - began) / 1e9,
                     'note': 'ZIP HTTP time; checksum and REST boundary excluded'})
                if task['status'] != 'complete':
                    raise RuntimeError('Original history handler did not complete')
                complete.set()

            def fetch(*args, **kwargs):
                # IPC deliberately catches callback exceptions; retain the exact
                # failure for the producer's outer reporting boundary instead.
                try:
                    send_history(*args, **kwargs)
                except Exception as error:
                    failures.append(error)

            assistant.addFARHandler('fetchData', fetch, executionThread=ipc._THREADTYPE_MT,
                                    immediateResponse=False)
            ready.set()
            wait_start()
            announce_boundary(boundary, seed_stamps, len(raw))
            while not complete.is_set():
                permitted()
                assistant.processFARs()
                if failures:
                    raise failures[0]
                stop.wait(0.005)
        else:
            stage = 'public_stream'

            async def stream():
                from websockets.legacy.client import connect
                count, frames, frame_bytes = 0, 0, 0
                decode_total_ns, format_total_ns = 0, 0
                first_closed = None
                async with connect(STREAM_URL, open_timeout=5, close_timeout=2,
                                   ping_interval=None, max_size=65536, max_queue=32) as websocket:
                    while count < samples:
                        permitted()
                        frame = await asyncio.wait_for(websocket.recv(),
                                                       min(10, max(0.1, deadline - time.monotonic())))
                        received = time.perf_counter_ns()
                        message = json.loads(frame)
                        parsed = time.perf_counter_ns()
                        data = message.get('data', {})
                        if (data.get('e') != 'continuous_kline' or data.get('ps') != 'BTCUSDT'
                                or data.get('ct') != 'PERPETUAL' or data.get('k', {}).get('i') != '1m'):
                            raise ValueError('Unexpected public stream frame')
                        frames += 1
                        size = len(frame.encode('utf-8')) if isinstance(frame, str) else len(frame)
                        frame_bytes += size
                        decode_total_ns += parsed - received
                        closed = data['k']['x'] is True
                        if closed and first_closed is None:
                            first_closed = int(data['k']['t'] // 1000)
                            reports.put({'type': 'setup', 'first_open': first_closed,
                                         'mode': mode, 'stream_url': STREAM_URL})
                            ready.set()
                            while not start.is_set():
                                permitted()
                                await asyncio.sleep(0.02)
                        stamps = {'source_start_ns': received, 'receive_ns': received,
                                  'parsed_ns': parsed, 'transform_begin_ns': time.perf_counter_ns()}
                        connection['buffer'].append(message)
                        if closed:
                            if count and int(data['k']['t'] // 1000) != first_closed + count * 60:
                                raise ValueError('Noncontinuous real closed public stream')
                            def dispatch_closed():
                                api._BinanceAPIManager__processTWMStreamMessages()
                                # Honor the original 100ms announcement gate;
                                # leave real timestamps and flags untouched.
                                while state['klines']['klines']:
                                    permitted()
                                    time.sleep(0.005)
                                    api._BinanceAPIManager__processTWMStreamMessages()

                            measured = _measure(
                                assistant, dispatch_closed,
                                stamps, 'stream', f'stream_{count}', reports, size,
                                {'url': STREAM_URL, 'frame_bytes': size,
                                 'source_start': 'local websocket.recv return; exchange transport excluded'})
                            count += 1
                        else:
                            api._BinanceAPIManager__processTWMStreamMessages()
                        format_total_ns += ((measured['transform_end_ns'] if closed else time.perf_counter_ns())
                                            - stamps['transform_begin_ns'])
                reports.put({'type': 'source_summary', 'frames': frames,
                             'closed_frames': count, 'frame_bytes': frame_bytes,
                             'decode_total_ns': decode_total_ns,
                             'original_handler_total_ns': format_total_ns})

            asyncio.run(stream())
            complete.set()
        while not stop.wait(0.02):
            permitted()
            assistant.processFARs()
    except Exception as error:
        reports.put({'type': 'error', 'stage': stage,
                     'class': type(error).__name__, 'detail': str(error)})
    finally:
        if assistant is not None:
            assistant.terminate()
        for channel in channels.values():
            channel.cancel_join_thread()
            channel.close()
