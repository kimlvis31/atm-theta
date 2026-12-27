"""Offline metric failure checkpoints; optional independent one-request probe.

Run through tests/run_tests.py test_live_multisymbol_http. Network access is
disabled unless ATM_MULTI_HTTP=ont, pair, or restart_archive. Probes are independent of collectors.
ATM_STAGE_SOURCE selects the checkout before any live-module imports. Optional
ATM_FIRST_OPEN_SPEED=1 benchmarks received first-open ZIPs (one warmup and five
samples per scope). Add ATM_FIRST_OPEN_MEMORY=1 in a separate invocation for
one tracemalloc measurement per scope instead of timings. No network/DB used.
ATM_MEMORY_DIAGNOSTIC_SPEED=1 compares unchanged HEAD and candidate diagnostic
methods with fixed offline 50-symbol inputs; raw scan/full-format samples print.
ATM_BINANCE_TIMEOUT_SPEED=1 compares unchanged 00da98e and candidate Binance timeout paths.
ATM_CONNECTION_DIAGNOSTIC_SPEED=1 compares unchanged HEAD and candidate connection
checks and initialized available/unavailable/recovery paths with offline inputs.
ATM_FIRST_OPEN_1122_SPEED=1 compares unchanged 52ddc02 and candidate first-open
search and full queue paths with offline normal and structured -1122 responses.
ATM_METRIC_READY_SPEED=1 compares unchanged 8b1edeb and candidate Metric waiting
handler, symbol processing and full scheduler paths with identical offline inputs.
"""
import json
import io
import math
import os
import time
import unittest
import zipfile
from collections import deque
from datetime import datetime, timezone
from unittest.mock import Mock, patch


FIRST_OPEN_SOURCE = None
if os.environ.get('ATM_FIRST_OPEN_SPEED') == '1' and os.environ.get('ATM_MULTI_HTTP') is not None:
    raise ValueError('First-open benchmark must run without ATM_MULTI_HTTP')
if os.environ.get('ATM_STAGE_SOURCE'):
    from test_live_stage_speed import select_source
    FIRST_OPEN_SOURCE = str(select_source())


START = 1797173700  # 2026-12-13 23:55 KST / 14:55 UTC.


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


class FirstOpenZIPCheckpoint(unittest.TestCase):
    """Original DBVF-completion method, deterministic ZIPs and no network or DB."""
    def archive(self, target, count, header=True, large=False):
        order = list(range(count))
        order = list(reversed(order[count//3:]+order[:count//3]))
        boundary_ms = ((2**53)//60000+1)*60000
        base_ms = boundary_ms-1 if large and target == 'aggTrade' else START*1000+17000
        first = base_ms//1000
        interval = 300 if target == 'metric' else 60
        expected = first//interval*interval
        headers = {'depth': 'timestamp,percentage,depth,notional',
                   'metric': 'create_time,symbol,sum_open_interest,sum_open_interest_value',
                   'aggTrade': 'agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker'}
        lines = ['', headers[target], ''] if header else ['', '']
        for index in order:
            stamp_ms = base_ms+index*60000
            if target == 'aggTrade':
                row = f'9007199254740993,1e25,1e20,9007199254740994,9007199254740995,{stamp_ms},true'
            else:
                date = datetime.fromtimestamp(stamp_ms//1000, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
                row = (f'{date},1,9007199254740993,1e25' if target == 'depth' else
                       f'{date},BTCUSDT,9007199254740993,1e25')
            lines.append(row)
            if index % 127 == 0:
                lines.append('')
        lines.append('')
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w') as archive:
            info = zipfile.ZipInfo('deterministic.csv', date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, '\n'.join(lines)+'\n')
        return output.getvalue(), expected

    def api(self, assistant):
        from live.core.exchange.binance_api import BinanceAPIManager
        api = BinanceAPIManager.__new__(BinanceAPIManager)
        api.ipcA = assistant
        api._BinanceAPIManager__binance_firstOpenTSSearchRequests = {}
        api._BinanceAPIManager__binance_firstOpenTSSearchQueue = {}
        api._BinanceAPIManager__binance_firstOpenTSSearchQueue_lastUpdated_ns = 0
        api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols = {}
        api._BinanceAPIManager__binance_visionExecutor = None
        api._BinanceAPIManager__binance_fetchRequests_currentTarget = None
        return api

    def completed(self, api, symbol, target, request_id, payload):
        from concurrent.futures import Future
        api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols[symbol] = {'status': 'TRADING'}
        api._BinanceAPIManager__far_addFirstOpenTSSearchRequest('DATAMANAGER', request_id, symbol, target)
        request = api._BinanceAPIManager__binance_firstOpenTSSearchRequests[symbol][target]
        future = Future()
        future.set_result(payload)
        request.update(_status='DBVF_waiting', _DBVFFuture=future)

    def assert_clean(self, api):
        self.assertFalse(api._BinanceAPIManager__binance_firstOpenTSSearchRequests)
        self.assertFalse(api._BinanceAPIManager__binance_firstOpenTSSearchQueue)

    def test_first_open_zip_boundaries(self):
        class Boundary:
            def __init__(self):
                self.messages = []
            def sendFARR(self, **message):
                self.messages.append(message)
        for target in ('depth', 'metric', 'aggTrade'):
            for header in (False, True):
                with self.subTest(target=target, header=header):
                    payload, expected = self.archive(target, 19, header, large=True)
                    boundary = Boundary()
                    api = self.api(boundary)
                    self.completed(api, 'BTCUSDT', target, 7, payload)
                    api._BinanceAPIManager__updateFirstOpenTSSearchQueues()
                    api._BinanceAPIManager__processFirstOpenTSSearchRequests()
                    self.assertEqual(boundary.messages, [dict(targetProcess='DATAMANAGER', requestID=7,
                        functionResult=dict(symbol='BTCUSDT', target=target, firstOpenTS=expected))])
                    self.assert_clean(api)

    @unittest.skipUnless(os.environ.get('ATM_FIRST_OPEN_SPEED') == '1', 'Explicit first-open benchmark required')
    def test_first_open_speed(self):
        import queue
        from pathlib import Path
        from common.comm import ipc
        from live.core.exchange import binance_api
        if FIRST_OPEN_SOURCE is None:
            self.fail('ATM_STAGE_SOURCE must select an explicit checkout')
        self.assertTrue(Path(binance_api.__file__).resolve().is_relative_to(Path(FIRST_OPEN_SOURCE)))
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Do not combine with public network probes')
        payloads = {target: self.archive(target, 6000, large=True)
                    for target in ('depth', 'metric', 'aggTrade')}
        memory = os.environ.get('ATM_FIRST_OPEN_MEMORY') == '1'
        channels = {name: queue.Queue() for name in ('BINANCEAPI', 'DATAMANAGER')}
        sender = ipc.IPCAssistant('DATAMANAGER', channels)
        receiver = ipc.IPCAssistant('BINANCEAPI', channels)
        api = self.api(receiver)
        receiver.addFARHandler('getFirstOpenTS', api._BinanceAPIManager__far_addFirstOpenTSSearchRequest,
                               executionThread=ipc._THREADTYPE_MT, immediateResponse=False)
        samples, peaks = {}, {}
        try:
            for scope in ('depth', 'metric', 'aggTrade', 'full_queue'):
                seconds = []
                for iteration in range(1 if memory else 6):
                    results, expected = [], {}
                    cases = [(f'SYMBOL{index}', target) for index in range(3)
                             for target in payloads] if scope == 'full_queue' else [('SYMBOL0', scope)]
                    # Registration, done futures and ZIP generation are outside every measurement.
                    for symbol, target in cases:
                        api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols[symbol] = {'status': 'TRADING'}
                        rid = sender.sendFAR('BINANCEAPI', 'getFirstOpenTS', dict(symbol=symbol, target=target),
                                             farrHandler=lambda responder, requestID, value: results.append((requestID, responder, value)))
                        expected[rid] = dict(symbol=symbol, target=target, firstOpenTS=payloads[target][1])
                    deadline = time.monotonic()+2
                    while sum(request is not None for requests in api._BinanceAPIManager__binance_firstOpenTSSearchRequests.values()
                              for request in requests.values()) < len(cases):
                        receiver.processFARs()
                        if time.monotonic() >= deadline:
                            self.fail('Offline FAR registration timed out')
                        time.sleep(0)
                    from concurrent.futures import Future
                    for symbol, target in cases:
                        request = api._BinanceAPIManager__binance_firstOpenTSSearchRequests[symbol][target]
                        future = Future()
                        future.set_result(payloads[target][0])
                        request.update(_status='DBVF_waiting', _DBVFFuture=future)
                    api._BinanceAPIManager__binance_firstOpenTSSearchQueue_lastUpdated_ns = 0
                    if scope != 'full_queue':
                        api._BinanceAPIManager__updateFirstOpenTSSearchQueues()
                    if memory:
                        import tracemalloc
                        tracemalloc.start()
                    started = time.perf_counter()
                    try:
                        if scope == 'full_queue':
                            api._BinanceAPIManager__updateFirstOpenTSSearchQueues()
                        api._BinanceAPIManager__processFirstOpenTSSearchRequests()
                        processed = time.perf_counter()
                        if scope == 'full_queue':
                            deadline = time.monotonic()+2
                            while len(results) < len(expected):
                                sender.processFARRs()
                                if time.monotonic() >= deadline:
                                    self.fail('Offline FARR delivery timed out')
                                time.sleep(0)
                        ended = time.perf_counter()
                    finally:
                        if memory:
                            current, peak = tracemalloc.get_traced_memory()
                            tracemalloc.stop()
                    if memory:
                        peaks[scope] = dict(current_bytes=current, peak_bytes=peak, iterations=1)
                    elif iteration:
                        seconds.append((ended if scope == 'full_queue' else processed)-started)
                    # Single-ZIP FARR delivery is validated outside the method-only timing.
                    deadline = time.monotonic()+2
                    while len(results) < len(expected):
                        sender.processFARRs()
                        if time.monotonic() >= deadline:
                            self.fail('Offline FARR validation timed out')
                        time.sleep(0)
                    self.assertEqual({rid: value for rid, responder, value in results}, expected)
                    self.assertTrue(all(responder == 'BINANCEAPI' for rid, responder, value in results))
                    self.assertEqual(len(results), len(expected))
                    self.assert_clean(api)
                samples[scope] = seconds
            print(('FIRST_OPEN_MEMORY_JSON ' if memory else 'FIRST_OPEN_SPEED_JSON ')+json.dumps(dict(
                source=FIRST_OPEN_SOURCE, module=str(Path(binance_api.__file__).resolve()),
                method='BinanceAPIManager.__processFirstOpenTSSearchRequests',
                rows_per_zip=6000, full_queue_symbols=3, full_queue_requests=9,
                inputs={target: dict(zip_bytes=len(payload), first_open_epoch=expected_epoch)
                        for target, (payload, expected_epoch) in payloads.items()},
                warmups_per_scope=0 if memory else 1, samples_seconds=None if memory else samples,
                memory=peaks if memory else None, external_requests=0, database_access=False,
                scope='Single ZIP: original method through sendFARR enqueue; full_queue: actual search queue update '
                      'through original method and real local IPC FARR callback. Inputs/registration/setup/validation excluded. '
                      'tracemalloc runs separately once per scope; excludes ZIP input allocation and native/RSS memory.')), flush=True)
        finally:
            receiver.terminate()
            sender.terminate()


class MetricHTTPCheckpoint(unittest.TestCase):
    def setUp(self):
        from live.core.exchange.binance_api import BinanceAPIManager
        self.api = BinanceAPIManager.__new__(BinanceAPIManager)
        self.api._BinanceAPIManager__binance_fetchBlock = False
        # Match the metric state created by __initializeStreamingDataForSymbol.
        self.api._BinanceAPIManager__binance_TWM_StreamingData = {
            'ONTUSDT': {'metrics': {'metrics': {}, 'waitingFetch': False, 'buffer': [],
                                   'lastStream': None, 'lastInterval': None,
                                   'pollingStandBy': None, 'pollingRetry': None},
                        'updatedTypes': 0b0000}}
        self.rate = Mock(return_value=True)
        self.api._BinanceAPIManager__checkAPIRateLimit = self.rate
        self.logger = Mock()
        self.api._BinanceAPIManager__logger = self.logger
        self.client = Mock()
        self.api._BinanceAPIManager__binance_client_default = self.client
        self.task = {'status': 'pending', 'fetchTarget': (START + 60, START + 119)}

    def invoke(self):
        self.api._BinanceAPIManager__handleFetchTask_REST_metric(
            'ONTUSDT', 'poll', self.task, True, 7)

    def assert_blocked(self):
        self.assertTrue(self.api._BinanceAPIManager__binance_fetchBlock)
        self.assertEqual(self.task['status'], 'pending')
        self.assertEqual(self.task['fetchTarget'], (START + 60, START + 119))
        self.assertNotIn('data', self.task)
        self.rate.assert_called_once_with(limitType='REQUEST_WEIGHT', weight=0,
                                          extraOnly=True, apply=True)
        self.logger.assert_called_once()
        return self.logger.call_args.kwargs['message']

    def test_falsey_http_error_retains_allowlisted_metadata(self):
        class FalseyResponse:
            status_code = 429
            headers = {'Retry-After': '60', 'X-MBX-USED-WEIGHT-1M': '1234',
                       'Date': 'Mon, 14 Dec 2026 00:00:00 GMT',
                       'Authorization': 'secret-header-marker',
                       'Set-Cookie': 'secret-cookie-marker'}
            url = 'https://private.invalid/?token=secret-url-marker'

            def __bool__(self):
                return False

        error = RuntimeError('controlled rate-limit failure')
        error.response = FalseyResponse()
        error.status_code = None
        self.client.futures_open_interest_hist.side_effect = error
        self.invoke()
        message = self.assert_blocked()
        for field in (' * Endpoint:       openInterestHist',
                      f' * Start Time Ms:  {START * 1000}',
                      f' * End Time Ms:    {(START + 299) * 1000}',
                      ' * HTTP Status:    429', ' * Retry-After:    60',
                      ' * Used Weight 1m: 1234',
                      ' * Server Date:    Mon, 14 Dec 2026 00:00:00 GMT'):
            self.assertIn(field, message)
        for secret in ('secret-header-marker', 'secret-cookie-marker',
                       'secret-url-marker', 'private.invalid', 'Authorization', 'Set-Cookie'):
            self.assertNotIn(secret, message)
        self.assertNotIn('metricOI', self.task)
        self.client.futures_open_interest_hist.assert_called_once_with(
            symbol='ONTUSDT', period='5m', startTime=START * 1000,
            endTime=(START + 299) * 1000, limit=500)
        self.client.futures_global_longshort_ratio.assert_not_called()
        # An exception must block the next handler invocation without a retry.
        self.invoke()
        self.client.futures_open_interest_hist.assert_called_once()
        self.logger.assert_called_once()

    def test_no_response_exception_is_logged_without_secondary_error(self):
        self.client.futures_open_interest_hist.side_effect = TimeoutError('controlled timeout')
        self.invoke()
        message = self.assert_blocked()
        for field in ('HTTP Status', 'Retry-After', 'Used Weight 1m', 'Server Date'):
            self.assertRegex(message, rf'{field}:\s+None')
        self.assertIn(' * Endpoint:       openInterestHist', message)
        self.client.futures_global_longshort_ratio.assert_not_called()

    def test_cached_oi_second_endpoint_failure_is_preserved(self):
        cached = [{'timestamp': START * 1000, 'sumOpenInterest': '1',
                   'sumOpenInterestValue': '2'}]
        self.task['metricOI'] = cached
        error = RuntimeError('controlled second-endpoint failure')
        error.status_code = 503
        self.client.futures_global_longshort_ratio.side_effect = error
        self.invoke()
        message = self.assert_blocked()
        self.assertIn(' * Endpoint:       globalLongShortAccountRatio', message)
        self.assertIn(' * HTTP Status:    503', message)
        self.assertIs(self.task['metricOI'], cached)
        self.client.futures_open_interest_hist.assert_not_called()
        self.client.futures_global_longshort_ratio.assert_called_once_with(
            symbol='ONTUSDT', period='5m', startTime=START * 1000,
            endTime=(START + 299) * 1000, limit=500)


class MetricVisionLogSpeed(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_METRIC_VISION_LOG_SPEED') == '1',
                         'Explicit offline Metric Vision log benchmark required')
    def test_metric_vision_log_original_and_candidate_speed(self):
        import statistics
        import subprocess
        import types
        from pathlib import Path
        from live.core.exchange import binance_api
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'))
        source = Path(binance_api.__file__).resolve()
        root = Path(subprocess.check_output(
            ['git', '-C', str(source.parent), 'rev-parse', '--show-toplevel'], text=True).strip())
        original = subprocess.check_output([
            'git', '-C', str(root), 'show', 'e0cf2b8:'+source.relative_to(root).as_posix()])
        variants = {}
        for name, data in (('original', original), ('candidate', source.read_bytes())):
            module = types.ModuleType('_metric_vision_log_'+name)
            module.__file__ = str(source)
            exec(compile(data, str(source)+'@'+name, 'exec'), module.__dict__)
            variants[name] = module
        start = int(datetime(2026, 12, 14, tzinfo=timezone.utc).timestamp())
        requested = start+287*300
        from contextlib import redirect_stdout
        payloads = {}
        for case in ('missing', 'complete'):
            rows = []
            for index in range(288):
                stamp = datetime.fromtimestamp(start+index*300, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
                ratio = '' if case == 'missing' and 10 <= index < 287 else '1'
                rows.append(f'{stamp},ONTUSDT,2,10,0,0,{ratio},0')
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zipped:
                zipped.writestr('metrics.csv', '\n'.join(rows))
            payloads[case] = archive.getvalue()
        records = []
        for case, payload in payloads.items():
            for scope in ('format', 'vision_to_dispatch'):
                for iteration in range(16):
                    outcomes = {}
                    for name in (('original', 'candidate') if iteration % 2 == 0 else ('candidate', 'original')):
                        module = variants[name]
                        api = module.BinanceAPIManager.__new__(module.BinanceAPIManager)
                        api.config_BinanceAPI = {'print_Warning': True}
                        api._BinanceAPIManager__binance_visionExecutor = None
                        api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
                        api._BinanceAPIManager__fetchDispatches = {}
                        api._BinanceAPIManager__fetchDispatchRows = 0
                        api._BinanceAPIManager__fetchDispatchID = 0
                        logs, delivered = [], []
                        real_logger = api._BinanceAPIManager__logger
                        def logger(**kwargs):
                            logs.append(kwargs['logType'])
                            real_logger(**kwargs)
                        api._BinanceAPIManager__logger = logger
                        class IPC:
                            def sendFARR(self, **kwargs):
                                delivered.append(kwargs)
                        api.ipcA = IPC()
                        if scope == 'format':
                            def dispatch(task, *args):
                                delivered.append(task['data'])
                                return False
                            api._BinanceAPIManager__dispatchHistoryData = dispatch
                        task = dict(status='fetched', dummyFill=False, data=payload,
                                    fetchTarget=(None, [(requested, requested+299)]))
                        output = io.StringIO()
                        with patch.object(module.time, 'time', return_value=start+86400), redirect_stdout(output):
                            started = time.perf_counter_ns()
                            api._BinanceAPIManager__handleFetchTask_VISION_metric('ONTUSDT', 'dm', task, True, 7)
                            elapsed = time.perf_counter_ns()-started
                        self.assertEqual(len(delivered), 1)
                        outcomes[name] = delivered[0]
                        warnings = logs.count('Warning')
                        self.assertEqual(warnings, (277 if name == 'original' else 1) if case == 'missing' else 0)
                        self.assertEqual(output.getvalue().count('[BINANCEAPI-'), len(logs))
                        if iteration:
                            records.append(dict(case=case, scope=scope, variant=name,
                                                elapsed_ns=elapsed, warnings=warnings))
                    self.assertEqual(outcomes['original'], outcomes['candidate'])
        summary = []
        for case in payloads:
            for scope in ('format', 'vision_to_dispatch'):
                for name in variants:
                    samples = [r for r in records if r['case'] == case and r['scope'] == scope and r['variant'] == name]
                    summary.append(dict(case=case, scope=scope, variant=name,
                                        p50_ns=statistics.median(r['elapsed_ns'] for r in samples),
                                        mean_ns=statistics.mean(r['elapsed_ns'] for r in samples),
                                        warnings=[r['warnings'] for r in samples]))
        print(json.dumps(dict(event='metric_vision_log_benchmark', baseline_revision='e0cf2b8',
                              rows=288, warmups=1, samples_per_variant_scope_case=15,
                              samples=records, summary=summary, external_requests=0)), flush=True)


class MetricRetryAfterAndEvidence(MetricHTTPCheckpoint):
    def test_retry_after_survives_short_and_minute_windows(self):
        now = [START+58.0]
        self.api._BinanceAPIManager__binance_MarketExchangeInfo_RateLimits = {
            'REQUEST_WEIGHT': [dict(interval_sec=60, tracker_intervalN=START//60, tracker_usedLimit=10)],
            'ORDERS': [dict(interval_sec=10, tracker_intervalN=int(now[0]//10), tracker_usedLimit=10)]}
        error = RuntimeError('controlled 503')
        error.status_code = 503
        error.response = Mock(headers={'Retry-After': '120'})
        self.client.futures_open_interest_hist.side_effect = error
        with patch('live.core.exchange.binance_api.time.time', side_effect=lambda: now[0]):
            self.invoke()
            self.assertEqual(self.api._BinanceAPIManager__binance_fetchRetryAfter, START+178)
            for timestamp in (START+60, START+120, START+177):
                now[0] = timestamp
                self.api._BinanceAPIManager__updateAPIRateLimiter()
                self.invoke()
                self.assertTrue(self.api._BinanceAPIManager__binance_fetchBlock)
                self.assertEqual(self.client.futures_open_interest_hist.call_count, 1)
            now[0] = START+180
            self.api._BinanceAPIManager__updateAPIRateLimiter()
            self.assertFalse(self.api._BinanceAPIManager__binance_fetchBlock)
            self.invoke()
            self.assertEqual(self.client.futures_open_interest_hist.call_count, 2)

    def test_http_date_and_shorter_deadlines_never_shorten_hold(self):
        apply = self.api._BinanceAPIManager__applyMetricRetryAfter
        from email.utils import format_datetime
        with patch('live.core.exchange.binance_api.time.time', return_value=START):
            apply({'Retry-After': format_datetime(datetime.fromtimestamp(START+120, timezone.utc), usegmt=True)}, 429)
            self.assertEqual(self.api._BinanceAPIManager__binance_fetchRetryAfter, START+120)
            for value in ('2', '0', '-1', 'nan', 'inf', 'invalid', None):
                apply({'Retry-After': value}, 503)
                self.assertEqual(self.api._BinanceAPIManager__binance_fetchRetryAfter, START+120)
            apply({'Retry-After': '240'}, 418)
            self.assertEqual(self.api._BinanceAPIManager__binance_fetchRetryAfter, START+240)
            apply({'Retry-After': '9999'}, 400)
            # The server's explicit hold applies to every REST response status.
            self.assertEqual(self.api._BinanceAPIManager__binance_fetchRetryAfter, START+9999)

    def test_invalid_retry_after_preserves_original_reset(self):
        self.api._BinanceAPIManager__binance_fetchBlock = True
        self.api._BinanceAPIManager__binance_MarketExchangeInfo_RateLimits = {
            'REQUEST_WEIGHT': [dict(interval_sec=60, tracker_intervalN=START//60, tracker_usedLimit=5)]}
        with patch('live.core.exchange.binance_api.time.time', return_value=START+60):
            self.api._BinanceAPIManager__applyMetricRetryAfter({'Retry-After': 'invalid'}, 503)
            self.api._BinanceAPIManager__updateAPIRateLimiter()
        self.assertFalse(self.api._BinanceAPIManager__binance_fetchBlock)

    def test_all_50_symbols_and_first_last_receipts_are_retained(self):
        record = self.api._BinanceAPIManager__recordMetricRESTEvidence
        with patch('live.core.exchange.binance_api.time.time', return_value=START):
            for index in range(50):
                symbol = f'SYMBOL{index:02d}'
                record(symbol, 'poll', START, 'partial', 'OI_fields=11 LS_field=0', oiReceivedAt=START+1)
                record(symbol, 'poll', START, 'complete', 'OI_fields=11 LS_field=1', oiReceivedAt=START+2, lsReceivedAt=START+3)
                record(symbol, 'poll', START, 'retry_scheduled', 'poll_attempt=1 next_delay=5')
        self.logger.assert_not_called()
        self.api._BinanceAPIManager__flushMetricRESTEvidence(START+30)
        self.logger.assert_called_once()
        message = self.logger.call_args.kwargs['message']
        for index in range(50):
            self.assertIn(f'SYMBOL{index:02d}/poll/{START}', message)
        self.assertIn(f'OI_received={START+1}..{START+2}', message)
        self.assertIn('last_data=[OI_fields=11 LS_field=1]', message)
        self.assertIn("'partial': 1", message)
        self.api._BinanceAPIManager__flushMetricRESTEvidence(START+60)
        self.logger.assert_called_once()
        for index in range(300):
            record(f'EXTRA{index}', 'poll', START, 'empty', 'OI_fields=00 LS_field=0')
        evidence = self.api._BinanceAPIManager__metricRESTEvidence
        self.assertEqual(len(evidence['entries']), 256)
        self.assertLessEqual(len(evidence['dirty']), 256)
        self.assertGreater(evidence['evicted'], 0)

    def test_real_rest_responses_distinguish_empty_partial_and_complete(self):
        self.api._BinanceAPIManager__processInternalStreamMessages_Metric = Mock(return_value=('ONTUSDT', 'metric', False))
        cases = (([], [], 'empty'),
                 ([{'timestamp': START*1000, 'sumOpenInterest': '1'}], [], 'partial'),
                 ([{'timestamp': START*1000, 'sumOpenInterest': '1', 'sumOpenInterestValue': '2'}],
                  [{'timestamp': START*1000, 'longShortRatio': '3'}], 'complete'))
        with patch('live.core.exchange.binance_api.time.time', return_value=START+10):
            for oi, ls, expected in cases:
                self.task = {'status': 'pending', 'fetchTarget': (START+60, START+119)}
                self.client.futures_open_interest_hist.return_value = oi
                self.client.futures_global_longshort_ratio.return_value = ls
                self.invoke()
                entry = self.api._BinanceAPIManager__metricRESTEvidence['entries'][('ONTUSDT', 'poll', START)]
                self.assertIn(expected, entry['results'])
                self.assertEqual(entry['data']['OI_rows'], len(oi))
                self.assertEqual(entry['data']['LS_rows'], len(ls))
                self.assertEqual(self.task['status'], 'complete')

    def test_rest_historical_extras_need_both_endpoints_and_all_fields(self):
        self.api._BinanceAPIManager__processInternalStreamMessages_Metric = Mock(return_value=('ONTUSDT', 'metric', False))
        timestamp = (START-300)*1000
        extra_oi = {'timestamp': timestamp, 'sumOpenInterest': '4', 'sumOpenInterestValue': '5'}
        extra_ls = {'timestamp': timestamp, 'longShortRatio': '6'}
        cases = (([extra_oi], [], False), ([], [extra_ls], False),
                 ([{'timestamp': timestamp, 'sumOpenInterest': '4'}], [extra_ls], False),
                 ([extra_oi], [{'timestamp': timestamp}], False),
                 ([extra_oi], [extra_ls], True))
        with patch('live.core.exchange.binance_api.time.time', return_value=START+10):
            for oi, ls, summarized in cases:
                with self.subTest(oi=oi, ls=ls):
                    self.logger.reset_mock()
                    self.task = {'status': 'pending', 'fetchTarget': (START+60, START+119)}
                    self.client.futures_open_interest_hist.return_value = [
                        {'timestamp': START*1000, 'sumOpenInterest': '1', 'sumOpenInterestValue': '2'}, *oi]
                    self.client.futures_global_longshort_ratio.return_value = [
                        {'timestamp': START*1000, 'longShortRatio': '3'}, *ls]
                    self.invoke()
                    self.logger.assert_called_once()
                    log = self.logger.call_args.kwargs
                    self.assertEqual(log['logType'], 'Diagnostic' if summarized else 'Warning')
                    self.assertIn('Historical Metric Extras' if summarized else 'Unexpected Metric Detected', log['message'])
                    self.assertEqual(self.task['data'][0][2:5], (1., 2., 3.))
                    self.assertEqual(self.task['status'], 'complete')

    def test_vision_extras_summarize_before_after_but_preserve_invalid_warning(self):
        rows = []
        for timestamp, value in ((START-300, '1'), (START, '2'), (START+300, '3'), (START+600, 'invalid'), (START+3000, '4')):
            date = datetime.fromtimestamp(timestamp, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            rows.append(f'{date},ONTUSDT,{value},10,0,0,1,0')
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w') as zipped:
            zipped.writestr('metrics.csv', '\n'.join(rows))
        task = {'status': 'fetched', 'dummyFill': False,
                'fetchTarget': (None, [(START, START+59)]), 'data': archive.getvalue()}
        self.api._BinanceAPIManager__handleFetchTask_VISION_DBVF = Mock(return_value=True)
        dispatch = Mock(return_value=False)
        self.api._BinanceAPIManager__dispatchHistoryData = dispatch
        with patch('live.core.exchange.binance_api.time.time', return_value=START+2000):
            self.api._BinanceAPIManager__handleFetchTask_VISION_metric('ONTUSDT', 'dm', task, True, 7)
        updates = [call.kwargs['message'] for call in self.logger.call_args_list if call.kwargs['logType'] == 'Diagnostic']
        warnings = [call.kwargs['message'] for call in self.logger.call_args_list if call.kwargs['logType'] == 'Warning']
        self.assertEqual(len(updates), 1)
        self.assertIn('Count: 2 (before=1, between=0, after=1)', updates[0])
        self.assertEqual(len(warnings), 2)
        self.assertTrue(any('Missing Fields: open_interest' in message and f'Earliest Epoch: {START+600}' in message for message in warnings))
        self.assertTrue(any(str(START+3000) in message for message in warnings))
        self.assertEqual(task['data'][0][0][2:5], (2., 10., 1.))
        dispatch.assert_called_once()

    def test_vision_missing_extras_group_by_utc_date_and_fields(self):
        midnight = int(datetime(2026, 12, 15, tzinfo=timezone.utc).timestamp())
        requested = midnight+300
        rows = [
            (midnight-600, '', '10', '1'),
            (midnight-300, '', '10', '1'),
            (midnight, '', '10', '1'),
            (midnight+600, '2', '', ''),
            (midnight+900, '2', '', ''),
            (requested, '3', '', '4'),
            (midnight+1200, '2', '10', '1'),
            (midnight+1800, '2', '', '1'),
        ]
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w') as zipped:
            zipped.writestr('metrics.csv', '\n'.join(
                f"{datetime.fromtimestamp(ts, timezone.utc):%Y-%m-%d %H:%M:%S},ONTUSDT,{oi},{value},0,0,{ratio},0"
                for ts, oi, value, ratio in rows))
        task = dict(status='fetched', dummyFill=False,
                    fetchTarget=(None, [(requested, requested+59)]), data=archive.getvalue())
        self.api._BinanceAPIManager__handleFetchTask_VISION_DBVF = Mock(return_value=True)
        dispatch = Mock(return_value=False)
        self.api._BinanceAPIManager__dispatchHistoryData = dispatch
        with patch('live.core.exchange.binance_api.time.time', return_value=midnight+1500):
            self.api._BinanceAPIManager__handleFetchTask_VISION_metric('ONTUSDT', 'dm', task, True, 7)
        warnings = [c.kwargs['message'] for c in self.logger.call_args_list if c.kwargs['logType'] == 'Warning']
        summaries = [m for m in warnings if m.startswith('Historical Metric Extras With Missing Fields')]
        self.assertEqual(len(summaries), 3)
        expected = [
            ('2026-12-14', 'open_interest', 2, midnight-600, midnight-300),
            ('2026-12-15', 'open_interest', 1, midnight, midnight),
            ('2026-12-15', 'open_interest_value,long_short_ratio', 2, midnight+600, midnight+900),
        ]
        for day, fields, count, first, last in expected:
            self.assertTrue(any(all(part in msg for part in (
                'Symbol: ONTUSDT', 'Cause: dm', f'UTC Date: {day}', f'Missing Fields: {fields}',
                f'Count: {count}', f'Earliest Epoch: {first}', f'Latest Epoch: {last}')) for msg in summaries))
        self.assertEqual(len(warnings), 4)
        self.assertTrue(any('Unexpected Metric Detected' in m and str(midnight+1800) in m for m in warnings))
        diagnostics = [c.kwargs['message'] for c in self.logger.call_args_list if c.kwargs['logType'] == 'Diagnostic']
        self.assertEqual(len(diagnostics), 1)
        self.assertIn(str(midnight+1200), diagnostics[0])
        self.assertEqual(task['data'][0][0][2:5], (3., None, 4.))
        dispatch.assert_called_once()

    def test_requested_bucket_and_misaligned_timestamp_are_not_summarized(self):
        with patch('live.core.exchange.binance_api.time.time', return_value=START+1000):
            result = self.api._BinanceAPIManager__summarizeHistoricalMetricExtras(
                'ONTUSDT', 'dm', {START, START+1, START+300}, [(START+60, START+119)])
        self.assertEqual(result, {START+300})

    def test_diagnostics_reach_stdout_with_update_output_disabled(self):
        from live.core.exchange.binance_api import BinanceAPIManager
        self.api.config_BinanceAPI = {'print_Update': False, 'print_Warning': True, 'print_Error': True}
        self.api._BinanceAPIManager__logger = BinanceAPIManager._BinanceAPIManager__logger.__get__(self.api)
        with patch('live.core.exchange.binance_api.time.time', return_value=START), patch('builtins.print') as printed:
            self.api._BinanceAPIManager__recordMetricRESTEvidence('ONTUSDT', 'poll', START, 'empty', 'OI_fields=00 LS_field=0')
            self.api._BinanceAPIManager__flushMetricRESTEvidence(START+30)
            self.api._BinanceAPIManager__summarizeHistoricalMetricExtras('ONTUSDT', 'dm', {START-300}, [(START, START+59)])
            self.api._BinanceAPIManager__logger('hidden-update-marker', 'Update', 'light_yellow')
        self.assertEqual(printed.call_count, 2)
        output = '\n'.join(str(call.args[0]) for call in printed.call_args_list)
        self.assertIn('[BINANCEAPI-', output)
        self.assertIn('Metric REST Evidence Summary', output)
        self.assertIn('ONTUSDT/poll', output)
        self.assertIn('Historical Metric Extras Outside Requested Ranges Were Disposed.', output)
        self.assertNotIn('hidden-update-marker', output)


class RecentMetricRecoveryCheckpoint(unittest.TestCase):
    """Offline registration, scheduling and backpressure regression contracts."""
    def setUp(self):
        from live.core.exchange.binance_api import BinanceAPIManager
        self.api = BinanceAPIManager.__new__(BinanceAPIManager)
        self.api._BinanceAPIManager__binance_fetchRequests = {}
        self.api._BinanceAPIManager__binance_fetchRequests_ByStreamPoll = set()
        self.api._BinanceAPIManager__binance_fetchRequests_SymbolsByPriority = {0: set(), 1: set(), 2: set()}
        self.api._BinanceAPIManager__binance_TWM_StreamingData = {
            symbol: {'fetchPriority': 2} for symbol in ('GENERAL', 'RECOVERY', 'LIVE')}
        self.api._BinanceAPIManager__binance_firstOpenTSSearchQueue = {}
        self.api._BinanceAPIManager__binance_fetchRequests_currentTarget = None
        self.api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
        self.api._BinanceAPIManager__binance_fetchBlock = False
        self.api._BinanceAPIManager__binance_fetchRetryAfter = 0
        self.api._BinanceAPIManager__logger = Mock()
        self.api.ipcA = Mock()
        self.api._BinanceAPIManager__initializeFetchDispatchState()

    def register(self, symbol, target='metric', requestID=7, **kwargs):
        self.api._BinanceAPIManager__far_addFetchRequestQueue(
            'DATAMANAGER', requestID, symbol, target, [(START, START+59)], **kwargs)
        return self.api._BinanceAPIManager__binance_fetchRequests[symbol][(target, 'dm')][-1]

    def test_recovery_registration_keeps_existing_deque_and_fifo(self):
        first = self.register('RECOVERY', requestID=1)
        queue = self.api._BinanceAPIManager__binance_fetchRequests['RECOVERY'][('metric', 'dm')]
        second = self.register('RECOVERY', requestID=2, recentRecovery=True)
        self.assertIsInstance(queue, deque)
        self.assertIs(queue, self.api._BinanceAPIManager__binance_fetchRequests['RECOVERY'][('metric', 'dm')])
        self.assertIs(queue[0], first)
        self.assertIs(queue[1], second)
        self.assertFalse(first.get('recentRecovery', False))
        self.assertTrue(second.get('recentRecovery', False))

    def test_recovery_marker_is_only_effective_for_metric(self):
        for target in ('kline', 'depth', 'aggTrade'):
            request = self.register('GENERAL', target=target, recentRecovery=True)
            self.assertFalse(request.get('recentRecovery', False), target)

    def test_same_queue_recovery_bypasses_fill_without_reordering_manual_requests(self):
        fill = self.register('RECOVERY', requestID=1)
        manual = self.register('RECOVERY', requestID=2)
        recovery = self.register('RECOVERY', requestID=3, recentRecovery=True)
        queue = self.api._BinanceAPIManager__binance_fetchRequests['RECOVERY'][('metric', 'dm')]
        fillTask = {'source': 'REST', 'status': 'formatted', 'fetchTarget': (START, START+599),
                    '_dispatchChunk': 2, '_dispatchRow': 17}
        for request, task in ((fill, fillTask), (manual, {'source': 'REST', 'status': 'formatted'}),
                              (recovery, {'source': 'REST', 'status': 'formatted'})):
            request['_status'] = 'handleTasks'
            request['_tasks'] = [task]
        self.api._BinanceAPIManager__binance_visionExecutor = Mock()
        selected = []
        finishFill = [False]

        def handle(**kwargs):
            selected.append(kwargs['requestID'])
            if kwargs['requestID'] != 1 or finishFill[0]:
                kwargs['fetchTask']['status'] = 'complete'

        self.api._BinanceAPIManager__binance_fetchTaskHandlers = {('REST', 'metric'): handle}
        self.api._BinanceAPIManager__processFetchRequests()
        self.assertEqual(selected, [3])
        self.assertEqual(len(queue), 2)
        self.assertIs(queue[0], fill)
        self.assertIs(queue[1], manual)
        self.assertIs(fill['_tasks'][0], fillTask)
        self.assertEqual((fillTask['fetchTarget'], fillTask['_dispatchChunk'], fillTask['_dispatchRow']),
                         ((START, START+599), 2, 17))
        self.api._BinanceAPIManager__processFetchRequests()
        self.assertEqual(selected, [3, 1])
        finishFill[0] = True
        self.api._BinanceAPIManager__processFetchRequests()
        self.assertIs(queue[0], manual)
        self.api._BinanceAPIManager__processFetchRequests()
        self.assertEqual(selected, [3, 1, 1, 2])

    def test_same_queue_discoveries_alternate_without_cancel_or_resubmit(self):
        fill = self.register('RECOVERY', requestID=1)
        recovery = self.register('RECOVERY', requestID=2, recentRecovery=True)
        futures = [Mock(), Mock()]
        for request, future in zip((fill, recovery), futures):
            future.done.return_value = False
            request['_status'] = 'GBVF_waiting'
            request['_GBVFFuture'] = future
        executor = Mock()
        self.api._BinanceAPIManager__binance_visionExecutor = executor
        for _ in range(4):
            self.api._BinanceAPIManager__processFetchRequests()
        self.assertGreaterEqual(fill.get('_selections', 0), 2)
        self.assertGreaterEqual(recovery.get('_selections', 0), 2)
        for request, future in zip((fill, recovery), futures):
            future.cancel.assert_not_called()
            self.assertIs(request['_GBVFFuture'], future)
        executor.submit.assert_not_called()

    def test_same_queue_pause_cancels_selected_recovery_discovery_only(self):
        fill = self.register('RECOVERY', requestID=1)
        recovery = self.register('RECOVERY', requestID=2, recentRecovery=True)
        fillFuture, recoveryFuture = Mock(), Mock()
        for request, future in ((fill, fillFuture), (recovery, recoveryFuture)):
            future.done.return_value = False
            request['_status'] = 'GBVF_waiting'
            request['_GBVFFuture'] = future
        self.api._BinanceAPIManager__binance_visionExecutor = Mock()
        self.api._BinanceAPIManager__processFetchRequests()
        self.api._BinanceAPIManager__pauseFetchRequestCurrentTarget()
        recoveryFuture.cancel.assert_called_once()
        fillFuture.cancel.assert_not_called()
        self.assertIs(fill['_GBVFFuture'], fillFuture)
        self.assertEqual(fill['_status'], 'GBVF_waiting')
        self.assertEqual(recovery['_status'], 'pending')
        queue = self.api._BinanceAPIManager__binance_fetchRequests['RECOVERY'][('metric', 'dm')]
        self.assertIs(queue[0], fill)
        self.assertIs(queue[1], recovery)

    def test_same_queue_nineteen_fill_futures_drain_and_recovery_is_preserved(self):
        fill = self.register('RECOVERY', requestID=1)
        futures = [Mock() for _ in range(19)]
        fill['_status'] = 'handleTasks'
        fill['_tasks'] = [{'source': 'VISION', 'status': 'waitingResult', 'future': future}
                          for future in futures]
        recovery = self.register('RECOVERY', requestID=2, recentRecovery=True)
        queue = self.api._BinanceAPIManager__binance_fetchRequests['RECOVERY'][('metric', 'dm')]
        recoveryFuture = Mock()
        recoveryFuture.done.return_value = False
        executor = Mock()
        executor.submit.return_value = recoveryFuture
        self.api._BinanceAPIManager__binance_visionExecutor = executor

        def finish(**kwargs):
            kwargs['fetchTask']['future'] = None
            kwargs['fetchTask']['status'] = 'complete'

        self.api._BinanceAPIManager__binance_fetchTaskHandlers = {('VISION', 'metric'): finish}
        self.api._BinanceAPIManager__processFetchRequests()
        executor.submit.assert_not_called()
        self.assertIs(queue[0], fill)
        self.assertIs(queue[1], recovery)
        self.api._BinanceAPIManager__processFetchRequests()
        self.assertEqual(len(queue), 1)
        self.assertIs(queue[0], recovery)
        self.api._BinanceAPIManager__processFetchRequests()
        executor.submit.assert_called_once()
        self.assertIs(recovery['_GBVFFuture'], recoveryFuture)
        for future in futures:
            future.cancel.assert_not_called()

    def test_same_queue_dm_pause_preserves_fill_and_recovery(self):
        fill = self.register('RECOVERY', requestID=1)
        recovery = self.register('RECOVERY', requestID=2, recentRecovery=True)
        executor = Mock()
        self.api._BinanceAPIManager__binance_visionExecutor = executor
        self.api._BinanceAPIManager__binance_fetchRequests_dmCausePause = True
        for _ in range(2):
            self.api._BinanceAPIManager__processFetchRequests()
        executor.submit.assert_not_called()
        queue = self.api._BinanceAPIManager__binance_fetchRequests['RECOVERY'][('metric', 'dm')]
        self.assertIs(queue[0], fill)
        self.assertIs(queue[1], recovery)
        self.assertEqual((fill['_status'], recovery['_status']), ('pending', 'pending'))

    def test_recovery_and_general_requests_both_get_processing_opportunities(self):
        self.register('GENERAL', target='kline')
        self.register('RECOVERY', recentRecovery=True)
        selected = []
        self.api._BinanceAPIManager__processSymbolFetchRequests = Mock(
            side_effect=lambda symbol: selected.append(symbol))
        for _ in range(4):
            self.api._BinanceAPIManager__processFetchRequests()
        self.assertIn('GENERAL', selected)
        self.assertIn('RECOVERY', selected)

    def test_stream_poll_priority_survives_recovery_registration(self):
        self.register('RECOVERY', recentRecovery=True)
        self.api._BinanceAPIManager__addFetchRequest('LIVE', 'metric', 'poll', {
            'requestID': 8, 'fetchTargetRangeType': 'timestamp',
            'fetchTargetRanges': [(START, START+59)]})
        process = Mock()
        self.api._BinanceAPIManager__processSymbolFetchRequests = process
        self.api._BinanceAPIManager__processFetchRequests()
        process.assert_called_once_with(symbol='LIVE')

    def test_recovery_does_not_cancel_active_vision_discovery(self):
        request = self.register('GENERAL', target='kline')
        future = Mock()
        future.done.return_value = False
        request['_status'] = 'GBVF_waiting'
        request['_GBVFFuture'] = future
        self.api._BinanceAPIManager__binance_fetchRequests_currentTarget = ('GENERAL', 'kline', 'dm')
        recoveryFuture = Mock()
        recoveryFuture.done.return_value = False
        self.api._BinanceAPIManager__binance_visionExecutor = Mock()
        self.api._BinanceAPIManager__binance_visionExecutor.submit.return_value = recoveryFuture
        self.register('RECOVERY', recentRecovery=True)
        for _ in range(4):
            self.api._BinanceAPIManager__processFetchRequests()
        future.cancel.assert_not_called()
        self.assertIs(request['_GBVFFuture'], future)
        self.api._BinanceAPIManager__binance_visionExecutor.submit.assert_called_once()
        self.assertIs(self.api._BinanceAPIManager__binance_fetchRequests['RECOVERY'][('metric', 'dm')][0]['_GBVFFuture'], recoveryFuture)

    def test_one_recovery_head_is_pinned_until_completion(self):
        self.register('RECOVERY', recentRecovery=True)
        self.register('LIVE', recentRecovery=True)
        selected = []
        self.api._BinanceAPIManager__processSymbolFetchRequests = Mock(
            side_effect=lambda symbol: selected.append(symbol))
        for _ in range(4):
            self.api._BinanceAPIManager__processFetchRequests()
        self.assertEqual(len(set(selected)), 1)
        pinned = selected[0]
        self.api._BinanceAPIManager__binance_fetchRequests[pinned].clear()
        self.api._BinanceAPIManager__processFetchRequests()
        self.assertNotEqual(selected[-1], pinned)

    def test_stream_poll_discovery_is_not_blocked_by_nineteen_dm_futures(self):
        request = self.register('GENERAL', target='kline')
        futures = [Mock() for _ in range(19)]
        request['_status'] = 'handleTasks'
        request['_tasks'] = [{'source': 'VISION', 'status': 'waitingResult', 'future': future}
                             for future in futures]
        self.register('RECOVERY', recentRecovery=True)
        self.api._BinanceAPIManager__addFetchRequest('LIVE', 'metric', 'poll', {
            'requestID': 8, 'fetchTargetRangeType': 'timestamp',
            'fetchTargetRanges': [(START, START+59)]})
        executor = Mock()
        self.api._BinanceAPIManager__binance_visionExecutor = executor
        self.api._BinanceAPIManager__binance_fetchRequests_currentTarget = ('GENERAL', 'kline', 'dm')
        self.api._BinanceAPIManager__processFetchRequests()
        executor.submit.assert_called_once()
        for future in futures:
            future.cancel.assert_not_called()

    def assert_poll_preserves_ordinary_aggtrade_download(self, finished, cause='poll', queued=False, chained=False):
        from concurrent.futures import Future

        self.api._BinanceAPIManager__recentRecoveryPending = 0
        self.api._BinanceAPIManager__binance_TWM_StreamingData['ETHUSDT'] = {
            'fetchPriority': 2, 'quantityPrecision': 3, 'quotePrecision': 2,
            'metrics': {'waitingFetch': True}}
        request = self.register('ETHUSDT', target='aggTrade')
        file = 'data/futures/um/daily/aggTrades/ETHUSDT/ETHUSDT-aggTrades-2026-12-13.zip'
        task = {'source': 'VISION', 'status': 'pending', 'future': None,
                'fetchTarget': (file, [(START, START+59)]), 'dummyFill': False}
        request.update(_status='handleTasks', _tasks=[task])
        executor = Mock()
        submitted = []

        def submit(function, **kwargs):
            self.assertEqual(function, self.api._BinanceAPIManager__downloadBinanceVisionFile)
            self.assertEqual(kwargs, {'file': file})
            future = Future()
            submitted.append(future)
            return future

        executor.submit.side_effect = submit
        self.api._BinanceAPIManager__binance_visionExecutor = executor
        self.api._BinanceAPIManager__binance_fetchTaskHandlers = {
            ('VISION', 'aggTrade'): self.api._BinanceAPIManager__handleFetchTask_VISION_aggTrade}
        process = self.api._BinanceAPIManager__processFetchRequests
        process()  # The production handler submits the ordinary DM download.
        original = submitted[0]
        if not queued:
            self.assertTrue(original.set_running_or_notify_cancel())
        if finished:
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, 'w') as zipped:
                zipped.writestr('aggTrades.csv', f'1,2000,1,1,1,{START*1000},true\n')
            original.set_result(archive.getvalue())

        self.api._BinanceAPIManager__addFetchRequest('ETHUSDT', 'metric', cause, {
            'requestID': 8, 'fetchTargetRangeType': 'timestamp', 'fetchTargetRanges': []})
        poll = self.api._BinanceAPIManager__binance_fetchRequests['ETHUSDT'][('metric', cause)][0]
        poll.update(_status='handleTasks', _tasks=[])  # A completed no-work live request preempts DM.
        process()
        retained = task['future'] is original and task['status'] == 'waitingResult'
        reset = task['future'] is None and task['status'] == 'pending'
        if chained:
            self.api._BinanceAPIManager__addFetchRequest('ETHUSDT', 'metric', 'poll', {
                'requestID': 9, 'fetchTargetRangeType': 'timestamp', 'fetchTargetRanges': []})
            followup = self.api._BinanceAPIManager__binance_fetchRequests['ETHUSDT'][('metric', 'poll')][0]
            followup.update(_status='handleTasks', _tasks=[])
            process()
            retained = retained and task['future'] is original and task['status'] == 'waitingResult'
        process()  # Return through the actual scheduler and VISION handler.

        self.assertEqual((self.api._BinanceAPIManager__dmPreemptionPreservedFutures,
                          self.api._BinanceAPIManager__dmPreemptionSameDMResumes,
                          self.api._BinanceAPIManager__dmPreemptionOtherDMFallbacks),
                         (0, 0, 0) if queued else (1, 1, 0))
        if queued:
            self.assertTrue(original.cancelled())
            self.assertTrue(reset, 'A successfully cancelled download must return to pending')
            self.assertEqual(executor.submit.call_count, 2)
            self.assertIs(task['future'], submitted[1])
            self.assertEqual(task['status'], 'waitingResult')
            return
        self.assertEqual(executor.submit.call_count, 1,
                         f'{cause} preemption resubmitted the same uncancellable ETHUSDT archive')
        self.assertTrue(retained, f'{cause} preemption discarded the original download Future')
        self.assertFalse(original.cancelled())
        if finished:
            self.assertEqual(task['status'], 'complete')
            self.api.ipcA.sendFARR.assert_called_once()
        else:
            self.assertEqual(task['status'], 'waitingResult')
            self.assertIs(task['future'], original)

    def test_poll_preserves_running_ordinary_ethusdt_vision_download(self):
        self.assert_poll_preserves_ordinary_aggtrade_download(finished=False)

    def test_poll_preserves_finished_ordinary_ethusdt_vision_download(self):
        self.assert_poll_preserves_ordinary_aggtrade_download(finished=True)

    def test_stream_preserves_running_ordinary_ethusdt_vision_download(self):
        self.assert_poll_preserves_ordinary_aggtrade_download(finished=False, cause='stream')

    def test_stream_preserves_finished_ordinary_ethusdt_vision_download(self):
        self.assert_poll_preserves_ordinary_aggtrade_download(finished=True, cause='stream')

    def test_poll_cancels_queued_ordinary_ethusdt_vision_download(self):
        self.assert_poll_preserves_ordinary_aggtrade_download(finished=False, queued=True)

    def test_stream_cancels_queued_ordinary_ethusdt_vision_download(self):
        self.assert_poll_preserves_ordinary_aggtrade_download(finished=False, cause='stream', queued=True)

    def test_stream_then_poll_preserves_running_ordinary_ethusdt_download(self):
        self.assert_poll_preserves_ordinary_aggtrade_download(finished=False, cause='stream', chained=True)

    def test_stream_then_poll_preserves_finished_ordinary_ethusdt_download(self):
        self.assert_poll_preserves_ordinary_aggtrade_download(finished=True, cause='stream', chained=True)

    def assert_live_preemption_preserves_ordinary_discovery(self, cause, state):
        from concurrent.futures import Future

        self.api._BinanceAPIManager__recentRecoveryPending = 0
        self.api._BinanceAPIManager__binance_TWM_StreamingData['ETHUSDT'] = {
            'fetchPriority': 2, 'metrics': {'waitingFetch': True}}
        request = self.register('ETHUSDT', target='aggTrade')
        file = 'data/futures/um/daily/aggTrades/ETHUSDT/ETHUSDT-aggTrades-2026-12-13.zip'
        discoveries = []
        downloads = []

        def submit(function, **kwargs):
            future = Future()
            if function == self.api._BinanceAPIManager__getBinanceVisionFiles:
                self.assertEqual(kwargs, {'symbol': 'ETHUSDT', 'dataType': 'aggTrade',
                                          'range_beg': START, 'range_end': START+59, 'firstOnly': False})
                discoveries.append(future)
            else:
                self.assertEqual(function, self.api._BinanceAPIManager__downloadBinanceVisionFile)
                self.assertEqual(kwargs, {'file': file})
                downloads.append(future)
            return future

        executor = Mock()
        executor.submit.side_effect = submit
        self.api._BinanceAPIManager__binance_visionExecutor = executor
        self.api._BinanceAPIManager__binance_fetchTaskHandlers = {
            ('VISION', 'aggTrade'): self.api._BinanceAPIManager__handleFetchTask_VISION_aggTrade}
        process = self.api._BinanceAPIManager__processFetchRequests
        process()
        original = discoveries[0]
        if state != 'queued':
            self.assertTrue(original.set_running_or_notify_cancel())
        if state == 'finished':
            original.set_result([file])
        self.api._BinanceAPIManager__addFetchRequest('ETHUSDT', 'metric', cause, {
            'requestID': 8, 'fetchTargetRangeType': 'timestamp', 'fetchTargetRanges': []})
        live = self.api._BinanceAPIManager__binance_fetchRequests['ETHUSDT'][('metric', cause)][0]
        live.update(_status='handleTasks', _tasks=[])
        process()
        retained = request['_GBVFFuture'] is original and request['_status'] == 'GBVF_waiting'
        reset = request['_GBVFFuture'] is None and request['_status'] == 'pending'
        process()
        self.assertEqual((self.api._BinanceAPIManager__dmPreemptionPreservedFutures,
                          self.api._BinanceAPIManager__dmPreemptionSameDMResumes,
                          self.api._BinanceAPIManager__dmPreemptionOtherDMFallbacks),
                         (0, 0, 0) if state == 'queued' else (1, 1, 0))
        if state == 'queued':
            self.assertTrue(original.cancelled())
            self.assertTrue(reset)
            self.assertEqual(len(discoveries), 2)
            self.assertIs(request['_GBVFFuture'], discoveries[1])
        else:
            self.assertEqual(len(discoveries), 1, 'Live preemption resubmitted uncancellable discovery')
            self.assertTrue(retained)
            self.assertFalse(original.cancelled())
            if state == 'finished':
                self.assertEqual(request['_status'], 'handleTasks')
                self.assertEqual(len(downloads), 1)
                self.assertIs(request['_tasks'][0]['future'], downloads[0])
            else:
                self.assertIs(request['_GBVFFuture'], original)
                self.assertEqual(request['_status'], 'GBVF_waiting')

    def test_poll_preserves_running_ordinary_ethusdt_vision_discovery(self):
        self.assert_live_preemption_preserves_ordinary_discovery('poll', 'running')

    def test_poll_preserves_finished_ordinary_ethusdt_vision_discovery(self):
        self.assert_live_preemption_preserves_ordinary_discovery('poll', 'finished')

    def test_stream_preserves_running_ordinary_ethusdt_vision_discovery(self):
        self.assert_live_preemption_preserves_ordinary_discovery('stream', 'running')

    def test_stream_preserves_finished_ordinary_ethusdt_vision_discovery(self):
        self.assert_live_preemption_preserves_ordinary_discovery('stream', 'finished')

    def test_poll_cancels_queued_ordinary_ethusdt_vision_discovery(self):
        self.assert_live_preemption_preserves_ordinary_discovery('poll', 'queued')

    def test_stream_cancels_queued_ordinary_ethusdt_vision_discovery(self):
        self.assert_live_preemption_preserves_ordinary_discovery('stream', 'queued')

    def test_explicit_pause_keeps_original_vision_cancellation_path(self):
        from concurrent.futures import Future

        for stage in ('discovery', 'download'):
            for state in ('queued', 'running', 'finished'):
                with self.subTest(stage=stage, state=state):
                    self.setUp()
                    request = self.register('GENERAL', target='aggTrade')
                    future = Future()
                    if state != 'queued':
                        self.assertTrue(future.set_running_or_notify_cancel())
                    if state == 'finished':
                        future.set_result(b'completed')
                    if stage == 'discovery':
                        request.update(_status='GBVF_waiting', _GBVFFuture=future)
                    else:
                        task = {'source': 'VISION', 'status': 'waitingResult', 'future': future}
                        request.update(_status='handleTasks', _tasks=[task])
                    self.api._BinanceAPIManager__binance_fetchRequests_currentTarget = ('GENERAL', 'aggTrade', 'dm')
                    self.api._BinanceAPIManager__currentFetchRequest = request
                    self.api._BinanceAPIManager__pauseFetchRequestCurrentTarget()
                    self.assertEqual(future.cancelled(), state == 'queued')
                    if stage == 'discovery':
                        self.assertIsNone(request['_GBVFFuture'])
                        self.assertEqual(request['_status'], 'pending')
                    else:
                        self.assertIsNone(task['future'])
                        self.assertEqual(task['status'], 'pending')
                    self.assertIsNone(self.api._BinanceAPIManager__binance_fetchRequests_currentTarget)
                    self.assertIsNone(self.api._BinanceAPIManager__currentFetchRequest)
                    self.assertEqual((self.api._BinanceAPIManager__dmPreemptionPreservedFutures,
                                      self.api._BinanceAPIManager__dmPreemptionSameDMResumes,
                                      self.api._BinanceAPIManager__dmPreemptionOtherDMFallbacks), (0, 0, 0))

    def test_different_dm_after_poll_keeps_original_release_limit_and_progress(self):
        from concurrent.futures import Future

        self.api._BinanceAPIManager__recentRecoveryPending = 0
        symbols = self.api._BinanceAPIManager__binance_TWM_StreamingData
        symbols['ETHUSDT'] = {'fetchPriority': 2, 'quantityPrecision': 3,
                             'quotePrecision': 2, 'metrics': {'waitingFetch': True}}
        symbols['GENERAL'].update(fetchPriority=0, quantityPrecision=3, quotePrecision=2)
        original = self.register('ETHUSDT', target='aggTrade', requestID=7)

        def tasks(symbol, count):
            return [{'source': 'VISION', 'status': 'pending', 'future': None, 'dummyFill': False,
                     'fetchTarget': (f'{symbol}-aggTrades-2026-12-{index+1:02d}.zip', [(START, START+59)])}
                    for index in range(count)]

        original.update(_status='handleTasks', _tasks=tasks('ETHUSDT', 19))
        executor = Mock()

        def submit(function, **kwargs):
            self.assertEqual(function, self.api._BinanceAPIManager__downloadBinanceVisionFile)
            future = Future()
            self.assertTrue(future.set_running_or_notify_cancel())
            future.cancel = Mock(wraps=future.cancel)
            return future

        executor.submit.side_effect = submit
        self.api._BinanceAPIManager__binance_visionExecutor = executor
        self.api._BinanceAPIManager__binance_fetchTaskHandlers = {
            ('VISION', 'aggTrade'): self.api._BinanceAPIManager__handleFetchTask_VISION_aggTrade}
        process = self.api._BinanceAPIManager__processFetchRequests
        process()
        original_futures = [task['future'] for task in original['_tasks']]
        self.assertEqual(executor.submit.call_count, 19)

        self.api._BinanceAPIManager__addFetchRequest('ETHUSDT', 'metric', 'poll', {
            'requestID': 8, 'fetchTargetRangeType': 'timestamp', 'fetchTargetRanges': []})
        poll = self.api._BinanceAPIManager__binance_fetchRequests['ETHUSDT'][('metric', 'poll')][0]
        poll.update(_status='handleTasks', _tasks=[])
        process()
        self.assertTrue(all(task['future'] is future
                            for task, future in zip(original['_tasks'], original_futures)))

        other = self.register('GENERAL', target='aggTrade', requestID=9)
        other.update(_status='handleTasks', _tasks=tasks('GENERAL', 20))
        process()  # A higher-priority ordinary DM takes the original cancellation fallback.
        self.assertEqual(self.api._BinanceAPIManager__binance_fetchRequests_currentTarget,
                         ('GENERAL', 'aggTrade', 'dm'))
        self.assertTrue(all(task['future'] is None and task['status'] == 'pending'
                            for task in original['_tasks']))
        for future in original_futures:
            future.cancel.assert_called_once()
            self.assertFalse(future.cancelled())  # Running I/O remains uncancellable.
        self.assertEqual(sum(task['future'] is not None for task in other['_tasks']), 19)
        self.assertEqual(other['_tasks'][-1]['status'], 'pending')

        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w') as zipped:
            zipped.writestr('aggTrades.csv', f'1,2000,1,1,1,{START*1000},true\n')
        other['_tasks'][0]['future'].set_result(archive.getvalue())
        process()  # Consuming one result releases a slot for the twentieth task.
        self.assertEqual(other['_tasks'][0]['status'], 'complete')
        self.assertEqual(other['_tasks'][-1]['status'], 'waitingResult')
        self.assertEqual(sum(task['future'] is not None for task in other['_tasks']), 19)
        self.assertEqual(executor.submit.call_count, 39)
        self.assertEqual((self.api._BinanceAPIManager__dmPreemptionPreservedFutures,
                          self.api._BinanceAPIManager__dmPreemptionSameDMResumes,
                          self.api._BinanceAPIManager__dmPreemptionOtherDMFallbacks), (19, 0, 1))

    def test_existing_nineteen_dm_tasks_drain_before_recovery_discovery(self):
        request = self.register('GENERAL', target='kline')
        futures = [Mock() for _ in range(19)]
        request['_status'] = 'handleTasks'
        request['_tasks'] = [{'source': 'VISION', 'status': 'waitingResult', 'future': future}
                             for future in futures]
        self.register('RECOVERY', recentRecovery=True)
        recoveryFuture = Mock()
        recoveryFuture.done.return_value = False
        executor = Mock()
        executor.submit.return_value = recoveryFuture
        self.api._BinanceAPIManager__binance_visionExecutor = executor
        self.api._BinanceAPIManager__binance_fetchRequests_currentTarget = ('GENERAL', 'kline', 'dm')

        def finish(**kwargs):
            kwargs['fetchTask']['future'] = None
            kwargs['fetchTask']['status'] = 'complete'

        self.api._BinanceAPIManager__binance_fetchTaskHandlers = {('VISION', 'kline'): finish}
        self.api._BinanceAPIManager__processFetchRequests()
        executor.submit.assert_not_called()
        self.api._BinanceAPIManager__processFetchRequests()
        self.api._BinanceAPIManager__processFetchRequests()
        executor.submit.assert_called_once()
        for future in futures:
            future.cancel.assert_not_called()

    def test_full_global_vision_limit_still_advances_existing_other_symbol_owners(self):
        from concurrent.futures import Future

        symbols = self.api._BinanceAPIManager__binance_TWM_StreamingData
        for symbol, priority in (('BNBUSDT', 1), ('ZECUSDT', 0), ('UNIUSDT', 2)):
            symbols[symbol] = {'fetchPriority': priority}
            self.api._BinanceAPIManager__binance_fetchRequests_SymbolsByPriority[priority].add(symbol)

        # BNB recovery and ZEC ordinary requests compete with unrelated UNI owners.
        recovery = self.register('BNBUSDT', requestID=31, recentRecovery=True)
        ordinary = self.register('ZECUSDT', requestID=32)
        metric_owner = self.register('UNIUSDT', requestID=33)
        agg_owner = self.register('UNIUSDT', target='aggTrade', requestID=34)

        events = []
        owner_futures = []
        for request, count in ((metric_owner, 17), (agg_owner, 2)):
            tasks = []
            for _ in range(count):
                future = Future()
                future.set_result({'files': []})
                owner_futures.append(future)
                tasks.append({'source': 'VISION', 'status': 'waitingResult', 'future': future})
            request['_status'] = 'handleTasks'
            request['_tasks'] = tasks

        def complete_owner_task(**kwargs):
            task = kwargs['fetchTask']
            self.assertTrue(task['future'].done())
            events.append(('owner', kwargs['symbol'], kwargs['requestID']))
            task['future'] = None
            task['status'] = 'complete'

        executor = Mock()
        submit_future = Future()
        def submit(*args, **kwargs):
            events.append(('submit', kwargs.get('symbol')))
            return submit_future
        executor.submit.side_effect = submit
        self.api._BinanceAPIManager__binance_visionExecutor = executor
        self.api._BinanceAPIManager__binance_fetchTaskHandlers = {
            ('VISION', 'metric'): complete_owner_task,
            ('VISION', 'aggTrade'): complete_owner_task,
        }

        self.assertEqual(self.api._BinanceAPIManager__countRecoveryOutstandingFutures(), 19)
        self.assertFalse(self.api._BinanceAPIManager__binance_fetchRequests_dmCausePause)
        self.assertFalse(self.api._BinanceAPIManager__binance_fetchBlock)

        # The first turn selects recovery. The second turn reclaims a completed
        # existing owner; the third returns to recovery and submits its discovery.
        self.api._BinanceAPIManager__processFetchRequests()
        self.assertEqual(recovery['_selections'], 1)
        self.assertFalse(events)
        self.api._BinanceAPIManager__processFetchRequests()
        self.assertTrue(events, 'Existing UNI futures were never selected for result handling')
        self.assertEqual(events[0][0:2], ('owner', 'UNIUSDT'))
        selected_owner = metric_owner if events[0][2] == 33 else agg_owner
        self.assertTrue(all(task['status'] == 'complete' and task['future'] is None
                            for task in selected_owner['_tasks']))
        self.assertTrue(all(not future.cancelled() for future in owner_futures))
        self.assertEqual((recovery['_status'], ordinary['_status']), ('pending', 'pending'))
        self.api._BinanceAPIManager__processFetchRequests()
        executor.submit.assert_called_once()
        self.assertEqual(events[-1], ('submit', 'BNBUSDT'))
        self.assertEqual(recovery['_status'], 'GBVF_waiting')
        self.assertIs(recovery['_GBVFFuture'], submit_future)
        self.assertEqual(ordinary['_status'], 'pending')
        self.assertEqual(self.api._BinanceAPIManager__countRecoveryOutstandingFutures(),
                         20-len(selected_owner['_tasks']))

    def test_recovery_dispatch_still_obeys_pause_and_ack_row_budget(self):
        task = {'data': [(START, START+59, 1, 2, 3)]}
        dispatch = self.api._BinanceAPIManager__dispatchHistoryData
        self.api._BinanceAPIManager__binance_fetchRequests_dmCausePause = True
        self.assertFalse(dispatch(task, 'metric', 7, True, False))
        self.api.ipcA.sendFARR.assert_not_called()
        self.api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
        self.api._BinanceAPIManager__fetchDispatchRows = 14400
        self.assertFalse(dispatch(task, 'metric', 7, True, False))
        self.api.ipcA.sendFARR.assert_not_called()
        self.api._BinanceAPIManager__fetchDispatches[99] = (1, time.monotonic())
        self.api._BinanceAPIManager__far_acknowledgeMarketDataFetch('DATAMANAGER', [99])
        self.assertTrue(dispatch(task, 'metric', 7, True, False))
        self.api.ipcA.sendFARR.assert_called_once()

    def test_failed_general_head_retries_with_eighteen_ready_followers(self):
        request = self.register('GENERAL', target='kline')
        tasks = [{'source': 'REST', 'status': 'pending'}]+[
            {'source': 'REST', 'status': 'formatted'} for _ in range(18)]
        request['_status'] = 'handleTasks'
        request['_tasks'] = tasks
        self.register('RECOVERY', recentRecovery=True)
        self.api._BinanceAPIManager__binance_visionExecutor = Mock()

        def finish(**kwargs):
            task = kwargs['fetchTask']
            if not task.get('_dispatchBlocked', False):
                task['status'] = 'complete'

        self.api._BinanceAPIManager__binance_fetchTaskHandlers = {('REST', 'kline'): finish}
        self.api._BinanceAPIManager__processSymbolFetchRequests('GENERAL')
        self.assertTrue(all(task['status'] == 'complete' for task in tasks))
        self.assertNotIn(('kline', 'dm'), self.api._BinanceAPIManager__binance_fetchRequests['GENERAL'])

    def test_pinned_recovery_refreshes_priority_after_priority_change(self):
        self.register('RECOVERY', recentRecovery=True)
        self.api._BinanceAPIManager__processSymbolFetchRequests = Mock()
        self.api._BinanceAPIManager__processFetchRequests()
        priorities = self.api._BinanceAPIManager__binance_fetchRequests_SymbolsByPriority
        priorities[2].remove('RECOVERY')
        priorities[0].add('RECOVERY')
        self.api._BinanceAPIManager__binance_TWM_StreamingData['RECOVERY']['fetchPriority'] = 0

        def finish(symbol):
            self.api._BinanceAPIManager__binance_fetchRequests[symbol].clear()

        self.api._BinanceAPIManager__processSymbolFetchRequests.side_effect = finish
        self.api._BinanceAPIManager__processFetchRequests()
        self.assertNotIn('RECOVERY', self.api._BinanceAPIManager__binance_fetchRequests)
        self.assertFalse(any('RECOVERY' in symbols for symbols in priorities.values()))

    def test_cancel_current_recovery_leaves_suspended_general_future_attached(self):
        general = self.register('GENERAL', target='kline')
        generalFuture = Mock()
        general['_status'] = 'GBVF_waiting'
        general['_GBVFFuture'] = generalFuture
        recovery = self.register('RECOVERY', recentRecovery=True)
        recoveryFuture = Mock()
        recovery['_status'] = 'GBVF_waiting'
        recovery['_GBVFFuture'] = recoveryFuture
        self.api._BinanceAPIManager__binance_fetchRequests_currentTarget = ('RECOVERY', 'metric', 'dm')
        self.api._BinanceAPIManager__pauseFetchRequestCurrentTarget()
        recoveryFuture.cancel.assert_called_once()
        generalFuture.cancel.assert_not_called()
        self.assertIs(general['_GBVFFuture'], generalFuture)
        self.assertEqual(general['_status'], 'GBVF_waiting')

    def test_recovery_diagnostics_reach_stdout_and_keep_thirty_second_period(self):
        from live.core.exchange.binance_api import BinanceAPIManager
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=100):
            self.register('RECOVERY', recentRecovery=True)
        self.api.config_BinanceAPI = {'print_Update': False, 'print_Warning': True, 'print_Error': True}
        self.api._BinanceAPIManager__logger = BinanceAPIManager._BinanceAPIManager__logger.__get__(self.api)
        self.api._BinanceAPIManager__binance_fetchRequests_dmCausePause = True
        self.api._BinanceAPIManager__binance_fetchBlock = True
        self.api._BinanceAPIManager__binance_fetchRetryAfter = START+120
        self.api._BinanceAPIManager__fetchDispatchRows = 14400
        self.api._BinanceAPIManager__fetchDispatches[99] = (14400, 105)
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=130), patch('builtins.print') as printed:
            self.api._BinanceAPIManager__flushRecentRecoveryDiagnostics(START)
            self.api._BinanceAPIManager__flushRecentRecoveryDiagnostics(START+29)
            self.assertEqual(printed.call_count, 1)
            self.api._BinanceAPIManager__flushRecentRecoveryDiagnostics(START+30)
        self.assertEqual(printed.call_count, 2)
        output = '\n'.join(str(call.args[0]) for call in printed.call_args_list)
        for marker in ('Recent Metric Recovery Queue Summary', 'RECOVERY/metric',
                       'queue_position=0', 'wait_s=30', 'state=pending', 'tasks={}',
                       'dm_pause', 'fetch_block', 'retry_after', 'ack_row_budget',
                       'dispatch_pending=1', 'oldest_ack_wait_s=25'):
            self.assertIn(marker, output)

    def test_dirty_evidence_is_logged_before_capacity_eviction(self):
        record = self.api._BinanceAPIManager__recordMetricRESTEvidence
        with patch('live.core.exchange.binance_api.time.time', return_value=START):
            for index in range(283):
                record(f'EVIDENCE{index:03d}', 'poll', START, 'empty', {'marker': index})
        evidence = self.api._BinanceAPIManager__metricRESTEvidence
        self.assertLessEqual(len(evidence['entries']), 256)
        self.assertLessEqual(len(evidence['dirty']), 256)
        self.api._BinanceAPIManager__flushMetricRESTEvidence(START+30)
        output = '\n'.join(call.kwargs['message'] for call in
                           self.api._BinanceAPIManager__logger.call_args_list)
        for index in range(283):
            self.assertIn(f'EVIDENCE{index:03d}/poll/{START}', output)


class MetricRollingThrottleCheckpoint(MetricHTTPCheckpoint):
    def test_combined_limit_expires_exactly_at_three_hundred_seconds(self):
        allow = self.api._BinanceAPIManager__allowMetricRESTRequest
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1000):
            for _ in range(900):
                self.assertTrue(allow('poll'))
            self.assertFalse(allow('stream'))
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1299.999):
            self.assertFalse(allow('poll'))
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1300):
            self.assertTrue(allow('poll'))
        self.assertEqual(len(self.api._BinanceAPIManager__metricRESTThrottle['requests']), 1)

    def test_shared_ip_limits_leave_live_request_capacity_after_dm_limit(self):
        self.api.config_BinanceAPI = {'rateLimitIPSharingNumber': 2}
        allow = self.api._BinanceAPIManager__allowMetricRESTRequest
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1000):
            for _ in range(225):
                self.assertTrue(allow('dm', pairStarted=True))
            self.assertFalse(allow('dm', pairStarted=True))
            for _ in range(225):
                self.assertTrue(allow('poll'))
            self.assertFalse(allow('stream'))
        state = self.api._BinanceAPIManager__metricRESTThrottle
        self.assertEqual((state['totalLimit'], state['dmLimit']), (450, 225))

    def test_dm_pair_spacing_counts_failed_emissions_without_sleep(self):
        self.client.futures_open_interest_hist.side_effect = TimeoutError('offline failure')
        handler = self.api._BinanceAPIManager__handleFetchTask_REST_metric
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1000):
            handler('ONTUSDT', 'dm', self.task, True, 7)
            self.api._BinanceAPIManager__binance_fetchBlock = False
            handler('ONTUSDT', 'dm', self.task, True, 7)
            self.assertEqual(self.client.futures_open_interest_hist.call_count, 1)
            self.assertEqual(self.task['status'], 'pending')
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1000.999):
            handler('ONTUSDT', 'dm', self.task, True, 7)
            self.assertEqual(self.client.futures_open_interest_hist.call_count, 1)
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1001):
            handler('ONTUSDT', 'dm', self.task, True, 7)
        self.assertEqual(self.client.futures_open_interest_hist.call_count, 2)
        self.assertEqual(len(self.api._BinanceAPIManager__metricRESTThrottle['requests']), 2)

    def test_cached_oi_counts_only_actual_ls_failure(self):
        self.task['metricOI'] = []
        self.client.futures_global_longshort_ratio.side_effect = TimeoutError('offline LS failure')
        self.invoke()
        self.client.futures_open_interest_hist.assert_not_called()
        self.client.futures_global_longshort_ratio.assert_called_once()
        self.assertEqual(len(self.api._BinanceAPIManager__metricRESTThrottle['requests']), 1)

    def test_throttle_between_endpoints_keeps_oi_and_pending_task(self):
        allow = self.api._BinanceAPIManager__allowMetricRESTRequest
        self.client.futures_open_interest_hist.return_value = []
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1000):
            for _ in range(899):
                self.assertTrue(allow('poll'))
            self.invoke()
        self.client.futures_open_interest_hist.assert_called_once()
        self.client.futures_global_longshort_ratio.assert_not_called()
        self.assertEqual(self.task['status'], 'pending')
        self.assertEqual(self.task['metricOI'], [])
        self.assertEqual(self.task['fetchTarget'], (START+60, START+119))
        self.client.futures_global_longshort_ratio.side_effect = TimeoutError('offline LS failure')
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1300):
            self.invoke()
        self.client.futures_open_interest_hist.assert_called_once()
        self.client.futures_global_longshort_ratio.assert_called_once()
        self.assertEqual(len(self.api._BinanceAPIManager__metricRESTThrottle['requests']), 1)


class MetricReadySchedulingCheckpoint(unittest.TestCase):
    """Fixed-clock scheduling through the real selector; handlers only record work."""
    def setUp(self):
        RecentMetricRecoveryCheckpoint.setUp(self)
        self.api._BinanceAPIManager__binance_visionExecutor = Mock()
        self.events = []
        def record(**kwargs):
            self.events.append((kwargs['symbol'], kwargs['cause'], kwargs['requestID']))
        self.api._BinanceAPIManager__binance_fetchTaskHandlers = {
            (source, target): record for source in ('REST', 'VISION')
            for target in ('metric', 'kline')}

    def request(self, symbol, target='metric', requestID=7, cause='dm', **kwargs):
        if cause == 'dm':
            request = RecentMetricRecoveryCheckpoint.register(
                self, symbol, target, requestID, **kwargs)
        else:
            self.api._BinanceAPIManager__addFetchRequest(symbol, target, cause, {
                'requestID': requestID, 'fetchTargetRangeType': 'timestamp',
                'fetchTargetRanges': [(START, START+59)]})
            request = self.api._BinanceAPIManager__binance_fetchRequests[symbol][(target, cause)][-1]
        request.update(_status='handleTasks', _tasks=[dict(
            source='REST', status='pending', fetchTarget=(START, START+59))])
        return request

    def throttle(self, kind):
        self.api._BinanceAPIManager__metricRESTThrottle = dict(
            requests=deque([1000.] * (900 if kind == 'total' else 450 if kind == 'dm' else 0)),
            dmRequests=deque([1000.] * (450 if kind == 'dm' else 0)),
            lastDM=1000. if kind == 'spacing' else None, blocked=None)

    def test_waiting_metric_yields_same_symbol_or_other_symbol_until_exact_deadline(self):
        for kind, deadline in (('spacing', 1001.), ('dm', 1300.), ('total', 1300.)):
            for same in (False, True):
                with self.subTest(kind=kind, same_symbol=same):
                    self.setUp()
                    waiting = self.request('RECOVERY')
                    other = 'RECOVERY' if same else 'GENERAL'
                    self.request(other, 'kline', 8)
                    # Deterministic symbol order, independent of hash iteration.
                    self.api._BinanceAPIManager__binance_fetchRequests_SymbolsByPriority = {
                        0: {'RECOVERY'}, 1: set() if same else {'GENERAL'}, 2: set()}
                    self.throttle(kind)
                    with patch('live.core.exchange.binance_api.time.monotonic', return_value=deadline-.001):
                        self.api._BinanceAPIManager__processFetchRequests()
                    self.assertEqual(self.events, [(other, 'dm', 8)])
                    self.assertNotIn('_selections', waiting)
                    # Remove the available alternative so the exact deadline proves resumption.
                    self.api._BinanceAPIManager__binance_fetchRequests[other].pop(('kline', 'dm'))
                    with patch('live.core.exchange.binance_api.time.monotonic', return_value=deadline):
                        self.api._BinanceAPIManager__processFetchRequests()
                    self.assertEqual(self.events[-1], ('RECOVERY', 'dm', 7))
                    self.assertEqual(waiting['_selections'], 1)

    def test_dm_limit_preserves_live_priority_and_recovery_bypasses_only_manual_fifo(self):
        fill = self.request('RECOVERY', requestID=1)
        manual = self.request('RECOVERY', requestID=2)
        recovery = self.request('RECOVERY', requestID=3, recentRecovery=True)
        live = self.request('LIVE', requestID=4, cause='poll')
        self.api._BinanceAPIManager__binance_TWM_StreamingData['LIVE']['metrics'] = {'waitingFetch': True}
        self.throttle('dm')
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1299.999):
            self.api._BinanceAPIManager__processFetchRequests()
        self.assertEqual(self.events, [('LIVE', 'poll', 4)])
        live['_tasks'][0]['status'] = 'complete'
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1300.):
            self.api._BinanceAPIManager__processFetchRequests()  # Remove completed poll.
            self.api._BinanceAPIManager__processFetchRequests()
        self.assertEqual(self.events[-1], ('RECOVERY', 'dm', 3))
        queue = self.api._BinanceAPIManager__binance_fetchRequests['RECOVERY'][('metric', 'dm')]
        self.assertEqual(list(queue), [fill, manual, recovery])

    def test_cached_oi_waits_but_existing_processing_and_vision_are_not_deferred(self):
        request = self.request('RECOVERY')
        cached = []
        request['_tasks'][0]['metricOI'] = cached
        self.throttle('spacing')
        ready = self.api._BinanceAPIManager__isFetchRequestReady
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1000.5):
            self.assertFalse(ready('metric', 'dm', request))
            for source, status in (('REST', 'fetched'), ('VISION', 'pending')):
                request['_tasks'].append(dict(source=source, status=status))
                self.assertTrue(ready('metric', 'dm', request), (source, status))
                request['_tasks'].pop()
            future = Mock()
            request['_tasks'].append(dict(source='VISION', status='waitingResult', future=future))
            for done in (False, True):
                future.done.return_value = done
                self.assertEqual(ready('metric', 'dm', request), done)
            request['_tasks'].pop()
            request['_tasks'].append(dict(source='REST', status='formatted'))
            self.assertFalse(ready('metric', 'dm', request))  # DM dispatch stays behind its head.
            request['_tasks'].pop()
            request['_tasks'][0]['status'] = 'formatted'
            self.assertTrue(ready('metric', 'dm', request))
        self.assertIs(request['_tasks'][0]['metricOI'], cached)

    def test_waiting_direct_handler_skips_rate_check_and_preserves_cache(self):
        fixture = MetricHTTPCheckpoint()
        fixture.setUp()
        self.api = fixture.api
        self.throttle('spacing')
        cached = []
        fixture.task['metricOI'] = cached
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1000.999):
            self.api._BinanceAPIManager__handleFetchTask_REST_metric(
                'ONTUSDT', 'dm', fixture.task, True, 7)
        fixture.rate.assert_not_called()
        self.assertFalse(fixture.client.mock_calls)
        self.assertIs(fixture.task['metricOI'], cached)
        self.assertEqual(fixture.task['status'], 'pending')

    def test_waiting_rest_allows_later_vision_but_keeps_formatted_dispatch_order(self):
        request = self.request('RECOVERY')
        head = request['_tasks'][0]
        vision = dict(source='VISION', status='pending')
        formatted = dict(source='REST', status='formatted', fetchTarget=None,
                         data=[(START+60, START+119, 12., 34., 1.25, True, 0)])
        request['_tasks'].extend((vision, formatted))
        self.throttle('spacing')
        rate = Mock(return_value=True)
        self.api._BinanceAPIManager__checkAPIRateLimit = rate
        self.api._BinanceAPIManager__binance_fetchTaskHandlers[('REST', 'metric')] = self.api._BinanceAPIManager__handleFetchTask_REST_metric
        seen = []
        self.api._BinanceAPIManager__binance_fetchTaskHandlers[('VISION', 'metric')] = lambda **kwargs: seen.append(
            (kwargs['fetchTask'], kwargs['fetchTask']['_dispatchBlocked']))
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1000.5):
            self.api._BinanceAPIManager__processFetchRequests()
        self.assertEqual(seen, [(vision, True)])
        self.assertEqual(request['_tasks'], [head, vision, formatted])
        self.assertEqual([task['status'] for task in request['_tasks']], ['pending', 'pending', 'formatted'])
        rate.assert_not_called()
        self.api.ipcA.sendFARR.assert_not_called()

    def test_all_requests_waiting_still_probe_and_accept_dispatch_ack(self):
        self.request('RECOVERY')
        self.throttle('spacing')
        self.api._BinanceAPIManager__fetchDispatches = {91: (3, 998.)}
        self.api._BinanceAPIManager__fetchDispatchRows = 3
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1000.5):
            self.api._BinanceAPIManager__processFetchRequests()
        self.assertFalse(self.events)
        self.api.ipcA.sendFAR.assert_called_once_with(targetProcess='DATAMANAGER',
            functionID='probeMarketDataFetchDispatches', functionParams={'dispatchIDs': [91]}, farrHandler=None)
        self.api._BinanceAPIManager__far_acknowledgeMarketDataFetch('DATAMANAGER', [91])
        self.assertFalse(self.api._BinanceAPIManager__fetchDispatches)
        self.assertEqual(self.api._BinanceAPIManager__fetchDispatchRows, 0)

    def test_existing_global_http_block_prevents_scheduler_and_direct_requests(self):
        request = self.request('RECOVERY')
        rate, client = Mock(return_value=True), Mock()
        self.api._BinanceAPIManager__checkAPIRateLimit = rate
        self.api._BinanceAPIManager__binance_client_default = client
        self.api._BinanceAPIManager__binance_fetchBlock = True
        self.api._BinanceAPIManager__binance_fetchRetryAfter = START+60
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=1001.):
            self.api._BinanceAPIManager__processFetchRequests()
            self.api._BinanceAPIManager__handleFetchTask_REST_metric(
                'RECOVERY', 'dm', request['_tasks'][0], True, 7)
        self.assertFalse(self.events)
        rate.assert_not_called()
        self.assertFalse(client.mock_calls)
        self.assertEqual(request['_tasks'][0]['status'], 'pending')
        self.assertEqual(self.api._BinanceAPIManager__binance_fetchRetryAfter, START+60)

    @unittest.skipUnless(os.environ.get('ATM_METRIC_READY_SPEED') == '1',
                         'Explicit offline Metric readiness benchmark required')
    def test_metric_ready_original_and_candidate_speed(self):
        import statistics
        import subprocess
        import types
        from pathlib import Path
        from live.core.exchange import binance_api
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'))
        source = Path(binance_api.__file__).resolve()
        root = Path(subprocess.check_output(
            ['git', '-C', str(source.parent), 'rev-parse', '--show-toplevel'], text=True).strip())
        original = subprocess.check_output([
            'git', '-C', str(root), 'show', '8b1edeb:'+source.relative_to(root).as_posix()])
        variants = {}
        for name, data in (('original', original), ('candidate', source.read_bytes())):
            module = types.ModuleType('_metric_ready_'+name)
            module.__file__ = str(source)
            exec(compile(data, str(source)+'@'+name, 'exec'), module.__dict__)
            variants[name] = module
        records = []
        class OfflineClient:
            def __init__(self):
                self.calls = []
            def futures_open_interest_hist(self, **kwargs):
                self.calls.append(('OI', kwargs))
                return [dict(timestamp=START*1000, sumOpenInterest='12', sumOpenInterestValue='34')]
            def futures_global_longshort_ratio(self, **kwargs):
                self.calls.append(('LS', kwargs))
                return [dict(timestamp=START*1000, longShortRatio='1.25')]

        for scope in ('handler_wait', 'symbol_wait', 'full_queue_wait', 'full_queue_ready'):
            for iteration in range(105):
                paired = []
                pairStarted = time.monotonic()
                for name in (('original', 'candidate') if iteration % 2 == 0 else ('candidate', 'original')):
                    module = variants[name]
                    self.setUp()
                    # Use the complete original/candidate class, never transplanted methods.
                    api = module.BinanceAPIManager.__new__(module.BinanceAPIManager)
                    api.__dict__.update(self.api.__dict__)
                    self.api = api
                    api._BinanceAPIManager__fetchDispatchID = 100
                    request = self.request('RECOVERY')
                    api._BinanceAPIManager__binance_fetchRequests_SymbolsByPriority = {
                        0: {'RECOVERY'}, 1: set(), 2: set()}
                    api._BinanceAPIManager__metricRESTThrottle = dict(
                        requests=deque(), dmRequests=deque(),
                        lastDM=pairStarted-2 if scope == 'full_queue_ready' else pairStarted, blocked=None)
                    api.config_BinanceAPI = {'rateLimitIPSharingNumber': 1}
                    api._BinanceAPIManager__binance_activatedAccounts_LocalIDs = []
                    api._BinanceAPIManager__binance_createdOrders = {}
                    rate = dict(interval_sec=60, limit=2400, tracker_usedLimit=100)
                    api._BinanceAPIManager__binance_MarketExchangeInfo_RateLimits = {'REQUEST_WEIGHT': [rate]}
                    logs = []
                    api._BinanceAPIManager__logger = lambda **kwargs: logs.append(kwargs)
                    client = OfflineClient()
                    api._BinanceAPIManager__binance_client_default = client
                    api._BinanceAPIManager__binance_fetchTaskHandlers[('REST', 'metric')] = api._BinanceAPIManager__handleFetchTask_REST_metric
                    self.assertTrue(scope == 'full_queue_ready' or time.monotonic()-pairStarted < .5,
                                    'Offline pair setup exceeded waiting-window margin')
                    started = time.perf_counter_ns()
                    if scope == 'handler_wait':
                        api._BinanceAPIManager__handleFetchTask_REST_metric(
                            'RECOVERY', 'dm', request['_tasks'][0], True, 7)
                    elif scope == 'symbol_wait':
                        api._BinanceAPIManager__processSymbolFetchRequests('RECOVERY')
                    else:
                        api._BinanceAPIManager__processFetchRequests()
                    elapsed = time.perf_counter_ns()-started
                    self.assertFalse(api._BinanceAPIManager__binance_fetchBlock)
                    self.assertEqual(rate['tracker_usedLimit'], 100)
                    if scope == 'full_queue_ready':
                        self.assertEqual([endpoint for endpoint, _ in client.calls], ['OI', 'LS'])
                        self.assertEqual(request['_tasks'][0]['status'], 'complete')
                        self.assertEqual(len(api.ipcA.sendFARR.call_args_list), 1)
                        self.assertEqual(len(api._BinanceAPIManager__metricRESTThrottle['requests']), 2)
                    else:
                        self.assertFalse(client.calls)
                        api.ipcA.sendFARR.assert_not_called()
                        self.assertEqual(request['_tasks'][0]['status'], 'pending')
                        self.assertFalse(api._BinanceAPIManager__metricRESTThrottle['requests'])
                    paired.append((client.calls, api.ipcA.sendFARR.call_args_list, request['_tasks'][0]))
                    if iteration >= 5:
                        records.append(dict(scope=scope, variant=name, elapsed_ns=elapsed))
                self.assertEqual(paired[0], paired[1])
        summary = [dict(scope=scope, variant=name, samples=len(values), mean_ns=statistics.mean(values),
                        median_ns=statistics.median(values))
                   for scope in dict.fromkeys(row['scope'] for row in records) for name in variants
                   for values in [[row['elapsed_ns'] for row in records if row['scope'] == scope and row['variant'] == name]]]
        print(json.dumps(dict(event='metric_ready_benchmark', baseline_revision='8b1edeb',
            samples=records, summary=summary, external_requests=0,
            limitation='Complete unchanged source modules; five warmup pairs and 100 alternating measured pairs per scope. Real monotonic clock, rate limiter and Metric handler; identical per-pair lastDM timestamps establish waiting or ready state. Setup and assertions excluded. Only the external client returns fixed offline rows; FARR is captured in memory. Ready full queue includes actual fetch, formatting, dispatch and queue cleanup. Per-pair client calls, FARR and final task equality asserted. No network, DB, or end-to-end throughput claim.')), flush=True)


class APIMemoryOwnershipCheckpoint(unittest.TestCase):
    def setUp(self):
        from live.core.exchange.binance_api import BinanceAPIManager
        self.api = BinanceAPIManager.__new__(BinanceAPIManager)
        self.logger = Mock()
        self.api._BinanceAPIManager__logger = self.logger
        self.api._BinanceAPIManager__binance_fetchRequests = {}
        self.psutil = Mock()
        self.psutil.Process.return_value.memory_info.return_value.rss = 123456

    def test_long_metric_waits_cover_fifty_symbols_and_report_row_omissions(self):
        from concurrent.futures import Future
        completed = Future()
        completed.set_result(b'payload-not-logged')
        requests = {}
        for index in range(50):
            queue = deque()
            for position in range(6):
                queue.append({'requestID': index*10+position, '_queuedAt': 100,
                              '_status': 'handleTasks', 'recentRecovery': position == 1,
                              '_selections': 3, '_lastSelectedAt': 950,
                              '_tasks': [{'source': 'VISION', 'status': 'waitingResult', 'future': completed}]})
            requests[f'SYMBOL{index:02d}'] = {('metric', 'dm'): queue}
        self.api._BinanceAPIManager__binance_fetchRequests = requests
        current = requests['SYMBOL00'][('metric', 'dm')][0]
        self.api._BinanceAPIManager__currentFetchRequest = current
        with patch.dict('sys.modules', {'psutil': self.psutil}), patch(
                'live.core.exchange.binance_api.time.monotonic', return_value=1000), patch(
                'live.core.exchange.binance_api.time.perf_counter', return_value=1):
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START)
        counts = json.loads(self.logger.call_args.kwargs['message'].split('counts=', 1)[1])
        detail = counts['long_wait_metric_dm']
        self.assertEqual(counts['dm_preemption'], {
            'preserved_futures': 0, 'same_dm_resumes': 0, 'other_dm_fallbacks': 0})
        self.assertEqual((detail['total'], len(detail['rows']), detail['omitted']), (300, 200, 100))
        rows = [dict(zip(detail['fields'], row)) for row in detail['rows']]
        self.assertEqual(len({row['symbol'] for row in rows}), 50)
        first = rows[0]
        self.assertEqual((first['requestID'], first['queue_position'], first['wait_s']), (0, 0, 900))
        self.assertTrue(first['is_current'])
        self.assertFalse(first['recentRecovery'])
        self.assertTrue(rows[1]['recentRecovery'])
        self.assertEqual((first['selections'], first['last_selected_ago_s']), (3, 50))
        self.assertEqual(first['task_total'], 1)
        self.assertNotIn('task_states', detail['fields'])
        self.assertNotIn('future_states', detail['fields'])
        self.assertEqual(counts['tasks'], {'metric/dm/VISION/waitingResult': 300})
        self.assertNotIn('payload-not-logged', self.logger.call_args.kwargs['message'])

    def test_long_wait_missing_metadata_and_partial_tasks_are_explicit(self):
        self.api._BinanceAPIManager__binance_fetchRequests = {'SYMBOL00': {('metric', 'dm'): deque([
            {'_status': 'pending', '_tasks': None},
            {'_status': 'pending', '_queuedAt': float('nan'), '_tasks': None},
            {'_status': 'pending', '_queuedAt': 701, '_tasks': None},
            {'_status': 'handleTasks', '_queuedAt': 700, 'requestID': 9,
             '_tasks': [{'source': 'REST', 'status': 'pending'}]*3}])}}
        with patch.dict('sys.modules', {'psutil': self.psutil}), patch(
                'live.core.exchange.binance_api.time.monotonic', return_value=1000), patch(
                'live.core.exchange.binance_api.time.perf_counter', side_effect=[1, 1, 1.011, 1.012]):
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START)
        counts = json.loads(self.logger.call_args.kwargs['message'].split('counts=', 1)[1])
        detail = counts['long_wait_metric_dm']
        self.assertEqual((detail['total'], detail['unsupported_wait']), (1, 2))
        row = dict(zip(detail['fields'], detail['rows'][0]))
        self.assertIsNone(row['is_current'])
        self.assertIsNone(row['last_selected_ago_s'])
        self.assertIsNone(row['selections'])
        self.assertEqual(row['task_total'], 3)
        self.assertEqual(counts['inspected_task_count'], 1)
        self.assertTrue(counts['truncated'])

    def test_long_wait_global_row_cap_is_explicit(self):
        self.api._BinanceAPIManager__binance_fetchRequests = {
            f'SYMBOL{index:02d}': {('metric', 'dm'): deque([
                {'_queuedAt': 0, '_status': 'pending', 'requestID': position, '_tasks': None}
                for position in range(4)])} for index in range(70)}
        with patch.dict('sys.modules', {'psutil': self.psutil}), patch(
                'live.core.exchange.binance_api.time.monotonic', return_value=1000):
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START)
        detail = json.loads(self.logger.call_args.kwargs['message'].split('counts=', 1)[1])['long_wait_metric_dm']
        self.assertEqual((detail['total'], len(detail['rows']), detail['omitted']), (280, 256, 24))

    def test_metadata_counts_do_not_traverse_payloads_or_consume_futures(self):
        from concurrent.futures import Future

        class RowsWithoutTraversal(list):
            def __iter__(self):
                raise AssertionError('Payload traversal is forbidden')

            def __getitem__(self, index):
                raise AssertionError('Payload indexing is forbidden')

        completed, running, pending = Future(), Future(), Future()
        completed.set_result(b'12345678')
        running.set_running_or_notify_cancel()
        for future in (completed, running, pending):
            future.result = Mock(side_effect=AssertionError('Future consumption is forbidden'))
            future.done = Mock(side_effect=AssertionError('Use stored metadata only'))
        rows = RowsWithoutTraversal([('private-row',), ('private-row',)])
        self.api._BinanceAPIManager__binance_fetchRequests = {'private-symbol': {
            ('metric', 'dm'): deque([{'_status': 'handleTasks', '_GBVFFuture': pending,
                                     '_tasks': [
                                         {'source': 'VISION', 'status': 'waitingResult', 'future': completed},
                                         {'source': 'REST', 'status': 'formatted', 'future': running,
                                          'data': rows, 'metricOI': rows}]}])}}
        self.api._BinanceAPIManager__binance_TWM_StreamingData = {'private-symbol': {
            'metrics': {'metrics': {1: None}, 'buffer': [None, None]}}}
        self.api._BinanceAPIManager__fetchDispatches = {9: (3, 100)}
        self.api._BinanceAPIManager__fetchDispatchRows = 3
        self.api._BinanceAPIManager__dmPreemptionPreservedFutures = 7
        self.api._BinanceAPIManager__dmPreemptionSameDMResumes = 3
        self.api._BinanceAPIManager__dmPreemptionOtherDMFallbacks = 2
        with patch.dict('sys.modules', {'psutil': self.psutil}), patch(
                'live.core.exchange.binance_api.time.monotonic', return_value=100), patch(
                'live.core.exchange.binance_api.time.perf_counter', return_value=1):
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START)
        message = self.logger.call_args.kwargs['message']
        counts = json.loads(message.split('counts=', 1)[1])
        self.assertEqual(counts['requests'], {'metric/dm/handleTasks': 1})
        self.assertEqual(counts['dm_preemption'], {
            'preserved_futures': 7, 'same_dm_resumes': 3, 'other_dm_fallbacks': 2})
        self.assertEqual(counts['futures'], {'metric/dm/discovery/PENDING': 1,
                                          'metric/dm/VISION/FINISHED': 1,
                                          'metric/dm/REST/RUNNING': 1})
        self.assertEqual(counts['payload']['metric/dm/VISION/completed_future_bytes'], 8)
        self.assertEqual(counts['payload']['metric/dm/REST/formatted_rows'], 2)
        self.assertEqual(counts['metric_oi_cache_rows'], 2)
        self.assertEqual(counts['dispatch_wait_tasks'], 1)
        self.assertEqual((counts['ack_pending'], counts['ack_rows']), (1, 3))
        self.assertEqual(counts['stream_items']['metrics'], 1)
        self.assertEqual(counts['buffer_items']['metrics'], 2)
        self.assertEqual(counts['total_task_count'], 2)
        self.assertEqual(counts['inspected_task_count'], 2)
        self.assertFalse(counts['truncated'])
        self.assertGreaterEqual(counts['scan_ms'], 0)
        for future in (completed, running, pending):
            future.result.assert_not_called()
            future.done.assert_not_called()
        self.assertNotIn('private-symbol', message)
        self.assertNotIn('private-row', message)
        self.assertIn('rss_bytes=123456', message)
        self.assertIn('pid=', message)
        self.assertNotIn('\n', message)

    def test_task_count_cap_preserves_full_totals_and_rotates_sample(self):
        task = {'source': 'REST', 'status': 'pending'}
        requests = deque([{'_status': 'handleTasks', '_tasks': [task]*8193},
                          {'_status': 'handleTasks', '_tasks': [{'source': 'VISION', 'status': 'formatted'}]},
                          {'_status': 'pending', '_tasks': None}])
        self.api._BinanceAPIManager__binance_fetchRequests = {'private-symbol': {('metric', 'dm'): requests}}
        with patch.dict('sys.modules', {'psutil': self.psutil}), patch(
                'live.core.exchange.binance_api.time.monotonic', side_effect=[100, 130]), patch(
                'live.core.exchange.binance_api.time.perf_counter', return_value=1):
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START)
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START+30)
        first, second = [json.loads(call.kwargs['message'].split('counts=', 1)[1])
                         for call in self.logger.call_args_list]
        for counts in (first, second):
            self.assertEqual(counts['total_task_count'], 8194)
            self.assertEqual(counts['inspected_task_count'], 8192)
            self.assertTrue(counts['truncated'])
            self.assertEqual(sum(counts['requests'].values()), 3)
            self.assertEqual(counts['scan_ms'], 0)
        self.assertNotIn('metric/dm/VISION/formatted', first['tasks'])
        self.assertEqual(second['tasks']['metric/dm/VISION/formatted'], 1)

    def test_task_time_budget_stops_sample_and_next_scan_continues(self):
        tasks = [{'source': 'REST', 'status': stage} for stage in ('pending', 'formatted', 'complete')]
        self.api._BinanceAPIManager__binance_fetchRequests = {'private-symbol': {
            ('metric', 'dm'): deque([{'_status': 'handleTasks', '_tasks': tasks}])}}
        with patch.dict('sys.modules', {'psutil': self.psutil}), patch(
                'live.core.exchange.binance_api.time.monotonic', side_effect=[100, 130]), patch(
                'live.core.exchange.binance_api.time.perf_counter',
                side_effect=[1, 1, 1.011, 1.012, 2, 2, 2.011, 2.012]):
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START)
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START+30)
        first, second = [json.loads(call.kwargs['message'].split('counts=', 1)[1])
                         for call in self.logger.call_args_list]
        for counts in (first, second):
            self.assertEqual(counts['total_task_count'], 3)
            self.assertEqual(counts['inspected_task_count'], 1)
            self.assertTrue(counts['truncated'])
            self.assertEqual(counts['scan_ms'], 12)
        self.assertEqual(first['tasks'], {'metric/dm/REST/pending': 1})
        self.assertEqual(second['tasks'], {'metric/dm/REST/formatted': 1})

    def test_memory_summary_reaches_stdout_without_metric_recovery_and_is_periodic(self):
        from live.core.exchange.binance_api import BinanceAPIManager
        self.api.config_BinanceAPI = {'print_Update': False, 'print_Warning': False, 'print_Error': False}
        self.api._BinanceAPIManager__logger = BinanceAPIManager._BinanceAPIManager__logger.__get__(self.api)
        with patch.dict('sys.modules', {'psutil': self.psutil}), patch(
                'live.core.exchange.binance_api.time.monotonic', side_effect=[100, 129.999, 130]), patch('builtins.print') as printed:
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START)
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START+29.999)
            self.assertEqual(printed.call_count, 1)
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START+30)
        self.assertEqual(printed.call_count, 2)
        self.assertIn('API Memory Ownership Summary', printed.call_args.args[0])
        self.assertEqual(self.psutil.Process.call_count, 2)

    def test_observation_failure_is_isolated_and_reports_only_exception_type(self):
        requests = Mock()
        requests.items.side_effect = RuntimeError('private-exception-marker')
        self.api._BinanceAPIManager__binance_fetchRequests = requests
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=100):
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START)
        message = self.logger.call_args.kwargs['message']
        self.assertIn('unavailable', message)
        self.assertIn('error=RuntimeError', message)
        self.assertNotIn('private-exception-marker', message)
        self.logger.side_effect = RuntimeError('logger failure')
        with patch('live.core.exchange.binance_api.time.monotonic', return_value=130):
            self.api._BinanceAPIManager__flushMemoryDiagnostics(START+30)


class APIMemoryDiagnosticSpeed(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_MEMORY_DIAGNOSTIC_SPEED') == '1',
                         'Explicit unchanged-HEAD memory diagnostic benchmark required')
    def test_memory_diagnostic_head_and_candidate_speed(self):
        import hashlib
        import subprocess
        import types
        from pathlib import Path
        from concurrent.futures import Future
        from live.core.exchange import binance_api
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Benchmark must not enable network probes')
        sourcePath = Path(binance_api.__file__).resolve()
        root = Path(subprocess.check_output(['git', '-C', str(sourcePath.parent), 'rev-parse', '--show-toplevel'],
                                           text=True).strip())
        relative = sourcePath.relative_to(root).as_posix()
        head = subprocess.check_output(['git', '-C', str(root), 'show', 'HEAD:'+relative])
        candidate = sourcePath.read_bytes()
        variants = {}
        for name, source in (('head', head), ('candidate', candidate)):
            module = types.ModuleType('_memory_diagnostic_'+name)
            module.__file__ = str(sourcePath)
            # Execute each complete, unchanged source; no AST rewriting or method substitutions.
            exec(compile(source, str(sourcePath)+'@'+name, 'exec'), module.__dict__)
            apiType = module.BinanceAPIManager
            self.assertTrue(hasattr(apiType, '_BinanceAPIManager__flushMemoryDiagnostics'),
                            name+' does not contain the diagnostic; cannot compare this HEAD')
            variants[name] = apiType
        metadata = {'event': 'memory_diagnostic_benchmark_sources',
                    'head_sha256': hashlib.sha256(head).hexdigest(),
                    'candidate_sha256': hashlib.sha256(candidate).hexdigest(),
                    'symbols': 50, 'types': 4, 'tasks': 2500,
                    'limitation': 'scan_ms is the method-reported rounded collection cost; full_ns includes JSON, logger formatting and an in-memory print sink, excluding terminal IO.'}
        print(json.dumps(metadata), flush=True)
        for longCount in (7, 50):
            now = time.monotonic()
            requests = {}
            stream = {}
            for index in range(50):
                symbol = f'SYMBOL{index:02d}'
                requests[symbol] = {}
                stream[symbol] = {}
                for targetIndex, target in enumerate(('kline', 'depth', 'aggTrade', 'metric')):
                    tasks = []
                    for taskIndex in range(12+(index*4+targetIndex) % 2):
                        future = Future()
                        if taskIndex % 3 == 0:
                            future.set_result(b'x'*64)
                        elif taskIndex % 3 == 1:
                            future.set_running_or_notify_cancel()
                        tasks.append({'source': 'VISION', 'status': 'waitingResult', 'future': future})
                    request = {'requestID': index*4+targetIndex, '_status': 'handleTasks',
                               '_queuedAt': now-600 if target == 'metric' and index < longCount else now-1,
                               '_selections': 4, '_lastSelectedAt': now-5,
                               'recentRecovery': target == 'metric' and index % 2 == 0,
                               '_tasks': tasks}
                    requests[symbol][(target, 'dm')] = deque([request])
            self.assertEqual(sum(len(queue[0]['_tasks']) for values in requests.values()
                                 for queue in values.values()), 2500)
            current = requests['SYMBOL00'][('metric', 'dm')][0]
            records = []
            for iteration in range(41):
                order = ('head', 'candidate') if iteration % 2 == 0 else ('candidate', 'head')
                for name in order:
                    apiType = variants[name]
                    api = apiType.__new__(apiType)
                    api.config_BinanceAPI = {'print_Update': False, 'print_Warning': False, 'print_Error': False}
                    api._BinanceAPIManager__binance_fetchRequests = requests
                    api._BinanceAPIManager__binance_TWM_StreamingData = stream
                    api._BinanceAPIManager__currentFetchRequest = current
                    output = []

                    def sink(*args, **kwargs):
                        output.append(args[0])

                    with patch('builtins.print', new=sink):
                        started = time.perf_counter_ns()
                        api._BinanceAPIManager__flushMemoryDiagnostics(START)
                        elapsed = time.perf_counter_ns()-started
                    self.assertEqual(len(output), 1)
                    self.assertIn('counts=', output[0], output[0])
                    counts = json.JSONDecoder().raw_decode(output[0].split('counts=', 1)[1])[0]
                    self.assertEqual(counts['total_task_count'], 2500)
                    if name == 'candidate':
                        detail = counts['long_wait_metric_dm']
                        self.assertEqual((detail['total'], len(detail['rows']), detail['omitted']),
                                         (longCount, longCount, 0))
                    if iteration:
                        records.append({'variant': name, 'iteration': iteration,
                                        'scan_ms': counts['scan_ms'], 'full_ns': elapsed,
                                        'inspected_tasks': counts['inspected_task_count'],
                                        'truncated': counts['truncated']})
            print(json.dumps({'event': 'memory_diagnostic_benchmark_raw', 'long_metric_requests': longCount,
                              'warmups_per_variant': 1, 'samples_per_variant': 40,
                              'samples': records}), flush=True)


class APIConnectionTransitionCheckpoint(unittest.TestCase):
    """Real connection checks and transition handlers; only external IO is replaced."""
    def boundary(self, module):
        from contextlib import contextmanager, ExitStack
        from unittest.mock import mock_open

        @contextmanager
        def offline():
            output = []
            sock, client, ipcA = Mock(), Mock(), Mock()
            symbols = [{'symbol': f'SYMBOL{index:02d}', 'contractType': 'PERPETUAL',
                        'status': 'TRADING', 'filters': []} for index in range(50)]
            client.get_system_status.return_value = {'status': 0}
            client.futures_exchange_info.return_value = {
                'symbols': symbols, 'rateLimits': [dict(rateLimitType='REQUEST_WEIGHT',
                    interval='MINUTE', intervalNum=1, limit=2400)]}
            with ExitStack() as stack:
                stack.enter_context(patch('builtins.open', mock_open(read_data='{}')))
                stack.enter_context(patch('builtins.print', side_effect=lambda *args, **kwargs: output.append(args)))
                stack.enter_context(patch.object(module.socket, 'socket', return_value=sock))
                stack.enter_context(patch.object(module.binance, 'Client', return_value=client))
                stack.enter_context(patch.object(module.binance, 'ThreadedWebsocketManager', return_value=Mock()))
                stack.enter_context(patch.object(module.requests, 'Session', return_value=Mock()))
                stack.enter_context(patch.object(module, 'ThreadPoolExecutor', return_value=Mock()))
                stack.enter_context(patch.object(module.time, 'time', return_value=START))
                stack.enter_context(patch.object(module.time, 'sleep'))
                yield output, sock, client, ipcA
        return offline()

    def initialized(self, module, ipcA):
        # The actual constructor/config loader/logger run with memory-only file IO.
        return module.BinanceAPIManager('offline-project', ipcA)

    def transitions(self, output):
        return [str(args[0]) for args in output if args and 'Connection State Transition: ' in str(args[0])]

    def invoke(self, api):
        api._BinanceAPIManager__checkConnections()

    def test_normal_network_failure_skip_and_recovery(self):
        from live.core.exchange import binance_api as module
        with self.boundary(module) as (output, sock, client, ipcA):
            api = self.initialized(module, ipcA)
            self.invoke(api)
            self.assertTrue(api._BinanceAPIManager__connection_serverAvailable)
            self.assertEqual(len(api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols), 50)
            output.clear()
            self.invoke(api)
            self.assertFalse(self.transitions(output), 'Steady normal checks must not emit transition diagnostics')
            client.get_system_status.reset_mock()
            sock.connect.side_effect = OSError('private-url?token=secret-network')
            self.invoke(api)
            self.assertFalse(api._BinanceAPIManager__connection_serverAvailable)
            self.assertFalse(api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols)
            client.get_system_status.assert_not_called()
            message = self.transitions(output)[0]
            for field in ('unix_s=', 'pid=', 'available_before=True available_after=False',
                          'network=False network_exception=OSError',
                          'binance_skipped=True binance_status=None binance_exception=None',
                          'onServerUnavailable_entering=True'):
                self.assertIn(field, message)
            self.assertNotIn('secret-network', message)
            self.assertLess(output.index(next(args for args in output if message == str(args[0]))),
                            next(index for index, args in enumerate(output) if 'BINANCE SERVER NOW UNAVAILABLE!' in str(args[0])))
            self.invoke(api)
            self.assertEqual(len(self.transitions(output)), 1)
            sock.connect.side_effect = None
            self.invoke(api)
            self.assertTrue(api._BinanceAPIManager__connection_serverAvailable)
            recovered = self.transitions(output)[-1]
            for field in ('available_before=False available_after=True', 'network_exception=None',
                          'binance_skipped=False binance_status=0 binance_exception=None',
                          'onServerUnavailable_entering=False'):
                self.assertIn(field, recovered)
            self.assertEqual(len(self.transitions(output)), 2)

    def test_google_timeout_preserves_available_market_state_only_on_status_zero(self):
        from live.core.exchange import binance_api as module
        with self.boundary(module) as (output, sock, client, ipcA):
            api = self.initialized(module, ipcA)
            self.invoke(api)
            symbols = api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols
            streaming = {'SYMBOL00': {'subscriptions': [('offline', 0)], 'data': [1, 2]}}
            api._BinanceAPIManager__binance_TWM_StreamingData = streaming
            manager = api._BinanceAPIManager__binance_TWM
            manager.reset_mock()
            output.clear()
            client.get_system_status.reset_mock()
            sock.connect.side_effect = TimeoutError('secret-timeout-payload')
            for _ in range(2):
                self.invoke(api)
                self.assertTrue(api._BinanceAPIManager__connection_serverAvailable)
                self.assertIs(api._BinanceAPIManager__binance_client_default, client)
                self.assertIs(api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols, symbols)
                self.assertEqual(len(symbols), 50)
                self.assertIs(api._BinanceAPIManager__binance_TWM_StreamingData, streaming)
                self.assertIs(api._BinanceAPIManager__binance_TWM, manager)
            self.assertEqual(client.get_system_status.call_count, 2)
            manager.stop.assert_not_called()
            self.assertFalse(manager.method_calls)
            self.assertFalse(self.transitions(output))
            self.assertNotIn('secret-timeout-payload', str(output))

    def test_google_timeout_failed_binance_status_or_exception_disconnects(self):
        from live.core.exchange import binance_api as module
        for status in (1, 7, None, '0', False, 0.0, 'secret-status'):
            with self.subTest(status=status), self.boundary(module) as (output, sock, client, ipcA):
                api = self.initialized(module, ipcA)
                self.invoke(api)
                output.clear()
                client.get_system_status.reset_mock()
                client.get_system_status.return_value = {'status': status}
                sock.connect.side_effect = TimeoutError('offline timeout')
                self.invoke(api)
                client.get_system_status.assert_called_once_with()
                self.assertFalse(api._BinanceAPIManager__connection_serverAvailable)
                self.assertFalse(api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols)
                message = self.transitions(output)[0]
                self.assertIn('binance_skipped=False', message)
                self.assertIn(f'binance_status={status if type(status) is int else None} binance_exception=None', message)
        with self.boundary(module) as (output, sock, client, ipcA):
            api = self.initialized(module, ipcA)
            self.invoke(api)
            output.clear()
            client.get_system_status.reset_mock()
            client.get_system_status.side_effect = RuntimeError('secret-binance-error')
            sock.connect.side_effect = TimeoutError('offline timeout')
            self.invoke(api)
            client.get_system_status.assert_called_once_with()
            self.assertFalse(api._BinanceAPIManager__connection_serverAvailable)
            self.assertIn('binance_skipped=False binance_status=None binance_exception=RuntimeError',
                          self.transitions(output)[0])
            self.assertNotIn('secret-binance-error', str(output))

    def test_google_timeout_ineligible_paths_keep_existing_skip(self):
        from live.core.exchange import binance_api as module
        cases = {'startup': {}, 'already_unavailable': {'connection_serverAvailable': False},
                 'missing_client': {'binance_client_default': None},
                 'user_client': {'binance_client_users': {'offline': {}}},
                 'active_account': {'binance_activatedAccounts_LocalIDs': ['offline']},
                 'created_order': {'binance_createdOrders': {'offline': {}}},
                 'fetch_block': {'binance_fetchBlock': True},
                 'retry_after': {'binance_fetchRetryAfter': START+60},
                 'prior_binance_unavailable': {'connection_binance': 1},
                 'first_network': {'connection_network_first': True}}
        for case, changes in cases.items():
            with self.subTest(case=case), self.boundary(module) as (output, sock, client, ipcA):
                api = self.initialized(module, ipcA)
                if case != 'startup':
                    self.invoke(api)
                for field, value in changes.items():
                    setattr(api, '_BinanceAPIManager__'+field, value)
                client.get_system_status.reset_mock()
                sock.connect.side_effect = TimeoutError('offline timeout')
                self.invoke(api)
                self.assertFalse(api._BinanceAPIManager__connection_serverAvailable)
                client.get_system_status.assert_not_called()

    def test_binance_exception_status_and_sensitive_payload(self):
        from live.core.exchange import binance_api as module
        for status in (1, 7, 'secret-status\nsecret-line', None):
            with self.subTest(status=status), self.boundary(module) as (output, sock, client, ipcA):
                api = self.initialized(module, ipcA)
                self.invoke(api)
                output.clear()
                client.get_system_status.return_value = {'status': status}
                self.invoke(api)
                message = self.transitions(output)[0]
                self.assertFalse(api._BinanceAPIManager__connection_serverAvailable)
                self.assertIn(f'binance_skipped=False binance_status={status if type(status) is int else None} binance_exception=None', message)
                self.assertNotIn('secret-status', message)
                self.assertNotIn('\n', message)
        with self.boundary(module) as (output, sock, client, ipcA):
            api = self.initialized(module, ipcA)
            self.invoke(api)
            output.clear()
            error = RuntimeError('Authorization=secret-key https://private.invalid?signature=secret-signature')
            error.response = Mock(headers={'Set-Cookie': 'secret-cookie'}, text='secret-body')
            client.get_system_status.side_effect = error
            self.invoke(api)
            message = self.transitions(output)[0]
            self.assertIn('binance_skipped=False binance_status=None binance_exception=RuntimeError', message)
            for secret in ('secret-key', 'private.invalid', 'secret-signature', 'secret-cookie', 'secret-body', 'Authorization', 'Set-Cookie'):
                self.assertNotIn(secret, message)
            client.get_system_status.side_effect = None
            self.invoke(api)
            self.assertIn('binance_exception=None', self.transitions(output)[-1])
            self.assertTrue(api._BinanceAPIManager__connection_serverAvailable)

    def test_diagnostic_failure_does_not_block_transition(self):
        from live.core.exchange import binance_api as module
        with self.boundary(module) as (output, sock, client, ipcA):
            api = self.initialized(module, ipcA)
            self.invoke(api)
            original = api._BinanceAPIManager__logger
            def failing_diagnostic(*args, **kwargs):
                if kwargs.get('logType') == 'Diagnostic':
                    raise OSError('offline diagnostic sink failure')
                return original(*args, **kwargs)
            api._BinanceAPIManager__logger = failing_diagnostic
            sock.connect.side_effect = OSError('offline failure')
            self.invoke(api)
            self.assertFalse(api._BinanceAPIManager__connection_serverAvailable)
            self.assertIsNone(api._BinanceAPIManager__binance_client_default)
            sock.connect.side_effect = None
            self.invoke(api)
            self.assertTrue(api._BinanceAPIManager__connection_serverAvailable)

    def collecting(self, module, api, client):
        # External client/socket responses only; production checks remain intact.
        client.API_KEY = None
        client.API_SECRET = None
        manager = api._BinanceAPIManager__binance_TWM
        manager.is_alive.return_value = True
        api._BinanceAPIManager__binance_TWM_Connections = {
            1: dict(status=module.TWMSTATUS_READY, connectionName_market='market-1',
                    connectionName_public='public-1', buffer=deque([{'offline': True}]), symbols=set(f'SYMBOL{index:02d}' for index in range(50)))}
        api._BinanceAPIManager__binance_TWM_StreamingData = {
            f'SYMBOL{index:02d}': dict(subscriptions=[('offline', index)], depth=list(range(99)))
            for index in range(50)}
        manager.reset_mock()
        return manager

    def test_binance_read_timeout_single_preserves_then_resumes_and_rearms(self):
        from live.core.exchange import binance_api as module
        with self.boundary(module) as (output, sock, client, ipcA):
            api = self.initialized(module, ipcA)
            self.invoke(api)
            manager = self.collecting(module, api, client)
            symbols = api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols
            streams = api._BinanceAPIManager__binance_TWM_StreamingData
            connections = api._BinanceAPIManager__binance_TWM_Connections
            exchange_reads = client.futures_exchange_info.call_count
            for _ in range(2):
                client.get_system_status.side_effect = module.requests.exceptions.ReadTimeout('secret-timeout')
                self.invoke(api)
                self.assertFalse(api._BinanceAPIManager__connection_serverAvailable)
                self.assertTrue(api._BinanceAPIManager__loopSleepDeterminer())
                self.assertEqual(api._BinanceAPIManager__connection_binance, -1)
                self.assertIs(api._BinanceAPIManager__binance_client_default, client)
                self.assertIs(api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols, symbols)
                self.assertIs(api._BinanceAPIManager__binance_TWM_StreamingData, streams)
                self.assertIs(api._BinanceAPIManager__binance_TWM_Connections, connections)
                self.assertEqual(len(streams), 50)
                self.assertTrue(all(row['depth'] == list(range(99)) for row in streams.values()))
                rejected = api._BinanceAPIManager__far_setPositionLeverage('TRADEMANAGER', 1, 'offline', 'SYMBOL00', 2)
                self.assertEqual(rejected['failType'], 'SERVERUNAVAILABLE')
                client.futures_change_leverage.assert_not_called()
                manager.stop_socket.assert_not_called()
                client.get_system_status.side_effect = None
                self.invoke(api)
                self.assertTrue(api._BinanceAPIManager__connection_serverAvailable)
                self.assertFalse(api._BinanceAPIManager__loopSleepDeterminer())
                self.assertIs(api._BinanceAPIManager__binance_TWM_StreamingData, streams)
                self.assertEqual(client.futures_exchange_info.call_count, exchange_reads)
                manager.stop_socket.assert_not_called()
            self.assertNotIn('secret-timeout', str(output))

    def test_binance_read_timeout_second_failure_cleans_once_and_recovers(self):
        from live.core.exchange import binance_api as module
        for failure in ('timeout', 'network', 'status', 'exception'):
            with self.subTest(failure=failure), self.boundary(module) as (output, sock, client, ipcA):
                api = self.initialized(module, ipcA)
                self.invoke(api)
                manager = self.collecting(module, api, client)
                client.get_system_status.side_effect = module.requests.exceptions.ReadTimeout('offline')
                self.invoke(api)
                manager.stop_socket.assert_not_called()
                if failure == 'network':
                    sock.connect.side_effect = OSError('offline')
                elif failure == 'status':
                    client.get_system_status.side_effect = None
                    client.get_system_status.return_value = {'status': 1}
                elif failure == 'exception':
                    client.get_system_status.side_effect = RuntimeError('offline')
                self.invoke(api)
                self.assertFalse(api._BinanceAPIManager__connection_serverAvailable)
                self.assertFalse(api._BinanceAPIManager__binance_TWM_Connections)
                self.assertFalse(api._BinanceAPIManager__binance_TWM_StreamingData)
                self.assertEqual(len(api._BinanceAPIManager__binance_TWM_StreamingData_SubscriptionsBackUp), 50)
                self.assertEqual(manager.stop_socket.call_count, 2)
                self.invoke(api)
                self.assertEqual(manager.stop_socket.call_count, 2)
                sock.connect.side_effect = None
                client.get_system_status.side_effect = None
                client.get_system_status.return_value = {'status': 0}
                self.invoke(api)
                self.assertTrue(api._BinanceAPIManager__connection_serverAvailable)
                self.assertEqual(len(api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols), 50)

    def test_binance_read_timeout_ineligible_paths_disconnect(self):
        from live.core.exchange import binance_api as module
        cases = ('user_client', 'active_account', 'created_order', 'fetch_block', 'retry_after',
                 'not_ready', 'missing_market', 'missing_public',
                 'dead_manager', 'google_timeout', 'google_failure', 'no_connections')
        for case in cases:
            with self.subTest(case=case), self.boundary(module) as (output, sock, client, ipcA):
                api = self.initialized(module, ipcA)
                self.invoke(api)
                manager = self.collecting(module, api, client)
                fields = {'user_client': ('binance_client_users', {'offline': {}}),
                          'active_account': ('binance_activatedAccounts_LocalIDs', ['offline']),
                          'created_order': ('binance_createdOrders', {'offline': {}}),
                          'fetch_block': ('binance_fetchBlock', True),
                          'retry_after': ('binance_fetchRetryAfter', START+60)}
                if case in fields:
                    field, value = fields[case]
                    setattr(api, '_BinanceAPIManager__'+field, value)
                elif case == 'dead_manager':
                    manager.is_alive.return_value = False
                elif case in ('google_timeout', 'google_failure'):
                    sock.connect.side_effect = TimeoutError('offline') if case == 'google_timeout' else OSError('offline')
                elif case == 'no_connections':
                    api._BinanceAPIManager__binance_TWM_Connections.clear()
                else:
                    conn = api._BinanceAPIManager__binance_TWM_Connections[1]
                    conn[{'not_ready': 'status', 'missing_market': 'connectionName_market',
                          'missing_public': 'connectionName_public'}[case]] = None
                client.get_system_status.reset_mock()
                client.get_system_status.side_effect = module.requests.exceptions.ReadTimeout('offline')
                self.invoke(api)
                if case == 'retry_after':
                    # No request was sent: a hypothetical mock error is not a failed read.
                    client.get_system_status.assert_not_called()
                    self.assertTrue(api._BinanceAPIManager__connection_serverAvailable)
                    self.assertIs(api._BinanceAPIManager__binance_client_default, client)
                    self.assertTrue(api._BinanceAPIManager__binance_TWM_StreamingData)
                    manager.stop_socket.assert_not_called()
                    continue
                self.assertFalse(api._BinanceAPIManager__connection_serverAvailable)
                self.assertIsNone(api._BinanceAPIManager__binance_client_default)
                self.assertFalse(api._BinanceAPIManager__binance_TWM_StreamingData)

    def test_binance_read_timeout_terminate_cleans_once(self):
        from live.core.exchange import binance_api as module
        with self.boundary(module) as (output, sock, client, ipcA):
            api = self.initialized(module, ipcA)
            self.invoke(api)
            manager = self.collecting(module, api, client)
            client.get_system_status.side_effect = module.requests.exceptions.ReadTimeout('offline')
            self.invoke(api)
            manager.stop_socket.assert_not_called()
            api.terminate('offline')
            self.assertFalse(api._BinanceAPIManager__processLoopContinue)
            self.assertFalse(api._BinanceAPIManager__binance_TWM_StreamingData)
            self.assertEqual(manager.stop_socket.call_count, 2)
            api.terminate('offline')
            self.assertEqual(manager.stop_socket.call_count, 2)

    def test_binance_read_timeout_pending_safety_loss_cleans_before_resume(self):
        from live.core.exchange import binance_api as module
        for field, value in (('binance_client_users', {'offline': {}}),
                             ('binance_activatedAccounts_LocalIDs', ['offline']),
                             ('binance_createdOrders', {'offline': {}}),
                             ('binance_fetchBlock', True), ('binance_fetchRetryAfter', START+60)):
            with self.subTest(field=field), self.boundary(module) as (output, sock, client, ipcA):
                api = self.initialized(module, ipcA)
                self.invoke(api)
                manager = self.collecting(module, api, client)
                client.get_system_status.side_effect = module.requests.exceptions.ReadTimeout('offline')
                self.invoke(api)
                manager.stop_socket.assert_not_called()
                setattr(api, '_BinanceAPIManager__'+field, value)
                client.get_system_status.side_effect = None
                self.invoke(api)
                self.assertFalse(api._BinanceAPIManager__connection_serverAvailable)
                self.assertIsNone(api._BinanceAPIManager__binance_client_default)
                self.assertEqual(manager.stop_socket.call_count, 2)
                result = api._BinanceAPIManager__far_setPositionLeverage('TRADEMANAGER', 1, 'offline', 'SYMBOL00', 2)
                self.assertEqual(result['failType'], 'SERVERUNAVAILABLE')
                client.futures_change_leverage.assert_not_called()

    @unittest.skipUnless(os.environ.get('ATM_BINANCE_TIMEOUT_SPEED') == '1',
                         'Explicit original/candidate Binance timeout benchmark required')
    def test_binance_timeout_original_and_candidate_speed(self):
        import gc
        import hashlib
        from contextlib import ExitStack
        import statistics
        import subprocess
        import types
        from pathlib import Path
        from live.core.exchange import binance_api
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Benchmark must not enable network probes')
        source = Path(binance_api.__file__).resolve()
        root = Path(subprocess.check_output(['git', '-C', str(source.parent), 'rev-parse', '--show-toplevel'], text=True).strip())
        original = subprocess.check_output(['git', '-C', str(root), 'show', '00da98e:'+source.relative_to(root).as_posix()])
        candidate = source.read_bytes()
        variants = {}
        for name, data in (('original', original), ('candidate', candidate)):
            module = types.ModuleType('_binance_timeout_'+name)
            module.__file__ = str(source)
            exec(compile(data, str(source)+'@'+name, 'exec'), module.__dict__)
            variants[name] = module
        class OfflineSocket:
            def settimeout(self, timeout):
                pass
            def connect(self, address):
                pass
            def close(self):
                pass

        class OfflineStatus:
            def __init__(self):
                self.side_effect = None
                self.response = {'status': 0}
            def __call__(self):
                if self.side_effect is not None:
                    raise self.side_effect
                return self.response

        records, reproduction = [], {}
        scopes = ('steady_market_checks', 'normal_timeout_normal')
        for scope in scopes:
            for iteration in range(20):
                for name in (('original', 'candidate') if iteration % 2 == 0 else ('candidate', 'original')):
                    module = variants[name]
                    with self.boundary(module) as (output, sock, client, ipcA):
                        api = self.initialized(module, ipcA)
                        self.invoke(api)
                        manager = self.collecting(module, api, client)
                        streams = api._BinanceAPIManager__binance_TWM_StreamingData
                        # Timed external IO substitutes do not retain unittest.mock call histories.
                        # Both unchanged sources receive the same socket, clock and status responses.
                        client.get_system_status = OfflineStatus()
                        offline_socket = OfflineSocket()
                        with ExitStack() as timing_io:
                            timing_io.enter_context(patch.object(module.socket, 'socket', lambda *args, **kwargs: offline_socket))
                            timing_io.enter_context(patch.object(module.time, 'time', lambda: START))
                            collections_before = [row['collections'] for row in gc.get_stats()]
                            started = time.perf_counter_ns()
                            if scope == 'steady_market_checks':
                                for _ in range(200):
                                    self.invoke(api)
                            else:
                                self.invoke(api)
                                client.get_system_status.side_effect = module.requests.exceptions.ReadTimeout('offline')
                                self.invoke(api)
                                unavailable = not api._BinanceAPIManager__connection_serverAvailable
                                after_timeout = len(api._BinanceAPIManager__binance_TWM_StreamingData)
                                client.get_system_status.side_effect = None
                                self.invoke(api)
                            elapsed = time.perf_counter_ns()-started
                            collections = [row['collections']-before for row, before
                                           in zip(gc.get_stats(), collections_before)]
                        self.assertTrue(api._BinanceAPIManager__connection_serverAvailable)
                        if scope == 'normal_timeout_normal':
                            outcome = dict(unavailable_during_timeout=unavailable, streams_after_timeout=after_timeout,
                                           same_streams_after_recovery=api._BinanceAPIManager__binance_TWM_StreamingData is streams,
                                           stop_socket_calls=manager.stop_socket.call_count)
                            reproduction[name] = outcome
                            self.assertTrue(unavailable)
                            self.assertEqual(after_timeout, 0 if name == 'original' else 50)
                            self.assertEqual(manager.stop_socket.call_count, 2 if name == 'original' else 0)
                        records.append(dict(scope=scope, variant=name, iteration=iteration, elapsed_ns=elapsed, gc_collections=collections))
        summary, regressions = [], []
        for scope in scopes:
            means = {}
            for name in variants:
                values = [row['elapsed_ns'] for row in records if row['scope'] == scope and row['variant'] == name]
                means[name] = statistics.mean(values)
                summary.append(dict(scope=scope, variant=name, samples=len(values), mean_ns=means[name],
                                    median_ns=statistics.median(values)))
            regressions.append(dict(scope=scope, candidate_over_original=means['candidate']/means['original'],
                                    slowdown_at_least_10_percent=means['candidate'] >= means['original']*1.10))
        print(json.dumps(dict(event='binance_timeout_benchmark', baseline_revision='00da98e',
            original_sha256=hashlib.sha256(original).hexdigest(), candidate_sha256=hashlib.sha256(candidate).hexdigest(),
            symbols=50, synthetic_depth_entries_per_symbol=99, steady_checks_per_sample=200, samples=records, summary=summary,
            regressions=regressions, original_timeout_reproduction=reproduction, external_requests=0,
            limitation='Complete unchanged sources, identical offline input, alternating order, all 20 samples retained. No GC changes; GC collection deltas recorded. Timed socket/status/clock substitutes keep no mock call history. Timings include actual connection checks and normal-timeout-normal handlers; external IO uses memory responses only.')),
            flush=True)
        self.assertFalse(any(row['slowdown_at_least_10_percent'] for row in regressions),
                         'Candidate mean runtime regressed by at least 10%; inspect raw samples and repeat equal-load comparison')

    @unittest.skipUnless(os.environ.get('ATM_CONNECTION_DIAGNOSTIC_SPEED') == '1',
                         'Explicit unchanged-HEAD connection diagnostic benchmark required')
    def test_connection_diagnostic_head_and_candidate_speed(self):
        import gc
        import hashlib
        import statistics
        import subprocess
        import types
        from pathlib import Path
        from live.core.exchange import binance_api
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Benchmark must not enable network probes')
        source = Path(binance_api.__file__).resolve()
        root = Path(subprocess.check_output(['git', '-C', str(source.parent), 'rev-parse', '--show-toplevel'], text=True).strip())
        head = subprocess.check_output(['git', '-C', str(root), 'show', 'HEAD:'+source.relative_to(root).as_posix()])
        candidate = source.read_bytes()
        original_revision = '1d67265ef83105b74ddc5dfb27329adfe2517199'
        def load_variant(name, data):
            module = types.ModuleType('_connection_diagnostic_'+name)
            module.__file__ = str(source)
            exec(compile(data, str(source)+'@'+name, 'exec'), module.__dict__)
            return module

        def timeout_outcome(module):
            with self.boundary(module) as (output, sock, client, ipcA):
                api = self.initialized(module, ipcA)
                self.invoke(api)
                client.get_system_status.reset_mock()
                sock.connect.side_effect = TimeoutError('offline Google timeout')
                self.invoke(api)
                return dict(available=api._BinanceAPIManager__connection_serverAvailable,
                    symbols=len(api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols),
                    binance_checks=client.get_system_status.call_count)

        original_outcome = dict(available=False, symbols=0, binance_checks=0)
        fixed_outcome = dict(available=True, symbols=50, binance_checks=1)
        head_outcome = timeout_outcome(load_variant('current_head', head))
        self.assertIn(head_outcome, (original_outcome, fixed_outcome),
                      'HEAD timeout behavior must match the original or corrected contract')
        baseline_revision = original_revision if head_outcome == fixed_outcome else 'HEAD'
        baseline = (subprocess.check_output(['git', '-C', str(root), 'show',
                    original_revision+':'+source.relative_to(root).as_posix()])
                    if baseline_revision == original_revision else head)
        variants = {}
        diagnostics = {}
        for name, data in (('baseline', baseline), ('candidate', candidate)):
            variants[name] = load_variant(name, data)
            diagnostics[name] = b'Connection State Transition: ' in data
        records = []
        scopes = ('steady_checks', 'initialized_failure_recovery', 'google_timeout_binance_healthy')
        reproduction = {}
        for name, module in variants.items():
            reproduction[name] = timeout_outcome(module)
        self.assertEqual(reproduction['baseline'], original_outcome,
                         'Unchanged pre-fix baseline must reproduce the original timeout teardown')
        self.assertEqual(reproduction['candidate'], fixed_outcome)
        for scope in scopes:
            for iteration in range(21):
                for name in (('baseline', 'candidate') if iteration % 2 == 0 else ('candidate', 'baseline')):
                    module = variants[name]
                    with self.boundary(module) as (output, sock, client, ipcA):
                        if scope in ('steady_checks', 'google_timeout_binance_healthy'):
                            api = self.initialized(module, ipcA)
                            self.invoke(api)
                            output.clear()
                            if scope == 'google_timeout_binance_healthy':
                                sock.connect.side_effect = TimeoutError('offline Google timeout')
                        # Equal cleanup outside each measured interval; GC stays enabled.
                        gc.collect()
                        collections_before = [generation['collections'] for generation in gc.get_stats()]
                        started = time.perf_counter_ns()
                        if scope == 'steady_checks':
                            for _ in range(200):
                                self.invoke(api)
                        elif scope == 'google_timeout_binance_healthy':
                            self.invoke(api)
                        else:
                            api = self.initialized(module, ipcA)
                            self.invoke(api)
                            api._BinanceAPIManager__binance_TWM_StreamingData = {
                                f'SYMBOL{index:02d}': {'subscriptions': [('offline', index)]} for index in range(50)}
                            sock.connect.side_effect = OSError('offline failure')
                            self.invoke(api)
                            sock.connect.side_effect = None
                            self.invoke(api)
                        elapsed = time.perf_counter_ns()-started
                        collections = [generation['collections']-before for generation, before
                                       in zip(gc.get_stats(), collections_before)]
                        expected_available = scope != 'google_timeout_binance_healthy' or name == 'candidate'
                        self.assertEqual(api._BinanceAPIManager__connection_serverAvailable, expected_available)
                        self.assertEqual(len(api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols),
                                         50 if expected_available else 0)
                        if scope == 'steady_checks':
                            self.assertFalse(self.transitions(output))
                        elif scope == 'initialized_failure_recovery':
                            self.assertEqual(len(api._BinanceAPIManager__binance_TWM_StreamingData_SubscriptionsBackUp), 50)
                            self.assertEqual(len(self.transitions(output)), 3 if diagnostics[name] else 0)
                        if iteration:
                            records.append(dict(scope=scope, variant=name, iteration=iteration,
                                                elapsed_ns=elapsed, gc_collections=collections))
        summary = []
        for scope in scopes:
            for name in variants:
                values = [row['elapsed_ns'] for row in records if row['scope'] == scope and row['variant'] == name]
                summary.append(dict(scope=scope, variant=name, samples=len(values), mean_ns=statistics.mean(values), median_ns=statistics.median(values)))
        print(json.dumps(dict(event='connection_diagnostic_benchmark', head_sha256=hashlib.sha256(head).hexdigest(),
            baseline_revision=baseline_revision, baseline_sha256=hashlib.sha256(baseline).hexdigest(),
            current_head_timeout_outcome=head_outcome,
            candidate_sha256=hashlib.sha256(candidate).hexdigest(), symbols=50, warmups_per_scope_variant=1,
            steady_checks_per_sample=200, samples=records, summary=summary, external_requests=0,
            diagnostic_present=diagnostics,
            original_timeout_reproduction=reproduction,
            limitation='Complete unchanged sources; baseline is HEAD when it reproduces the original teardown, otherwise the specified pre-fix revision. Alternating order, fixed wall-clock input. gc.collect runs before each timed sample; GC remains enabled and generation collection deltas are recorded per sample. Steady scope includes actual checks; full scope includes actual initialization/config/logger, available/unavailable/recovery handlers and 50 subscription backup entries. External sockets, clients, websocket manager, executor, files, IPC and print are memory substitutes; startup sleep is suppressed. No real network/terminal latency.')), flush=True)


class FirstOpen1122Checkpoint(unittest.TestCase):
    """Actual first-open methods with structured Binance errors and offline clients."""
    def error(self, code=-1122, status=400, headers=None, api_error=True):
        import requests
        from binance.exceptions import BinanceAPIException
        response = requests.Response()
        response.status_code = status
        response.headers.update(headers or {})
        response._content = json.dumps({'code': code, 'msg': 'offline symbol failure'}).encode()
        error = BinanceAPIException(response, status, response.text)
        if not api_error:
            other = RuntimeError('offline error mentioning -1122')
            other.code, other.status_code, other.response = code, status, response
            return other
        return error

    def api(self, module, failure_stage=None, error=None):
        from types import SimpleNamespace
        api = module.BinanceAPIManager.__new__(module.BinanceAPIManager)
        api._BinanceAPIManager__binance_fetchBlock = False
        api._BinanceAPIManager__logger = lambda **kwargs: None
        api._BinanceAPIManager__checkAPIRateLimit = lambda **kwargs: True
        calls = []
        def fetch(**kwargs):
            calls.append(kwargs)
            if kwargs['symbol'] == 'ONTUSDT' and kwargs['interval'] == failure_stage:
                raise error
            # Valid nesting boundaries for month/day/hour/minute search.
            return [[int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())*1000]]
        client = SimpleNamespace(futures_historical_klines=fetch,
                                 futures_open_interest_hist=lambda **kwargs: [dict(
                                     timestamp=START*1000, sumOpenInterest='1', sumOpenInterestValue='2')],
                                 futures_global_longshort_ratio=lambda **kwargs: [dict(
                                     timestamp=START*1000, longShortRatio='3')])
        api._BinanceAPIManager__binance_client_default = client
        api._BinanceAPIManager__binance_firstOpenTSSearchRequests = {}
        api._BinanceAPIManager__binance_firstOpenTSSearchQueue = {}
        api._BinanceAPIManager__binance_firstOpenTSSearchQueue_lastUpdated_ns = 0
        api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols = {
            symbol: {'status': 'TRADING'} for symbol in ('ONTUSDT', 'THETAUSDT')}
        api._BinanceAPIManager__binance_visionExecutor = None
        api._BinanceAPIManager__binance_fetchRequests_currentTarget = None
        api._BinanceAPIManager__binance_fetchRequests_dmCausePause = False
        api._BinanceAPIManager__fetchDispatches = {}
        api._BinanceAPIManager__fetchDispatchRows = 0
        api._BinanceAPIManager__fetchDispatchID = 0
        api._BinanceAPIManager__fetchDispatchLastProbe = 0
        api._BinanceAPIManager__interruptedDMFetchRequest = None
        messages = []
        api.ipcA = SimpleNamespace(sendFARR=lambda **kwargs: messages.append(kwargs))
        return api, calls, messages

    def queued(self, module, failure_stage=None, error=None, symbols=('ONTUSDT', 'THETAUSDT')):
        api, calls, messages = self.api(module, failure_stage, error)
        for index, symbol in enumerate(symbols):
            api._BinanceAPIManager__far_addFirstOpenTSSearchRequest('DATAMANAGER', index, symbol, 'kline')
        return api, calls, messages

    def process(self, api):
        api._BinanceAPIManager__updateFirstOpenTSSearchQueues()
        api._BinanceAPIManager__processFirstOpenTSSearchRequests()

    def metric(self, api):
        task = {'status': 'pending', 'fetchTarget': (START, START+59)}
        api._BinanceAPIManager__handleFetchTask_REST_metric('THETAUSDT', 'dm', task, True, 9)
        return task

    def test_all_four_stages_only_structured_nonlimit_invalid_symbol_is_local(self):
        from live.core.exchange import binance_api
        cases = [(-1122, 400, {}, True, False), (-1122, 404, {}, True, False),
                 (-1122, 418, {}, True, True), (-1122, 429, {}, True, True),
                 (-1122, 503, {}, True, True), (-1122, 200, {}, True, True),
                 (-1122, 400, {'Retry-After': '0'}, True, True),
                 (-1122, 400, {'retry-after': ''}, True, True),
                 (-1121, 400, {}, True, False), (-1121, 404, {}, True, False),
                 (-1121, 429, {}, True, True), ('-1122', 400, {}, True, True),
                 (-1122, 400, {}, False, True)]
        for stage in ('1M', '1d', '1h', '1m'):
            for code, status, headers, api_error, blocked in cases:
                with self.subTest(stage=stage, code=code, status=status, headers=headers, api_error=api_error):
                    api, calls, messages = self.api(binance_api, stage, self.error(code, status, headers, api_error))
                    self.assertIsNone(api._BinanceAPIManager__searchKlineFirstOpenTS('ONTUSDT'))
                    self.assertEqual(api._BinanceAPIManager__binance_fetchBlock, blocked)
                    self.assertEqual(len(calls), ('1M', '1d', '1h', '1m').index(stage)+1)
                    self.assertFalse(messages)
            api, calls, _ = self.api(binance_api, stage, TimeoutError('offline timeout'))
            self.assertIsNone(api._BinanceAPIManager__searchKlineFirstOpenTS('ONTUSDT'))
            self.assertTrue(api._BinanceAPIManager__binance_fetchBlock)

    def test_existing_block_and_hour_retry_other_symbol_and_metric(self):
        from live.core.exchange import binance_api
        api, calls, _ = self.api(binance_api, '1M', self.error())
        api._BinanceAPIManager__binance_fetchBlock = True
        self.assertIsNone(api._BinanceAPIManager__searchKlineFirstOpenTS('ONTUSDT'))
        self.assertTrue(api._BinanceAPIManager__binance_fetchBlock)
        self.assertFalse(calls)
        for stage in ('1M', '1d', '1h', '1m'):
            with self.subTest(stage=stage):
                api, calls, messages = self.queued(binance_api, stage, self.error())
                clock = [START+7]
                with patch.object(binance_api.time, 'time_ns', side_effect=lambda: clock[0]*10**9):
                    self.process(api)
                    request = api._BinanceAPIManager__binance_firstOpenTSSearchRequests['ONTUSDT']['kline']
                    self.assertEqual(request['_status'], 'pending')
                    self.assertEqual(request['_waitUntil'], START+3607)
                    self.assertEqual([row['functionResult']['symbol'] for row in messages], ['THETAUSDT'])
                    self.assertEqual(self.metric(api)['status'], 'complete')
                    before = len(calls)
                    clock[0] = START+3606
                    self.process(api)
                    self.assertEqual(len(calls), before)
                    clock[0] = START+3607
                    self.process(api)
                    self.assertGreater(len(calls), before)
                    self.assertEqual(request['_waitUntil'], START+7207)
                    self.assertFalse(api._BinanceAPIManager__binance_fetchBlock)
                    before = len(calls)
                    clock[0] = START+7206
                    self.process(api)
                    self.assertEqual(len(calls), before)

    def test_other_failures_keep_next_minute_retry(self):
        from live.core.exchange import binance_api
        for error in (self.error('-1121'), self.error('-1122'), TimeoutError('offline')):
            for stage in ('1M', '1d', '1h', '1m'):
                with self.subTest(stage=stage, error=repr(error)):
                    api, _, _ = self.queued(binance_api, stage, error)
                    with patch.object(binance_api.time, 'time_ns', return_value=(START+7)*10**9):
                        self.process(api)
                    request = api._BinanceAPIManager__binance_firstOpenTSSearchRequests['ONTUSDT']['kline']
                    self.assertEqual(request['_waitUntil'], START+60)

    def test_real_rate_limiter_zero_positive_and_limit(self):
        from live.core.exchange import binance_api
        api, _, _ = self.api(binance_api)
        del api._BinanceAPIManager__checkAPIRateLimit
        api.config_BinanceAPI = {'rateLimitIPSharingNumber': 1}
        api._BinanceAPIManager__binance_activatedAccounts_LocalIDs = []
        api._BinanceAPIManager__binance_createdOrders = {}
        rate = dict(interval_sec=60, limit=100, tracker_usedLimit=10)
        api._BinanceAPIManager__binance_MarketExchangeInfo_RateLimits = {'REQUEST_WEIGHT': [rate]}
        logger = Mock()
        api._BinanceAPIManager__logger = logger
        check = api._BinanceAPIManager__checkAPIRateLimit
        self.assertTrue(check('REQUEST_WEIGHT', 0))
        self.assertEqual(rate['tracker_usedLimit'], 10)
        logger.assert_not_called()
        self.assertTrue(check('REQUEST_WEIGHT', 2))
        self.assertEqual(rate['tracker_usedLimit'], 12)
        self.assertEqual(logger.call_count, 1)
        self.assertIn('12/100', logger.call_args.kwargs['message'])
        logger.reset_mock()
        self.assertFalse(check('REQUEST_WEIGHT', 88))
        self.assertEqual(rate['tracker_usedLimit'], 12)
        rate['tracker_usedLimit'] = 100
        self.assertFalse(check('REQUEST_WEIGHT', 0))
        logger.assert_not_called()

    def test_1122_diagnostic_metadata_and_unknown_response_fields(self):
        from live.core.exchange import binance_api
        marker = 'private-retry-header-marker'
        cases = [(400, {}, '400', 'False', True),
                 (400, {'Retry-After': marker}, '400', 'True', False),
                 (429, {'retry-after': marker}, '429', 'True', False),
                 (400, None, '400', 'unknown', False),
                 ('400', {}, 'unknown', 'False', False),
                 (400.0, {}, 'unknown', 'False', False),
                 (True, {}, 'unknown', 'False', False),
                 (None, {}, 'unknown', 'False', False)]
        for status, headers, logged_status, logged_retry, skipped in cases:
            with self.subTest(status=status, status_type=type(status).__name__, headers=headers):
                error = self.error()
                error.status_code = status
                error.response.headers = headers
                api, calls, _ = self.api(binance_api, '1M', error)
                logger = Mock()
                api._BinanceAPIManager__logger = logger
                self.assertIsNone(api._BinanceAPIManager__searchKlineFirstOpenTS('ONTUSDT'))
                self.assertEqual(api._BinanceAPIManager__binance_fetchBlock, not skipped)
                self.assertEqual(len(calls), 1)
                diagnostics = [call.kwargs['message'] for call in logger.call_args_list
                               if call.kwargs.get('logType') == 'Diagnostic']
                self.assertEqual(len(diagnostics), 1)
                message = diagnostics[0]
                self.assertIn('First Open TS Invalid Symbol Status Error Classification', message)
                self.assertRegex(message, r'Symbol:\s+ONTUSDT\b')
                self.assertRegex(message, rf'HTTP Status:\s+{logged_status}\b')
                self.assertRegex(message, rf'Retry-After Present:\s+{logged_retry}\b')
                self.assertRegex(message, rf'Global Fetch Block Skipped:\s+{skipped}\b')
                for call in logger.call_args_list:
                    self.assertNotIn(marker, call.kwargs['message'])

    def variants(self):
        import subprocess
        import types
        from pathlib import Path
        from live.core.exchange import binance_api
        source = Path(binance_api.__file__).resolve()
        root = Path(subprocess.check_output(['git', '-C', str(source.parent), 'rev-parse', '--show-toplevel'], text=True).strip())
        original = subprocess.check_output(['git', '-C', str(root), 'show', '52ddc02:'+source.relative_to(root).as_posix()])
        candidate = source.read_bytes()
        variants = {}
        for name, data in (('original', original), ('candidate', candidate)):
            module = types.ModuleType('_first_open_1122_'+name)
            module.__file__ = str(source)
            exec(compile(data, str(source)+'@'+name, 'exec'), module.__dict__)
            variants[name] = module
        return original, candidate, variants

    @unittest.skipUnless(os.environ.get('ATM_FIRST_OPEN_1122_SPEED') == '1',
                         'Explicit offline historical first-open -1122 comparison required')
    def test_baseline_and_candidate_other_symbol_progress(self):
        _, _, variants = self.variants()
        for name, module in variants.items():
            with self.subTest(variant=name):
                api, calls, messages = self.queued(module, '1M', self.error())
                with patch.object(module.time, 'time_ns', return_value=(START+7)*10**9):
                    self.process(api)
                    task = self.metric(api)
                blocked = False
                self.assertEqual(api._BinanceAPIManager__binance_fetchBlock, blocked)
                self.assertEqual(task['status'], 'complete')
                symbols = [row['functionResult']['symbol'] for row in messages
                           if 'firstOpenTS' in row['functionResult']]
                self.assertEqual(symbols, ['THETAUSDT'])
                self.assertEqual(len(calls), 5)

    @unittest.skipUnless(os.environ.get('ATM_FIRST_OPEN_1122_SPEED') == '1',
                         'Explicit offline first-open -1122 benchmark required')
    def test_first_open_1122_original_and_candidate_speed(self):
        import hashlib
        import statistics
        self.assertIsNone(os.environ.get('ATM_MULTI_HTTP'), 'Benchmark must not enable network probes')
        original, candidate, variants = self.variants()
        records, outcomes = [], {}
        for scope in ('search_normal', 'search_1122', 'full_queue_normal', 'full_queue_1122'):
            for iteration in range(105):
                pair_work = {}
                for name in (('original', 'candidate') if iteration % 2 == 0 else ('candidate', 'original')):
                    module = variants[name]
                    failed = scope.endswith('1122')
                    stage = '1M' if failed else None
                    if scope == 'full_queue_1122':
                        api, calls, messages = self.queued(module, stage, self.error(), symbols=('ONTUSDT',))
                    else:
                        api, calls, messages = (self.queued if scope.startswith('full_queue') else self.api)(
                            module, stage, self.error() if failed else None)
                    with patch.object(module.time, 'time_ns', return_value=(START+7)*10**9):
                        started = time.perf_counter_ns()
                        if scope.startswith('full_queue'):
                            self.process(api)
                            if failed:
                                result = api._BinanceAPIManager__binance_firstOpenTSSearchRequests['ONTUSDT']['kline']['_status']
                            else:
                                result = self.metric(api)['status']
                        else:
                            result = api._BinanceAPIManager__searchKlineFirstOpenTS('ONTUSDT')
                        elapsed = time.perf_counter_ns()-started
                    blocked = False
                    self.assertEqual(api._BinanceAPIManager__binance_fetchBlock, blocked)
                    if scope.startswith('full_queue'):
                        self.assertEqual(result, 'pending' if failed else 'complete')
                        symbols = [row['functionResult'].get('symbol') for row in messages
                                   if 'firstOpenTS' in row['functionResult']]
                        self.assertEqual(symbols, [] if failed else ['ONTUSDT', 'THETAUSDT'])
                        self.assertEqual(len(calls), 1 if failed else 8)
                        self.assertFalse(api._BinanceAPIManager__binance_firstOpenTSSearchQueue)
                        if failed:
                            request = api._BinanceAPIManager__binance_firstOpenTSSearchRequests['ONTUSDT']['kline']
                            self.assertEqual(request['_waitUntil'], START+60 if name == 'original' else START+3607)
                            self.assertFalse(messages)
                    else:
                        self.assertEqual(result, None if failed else int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp()))
                        self.assertEqual(len(calls), 1 if failed else 4)
                    outcomes[scope+'_'+name] = dict(blocked=bool(blocked), result=result, requests=len(calls))
                    pair_work[name] = dict(requests=calls, responses=messages, result=result)
                    if iteration >= 5:
                        records.append(dict(scope=scope, variant=name, iteration=iteration, elapsed_ns=elapsed))
                self.assertEqual(pair_work['original'], pair_work['candidate'], 'Timed variants must perform identical work')
        summary = []
        for scope in ('search_normal', 'search_1122', 'full_queue_normal', 'full_queue_1122'):
            for name in variants:
                values = [row['elapsed_ns'] for row in records if row['scope'] == scope and row['variant'] == name]
                summary.append(dict(scope=scope, variant=name, n=len(values), mean_ns=statistics.mean(values), p50_ns=statistics.median(values)))
        print(json.dumps(dict(event='first_open_1122_benchmark', baseline_revision='52ddc02',
            original_sha256=hashlib.sha256(original).hexdigest(), candidate_sha256=hashlib.sha256(candidate).hexdigest(),
            summary=summary, samples=records, outcomes=outcomes, warmups_per_variant_scope=5,
            external_requests=0, database_access=False,
            limitation='Complete unchanged sources; 100 alternating measured pairs after five warmup pairs per scope. Identical offline input and per-pair request/response/result equality asserted. Instance initialization and request registration excluded. Search scope executes actual search. Normal full queue includes two kline requests and another-symbol pending Metric handler through FARR enqueue; error full queue contains only one failing kline request, queue update, processing and variant-specific retry scheduling (next minute versus failure time plus one hour). Each sample uses a fresh request, so retry delays do not remove timed work. Fixed clock. Other pending work progress is checked separately as regression, outside timings.')),
            flush=True)


    @unittest.skipUnless(os.environ.get('ATM_FIRST_OPEN_1122_SPEED') == '1',
                         'Explicit offline limiter comparison required')
    def test_zero_weight_limiter_and_metric_spacing_speed(self):
        from collections import deque
        import statistics
        _, _, variants = self.variants()
        records = []
        for scope in ('limiter_zero', 'metric_dm_pair_spacing'):
            for iteration in range(105):
                for name in (('original', 'candidate') if iteration % 2 == 0 else ('candidate', 'original')):
                    module = variants[name]
                    api, calls, messages = self.api(module)
                    del api._BinanceAPIManager__checkAPIRateLimit
                    api.config_BinanceAPI = {'rateLimitIPSharingNumber': 1}
                    api._BinanceAPIManager__binance_activatedAccounts_LocalIDs = []
                    api._BinanceAPIManager__binance_createdOrders = {}
                    rate = dict(interval_sec=60, limit=2400, tracker_usedLimit=100)
                    api._BinanceAPIManager__binance_MarketExchangeInfo_RateLimits = {'REQUEST_WEIGHT': [rate]}
                    logs = []
                    api._BinanceAPIManager__logger = lambda **kwargs: logs.append(kwargs)
                    api._BinanceAPIManager__metricRESTThrottle = dict(
                        requests=deque(), dmRequests=deque(), lastDM=100., blocked=None)
                    task = dict(status='pending', fetchTarget=(START, START+59))
                    with patch.object(module.time, 'monotonic', return_value=100.5):
                        started = time.perf_counter_ns()
                        if scope == 'limiter_zero':
                            result = api._BinanceAPIManager__checkAPIRateLimit(
                                'REQUEST_WEIGHT', 0, extraOnly=True, apply=True)
                        else:
                            result = api._BinanceAPIManager__handleFetchTask_REST_metric(
                                'THETAUSDT', 'dm', task, True, 9)
                        elapsed = time.perf_counter_ns()-started
                    self.assertEqual(rate['tracker_usedLimit'], 100)
                    self.assertFalse(api._BinanceAPIManager__binance_fetchBlock)
                    self.assertFalse(calls)
                    self.assertFalse(messages)
                    self.assertEqual(len(logs), 1 if name == 'original' else 0)
                    if scope == 'limiter_zero':
                        self.assertIs(result, True)
                    else:
                        self.assertIsNone(result)
                        self.assertEqual(task, dict(status='pending', fetchTarget=(START, START+59)))
                        self.assertEqual(api._BinanceAPIManager__metricRESTThrottle['blocked'], 'dm_pair_spacing')
                    if iteration >= 5:
                        records.append(dict(scope=scope, variant=name, elapsed_ns=elapsed))
        summary = []
        for scope in ('limiter_zero', 'metric_dm_pair_spacing'):
            for name in variants:
                values = [r['elapsed_ns'] for r in records if r['scope'] == scope and r['variant'] == name]
                summary.append(dict(scope=scope, variant=name, samples=len(values), mean_ns=statistics.mean(values)))
        print(json.dumps(dict(event='zero_weight_limiter_benchmark', baseline_revision='52ddc02',
            samples=records, summary=summary, external_requests=0,
            limitation='Fresh identical offline instances; five warmups and 100 alternating measured pairs. Actual limiter and full pending Metric handler, fixed monotonic time; logs use an in-memory sink. Setup excluded.')), flush=True)


class OfflineRetryWindow(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_MULTI_HTTP') == 'retry_window',
                         'Explicit offline minute-boundary diagnostic required')
    def test_metric_503_across_real_rate_window(self):
        """Observe the actual limiter at a wall-clock boundary. No external calls."""
        from live.core.exchange.binance_api import BinanceAPIManager
        api = BinanceAPIManager.__new__(BinanceAPIManager)
        api.config_BinanceAPI = {'rateLimitIPSharingNumber': 1}
        api._BinanceAPIManager__binance_activatedAccounts_LocalIDs = []
        api._BinanceAPIManager__binance_createdOrders = {}
        api._BinanceAPIManager__binance_fetchBlock = False
        api._BinanceAPIManager__logger = Mock()
        client = Mock()
        api._BinanceAPIManager__binance_client_default = client
        error = RuntimeError('offline HTTP 503')
        error.status_code = 503
        error.response = Mock(headers={'Retry-After': '120'})
        client.futures_open_interest_hist.side_effect = error
        task = {'status': 'pending', 'fetchTarget': (1797228000, 1797228059)}
        handler = api._BinanceAPIManager__handleFetchTask_REST_metric
        update = api._BinanceAPIManager__updateAPIRateLimiter
        started = time.time()
        window = int(started // 60)
        api._BinanceAPIManager__binance_MarketExchangeInfo_RateLimits = {
            'REQUEST_WEIGHT': [dict(interval_sec=60, limit=2400,
                                    tracker_intervalN=window, tracker_usedLimit=0)]}
        handler('THETAUSDT', 'poll', task, False, 7)
        self.assertEqual(client.futures_open_interest_hist.call_count, 1)
        self.assertTrue(api._BinanceAPIManager__binance_fetchBlock)
        self.assertEqual(task['status'], 'pending')
        print(json.dumps(dict(event='offline_503', epoch=started, retry_after=120,
                              symbol='THETAUSDT', external_requests=0)), flush=True)
        time.sleep(max(0., (window+1)*60+0.1-time.time()))
        update()
        blocked = api._BinanceAPIManager__binance_fetchBlock
        handler('THETAUSDT', 'poll', task, False, 7)
        elapsed = time.time()-started
        attempts = client.futures_open_interest_hist.call_count
        print(json.dumps(dict(event='offline_503_after_rollover', epoch=time.time(),
                              elapsed_seconds=elapsed, blocked_after_rollover=blocked,
                              simulated_attempts=attempts, external_requests=0,
                              early_retry=attempts > 1 and elapsed < 120,
                              limitation='Synthetic response, real limiter and handler; not a live request trace.')),
              flush=True)
        self.assertGreaterEqual(int(time.time() // 60), window+1)
        self.assertTrue(blocked)
        self.assertEqual(attempts, 1)
        client.futures_global_longshort_ratio.assert_not_called()


class IndependentONTProbe(unittest.TestCase):
    def test_opt_in_one_public_request(self):
        if os.environ.get('ATM_MULTI_HTTP') != 'ont':
            self.skipTest('Explicit opt-in required: ATM_MULTI_HTTP=ont')
        import requests

        requested = time.time()
        end = int(requested) // 300 * 300 + 299
        self.assertGreaterEqual(end, START, 'Probe start is in the future; no request sent')
        self.assertLessEqual(end - START + 1, 24 * 60 * 60,
                             'Probe range exceeds 24 hours; no request sent')
        context = {'diagnostic': 'independent_public_probe', 'symbol': 'ONTUSDT',
                   'endpoint': 'openInterestHist', 'period': '5m', 'limit': 500,
                   'request_utc': utc(requested), 'start_utc': utc(START),
                   'end_utc_inclusive': utc(end), 'start_ms': START * 1000,
                   'end_ms': end * 1000, 'request_budget': 1}
        print(json.dumps({**context, 'event': 'request'}, ensure_ascii=False), flush=True)
        session = requests.Session()
        session.trust_env = False
        session.auth = None
        session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
        started = time.monotonic()
        record = {**context, 'event': 'response', 'http_status': None,
                  'retry_after': None, 'server_date': None, 'used_weight_1m': None,
                  'code': None, 'rows': []}
        try:
            # Exactly one GET. No credentials, redirects, retries or other hosts.
            with session.get('https://fapi.binance.com/futures/data/openInterestHist',
                             params={'symbol': 'ONTUSDT', 'period': '5m',
                                     'startTime': START * 1000, 'endTime': end * 1000,
                                     'limit': 500}, timeout=(5, 15), stream=True,
                             allow_redirects=False) as response:
                record.update(http_status=response.status_code,
                              retry_after=response.headers.get('Retry-After'),
                              server_date=response.headers.get('Date'),
                              used_weight_1m=response.headers.get('X-MBX-USED-WEIGHT-1M'))
                body = bytearray()
                for chunk in response.iter_content(65536):
                    if len(body) + len(chunk) > 1024 * 1024:
                        raise ValueError('Response size cap exceeded')
                    body.extend(chunk)
                try:
                    payload = json.loads(body)
                except (ValueError, UnicodeError):
                    payload = None
                if isinstance(payload, dict):
                    code = payload.get('code')
                    if type(code) is int:
                        record['code'] = code
                    elif (isinstance(code, str) and 0 < len(code) <= 32
                          and code.isascii()
                          and (code[1:] if code.startswith('-') else code).isdigit()):
                        record['code'] = code
                elif isinstance(payload, list):
                    if len(payload) > 500:
                        raise ValueError('Response row cap exceeded')
                    for row in payload:
                        row = row if isinstance(row, dict) else {}
                        timestamp = row.get('timestamp')

                        def valid(field):
                            value = row.get(field)
                            if isinstance(value, bool) or value is None:
                                return False
                            try:
                                return math.isfinite(float(value)) and float(value) >= 0
                            except (ValueError, TypeError, OverflowError):
                                return False

                        record['rows'].append({
                            'symbol': 'ONTUSDT' if row.get('symbol') == 'ONTUSDT' else None,
                            'symbol_valid': row.get('symbol') == 'ONTUSDT',
                            'timestamp_ms': timestamp if type(timestamp) is int else None,
                            'timestamp_valid': type(timestamp) is int
                            and START * 1000 <= timestamp <= end * 1000
                            and timestamp % 300000 == 0,
                            'sumOpenInterest_valid': valid('sumOpenInterest'),
                            'sumOpenInterestValue_valid': valid('sumOpenInterestValue')})
                record['payload_type'] = type(payload).__name__
        except Exception as error:
            # Exception text may carry a URL or payload; emit its type only.
            record['exception_type'] = type(error).__name__
        finally:
            record['duration_ms'] = round((time.monotonic() - started) * 1000, 3)
            session.close()
            print(json.dumps(record, ensure_ascii=False), flush=True)
        self.assertNotIn('exception_type', record, 'Independent probe failed; see sanitized JSONL')
        self.assertEqual(record['http_status'], 200,
                         'Independent probe HTTP failure; no retry is permitted')
        self.assertEqual(record['payload_type'], 'list')


class IndependentPairProbe(unittest.TestCase):
    def test_opt_in_bounded_public_pair(self):
        if os.environ.get('ATM_MULTI_HTTP') != 'pair':
            self.skipTest('Explicit opt-in required: ATM_MULTI_HTTP=pair')
        import re
        from pathlib import Path
        import psutil
        import requests

        pid = int(os.environ['ATM_MULTI_PID'])
        created = float(os.environ['ATM_MULTI_CREATED'])
        until = float(os.environ['ATM_MULTI_UNTIL'])
        self.assertTrue(math.isfinite(created) and math.isfinite(until))
        logs = Path(__file__).resolve().parents[2] / 'logs' / 'live' / 'core'
        offsets = {path: path.stat().st_size for path in logs.glob('????-??-??.log')}
        started = time.time()
        first_bucket = int(started) // 300 * 300
        requests_sent = 0
        last_request = None
        partials = {}
        # Match status/error contexts, never bare 429/418 in times or prices.
        trouble = re.compile(
            r'(?:HTTP(?:\s+Status)?|status(?:_code)?|APIError\s*\(code)'
            r'\s*[:=]?\s*(?:429|418)\b|\bcode\s*[=:]\s*-1003\b|'
            r'too many requests|IP (?:address )?(?:has been )?banned|'
            r'rate[ -]?limit(?:ed|ing|\s+(?:exceeded|failure|error|hit|reached))', re.I)

        def emit(event, **fields):
            now = time.time()
            print(json.dumps({'diagnostic': 'independent_public_pair_not_collector',
                              'event': event, 'epoch': now, 'utc': utc(now),
                              'requests_sent': requests_sent, **fields},
                             ensure_ascii=False), flush=True)

        def stop_reason():
            if time.time() >= until:
                return 'absolute_deadline'
            try:
                process = psutil.Process(pid)
                if abs(process.create_time() - created) > 0.01 or not process.is_running():
                    return 'pid_identity_changed'
                for path in logs.glob('????-??-??.log'):
                    position = offsets.get(path, 0)
                    size = path.stat().st_size
                    if size < position:
                        return 'core_log_truncated'
                    if size - position > 4 * 1024 * 1024:
                        return 'core_log_tail_cap'
                    if size == position:
                        continue
                    with path.open('rb') as source:
                        source.seek(position)
                        data = source.read(min(size - position, 4 * 1024 * 1024))
                    offsets[path] = position + len(data)
                    data = partials.get(path, b'') + data
                    lines = data.split(b'\n')
                    partials[path] = lines.pop()
                    if len(partials[path]) > 65536:
                        return 'core_log_line_cap'
                    for line in lines:
                        try:
                            entry = json.loads(line)
                            timestamp = datetime.fromisoformat(entry['timestamp']).timestamp()
                            message = entry.get('message', '')
                        except (ValueError, TypeError, KeyError):
                            return 'core_log_unreadable'
                        if timestamp >= started and trouble.search(str(message)):
                            return 'core_log_rate_limit_trouble'
            except (psutil.Error, OSError):
                return 'process_or_log_unavailable'
            return None

        def wait_until(target):
            while True:
                reason = stop_reason()
                if reason:
                    return reason
                remaining = target - time.time()
                if remaining <= 0:
                    return None
                time.sleep(min(0.5, remaining))

        def valid_oi(row, field):
            value = row.get(field)
            try:
                return (not isinstance(value, bool) and value is not None
                        and math.isfinite(float(value)) and float(value) >= 0)
            except (ValueError, TypeError, OverflowError):
                return False

        session = requests.Session()
        session.trust_env = False
        session.auth = None
        session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
        reason = None
        emit('start', pid=pid, process_created=created, until_epoch=until,
             new_windows=6, request_budget=26, target_offsets_seconds=[12, 65])
        try:
            # A mid-window baseline consumes two requests; six NEW windows use 24.
            schedule = []
            if started > first_bucket:
                schedule.append((first_bucket, 'baseline', started))
            for index in range(1, 7):
                bucket = first_bucket + index * 300
                schedule.extend((bucket, phase, bucket + offset)
                                for phase, offset in (('early', 12), ('late', 65)))
            for bucket, phase, target in schedule:
                # Five seconds of scheduling tolerance accommodates the spaced pair.
                # Missed slots are skipped, never replayed as catch-up traffic.
                if phase != 'baseline' and time.time() > target + 5:
                    emit('missed_slot', bucket_epoch=bucket, phase=phase,
                         target_epoch=target)
                    continue
                reason = wait_until(target)
                if reason:
                    break
                symbols = ('ONTUSDT', 'SOLUSDT')
                if (bucket // 300) % 2:
                    symbols = tuple(reversed(symbols))
                for symbol in symbols:
                    if last_request is not None:
                        reason = wait_until(last_request + 2)
                    if reason:
                        break
                    reason = stop_reason()
                    if reason:
                        break
                    now = time.time()
                    if phase != 'baseline' and now > target + 5:
                        emit('missed_slot', bucket_epoch=bucket, phase=phase,
                             target_epoch=target, symbol=symbol)
                        break
                    if requests_sent >= 26:
                        reason = 'request_budget'
                        break
                    # Leave room for the capped request before the global deadline.
                    if until - now < 8:
                        reason = 'insufficient_time_before_deadline'
                        break
                    begin = time.monotonic()
                    last_request = now
                    requests_sent += 1
                    record = {'symbol': symbol, 'phase': phase, 'bucket_epoch': bucket,
                              'bucket_utc': utc(bucket), 'target_epoch': target,
                              'request_epoch': now, 'request_offset_seconds': now - bucket,
                              'start_ms': (bucket - 600) * 1000,
                              'end_ms': (bucket + 299) * 1000,
                              'http_status': None, 'rows': []}
                    emit('request', **record)
                    try:
                        with session.get(
                            'https://fapi.binance.com/futures/data/openInterestHist',
                            params={'symbol': symbol, 'period': '5m',
                                    'startTime': record['start_ms'],
                                    'endTime': record['end_ms'], 'limit': 3},
                            timeout=(2, 3), stream=True, allow_redirects=False) as response:
                            record.update(http_status=response.status_code,
                                          retry_after=response.headers.get('Retry-After'),
                                          server_date=response.headers.get('Date'),
                                          used_weight_1m=response.headers.get('X-MBX-USED-WEIGHT-1M'))
                            if response.status_code != 200 or record['retry_after'] is not None:
                                reason = 'http_failure_or_retry_after'
                            else:
                                body = bytearray()
                                for chunk in response.iter_content(4096):
                                    if time.time() >= until or time.monotonic() - begin > 6:
                                        raise TimeoutError('Response total time cap')
                                    if len(body) + len(chunk) > 16384:
                                        raise ValueError('Response size cap')
                                    body.extend(chunk)
                                payload = json.loads(body)
                                if not isinstance(payload, list) or len(payload) > 3:
                                    raise ValueError('Unexpected payload')
                                for row in payload:
                                    if not isinstance(row, dict):
                                        raise ValueError('Unexpected row')
                                    timestamp = row.get('timestamp')
                                    record['rows'].append({
                                        'timestamp_ms': timestamp if type(timestamp) is int else None,
                                        'timestamp_valid': type(timestamp) is int
                                        and record['start_ms'] <= timestamp <= record['end_ms']
                                        and timestamp % 300000 == 0,
                                        'symbol_valid': row.get('symbol') == symbol,
                                        **{field + '_present': field in row for field in
                                           ('sumOpenInterest', 'sumOpenInterestValue')},
                                        **{field + '_valid': valid_oi(row, field) for field in
                                           ('sumOpenInterest', 'sumOpenInterestValue')}})
                                record['empty_list'] = not payload
                                record['bucket_presence'] = {
                                    str(check): any(row['timestamp_ms'] == check * 1000
                                                    for row in record['rows'])
                                    for check in (bucket - 600, bucket - 300, bucket)}
                    except Exception as error:
                        record['exception_type'] = type(error).__name__
                        reason = 'request_error'
                    record['duration_ms'] = round((time.monotonic() - begin) * 1000, 3)
                    record['response_epoch'] = time.time()
                    # Space requests by two seconds after completion as well.
                    last_request = record['response_epoch']
                    emit('response', **record)
                    if reason:
                        break
                    reason = stop_reason()
                    if reason:
                        break
                if reason:
                    break
        finally:
            session.close()
            emit('stop' if reason else 'complete', reason=reason)
        self.assertIsNone(reason, 'Independent pair stopped; see sanitized JSONL')


class RestartArchiveProbe(unittest.TestCase):
    """One explicit, bounded public archive listing for restart diagnosis."""
    @unittest.skipUnless(os.environ.get('ATM_MULTI_HTTP') == 'restart_archive',
                         'Explicit restart archive listing required')
    def test_restart_archive_listing(self):
        import re
        import requests
        import xml.etree.ElementTree as ET
        from datetime import date, timedelta

        symbol = os.environ.get('ATM_RESTART_ARCHIVE_SYMBOL', 'DASHUSDT')
        date_text = os.environ.get('ATM_RESTART_ARCHIVE_DATE', '2026-12-15')
        self.assertRegex(symbol, r'^[A-Z0-9]+USDT$')
        self.assertRegex(date_text, r'^\d{4}-\d{2}-\d{2}$')
        target_date = date.fromisoformat(date_text)
        marker_date = target_date - timedelta(days=5)
        prefix = f'data/futures/um/daily/aggTrades/{symbol}/'
        marker = f'{prefix}{symbol}-aggTrades-{marker_date.isoformat()}.zip'
        url = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/'
        session = requests.Session()
        session.mount('https://', requests.adapters.HTTPAdapter(max_retries=0))
        measured_at = datetime.now(timezone.utc).isoformat()
        status = retry_after = None
        present = most_recent = truncated = None
        outcome = None
        failure = None
        try:
            response = session.get(url, params={'prefix': prefix, 'marker': marker,
                                   'max-keys': 20}, timeout=(3, 5), allow_redirects=False)
            status = response.status_code
            retry_after = response.headers.get('Retry-After')
            if status != 200:
                outcome = 'http_error'
                failure = 'HTTP status was not 200'
            else:
                root = ET.fromstring(response.content)
                local_name = root.tag.rsplit('}', 1)[-1]
                contents = root.findall('.//{*}Contents')
                keys = [node.text for node in root.findall('.//{*}Contents/{*}Key') if node.text]
                trunc_text = root.findtext('.//{*}IsTruncated')
                if local_name != 'ListBucketResult' or trunc_text not in ('true', 'false'):
                    outcome = 'invalid_response'
                    failure = 'Malformed listing response'
                elif contents and len(keys) != len(contents):
                    outcome = 'invalid_response'
                    failure = 'Contents entry missing Key'
                else:
                    truncated = trunc_text == 'true'
                    dates = []
                    for key in keys:
                        match = re.search(re.escape(symbol) + r'-aggTrades-(\d{4}-\d{2}-\d{2})\.zip$', key)
                        if match:
                            dates.append(match.group(1))
                    present = any(key.endswith(f'{symbol}-aggTrades-{date_text}.zip') for key in keys)
                    most_recent = max(dates) if dates else None
                    if truncated and not present and (most_recent is None or most_recent < date_text):
                        present = None
                    outcome = 'empty_list' if not keys else 'listing'
        except (requests.RequestException, ET.ParseError, ValueError) as error:
            outcome = 'request_or_parse_error'
            error_type = type(error).__name__
            failure = error_type
        finally:
            session.close()
        print(json.dumps({'event': 'restart_archive_listing', 'symbol': symbol, 'date': date_text,
                          'outcome': outcome,
                          'http_status': status, 'retry_after': retry_after,
                          'measured_at_utc': measured_at, 'date_zip_present': present,
                          'most_recent_zip_date': most_recent, 'truncated': truncated,
                          **({'error_type': error_type} if 'error_type' in locals() else {})}), flush=True)
        if failure:
            self.fail(f'{outcome}: {failure}')
