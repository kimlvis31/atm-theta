"""Offline metric failure checkpoints; optional independent one-request probe.

Run through tests/run_tests.py test_live_multisymbol_http. Network access is
disabled unless ATM_MULTI_HTTP=ont or pair. Probes are independent of collectors.
"""
import json
import io
import math
import os
import time
import unittest
import zipfile
from datetime import datetime, timezone
from unittest.mock import Mock, patch


START = 1797173700  # 2026-12-13 23:55 KST / 14:55 UTC.


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


class MetricHTTPCheckpoint(unittest.TestCase):
    def setUp(self):
        from live.core.exchange.binance_api import BinanceAPIManager
        self.api = BinanceAPIManager.__new__(BinanceAPIManager)
        self.api._BinanceAPIManager__binance_fetchBlock = False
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
            self.assertEqual(self.api._BinanceAPIManager__binance_fetchRetryAfter, START+240)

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
        self.assertTrue(any(str(START+600) in message for message in warnings))
        self.assertTrue(any(str(START+3000) in message for message in warnings))
        self.assertEqual(task['data'][0][0][2:5], (2., 10., 1.))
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
