"""Offline metric failure checkpoints; optional independent one-request probe.

Run through tests/run_tests.py test_live_multisymbol_http. Network access is
disabled unless ATM_MULTI_HTTP=ont. The probe does not start or query a collector.
"""
import json
import math
import os
import time
import unittest
from datetime import datetime, timezone
from unittest.mock import Mock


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
