"""Offline account stream controls and unchanged existing REST-path comparison.

Run only via tests/run_tests.py test_account_stream. No network or live account
is needed; constructor/startup are never invoked on the production manager.
"""
import ast
from copy import deepcopy
import json
from pathlib import Path
import statistics
import subprocess
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch

from live.core.exchange.account_shadow_stream import AccountShadowStream


ROOT = Path(__file__).resolve().parents[2]
SOURCE = 'src/live/core/exchange/binance_api.py'
PREFIX = '_BinanceAPIManager'
SNAPSHOT = {'assets': [{'asset': 'USDT', 'walletBalance': '100',
                        'crossWalletBalance': '100'}], 'positions': []}


def manager_class(revision='current'):
    if revision == 'current':
        source = (ROOT / SOURCE).read_text(encoding='utf-8')
    else:
        source = subprocess.run(['git', '--no-replace-objects', 'show', revision + ':' + SOURCE],
                                cwd=ROOT, check=True, capture_output=True, text=True,
                                encoding='utf-8').stdout
    tree = ast.parse(source)
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                      and node.name == 'BinanceAPIManager')
    # Production methods compiled unchanged; their constructor has network and
    # IPC ownership and deliberately is not part of these offline fixtures.
    names = {'__readActivatedAccountsData', 'enableAccountShadow',
             'getAccountShadowDiagnostics', '__processAccountShadowStreams'}
    definition.body = [node for node in definition.body
                       if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {'time': time, '_BINANCE_RATELIMITTYPE_REQUESTWEIGHT': 'REQUEST_WEIGHT',
                 '_BINANCE_ACCOUNTDATAREADTOLERATEDCONSECUTIVEFAILS': 3}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), SOURCE, 'exec'), namespace)
    return namespace['BinanceAPIManager']


def manager_fixture(cls):
    manager = cls.__new__(cls)
    client = types.SimpleNamespace(API_KEY='OFFLINEKEY', futures_account=Mock(return_value=deepcopy(SNAPSHOT)))
    values = {'binance_activatedAccounts_LocalIDs': {'offline'},
              'binance_activatedAccounts_readInterval_ns': 0,
              'binance_activatedAccounts_lastDataRead_ns': 0,
              'binance_activatedAccounts_dataReadRequest': False,
              'binance_client_users': {'offline': {'accountInstance': client,
                                                 'nConsecutiveDataReadFails': 0}},
              'accountShadowStreams': {}, 'checkAPIRateLimit': Mock(return_value=True)}
    for key, value in values.items():
        setattr(manager, PREFIX + '__' + key, value)
    manager.ipcA = types.SimpleNamespace(sendFAR=Mock())
    return manager, client


class AccountStreamTests(unittest.TestCase):
    def observer(self, **kwargs):
        shadow = kwargs.pop('shadow', Mock())
        shadow.compare.return_value = {'mismatches': 0}
        return AccountShadowStream('OFFLINEKEY', shadow=shadow, **kwargs), shadow

    def test_default_and_unknown_account_never_start(self):
        manager, client = manager_fixture(manager_class())
        with patch.object(AccountShadowStream, 'start') as start:
            self.assertTrue(manager.enableAccountShadow('offline'))
            self.assertFalse(manager.enableAccountShadow('unknown', enabled=True))
            self.assertEqual(manager.getAccountShadowDiagnostics('offline'), {'status': 'disabled'})
            start.assert_not_called()
        client.futures_account.assert_not_called()

    def test_explicit_opt_in_existing_account_and_stop(self):
        manager, client = manager_fixture(manager_class())
        with patch.object(AccountShadowStream, 'start') as start:
            self.assertTrue(manager.enableAccountShadow('offline', enabled=True))
            self.assertTrue(manager.enableAccountShadow('offline', enabled=True))
            start.assert_called_once()
        stream = getattr(manager, PREFIX + '__accountShadowStreams')['offline']
        with patch.object(stream, 'stop') as stop:
            manager.enableAccountShadow('offline', enabled=False)
            stop.assert_called_once()
        self.assertEqual(manager.getAccountShadowDiagnostics('offline'), {'status': 'disabled'})

    def test_snapshot_is_copied_and_scoped(self):
        first, shadow = self.observer(wallClock=lambda: 1)
        second, other = self.observer(wallClock=lambda: 1)
        first._connected = True
        first._gap('connected')
        snapshot = deepcopy(SNAPSHOT)
        first.submitSnapshot(snapshot, 1001, 1002)
        snapshot['assets'][0]['walletBalance'] = '0'
        first._drain()
        self.assertEqual(shadow.compare.call_args.args[0][0]['walletBalance'], '100')
        other.compare.assert_not_called()
        self.assertEqual(first.diagnostics()['comparison'], {'mismatches': 0})
        self.assertEqual(second.diagnostics(), {'status': 'disabled'})

    def test_overflow_requires_fresh_snapshot_after_gap(self):
        stream, shadow = self.observer(queueSize=1, wallClock=lambda: 2)
        stream._connected = True
        stream._enqueue('event', {'e': 'ACCOUNT_UPDATE'})
        stream._enqueue('event', {'e': 'ACCOUNT_UPDATE'})
        stream.submitSnapshot(SNAPSHOT, 1999, 2001)
        stream._drain()
        shadow.compare.assert_not_called()
        shadow.onEvent.assert_not_called()
        shadow.invalidate.assert_called_with('queue_overflow')
        stream.submitSnapshot(SNAPSHOT, 2001, 2002)
        stream._drain()
        shadow.compare.assert_called_once()

    def test_disconnected_snapshots_cannot_reseed(self):
        stream, shadow = self.observer()
        stream.submitSnapshot(SNAPSHOT, 1, 2)
        stream._drain()
        shadow.compare.assert_not_called()

    def test_reconnect_discards_old_generation_and_inflight_rest(self):
        now = [2]
        stream, shadow = self.observer(wallClock=lambda: now[0])
        stream._connected = True
        stream._gap('connected')
        stream.submitSnapshot(SNAPSHOT, 2001, 2002)
        stream._enqueue('event', {'e': 'ACCOUNT_UPDATE'})
        now[0] = 3
        stream._gap('stream_interrupted')
        stream._connected = False
        stream._drain()
        shadow.compare.assert_not_called()
        shadow.onEvent.assert_not_called()
        now[0] = 4
        stream._connected = True
        stream._gap('connected')
        stream.submitSnapshot(SNAPSHOT, 3999, 4001)
        stream._drain()
        shadow.compare.assert_not_called()
        stream.submitSnapshot(SNAPSHOT, 4001, 4002)
        stream._drain()
        shadow.compare.assert_called_once()

    def test_gap_during_comparison_cannot_publish_old_generation(self):
        stream, shadow = self.observer(wallClock=lambda: 1)
        stream._connected = True
        stream._gap('connected')
        shadow.compare.side_effect = lambda *args, **kwargs: stream._gap('queue_overflow')
        stream.submitSnapshot(SNAPSHOT, 1001, 1002)
        stream._drain()
        self.assertEqual(stream.diagnostics(), {'status': 'resync', 'reason': 'queue_overflow'})
        shadow.invalidate.assert_called_with('queue_overflow')

    def test_reconnect_backoff_is_bounded_and_errors_are_redacted(self):
        stream, _ = self.observer(session=Mock())
        stream._requestKey = lambda: 'KEY123'
        attempts = []
        delays = []
        def connect(*args, **kwargs):
            attempts.append(None)
            if len(attempts) == 3:
                stream._stop.set()
            raise OSError('OFFLINEKEY KEY123')
        stream._connect = connect
        stream._stop.wait = lambda delay: delays.append(delay) or False
        stream._run()
        self.assertEqual(delays, [2, 4])
        self.assertNotIn('OFFLINEKEY', json.dumps(stream.diagnostics()))
        self.assertNotIn('KEY123', json.dumps(stream.diagnostics()))

    def test_native_events_expiry_malformed_and_no_secret_report(self):
        stream, shadow = self.observer()
        event = {'e': 'ACCOUNT_UPDATE', 'E': 1000, 'T': 999,
                 'a': {'B': [{'a': 'USDT', 'wb': '100', 'cw': '100'}], 'P': []}}
        stream._receive(types.SimpleNamespace(recv=lambda **kw: json.dumps(event)))
        stream._drain()
        self.assertEqual(shadow.onEvent.call_args.args, (event,))
        self.assertIsInstance(shadow.onEvent.call_args.kwargs['received_ms'], int)
        with self.assertRaises(RuntimeError):
            stream._receive(types.SimpleNamespace(recv=lambda **kw: '{"e":"listenKeyExpired"}'))
        stream._receive(types.SimpleNamespace(recv=lambda **kw: '[]'))
        self.assertEqual(stream.diagnostics()['reason'], 'malformed_event')
        self.assertNotIn('OFFLINEKEY', json.dumps(stream.diagnostics()))

    def test_budget_denial_has_no_network_and_requests_run_on_worker(self):
        session = Mock()
        session.request.return_value = types.SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda: {'listenKey': 'KEY123'})
        stream, _ = self.observer(session=session)
        result = []
        thread = threading.Thread(target=lambda: result.append(stream._requestKey()))
        thread.start()
        try:
            self.assertTrue(self.wait_for(lambda: stream._budgetPending))
            stream.grantBudget(lambda: False)
            session.request.assert_not_called()
            stream.grantBudget(lambda: True)
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result, ['KEY123'])
            call = session.request.call_args
            self.assertEqual(call.args, ('POST', stream.REST_URL))
            self.assertEqual(call.kwargs['timeout'], (3, 5))
            self.assertIs(call.kwargs['allow_redirects'], False)
        finally:
            stream.stop()
            thread.join(2)

    @staticmethod
    def wait_for(predicate):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if predicate():
                return True
            threading.Event().wait(0.001)
        return False

    def test_rate_limit_retry_after_is_not_logged(self):
        stream, _ = self.observer(session=Mock(), clock=lambda: 10)
        stream._session.request.return_value = types.SimpleNamespace(
            status_code=429, headers={'Retry-After': '200'})
        stream._budget = Mock()
        stream._budget.wait.return_value = True
        with self.assertRaisesRegex(RuntimeError, 'rate_limited'):
            stream._requestKey()
        self.assertEqual(stream._deferUntil, 210)
        self.assertTrue(stream.budgetDeferred())

    def test_manager_budget_gate_and_shared_cooldown(self):
        manager, _ = manager_fixture(manager_class())
        stream, _ = self.observer(clock=lambda: 10)
        stream._budgetPending = True
        streams = getattr(manager, PREFIX + '__accountShadowStreams')
        streams['offline'] = stream
        getattr(manager, PREFIX + '__processAccountShadowStreams')()
        limiter = getattr(manager, PREFIX + '__checkAPIRateLimit')
        limiter.assert_called_once_with(limitType='REQUEST_WEIGHT', weight=1,
                                        extraOnly=True, apply=True, printUpdated=False)
        self.assertTrue(stream._budget.is_set())
        stream._deferUntil = 20
        limiter.reset_mock()
        getattr(manager, PREFIX + '__processAccountShadowStreams')()
        limiter.assert_not_called()

    def test_key_requests_reject_redirects_without_following(self):
        for methodKey in (None, 'OLDKEY'):
            for status in (301, 302, 307, 308):
                with self.subTest(methodKey=methodKey, status=status):
                    stream, _ = self.observer(session=Mock())
                    stream._budget = Mock()
                    stream._budget.wait.return_value = True
                    stream._session.request.return_value = types.SimpleNamespace(
                        status_code=status, headers={'Location': 'https://untrusted.invalid/SECRET'})
                    with self.assertRaisesRegex(RuntimeError, '^key_redirect_rejected$'):
                        stream._requestKey(methodKey)
                    stream._session.request.assert_called_once()
                    call = stream._session.request.call_args
                    self.assertIs(call.kwargs['allow_redirects'], False)
                    self.assertEqual(call.args[0], 'POST' if methodKey is None else 'PUT')
                    self.assertNotIn('SECRET', json.dumps(stream.diagnostics()))

    def test_keepalive_accepts_unchanged_or_omitted_key(self):
        for data in ({}, {'listenKey': 'OLDKEY'}):
            with self.subTest(data=data):
                stream, _ = self.observer(session=Mock())
                stream._budget = Mock()
                stream._budget.wait.return_value = True
                stream._session.request.return_value = types.SimpleNamespace(
                    status_code=200, raise_for_status=lambda: None, json=lambda: data)
                self.assertEqual(stream._requestKey('OLDKEY'), 'OLDKEY')
                call = stream._session.request.call_args
                self.assertEqual(call.args[0], 'PUT')
                self.assertIs(call.kwargs['allow_redirects'], False)

    def test_keepalive_changed_key_forces_socket_reconnect(self):
        now = [0]
        stream, _ = self.observer(session=Mock(), clock=lambda: now[0])
        stream._budget = Mock()
        stream._budget.wait.return_value = True
        replies = [{'listenKey': 'OLDKEY'}, {'listenKey': 'NEWKEY'}, {'listenKey': 'NEWKEY'}]
        stream._session.request.side_effect = [types.SimpleNamespace(
            status_code=200, raise_for_status=lambda: None, json=lambda data=data: data)
            for data in replies]
        urls = []
        socket = Mock()
        def receive(**kwargs):
            now[0] += stream.KEEPALIVE_SECONDS
            raise TimeoutError()
        socket.recv.side_effect = receive
        class Connection:
            def __enter__(self):
                if len(urls) == 2:
                    stream._stop.set()
                return socket
            def __exit__(self, *args):
                return False
        def connect(url, **kwargs):
            urls.append(url)
            return Connection()
        stream._connect = connect
        stream._stop.wait = lambda delay: False
        stream._run()
        self.assertEqual(urls, [stream.WS_URL + 'OLDKEY', stream.WS_URL + 'NEWKEY'])
        self.assertEqual([call.args[0] for call in stream._session.request.call_args_list],
                         ['POST', 'PUT', 'POST'])
        self.assertFalse(stream._logger.isEnabledFor(50))
        self.assertNotIn('KEY', json.dumps(stream.diagnostics()))

    def test_keepalive_and_rotation_use_private_socket_only(self):
        now = [0]
        stream, _ = self.observer(clock=lambda: now[0], session=Mock())
        keys = []
        stream._requestKey = lambda key=None: keys.append(key) or 'KEY123'
        calls = []
        socket = Mock()
        def receive(**kwargs):
            now[0] += stream.KEEPALIVE_SECONDS
            raise TimeoutError()
        socket.recv.side_effect = receive
        class Connection:
            def __enter__(self):
                return socket
            def __exit__(self, *args):
                stream._stop.set()
        def connect(url, **kwargs):
            calls.append((url, kwargs))
            return Connection()
        stream._connect = connect
        stream._run()
        self.assertEqual(calls[0][0], 'wss://fstream.binance.com/private/ws/KEY123')
        self.assertEqual(calls[0][1]['max_queue'], 128)
        self.assertGreater(len(keys), 1)
        self.assertIsNone(keys[0])
        self.assertTrue(all(key == 'KEY123' for key in keys[1:]))
        self.assertGreaterEqual(now[0], stream.ROTATE_SECONDS)
        self.assertLess(stream.ROTATE_SECONDS, 24 * 3600)
        stream._session.request.assert_not_called()
        self.assertIsNone(stream._apiKey)

    def test_stop_unblocks_pending_key_without_request(self):
        stream, _ = self.observer(session=Mock())
        result = []
        thread = threading.Thread(target=lambda: result.append(stream._requestKey()))
        thread.start()
        try:
            self.assertTrue(self.wait_for(lambda: stream._budgetPending))
            stream.stop()
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result, [None])
            stream._session.request.assert_not_called()
        finally:
            stream.stop()
            thread.join(2)

    def test_read_hook_preserves_authoritative_ipc_and_failure(self):
        manager, client = manager_fixture(manager_class())
        stream = Mock()
        stream.submitSnapshot.side_effect = ValueError('OFFLINEKEY')
        getattr(manager, PREFIX + '__accountShadowStreams')['offline'] = stream
        getattr(manager, PREFIX + '__readActivatedAccountsData')()
        client.futures_account.assert_called_once_with()
        sent = manager.ipcA.sendFAR.call_args.kwargs['functionParams']
        self.assertIs(sent['accountData'], client.futures_account.return_value)
        stream._gap.assert_called_once_with('snapshot_rejected')
        self.assertLessEqual(stream.submitSnapshot.call_args.args[1], stream.submitSnapshot.call_args.args[2])

    def test_existing_read_path_offline_timing_and_behavior(self):
        classes = {'baseline': manager_class('014689e'), 'disabled': manager_class()}
        results = {}
        # Deny all real network for every mode, including timing measurements.
        with patch('requests.sessions.Session.request', side_effect=AssertionError('network forbidden')):
            for size in (0, 1000):
                snapshot = deepcopy(SNAPSHOT)
                snapshot['positions'] = [dict(symbol='OFFLINE%04dUSDT' % index,
                    positionAmt='0', entryPrice='0', leverage='10', isolated=False,
                    isolatedWallet='0', positionSide='BOTH', unrealizedProfit='0',
                    positionInitialMargin='0', openOrderInitialMargin='0')
                    for index in range(size)]
                fixtures = {name: manager_fixture(classes['baseline' if name == 'baseline' else 'disabled'])
                            for name in ('baseline', 'disabled', 'passive')}
                passive, _ = self.observer()
                getattr(fixtures['passive'][0], PREFIX + '__accountShadowStreams')['offline'] = passive
                counters = {}
                # Lightweight fake endpoint/IPC avoids Mock call-recording and
                # allocation noise; production read methods are unchanged.
                for name, (manager, client) in fixtures.items():
                    counters[name] = {'reads': 0, 'ipc': 0, 'same': True}
                    counter = counters[name]
                    def read(counter=counter):
                        counter['reads'] += 1
                        return snapshot
                    def send(counter=counter, **kwargs):
                        counter['ipc'] += 1
                        counter['same'] &= kwargs['functionParams']['accountData'] is snapshot
                    client.futures_account = read
                    manager.ipcA.sendFAR = send
                    setattr(manager, PREFIX + '__checkAPIRateLimit', lambda **kwargs: True)
                samples = {name: [] for name in fixtures}
                repeatsByMode = {'baseline': 10000, 'disabled': 10000,
                                 'passive': 2000 if size == 0 else 200}
                for sweep in range(20):
                    order = tuple(fixtures) if sweep % 2 == 0 else tuple(reversed(fixtures))
                    for name in order:
                        manager, client = fixtures[name]
                        read = getattr(manager, PREFIX + '__readActivatedAccountsData')
                        repeats = repeatsByMode[name]
                        started = time.perf_counter_ns()
                        for _ in range(repeats):
                            read()
                        samples[name].append((time.perf_counter_ns() - started) / repeats)
                for name, counter in counters.items():
                    self.assertEqual(counter['reads'], 20 * repeatsByMode[name])
                    self.assertEqual(counter['ipc'], 20 * repeatsByMode[name])
                    self.assertTrue(counter['same'])
                self.assertLessEqual(len(passive._queue), 1)
                results[str(size)] = {name: round(statistics.median(times))
                                      for name, times in samples.items()}
                results[str(size)]['disabled_ratio'] = round(statistics.median(
                    b / a for a, b in zip(samples['baseline'], samples['disabled'])), 3)
        print('ACCOUNT_STREAM_READ_NS ' + json.dumps(results, sort_keys=True))


if __name__ == '__main__':
    unittest.main()
