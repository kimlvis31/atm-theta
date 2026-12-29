"""Offline CLI/worker boundary checks; execute only through tests/run_tests.py.

No process, account DB, AAF, exchange, credentials, sockets or files are opened.
All protocol data and console responses are synthetic.
"""
import asyncio
from contextlib import ExitStack, redirect_stdout
import importlib
import io
import json
from pathlib import Path
import queue
import stat
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest import mock


PROJECT = Path(__file__).resolve().parents[2]
with mock.patch.object(sys, 'path', [str(PROJECT), *sys.path]):
    launcher = importlib.import_module('scripts.live.two_symbol_monitor.__main__')
    evidence = importlib.import_module('scripts.live.two_symbol_monitor.evidence')
    control = importlib.import_module('scripts.live.two_symbol_monitor.control')
    exchange_module = importlib.import_module('scripts.live.two_symbol_monitor.exchange')
    watch_module = importlib.import_module('scripts.live.two_symbol_monitor.watch')

from live.core.cli import monitor
from live.core.cli.commands import LiveCommands


def _status(status='INACTIVE', **changes):
    row = {'id': 'MyAccount', 'virtual': False, 'tradeStatus': False, 'status': status}
    row.update(changes)
    return {'result': True, 'items': [row]}


class _Pipe:
    def __init__(self):
        self.parts = []
        self.closed = False

    def write(self, value):
        if self.closed:
            raise BrokenPipeError('synthetic-private-value')
        self.parts.append(value)
        return len(value)

    def flush(self):
        if self.closed:
            raise BrokenPipeError('synthetic-private-value')

    def close(self):
        self.closed = True


class TwoSymbolOfficialCLITests(unittest.TestCase):
    def console(self):
        return SimpleNamespace(
            pathProject=PROJECT, clock=lambda: 100,
            input=SimpleNamespace(isatty=lambda: True), output=SimpleNamespace(isatty=lambda: True),
            _commands=queue.Queue(), _closed=threading.Event(), _shutdownRequested=threading.Event(),
            notify=mock.Mock(), show=mock.Mock(), request=mock.Mock(return_value=True))

    def started(self):
        console = self.console()
        launch = monitor.MonitorLaunch(console)
        child = SimpleNamespace(stdin=_Pipe(), stdout=io.StringIO(), poll=mock.Mock(return_value=None))
        with mock.patch.object(monitor.subprocess, 'Popen', return_value=child) as popen, \
                mock.patch.object(monitor.threading, 'Thread'):
            launch.start('synthetic-password')
        return console, launch, child, popen

    def testInteractiveCommandQueuesOnlyPrivateTokenAndDispatchesOnce(self):
        console = self.console()
        role = LiveCommands(console)
        prompts = []
        async def ask(label, **options):
            prompts.append(options)
            return 'synthetic-password'
        with mock.patch.object(role.monitor, 'start') as start:
            self.assertTrue(asyncio.run(role.readCommand('account start-two-symbol', ask)))
            start.assert_not_called()
            kind, token = console._commands.get_nowait()
            self.assertEqual(kind, 'live-launch')
            self.assertNotIn('synthetic-password', repr(token))
            role.dispatchLaunch(token)
            start.assert_called_once_with('synthetic-password')
            with self.assertRaises(ValueError):
                role.dispatchLaunch(token)
        self.assertEqual(prompts, [{'secret': True}])
        console.request.assert_not_called()
        self.assertNotIn('synthetic-password', str(console.notify.call_args_list))

    def testCommandArgumentsNeverBecomePasswordAndNoninteractiveExecuteIsRejected(self):
        console = self.console()
        role = LiveCommands(console)
        async def ask(*args, **kwargs):
            self.fail('Password prompt must not accept command arguments')
        self.assertTrue(asyncio.run(role.readCommand('account start-two-symbol synthetic-private-value', ask)))
        self.assertTrue(console._commands.empty())
        with self.assertRaises(ValueError):
            role.execute('account', ['start-two-symbol'])
        self.assertNotIn('synthetic-private-value', str(console.notify.call_args_list))

    def testHiddenPromptRejectsNonTTYAndDoesNotReserveASecondWorker(self):
        console = self.console()
        launch = monitor.MonitorLaunch(console)
        prompts = []
        submitted = []
        async def ask(label, **options):
            prompts.append(options)
            return 'synthetic-password'
        asyncio.run(launch.prompt(ask, lambda password: submitted.append(password) or True))
        self.assertEqual(prompts, [{'secret': True}])
        self.assertEqual(submitted, ['synthetic-password'])
        asyncio.run(launch.prompt(ask, lambda password: self.fail('Second submission was allowed')))
        self.assertEqual(len(prompts), 1)
        other = monitor.MonitorLaunch(self.console())
        other.console.input = SimpleNamespace(isatty=lambda: False)
        asyncio.run(other.prompt(ask, lambda password: self.fail('Non-TTY submission was allowed')))
        self.assertEqual(len(prompts), 1)

    def testPrivatePipeDoesNotDispatchEngineRequestBeforeREADY(self):
        console, launch, child, popen = self.started()
        console.request.assert_not_called()
        launch.process(100)
        console.request.assert_not_called()
        arguments = popen.call_args.args[0]
        self.assertEqual(arguments[1:], ['-B', '-m', 'scripts.live.two_symbol_monitor', '--cli-worker'])
        self.assertNotIn('synthetic-password', repr(arguments))
        self.assertEqual(popen.call_args.kwargs['cwd'], str(PROJECT))
        self.assertEqual(json.loads(child.stdin.parts[0]), {'password': 'synthetic-password'})
        self.assertNotIn('synthetic-password', str(console.notify.call_args_list))

    def testRegistrationAndExistingActivationUseOfficialRoutesAndOnlyRegistrationUID(self):
        for existing in (False, True):
            with self.subTest(existing=existing):
                console, launch, child, _ = self.started()
                launch._messages.put('READY')
                launch.process(100)
                request = console.request.call_args
                self.assertEqual(request.args[1:3], ('getLiveStatus', {'section': 'account', 'code': 'MyAccount'}))
                before = request.args[3]
                with mock.patch.object(monitor, '_read_uid', return_value=123), \
                        mock.patch.object(monitor, 'readAAF', return_value={'encryption': {}, 'apiKey': 'encrypted', 'secretKey': 'encrypted'}):
                    before(_status() if existing else {'result': True, 'items': []})
                activation = console.request.call_args
                self.assertEqual(activation.args[1], 'activateAccountAAF')
                self.assertEqual(activation.args[2]['localID'], 'MyAccount')
                self.assertEqual('uid' in activation.args[2], not existing)
                if not existing:
                    self.assertEqual(activation.args[2]['uid'], 123)
                self.assertEqual(child.stdin.parts[-1], child.stdin.parts[0])
                activation.args[3]({'result': True, 'failType': None})
                self.assertEqual(console.request.call_args.args[1], 'getLiveStatus')
                console.request.call_args.args[3](_status('ACTIVE'))
                self.assertEqual(child.stdin.parts[-1], 'ACTIVE\n')
                self.assertEqual(launch.phase, 'running')
                self.assertNotIn('synthetic-password', str(console.notify.call_args_list))

    def testWrongAccountTypeIdentityMasterOrAmbiguousStatusCannotActivate(self):
        invalid = (_status(virtual=True), _status(id='Other'), _status(tradeStatus=True),
                   _status('UNKNOWN'), {'result': True, 'items': _status()['items'] * 2},
                   {'result': False, 'items': []})
        for status in invalid:
            with self.subTest(status=status):
                console, launch, child, _ = self.started()
                launch.phase = 'before'
                with mock.patch.object(monitor, 'readAAF') as aaf:
                    launch._before_activation(status)
                aaf.assert_not_called()
                console.request.assert_not_called()
                self.assertTrue(child.stdin.closed)
                self.assertNotIn('ACTIVE\n', child.stdin.parts)

    def testWrongActiveConfirmationDoesNotReleaseWorker(self):
        for result in (_status('INACTIVE'), _status('ACTIVE', tradeStatus=True),
                       _status('ACTIVE', id='Wrong'), _status('ACTIVE', virtual=True)):
            with self.subTest(result=result):
                console, launch, child, _ = self.started()
                launch.phase = 'after'
                launch._after_activation(result)
                self.assertNotIn('ACTIVE\n', child.stdin.parts)
                self.assertTrue(child.stdin.closed)

    def testUncertainActivationAndRawWorkerExceptionsAreSanitized(self):
        console, launch, child, _ = self.started()
        launch.phase = 'activating'
        launch._activated({'result': False, 'failType': 'synthetic-private-value', 'url': 'signed-secret'})
        console.request.assert_not_called()
        self.assertTrue(child.stdin.closed)
        self.assertNotIn('synthetic-private-value', str(console.notify.call_args_list))
        self.assertNotIn('signed-secret', str(console.notify.call_args_list))
        console, launch, child, _ = self.started()
        launch._messages.put('synthetic-private-value signed-secret')
        launch.process(100)
        self.assertTrue(child.stdin.closed)
        self.assertNotIn('synthetic-private-value', str(console.notify.call_args_list))
        self.assertNotIn('signed-secret', str(console.notify.call_args_list))

    def testUIDReadFailureNeverActivatesAndNeverLeaksItsException(self):
        console, launch, child, _ = self.started()
        launch.phase = 'before'
        with mock.patch.object(monitor, '_read_uid', side_effect=ValueError('synthetic-private-value')), \
                mock.patch.object(monitor, 'readAAF') as aaf:
            launch._before_activation(_status())
        aaf.assert_not_called()
        console.request.assert_not_called()
        self.assertTrue(child.stdin.closed)
        self.assertNotIn('synthetic-private-value', str(console.notify.call_args_list))

    def testStopKeepsRiskOutputReaderAndPrintsOFFConfirmation(self):
        console, launch, child, _ = self.started()
        launch.stop()
        self.assertTrue(child.stdin.closed)
        self.assertFalse(child.stdout.closed)
        launch._messages.put('EMERGENCY_MASTER_OFF_CONFIRMED')
        launch._messages.put('UNRESOLVED_RISK_POSITIONS_AND_ORDERS_REQUIRE_REVIEW')
        launch.process(100)
        self.assertIn('EMERGENCY_MASTER_OFF_CONFIRMED', str(console.notify.call_args_list))
        self.assertIn('UNRESOLVED_RISK_POSITIONS_AND_ORDERS_REQUIRE_REVIEW', str(console.notify.call_args_list))


class TwoSymbolWorkerBoundaryTests(unittest.TestCase):
    def worker(self, *, existing, bad_uid=False, acknowledgment='ACTIVE'):
        output = io.StringIO()
        client = SimpleNamespace(validate=mock.Mock(), verify_account=mock.Mock(),
                                 call=mock.Mock(), close=mock.Mock())
        if bad_uid:
            client.verify_account.side_effect = RuntimeError('synthetic-private-value uid mismatch')
        from decimal import Decimal
        exchange = SimpleNamespace(preflight=mock.Mock(), close=mock.Mock(), read=mock.Mock(return_value={
            'equity': Decimal('50'), 'positions': {}, 'orders': []}))
        state = {'account': {'tradeStatus': False} if existing else None, 'settings': {}}
        fcntl = SimpleNamespace(flock=mock.Mock(), LOCK_EX=1, LOCK_NB=4)
        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(sys.modules, {'fcntl': fcntl}))
            stack.enter_context(mock.patch('signal.signal'))
            stack.enter_context(mock.patch('signal.SIGHUP', 1, create=True))
            stack.enter_context(mock.patch.object(launcher.os, 'O_DIRECTORY', 0x10000, create=True))
            stack.enter_context(mock.patch.object(launcher.os, 'fstat', return_value=SimpleNamespace(st_mode=stat.S_IFIFO)))
            stack.enter_context(mock.patch.object(launcher.os, 'open', return_value=88))
            stack.enter_context(mock.patch.object(launcher.os, 'close'))
            stack.enter_context(mock.patch.object(launcher.os, 'write'))
            stack.enter_context(mock.patch.object(launcher, '_log', return_value=89))
            stack.enter_context(mock.patch.object(launcher, '_alive'))
            stack.enter_context(mock.patch.object(launcher, '_local', return_value=(123, state)))
            stack.enter_context(mock.patch.object(launcher, '_line', side_effect=[
                json.dumps({'password': 'synthetic-password'}), acknowledgment]))
            stack.enter_context(mock.patch.object(control, 'Client', return_value=client))
            transport = importlib.import_module('scripts.live.two_symbol_monitor.transport')
            stack.enter_context(mock.patch.object(transport, 'Client', return_value=client))
            stack.enter_context(mock.patch.object(exchange_module, 'Exchange', return_value=exchange))
            watched = stack.enter_context(mock.patch.object(watch_module, 'Watch'))
            stack.enter_context(redirect_stdout(output))
            result = launcher._worker(PROJECT)
        return result, output.getvalue(), client, watched

    def testExistingUIDMismatchBlocksREADYAndNeverStartsControl(self):
        result, output, client, watched = self.worker(existing=True, bad_uid=True)
        self.assertEqual(result, 1)
        self.assertNotIn('READY', output)
        self.assertEqual(output.strip(), 'FAILED_INSPECT_CORE')
        self.assertNotIn('synthetic-private-value', output)
        client.call.assert_not_called()
        watched.assert_not_called()

    def testWrongACTIVEProtocolCannotReachControlOrMutateMaster(self):
        for acknowledgment in ('INACTIVE', 'ACTIVE ', 'ACTIVE\r', 'synthetic-private-value'):
            with self.subTest(acknowledgment=acknowledgment):
                result, output, client, watched = self.worker(existing=False, acknowledgment=acknowledgment)
                self.assertEqual(result, 1)
                self.assertEqual(output.splitlines(), ['READY', 'FAILED_INSPECT_CORE'])
                client.call.assert_not_called()
                watched.assert_not_called()
                self.assertNotIn('synthetic-private-value', output)

    def testCheckIsReadOnlyAndNeverStartsWorker(self):
        resource = SimpleNamespace(RLIMIT_CORE=1, setrlimit=mock.Mock())
        output = io.StringIO()
        with mock.patch.object(sys, 'argv', ['monitor', '--check']), \
                mock.patch.object(sys, 'platform', 'linux'), \
                mock.patch.object(sys, 'path', list(sys.path)), \
                mock.patch.dict(sys.modules, {'resource': resource}), \
                mock.patch.object(launcher, '_local', return_value=(123, {})) as local, \
                mock.patch.object(launcher, '_worker') as worker, \
                redirect_stdout(output):
            self.assertEqual(launcher.main(), 0)
        local.assert_called_once_with(PROJECT)
        worker.assert_not_called()
        self.assertIn('activation is unverified', output.getvalue())

    def testLocalCheckAllowsAbsentAndOffAccountAndRejectsMasterOn(self):
        for account, accepted in ((None, True), ({'tradeStatus': False}, True),
                                   ({'tradeStatus': True}, False)):
            with self.subTest(account=account), \
                    mock.patch.object(launcher, '_uid', return_value=123), \
                    mock.patch.object(control, 'plan', return_value=[]) as plan, \
                    mock.patch.object(evidence, 'snapshot', return_value={'account': account, 'settings': {}}):
                if accepted:
                    self.assertEqual(launcher._local(PROJECT)[0], 123)
                    plan.assert_called_once_with(PROJECT)
                else:
                    with self.assertRaises(launcher.LaunchError):
                        launcher._local(PROJECT)

    def testLocalCheckRejectsForeignBindingsBeforeAnyControl(self):
        for foreign in ({'tradeStatus': 1},
                        {'tradeStatus': 0, 'currencyAnalysisCode': 'foreign'},
                        {'tradeStatus': 0, 'tradeConfigurationCode': 'foreign'}):
            with self.subTest(foreign=foreign), \
                    mock.patch.object(launcher, '_uid', return_value=123), \
                    mock.patch.object(control, 'plan', return_value=[]), \
                    mock.patch.object(evidence, 'snapshot', return_value={
                        'account': None, 'settings': {'非目标USDT': foreign}}):
                with self.assertRaises(launcher.LaunchError):
                    launcher._local(PROJECT)

    def testUIDUsesOnlyProtectedExactIntegerFile(self):
        for raw, mode, accepted in ((b'123', 0o600, True), (b'123\n', 0o600, False),
                                    (b'0', 0o600, False), (b'123', 0o644, False)):
            with self.subTest(raw=raw, mode=mode), ExitStack() as stack:
                stack.enter_context(mock.patch.object(Path, 'is_symlink', return_value=False))
                stack.enter_context(mock.patch.object(launcher.os, 'O_NOFOLLOW', 0x20000, create=True))
                stack.enter_context(mock.patch.object(launcher.os, 'getuid', return_value=77, create=True))
                opened = stack.enter_context(mock.patch.object(launcher.os, 'open', return_value=90))
                stack.enter_context(mock.patch.object(launcher.os, 'fstat', return_value=SimpleNamespace(
                    st_mode=stat.S_IFREG | mode, st_uid=77, st_nlink=1)))
                stack.enter_context(mock.patch.object(launcher.os, 'read', return_value=raw))
                closed = stack.enter_context(mock.patch.object(launcher.os, 'close'))
                if accepted:
                    self.assertEqual(launcher._uid(PROJECT), 123)
                else:
                    with self.assertRaises(launcher.LaunchError):
                        launcher._uid(PROJECT)
                self.assertEqual(opened.call_args.args[0], PROJECT / 'sys/data/live/core/tm/.two_symbol_uid')
                closed.assert_called_once_with(90)

    def testPrivateLineRejectsEOFTimeoutAndOversizedInput(self):
        for ready, data in (([], b''), ([0], b''), ([0], b'x')):
            with self.subTest(ready=ready, data=data), \
                    mock.patch('select.select', return_value=(ready, [], [])), \
                    mock.patch.object(launcher.os, 'read', return_value=data), \
                    mock.patch.object(launcher.time, 'monotonic', return_value=100):
                with self.assertRaises(launcher.LaunchError):
                    launcher._line()

    def testCLIClosureAndUnexpectedExtraDataRequestStop(self):
        with mock.patch('select.select', return_value=([0], [], [])):
            with self.assertRaises(launcher.LaunchError):
                launcher._alive()
        with mock.patch('select.select', return_value=([], [], [])):
            launcher._alive()

    def testGlobalFlatPrecheckRejectsAnyExternalExposureOrInsufficientEquity(self):
        from decimal import Decimal
        for state in ({'positions': {'外部USDT': Decimal('1')}, 'orders': [], 'equity': Decimal('100')},
                      {'positions': {}, 'orders': [{'symbol': '外部USDT', 'owned': False}], 'equity': Decimal('100')},
                      {'positions': {}, 'orders': [], 'equity': Decimal('39.99')}):
            exchange = SimpleNamespace(read=mock.Mock(return_value=state))
            with self.subTest(state=state), self.assertRaises(launcher.LaunchError):
                launcher._flat(exchange)
            exchange.read.assert_called_once_with(orders=True)
