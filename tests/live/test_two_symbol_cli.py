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

from live.core.cli.commands import LiveCommands


class TwoSymbolOfficialCLITests(unittest.TestCase):
    def console(self):
        return SimpleNamespace(
            pathProject=PROJECT, clock=lambda: 100,
            _commands=queue.Queue(), _closed=threading.Event(), _shutdownRequested=threading.Event(),
            notify=mock.Mock(), show=mock.Mock(), request=mock.Mock(return_value=True))

    def testRemovedCommandsAreAbsentFromHelpAndAccountCompletion(self):
        role = LiveCommands(self.console())
        self.assertNotIn('start-two-symbol', role.help)
        self.assertNotIn('stop-two-symbol', role.help)
        account = role.completions['account']
        self.assertNotIn('start-two-symbol', account)
        self.assertNotIn('stop-two-symbol', account)
        self.assertIn('generate-aaf', role.help)
        self.assertIn('activate-aaf', role.help)
        self.assertIn('generate-aaf', account)
        self.assertIn('activate-aaf', account)
        from common.cli.console import CoreConsole
        console = CoreConsole.__new__(CoreConsole)
        console.role = role
        console.notify = mock.Mock()
        console._execute('help')
        help_text = console.notify.call_args.args[0]
        self.assertIn('account generate-aaf ID', help_text)
        self.assertIn('account activate-aaf ID [--register]', help_text)
        self.assertNotIn('start-two-symbol', help_text)
        self.assertNotIn('stop-two-symbol', help_text)

    def testRemovedCommandsPassThroughInputAndAreRejectedByExecute(self):
        console = self.console()
        role = LiveCommands(console)
        async def ask(*args, **kwargs):
            self.fail('Removed command must not prompt')
        for command in ('account start-two-symbol', 'account stop-two-symbol'):
            self.assertFalse(asyncio.run(role.readCommand(command, ask)))
            with self.assertRaises(ValueError):
                role.execute('account', command.split()[1:])
        self.assertTrue(console._commands.empty())
        console.request.assert_not_called()

    def testOrdinaryAAFGenerationAndActivationRemainInteractive(self):
        console = self.console()
        role = LiveCommands(console)
        async def ask(label, **options):
            return 'yes'
        with mock.patch('live.core.cli.commands.generatePrompt', new=mock.AsyncMock()) as generate:
            self.assertTrue(asyncio.run(role.readCommand('account generate-aaf MyAccount', ask)))
            generate.assert_awaited_once_with(PROJECT, 'MyAccount', ask, console.notify)
        with mock.patch('live.core.cli.commands.readAAF', return_value={'encryption': {}, 'apiKey': 'encrypted', 'secretKey': 'encrypted'}):
            async def activation_ask(label, **options):
                if label.startswith('Activation password'):
                    return 'synthetic-password'
                return 'yes'
            self.assertTrue(asyncio.run(role.readCommand('account activate-aaf MyAccount', activation_ask)))
        kind, token = console._commands.get_nowait()
        self.assertEqual(kind, 'live-launch')
        self.assertNotIn('synthetic-password', repr(token))
        self.assertNotIn('synthetic-password', str(console.notify.call_args_list))
        role.dispatchLaunch(token)
        request = console.request.call_args
        self.assertEqual(request.args[1], 'activateAccountAAF')
        self.assertEqual(request.args[2]['localID'], 'MyAccount')
        self.assertEqual(request.args[2]['password'], 'synthetic-password')
        self.assertTrue(request.kwargs['sensitive'])

    def testExitStillReachesConsoleShutdownPath(self):
        from common.cli.console import CoreConsole
        console = CoreConsole.__new__(CoreConsole)
        role = LiveCommands(self.console())
        async def ask(*args, **kwargs):
            self.fail('Exit commands must not be consumed as live input')
        console._shutdownRequested = threading.Event()
        console.role = role
        console.notify = mock.Mock()
        for command in ('exit', 'quit'):
            self.assertFalse(asyncio.run(role.readCommand(command, ask)))
            console._execute(command)
            self.assertTrue(console._shutdownRequested.is_set())
            console._shutdownRequested.clear()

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
