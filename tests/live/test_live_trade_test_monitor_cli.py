"""Offline official CLI and independent monitor boundary checks; execute only through tests/run_tests.py.

No process, account DB, AAF, exchange, credentials, sockets or files are opened.
All protocol data and console responses are synthetic.
"""
import asyncio
from contextlib import ExitStack, redirect_stdout
import importlib
import io
from pathlib import Path
import queue
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest import mock


PROJECT = Path(__file__).resolve().parents[2]
with mock.patch.object(sys, 'path', [str(PROJECT), *sys.path]):
    launcher = importlib.import_module('scripts.live.live_trade_test_monitor.__main__')
    evidence = importlib.import_module('scripts.live.live_trade_test_monitor.evidence')
    control = importlib.import_module('scripts.live.live_trade_test_monitor.control')
    exchange_module = importlib.import_module('scripts.live.live_trade_test_monitor.exchange')
    watch_module = importlib.import_module('scripts.live.live_trade_test_monitor.watch')
    transport = importlib.import_module('scripts.live.live_trade_test_monitor.transport')

from live.core.cli.commands import LiveCommands


class LiveTradeTestMonitorOfficialCLITests(unittest.TestCase):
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

class LiveTradeTestMonitorIndependentBoundaryTests(unittest.TestCase):
    def testDefaultAndExplicitCheckAreLocalOnly(self):
        resource = SimpleNamespace(RLIMIT_CORE=1, setrlimit=mock.Mock())
        for arguments in ([], ['--check']):
            with self.subTest(arguments=arguments), ExitStack() as stack:
                output = io.StringIO()
                stack.enter_context(mock.patch.object(sys, 'argv', ['monitor', *arguments]))
                stack.enter_context(mock.patch.object(sys, 'platform', 'linux'))
                stack.enter_context(mock.patch.object(sys, 'path', list(sys.path)))
                stack.enter_context(mock.patch.dict(sys.modules, {'resource': resource}))
                local = stack.enter_context(mock.patch.object(launcher, '_local', return_value=(123, {})))
                run = stack.enter_context(mock.patch.object(launcher, '_run'))
                client = stack.enter_context(mock.patch.object(control, 'Client'))
                exchange = stack.enter_context(mock.patch.object(exchange_module, 'Exchange'))
                stack.enter_context(redirect_stdout(output))
                self.assertEqual(launcher.main(), 0)
                local.assert_called_once_with(PROJECT)
                run.assert_not_called()
                client.assert_not_called()
                exchange.assert_not_called()
                self.assertIn('Read-only local check passed', output.getvalue())

    def testExplicitRunDispatchesIndependentMonitor(self):
        resource = SimpleNamespace(RLIMIT_CORE=1, setrlimit=mock.Mock())
        with mock.patch.object(sys, 'argv', ['monitor', '--run']), \
                mock.patch.object(sys, 'platform', 'linux'), \
                mock.patch.object(sys, 'path', list(sys.path)), \
                mock.patch.dict(sys.modules, {'resource': resource}), \
                mock.patch.object(launcher, '_run', return_value=0) as run:
            self.assertEqual(launcher.main(), 0)
        run.assert_called_once_with(PROJECT)

    def testRemovedWorkerProtocolHasNoEntryPoint(self):
        for name in ('_worker', '_line', '_alive'):
            self.assertFalse(hasattr(launcher, name), name)
        with mock.patch.object(sys, 'argv', ['monitor', '--cli-worker']), \
                mock.patch('sys.stderr', new=io.StringIO()), \
                self.assertRaises(SystemExit) as stopped:
            launcher.main()
        self.assertEqual(stopped.exception.code, 2)

    def testLocalCheckReportsAccountWithoutChangingManualState(self):
        for account in (None, {'tradeStatus': False}, {'tradeStatus': True}):
            state = {'account': account, 'settings': {}}
            with self.subTest(account=account), \
                    mock.patch.object(launcher, '_uid', return_value=123), \
                    mock.patch.object(control, 'plan', return_value=[]) as plan, \
                    mock.patch.object(evidence, 'snapshot', return_value=state), \
                    mock.patch.object(control, 'Client') as client:
                self.assertEqual(launcher._local(PROJECT), (123, state))
                plan.assert_called_once_with(PROJECT)
                client.assert_not_called()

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

    def identity_database(self, stack, rows):
        connection = mock.Mock()
        connection.execute.return_value.fetchall.return_value = rows
        stack.enter_context(mock.patch.object(Path, 'is_file', return_value=True))
        opened = stack.enter_context(mock.patch.object(transport.sqlite3, 'connect', return_value=connection))
        return connection, opened

    def testUIDReadsExistingActualTargetThroughReadOnlyDatabase(self):
        rows = [('MyAccount', 'ACTUAL', 123, 'apt_MyAccount'),
                ('OtherActual', 'ACTUAL', 456, 'apt_OtherActual'),
                ('Virtual', 'VIRTUAL', None, 'apt_Virtual')]
        with ExitStack() as stack:
            connection, opened = self.identity_database(stack, rows)
            self.assertEqual(launcher._uid(PROJECT), 123)
            opened.assert_called_once_with(
                (PROJECT / 'sys/data/live/core/tm/atmTheta_accounts.db').resolve().as_uri() + '?mode=ro',
                uri=True, timeout=5)
            self.assertEqual(connection.execute.call_args_list, [
                mock.call('PRAGMA query_only=ON'), mock.call('PRAGMA trusted_schema=OFF'),
                mock.call('BEGIN'),
                mock.call('SELECT localID,accountType,buid,positionsTableName FROM accountDescriptions')])
            connection.close.assert_called_once()

    def testUIDRejectsMissingOrInconsistentDatabaseIdentities(self):
        target = ('MyAccount', 'ACTUAL', 123, 'apt_MyAccount')
        cases = [[], [('Other', 'ACTUAL', 123, 'apt_Other')],
                 [('myaccount', 'ACTUAL', 123, 'apt_myaccount')],
                 [('MyAccount', 'VIRTUAL', None, 'apt_MyAccount')],
                 [('MyAccount', 'ACTUAL', 123, 'apt_Other')],
                 [target, ('Other', 'ACTUAL', 123, 'apt_Other')],
                 [target, ('MYACCOUNT', 'ACTUAL', 456, 'apt_MYACCOUNT')],
                 [target, ('Virtual', 'VIRTUAL', 456, 'apt_Virtual')],
                 [target, ('Other', 'UNKNOWN', None, 'apt_Other')],
                 [target, ('', 'VIRTUAL', None, 'apt_')]]
        cases.extend([('MyAccount', 'ACTUAL', uid, 'apt_MyAccount')]
                     for uid in (None, True, 0, -1, 2**63, '123', 123.0))
        for rows in cases:
            with self.subTest(rows=rows), ExitStack() as stack:
                self.identity_database(stack, rows)
                with self.assertRaises((launcher.LaunchError, transport.TransportError)):
                    launcher._uid(PROJECT)

    def testUIDDatabaseFailuresAreFixedAndCredentialFree(self):
        with mock.patch.object(Path, 'is_file', return_value=False), \
                mock.patch.object(transport.sqlite3, 'connect') as opened, \
                self.assertRaises(transport.TransportError):
            launcher._uid(PROJECT)
        opened.assert_not_called()
        with ExitStack() as stack:
            connection, _ = self.identity_database(stack, [])
            connection.execute.side_effect = RuntimeError('PRIVATE_VALUE')
            with self.assertRaises(transport.TransportError) as failed:
                launcher._uid(PROJECT)
            self.assertNotIn('PRIVATE_VALUE', str(failed.exception))
            connection.close.assert_called_once()

    def testBoundIdentityRejectsTargetChangesBeforeDispatch(self):
        client = transport.Client.__new__(transport.Client)
        client.root, client.uid = PROJECT, 123
        client.validate = mock.Mock()
        client.gui = mock.Mock()
        for rows in ([('MyAccount', 'ACTUAL', 124, 'apt_MyAccount')],
                     [('Other', 'ACTUAL', 123, 'apt_Other')], []):
            with self.subTest(rows=rows), ExitStack() as stack:
                self.identity_database(stack, rows)
                with self.assertRaises(transport.TransportError):
                    client.call('setAccountTradeStatus', localID='MyAccount',
                                password='synthetic-password', newStatus=False)
                client.gui.sendFAR.assert_not_called()

    def testExchangePreflightRejectsDifferentUIDWithoutFurtherRequests(self):
        exchange = exchange_module.Exchange.__new__(exchange_module.Exchange)
        exchange._uid = 123
        exchange._client = mock.Mock()
        exchange._clock = mock.Mock()
        exchange._call = mock.Mock(return_value={'uid': 124})
        with self.assertRaises(exchange_module.ExchangeError):
            exchange.preflight()
        self.assertFalse(exchange._ready)
        self.assertTrue(exchange._failed)
        exchange._call.assert_called_once_with(exchange._client.get_account, recvWindow=5000)

    def testPasswordRejectsNonterminalAndNeverFallsBackToEcho(self):
        import getpass
        for stdin_tty, stderr_tty in ((False, True), (True, False), (False, False)):
            with self.subTest(stdin=stdin_tty, stderr=stderr_tty), \
                    mock.patch.object(sys.stdin, 'isatty', return_value=stdin_tty), \
                    mock.patch.object(sys.stderr, 'isatty', return_value=stderr_tty), \
                    mock.patch.object(getpass, 'getpass') as prompt, \
                    self.assertRaises(launcher.LaunchError):
                launcher._password()
            prompt.assert_not_called()
        with mock.patch.object(sys.stdin, 'isatty', return_value=True), \
                mock.patch.object(sys.stderr, 'isatty', return_value=True), \
                mock.patch.object(getpass, 'getpass', side_effect=getpass.GetPassWarning('PRIVATE_VALUE')), \
                self.assertRaises(getpass.GetPassWarning):
            launcher._password()

    def testIndependentRunRejectsUIDMismatchWithoutTradeMutation(self):
        transport = importlib.import_module('scripts.live.live_trade_test_monitor.transport')
        for changed_uid in (False, True):
            client = SimpleNamespace(verify_account=mock.Mock(), call=mock.Mock(), close=mock.Mock())
            if not changed_uid:
                client.verify_account.side_effect = RuntimeError('PRIVATE_VALUE')
            exchange = SimpleNamespace(preflight=mock.Mock(), close=mock.Mock())
            output = io.StringIO()
            with self.subTest(changed_uid=changed_uid), ExitStack() as stack:
                stack.enter_context(mock.patch.dict(sys.modules, {'fcntl': SimpleNamespace(
                    flock=mock.Mock(), LOCK_EX=1, LOCK_NB=4)}))
                stack.enter_context(mock.patch('signal.signal'))
                stack.enter_context(mock.patch('signal.SIGHUP', 1, create=True))
                stack.enter_context(mock.patch.object(launcher.os, 'O_DIRECTORY', 0x10000, create=True))
                stack.enter_context(mock.patch.object(launcher.os, 'open', return_value=88))
                stack.enter_context(mock.patch.object(launcher.os, 'close'))
                stack.enter_context(mock.patch.object(launcher.os, 'write'))
                stack.enter_context(mock.patch.object(launcher, '_log', return_value=89))
                stack.enter_context(mock.patch.object(launcher, '_password', return_value='synthetic-password'))
                stack.enter_context(mock.patch.object(launcher, '_local', side_effect=[(123, {}), (124, {})]))
                stack.enter_context(mock.patch.object(transport, 'Client', return_value=client))
                stack.enter_context(mock.patch.object(exchange_module, 'Exchange', return_value=exchange))
                constructor = stack.enter_context(mock.patch.object(control, 'Control'))
                watched = stack.enter_context(mock.patch.object(watch_module, 'Watch'))
                stack.enter_context(mock.patch('sys.stderr', output))
                self.assertEqual(launcher._run(PROJECT), 1)
            constructor.assert_not_called()
            watched.assert_not_called()
            self.assertTrue(all(call.args[0] == 'verifyPassword' for call in client.call.call_args_list))
            client.close.assert_called_once()
            self.assertEqual(output.getvalue().strip(), 'FAILED_INSPECT_CORE')
            self.assertNotIn('PRIVATE_VALUE', output.getvalue())
            self.assertNotIn('synthetic-password', output.getvalue())
