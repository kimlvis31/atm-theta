import asyncio
import base64
import io
import queue
import stat
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from cryptography.fernet import Fernet
from live.core.cli import aaf
from live.core.trading.accounts import accounts as accounts_module
from live.core.trading.accounts.account import Account


class OfflineAAFTests(unittest.TestCase):
    def setUp(self):
        for name in ('socket.socket.connect', 'socket.socket.connect_ex', 'socket.create_connection'):
            blocked = mock.patch(name, side_effect = AssertionError('Network forbidden in AAF regression'))
            blocked.start()
            self.addCleanup(blocked.stop)


class LiveAAFTests(OfflineAAFTests):
    def payload(self):
        cipher = Fernet(Fernet.generate_key())
        return {'encryption': {'scrypt_n': 2**17, 'scrypt_r': 8, 'scrypt_p': 1,
                               'salt_b64': base64.b64encode(b'0123456789abcdef').decode()},
                'apiKey': cipher.encrypt(b'synthetic-api').decode(),
                'secretKey': cipher.encrypt(b'synthetic-secret').decode()}

    def record(self, timestamp = 1, localID = 'account'):
        payload = self.payload()
        payload['encryption']['salt_b64'] = base64.b64encode(b'0123456789abcdef').decode()
        return dict(payload['encryption'], localID = localID, generationTime_ns = timestamp,
                    api_key_encrypted = payload['apiKey'], secret_key_encrypted = payload['secretKey'])

    def read(self, records):
        entries = mock.MagicMock()
        entries.__enter__.return_value = iter(SimpleNamespace(name = name) for name in records)
        with mock.patch.object(aaf, '_checkedStat'), mock.patch.object(aaf.os, 'scandir', return_value = entries), \
                mock.patch.object(aaf, '_readLocalFile', side_effect = lambda path: records[path.name]):
            return aaf.readAAF('synthetic-project', 'account')

    def testLatestExactIDAndIPCShape(self):
        old, latest = self.record(1), self.record(2)
        result = self.read({'old.aaf': old, 'latest.AAF': latest, 'other.aaf': self.record(3, 'ACCOUNT')})
        self.assertEqual(set(result), {'encryption', 'apiKey', 'secretKey'})
        self.assertEqual(result['apiKey'], latest['api_key_encrypted'])

    def testAmbiguousTimestampAndMissingAccount(self):
        for records in ({'one.aaf': self.record(), 'two.aaf': self.record()},
                        {'other.aaf': self.record(localID = 'different')}):
            with self.assertRaises(ValueError):
                self.read(records)

    def testRejectsUnsafeKDFBeforeDeriving(self):
        for key, value in (('scrypt_n', 2**30), ('scrypt_r', True), ('scrypt_p', 0), ('salt_b64', 'invalid')):
            data = self.record()
            data[key] = value
            with mock.patch.object(aaf, 'Scrypt') as kdf, self.assertRaises(ValueError):
                self.read({'one.aaf': data})
            kdf.assert_not_called()

    def testSyntheticGUIEncryptionAndWrongPassword(self):
        salt = b'0123456789abcdef'
        key = aaf.Scrypt(salt = salt, length = 32, n = 2**17, r = 8, p = 1).derive(b'synthetic-password')
        cipher = Fernet(base64.urlsafe_b64encode(key))
        data = self.payload()
        data['encryption']['salt_b64'] = base64.b64encode(salt).decode()
        data['apiKey'] = cipher.encrypt(b'synthetic-api').decode()
        data['secretKey'] = cipher.encrypt(b'synthetic-secret').decode()
        self.assertEqual(aaf.decryptAAF(data, 'synthetic-password'), ('synthetic-api', 'synthetic-secret'))
        with self.assertRaisesRegex(ValueError, '^Unable to decrypt activation file$'):
            aaf.decryptAAF(data, 'wrong-password')

    def testBoundedReadAndDuplicateJSONKeys(self):
        info = SimpleNamespace(st_size = 2, st_dev = 1, st_ino = 2)
        stream = mock.MagicMock()
        stream.__enter__.return_value = stream
        for raw in (b'x' * (aaf._MAX_BYTES + 1), b'{"localID":"one","localID":"two"}'):
            stream.read.return_value = raw
            with mock.patch.object(aaf, '_checkedStat', return_value = info), \
                    mock.patch.object(aaf.os, 'fstat', return_value = info), \
                    mock.patch('builtins.open', return_value = stream), self.assertRaises(ValueError):
                aaf._readLocalFile('synthetic.aaf')
            stream.read.assert_called_with(aaf._MAX_BYTES + 1)

    def testRejectsSymlinksAndWindowsReparsePoints(self):
        for mode, attributes in ((stat.S_IFLNK, 0), (stat.S_IFREG, 0x400)):
            with mock.patch.object(aaf.os, 'lstat', return_value = SimpleNamespace(st_mode = mode, st_file_attributes = attributes)), \
                    self.assertRaises(ValueError):
                aaf._checkedStat('synthetic.aaf')

    def testRejectsTraversalEntryAndDirectoryLimit(self):
        with self.assertRaises(ValueError):
            self.read({'../outside.aaf': self.record()})
        with mock.patch.object(aaf, '_MAX_ENTRIES', 1), self.assertRaises(ValueError):
            self.read({'one.aaf': self.record(1), 'two.aaf': self.record(2)})


class LiveAAFCommandTests(OfflineAAFTests):
    def setUp(self):
        self.loop = asyncio.new_event_loop()
        self.addCleanup(self.loop.close)
        super().setUp()

    def console(self):
        return SimpleNamespace(pathProject = 'synthetic-project', _commands = queue.Queue(),
                               _closed = threading.Event(), _shutdownRequested = threading.Event(),
                               notify = mock.Mock(), show = mock.Mock(), request = mock.Mock())

    def launch(self, register = False, answers = None):
        from live.core.cli.commands import LiveCommands
        console = self.console()
        role = LiveCommands(console)
        prompts = []
        values = iter(answers if answers is not None else
                      (['123456789', 'synthetic-password', 'yes'] if register else ['synthetic-password', 'yes']))
        async def ask(label, **options):
            prompts.append((label, options))
            value = next(values)
            if isinstance(value, BaseException):
                raise value
            return value
        payload = LiveAAFTests().payload()
        with mock.patch('live.core.cli.commands.readAAF', return_value = payload) as read:
            self.assertTrue(self.loop.run_until_complete(role.readCommand('account activate-aaf synthetic' + (' --register' if register else ''), ask)))
        read.assert_called_once_with('synthetic-project', 'synthetic')
        return console, role, prompts, payload

    def dispatch(self, console, role):
        kind, token = console._commands.get_nowait()
        self.assertEqual(kind, 'live-launch')
        role.dispatchLaunch(token)
        self.assertTrue(console._commands.empty())
        return console.request.call_args

    def assertPrivateOutput(self, console, payload = None):
        output = str((console.notify.call_args_list, console.show.call_args_list))
        for secret in ('synthetic-password', '123456789', *(payload or {}).values()):
            if isinstance(secret, str):
                self.assertNotIn(secret, output)

    def testRegisteredAndFirstRegistrationUseHiddenInputsAndExactIPCShape(self):
        for register in (False, True):
            with self.subTest(register = register):
                console, role, prompts, payload = self.launch(register)
                self.assertEqual([options.get('secret', False) for _, options in prompts],
                                 [True, True, False] if register else [True, False])
                request = self.dispatch(console, role)
                self.assertEqual(request.args[1], 'activateAccountAAF')
                expected = dict(payload, localID = 'synthetic', password = 'synthetic-password')
                if register:
                    expected['uid'] = 123456789
                    self.assertIs(type(request.args[2]['uid']), int)
                self.assertEqual(request.args[2], expected)
                self.assertTrue(request.kwargs['sensitive'])
                request.args[3]({'result': True, 'failType': None})
                self.assertIn('OFF', str(console.notify.call_args_list))
                self.assertPrivateOutput(console, payload)
                self.assertEqual(console.request.call_count, 1)

    def testDeclineAndInterruptedWizardNeverQueueOrSend(self):
        for register, answers in ((False, ['synthetic-password', 'no']),
                                  (True, ['123456789', 'synthetic-password', 'no']),
                                  (False, [EOFError()]), (True, [KeyboardInterrupt()])):
            with self.subTest(register = register, interrupted = isinstance(answers[-1], BaseException)):
                console, role, _, payload = self.launch(register, answers)
                self.assertTrue(console._commands.empty())
                self.assertEqual(role._launches, {})
                console.request.assert_not_called()
                self.assertPrivateOutput(console, payload)

    def testInvalidUIDAndPasswordNeverQueueOrSend(self):
        cases = [(True, [uid]) for uid in ('', '0', '-1', '1.0', '１２３', str(2**63), '1' * 1000)]
        cases += [(False, [password]) for password in ('', 'p' * 73, '한' * 25)]
        for register, answers in cases:
            with self.subTest(register = register, value = answers[0][:20]):
                console, role, _, _ = self.launch(register, answers)
                self.assertTrue(console._commands.empty())
                self.assertEqual(role._launches, {})
                console.request.assert_not_called()

    def testUnsafeSyntaxAndAAFReadErrorsNeverAskOrSend(self):
        from live.core.cli.commands import LiveCommands
        for line in ('account activate-aaf', 'account activate-aaf ../unsafe',
                     'account activate-aaf synthetic --uid 123456789',
                     'account activate-aaf synthetic --register extra'):
            console = self.console()
            ask = mock.AsyncMock()
            with mock.patch('live.core.cli.commands.readAAF') as read:
                self.assertTrue(self.loop.run_until_complete(LiveCommands(console).readCommand(line, ask)))
            ask.assert_not_called()
            read.assert_not_called()
            console.request.assert_not_called()
            self.assertTrue(console._commands.empty())
        console = self.console()
        ask = mock.AsyncMock()
        with mock.patch('live.core.cli.commands.readAAF', side_effect = ValueError('synthetic-password')):
            self.loop.run_until_complete(LiveCommands(console).readCommand('account activate-aaf synthetic', ask))
        ask.assert_not_called()
        self.assertTrue(console._commands.empty())
        self.assertPrivateOutput(console)

    def testFailuresAndMalformedResultsNeverExposeResponseOrRetry(self):
        for result in ({'result': False, 'failType': 'REGISTRATIONREQUIRED'},
                       {'result': False, 'failType': 'UIDMISMATCH'},
                       {'result': False, 'failType': 'synthetic-password'},
                       {'result': True, 'failType': None, 'uid': '123456789'},
                       {'result': 1, 'failType': None}, None):
            with self.subTest(result = result):
                console, role, _, payload = self.launch()
                request = self.dispatch(console, role)
                request.args[3](result)
                self.assertEqual(console.request.call_count, 1)
                self.assertPrivateOutput(console, payload)
                if isinstance(result, dict) and result.get('failType') == 'REGISTRATIONREQUIRED':
                    self.assertIn('account activate-aaf ID --register', str(console.notify.call_args_list))

    def testConsoleTimeoutIgnoresLateReplyAndNeverRetries(self):
        from common.cli.console import CoreConsole
        output = io.StringIO()
        ipc = mock.Mock()
        ipc.sendFAR.return_value = 'synthetic-request'
        now = [0.0]
        console = CoreConsole('synthetic-project', 'live-core', {}, ipc, {}, mock.Mock(),
                              output = output, input = io.StringIO(), logViewer = mock.Mock(), clock = lambda: now[0])
        self.addCleanup(console.close)
        async def ask(label, **options):
            return 'synthetic-password' if options.get('secret') else 'yes'
        with mock.patch('live.core.cli.commands.readAAF', return_value = LiveAAFTests().payload()):
            self.loop.run_until_complete(console.role.readCommand('account activate-aaf synthetic', ask))
        console.process()
        self.assertEqual(ipc.sendFAR.call_count, 1)
        request = ipc.sendFAR.call_args.kwargs
        self.assertEqual((request['targetProcess'], request['functionID']), ('TRADEMANAGER', 'activateAccountAAF'))
        now[0] = 31.0
        console.process()
        before = output.getvalue()
        request['farrHandler']('TRADEMANAGER', 'synthetic-request', {'result': True, 'failType': None})
        self.assertEqual(output.getvalue(), before)
        self.assertIn('timed out', before)
        self.assertNotIn('synthetic-password', before)
        self.assertEqual(ipc.sendFAR.call_count, 1)
        ipc.cancelFAR.assert_called_once_with('synthetic-request')

    def testAAFCommandsAreExcludedFromHistoryIncludingMalformedPrivateInput(self):
        from common.cli.console import _privateCommand
        for line in ('account activate-aaf synthetic', 'account activate-aaf synthetic --register',
                     'account activate-aaf synthetic --uid 123456789',
                     'account activate-aaf "synthetic-password', 'account "activate-aaf" synthetic'):
            with self.subTest(line = line):
                self.assertTrue(_privateCommand(line))
        self.assertFalse(_privateCommand('account status synthetic'))


class LiveAAFManagerTests(OfflineAAFTests):
    def manager(self):
        manager = accounts_module.Accounts.__new__(accounts_module.Accounts)
        ipc = mock.Mock()
        ipc.sendFAR.side_effect = lambda **kwargs: 'synthetic-' + str(ipc.sendFAR.call_count)
        values = {'ipcA': ipc, 'accounts': {}, 'activating': {}, 'aafActivating': {}, 'descriptionsLoaded': True,
                  'accountControlRequests': {}, 'accountStorage': mock.Mock(),
                  'tmConfig': {'print_Warning': False, 'print_Error': False},
                  'currencies': {}, 'currencies_lastKline': {}, 'virtualServer': mock.Mock(),
                  'currencyAnalyses': mock.Mock(), 'tradeConfigurations': mock.Mock(),
                  'virtualAccounts_lastUpdated_ns': 10**30}
        for key, value in values.items():
            setattr(manager, '_Accounts__' + key, value)
        return manager, ipc

    def account(self, manager, localID = 'synthetic', uid = 123456789, virtual = False):
        password = accounts_module.bcrypt.hashpw(b'synthetic-password', accounts_module.bcrypt.gensalt(rounds = 4))
        account = Account(ipcA = manager._Accounts__ipcA, tmConfig = manager._Accounts__tmConfig,
                          accountStorage = manager._Accounts__accountStorage, currencies = {},
                          currencies_lastKline = {}, virtualServer = manager._Accounts__virtualServer,
                          currencyAnalyses = manager._Accounts__currencyAnalyses,
                          tradeConfigurations = manager._Accounts__tradeConfigurations,
                          localID = localID, accountType = 'VIRTUAL' if virtual else 'ACTUAL',
                          buid = uid, hashedPassword = password)
        manager._Accounts__accounts[localID] = account
        manager._Accounts__accountStorage.reset_mock()
        return account

    def activate(self, manager, localID = 'synthetic', uid = None, password = 'synthetic-password', requester = 'MAIN',
                 decryptionError = False):
        payload = LiveAAFTests().payload()
        with mock.patch.object(accounts_module, 'decryptAAF',
                               side_effect = ValueError('synthetic-secret') if decryptionError else None,
                               return_value = ('synthetic-api', 'synthetic-secret')) as decrypt:
            manager._Accounts__far_activateAccountAAF(requester, 'synthetic-request', localID, password,
                                                      **payload, **({'uid': uid} if uid is not None else {}))
        return decrypt

    def requests(self, ipc, function = None):
        return [entry.kwargs for entry in ipc.sendFAR.call_args_list
                if entry.kwargs['targetProcess'] == 'BINANCEAPI' and
                (function is None or entry.kwargs['functionID'] == function)]

    def respond(self, request, result, ipc, responder = 'BINANCEAPI', requestID = None):
        # Request IDs are assigned by the in-memory IPC mock in send order.
        entry = next(index for index, call in enumerate(ipc.sendFAR.call_args_list, 1) if call.kwargs is request)
        request['farrHandler'](responder, requestID or 'synthetic-' + str(entry), result)

    def assertResult(self, ipc, result, failure):
        self.assertEqual(ipc.sendFARR.call_args.kwargs,
                         {'targetProcess': 'MAIN', 'functionResult': {'result': result, 'failType': failure},
                          'requestID': 'synthetic-request', 'complete': True})
        public = str(ipc.sendFARR.call_args_list)
        for value in ('synthetic-password', 'synthetic-api', 'synthetic-secret', '123456789'):
            self.assertNotIn(value, public)

    def assertNoOrders(self, ipc):
        self.assertTrue(all(request['functionID'] in ('generateAccountInstance', 'removeAccountInstance')
                            for request in self.requests(ipc)))

    def testOnlyMainCanActivateAndUnknownAccountRequiresExplicitRegistration(self):
        for requester in ('GUI', 'BINANCEAPI', 'TRADEMANAGER'):
            manager, ipc = self.manager()
            decrypt = self.activate(manager, requester = requester, uid = 123456789)
            decrypt.assert_not_called()
            ipc.sendFAR.assert_not_called()
            ipc.sendFARR.assert_not_called()
            manager._Accounts__accountStorage.queueWrite.assert_not_called()
        manager, ipc = self.manager()
        decrypt = self.activate(manager)
        decrypt.assert_not_called()
        self.assertResult(ipc, False, 'REGISTRATIONREQUIRED')
        self.assertEqual(manager._Accounts__accounts, {})
        ipc.sendFAR.assert_not_called()
        manager._Accounts__accountStorage.queueWrite.assert_not_called()

    def testVirtualExistingIDAndDuplicateUIDAreRejectedBeforeExchange(self):
        for cause, failure in (('virtual', 'VIRTUALACCOUNT'), ('existing', 'UIDNOTALLOWED'),
                               ('duplicate', 'DUPLICATEUID')):
            with self.subTest(cause = cause):
                manager, ipc = self.manager()
                self.account(manager, localID = 'other' if cause == 'duplicate' else 'synthetic',
                             virtual = cause == 'virtual')
                decrypt = self.activate(manager, uid = None if cause == 'virtual' else 123456789)
                decrypt.assert_not_called()
                self.assertResult(ipc, False, failure)
                ipc.sendFAR.assert_not_called()
                manager._Accounts__accountStorage.queueWrite.assert_not_called()

    def testWrongPasswordAndUnreadableEncryptionNeverRegisterOrReachExchange(self):
        for existing, decryptionError in ((True, False), (True, True), (False, True)):
            with self.subTest(existing = existing, decryptionError = decryptionError):
                manager, ipc = self.manager()
                account = self.account(manager) if existing else None
                self.activate(manager, uid = None if existing else 123456789,
                              password = 'wrong-password', decryptionError = decryptionError)
                self.assertResult(ipc, False, 'DECRYPTIONFAILED' if decryptionError else 'INVALIDPASSWORD')
                self.assertEqual(manager._Accounts__accounts, {'synthetic': account} if existing else {})
                self.assertEqual(manager._Accounts__aafActivating, {})
                ipc.sendFAR.assert_not_called()
                manager._Accounts__accountStorage.queueWrite.assert_not_called()

    def testRegisteredAccountUsesStoredUIDAndActivatesWithMasterOff(self):
        manager, ipc = self.manager()
        account = self.account(manager)
        self.activate(manager)
        request = self.requests(ipc, 'generateAccountInstance')[0]
        self.assertEqual(request['functionParams'], {'localID': 'synthetic', 'uid': 123456789,
                                                     'apiKey': 'synthetic-api', 'secretKey': 'synthetic-secret'})
        ipc.sendFARR.assert_not_called()
        self.respond(request, {'result': True, 'failType': None}, ipc)
        manager.process()
        self.assertResult(ipc, True, None)
        self.assertEqual(account.getAccountDescription()['status'], 'ACTIVE')
        self.assertIs(account.getAccountDescription()['tradeStatus'], False)
        manager._Accounts__accountStorage.queueWrite.assert_not_called()
        self.assertNoOrders(ipc)

    def testNewAccountIsRegisteredOnlyAfterVerifiedExchangeSuccessWithMasterOff(self):
        manager, ipc = self.manager()
        self.activate(manager, uid = 123456789)
        self.assertEqual(manager._Accounts__accounts, {})
        manager._Accounts__accountStorage.queueWrite.assert_not_called()
        request = self.requests(ipc, 'generateAccountInstance')[0]
        self.respond(request, {'result': True, 'failType': None}, ipc, responder = 'GUI')
        self.respond(request, {'result': True, 'failType': None}, ipc, requestID = 'stale-request')
        self.assertEqual(manager._Accounts__accounts, {})
        self.respond(request, {'result': True, 'failType': None}, ipc)
        self.assertResult(ipc, True, None)
        account = manager._Accounts__accounts['synthetic']
        self.assertEqual(account.getAccountDescription()['buid'], 123456789)
        self.assertEqual(account.getAccountDescription()['status'], 'ACTIVE')
        self.assertIs(account.getAccountDescription()['tradeStatus'], False)
        self.assertTrue(account.verifyPassword('synthetic-password'))
        manager._Accounts__accountStorage.queueWrite.assert_called_once()
        self.assertEqual(manager._Accounts__accountStorage.queueWrite.call_args.kwargs['functionID'], 'addAccountDescription')
        self.assertEqual(len(self.requests(ipc, 'generateAccountInstance')), 1)
        self.assertNoOrders(ipc)

    def testUIDMismatchAndFailureNeverRegisterOrRetry(self):
        for failure in ('UIDMISMATCH', 'SERVERUNAVAILABLE', 'FUTURESDISABLED', 'UNEXPECTEDERROR'):
            with self.subTest(failure = failure):
                manager, ipc = self.manager()
                self.activate(manager, uid = 123456789)
                request = self.requests(ipc, 'generateAccountInstance')[0]
                self.respond(request, {'result': False, 'failType': failure, 'errorMessage': 'synthetic-secret'}, ipc)
                self.assertResult(ipc, False, failure)
                self.assertEqual(manager._Accounts__accounts, {})
                manager._Accounts__accountStorage.queueWrite.assert_not_called()
                self.respond(request, {'result': True, 'failType': None}, ipc)
                self.assertEqual(manager._Accounts__accounts, {})
                self.assertEqual(len(self.requests(ipc, 'generateAccountInstance')), 1)
                self.assertNoOrders(ipc)

    def testTimeoutAndLateSuccessNeverRegisterOrRetry(self):
        for existing in (False, True):
            with self.subTest(existing = existing):
                manager, ipc = self.manager()
                account = self.account(manager) if existing else None
                with mock.patch.object(accounts_module.time, 'monotonic', return_value = 0):
                    self.activate(manager, uid = None if existing else 123456789)
                request = self.requests(ipc, 'generateAccountInstance')[0]
                with mock.patch.object(accounts_module.time, 'monotonic', return_value = 61):
                    manager.process()
                cleanup = self.requests(ipc, 'removeAccountInstance')[0]
                self.respond(request, {'result': True, 'failType': None}, ipc)
                self.assertEqual(manager._Accounts__accounts, {'synthetic': account} if existing else {})
                self.respond(cleanup, {'result': True, 'failType': None}, ipc)
                self.assertResult(ipc, False, 'TIMEOUT')
                manager._Accounts__accountStorage.queueWrite.assert_not_called()
                self.assertEqual(manager._Accounts__aafActivating, {})
                if existing:
                    self.assertEqual(account.getAccountDescription()['status'], 'INACTIVE')
                    self.assertIs(account.getAccountDescription()['tradeStatus'], False)
                self.assertEqual(len(self.requests(ipc, 'generateAccountInstance')), 1)
                self.assertNoOrders(ipc)
