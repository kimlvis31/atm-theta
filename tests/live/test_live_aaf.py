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

    def testRejectsTraversalEntryAndScansPastFormerDirectoryLimit(self):
        with self.assertRaises(ValueError):
            self.read({'../outside.aaf': self.record()})
        latest = self.record(2)
        records = {'unrelated-' + str(index) + '.txt': None for index in range(1025)}
        records.update({'one.aaf': self.record(1), 'two.aaf': latest})
        self.assertEqual(self.read(records)['apiKey'], latest['api_key_encrypted'])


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

    def testSafeActivationDiagnosticsExplainFailureWithoutRetry(self):
        for stage, code in (('GET_ACCOUNT', 'TIMESTAMP_REJECTED'),
                             ('GET_API_PERMISSIONS', 'API_ACCESS_DENIED'),
                             ('CLIENT_SETUP', 'NETWORK_TIMEOUT')):
            with self.subTest(stage = stage, code = code):
                console, role, _, payload = self.launch()
                request = self.dispatch(console, role)
                request.args[3]({'result': False, 'failType': 'ACTIVATIONERROR',
                                 'errorStage': stage, 'errorCode': code})
                output = str(console.notify.call_args_list)
                self.assertIn(stage, output)
                self.assertIn(code, output)
                self.assertIn('No retry was sent', output)
                self.assertEqual(console.request.call_count, 1)
                self.assertPrivateOutput(console, payload)

    def testUnsafeActivationDiagnosticsNeverReachConsole(self):
        for extra in ({'errorStage': 'synthetic-password', 'errorCode': 'TIMESTAMP_REJECTED'},
                      {'errorStage': 'GET_ACCOUNT', 'errorCode': 'synthetic-password'},
                      {'errorStage': 'GET_ACCOUNT', 'errorCode': 'TIMESTAMP_REJECTED',
                       'errorMessage': 'synthetic-password'}):
            console, role, _, payload = self.launch()
            request = self.dispatch(console, role)
            request.args[3]({'result': False, 'failType': 'ACTIVATIONERROR', **extra})
            self.assertIn('outcome unknown', str(console.notify.call_args_list))
            self.assertPrivateOutput(console, payload)

    def testAccountStreamIsReadOnlyAndFiltersUnexpectedAccountValues(self):
        from live.core.cli.commands import LiveCommands
        console = self.console()
        role = LiveCommands(console)
        self.assertTrue(role.execute('account', ['stream', 'synthetic']))
        request = console.request.call_args
        self.assertEqual(request.args[1:3], ('getAccountStreamDiagnostics', {'localID': 'synthetic'}))
        self.assertEqual(request.kwargs, {'target': 'BINANCEAPI', 'sensitive': True})
        request.args[3]({'result': True, 'diagnostics': {
            'status': 'connected', 'accountID': 1, 'connected': True, 'awaitingFreshBaseline': False,
            'lastEventAge_s': 1.5, 'lastComparisonAge_s': 0.5,
            'total': {'events': 5, 'mismatches': 2, 'uid': 123456789, 'keyFailures': 'synthetic-password'},
            'interval': {'comparisons': 3}, 'timings': {'rest': {'samples': 1, 'mean_ms': 2, 'max_ms': 2,
                                                               'accountValue': 'synthetic-password'}},
            'apiKey': 'synthetic-api', 'balances': {'USDT': 123456789}, 'localID': 'synthetic-secret'}})
        report = console.show.call_args.args[0]
        self.assertEqual(report['total'], {'events': 5, 'mismatches': 2})
        self.assertEqual(report['timings'], {'rest': {'samples': 1, 'mean_ms': 2, 'max_ms': 2}})
        self.assertEqual(console.request.call_count, 1)
        self.assertPrivateOutput(console)
        self.assertNotIn('synthetic-api', str(report))
        self.assertNotIn('synthetic-secret', str(report))
        with self.assertRaises(ValueError):
            role.execute('account', ['stream', '../unsafe'])
        self.assertEqual(console.request.call_count, 1)

    def testAccountStreamAllowlistIsLiveOnlyAndNotMutation(self):
        from common.cli.console import CoreConsole, _MUTATIONS
        self.assertNotIn('getAccountStreamDiagnostics', _MUTATIONS)
        for program, allowed in (('live-core', True), ('research-core', False)):
            ipc = mock.Mock()
            ipc.sendFAR.return_value = 'synthetic-request'
            console = CoreConsole('synthetic-project', program, {}, ipc, {}, mock.Mock(),
                                  output = io.StringIO(), input = io.StringIO(), logViewer = mock.Mock())
            self.addCleanup(console.close)
            if allowed:
                self.assertTrue(console.request('Account stream diagnostics', 'getAccountStreamDiagnostics',
                                                 {'localID': 'synthetic'}, mock.Mock(), target = 'BINANCEAPI', sensitive = True))
                self.assertFalse(next(iter(console._pending.values()))['mutation'])
            else:
                with self.assertRaises(ValueError):
                    console.request('Account stream diagnostics', 'getAccountStreamDiagnostics',
                                    {'localID': 'synthetic'}, mock.Mock(), target = 'BINANCEAPI', sensitive = True)
                ipc.sendFAR.assert_not_called()

    def testActualStreamSnapshotKeepsComparisonDiagnosticsAndOmitsValues(self):
        from live.core.cli.commands import _streamDiagnostics
        from live.core.exchange.account_shadow_stream import AccountShadowStream
        stream = AccountShadowStream('synthetic-api', wallClock = lambda: 1)
        stream._connected = True
        stream._gap('connected')
        snapshot = {'assets': [{'asset': 'PRIVATE_ASSET', 'walletBalance': 987654321,
                                'crossWalletBalance': 987654321}], 'positions': []}
        stream.submitSnapshot(snapshot, 1001, 1002)
        stream._drain()
        first = _streamDiagnostics({'result': True, 'diagnostics': stream.diagnostics()})
        self.assertEqual(first['status'], 'baseline_ready')
        self.assertIs(first['comparison']['seeded'], True)
        stream.submitSnapshot(snapshot, 1003, 1004)
        stream._drain()
        second = _streamDiagnostics({'result': True, 'diagnostics': stream.diagnostics()})
        self.assertEqual(second['status'], 'idle_unverified')
        self.assertEqual(second['comparison']['compared'], 2)
        self.assertIn('eventToRest', second['timings'])
        for token in ('PRIVATE_ASSET', '987654321', 'synthetic-api'):
            self.assertNotIn(token, str((first, second)))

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


class LiveAAFGenerationTests(OfflineAAFTests):
    def testExistingAccountReadOnlyPasswordAndTypeCheck(self):
        from pathlib import Path
        hashed = accounts_module.bcrypt.hashpw(b'synthetic-password', accounts_module.bcrypt.gensalt(rounds = 4))
        for rows, allowed in (([], True), ([('synthetic', 'ACTUAL', hashed)], True),
                              ([('synthetic', 'VIRTUAL', hashed)], False),
                              ([('synthetic', 'ACTUAL', b'invalid')], False),
                              ([('synthetic', 'ACTUAL', hashed)] * 2, False)):
            with self.subTest(allowed = allowed, count = len(rows)):
                connection = mock.Mock()
                connection.execute.return_value.fetchall.return_value = rows
                database = Path('synthetic-project').absolute() / 'synthetic.db'
                with mock.patch.object(aaf, '_projectDirectory', return_value = database.parent), \
                        mock.patch.object(aaf, '_directory', return_value = database.parent), \
                        mock.patch.object(aaf, '_checkedStat'), \
                        mock.patch.object(aaf.sqlite3, 'connect', return_value = connection) as connect:
                    if allowed:
                        aaf._checkAccount('synthetic-project', 'synthetic', 'synthetic-password')
                    else:
                        with self.assertRaises(ValueError):
                            aaf._checkAccount('synthetic-project', 'synthetic', 'synthetic-password')
                self.assertTrue(connect.call_args.args[0].endswith('atmTheta_accounts.db?mode=ro'))
                self.assertTrue(connect.call_args.kwargs['uri'])
                self.assertEqual(connection.execute.call_args.args[1], ('synthetic',))
                connection.close.assert_called_once()

    def testSyntheticFilesRoundTripNoOverwriteAndLegacyFallback(self):
        import json
        from pathlib import Path
        import shutil
        import tempfile

        api, secret, password = 'A' * 64, 'B' * 64, '합성-password'
        with tempfile.TemporaryDirectory(prefix = 'aaf_', dir = Path(__file__).resolve().parent) as root:
            project = Path(root)
            first = aaf.generateAAF(project, 'synthetic', password, api, secret)
            self.assertEqual(first.parent, project / 'sys' / 'data' / 'common' / 'aaf')
            original = first.read_bytes()
            for value in (api, secret, password):
                self.assertNotIn(value.encode('utf-8'), original)
            second = aaf.generateAAF(project, 'synthetic', password, 'C' * 64, 'D' * 64)
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), original)
            self.assertGreater(json.loads(second.read_text(encoding = 'utf-8'))['generationTime_ns'],
                               json.loads(original)['generationTime_ns'])
            self.assertEqual(aaf.decryptAAF(aaf.readAAF(project, 'synthetic'), password), ('C' * 64, 'D' * 64))
            with self.assertRaises(ValueError):
                aaf.decryptAAF(aaf.readAAF(project, 'synthetic'), 'wrong-password')
            # A newer legacy file must not override a matching file in the new directory.
            legacy = project / 'sys' / 'data' / 'legacy.aaf'
            shutil.copyfile(first, legacy)
            record = json.loads(legacy.read_text(encoding = 'utf-8'))
            record['generationTime_ns'] = json.loads(second.read_text(encoding = 'utf-8'))['generationTime_ns'] + 1
            legacy.write_text(json.dumps(record), encoding = 'utf-8')
            self.assertEqual(aaf.decryptAAF(aaf.readAAF(project, 'synthetic'), password), ('C' * 64, 'D' * 64))
            first.unlink()
            other = json.loads(second.read_text(encoding = 'utf-8'))
            other['localID'] = 'other'
            second.write_text(json.dumps(other), encoding = 'utf-8')
            self.assertEqual(aaf.decryptAAF(aaf.readAAF(project, 'synthetic'), password), (api, secret))

    def testInvalidInputsAndAccountFailureNeverWrite(self):
        valid = ('synthetic-project', 'synthetic', 'synthetic-password', 'A' * 64, 'B' * 64)
        invalid = [(1, '../unsafe'), (2, ''), (2, 'p' * 73), (2, '한' * 25),
                   (3, 'A' * 63), (3, 'é' * 64), (4, ' ' * 64)]
        for index, value in invalid:
            args = list(valid)
            args[index] = value
            with self.subTest(index = index, length = len(value)), \
                    mock.patch.object(aaf, '_checkAccount') as account, self.assertRaises(ValueError):
                aaf.generateAAF(*args)
            account.assert_not_called()
        with mock.patch.object(aaf, '_checkAccount', side_effect = ValueError('synthetic-password')) as account, \
                self.assertRaises(ValueError):
            aaf.generateAAF(*valid)
        account.assert_called_once_with(*valid[:3])


class LiveAAFGenerationPromptTests(OfflineAAFTests):
    def setUp(self):
        self.loop = asyncio.new_event_loop()
        self.addCleanup(self.loop.close)
        super().setUp()

    def prompt(self, answers, error = None):
        from live.core.cli import generate_aaf
        from pathlib import Path
        values = iter(answers)
        prompts = []
        notify = mock.Mock()
        async def ask(label, **options):
            prompts.append((label, options))
            value = next(values)
            if isinstance(value, BaseException):
                raise value
            return value
        target = Path('synthetic-project/sys/data/common/aaf/synthetic.aaf')
        with mock.patch.object(generate_aaf, 'generateAAF', return_value = target, side_effect = error) as generate:
            result = self.loop.run_until_complete(generate_aaf.generatePrompt('synthetic-project', 'synthetic', ask, notify))
        return result, target, prompts, notify, generate

    def testPrivateGenerationAndConfirmation(self):
        api, secret, password = 'A' * 64, 'B' * 64, 'synthetic-password'
        result, target, prompts, notify, generate = self.prompt([api, secret, password, password, 'yes'])
        self.assertEqual(result, target)
        self.assertEqual([options.get('secret', False) for _, options in prompts], [True, True, True, True, False])
        generate.assert_called_once_with('synthetic-project', 'synthetic', password, api, secret)
        output = str(notify.call_args_list)
        for value in (api, secret, password):
            self.assertNotIn(value, output)

    def testCancellationMismatchAndInterruptionNeverGenerate(self):
        api, secret, password = 'A' * 64, 'B' * 64, 'synthetic-password'
        for answers in ([api, secret, password, 'different-password'],
                        [api, secret, password, password, 'no'],
                        [EOFError()], [api, KeyboardInterrupt()]):
            with self.subTest(answers = len(answers)):
                result, _, _, notify, generate = self.prompt(answers)
                self.assertIsNone(result)
                generate.assert_not_called()
                output = str(notify.call_args_list)
                for value in (api, secret, password, 'different-password'):
                    self.assertNotIn(value, output)

    def testGenerationFailureDoesNotExposeException(self):
        api, secret, password = 'A' * 64, 'B' * 64, 'synthetic-password'
        result, _, _, notify, generate = self.prompt([api, secret, password, password, 'yes'],
                                                     ValueError(password + api + secret))
        self.assertIsNone(result)
        generate.assert_called_once()
        output = str(notify.call_args_list)
        for value in (api, secret, password):
            self.assertNotIn(value, output)

    def testGenerateCommandExcludedFromHistory(self):
        from common.cli.console import _privateCommand
        for line in ('account generate-aaf synthetic', 'account "generate-aaf" synthetic',
                     'account generate-aaf "synthetic-password', 'account generate-aaf synthetic extra'):
            self.assertTrue(_privateCommand(line))
        self.assertFalse(_privateCommand('account status synthetic'))

    def testCLIUsesSharedWizardWithoutIPCAndRejectsExtraArguments(self):
        from live.core.cli.commands import LiveCommands
        console = SimpleNamespace(pathProject = 'synthetic-project', notify = mock.Mock(),
                                  request = mock.Mock(), _commands = queue.Queue())
        role = LiveCommands(console)
        ask = mock.AsyncMock()
        with mock.patch('live.core.cli.commands.generatePrompt', new_callable = mock.AsyncMock) as prompt:
            self.assertTrue(self.loop.run_until_complete(role.readCommand('account generate-aaf synthetic', ask)))
            prompt.assert_awaited_once_with('synthetic-project', 'synthetic', ask, console.notify)
            self.assertTrue(self.loop.run_until_complete(role.readCommand('account generate-aaf synthetic secret', ask)))
            self.assertEqual(prompt.await_count, 1)
        ask.assert_not_called()
        console.request.assert_not_called()
        self.assertTrue(console._commands.empty())
        self.assertNotIn('secret', str(console.notify.call_args_list))

    def testStandaloneHelpInvalidAndRedirectedInputNeverGenerate(self):
        from contextlib import redirect_stdout
        from live.core.cli import generate_aaf
        for args, expected in ((['--help'], 0), ([], 2), (['../unsafe'], 2), (['synthetic'], 2)):
            output = io.StringIO()
            with self.subTest(args = args), redirect_stdout(output), \
                    mock.patch.object(generate_aaf, 'generatePrompt', new_callable = mock.AsyncMock) as prompt:
                self.assertEqual(generate_aaf.main(args), expected)
                prompt.assert_not_called()

    def testStandaloneInteractiveGenerationUsesPrivatePrompts(self):
        from pathlib import Path
        from live.core.cli import generate_aaf
        api, secret, password = 'A' * 64, 'B' * 64, 'synthetic-password'
        terminal = mock.Mock()
        terminal.isatty.return_value = True
        terminal.fileno.return_value = 10
        target = Path('synthetic.aaf')
        with mock.patch.object(generate_aaf.sys, 'stdin', terminal), \
                mock.patch.object(generate_aaf.sys, 'stdout', terminal), \
                mock.patch('os.isatty', return_value = True), \
                mock.patch('getpass.getpass', side_effect = [api, secret, password, password]) as private, \
                mock.patch('builtins.input', return_value = 'yes') as confirm, \
                mock.patch.object(generate_aaf, 'generateAAF', return_value = target) as generate, \
                mock.patch.object(generate_aaf.asyncio, 'run', side_effect = self.loop.run_until_complete), \
                mock.patch('builtins.print') as output:
            self.assertEqual(generate_aaf.main(['synthetic']), 0)
        self.assertEqual(private.call_count, 4)
        confirm.assert_called_once()
        generate.assert_called_once_with(Path(generate_aaf.__file__).resolve().parents[4],
                                         'synthetic', password, api, secret)
        for value in (api, secret, password):
            self.assertNotIn(value, str(output.call_args_list))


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

    def testSafeExchangeDiagnosticsSurviveRegisteredAndFirstActivation(self):
        for existing in (False, True):
            with self.subTest(existing = existing):
                manager, ipc = self.manager()
                account = self.account(manager) if existing else None
                self.activate(manager, uid = None if existing else 123456789)
                request = self.requests(ipc, 'generateAccountInstance')[0]
                self.respond(request, {'result': False, 'failType': 'ACTIVATIONERROR',
                                       'errorStage': 'GET_ACCOUNT', 'errorCode': 'TIMESTAMP_REJECTED',
                                       'errorMessage': 'synthetic-secret'}, ipc)
                manager.process()
                self.assertEqual(ipc.sendFARR.call_args.kwargs['functionResult'],
                                 {'result': False, 'failType': 'ACTIVATIONERROR',
                                  'errorStage': 'GET_ACCOUNT', 'errorCode': 'TIMESTAMP_REJECTED'})
                self.assertNotIn('synthetic-secret', str(ipc.sendFARR.call_args_list))
                self.assertEqual(manager._Accounts__accounts, {'synthetic': account} if existing else {})
                manager._Accounts__accountStorage.queueWrite.assert_not_called()
                self.assertEqual(len(self.requests(ipc, 'generateAccountInstance')), 1)
                if existing:
                    self.assertIs(account.getAccountDescription()['tradeStatus'], False)
                    self.assertNotIn('synthetic-secret', str(account.getActivationResult()))
                self.assertNoOrders(ipc)

    def testMalformedExchangeDiagnosticsAreRemoved(self):
        for existing in (False, True):
            manager, ipc = self.manager()
            if existing:
                self.account(manager)
            self.activate(manager, uid = None if existing else 123456789)
            request = self.requests(ipc, 'generateAccountInstance')[0]
            self.respond(request, {'result': False, 'failType': 'ACTIVATIONERROR',
                                   'errorStage': 'synthetic-secret', 'errorCode': 'TIMESTAMP_REJECTED',
                                   'errorMessage': 'synthetic-password'}, ipc)
            manager.process()
            self.assertResult(ipc, False, 'ACTIVATIONERROR')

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
