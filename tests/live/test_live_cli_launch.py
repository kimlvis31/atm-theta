import asyncio
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from live.core.cli.commands import LiveCommands
from live.core.cli.launch import validate, identifier


class LiveCLILaunchTests(unittest.TestCase):
    def testCombinedConfigurationRoundtripWithInactiveInterval(self):
        import json
        from pathlib import Path
        from live.core.cli.launch import validateConfiguration, MASTERS
        project = Path(__file__).resolve().parents[2]
        settings = json.loads((project / 'scripts/live/analysis/sma20.json').read_text(encoding = 'utf-8'))['0']
        settings.update({master + '_Master': False for master in MASTERS})
        combined = {'TREND_0': {'analysisType': 'TREND', 'minInterval': 5,
                                 'dependencies': [{'source': 'raw', 'target': 'kline', 'referenceLength': 2}]},
                    'NNA_0': {'analysisType': 'NNA', 'nnCode': 'MODEL', 'alpha': .5, 'beta': 2}}
        result = validateConfiguration({'0': settings, 'combined': combined})
        self.assertEqual(result, {0: settings, 'combined': combined})
        self.assertEqual(validateConfiguration(json.loads(json.dumps(result))), result)
        for data in ({'combined': combined}, {'0': settings}, {'0': settings, 'combined': []}):
            with self.assertRaises(ValueError):
                validateConfiguration(data)

    def console(self):
        return SimpleNamespace(_commands=queue.Queue(), _closed=threading.Event(),
                               _shutdownRequested=threading.Event(), notify=mock.Mock(),
                               show=mock.Mock(), request=mock.Mock())

    def testBatchRejectsDuplicateCodesAndUnknownFields(self):
        row = {'currencySymbol': 'BTCUSDT', 'currencyAnalysisCode': 'one',
               'currencyAnalysisConfigurationCode': 'existing'}
        self.assertEqual(validate({'analyses': [row]}), [row])
        with self.assertRaises(ValueError):
            validate({'analyses': [row, row]})
        with self.assertRaises(ValueError):
            validate(dict(row, apiKey='forbidden'))
        for value in ('../account', 'a/b', '', 'x'*101):
            with self.assertRaises(ValueError):
                identifier(value)

    def testCancelDoesNotQueueMutation(self):
        console = self.console()
        role = LiveCommands(console)
        async def ask(*args, **kwargs):
            return 'no'
        self.assertTrue(asyncio.run(role.readCommand('analysis add BTCUSDT one existing', ask)))
        self.assertTrue(console._commands.empty())
        console.request.assert_not_called()

    def testBatchWaitsForEachResultAndDoesNotRetryFailure(self):
        console = self.console()
        role = LiveCommands(console)
        requests = [('addCurrencyAnalysis', {'currencyAnalysisCode': 'one'}),
                    ('addCurrencyAnalysis', {'currencyAnalysisCode': 'two'})]
        token = object()
        role._launches[token] = requests
        role.dispatchLaunch(token)
        self.assertEqual(console.request.call_count, 1)
        first = console.request.call_args.args[3]
        first({'result': False})
        self.assertEqual(console.request.call_count, 2)
        console.request.call_args.args[3](None)
        self.assertEqual(console.request.call_count, 2)

    def testVirtualAccountUsesHiddenPasswordAndSafeResult(self):
        console = self.console()
        role = LiveCommands(console)
        prompts = []
        async def ask(label, **options):
            prompts.append((label, options))
            return 'private-password' if options.get('secret') else 'yes'
        asyncio.run(role.readCommand('account create-virtual paper_1', ask))
        kind, token = console._commands.get_nowait()
        self.assertEqual(kind, 'live-launch')
        role.dispatchLaunch(token)
        self.assertTrue(prompts[0][1]['secret'])
        self.assertEqual(console.request.call_args.args[1], 'addVirtualAccount')
        self.assertEqual(set(console.request.call_args.args[2]), {'localID', 'password'})
        self.assertTrue(console.request.call_args.kwargs['sensitive'])
        self.assertNotIn('private-password', str(console.notify.call_args_list))

    def testVirtualServerRouteFixesTypeAndRejectsOtherRequesters(self):
        from live.core.trading.accounts.accounts import Accounts
        accounts = Accounts.__new__(Accounts)
        accounts._Accounts__addAccount = mock.Mock(return_value={'result': True})
        handler = accounts._Accounts__far_addVirtualAccount
        self.assertFalse(handler('GUI', 1, 'paper', 'pw')['result'])
        self.assertFalse(handler('MAIN', 1, '../unsafe', 'pw')['result'])
        accounts._Accounts__addAccount.assert_not_called()
        self.assertTrue(handler('MAIN', 1, 'paper', 'pw')['result'])
        self.assertEqual(accounts._Accounts__addAccount.call_args.kwargs,
                         {'localID': 'paper', 'buid': None, 'accountType': 'VIRTUAL',
                          'password': 'pw', 'isImport': False})

    def testOfflineConsoleThroughTwoAssistantsToExistingMissingAnalysisHandler(self):
        import io
        import time
        from common.comm.ipc import IPCAssistant
        from common.comm.core_messaging import CoreIPC
        from common.cli.console import CoreConsole
        from live.core.market_analysis.currency_analyses import CurrencyAnalyses
        queues = {'MAIN': queue.Queue(), 'TRADEMANAGER': queue.Queue()}
        main = IPCAssistant('MAIN', queues)
        manager = IPCAssistant('TRADEMANAGER', queues)
        self.addCleanup(main.terminate)
        self.addCleanup(manager.terminate)
        with mock.patch.object(CurrencyAnalyses, '_CurrencyAnalyses__readCurrencyAnalysisList'):
            analyses = CurrencyAnalyses('.', CoreIPC(manager), {}, ['ANALYZER0'], {}, mock.Mock())
        output = io.StringIO()
        console = CoreConsole('.', 'live-core', {}, main, {}, mock.Mock(),
                              output=output, input=io.StringIO(), logViewer=mock.Mock())
        self.addCleanup(console.close)
        async def ask(*args, **kwargs):
            return 'yes'
        asyncio.run(console.role.readCommand('analysis remove missing_analysis', ask))
        console.process()
        deadline = time.monotonic() + 2
        while console._pending and time.monotonic() < deadline:
            manager.processFARs()
            main.processFARRs()
            time.sleep(0.001)
        self.assertFalse(console._pending)
        self.assertIn('missing_analysis: manager rejected request', output.getvalue())
        self.assertEqual(analyses._CurrencyAnalyses__currencyAnalyses, {})

    def testUnknownBatchOutcomeStopsRemainingEntries(self):
        console = self.console()
        role = LiveCommands(console)
        role._sendNext([('addCurrencyAnalysis', {'currencyAnalysisCode': 'one'}),
                        ('addCurrencyAnalysis', {'currencyAnalysisCode': 'two'})], 0)
        console.request.call_args.args[3](None)
        self.assertEqual(console.request.call_count, 1)
        self.assertIn('1 entries unsent', str(console.notify.call_args))

    def testActualLiveExamplePairAndResearchFormatMatch(self):
        import json
        from pathlib import Path
        from live.core.cli.launch import readInput
        project = Path(__file__).resolve().parents[2]
        configuration = readInput(project, 'sma20.json', configuration=True)
        analyses = readInput(project, 'example.json')
        source = json.loads((project / 'scripts/research/simulation/example.json').read_text(encoding='utf-8'))
        self.assertEqual(configuration, {int(key): value for key, value in source['currencyAnalysisConfigurations']['SMA20'].items()})
        self.assertEqual(analyses[0]['currencyAnalysisConfigurationCode'], 'SMA20')
        self.assertEqual(configuration[0]['SMA_0_NSamples'], 20)

    def testConfigurationValidationRejectsUnknownInvalidAndDuplicateIntervals(self):
        import json
        from pathlib import Path
        from live.core.cli.launch import validateConfiguration
        project = Path(__file__).resolve().parents[2]
        settings = json.loads((project / 'scripts/live/analysis/sma20.json').read_text(encoding='utf-8'))['0']
        invalid = [ {'15': settings}, {0: settings, '0': settings},
                    {'0': dict(settings, SMA_0_NSamples=1)}, {'0': dict(settings, SMA_Master=1)},
                    {'0': dict(settings, unknown_secret='forbidden')},
                    {'0': dict(settings, NI_MinCompleteAnalysis=False)} ]
        for value in invalid:
            with self.assertRaises(ValueError):
                validateConfiguration(value)
        for code in ('CON', 'nul', 'LPT1', '../config'):
            with self.assertRaises(ValueError):
                identifier(code)

    def testConfigAddConfirmedAndCanceledWithoutBusinessExecution(self):
        from pathlib import Path
        console = self.console()
        console.pathProject = Path(__file__).resolve().parents[2]
        role = LiveCommands(console)
        async def no(*args, **kwargs):
            return 'no'
        asyncio.run(role.readCommand('config add analysis SMA20 --file sma20.json', no))
        self.assertTrue(console._commands.empty())
        async def yes(*args, **kwargs):
            return 'yes'
        asyncio.run(role.readCommand('config add analysis SMA20 --file sma20.json', yes))
        _, token = console._commands.get_nowait()
        role.dispatchLaunch(token)
        self.assertEqual(console.request.call_args.args[1], 'addCurrencyAnalysisConfiguration')
        self.assertEqual(console.request.call_args.args[2]['currencyAnalysisConfigurationCode'], 'SMA20')
        console.request.call_args.args[3]({'result': True})
        self.assertIn('disk persistence is not confirmed', str(console.notify.call_args))

    def testConfigAddPreviewAndRequestPreserveCombined(self):
        console = self.console()
        console.pathProject = '.'
        role = LiveCommands(console)
        configuration = {1: {}, 0: {}, 'combined': {'TREND_0': {'analysisType': 'TREND'}}}
        async def yes(*args, **kwargs):
            return 'yes'
        with mock.patch('live.core.cli.commands.readInput', return_value = configuration):
            self.assertTrue(asyncio.run(role.readCommand('config add analysis MIXED --file combined.json', yes)))
        console.show.assert_called_with({'code': 'MIXED', 'intervalIDs': [0, 1], 'combinedAnalyses': ['TREND_0']})
        _, token = console._commands.get_nowait()
        role.dispatchLaunch(token)
        self.assertEqual(console.request.call_args.args[2]['currencyAnalysisConfiguration'], configuration)

    def testConfigMainRouteRejectsCaseInsensitiveMemoryAndFileCollisions(self):
        import json
        from pathlib import Path
        from live.core.market_analysis.currency_analysis_configurations import CurrencyAnalysisConfigurations
        project = Path(__file__).resolve().parents[2]
        configuration = json.loads((project / 'scripts/live/analysis/sma20.json').read_text(encoding='utf-8'))
        configs = CurrencyAnalysisConfigurations.__new__(CurrencyAnalysisConfigurations)
        configs._CurrencyAnalysisConfigurations__ipcA = mock.Mock()
        configs._CurrencyAnalysisConfigurations__configurations = {'sma20': {}}
        configs._CurrencyAnalysisConfigurations__path_cac = mock.Mock()
        configs._CurrencyAnalysisConfigurations__addConfiguration = mock.Mock(return_value={'result': True})
        handler = configs._CurrencyAnalysisConfigurations__far_addConfiguration
        self.assertFalse(handler('MAIN', 1, 'SMA20', configuration)['result'])
        configs._CurrencyAnalysisConfigurations__configurations = {}
        configs._CurrencyAnalysisConfigurations__path_cac.iterdir.return_value = [SimpleNamespace(name='sMa20.CAC')]
        self.assertFalse(handler('MAIN', 1, 'SMA20', configuration)['result'])
        configs._CurrencyAnalysisConfigurations__addConfiguration.assert_not_called()
        configs._CurrencyAnalysisConfigurations__path_cac.iterdir.return_value = []
        self.assertTrue(handler('MAIN', 1, 'SMA20', configuration)['result'])
        self.assertEqual(set(configs._CurrencyAnalysisConfigurations__addConfiguration.call_args.kwargs['configuration']), {0})


class PaperAccountSafetyTests(unittest.TestCase):
    def paper_accounts(self):
        from live.core.trading.accounts.accounts import Accounts
        role = Accounts.__new__(Accounts)
        role._Accounts__accounts = {}
        role._Accounts__virtualServer = SimpleNamespace(getAccount = mock.Mock(return_value = object()))
        role._Accounts__tradeConfigurations = SimpleNamespace(getConfiguration = mock.Mock(return_value = None))
        return role

    def account(self, virtual = True):
        return SimpleNamespace(isVirtual = lambda: virtual,
                               getPaperStrategyEvaluation = mock.Mock(return_value = {}),
                               getAccountDescription = mock.Mock(return_value = {
                                   'accountType': 'VIRTUAL' if virtual else 'ACTUAL', 'buid': None,
                                   'hashedPassword': b'NEVER-RETURN-THIS', 'status': 'ACTIVE', 'tradeStatus': False,
                                   'assets': {'USDT': {'crossWalletBalance': 100000, 'allocationRatio': 1.0}},
                                   'positions': {'BTCUSDT': {'tradeStatus': True, 'quantity': 0,
                                                            'tradeControlTracker': {'teff_model': {'counter': 1}}}}}))

    def testPaperDiagnosticRejectsUnknownAndRealBeforeReadingDescription(self):
        for identity, virtual in (('user_account', True), ('ATM_PAPER_01', False)):
            role = self.paper_accounts()
            account = self.account(virtual)
            role._Accounts__accounts[identity] = account
            self.assertEqual(role.getPaperTestStatus(symbols = ['BTCUSDT']),
                             {'result': False, 'message': 'PAPER_ACCOUNT_GUARD_REJECTED'})
            account.getAccountDescription.assert_not_called()

    def testPaperDiagnosticIsBoundedDetachedAndContainsNoPassword(self):
        role = self.paper_accounts()
        account = self.account()
        role._Accounts__accounts['ATM_PAPER_01'] = account
        result = role.getPaperTestStatus(symbols = ['BTCUSDT'])
        item = result['items'][0]
        self.assertTrue(item['virtualServerConfirmed'])
        self.assertNotIn('hashedPassword', str(result))
        self.assertNotIn('NEVER-RETURN-THIS', str(result))
        item['positions']['BTCUSDT']['decisionState']['teff_model']['counter'] = 2
        self.assertEqual(account.getAccountDescription.return_value['positions']['BTCUSDT']['tradeControlTracker']['teff_model']['counter'], 1)
        self.assertFalse(role.getPaperTestStatus(symbols = ['BTCUSDT'] * 51)['result'])
        self.assertFalse(role.getPaperTestStatus(code = 'user_account')['result'])

    def testPaperRuntimeGuardRequiresConfirmedVirtualServer(self):
        from paper_accounts import _status, PaperSafetyError
        role = self.paper_accounts()
        role._Accounts__accounts['ATM_PAPER_01'] = self.account()
        role._Accounts__virtualServer.getAccount.return_value = None
        client = SimpleNamespace(call = mock.Mock(return_value = {'result': True, 'accounts': role.getPaperTestStatus()}))
        with self.assertRaises(PaperSafetyError):
            _status(client, ())
        self.assertEqual(client.call.call_args.args, ('getPaperTestStatus',))

    def testMixedPaperObservationRequiresOptInWithoutReadingActualDescription(self):
        role = self.paper_accounts()
        names = ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')
        role._Accounts__accounts = {name: self.account() for name in names}
        actual = self.account(False)
        actual.getAccountDescription.side_effect = AssertionError('Actual description must never be read')
        role._Accounts__accounts['actual'] = actual
        self.assertFalse(role.getPaperTestStatus()['result'])
        result = role.getPaperTestStatus(symbols = ['BTCUSDT'], allowMixedReadOnly = True)
        self.assertTrue(result['result'])
        self.assertEqual({item['id'] for item in result['items']}, set(names))
        self.assertTrue(all(item['virtualServerConfirmed'] for item in result['items']))
        actual.getAccountDescription.assert_not_called()
        self.assertNotIn('actual', str(result))
        self.assertFalse(role.getPaperTestStatus(allowMixedReadOnly = 1)['result'])

    def testMixedPaperObservationRejectsCollisionsUnknownVirtualAndMissingServer(self):
        names = ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')
        for problem in ('collision', 'unknown_virtual', 'actual_paper', 'missing', 'server'):
            with self.subTest(problem = problem):
                role = self.paper_accounts()
                role._Accounts__accounts = {name: self.account() for name in names}
                if problem == 'collision':
                    role._Accounts__accounts['atm_paper_01'] = self.account(False)
                elif problem == 'unknown_virtual':
                    role._Accounts__accounts['other'] = self.account()
                elif problem == 'actual_paper':
                    role._Accounts__accounts[names[0]] = self.account(False)
                elif problem == 'missing':
                    role._Accounts__accounts.pop(names[0])
                else:
                    role._Accounts__virtualServer.getAccount.return_value = None
                self.assertFalse(role.getPaperTestStatus(allowMixedReadOnly = True)['result'])
                for account in role._Accounts__accounts.values():
                    account.getAccountDescription.assert_not_called()

    def testPaperDiagnosticHandlerPreservesRequesterAndExplicitFlagGuard(self):
        from live.core.trading.trade_manager import TradeManager
        role = TradeManager.__new__(TradeManager)
        role.ipcA = SimpleNamespace(requesterMatches = mock.Mock(return_value = True))
        role._TradeManager__accounts = SimpleNamespace(getPaperTestStatus = mock.Mock(
            return_value = {'result': True, 'items': []}))
        role._TradeManager__currencyAnalyses = SimpleNamespace(getPaperTestStatus = mock.Mock(return_value = []))
        role._TradeManager__currencyAnalysisConfigurations = SimpleNamespace(getCodes = lambda: [])
        role._TradeManager__tradeConfigurations = SimpleNamespace(exists = lambda name: False)
        handler = role._TradeManager__far_getPaperTestStatus
        self.assertFalse(handler('MAIN', allowMixedReadOnly = True)['result'])
        self.assertFalse(handler('live-gui/GUI', allowMixedReadOnly = 1)['result'])
        self.assertFalse(handler('live-gui/GUI', code = 'actual', allowMixedReadOnly = True)['result'])
        role._TradeManager__accounts.getPaperTestStatus.assert_not_called()
        self.assertTrue(handler('live-gui/GUI', allowMixedReadOnly = True)['result'])
        role._TradeManager__accounts.getPaperTestStatus.assert_called_once_with(
            code = None, symbols = None, allowMixedReadOnly = True)

    def testManualPaperTargetRequiresExactEnvironmentPairAndReadOnlyMode(self):
        from test_live_paper import manual_target, mixed_observation
        pair = {'ATM_PAPER_TARGET_PID': '123', 'ATM_PAPER_TARGET_CREATED': '456.5'}
        for mode in ('monitor', 'account_status'):
            self.assertEqual(manual_target(mode, pair), {'main': 123, 'created': 456.5, 'selection_count': 50})
            self.assertTrue(mixed_observation(mode, {'ATM_PAPER_ALLOW_MIXED_READ_ONLY': 'confirm'}))
        for mode in ('accounts', 'resume_accounts', 'history_switch', 'preflight', 'scale', 'status'):
            with self.assertRaises(ValueError):
                manual_target(mode, pair)
            with self.assertRaises(ValueError):
                mixed_observation(mode, {'ATM_PAPER_ALLOW_MIXED_READ_ONLY': 'confirm'})
        for values in ({'ATM_PAPER_TARGET_PID': '123'}, {'ATM_PAPER_TARGET_CREATED': '456.5'},
                       dict(pair, ATM_PAPER_TARGET_PID='0'), dict(pair, ATM_PAPER_TARGET_PID='１２３'),
                       dict(pair, ATM_PAPER_TARGET_CREATED='nan'), dict(pair, ATM_PAPER_TARGET_CREATED='-1')):
            with self.assertRaises(ValueError):
                manual_target('monitor', values)
        self.assertIsNone(manual_target('accounts', {}))
        self.assertFalse(mixed_observation('accounts', {}))

    def testReadOnlyPaperClientRejectsMutationsBeforeValidationOrDispatch(self):
        from test_live_paper import LiveClient
        client = LiveClient.__new__(LiveClient)
        client.read_only = True
        client.allow_mixed_read_only = True
        client.failed = False
        client.validate = mock.Mock()
        client.gui = mock.Mock()
        for function in ('setAnalyzerCount', 'addAccount', 'verifyPassword', 'transferBalance',
                         'updateAllocationRatio', 'updatePositionTraderParams',
                         'updatePositionTradeStatus', 'setAccountTradeStatus'):
            with self.assertRaises(ValueError):
                client._call(function)
        client.validate.assert_not_called()
        client.gui.sendFAR.assert_not_called()

    def testMixedObservationCannotEnterProvisioningOrPreflight(self):
        from paper_accounts import run_accounts, PaperSafetyError
        symbols = ['TEST' + str(index) + 'USDT' for index in range(50)]
        client = SimpleNamespace(call = mock.Mock())
        for mode in ('start', 'preflight', 'history_switch'):
            with mock.patch('paper_accounts.preflight_accounts') as preflight, \
                 mock.patch('paper_accounts._Vault') as vault:
                with self.assertRaises(PaperSafetyError):
                    run_accounts(client, mock.Mock(), symbols, mode, allow_mixed_read_only = True)
                preflight.assert_not_called()
                vault.assert_not_called()
        client.call.assert_not_called()

    def database(self, identity = 'ATM_PAPER_01', account_type = 'VIRTUAL', buid = None):
        import sqlite3
        connection = sqlite3.connect(':memory:')
        connection.execute('CREATE TABLE accountDescriptions (localID,accountType,buid,assetsTableName,positionsTableName,tradeLogsTableName)')
        connection.execute('INSERT INTO accountDescriptions VALUES (?,?,?,?,?,?)',
                           (identity, account_type, buid, 'aat_' + identity, 'apt_' + identity, 'atlt_' + identity))
        # The fixture is entirely in memory; no test directories or temporary files.
        connection.execute('CREATE TABLE apt_ATM_PAPER_01 (symbol,tradeStatus,quantity,currencyAnalysisCode,tradeConfigurationCode)')
        connection.execute('INSERT INTO apt_ATM_PAPER_01 VALUES (?,?,?,?,?)',
                           ('BTCUSDT', 1, 0.0, 'PAPER_BTCUSDT', 'PAPER_T01'))
        connection.commit()
        return connection

    def testPaperPreflightReadsStoredTypesAndPositionsUsingReadOnlyURI(self):
        from paper_accounts import preflight_accounts
        connection = self.database()
        with mock.patch('paper_accounts.Path.is_file', return_value = True), \
             mock.patch('paper_accounts.sqlite3.connect', return_value = connection) as connect:
            result = preflight_accounts('.', ['BTCUSDT'])
        self.assertTrue(result['databaseReadOnly'])
        self.assertIn('?mode=ro', connect.call_args.args[0])
        self.assertTrue(connect.call_args.kwargs['uri'])
        self.assertEqual(result['accounts'][0]['positions'][0]['tradeStatus'], 1)

    def testMixedDatabaseObservationNeverReadsActualUIDOrTables(self):
        from paper_accounts import _read_database, ACCOUNT_IDS
        connection = self.database()
        for name in ACCOUNT_IDS[1:]:
            connection.execute('INSERT INTO accountDescriptions VALUES (?,?,?,?,?,?)',
                               (name, 'VIRTUAL', None, 'aat_' + name, 'apt_' + name, 'atlt_' + name))
            connection.execute('CREATE TABLE apt_' + name + ' (symbol,tradeStatus,quantity,currencyAnalysisCode,tradeConfigurationCode)')
        connection.execute('INSERT INTO accountDescriptions VALUES (?,?,?,?,?,?)',
                           ('PRIVATE_REAL', 'ACTUAL', 123456789, 'private_assets', 'private_positions', 'private_logs'))
        connection.execute('ALTER TABLE accountDescriptions RENAME TO accountDescriptions_source')
        connection.execute('CREATE VIEW accountDescriptions AS SELECT localID,accountType, '
                           "CASE WHEN accountType='ACTUAL' THEN forbidden_actual_uid() ELSE buid END AS buid, "
                           'assetsTableName,positionsTableName,tradeLogsTableName FROM accountDescriptions_source')
        forbidden = mock.Mock(side_effect = AssertionError('Actual UID must not be read'))
        connection.create_function('forbidden_actual_uid', 0, forbidden)
        connection.commit()
        with mock.patch('paper_accounts.Path.is_file', return_value = True), \
             mock.patch('paper_accounts.sqlite3.connect', return_value = connection):
            result = _read_database('.', allow_mixed_read_only = True)
        self.assertEqual({item['id'] for item in result['accounts']}, set(ACCOUNT_IDS))
        forbidden.assert_not_called()
        for value in ('PRIVATE_REAL', '123456789', 'private_assets'):
            self.assertNotIn(value, str(result))

    def testMixedAccountStatusIsExplicitAndSkipsStrictPreflightOnlyForObservation(self):
        from paper_accounts import run_accounts, _status, ACCOUNT_IDS, PaperSafetyError
        symbols = ['TEST' + str(index) + 'USDT' for index in range(50)]
        expected = {'result': True, 'runtime': {}, 'storage': {}}
        with mock.patch('paper_accounts.preflight_accounts') as preflight, \
             mock.patch('paper_accounts.evidence', return_value = expected) as evidence, \
             mock.patch('paper_accounts._Vault') as vault:
            self.assertEqual(run_accounts(SimpleNamespace(), mock.Mock(), symbols, 'status',
                                           allow_mixed_read_only = True), expected)
        preflight.assert_not_called()
        vault.assert_not_called()
        self.assertIs(evidence.call_args.kwargs['allow_mixed_read_only'], True)
        items = [{'id': name, 'virtual': True, 'virtualServerConfirmed': True, 'status': 'ACTIVE',
                  'tradeStatus': False, 'enabledOutsideSelection': 0} for name in ACCOUNT_IDS]
        client = SimpleNamespace(call = mock.Mock(return_value = {'result': True,
                                  'accounts': {'result': True, 'items': items}}))
        _status(client, symbols, allow_mixed_read_only = True)
        self.assertIs(client.call.call_args.kwargs['allowMixedReadOnly'], True)
        client.call.return_value['accounts']['items'] = items[:-1]
        with self.assertRaises(PaperSafetyError):
            _status(client, symbols, allow_mixed_read_only = True)

    def testMixedMonitorRequiresThreeUniqueVerifiedVirtualAccounts(self):
        from test_live_paper import monitor_sample
        from paper_accounts import ACCOUNT_IDS
        items = [{'id': name, 'virtual': True, 'virtualServerConfirmed': True,
                  'positions': {}} for name in ACCOUNT_IDS]
        for invalid in (items[:-1], items + [items[0]],
                        [dict(items[0], virtualServerConfirmed=False), *items[1:]],
                        [dict(items[0], id='actual'), *items[1:]]):
            client = SimpleNamespace(log_size = 0, call = mock.Mock(return_value = {
                'result': True, 'accounts': {'result': True, 'items': invalid}}))
            with self.assertRaises(RuntimeError):
                monitor_sample(client, [], {}, allow_mixed_read_only = True)
            self.assertIs(client.call.call_args.kwargs['allowMixedReadOnly'], True)

    def testPaperPreflightRejectsRealUnknownAndUnselectedStoredTrading(self):
        from paper_accounts import preflight_accounts, PaperSafetyError
        for identity, kind, buid, selected in (
                ('ATM_PAPER_01', 'ACTUAL', 123, ['BTCUSDT']),
                ('user_account', 'VIRTUAL', None, ['BTCUSDT']),
                ('ATM_PAPER_01', 'VIRTUAL', None, ['ETHUSDT'])):
            connection = self.database(identity, kind, buid)
            with mock.patch('paper_accounts.Path.is_file', return_value = True), \
                 mock.patch('paper_accounts.sqlite3.connect', return_value = connection):
                with self.assertRaises(PaperSafetyError):
                    preflight_accounts('.', selected)

    def testPaperPreflightModeHasNoIPCOrPasswordVaultAccess(self):
        from paper_accounts import run_accounts
        symbols = ['TEST' + str(index) + 'USDT' for index in range(50)]
        client = SimpleNamespace(call = mock.Mock())
        emit = mock.Mock()
        expected = {'result': True, 'accounts': [], 'databaseReadOnly': True}
        with mock.patch('paper_accounts.preflight_accounts', return_value = expected), \
             mock.patch('paper_accounts._Vault') as vault:
            self.assertEqual(run_accounts(client, emit, symbols, 'preflight'), expected)
        client.call.assert_not_called()
        vault.assert_not_called()

    def testPaperStartRejectedDiagnosticNeverCallsAccountMutation(self):
        from paper_accounts import run_accounts, PaperSafetyError
        symbols = ['TEST' + str(index) + 'USDT' for index in range(50)]
        client = SimpleNamespace(call = mock.Mock(return_value = {'result': False, 'message': 'PAPER_ACCOUNT_GUARD_REJECTED'}))
        with mock.patch('paper_accounts.preflight_accounts', return_value = {'result': True}), \
             mock.patch('paper_accounts._Vault') as vault:
            with self.assertRaises(PaperSafetyError):
                run_accounts(client, mock.Mock(), symbols, 'start', log_dir = '.')
        self.assertEqual(client.call.call_count, 1)
        self.assertEqual(client.call.call_args.args, ('getPaperTestStatus',))
        vault.assert_not_called()

    def testPaperKnownFillEvidenceExcludesUnknownQuantityChanges(self):
        from paper_accounts import _fill_evidence
        log = {'timestamp': 1, 'logicSource': 'ENTRY', 'requestComplete': True,
               'side': 'BUY', 'quantity': 1.0, 'price': 100.0}
        self.assertTrue(_fill_evidence(1, log)['confirmedExecution'])
        self.assertFalse(_fill_evidence(2, dict(log, logicSource = 'UNKNOWN'))['confirmedExecution'])
        self.assertFalse(_fill_evidence(3, dict(log, price = None))['confirmedExecution'])

    def testPaperStrategiesPreserveStandardConfigurationRoundTrip(self):
        import json
        from paper_accounts import trade_configurations
        from live.core.trading.trade_configurations import TradeConfigurations
        from common.trade_strat.configuration import copyStrategySettings
        configs = TradeConfigurations.__new__(TradeConfigurations)
        expected = trade_configurations()
        configs._TradeConfigurations__configurations = json.loads(json.dumps(expected))
        for code, configuration in expected.items():
            self.assertEqual(configs.getConfiguration(code), configuration)
            self.assertEqual(copyStrategySettings(configuration), copyStrategySettings(configs.getConfiguration(code)))
