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
