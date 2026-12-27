"""Permanent offline coverage of batch submission and saved-result comparison."""
import asyncio
import copy
import io
import json
import queue
import threading
import unittest
from pathlib import Path
from unittest import mock

from research.core.cli.commands import ResearchCommands
from research.core.cli.result_analysis import analyze, comparisonKey, rank
from research.core.cli.result_view import resultPage
from research.core.cli.strategy_batch import validate


_PROJECT = Path(__file__).resolve().parents[2]


def baseSimulation():
    return json.loads((_PROJECT / 'scripts/research/simulation/example.json').read_text(encoding = 'utf-8'))


def batchInput():
    return {'batchCode': 'SEARCH', 'baseSimulation': baseSimulation(),
            'strategies': [{'name': 'momentum', 'tradeConfigurationCode': 'PASSIVE',
                            'strategyType': 'CUSTOM', 'strategyParams': {'threshold': .1, 'nested': {'weights': [1, 2]}},
                            'parameterGrid': {'threshold': [.1, .2]}}]}


def savedResult(final = 110):
    base = baseSimulation()
    base['assets']['USDT']['initialWalletBalance'] = 100
    base.update(simulationSummary = {'USDT': {'walletBalance_final': final}},
                tradeLogs = [
                    {'timestamp': 1, 'positionSymbol': 'BTCUSDT', 'logicSource': 'ENTRY', 'side': 'BUY',
                     'quantity': 1, 'profit': 0, 'tradingFee': 1, 'walletBalance': 99, 'totalQuantity': 1},
                    {'timestamp': 2, 'positionSymbol': 'BTCUSDT', 'logicSource': 'CLEAR', 'side': 'SELL',
                     'quantity': .5, 'profit': -10, 'tradingFee': 1, 'walletBalance': 88, 'totalQuantity': .5},
                    {'timestamp': 4, 'positionSymbol': 'BTCUSDT', 'logicSource': 'EXIT', 'side': 'SELL',
                     'quantity': .5, 'profit': 23, 'tradingFee': 1, 'walletBalance': 110, 'totalQuantity': 0}],
                periodicReports = {1: {'USDT': {'marginBalance_close': 120, 'marginBalance_min': 40, 'marginBalance_max': 130}},
                                   2: {'USDT': {'marginBalance_close': 90, 'marginBalance_min': 60, 'marginBalance_max': 140}}})
    return base


class BatchValidationTests(unittest.TestCase):
    def testNamedGridCopiesEveryRunAndLeavesInputUntouched(self):
        source = batchInput()
        before = copy.deepcopy(source)
        with mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            result = validate(source)
        self.assertEqual(source, before)
        first, second = result['runs']
        self.assertEqual(first['simulationCode'], 'SEARCH_momentum_001')
        self.assertEqual(second['simulationCode'], 'SEARCH_momentum_002')
        self.assertEqual(first['simulationRange'], second['simulationRange'])
        self.assertEqual(first['tradeConfigurations']['PASSIVE']['strategyType'], 'custom')
        self.assertNotIn('teff_functionParams', first['tradeConfigurations']['PASSIVE'])
        self.assertEqual(second['tradeConfigurations']['PASSIVE']['strategyParams']['threshold'], .2)
        first['tradeConfigurations']['PASSIVE']['strategyParams']['nested']['weights'][0] = 999
        self.assertEqual(second['tradeConfigurations']['PASSIVE']['strategyParams']['nested']['weights'], [1, 2])
        first['assets']['USDT']['_positionSymbols'].clear()
        self.assertTrue(second['assets']['USDT']['_positionSymbols'])

    def testTEFGridUsesExistingDescriptorValidation(self):
        source = batchInput()
        source['strategies'] = [{'name': 'tef', 'tradeConfigurationCode': 'PASSIVE', 'strategyType': 'tef',
                                 'teff_functionType': 'SPDDEFAULT', 'teff_functionParams': [0, 1, 1, 0, 1, 1],
                                 'parameterGrid': {'0': [0, 1]}}]
        result = validate(source)
        self.assertEqual([run['tradeConfigurations']['PASSIVE']['teff_functionParams'][0] for run in result['runs']], [0, 1])
        source['strategies'][0]['parameterGrid'] = {'99': [0]}
        with self.assertRaisesRegex(ValueError, 'parameterGrid'):
            validate(source)

    def testCartesianProductAndMultipleStrategiesRemainSeparate(self):
        source = batchInput()
        entry = source['strategies'][0]
        entry['strategyParams']['lookback'] = 2
        entry['parameterGrid']['lookback'] = [2, 3]
        other = copy.deepcopy(entry)
        other.update(name = 'other', strategyType = 'OTHER', parameterGrid = {})
        source['strategies'].append(other)
        with mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            result = validate(source)
        self.assertEqual(len(result['runs']), 5)
        self.assertEqual(result['runs'][-1]['tradeConfigurations']['PASSIVE']['strategyType'], 'other')

    def testRejectsDuplicateSettingsNamesValuesAndInvalidGridReferences(self):
        for change, error in (
                (lambda source: source['strategies'][0]['parameterGrid'].update(threshold = [.1, .1]), 'duplicate'),
                (lambda source: source['strategies'].append(copy.deepcopy(source['strategies'][0])), 'duplicate'),
                (lambda source: source['strategies'].append(dict(copy.deepcopy(source['strategies'][0]), name = 'same')), 'duplicate'),
                (lambda source: source['strategies'][0]['parameterGrid'].update(threshold = []), 'at least one'),
                (lambda source: source['strategies'][0].update(tradeConfigurationCode = 'MISSING'), 'reference'),
                (lambda source: source['strategies'][0]['parameterGrid'].update(unknown = [1]), 'reference')):
            source = batchInput()
            change(source)
            with self.subTest(error = error), mock.patch('common.trade_strat.strategy_loader.getStrategy'):
                with self.assertRaisesRegex(ValueError, error):
                    validate(source)

    def testLargeAxesAndMoreThanEightDimensionsProduceIndependentLazyRuns(self):
        source = batchInput()
        entry = source['strategies'][0]
        entry['strategyParams'] = {str(index): 0 for index in range(9)}
        entry['parameterGrid'] = {str(index): [0, 1] for index in range(9)}
        with mock.patch('common.trade_strat.strategy_loader.getStrategy') as loader:
            result = validate(source)
        runs = result['runs']
        self.assertEqual(len(runs), 512)
        self.assertEqual(loader.call_count, 512)
        self.assertNotIsInstance(runs, list)
        self.assertEqual(runs[0]['tradeConfigurations']['PASSIVE']['strategyParams'], {str(index): 0 for index in range(9)})
        self.assertEqual(runs[-1]['tradeConfigurations']['PASSIVE']['strategyParams'], {str(index): 1 for index in range(9)})
        self.assertEqual(runs[1]['tradeConfigurations']['PASSIVE']['strategyParams']['8'], 1)
        source['strategies'][0]['parameterGrid']['0'][0] = 999
        first = runs[0]
        first['tradeConfigurations']['PASSIVE']['strategyParams']['0'] = 999
        self.assertEqual(runs[0]['tradeConfigurations']['PASSIVE']['strategyParams']['0'], 0)
        self.assertEqual(runs.codeRanges(), [{'first': 'SEARCH_momentum_001', 'last': 'SEARCH_momentum_512', 'count': 512}])
        source = batchInput()
        source['strategies'][0]['parameterGrid']['threshold'] = list(range(101))
        with mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            runs = validate(source)['runs']
        self.assertEqual(len(runs), 101)
        self.assertEqual(runs[-1]['tradeConfigurations']['PASSIVE']['strategyParams']['threshold'], 100)

    def testMoreThanOneHundredEntriesAreValidatedWithoutExpandingTheirRuns(self):
        source = batchInput()
        source['strategies'] = [dict(source['strategies'][0], name='s'+str(index),
                                     strategyParams={'threshold': index}, parameterGrid={}) for index in range(101)]
        with mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            runs = validate(source)['runs']
        self.assertEqual(len(runs), 101)
        self.assertEqual(runs[-1]['simulationCode'], 'SEARCH_s100_001')
        self.assertEqual(runs[-1]['tradeConfigurations']['PASSIVE']['strategyParams'], {'threshold': 100})

    def testOverlappingParameterDomainsRejectDuplicatesAcrossDifferentlyNamedGrids(self):
        source = batchInput()
        other = copy.deepcopy(source['strategies'][0])
        other.update(name='other', parameterGrid={'threshold': [.2, .3]})
        source['strategies'].append(other)
        with mock.patch('common.trade_strat.strategy_loader.getStrategy') as loader:
            with self.assertRaisesRegex(ValueError, 'duplicate strategy/parameter'):
                validate(source)
        loader.assert_not_called()
        other['parameterGrid']['threshold'] = [.3, .4]
        with mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            self.assertEqual(len(validate(source)['runs']), 4)

    def testRejectsInvalidLastVariantWithoutMutatingOrSubmitting(self):
        source = batchInput()
        source['strategies'][0]['parameterGrid']['threshold'] = [.1, float('nan')]
        with self.assertRaises(ValueError):
            validate(source)
        source = batchInput()
        source['baseSimulation']['positions']['BTCUSDT']['leverage'] = 2
        with mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            with self.assertRaisesRegex(ValueError, 'leverage'):
                validate(source)


class ResultAnalysisTests(unittest.TestCase):
    def testExampleBatchReplaysSameCandlesThroughBothStrategies(self):
        from research.core.simulation.simulation import Simulation
        from research.core.simulation.results.result_store import readResult, writeResult
        from test_simulation_paths import _MemoryIPC, _rows, _complete, _BEGIN
        path = _PROJECT / 'scripts/research/simulation/example_batch.json'
        source = json.loads(path.read_text(encoding = 'utf-8'))
        runs = validate(source)['runs']
        self.assertEqual(len(runs), 4)
        records = {}
        candles = _rows(1440)
        # A repeated series with both small and large changes exercises all grid values.
        for index, row in enumerate(candles['kline']):
            scale = 1.04 if (index // 10) % 2 else 1.0
            candles['kline'][index] = tuple(value * scale if n in (2, 3, 4, 5, 8, 10) else value
                                            for n, value in enumerate(row))
        for params in runs:
            ipc = _MemoryIPC(candles)
            instance = Simulation(path_project = str(_PROJECT), simulatorIndex = 0,
                                  ipcA = ipc, creationTime = _BEGIN, **params)
            instance.start()
            ipc.respond()
            _complete(instance, ipc)
            result, = [data for _, method, data in ipc.requests if method == 'saveSimulationData']
            code = result['simulationCode']
            self.assertEqual(result['tradeConfigurations'], params['tradeConfigurations'])
            self.assertGreater(len(result['tradeLogs']), 0, code)
            with io.BytesIO() as stream:
                writeResult(stream, code, result)
                stream.seek(0)
                records[code] = resultPage(readResult(stream)['result'], 'analysis', 0, 20)
        self.assertEqual({row['simulationCode'] for row in rank(records)}, set(records))

    def testActualSimulationRecordsSurviveBinaryRoundTripAndRanking(self):
        from research.core.simulation import simulation
        from research.core.simulation.results.result_store import readResult, writeResult
        from test_simulation_paths import _fixture, _complete
        instance, ipc, _, _ = _fixture(simulation, ticks = 240)
        _complete(instance, ipc)
        result, = [params for _, method, params in ipc.requests if method == 'saveSimulationData']
        with io.BytesIO() as stream:
            writeResult(stream, result['simulationCode'], result)
            stream.seek(0)
            page = resultPage(readResult(stream)['result'], 'analysis', 0, 20)
        row, = page['items']
        self.assertGreater(row['fillCount'], 0)
        self.assertEqual(row['fillCount'], len(result['tradeLogs']))
        self.assertEqual(row['finalWalletBalance'], result['simulationSummary']['USDT']['walletBalance_final'])
        self.assertEqual(row['asset'], 'USDT')
        self.assertAlmostEqual(row['netRealizedProfit'], row['finalWalletBalance'] - row['initialWalletBalance'], places = 5)
        self.assertEqual(page['comparisonKey'], comparisonKey(result))

    def testMetricsDistinguishFillWalletAndPeriodicMarginStatistics(self):
        row = analyze(savedResult())[0]
        self.assertAlmostEqual(row['walletReturnPercent'], 10)
        self.assertAlmostEqual(row['tradeEventWalletMaxDrawdownPercent'], 12)
        self.assertAlmostEqual(row['periodicCloseMarginMaxDrawdownPercent'], 25)
        self.assertEqual(row['fillCount'], 3)
        self.assertEqual(row['entryFillCount'], 1)
        self.assertEqual(row['positiveProfitFillPercent'], 50)
        self.assertEqual(row['netRealizedProfit'], 10)
        self.assertEqual(row['realizedProfitFactor'], 2.3)
        self.assertEqual(row['completedPositionCycles'], 1)
        self.assertEqual(row['averageCompletedHoldingSeconds'], 3)
        self.assertEqual(row['openPositionCount'], 0)

    def testNoTradesZeroInvestmentAndUndefinedRatios(self):
        result = savedResult(100)
        result.update(tradeLogs = [], periodicReports = {})
        row = analyze(result)[0]
        self.assertEqual(row['walletReturnPercent'], 0)
        self.assertEqual(row['tradeEventWalletMaxDrawdownPercent'], 0)
        self.assertIsNone(row['periodicCloseMarginMaxDrawdownPercent'])
        self.assertIsNone(row['positiveProfitFillPercent'])
        self.assertIsNone(row['realizedProfitFactor'])
        result['assets']['USDT']['initialWalletBalance'] = 0
        self.assertIsNone(analyze(result)[0]['walletReturnPercent'])
        with self.assertRaisesRegex(ValueError, 'positive initial'):
            rank({'a': resultPage(result, 'analysis', 0, 20), 'b': resultPage(result, 'analysis', 0, 20)})

    def testReversalClosesCycleAndStartsSeparateOpenCycle(self):
        result = savedResult()
        result['tradeLogs'][1]['totalQuantity'] = -1
        result['tradeLogs'].pop()
        row = analyze(result)[0]
        self.assertEqual(row['completedPositionCycles'], 1)
        self.assertEqual(row['averageCompletedHoldingSeconds'], 1)
        self.assertEqual(row['openPositionCount'], 1)

    def testRankTiesAndComparabilityIgnoreOnlyStrategySettings(self):
        first, second = savedResult(), savedResult(120)
        second['tradeConfigurations']['PASSIVE'].update(strategyType = 'CUSTOM', strategyParams = {'threshold': 3})
        second['tradeConfigurations']['PASSIVE'].pop('teff_functionParams')
        self.assertEqual(comparisonKey(first), comparisonKey(second))
        pages = {'a': resultPage(first, 'analysis', 0, 20), 'b': resultPage(second, 'analysis', 0, 20),
                 'c': resultPage(second, 'analysis', 0, 20)}
        ranked = rank(pages)
        self.assertEqual([(row['simulationCode'], row['rank']) for row in ranked], [('b', 1), ('c', 1), ('a', 3)])
        for change in (lambda result: result.update(simulationRange = [1, 2]),
                       lambda result: result.update(considerSlippage = not result['considerSlippage']),
                       lambda result: result['positions']['BTCUSDT'].update(leverage = 10),
                       lambda result: result['tradeConfigurations']['PASSIVE'].update(orderOffset = .5),
                       lambda result: result['currencyAnalysisConfigurations']['SMA20']['0'].update(SMA_0_NSamples = 100)):
            other = savedResult()
            change(other)
            with self.assertRaisesRegex(ValueError, 'not comparable'):
                rank({'a': pages['a'], 'other': resultPage(other, 'analysis', 0, 20)})

    def testAnalysisPagesBoundOutputAndRejectMissingNonfiniteOrUnorderedData(self):
        page = resultPage(savedResult(), 'analysis', 0, 1)
        self.assertEqual(page['total'], 1)
        self.assertIsNone(page['nextOffset'])
        self.assertIn('No full equity MDD', page['basis'])
        for mutate in (lambda result: result['tradeLogs'].reverse(),
                       lambda result: result['simulationSummary']['USDT'].update(walletBalance_final = float('inf')),
                       lambda result: result['tradeLogs'][0].update(profit = True)):
            result = savedResult()
            mutate(result)
            with self.assertRaises(ValueError):
                analyze(result)

    def testComparisonRanksMoreThanTwentyResultsWithoutChangingScoreSemantics(self):
        pages = {'s'+str(index): resultPage(savedResult(100+index), 'analysis', 0, 20) for index in range(31)}
        ranked = rank(pages)
        self.assertEqual(len(ranked), 31)
        self.assertEqual(ranked[0]['simulationCode'], 's30')
        self.assertEqual(ranked[-1]['simulationCode'], 's0')
        self.assertEqual([row['rank'] for row in ranked], list(range(1, 32)))

    def testExistingBinaryEnvelopeFeedsTheSameAnalysisWithoutDatabase(self):
        from research.core.simulation.results.result_store import ResultStore, writeResult
        stream = io.BytesIO()
        writeResult(stream, 'saved', savedResult())
        path = mock.Mock()
        path.open.side_effect = lambda mode: io.BytesIO(stream.getvalue())
        store = ResultStore.__new__(ResultStore)
        store.resultPath = mock.Mock(return_value = path)
        page = store.page('saved', 'analysis', 0, 20)
        self.assertAlmostEqual(page['items'][0]['walletReturnPercent'], 10)
        with self.assertRaises(KeyError):
            store.page('another', 'analysis', 0, 20)


class BatchCommandTests(unittest.TestCase):
    def console(self):
        console = mock.Mock()
        console._closed = threading.Event()
        console._shutdownRequested = threading.Event()
        console._commands = queue.Queue()
        return console

    def prepared(self, command):
        with mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            params = validate(batchInput())
        token = object()
        command._launches[token] = ('batch', params)
        command.dispatchLaunch(token)
        return params

    def testOneOutstandingSubmissionAndDisabledSimulatorGuidance(self):
        console = self.console()
        command = ResearchCommands(console)
        params = self.prepared(command)
        console.request.assert_not_called()
        command.process(0)
        self.assertEqual(console.request.call_count, 1)
        command.process(1)
        self.assertEqual(console.request.call_count, 1)
        callback = console.request.call_args.args[3]
        callback({'responseOn': 'ADDREQUEST', 'result': True, 'simulationCode': params['runs'][0]['simulationCode'],
                  'active': False, 'simulator': 'SIMULATOR2'})
        self.assertIn('simulator enable 2', console.notify.call_args.args[0])
        command.process(2)
        self.assertEqual(console.request.call_count, 2)
        console.request.call_args.args[3]({'responseOn': 'ADDREQUEST', 'result': True,
                                        'simulationCode': params['runs'][1]['simulationCode'], 'active': True})
        command.process(3)
        self.assertTrue(command._batch['finished'])
        self.assertEqual(len(command._batch['accepted']), 2)

    def testRejectUnknownOutcomeAndShutdownNeverSendRemainingVariants(self):
        for reply in ({'responseOn': 'ADDREQUEST', 'result': False}, None,
                      {'responseOn': 'ADDREQUEST', 'result': True, 'simulationCode': 'wrong'}):
            console = self.console()
            command = ResearchCommands(console)
            self.prepared(command)
            command.process(0)
            console.request.call_args.args[3](reply)
            command.process(1)
            self.assertEqual(console.request.call_count, 1)
            self.assertTrue(command._batch['finished'])
        console = self.console()
        command = ResearchCommands(console)
        self.prepared(command)
        console._shutdownRequested.set()
        command.process(0)
        console.request.assert_not_called()

    def testBatchFileReadAndCancelNeverSubmit(self):
        console = self.console()
        command = ResearchCommands(console)
        async def cancel(label, **kwargs):
            return 'no'
        with mock.patch('research.core.cli.commands.readInput', return_value = batchInput()) as reader, \
             mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            self.assertTrue(asyncio.run(command.readCommand('simulation batch start --file "batch.json"', cancel)))
        reader.assert_called_once_with(console.pathProject, 'simulation', 'batch.json')
        self.assertTrue(console._commands.empty())
        console.request.assert_not_called()

    def testLargeBatchConfirmationShowsCodeRangesAndSubmitsOneVariantPerReply(self):
        console = self.console()
        command = ResearchCommands(console)
        source = batchInput()
        source['strategies'][0]['parameterGrid']['threshold'] = list(range(105))
        async def confirm(label, **kwargs):
            return 'yes'
        with mock.patch('research.core.cli.commands.readInput', return_value=source), \
             mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            self.assertTrue(asyncio.run(command.readCommand('simulation batch start --file batch.json', confirm)))
        shown = console.show.call_args.args[0]
        self.assertEqual(shown['runCount'], 105)
        self.assertEqual(shown['simulationCodeRanges'][0]['last'], 'SEARCH_momentum_105')
        token = console._commands.get_nowait()[1]
        command.dispatchLaunch(token)
        for index in range(105):
            command.process(index)
            self.assertEqual(console.request.call_count, index+1)
            params = console.request.call_args.args[2]
            self.assertEqual(params['simulationCode'], f'SEARCH_momentum_{index+1:03}')
            command.process(index)
            self.assertEqual(console.request.call_count, index+1)
            console.request.call_args.args[3]({'responseOn': 'ADDREQUEST', 'result': True,
                                               'simulationCode': params['simulationCode'], 'active': True})
        command.process(106)
        self.assertTrue(command._batch['finished'])
        self.assertEqual(len(command._batch['accepted']), 105)

    def testInvalidFinalVariantIsRejectedBeforeConfirmationOrAnyDispatch(self):
        console = self.console()
        command = ResearchCommands(console)
        source = batchInput()
        source['strategies'] = [{'name': 'tef', 'tradeConfigurationCode': 'PASSIVE', 'strategyType': 'tef',
                                 'teff_functionType': 'SPDDEFAULT', 'teff_functionParams': [0, 1, 1, 0, 1, 1],
                                 'parameterGrid': {'0': [0, .5, 2]}}]
        ask = mock.AsyncMock(return_value='yes')
        with mock.patch('research.core.cli.commands.readInput', return_value=source):
            self.assertTrue(asyncio.run(command.readCommand('simulation batch start --file batch.json', ask)))
        ask.assert_not_called()
        console.request.assert_not_called()
        self.assertTrue(console._commands.empty())
        self.assertEqual(command._launches, {})
        self.assertIn('descriptor range', console.notify.call_args.args[0])

    def testComparisonFetchesMoreThanTwentyResultsSequentially(self):
        console = self.console()
        command = ResearchCommands(console)
        codes = ['s'+str(index) for index in range(25)]
        command.execute('simulation', ['compare', *codes])
        for index, code in enumerate(codes):
            self.assertEqual(console.request.call_count, index+1)
            self.assertEqual(console.request.call_args.args[2],
                             {'simulationCode': code, 'dataName': 'analysis', 'offset': 0, 'limit': 20})
            if index < len(codes)-1:
                console.show.assert_not_called()
            console.request.call_args.args[3](resultPage(savedResult(100+index), 'analysis', 0, 20))
        self.assertEqual(len(console.show.call_args.args[0]['items']), 25)
        self.assertEqual(console.show.call_args.args[0]['items'][0]['simulationCode'], 's24')

    def testComparisonReadsAllAssetPagesWithTheExistingTwentyItemPacketLimit(self):
        console = self.console()
        command = ResearchCommands(console)
        command.execute('simulation', ['compare', 'a', 'b'])
        row = analyze(savedResult())[0]
        rows = [dict(row, asset='ASSET'+str(index)) for index in range(25)]
        for code in ('a', 'b'):
            for offset in (0, 20):
                self.assertEqual(console.request.call_args.args[2],
                                 {'simulationCode': code, 'dataName': 'analysis', 'offset': offset, 'limit': 20})
                console.request.call_args.args[3]({'result': True, 'view': 'analysis', 'offset': offset,
                    'items': rows[offset:offset+20], 'total': 25, 'nextOffset': 20 if offset == 0 else None,
                    'comparisonKey': 'same', 'basis': 'test'})
        self.assertEqual(console.request.call_count, 4)
        ranked = console.show.call_args.args[0]['items']
        self.assertEqual(len(ranked), 50)
        self.assertEqual({item['asset'] for item in ranked}, {'ASSET'+str(index) for index in range(25)})

    def testCompareSequentiallyAndDoesNotRankUnavailableOrMismatchedResults(self):
        console = self.console()
        command = ResearchCommands(console)
        self.assertTrue(command.execute('simulation', ['compare', 'first', 'second']))
        self.assertEqual(console.request.call_count, 1)
        console.request.call_args.args[3](resultPage(savedResult(), 'analysis', 0, 20))
        self.assertEqual(console.request.call_count, 2)
        console.request.call_args.args[3](resultPage(savedResult(120), 'analysis', 0, 20))
        self.assertEqual(console.show.call_args.args[0]['items'][0]['simulationCode'], 'second')
        console.reset_mock()
        command.execute('simulation', ['compare', 'first', 'second'])
        console.request.call_args.args[3](None)
        self.assertEqual(console.request.call_count, 1)
        console.show.assert_not_called()
