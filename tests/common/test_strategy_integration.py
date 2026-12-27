"""Compare the original and current TEF decision paths without running a core."""
from collections import deque
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import mean, median
from types import ModuleType, SimpleNamespace
from unittest import mock
import os
import gc
import math
import subprocess
import time
import unittest

from live.core.trading.accounts import account
from research.core.simulation import simulation
from common.trade_strat.strategy import TradeHandler, TradingStrategy


ROOT = Path(__file__).resolve().parents[2]
BASELINE = 'baadef30658dc813270ab423e030123d4f96f95a'
SYMBOL = 'BTCUSDT'


class Output:
    def __init__(self):
        self.errors = []

    def log(self, **event):
        if event['logType'] == 'Error':
            self.errors.append(event['message'])

    def sendPRDEDIT(self, **event):
        pass

    sendFAR = queueWrite = sendPRDEDIT


def original(module, revision = BASELINE):
    path = Path(module.__file__).relative_to(ROOT)
    source = subprocess.check_output(['git', '--no-replace-objects', 'show', revision + ':' + path.as_posix()], cwd = ROOT)
    baseline = ModuleType('original_' + module.__name__)
    baseline.__file__ = module.__file__
    exec(compile(source, str(path), 'exec'), baseline.__dict__)
    return baseline


def decision(module, timestamp, quantity = 1, direction = 'BOTH', stopped = None, swing = 1, expired = False,
             model = 'SPDDEFAULT', paper_diagnostic = False):
    """Use a real built-in TEF model and stop at the in-memory handler queue."""
    output = Output()
    tc = {'orderType': 'ADAPTIVE', 'orderOffset': 0.01, 'leverage': 2,
          'direction': direction, 'postStopLossReentry': False,
          'teff_functionType': model, 'teff_functionParams': (0, 1, 1, 0, 1, 1)}
    configuration = {'TEST': tc}
    analysis = {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': 100.0,
                '0_SWING_0_LSPRICE': 110.0 if swing == 1 else 90.0, '0_SWING_0_LSTYPE': swing}
    if model == 'MMACDDEFAULT':
        tc['teff_functionParams'] = (1, 1, 0, 1, 1, 0.1)
        analysis['0_MMACD_MSDELTAABSMAREL'] = {None: None, 0: 0.5, 1: -0.5}[swing]
    assets = {'USDT': {'availableBalance': 200, 'walletBalance': 500}}
    tracker = {'teff_model': {}, 'slExited': stopped}
    queue = deque()
    position = {'quantity': quantity, 'quoteAsset': 'USDT', 'entryPrice': 99 if quantity else None,
                'currentPrice': 150 if expired else 100.0, 'tradeStatus': True, 'reduceOnly': False,
                'tradeConfigurationCode': 'TEST', 'tradeControlTracker': tracker,
                '_tradeHandlers': queue, '_orderCreationRequest': None, '_tradeHandlers_genCounter': 0}
    positions = {SYMBOL: position}
    if hasattr(module, 'Account'):
        live = module.Account.__new__(module.Account)
        live._Account__assets = assets
        live._Account__positions = positions
        live._Account__tradeConfigurations_loaded = configuration
        live._Account__tradeStatus = True
        live._Account__localID = 'offline'
        if paper_diagnostic:
            live._Account__accountType = module.ACCOUNT_TYPE_VIRTUAL
            live._Account__localID = 'ATM_PAPER_03'
        live._Account__logger = output.log
        live._Account__ipcA = live._Account__accountStorage = output
        evaluate = live._Account__handleAnalysisResult
        args = SYMBOL, analysis
    else:
        research = module.Simulation.__new__(module.Simulation)
        position['GR'] = (timestamp, timestamp)
        research._Simulation__assets = assets
        research._Simulation__positions = positions
        research._Simulation__positions_def = {SYMBOL: {'quoteAsset': 'USDT', 'precisions': {'price': 2, 'quantity': 3},
                                                         'tradeConfigurationCode': 'TEST'}}
        research._Simulation__tradeConfigurations = configuration
        research._Simulation__orders = {}
        research._Simulation__simulationCode = 'offline'
        research.simulatorIndex = 0
        evaluate = research._Simulation__handleAnalysisResults
        args = timestamp, {SYMBOL: analysis}
    return evaluate, args, queue, tracker, output


class StrategyIntegrationTests(unittest.TestCase):
    def testZilThreeAccountPriceExpiryAndInBandTiming(self):
        import json
        from live.core import paper_timing

        opened, symbol = 1798334580, 'ZILUSDT'
        with mock.patch.dict(paper_timing._received, clear=True), \
             mock.patch.dict(paper_timing._queued, clear=True), \
             mock.patch.dict(paper_timing._rounds, clear=True), \
             mock.patch.dict(paper_timing._omissions, clear=True), \
             mock.patch.object(account.time, 'time', return_value=opened+60.95104):
            for price, expired in ((.0009937, True), (.0010003, False)):
                for index in range(1, 4):
                    evaluate, args, _, _, output = decision(account, opened, paper_diagnostic=True)
                    worker, analysis = evaluate.__self__, args[1]
                    local_id = 'ATM_PAPER_0'+str(index)
                    worker._Account__localID = local_id
                    worker._Account__tmConfig = {'print_Warning': True}
                    worker._Account__positions[symbol] = worker._Account__positions.pop(SYMBOL)
                    worker._Account__positions[symbol]['currentPrice'] = price
                    analysis['KLINE_CLOSEPRICE'] = .0010003
                    with mock.patch.object(paper_timing.time, 'perf_counter_ns',
                                           side_effect=[930000000, 960000000, 970000000,
                                                        980000000, 990000000, 1000000000]):
                        paper_timing.receive(analysis, symbol, 927830000, False)
                        paper_timing.enqueue(local_id, symbol, analysis)
                        paper_timing.begin(local_id, 950000000, 951040000, 955000000, [])
                        paper_timing.update(local_id)
                        paper_timing.handling(local_id)
                        worker._Account__paperDecisionTiming = paper_timing.take(local_id, symbol, analysis)
                        evaluate(symbol, analysis)
                    payload = json.loads(paper_timing.end(local_id).split(' data=', 1)[1])
                    self.assertFalse(output.errors)
                    self.assertEqual(len(payload['rows']), 0 if expired else 1)
                    if expired:
                        self.assertEqual(payload['omissions']['counts'], {'expired_price': 1})
                        evidence = payload['omissions']['evidence'][0]
                        self.assertEqual((evidence['symbol'], evidence['openTime']), (symbol, opened))
                        self.assertAlmostEqual(evidence['deviation'], abs(price/.0010003-1))
                        self.assertAlmostEqual(evidence['delay_ms'], 951.04, places=2)
                    else:
                        self.assertNotIn('omissions', payload)

    def testMissingTimingAndQueuedAfterRoundAreBounded(self):
        import json
        from live.core import paper_timing

        local_id, analysis = 'ATM_PAPER_01', {'OPENTIME': 120}
        with mock.patch.dict(paper_timing._received, clear=True), \
             mock.patch.dict(paper_timing._queued, clear=True), \
             mock.patch.dict(paper_timing._rounds, clear=True), \
             mock.patch.dict(paper_timing._omissions, clear=True):
            paper_timing.begin(local_id, 20, 20, 40, [])
            self.assertIsNone(paper_timing.take(local_id, SYMBOL, analysis))
            with mock.patch.object(paper_timing.time, 'perf_counter_ns', side_effect=[30, 50, 60, 70]):
                paper_timing.receive(analysis, SYMBOL, 25, False)
                paper_timing.enqueue(local_id, SYMBOL, analysis)
                paper_timing.update(local_id)
                paper_timing.handling(local_id)
                checkpoint = paper_timing.take(local_id, SYMBOL, analysis)
                paper_timing.decision(checkpoint, 80, 90)
            for _ in range(20):
                paper_timing.skip(local_id, SYMBOL, 120, 'expired_time', delay_ms=61000)
            payload = json.loads(paper_timing.end(local_id).split(' data=', 1)[1])
            self.assertEqual(payload['rows'], [])
            self.assertEqual(payload['omissions']['counts'],
                             {'missing_timing': 1, 'queued_after_round_start': 1, 'expired_time': 20})
            self.assertEqual(len(payload['omissions']['evidence']), 8)
            self.assertEqual(payload['omissions']['omitted'], 14)

    def testPaperCheckpointTimerAttributionAndActualAccountExclusion(self):
        import json
        from live.core import paper_timing

        row = dict(OPENTIME=120, KLINE_CLOSEPRICE=100)
        with mock.patch.dict(paper_timing._received, clear=True), \
             mock.patch.dict(paper_timing._queued, clear=True), \
             mock.patch.dict(paper_timing._rounds, clear=True):
            for deadline, expected_wait, expected_late in ((30, 10, 10), (10, 0, 20), (80, 20, 0)):
                with self.subTest(deadline=deadline), \
                     mock.patch.object(paper_timing.time, 'perf_counter_ns',
                                       side_effect=[20_000_000, 50_000_000, 60_000_000, 70_000_000]):
                    paper_timing.receive(row, SYMBOL, 10_000_000, True)
                    paper_timing.enqueue('ATM_PAPER_01', SYMBOL, row)
                    paper_timing.begin('ATM_PAPER_01', deadline*1_000_000,
                                       40_000_000, 45_000_000, [])
                    paper_timing.update('ATM_PAPER_01')
                    paper_timing.handling('ATM_PAPER_01')
                    checkpoint = paper_timing.take('ATM_PAPER_01', SYMBOL, row)
                    paper_timing.decision(checkpoint, 80_000_000, 90_000_000)
                    payload = json.loads(paper_timing.end('ATM_PAPER_01').split(' data=', 1)[1])
                    self.assertEqual((payload['version'], payload['unit']), (1, 'ns'))
                    result = payload['rows'][0]
                    self.assertEqual((result[4], result[5]),
                                     (expected_wait*1_000_000, expected_late*1_000_000))
                    self.assertEqual(sum(result[3:12]), result[12])
                    self.assertEqual(result[12], 80_000_000)
            worker = account.Account.__new__(account.Account)
            worker._Account__localID = 'ATM_PAPER_01'
            worker._Account__accountType = account.ACCOUNT_TYPE_ACTUAL
            worker._Account__tmConfig = dict(print_Warning=True, print_Update=True)
            worker._Account__positions = {SYMBOL: dict(currencyAnalysisCode='TEST',
                tradeStatus=True, _linearizedAnalyses=deque())}
            worker.onAnalysisGeneration('TEST', SYMBOL, row)
            self.assertFalse(paper_timing._queued)
            self.assertIsNone(paper_timing.end('ATM_PAPER_01'))
            self.assertEqual(list(worker._Account__positions[SYMBOL]['_linearizedAnalyses']), [row])

    @unittest.skipUnless(os.environ.get('ATM_TM_CHECKPOINT_COMPARE') == '1',
                         'opt-in offline TM checkpoint AB/BA comparison')
    def testOfflineTMCheckpointComparison(self):
        """Unmodified e49a88d/current methods; synthetic three-account loop.

        No constructor, strategy, update method or performance clock is patched.
        Fixtures and output comparisons are outside the measured interval.
        This is account CPU/output-sink cost, not production transport latency.
        """
        import json
        from common.trade_strat import strategy_loader
        from live.core import paper_timing

        # Optional diagnostics-on comparison uses each revision's own timing module.
        # The historical default comparison remains unchanged.
        compare_diagnostics = os.environ.get('ATM_TM_CHECKPOINT_BASELINE') == '3ee65f0'
        revision, pairs, count, active, batch = ('3ee65f0' if compare_diagnostics else 'e49a88d'), 40, 963, 50, 25
        if os.environ.get('ATM_DIAGNOSTICS_PERF') in ('OFF', 'ON'):
            revision, compare_diagnostics = '2684c92', True
        sources = ((revision, original(account, revision)), ('current', account))
        if compare_diagnostics:
            sources[0][1].paper_timing = original(paper_timing, revision)
        strategy_loader.getStrategy('example_momentum')
        wall_time = time.time()
        timestamp = account.auxiliaries.getNextIntervalTickTimestamp(
            intervalID=account.KLINTERVAL, timestamp=wall_time, nTicks=0)
        symbols = [SYMBOL] + ['SYNTH{}USDT'.format(i) for i in range(1, count)]
        currencies = {symbol: dict(quoteAsset='USDT', contractType='PERPETUAL',
            precisions=dict(price=2, quantity=3, quote=8),
            info_server=dict(status='TRADING', filters=[])) for symbol in symbols}
        klines = {symbol: [timestamp, timestamp + 59, 100, 100, 100, 100]
                  for symbol in symbols}
        asset_input = [dict(asset=name, marginBalance=1000, walletBalance=1000,
                            crossWalletBalance=1000, availableBalance=1000)
                       for name in ('USDT', 'USDC')]
        position_input = [dict(symbol=symbol, positionAmt=0, entryPrice=0, leverage=2,
            isolated=False, isolatedWallet=0, openOrderInitialMargin=0,
            positionInitialMargin=0, maintMargin=0, unrealizedProfit=0) for symbol in symbols]
        analysis = dict(OPENTIME=timestamp, KLINE_CLOSEPRICE=100)
        configuration = dict(orderType='MARKET', orderOffset=.01, leverage=2,
            isolated=False, direction='BOTH', postStopLossReentry=False,
            fullStopLossImmediate=0, fullStopLossClose=0,
            strategyType='example_momentum', strategyParams=dict(threshold=.01, quantity=.125))

        class Sink:
            def __init__(self):
                self.events, self.logs = [], []
            def log(self, **event): self.logs.append(deepcopy(event))
            def sendPRDEDIT(self, **event): self.events.append(('gui', deepcopy(event)))
            def sendFAR(self, **event):
                if event.get('targetProcess') != 'GUI':
                    raise AssertionError('External dispatch forbidden')
                self.events.append(('far', deepcopy(event)))
            def queueWrite(self, **event): self.events.append(('storage', deepcopy(event)))

        def fixture(module):
            workers = []
            for local_id in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03'):
                output, analyses, configurations = Sink(), mock.Mock(), mock.Mock()
                analyses.isAttached.return_value = configurations.isAttached.return_value = True
                worker = module.Account(ipcA=output, tmConfig=dict(print_Warning=True,
                    print_Update=True, print_Error=True), accountStorage=output,
                    currencies=currencies, currencies_lastKline=klines,
                    virtualServer=mock.Mock(), currencyAnalyses=analyses,
                    tradeConfigurations=configurations, localID=local_id,
                    accountType=module.ACCOUNT_TYPE_VIRTUAL, buid=None, hashedPassword=b'offline')
                worker._Account__logger = output.log
                worker._Account__tradeStatus = True
                worker._Account__tradeConfigurations_loaded = {'TEST': deepcopy(configuration)}
                for i, symbol in enumerate(symbols):
                    position = worker._Account__positions[symbol]
                    position.update(quantity=0, entryPrice=None, currentPrice=100,
                        leverage=2, isolated=False, isolatedWalletBalance=0,
                        openOrderInitialMargin=0, positionInitialMargin=0,
                        maintenanceMargin=0, unrealizedPNL=0, tradeStatus=i < active,
                        tradable=True, tradeConfigurationCode='TEST', currencyAnalysisCode='PAPER_TEST',
                        _linearizedAnalyses=deque())
                for asset in worker._Account__assets.values():
                    asset.update(marginBalance=1000, walletBalance=1000,
                                 crossWalletBalance=1000, availableBalance=1000)
                for symbol in symbols[:batch]:
                    row = deepcopy(analysis)
                    if module is account or compare_diagnostics:
                        module.paper_timing.receive(row, symbol, time.perf_counter_ns(), False)
                    worker.onAnalysisGeneration('PAPER_TEST', symbol, row)
                # Constructors are deliberately real but their setup outputs are
                # not part of the measured/update output comparison.
                output.events.clear()
                output.logs.clear()
                workers.append((worker, output))
            return workers

        def outcome(workers):
            result = []
            for worker, output in workers:
                self.assertFalse([e for e in output.logs if e['logType'] == 'Error'], output.logs)
                self.assertFalse(worker._Account__virtualServer.mock_calls)
                for i, position in enumerate(worker._Account__positions.values()):
                    self.assertFalse(position['_linearizedAnalyses'])
                    self.assertFalse(position['_tradeHandlers'])
                    self.assertIsNone(position['_orderCreationRequest'])
                    if i < batch:
                        self.assertEqual(position['tradeControlTracker']['strategyState']
                                         ['example_momentum']['lastReason'], 'baseline')
                result.append((deepcopy(worker._Account__assets),
                               deepcopy(worker._Account__positions), deepcopy(output.events),
                               deepcopy(getattr(worker, '_Account__paperStrategyEvaluations', {}))))
            return result

        with mock.patch('socket.socket', side_effect=AssertionError('Network forbidden')), \
             mock.patch.object(account.time, 'time', return_value=wall_time):
            for mode in ('analysis', 'update'):
                samples = {label: [] for label, _ in sources}
                track_gc = os.environ.get('ATM_DIAGNOSTICS_PERF') in ('OFF', 'ON')
                collections = {label: [] for label, _ in sources}
                for pair in range(pairs):
                    results = {}
                    for label, module in (sources if pair % 2 == 0 else tuple(reversed(sources))):
                        workers = fixture(module)
                        messages = []
                        if track_gc:
                            before_gc = [s['collections'] for s in gc.get_stats()]
                        started = time.perf_counter_ns()
                        previous = []
                        for worker, _ in workers:
                            local_id = worker._Account__localID
                            snapshot = time.perf_counter_ns()
                            if module is account or compare_diagnostics:
                                module.paper_timing.begin(local_id, started, started, snapshot, previous)
                                if mode == 'analysis':
                                    module.paper_timing.update(local_id)
                                    module.paper_timing.handling(local_id)
                            if mode == 'analysis':
                                worker._Account__handleAnalysisResults()
                            else:
                                worker.update(assets=asset_input, positions=position_input)
                            if module is account or compare_diagnostics:
                                messages.append(module.paper_timing.end(local_id))
                            previous.append((local_id, time.perf_counter_ns()-snapshot))
                        samples[label].append((time.perf_counter_ns()-started)/1e6)
                        if track_gc:
                            collections[label].append([s['collections']-last
                                                       for s, last in zip(gc.get_stats(), before_gc)])
                        if module is account or compare_diagnostics:
                            for index, message in enumerate(messages):
                                self.assertIsNotNone(message)
                                self.assertTrue(message.startswith('PaperDecisionTiming account=ATM_PAPER_0' +
                                                                   str(index+1) + ' data='))
                                payload = json.loads(message.split(' data=', 1)[1])
                                self.assertEqual((payload['version'], payload['unit']), (1, 'ns'))
                                rows = payload['rows']
                                self.assertEqual([row[0] for row in rows], symbols[:batch])
                                self.assertEqual([name for name, _ in payload['priorAccount_ns']],
                                                 ['ATM_PAPER_0' + str(i+1) for i in range(index)])
                                for row in rows:
                                    self.assertEqual(len(row), 13)
                                    self.assertEqual(row[1], timestamp)
                                    self.assertFalse(row[2])
                                    self.assertTrue(all(type(value) is int and value >= 0
                                                        for value in row[3:]))
                                    self.assertEqual(sum(row[3:12]), row[12])
                                    self.assertEqual(sum(elapsed for _, elapsed in payload['priorAccount_ns']) +
                                                     payload['priorAccountsOther_ns'], row[6])
                        results[label] = outcome(workers)
                    self.assertEqual(results[revision], results['current'])
                print(json.dumps(dict(event='offline_tm_checkpoint_comparison', baseline=revision,
                    mode=mode, accounts=3, account_order=['ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03'],
                    positions_per_account=count, active_positions_per_account=active,
                    results_per_account=batch, pairs=pairs, measurement_order='AB/BA',
                    outputs_trackers_positions_equal=True, performance_clock='unmodified perf_counter_ns',
                    gc_collections=collections if track_gc else None,
                    scope='sequential Account methods with memory GUI/storage sinks; excludes TM transport',
                    timings={label: dict(samples=len(values), mean_ms=mean(values),
                        median_ms=median(values), samples_ms=values) for label, values in samples.items()}),
                    sort_keys=True), flush=True)

            # Exercise the real TM receive/deliver and Accounts.process boundary
            # once as well; timing samples above deliberately isolate Account cost.
            from live.core.market_analysis.currency_analyses import CurrencyAnalyses
            from live.core.trading.accounts.accounts import Accounts
            workers = fixture(account)
            for worker, _ in workers:
                for symbol, position in worker._Account__positions.items():
                    position['_linearizedAnalyses'].clear()
                    paper_timing.reset(worker._Account__localID, symbol)
            receiver = CurrencyAnalyses.__new__(CurrencyAnalyses)
            receiver._CurrencyAnalyses__allocator = mock.Mock()
            receiver._CurrencyAnalyses__allocator.isOwner.return_value = True
            receiver._CurrencyAnalyses__uncertainAnalyses = set()
            receiver._CurrencyAnalyses__commands = {}
            receiver._CurrencyAnalyses__tmConfig = dict(print_Warning=True)
            receiver._CurrencyAnalyses__logger = mock.Mock()
            receiver._CurrencyAnalyses__currencyAnalyses = {'PAPER_TEST': SimpleNamespace(
                code='PAPER_TEST', symbol=SYMBOL, analysisHistorySize=1, heldAccounts=set(), accountReceivers=None,
                appliedAccounts={w._Account__localID: w.onAnalysisGeneration for w, _ in workers})}
            receiver._CurrencyAnalyses__linearizedAnalyses = {'PAPER_TEST': dict(
                lastReceived=None, data={}, timestamps=deque())}
            receiver._CurrencyAnalyses__far_onAnalysisGeneration(
                'OFFLINE', 'PAPER_TEST', deepcopy(analysis))
            receiver._CurrencyAnalyses__logger.assert_not_called()
            manager = Accounts.__new__(Accounts)
            manager._Accounts__accounts = {w._Account__localID: w for w, _ in workers}
            manager._Accounts__activating = {}
            manager._Accounts__aafActivating = {}
            manager._Accounts__accountControlRequests = {}
            manager._Accounts__ipcA = mock.Mock()
            manager._Accounts__tmConfig = dict(print_Warning=True)
            manager._Accounts__logger = mock.Mock()
            manager._Accounts__virtualAccounts_lastUpdated_ns = 0
            server = manager._Accounts__virtualServer = mock.Mock()
            server.getPositionControlRequestResponses.return_value = []
            server.getAccount.return_value.getAssets.return_value = asset_input
            server.getAccount.return_value.getPositions.return_value = position_input
            manager.process()
            timing_logs = [call.kwargs['message'] for call in manager._Accounts__logger.call_args_list]
            self.assertEqual(len(timing_logs), 3)
            for index, message in enumerate(timing_logs):
                payload = json.loads(message.split(' data=', 1)[1])
                self.assertEqual((payload['version'], payload['unit']), (1, 'ns'))
                rows = payload['rows']
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0][0], SYMBOL)
                self.assertFalse(rows[0][2])
                self.assertEqual(len(payload['priorAccount_ns']), index)
                self.assertGreaterEqual(payload['priorAccountsOther_ns'], 0)
                self.assertEqual(sum(rows[0][3:12]), rows[0][12])
                self.assertEqual(sum(elapsed for _, elapsed in payload['priorAccount_ns']) +
                                 payload['priorAccountsOther_ns'], rows[0][6])

    @unittest.skipUnless(os.environ.get('ATM_PAPER_BATCH_COMPARE') == '1',
                         'opt-in offline paper batch diagnostic comparison')
    def testOfflinePaperBatchDiagnosticComparison(self):
        """Unchanged caf23bd/current Account methods, 40 paired AB/BA samples.

        Only external outputs and wall-clock input are supplied in memory.
        Measured methods, strategy and perf_counter_ns are never replaced.
        This measures batch handling and 25 individual decisions, not update.
        """
        import json
        import re
        from test_trading_context import TradingContextTests
        from common.trade_core.trade_control_tracker import getInitializedTradeControlTracker
        from common.trade_strat import strategy_loader

        revision, pairs, count, batch = 'caf23bd', 40, 963, 25
        sources = ((revision, original(account, revision)), ('current', account))
        strategy_loader.getStrategy('example_momentum')
        assets, seed = TradingContextTests().liveAccount()
        template = deepcopy(seed[SYMBOL])
        template.update(quantity=0, entryPrice=None, currentPrice=100,
                        tradeConfigurationCode='TEST', reduceOnly=False,
                        _linearizedAnalyses=deque(),
                        tradeControlTracker=getInitializedTradeControlTracker())
        symbols = [SYMBOL] + ['SYNTH{}USDT'.format(index) for index in range(1, count)]
        positions = {symbol: deepcopy(template) for symbol in symbols}
        for symbol in symbols[50:]:
            positions[symbol]['tradeStatus'] = False
        currencies = {symbol: {'info_server': {'status': 'TRADING'}} for symbol in symbols}
        wall_time = time.time()
        timestamp = account.auxiliaries.getNextIntervalTickTimestamp(
            intervalID=account.KLINTERVAL, timestamp=wall_time, nTicks=0)
        analysis = {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': 100}
        configuration = {'orderType': 'MARKET', 'orderOffset': .01, 'leverage': 2,
                         'direction': 'BOTH', 'postStopLossReentry': False,
                         'strategyType': 'example_momentum',
                         'strategyParams': {'threshold': .01, 'quantity': .125}}
        inputs = deepcopy((assets, positions, analysis, configuration, currencies))
        prefix = 'Paper Test Analysis Result Timing.'

        class Sink:
            def __init__(self):
                self.events, self.logs = [], []

            def log(self, **event):
                self.logs.append(event)

            def sendPRDEDIT(self, **event):
                self.events.append(('sendPRDEDIT', event))

            def sendFAR(self, **event):
                if event.get('targetProcess') != 'GUI':
                    raise AssertionError('Only in-memory GUI output is allowed')
                self.events.append(('sendFAR', event))

            def queueWrite(self, **event):
                self.events.append(('queueWrite', event))

        def fixture(module, mode, local_id='ATM_PAPER_03', account_type=account.ACCOUNT_TYPE_VIRTUAL,
                    warning=True):
            worker, output = module.Account.__new__(module.Account), Sink()
            worker._Account__assets = deepcopy(assets)
            worker._Account__positions = deepcopy(positions)
            worker._Account__currencies = currencies
            worker._Account__tradeConfigurations_loaded = {'TEST': deepcopy(configuration)}
            worker._Account__tradeStatus = True
            worker._Account__localID = local_id
            worker._Account__accountType = account_type
            worker._Account__tmConfig = {'print_Warning': warning, 'print_Update': True}
            worker._Account__logger = output.log
            worker._Account__ipcA = worker._Account__accountStorage = output
            if mode == 'batch':
                for symbol in symbols[:batch]:
                    worker._Account__positions[symbol]['_linearizedAnalyses'].append(deepcopy(analysis))
            return worker, output

        def invoke(worker, mode):
            if mode == 'batch':
                worker._Account__handleAnalysisResults()
            else:
                for symbol in symbols[:batch]:
                    worker._Account__handleAnalysisResult(symbol, analysis)

        def outcome(worker, output):
            self.assertFalse([event for event in output.logs if event['logType'] == 'Error'], output.logs)
            self.assertEqual(len(output.events), batch * 3)
            for index, symbol in enumerate(symbols):
                position = worker._Account__positions[symbol]
                self.assertFalse(position['_linearizedAnalyses'])
                self.assertFalse(position['_tradeHandlers'])
                self.assertIsNone(position['_orderCreationRequest'])
                if index < batch:
                    state = position['tradeControlTracker']['strategyState']['example_momentum']
                    self.assertEqual(state['lastReason'], 'baseline')
                    self.assertIsNone(state['lastSignal'])
                else:
                    self.assertEqual(position['tradeControlTracker'], positions[symbol]['tradeControlTracker'])
            return (worker._Account__assets, worker._Account__positions, output.events,
                    getattr(worker, '_Account__paperStrategyEvaluations', {}))

        # A fixed wall clock makes expiry and evaluatedAt identical; the actual
        # monotonic performance clock, GC and measured method bodies stay intact.
        with mock.patch('socket.socket', side_effect=AssertionError('Network forbidden')), \
             mock.patch.object(account.time, 'time', return_value=wall_time):
            for mode in ('batch', 'individual'):
                samples = {label: [] for label, _ in sources}
                for pair in range(pairs):
                    outcomes = {}
                    for label, module in (sources if pair % 2 == 0 else tuple(reversed(sources))):
                        worker, output = fixture(module, mode)
                        started = time.perf_counter_ns()
                        invoke(worker, mode)
                        samples[label].append((time.perf_counter_ns() - started) / 1e6)
                        outcomes[label] = outcome(worker, output)
                        diagnostics = [event for event in output.logs if event['message'].startswith(prefix)]
                        self.assertEqual(len(diagnostics), int(label == 'current' and mode == 'batch'))
                        if diagnostics:
                            event = diagnostics[0]
                            self.assertEqual(event['logType'], 'Update')
                            self.assertNotIn('\n', event['message'])
                            self.assertRegex(event['message'], re.escape(prefix) +
                                r' Local ID: ATM_PAPER_03 Results: 25 Queue Before: 25'
                                r' Elapsed \[ms\]: \d+\.\d{3} Slowest Elapsed \[ms\]: \d+\.\d{3}$')
                    self.assertEqual(outcomes[revision], outcomes['current'])
                print(json.dumps({'event': 'offline_paper_batch_comparison', 'baseline': revision,
                    'positions': count, 'active_positions': 50, 'batch_size': batch,
                    'mode': mode, 'pairs': pairs, 'measurement_order': 'AB/BA',
                    'warm_strategy': 'example_momentum', 'wall_clock': 'fixed external input',
                    'performance_clock': 'unmodified perf_counter_ns',
                    'gc_policy': 'unchanged; no samples excluded',
                    'timings': {label: {'samples': len(values), 'mean_ms': mean(values),
                                        'median_ms': median(values), 'samples_ms': values}
                                for label, values in samples.items()},
                    'outputs_trackers_and_positions_equal': True,
                    'scope': 'analysis handling plus in-memory GUI/storage; excludes update and order execution'},
                    sort_keys=True), flush=True)

            for local_id, account_type, warning in (
                    ('ATM_PAPER_01', account.ACCOUNT_TYPE_VIRTUAL, True),
                    ('ATM_PAPER_02', account.ACCOUNT_TYPE_VIRTUAL, True),
                    ('ATM_PAPER_04', account.ACCOUNT_TYPE_VIRTUAL, True),
                    ('ATM_PAPER_03', account.ACCOUNT_TYPE_ACTUAL, True),
                    ('ATM_PAPER_03', account.ACCOUNT_TYPE_VIRTUAL, False)):
                with self.subTest(local_id=local_id, account_type=account_type, warning=warning):
                    worker, output = fixture(account, 'batch', local_id, account_type, warning)
                    invoke(worker, 'batch')
                    outcome(worker, output)
                    self.assertFalse([event for event in output.logs if event['message'].startswith(prefix)])
            self.assertEqual((assets, positions, analysis, configuration, currencies), inputs)

    def testRealAccountRestoresSharedMissingConfigurationAndPendingCommandsOffline(self):
        """Real constructors and virtual snapshots; no database or transport."""
        from live.core.trading.paper.account_virtual_server import VirtualAccount
        from live.core.trading.trade_configurations import TradeConfigurations

        symbols = ('BTCUSDT', 'ETHUSDT')
        config = {'print_Update': False, 'print_Warning': False, 'print_Error': False}
        currencies = {symbol: {'quoteAsset': 'USDT', 'contractType': 'PERPETUAL',
                               'precisions': {'price': 2, 'quantity': 3, 'quote': 8},
                               'info_server': {'status': 'TRADING', 'filters': []}}
                      for symbol in symbols}
        with mock.patch('socket.socket', side_effect=AssertionError('Network forbidden')):
            for account_type in (account.ACCOUNT_TYPE_VIRTUAL, account.ACCOUNT_TYPE_ACTUAL):
                with self.subTest(account_type=account_type):
                    output = mock.Mock(wraps=Output())
                    analyses, virtual_boundary = mock.Mock(), mock.Mock()
                    analyses.isAttached.return_value = True
                    configurations = TradeConfigurations.__new__(TradeConfigurations)
                    configurations._TradeConfigurations__configurations = {}
                    configurations._TradeConfigurations__attachedAccounts = {}
                    last_klines = {}
                    arguments = dict(ipcA=output, tmConfig=config, accountStorage=output,
                                     currencies=currencies, currencies_lastKline=last_klines,
                                     virtualServer=virtual_boundary, currencyAnalyses=analyses,
                                     tradeConfigurations=configurations, localID='offline-missing-restore',
                                     accountType=account_type, buid=1 if account_type == account.ACCOUNT_TYPE_ACTUAL else None,
                                     hashedPassword=b'offline')
                    stored = deepcopy(account.Account(**arguments).getAccountDescription())
                    for asset in stored['assets'].values():
                        asset['crossWalletBalance'] = 1000.0
                    for position in stored['positions'].values():
                        position.update(tradeConfigurationCode='MISSING', currencyAnalysisCode=None,
                                        quantity=0.0, entryPrice=None, isolated=False, leverage=2,
                                        isolatedWalletBalance=0.0)
                    restored = account.Account(**arguments, assets=deepcopy(stored['assets']),
                                               positions=deepcopy(stored['positions']))
                    server = VirtualAccount(config, currencies, 'offline-missing-restore',
                                            deepcopy(stored['assets']), deepcopy(stored['positions']))
                    for symbol in symbols:
                        row = [1700000040, 1700000099, 100, 100, 100, 100, 1, 1, 100, 1, 100, True, 0]
                        last_klines[symbol] = row
                        server.onKlineStreamReceival(symbol, row)
                    self.assertEqual(server.process(), [])
                    restored.update(assets=server.getAssets(), positions=server.getPositions())
                    self.assertEqual(restored._Account__tradeConfigurations_loaded, {})
                    restored._Account__processTradeHandlers()
                    tc = dict(orderType='MARKET', orderOffset=0, leverage=2, isolated=False,
                              direction='BOTH', postStopLossReentry=False, fullStopLossImmediate=0,
                              fullStopLossClose=0, teff_functionType='SPDDEFAULT',
                              teff_functionParams=(0, 1, 1, 0, 1, 1))
                    configurations._TradeConfigurations__configurations.update(MISSING=dict(tc), NEW=dict(tc))
                    configurations._TradeConfigurations__attachedAccounts.update(MISSING=set(), NEW=set())
                    restored.onTradeConfigurationAdd('MISSING')
                    self.assertEqual(restored._Account__tradeConfigurations_attached['MISSING'], set(symbols))
                    self.assertTrue(configurations.isAttached('MISSING', 'offline-missing-restore'))
                    for symbol in symbols:
                        restored._Account__checkPositionTradability(symbol)
                        self.assertTrue(restored._Account__positions[symbol]['_tradabilityTests']['tradeConfiguration'])
                    for next_code in ('NEW', None):
                        position = restored._Account__positions[symbols[0]]
                        old_code = position['tradeConfigurationCode']
                        position['_tradeHandlers'].append(dict(id=1, type='ENTRY', side='BUY',
                            tefVal=1, timestamp=time.time(), generationTime_ns=time.time_ns(),
                            suspendedTime_ns=0, expiration=None, strategyID='tef',
                            tradeConfigurationCode=old_code))
                        restored._Account__registerPositionTradeConfiguration(symbols[0], next_code)
                        restored._Account__processTradeHandlers()
                        self.assertFalse(position['_tradeHandlers'])
                        self.assertIsNone(position['_orderCreationRequest'])
                        self.assertEqual(server.process(), [])
                    self.assertFalse(virtual_boundary.mock_calls)
                    self.assertFalse(any(call.kwargs.get('targetProcess') == 'BINANCEAPI'
                                         for call in output.sendFAR.call_args_list))

    def testActualAPIResponsesReachAccountAndRecordOneFillOffline(self):
        import test_live_order_reconciliation as api_fixture
        import test_paper_cancel_race as account_fixture

        api_class = api_fixture.load_class((ROOT / api_fixture.SOURCE).read_text(encoding='utf-8'))
        with mock.patch('socket.socket', side_effect=AssertionError('Network forbidden')), \
             mock.patch.multiple(api_fixture, LOCAL=account_fixture.LOCAL,
                                 SYMBOL=account_fixture.SYMBOL, CLIENT=account_fixture.CLIENT):
            for initial_status in ('PENDING_CANCEL', 'NEW', 'PARTIALLY_FILLED'):
                with self.subTest(initial_status=initial_status):
                    state = account_fixture.fixture(account.Account, (SimpleNamespace, SimpleNamespace), quantity=2)
                    state.account._Account__accountType = account.ACCOUNT_TYPE_ACTUAL
                    state.account._Account__ipcA = account_fixture.ActualIPC()
                    state.ocr['dispatchID'] = 'CREATE_ID'
                    manager, client, tracker = api_fixture.fixture(
                        api_class, api_fixture.response(initial_status, 1 if initial_status == 'PARTIALLY_FILLED' else 0,
                                                        price='0.1237'))

                    def deliver_results():
                        for event in manager.ipcA.results:
                            state.account._Account__farr_onPositionControlResponse(
                                responder='BINANCEAPI', requestID=event['requestID'],
                                functionResult=event['functionResult'])
                        manager.ipcA.results.clear()

                    if initial_status == 'PENDING_CANCEL':
                        state.account._Account__orderCreationRequest_cancel(account_fixture.SYMBOL)
                        getattr(manager, api_fixture.PREFIX+'__far_cancelOrder')(
                            'TRADEMANAGER', 'CANCEL_ACTUAL', account_fixture.LOCAL,
                            account_fixture.SYMBOL, account_fixture.CLIENT)
                        self.assertEqual(manager.ipcA.results[-1]['functionResult']['failType'], 'ORDERSTATUSPENDING')
                    else:
                        api_fixture.poll(manager)
                    deliver_results()
                    self.assertIs(state.position['_orderCreationRequest'], state.ocr)
                    tracker['lastCheckTime'] = 0
                    client.query = api_fixture.response(price='0.1237')
                    api_fixture.poll(manager)
                    self.assertEqual(manager.ipcA.results[-1]['requestID'], 'CREATE_ID')
                    self.assertTrue(manager.ipcA.results[-1]['complete'])
                    deliver_results()
                    account_fixture.check(state)
                    account_fixture.check(state)
                    logs = [kwargs['functionParams']['tradeLog'] for _, kwargs in state.storage.calls
                            if kwargs.get('functionID') == 'addAccountTradeLog']
                    self.assertEqual(len(logs), 1)
                    self.assertEqual((logs[0]['logicSource'], logs[0]['quantity']), ('ENTRY', 2))
                    self.assertTrue(state.position['tradeStatus'])
                    self.assertIsNone(state.position['_orderCreationRequest'])
                    self.assertFalse(api_fixture.trackers(manager))
                    self.assertNotIn('create', client.calls)
                    requests = [kwargs['functionID'] for _, kwargs in state.account._Account__ipcA.calls
                                if kwargs.get('functionID') in ('createOrder', 'cancelOrder')]
                    self.assertEqual(requests, ['cancelOrder'] if initial_status == 'PENDING_CANCEL' else [])

    def testActualRestoredCrossAccountWaitsForInputsAndRecoversOffline(self):
        """Feed exchange-shaped snapshots without activating an actual account."""
        symbols = ('BTCUSDT', 'ETHUSDT')
        currencies = {symbol: {'quoteAsset': 'USDT', 'contractType': 'PERPETUAL',
                               'precisions': {'price': 2, 'quantity': 3, 'quote': 8},
                               'info_server': {'status': 'TRADING'}} for symbol in symbols}
        output = mock.Mock(wraps = Output())
        analyses, configurations, virtual_boundary = mock.Mock(), mock.Mock(), mock.Mock()
        analyses.isAttached.return_value = False
        configurations.getConfiguration.return_value = None
        last_klines = {'BTCUSDT': [0, 0, 110, 110, 110, 110]}
        arguments = dict(ipcA = output,
                         tmConfig = {'print_Update': False, 'print_Warning': False, 'print_Error': False},
                         accountStorage = output,
                         currencies = currencies, currencies_lastKline = last_klines,
                         virtualServer = virtual_boundary, currencyAnalyses = analyses,
                         tradeConfigurations = configurations, localID = 'offline-actual',
                         accountType = account.ACCOUNT_TYPE_ACTUAL, buid = 1, hashedPassword = b'offline')
        stored = account.Account(**arguments).getAccountDescription()
        restored = account.Account(**arguments, assets = deepcopy(stored['assets']),
                                   positions = deepcopy(stored['positions']))
        assets = [{'asset': 'USDT', 'marginBalance': None, 'walletBalance': None,
                   'crossWalletBalance': 50, 'availableBalance': None}]
        positions = [{'symbol': symbol, 'positionAmt': quantity, 'entryPrice': entry,
                      'leverage': 5, 'isolated': False, 'isolatedWallet': 0,
                      'openOrderInitialMargin': 0, 'positionInitialMargin': 22,
                      'maintMargin': .55, 'unrealizedProfit': 10}
                     for symbol, quantity, entry in (('BTCUSDT', 1, 100), ('ETHUSDT', 2, 50))]
        restored.update(assets = assets, positions = positions)
        partial = restored.getAccountDescription()
        for symbol in symbols:
            self.assertIsNone(partial['positions'][symbol]['liquidationPrice'])
            self.assertIsNone(partial['positions'][symbol]['riskLevel'])
        assets[0].update(marginBalance = 70, walletBalance = 50, availableBalance = 26)
        # Ready account totals still do not supply a missing local symbol price.
        restored.update(assets = assets, positions = positions)
        partial = restored.getAccountDescription()
        self.assertIsNotNone(partial['positions']['BTCUSDT']['liquidationPrice'])
        self.assertIsNone(partial['positions']['ETHUSDT']['liquidationPrice'])
        self.assertIsNone(partial['positions']['ETHUSDT']['riskLevel'])
        last_klines['ETHUSDT'] = [0, 0, 55, 55, 55, 55]
        restored.update(assets = assets, positions = positions)
        ready = restored.getAccountDescription()
        for symbol in symbols:
            self.assertTrue(math.isfinite(ready['positions'][symbol]['liquidationPrice']))
            self.assertTrue(math.isfinite(ready['positions'][symbol]['riskLevel']))
        self.assertFalse(virtual_boundary.mock_calls)
        self.assertFalse(any(call.kwargs.get('targetProcess') == 'BINANCEAPI'
                             for call in output.sendFAR.call_args_list))

    def testActualEntryExpiresWhileExitRequestIsPendingWithoutLifetimeExtension(self):
        """The common queue ages during settlement; no order is dispatched."""
        worker = account.Account.__new__(account.Account)
        lifetime = account._TRADE_TRADEHANDLER_LIFETIME_NS
        handler = {'id': 2, 'type': 'ENTRY', 'side': 'BUY', 'strategyID': 'named',
                   'generationTime_ns': 0, 'suspendedTime_ns': 0, 'expiration': None}
        pending = {'status': 'WAITING', 'tradeHandlerID': 1, 'logicSource': 'EXIT'}
        position = {'quoteAsset': 'USDT', 'precisions': {},
                    '_tradeHandlers': deque([handler]), '_orderCreationRequest': pending}
        worker._Account__localID = 'offline-actual'
        worker._Account__accountType = account.ACCOUNT_TYPE_ACTUAL
        worker._Account__tradeStatus = True
        worker._Account__accountControlRequest = None
        worker._Account__assets = {'USDT': {}}
        worker._Account__positions = {SYMBOL: position}
        worker._Account__tradeConfigurations_loaded = {}
        worker._Account__currencies = {}
        worker._Account__logger = mock.Mock()
        with mock.patch.object(account.time, 'time', return_value = 1), \
             mock.patch.object(account.time, 'time_ns', return_value = lifetime):
            worker._Account__processTradeHandlers()
        self.assertEqual(list(position['_tradeHandlers']), [handler])
        with mock.patch.object(account.time, 'time', return_value = 1), \
             mock.patch.object(account.time, 'time_ns', return_value = lifetime+1):
            worker._Account__processTradeHandlers()
        self.assertFalse(position['_tradeHandlers'])
        self.assertIs(position['_orderCreationRequest'], pending)
        self.assertEqual(handler['suspendedTime_ns'], 0)

    def testRestoredCrossAccountWaitsForMissingSymbolPriceAndRecovers(self):
        """Use the real virtual restart, stream, and public Account.update path."""
        from live.core.trading.paper.account_virtual_server import VirtualAccount

        symbols = ('BTCUSDT', 'ETHUSDT')
        config = {'print_Update': False, 'print_Warning': False, 'print_Error': False}
        currencies = {symbol: {'quoteAsset': 'USDT', 'contractType': 'PERPETUAL',
                               'precisions': {'price': 2, 'quantity': 3, 'quote': 8},
                               'info_server': {'status': 'TRADING'}} for symbol in symbols}
        output = Output()
        analyses = mock.Mock()
        analyses.isAttached.return_value = False
        configurations = mock.Mock()
        configurations.getConfiguration.return_value = None
        virtual_boundary = mock.Mock()
        last_klines = {}
        arguments = dict(ipcA = output, tmConfig = config, accountStorage = output,
                         currencies = currencies, currencies_lastKline = last_klines,
                         virtualServer = virtual_boundary, currencyAnalyses = analyses,
                         tradeConfigurations = configurations, localID = 'offline-cross-restart',
                         accountType = account.ACCOUNT_TYPE_VIRTUAL, buid = None, hashedPassword = b'offline')
        # Obtain persisted-shape fields through the real formatter, then restore
        # two pre-existing cross positions without opening any account database.
        formatted = account.Account(**arguments)
        stored = deepcopy(formatted.getAccountDescription())
        # Virtual persistence always has a numeric wallet for both base assets;
        # Account's formatter initially leaves its imported live balances unknown.
        for asset in stored['assets'].values():
            asset['crossWalletBalance'] = 0.0
        stored['assets']['USDT']['crossWalletBalance'] = 50.0
        for symbol, quantity, entry in (('BTCUSDT', 1.0, 100.0), ('ETHUSDT', 2.0, 50.0)):
            stored['positions'][symbol].update(quantity = quantity, entryPrice = entry,
                                                isolated = False, leverage = 5,
                                                isolatedWalletBalance = 0.0)
        restored = account.Account(**arguments, assets = deepcopy(stored['assets']),
                                   positions = deepcopy(stored['positions']))
        server = VirtualAccount(config, currencies, 'offline-cross-restart',
                                deepcopy(stored['assets']), deepcopy(stored['positions']))

        def receive(symbol, price):
            row = [1700000040, 1700000099, price, price, price, price, 1, 1, price, 1, price, True, 0]
            last_klines[symbol] = row
            server.onKlineStreamReceival(symbol, row)

        receive('BTCUSDT', 110.0)
        self.assertEqual(server.process(), [])
        partial_assets = {item['asset']: item for item in server.getAssets()}
        partial_positions = {item['symbol']: item for item in server.getPositions()}
        for field in ('marginBalance', 'walletBalance', 'availableBalance'):
            self.assertIsNone(partial_assets['USDT'][field])
        self.assertIsNotNone(partial_positions['BTCUSDT']['maintMargin'])
        self.assertIsNone(partial_positions['ETHUSDT']['maintMargin'])
        self.assertIsNone(partial_positions['ETHUSDT']['unrealizedProfit'])
        # Before the fix this exact public call raises None - float from
        # computeLiquidationPrice: a ready BTC position with unknown asset totals.
        restored.update(assets = server.getAssets(), positions = server.getPositions())
        partial = restored.getAccountDescription()
        self.assertEqual(partial['positions']['BTCUSDT']['quantity'], 1.0)
        self.assertIsNone(partial['assets']['USDT']['crossMaintenanceMargin'])
        self.assertIsNone(partial['positions']['BTCUSDT']['liquidationPrice'])
        self.assertIsNone(partial['positions']['BTCUSDT']['riskLevel'])

        receive('ETHUSDT', 55.0)
        self.assertEqual(server.process(), [])
        ready_assets = {item['asset']: item for item in server.getAssets()}
        ready_positions = {item['symbol']: item for item in server.getPositions()}
        # Cross initial margin is 110/5 + (2*55)/5 = 44, and total PNL is 20.
        self.assertEqual(ready_assets['USDT']['crossWalletBalance'], 50.0)
        self.assertEqual(ready_assets['USDT']['walletBalance'], 50.0)
        self.assertEqual(ready_assets['USDT']['marginBalance'], 70.0)
        self.assertEqual(ready_assets['USDT']['availableBalance'], 26.0)
        restored.update(assets = server.getAssets(), positions = server.getPositions())
        ready = restored.getAccountDescription()
        self.assertEqual(ready['assets']['USDT']['crossMaintenanceMargin'],
                         sum(item['maintMargin'] for item in ready_positions.values()))
        self.assertEqual(ready['assets']['USDT']['crossUnrealizedPNL'], 20.0)
        self.assertEqual(ready['assets']['USDT']['availableBalance'], 26.0)
        for symbol, quantity, entry in (('BTCUSDT', 1.0, 100.0), ('ETHUSDT', 2.0, 50.0)):
            with self.subTest(symbol = symbol):
                position = ready['positions'][symbol]
                self.assertEqual(position['quantity'], quantity)
                self.assertEqual(position['entryPrice'], entry)
                self.assertFalse(position['isolated'])
                self.assertTrue(math.isfinite(position['liquidationPrice']))
                self.assertGreater(position['liquidationPrice'], 0)
                self.assertTrue(math.isfinite(position['riskLevel']))
                self.assertFalse(position['_tradeHandlers'])
        self.assertFalse(virtual_boundary.mock_calls)
        self.assertFalse(output.errors)

    def testEquivalentTEFDecisionsAcrossCores(self):
        timestamp = int(time.time())//60*60
        for values in product((-1, 0, 1), ('BOTH', 'SHORT', 'LONG'),
                              (None, ('SHORT', timestamp-60), ('LONG', timestamp-60)),
                              (None, 0, 1), (False,), ('SPDDEFAULT', 'MMACDDEFAULT')):
            outcomes = []
            for module in (account, simulation):
                run, args, queue, tracker, output = decision(module, timestamp, *values)
                run(*args)
                self.assertFalse(output.errors, output.errors)
                # Live resolves ADAPTIVE pricing only at dispatch.
                fields = ('type', 'side', 'strategyID', 'tradeConfigurationCode', 'timestamp',
                          'sizeType', 'sizeValue', 'tefVal', 'reduceOnly', 'expiration')
                outcomes.append(([tuple(h[key] for key in fields) for h in queue], tracker))
            self.assertEqual(*outcomes, msg = str(values))

    def testNamedStrategySeesDetachedDataInBothCores(self):
        timestamp = int(time.time())//60*60
        observed = []

        class AccountReader(TradingStrategy):
            def evaluate(self, context, configuration, state):
                observed.append((context, configuration, state))
                state['count'] = state.get('count', 0)+1
                return [TradeHandler('ENTRY', 'BUY', 'QUANTITY', configuration.strategyParams.quantity)]

        for module in (account, simulation):
            run, args, queue, tracker, output = decision(module, timestamp, quantity = 0)
            worker = run.__self__
            configurations = (worker._Account__tradeConfigurations_loaded if module is account
                              else worker._Simulation__tradeConfigurations)
            tc = configurations['TEST']
            del tc['teff_functionType'], tc['teff_functionParams']
            tc.update(strategyType = 'reader', strategyParams = {'quantity': 0.125})
            with mock.patch('common.trade_strat.strategy_loader.getStrategy', return_value = AccountReader()):
                run(*args)
                run(*args)
            self.assertFalse(output.errors, output.errors)
            self.assertEqual([(h['strategyID'], h['sizeType'], h['sizeValue']) for h in queue],
                             [('reader', 'QUANTITY', .125)]*2)
            context, configuration, state = observed[-1]
            self.assertEqual(context.account.balance, 500)
            self.assertEqual(context.timestamp, timestamp)
            self.assertEqual(context.position.quantity, 0)
            self.assertEqual(context.market.currentPrice, 100)
            with self.assertRaises(TypeError):
                context.account.assets['USDT']['walletBalance'] = 0
            with self.assertRaises(TypeError):
                context.positions[SYMBOL]['quantity'] = 100
            with self.assertRaises(TypeError):
                configuration.strategyParams['quantity'] = 10
            state['count'] = 100
            self.assertEqual(tracker['strategyState']['reader']['count'], 2)
            self.assertEqual(tc['strategyParams']['quantity'], .125)

    def testDefaultStrategyBothCores(self):
        timestamp = int(time.time())//60*60
        for module in (account, simulation):
            run, args, queue, tracker, output = decision(module, timestamp)
            run(*args)
            self.assertFalse(output.errors, output.errors)
            self.assertEqual([(h['type'], h['side']) for h in queue],
                             [('CLEAR', 'SELL'), ('EXIT', 'BUY'), ('ENTRY', 'SELL')])
            self.assertEqual(tracker['teff_model']['tefVal_prev'], -0.909091)
            self.assertTrue(all(h['tefVal'] == -0.909091 for h in queue))

    @unittest.skipUnless(os.environ.get('ATM_STRATEGY_BASELINE') == '1' or
                         os.environ.get('ATM_STRATEGY_PRE_SWITCH') == '1', 'requires local Git baseline')
    def testBaseline(self):
        pre_switch = os.environ.get('ATM_STRATEGY_PRE_SWITCH') == '1'
        revision = '68c2add' if pre_switch else BASELINE
        timestamp = int(time.time())//60*60
        for module in ((account,) if pre_switch else (account, simulation)):
            sources = (original(module, revision), module)
            flags = [None, ('SHORT', timestamp-60), ['LONG', timestamp-60]]
            cases = 0
            for values in product((-1, 0, 1), ('BOTH', 'SHORT', 'LONG'), flags, (None, 0, 1),
                                  (False, True) if module is account else (False,), ('SPDDEFAULT', 'MMACDDEFAULT')):
                results = []
                for source in sources:
                    run, args, queue, tracker, output = decision(source, timestamp, *values,
                                                                paper_diagnostic = pre_switch)
                    run(*args)
                    self.assertFalse(output.errors, output.errors)
                    results.append(([tuple(h.get(key) for key in ('type', 'side', 'tefVal', 'timestamp', 'id',
                                     'orderType', 'price')) for h in queue], tracker))
                self.assertEqual(*results, msg = str(values))
                cases += 1
            timings = [[], []]
            runners = [decision(source, timestamp, paper_diagnostic = pre_switch) for source in sources]
            for sample in range(21):
                for index in ((0, 1) if sample%2 == 0 else (1, 0)):
                    run, args, queue, tracker, output = runners[index]
                    start = time.perf_counter_ns()
                    for _ in range(100):
                        run(*args)
                        queue.clear()
                    elapsed = time.perf_counter_ns()-start
                    self.assertFalse(output.errors, output.errors)
                    if sample:
                        timings[index].append(elapsed/100000)
            print(module.__name__, cases, 'matching decisions, 20 x 100 evaluations, mean/median us',
                  [(round(mean(t), 3), round(median(t), 3)) for t in timings])
            if pre_switch:
                print('pre-switch comparison', revision, 'vs current;',
                      'live identity=VIRTUAL/ATM_PAPER_03' if module is account else 'research fixture unchanged')
