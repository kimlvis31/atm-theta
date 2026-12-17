"""Compare the original and current TEF decision paths without running a core."""
from collections import deque
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import mean, median
from types import ModuleType, SimpleNamespace
from unittest import mock
import os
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
