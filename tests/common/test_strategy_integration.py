"""Compare the original and current TEF decision paths without running a core."""
from collections import deque
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import mean, median
from types import ModuleType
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


def original(module):
    path = Path(module.__file__).relative_to(ROOT)
    source = subprocess.check_output(['git', '--no-replace-objects', 'show', BASELINE + ':' + path.as_posix()], cwd = ROOT)
    baseline = ModuleType('original_' + module.__name__)
    baseline.__file__ = module.__file__
    exec(compile(source, str(path), 'exec'), baseline.__dict__)
    return baseline


def decision(module, timestamp, quantity = 1, direction = 'BOTH', stopped = None, swing = 1, expired = False,
             model = 'SPDDEFAULT'):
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

    @unittest.skipUnless(os.environ.get('ATM_STRATEGY_BASELINE') == '1', 'requires local Git baseline')
    def testBaseline(self):
        timestamp = int(time.time())//60*60
        for module in (account, simulation):
            sources = (original(module), module)
            flags = [None, ('SHORT', timestamp-60), ['LONG', timestamp-60]]
            cases = 0
            for values in product((-1, 0, 1), ('BOTH', 'SHORT', 'LONG'), flags, (None, 0, 1),
                                  (False, True) if module is account else (False,), ('SPDDEFAULT', 'MMACDDEFAULT')):
                results = []
                for source in sources:
                    run, args, queue, tracker, output = decision(source, timestamp, *values)
                    run(*args)
                    self.assertFalse(output.errors, output.errors)
                    results.append(([tuple(h.get(key) for key in ('type', 'side', 'tefVal', 'timestamp', 'id',
                                     'orderType', 'price')) for h in queue], tracker))
                self.assertEqual(*results, msg = str(values))
                cases += 1
            timings = [[], []]
            runners = [decision(source, timestamp) for source in sources]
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
