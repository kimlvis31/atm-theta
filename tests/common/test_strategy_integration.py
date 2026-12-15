"""Compare the original and current TEF decision paths without running a core."""
from collections import deque
from itertools import product
from pathlib import Path
from statistics import mean, median
from types import ModuleType
from unittest import mock
import os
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
