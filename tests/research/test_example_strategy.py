"""Offline loader coverage for the example strategy.

Usage: from the Research console, run
``simulation batch start --file example_batch.json``. The batch compares three
close-change thresholds with the SPDDEFAULT TEF baseline while SWING analysis
is enabled. This is a research simulation example, not trading advice.

Checkpoint fields: previousClose and previousTimestamp define the next
close-to-close comparison; lastDecisionTimestamp, lastChange, lastSignal and
lastReason explain the most recent decision and suppression.
"""
from collections import deque
from types import SimpleNamespace
import time
import unittest

from live.core.trading.accounts import account
from research.core.simulation import simulation
from common.trade_strat.strategy_loader import getStrategy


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


def _decision(module):
    output = Output()
    configuration = {'TEST': {'orderType': 'ADAPTIVE', 'orderOffset': 0.01, 'leverage': 2,
                              'direction': 'BOTH', 'postStopLossReentry': False,
                              'strategyType': 'example_momentum',
                              'strategyParams': {'threshold': 0.01, 'quantity': 0.125}}}
    position = {'quantity': 0, 'quoteAsset': 'USDT', 'entryPrice': None,
                'currentPrice': None, 'tradeStatus': True, 'reduceOnly': False,
                'tradeConfigurationCode': 'TEST', 'tradeControlTracker': {},
                '_tradeHandlers': deque(), '_orderCreationRequest': None, '_tradeHandlers_genCounter': 0}
    positions = {SYMBOL: position}
    assets = {'USDT': {'availableBalance': 200, 'walletBalance': 500}}
    from common.trade_core.trade_control_tracker import getInitializedTradeControlTracker
    tracker = getInitializedTradeControlTracker()
    queue = position['_tradeHandlers']
    if module is account:
        worker = module.Account.__new__(module.Account)
        worker._Account__assets = assets
        worker._Account__positions = positions
        worker._Account__tradeConfigurations_loaded = configuration
        worker._Account__tradeStatus = True
        worker._Account__localID = 'offline'
        worker._Account__logger = output.log
        worker._Account__ipcA = worker._Account__accountStorage = output
        run = worker._Account__handleAnalysisResult
        def tick(timestamp, price):
            position['currentPrice'] = price
            return run(SYMBOL, {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': price})
    else:
        worker = module.Simulation.__new__(module.Simulation)
        worker._Simulation__assets = assets
        worker._Simulation__positions = positions
        worker._Simulation__positions_def = {SYMBOL: {'quoteAsset': 'USDT', 'precisions': {'price': 2, 'quantity': 3},
                                                       'tradeConfigurationCode': 'TEST'}}
        worker._Simulation__tradeConfigurations = configuration
        worker._Simulation__orders = {}
        worker._Simulation__simulationCode = 'offline'
        worker.simulatorIndex = 0
        run = worker._Simulation__handleAnalysisResults
        def tick(timestamp, price):
            position['currentPrice'] = price
            position['GR'] = (timestamp, timestamp)
            return run(timestamp, {SYMBOL: {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': price}})
    position['tradeControlTracker'] = tracker
    return tick, queue, tracker, output


class ExampleStrategyTests(unittest.TestCase):
    def testActualLoaderProducesSameFirstSignalAndDuplicateMinuteResultInBothCores(self):
        timestamp = int(time.time()) // 60 * 60 - 60
        outcomes = []
        for module in (account, simulation):
            tick, queue, tracker, output = _decision(module)
            tick(timestamp, 100)
            baselineState = tracker['strategyState']['example_momentum']
            queue.clear()
            tick(timestamp + 60, 101.1)
            signalState = tracker['strategyState']['example_momentum']
            self.assertEqual([(item['type'], item['side'], item['sizeType'], item['sizeValue'])
                              for item in queue], [('ENTRY', 'BUY', 'QUANTITY', 0.125)])
            signalHandlers = [(item['type'], item['side'], item['sizeValue']) for item in queue]
            queue.clear()
            tick(timestamp + 60, 104)
            duplicateState = tracker['strategyState']['example_momentum']
            self.assertEqual(list(queue), [])
            self.assertFalse(output.errors)
            outcomes.append((signalHandlers, baselineState, signalState, duplicateState))
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(outcomes[0][3]['lastReason'], 'duplicate_or_out_of_order_minute')

    def testRejectsInvalidParametersAndMarketData(self):
        strategy = getStrategy('example_momentum')
        context = SimpleNamespace(timestamp=60, analysis={'KLINE_CLOSEPRICE': 100},
                                  position={'quantity': 0}, orders={}, symbol=SYMBOL)
        for parameters in ({'threshold': 0, 'quantity': 1},
                           {'threshold': 0.01, 'quantity': float('nan')},
                           {'threshold': 0.01, 'quantity': 1, 'extra': 1}):
            config = SimpleNamespace(strategyParams=parameters)
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                strategy.evaluate(context, config, {})
        config = SimpleNamespace(strategyParams={'threshold': 0.01, 'quantity': 1})
        context.analysis = {'KLINE_CLOSEPRICE': float('inf')}
        with self.assertRaisesRegex(ValueError, 'KLINE_CLOSEPRICE'):
            strategy.evaluate(context, config, {})


if __name__ == '__main__':
    unittest.main()
