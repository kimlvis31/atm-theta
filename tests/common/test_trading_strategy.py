"""Shared strategy safety, legacy TEF decisions and loader selection."""
from copy import deepcopy
from collections import deque
from dataclasses import FrozenInstanceError, replace
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
import json
import math
import os
import statistics
import subprocess
import sys
import time
import unittest
from unittest import mock

import numpy

from common.trade_core.trade_control_tracker import copyTradeControlTracker, getInitializedTradeControlTracker
from common.trade_core.trade_handler import TradeHandler
from common.trade_strat import strategy_loader, teffunctions
from common.trade_strat.configuration import copyStrategySettings
from common.trade_strat.strategy import TradingStrategy, _TEFResult, evaluateStrategy, evaluateTradingDecision
from common.trade_strat.trading_context import createTradingContext, prepareTradingInputs


def context(quantity = 0, timestamp = 200, **positionFields):
    return createTradingContext('BTCUSDT', timestamp, {'OPENTIME': timestamp, 'SIGNAL': 1},
                                {'USDT': {'walletBalance': 1000}},
                                {'BTCUSDT': {'quoteAsset': 'USDT', 'quantity': quantity,
                                             'tradeStatus': True, **positionFields}})


def configuration(**fields):
    return {'teff_functionType': 'TEST', 'teff_functionParams': (1, 2),
            'direction': 'BOTH', 'postStopLossReentry': False, **fields}


class ConstantStrategy(TradingStrategy):
    def __init__(self, handlers):
        self.handlers = handlers

    def evaluate(self, context, configuration, state):
        state['calls'] = state.get('calls', 0) + 1
        return self.handlers


class TradingStrategyTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_PAPER_READONLY_COMPARE') == '1',
                         'Opt-in offline fixed-baseline/current readonly comparison')
    def testPaperReadonlyBeforeAfterComparison(self):
        """Run unchanged 5cc1394/current sources in isolated in-memory modules.

        sys.modules selects each version before timing; measured imports use
        the interpreter's ordinary import path with no custom import hook.
        Production function bodies and source files are unchanged.
        Preparation and complete decision timings overlap; do not add them.
        TEF preparation compares its original two freeze operations with the
        new shared boundary. Neither preparation timing includes model copies.
        """
        project = Path(__file__).resolve().parents[2]
        paths = {
            'common.trade_strat.trading_context': 'src/common/trade_strat/trading_context.py',
            'common.trade_strat.strategy': 'src/common/trade_strat/strategy.py',
            'common.trade_strat.strategy_loader': 'src/common/trade_strat/strategy_loader.py',
            'common.trade_strat.strategy_state': 'src/common/trade_strat/strategy_state.py',
            'data.common.trading_strategies.tef.strategy': 'sys/data/common/trading_strategies/tef/strategy.py',
            'data.common.trading_strategies.example_momentum.strategy': 'sys/data/common/trading_strategies/example_momentum/strategy.py'}
        baseline = '5cc1394'
        runtimes = {}
        for label in (baseline, 'current'):
            modules = {name: ModuleType(name) for name in paths}
            with mock.patch.dict(sys.modules, modules):
                for name, path in paths.items():
                    source = (subprocess.run(['git', 'show', baseline + ':' + path], cwd = project,
                              check = True, capture_output = True, encoding = 'utf-8').stdout
                              if label == baseline else (project / path).read_text(encoding = 'utf-8'))
                    namespace = modules[name].__dict__
                    namespace.update(__file__ = str(project / path), __package__ = name.rpartition('.')[0])
                    exec(compile(source, '<' + label + ' ' + path + '>', 'exec'), namespace)
            class AccountStrategy(modules['common.trade_strat.strategy'].TradingStrategy):
                def evaluate(self, ctx, cfg, state):
                    state['positionCount'] = len(ctx.positions)
                    state['totalBalance'] = sum(asset.get('walletBalance', 0)
                                                for asset in ctx.account.assets.values())
                    return (TradeHandler('ENTRY', 'BUY', sizeValue = .25),)
            loader = modules['common.trade_strat.strategy_loader']
            for name, cls in (('tef', modules['data.common.trading_strategies.tef.strategy'].Strategy),
                              ('example_momentum', modules['data.common.trading_strategies.example_momentum.strategy'].Strategy),
                              ('account_test', AccountStrategy)):
                loader._STRATEGIES[(str(loader.STRATEGY_DIRECTORY), name)] = cls
            runtimes[label] = modules

        assets = {'USDT': {'walletBalance': 100000.0, 'crossWalletBalance': 100000.0,
                           'availableBalance': 100000.0, 'allocationRatio': 1.0},
                  'BTC': {'walletBalance': 2.0}}
        inactive = {'contractType': 'PERPETUAL', 'quoteAsset': 'USDT',
                    'precisions': {'price': 2, 'quantity': 3, 'quote': 8},
                    'tradeStatus': False, 'reduceOnly': False, 'stopTradeOnFSL': True,
                    'stopTradeOnUnknownTrade': True, 'tradable': False,
                    'currencyAnalysisCode': None, 'tradeConfigurationCode': None,
                    'quantity': None, 'entryPrice': None, 'leverage': 1, 'isolated': True,
                    'isolatedWalletBalance': None, 'positionInitialMargin': None,
                    'openOrderInitialMargin': None, 'maintenanceMargin': None,
                    'currentPrice': None, 'unrealizedPNL': None, 'liquidationPrice': None,
                    'assumedRatio': 0, 'allocatedBalance': 0,
                    'maxAllocatedBalance': float('inf'), 'weightedAssumedRatio': None,
                    'commitmentRate': None, 'riskLevel': None}
        symbols = tuple('SYNTH%03dUSDT' % index for index in range(50))
        positions = {symbol: dict(inactive, quantity = 0, tradeStatus = True, tradable = True,
                                 currentPrice = 101.0, leverage = 2, isolated = False,
                                 currencyAnalysisCode = 'PAPER_' + symbol,
                                 tradeConfigurationCode = 'PAPER_T03', assumedRatio = .02,
                                 maxAllocatedBalance = 2000.0) for symbol in symbols}
        positions.update(('INACTIVE%03dUSDT' % index, dict(inactive)) for index in range(913))
        analyses = tuple({'OPENTIME': 200 + index * 60, 'KLINE_CLOSEPRICE': 101.0 + index,
                          'KLINE_OPENPRICE': 100.0 + index} for index in range(25))
        original = deepcopy((assets, positions, analyses))
        extended = os.environ.get('ATM_PAPER_READONLY_EXTENDED') == '1'
        started = time.perf_counter()
        for strategyName in ('tef', 'account_test', 'example_momentum'):
            cfg = configuration(strategyType = strategyName,
                                strategyParams = {'threshold': .0005, 'quantity': 1000000.0}
                                if strategyName == 'example_momentum' else {})
            def getTEF(params, linearizedAnalysis, tcTracker_model):
                tcTracker_model['calls'] = tcTracker_model.get('calls', 0) + 1
                return 'LONG', .5
            for batchSize in (1, 25):
                selected = tuple(zip(symbols[:batchSize], analyses))
                seeds = {}
                with mock.patch.dict(teffunctions.TEFFUNCTIONS_GET_TEF, {'TEST': getTEF}):
                    for label, modules in runtimes.items():
                        decision = modules['common.trade_strat.strategy'].evaluateTradingDecision
                        seeds[label] = {}
                        with mock.patch.dict(sys.modules, modules):
                            for symbol, _ in selected:
                                tracker = getInitializedTradeControlTracker()
                                decision(symbol, 140, {'OPENTIME': 140, 'KLINE_CLOSEPRICE': 100.0},
                                         assets, positions, cfg, tracker)
                                seeds[label][symbol] = tracker
                    self.assertEqual(seeds[baseline], seeds['current'])
                    modes = [('standard', 10, 1)]
                    if extended:
                        modes.append(('extended', 100 if strategyName == 'tef' else (150 if batchSize == 1 else 20),
                                      (1000 if batchSize == 1 else 40) if strategyName == 'tef' else 1))
                    for mode, repetitions, batchRepeats in modes:
                        samples = {label: {'preparation': [], 'decision': []} for label in runtimes}
                        for repetition in range(repetitions):
                            outcomes = {}
                            order = tuple(runtimes) if repetition % 2 == 0 else tuple(reversed(runtimes))
                            for label in order:
                                modules = runtimes[label]
                                contextModule = modules['common.trade_strat.trading_context']
                                strategyModule = modules['common.trade_strat.strategy']
                                # Switch modules outside timing; ordinary interpreter imports remain intact.
                                with mock.patch.dict(sys.modules, modules):
                                    for path in (('preparation', 'decision') if repetition % 2 == 0
                                                 else ('decision', 'preparation')):
                                        trackers = [deepcopy(seeds[label]) for _ in range(batchRepeats)]
                                        results = [None] * (batchSize * batchRepeats)
                                        result = None
                                        resultIndex = 0
                                        tick = time.perf_counter_ns()
                                        for batchIndex in range(batchRepeats):
                                            for symbol, analysis in selected:
                                                if path == 'decision':
                                                    result = strategyModule.evaluateTradingDecision(symbol,
                                                        analysis['OPENTIME'], analysis, assets, positions, cfg,
                                                        trackers[batchIndex][symbol])
                                                elif label == 'current':
                                                    result = contextModule.prepareTradingInputs(symbol,
                                                        analysis['OPENTIME'], analysis, assets, positions,
                                                        scope = 'SYMBOL' if strategyName == 'example_momentum' else 'ACCOUNT',
                                                        tef = strategyName == 'tef', params = cfg['teff_functionParams'])
                                                elif strategyName == 'tef':
                                                    result = (strategyModule._freezeTEFAnalysis(analysis),
                                                              strategyModule._freezeTEFParams(cfg['teff_functionParams']))
                                                else:
                                                    result = contextModule.createTradingContext(symbol,
                                                        analysis['OPENTIME'], analysis, assets, positions)
                                                if path == 'decision':
                                                    results[resultIndex] = result
                                                resultIndex += 1
                                        samples[label][path].append((time.perf_counter_ns() - tick) / 1000000)
                                        # Account snapshots are released sequentially, keeping only the last.
                                        outcomes[label, path] = ((results, trackers) if path == 'decision' else
                                                                 result)
                            self.assertEqual(outcomes[baseline, 'decision'], outcomes['current', 'decision'])
                            # Every repeated batch must also reproduce the first batch's decisions and state.
                            for label in runtimes:
                                results, trackers = outcomes[label, 'decision']
                                for batchIndex in range(batchRepeats):
                                    self.assertEqual(results[batchIndex * batchSize:(batchIndex + 1) * batchSize],
                                                     results[:batchSize])
                                    self.assertEqual(trackers[batchIndex], trackers[0])
                            old, new = outcomes[baseline, 'preparation'], outcomes['current', 'preparation']
                            if strategyName == 'example_momentum':
                                self.assertEqual((old.analysis, old.market, old.position, old.orders,
                                                  old.account.balance, old.account.assets.USDT),
                                                 (new.analysis, new.market, new.position, new.orders,
                                                  new.account.balance, new.account.assets.USDT))
                                self.assertEqual((len(old.positions), len(new.positions)), (963, 1))
                            else:
                                self.assertEqual(old, new)
                            self.assertEqual((assets, positions, analyses), original)
                            self.assertLess(time.perf_counter() - started, 300 if extended else 60,
                                            'Readonly comparison exceeded its soft budget')
                        def summary(values):
                            return {'samples': len(values), 'mean_ms': statistics.mean(values),
                                    'median_ms': statistics.median(values), 'batch_ms_in_order': values,
                                    'mean_per_decision_ms': statistics.mean(values) / (batchSize * batchRepeats),
                                    'median_per_decision_ms': statistics.median(values) / (batchSize * batchRepeats)}
                        print(json.dumps({'event': 'paper_readonly_before_after', 'baseline': baseline,
                              'strategy': strategyName, 'positions': 963, 'active_positions': 50,
                              'batch_size': batchSize, 'synthetic': True, 'warm_loader': True,
                              'mode': mode, 'batches_per_sample': batchRepeats,
                              'decisions_per_sample': batchSize * batchRepeats,
                              'total_decisions_per_path_and_version': repetitions * batchSize * batchRepeats,
                              'measurement_order': 'AB/BA; preparation/decision order also alternates',
                              'import_mode': 'ordinary interpreter imports; sys.modules switched before timing',
                              'gc_policy': 'unchanged; collection time included; no sample exclusions',
                              'timings': {label: {path: summary(values) for path, values in paths.items()}
                                          for label, paths in samples.items()},
                              'decision_and_tracker_equal': True, 'inputs_unchanged': True,
                              'preparation_scope': 'TEF analysis/params freezing; otherwise context construction',
                              'scope': 'common functions; excludes queue, persistence and handler execution'},
                              sort_keys = True), flush = True)

    def testSymbolContextIsDetachedAndReflectsLiveAndResearchUpdates(self):
        assets = {'USDT': {'walletBalance': 1000}, 'BTC': {'walletBalance': 2}}
        analysis = {'OPENTIME': 200, 'nested': {'values': [1, 2]}}
        order = {'type': 'LIMIT', 'side': 'BUY', 'quantity': 3, 'price': 99}
        request = {'status': 'RESTING', 'orderParams': order, 'executedQuantity': 1,
                   'strategyID': 'example_momentum', 'tradeConfigurationCode': 'TEST'}
        positions = {'BTCUSDT': {'quantity': 0, 'quoteAsset': 'USDT', 'tradeStatus': True,
                                'precisions': {'price': 2}, '_orderCreationRequest': request},
                     'ETHUSDT': {'quantity': 4, 'quoteAsset': 'USDT'}}
        old = createTradingContext('BTCUSDT', 200, analysis, assets, positions, scope = 'SYMBOL')
        self.assertEqual(set(old.positions), {'BTCUSDT'})
        self.assertEqual(set(old.account.assets), {'USDT'})
        self.assertEqual(old.orders.BTCUSDT.remainingQuantity, 2)
        for record, field in ((old.position, 'quantity'), (old.position.precisions, 'price'),
                              (old.account.assets.USDT, 'walletBalance'),
                              (old.orders.BTCUSDT, 'quantity')):
            with self.assertRaises(TypeError):
                record[field] = 99
        with self.assertRaises(TypeError):
            old.analysis.nested['values'][0] = 99
        positions['BTCUSDT']['quantity'] = 2
        positions['BTCUSDT']['precisions']['price'] = 3
        assets['USDT']['walletBalance'] = 800
        request['executedQuantity'] = 2
        order['price'] = 98
        analysis['nested']['values'][0] = 3
        current = prepareTradingInputs('BTCUSDT', 260, analysis, assets, positions, scope = 'SYMBOL')
        self.assertEqual((old.position.quantity, old.position.precisions.price,
                          old.account.balance, old.orders.BTCUSDT.price,
                          old.orders.BTCUSDT.remainingQuantity, old.analysis.nested['values']),
                         (0, 2, 1000, 99, 2, (1, 2)))
        self.assertEqual((current.position.quantity, current.position.precisions.price,
                          current.account.balance, current.orders.BTCUSDT.price,
                          current.orders.BTCUSDT.remainingQuantity, current.analysis.nested['values']),
                         (2, 3, 800, 98, 1, (3, 2)))
        # Research keeps static fields in definitions and orders in a separate store.
        definitions = {'BTCUSDT': {'quoteAsset': 'USDT', 'tradeStatus': True,
                                  'precisions': {'price': 4}, 'leverage': 2}}
        research = {'BTCUSDT': {'quantity': 1, '_orderCreationRequest': {'orderCode': ('BTCUSDT', 1)}}}
        orders = {('BTCUSDT', 1): dict(order)}
        previous = prepareTradingInputs('BTCUSDT', 200, analysis, assets, research,
                                        orders = orders, positionDefinitions = definitions, scope = 'SYMBOL')
        self.assertEqual(previous.position.leverage, 2)
        self.assertEqual(previous.orders.BTCUSDT.remainingQuantity, 3)
        definitions['BTCUSDT']['precisions']['price'] = 5
        research['BTCUSDT']['quantity'] = 2
        orders[('BTCUSDT', 1)]['quantity'] = 4
        updated = prepareTradingInputs('BTCUSDT', 260, analysis, assets, research,
                                       orders = orders, positionDefinitions = definitions, scope = 'SYMBOL')
        self.assertEqual((previous.position.quantity, previous.position.precisions.price,
                          previous.orders.BTCUSDT.quantity), (1, 4, 3))
        self.assertEqual((updated.position.quantity, updated.position.precisions.price,
                          updated.orders.BTCUSDT.quantity), (2, 5, 4))

    def testSymbolStrategySkipsUnrelatedAccountDataAndDefaultRemainsAccount(self):
        test = self
        captured = []
        class SymbolStrategy(TradingStrategy):
            contextScope = 'SYMBOL'
            def evaluate(self, ctx, config, state):
                captured.append(ctx)
                test.assertEqual(set(ctx.positions), {'BTCUSDT'})
                test.assertEqual(set(ctx.account.assets), {'USDT'})
                return ()
        positions = {'BTCUSDT': {'quantity': 0, 'quoteAsset': 'USDT'}, 'UNRELATED': object()}
        assets = {'USDT': {'walletBalance': 1000}, 'UNRELATED': object()}
        with mock.patch.object(strategy_loader, 'getStrategy', return_value = SymbolStrategy()):
            self.assertEqual(evaluateTradingDecision('BTCUSDT', 200, {}, assets, positions,
                             configuration(strategyType = 'custom'), getInitializedTradeControlTracker()), ())
        self.assertEqual(captured[0].account.balance, 1000)
        self.assertEqual(TradingStrategy.contextScope, 'ACCOUNT')
        with mock.patch.object(strategy_loader, 'getStrategy', return_value = ConstantStrategy(())):
            with self.assertRaises(TypeError):
                evaluateTradingDecision('BTCUSDT', 200, {}, assets, positions,
                                        configuration(strategyType = 'custom'), getInitializedTradeControlTracker())
        analysis, params = {'nested': [1]}, {'weights': [2]}
        preparedAnalysis, preparedParams = prepareTradingInputs('BTCUSDT', 200, analysis, object(), object(),
                                         orders = object(), positionDefinitions = object(), tef = True, params = params)
        analysis['nested'][0], params['weights'][0] = 9, 9
        self.assertEqual(preparedAnalysis.nested, (1,))
        self.assertEqual(preparedParams.weights, (2,))
        with self.assertRaises(TypeError):
            preparedParams.weights[0] = 3

    def testExampleSymbolDecisionsAndTrackerMatchFullContext(self):
        config = configuration(strategyType = 'example_momentum',
                               strategyParams = {'threshold': .01, 'quantity': .125})
        assets = {'USDT': {'walletBalance': 1000}, 'BTC': {'walletBalance': 2}}
        positions = {'BTCUSDT': {'quantity': 0, 'quoteAsset': 'USDT', 'tradeStatus': True},
                     'ETHUSDT': {'quantity': 4, 'quoteAsset': 'USDT'}}
        fullTracker, symbolTracker = getInitializedTradeControlTracker(), getInitializedTradeControlTracker()
        for timestamp, close, quantity, pending in ((140, 100, 0, False), (200, 103, 0, False),
                (260, 99, 2, False), (320, 103, -2, False), (380, 107, 0, True),
                (440, 107.01, 0, False), (440, 108, 0, False)):
            positions['BTCUSDT']['quantity'] = quantity
            positions['BTCUSDT']['_orderCreationRequest'] = (
                {'status': 'RESTING', 'orderParams': {'side': 'BUY', 'type': 'LIMIT',
                 'quantity': 1, 'price': 100}} if pending else None)
            analysis = {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': close}
            before = deepcopy((assets, positions, config, analysis))
            full = evaluateStrategy(createTradingContext('BTCUSDT', timestamp, analysis, assets, positions),
                                    config, fullTracker)
            selected = evaluateTradingDecision('BTCUSDT', timestamp, analysis, assets, positions,
                                               config, symbolTracker)
            self.assertEqual(selected, full)
            self.assertEqual(symbolTracker, fullTracker)
            self.assertEqual((assets, positions, config, analysis), before)

    @unittest.skipUnless(os.environ.get('ATM_PAPER_CONTEXT_TIMING') == '1',
                         'Opt-in offline context/decision timing diagnostic')
    def testPaperContextTiming(self):
        """Synthetic PAPER_T03 inputs; no Account, storage, IPC or order execution.

        Context-only and complete decision timings overlap: do not add them.
        Samples exclude fixture construction, validation and tracker copies.
        This does not measure the live queue, persistence or handler execution.
        """
        config = {'isolated': False, 'direction': 'BOTH', 'orderOffset': .0002,
                  'fullStopLossImmediate': .04, 'fullStopLossClose': .025,
                  'postStopLossReentry': True, 'leverage': 2, 'orderType': 'MARKET',
                  'strategyType': 'example_momentum',
                  'strategyParams': {'threshold': .0005, 'quantity': 1000000.0}}
        assets = {'USDT': {'walletBalance': 100000.0, 'crossWalletBalance': 100000.0,
                           'allocationRatio': 1.0}}
        symbols = ('ETCUSDT',) + tuple('SYNTH%02dUSDT' % i for i in range(1, 50))
        analyses = tuple({'OPENTIME': 200 + 60 * i, 'KLINE_CLOSEPRICE': 101.0 + i,
                          'KLINE_OPENPRICE': 100.0 + i} for i in range(33))
        initialAnalysis = {'OPENTIME': 140, 'KLINE_CLOSEPRICE': 100.0,
                           'KLINE_OPENPRICE': 99.0}
        started = time.perf_counter()
        # Single-symbol scaling; batches of distinct symbols within a 50-position account.
        cases = [(n, 1, 0) for n in (1, 10, 50)]
        cases += [(50, batch, history) for history in (0, 1440) for batch in (17, 25, 33)]
        cases += [(50, 1, 1440)]
        for positionCount, batchSize, historySize in cases:
            selected = symbols[:batchSize]
            positions = {symbol: {'quoteAsset': 'USDT', 'quantity': 0.0,
                         'tradeStatus': True, 'tradable': True, 'currentPrice': 101.0,
                         'leverage': 2, 'isolated': False,
                         'currencyAnalysisCode': 'PAPER_' + symbol,
                         'tradeConfigurationCode': 'PAPER_T03',
                         'assumedRatio': 1.0 / positionCount, 'maxAllocatedBalance': 2000.0,
                         'tradeControlTracker': getInitializedTradeControlTracker(),
                         '_linearizedAnalyses': deque(initialAnalysis.copy() for _ in
                                                     range(historySize if symbol != symbols[0] else 0))}
                         for symbol in symbols[:positionCount]}
            before = deepcopy((assets, positions, config, analyses))
            baselines = {}
            for symbol in selected:
                tracker = getInitializedTradeControlTracker()
                self.assertEqual(evaluateTradingDecision(symbol, 140, initialAnalysis, assets,
                                 positions, config, tracker), ())
                baselines[symbol] = tracker
            expected = []
            for symbol, analysis in zip(selected, analyses):
                ctx = createTradingContext(symbol, analysis['OPENTIME'], analysis, assets, positions)
                self.assertEqual(len(ctx.positions), positionCount)
                self.assertNotIn('_linearizedAnalyses', ctx.positions[symbol])
                with self.assertRaises(TypeError):
                    ctx.position['quantity'] = 99
                expected.append(evaluateStrategy(ctx, config, deepcopy(baselines[symbol])))
            contextSamples, decisionSamples, elapsedSamples = [], [], []
            # Fixed ceiling and shared soft budget keep opt-in diagnostics low load.
            for repetition in range(12):
                trackers = {symbol: deepcopy(baselines[symbol]) for symbol in selected}
                outputs = {}
                for path in (('context', 'decision') if repetition % 2 == 0 else ('decision', 'context')):
                    # Release the preceding result outside the measured section.
                    result = None
                    tick = time.perf_counter_ns()
                    if path == 'context':
                        result = [createTradingContext(symbol, analysis['OPENTIME'], analysis,
                                  assets, positions) for symbol, analysis in zip(selected, analyses)]
                    else:
                        result = [evaluateTradingDecision(symbol, analysis['OPENTIME'], analysis,
                                  assets, positions, config, trackers[symbol])
                                  for symbol, analysis in zip(selected, analyses)]
                    milliseconds = (time.perf_counter_ns() - tick) / 1000000
                    (contextSamples if path == 'context' else decisionSamples).append(milliseconds)
                    outputs[path] = result
                self.assertEqual(outputs['decision'], expected)
                self.assertTrue(all(result[-1].action == 'ENTRY' and result[-1].side == 'BUY'
                                    for result in outputs['decision']))
                self.assertTrue(all(trackers[symbol]['strategyState']['example_momentum']
                                    ['previousTimestamp'] == analysis['OPENTIME']
                                    for symbol, analysis in zip(selected, analyses)))
                elapsedSamples.append(time.perf_counter() - started)
                if repetition >= 2 and elapsedSamples[-1] >= 9:
                    break
            self.assertEqual((assets, positions, config, analyses), before)
            def summary(samples):
                ordered = sorted(samples)
                return {'repetitions': len(samples), 'mean_ms': statistics.mean(samples),
                        'median_ms': statistics.median(samples),
                        'p95_ms': ordered[math.ceil(.95 * len(samples)) - 1],
                        'max_ms': max(samples), 'batch_ms_in_order': samples,
                        'mean_per_decision_ms': statistics.mean(samples) / batchSize}
            print(json.dumps({'event': 'paper_context_timing', 'strategy': 'example_momentum',
                  'configuration': 'PAPER_T03', 'synthetic': True, 'positions': positionCount,
                  'batch_size': batchSize, 'selected_symbols': selected,
                  'other_symbol_history_rows': historySize,
                  'createTradingContext': summary(contextSamples),
                  'evaluateTradingDecision_including_context': summary(decisionSamples),
                  'elapsed_seconds_in_order': elapsedSamples,
                  'decision_matches_full_evaluation': True, 'inputs_unchanged': True,
                  'context_immutable': True, 'p95_method': 'nearest_rank',
                  'scope': 'common functions only; excludes queue, persistence and handler execution'},
                  sort_keys = True), flush = True)

    @unittest.skipUnless(os.environ.get('ATM_PAPER_CONTEXT_TIMING') == '1' and
                         os.environ.get('ATM_PAPER_CONTEXT_FULL') == '1',
                         'Additional opt-in offline 50/963-position comparison')
    def testPaperContextFullAccountTiming(self):
        """Compare identical active positions with 913 inactive public records.

        No history is allocated. Contexts are released one at a time, matching
        sequential decisions without retaining a batch of account snapshots.
        Context and complete decision timings overlap and must not be added.
        """
        config = configuration(strategyType = 'example_momentum',
                               strategyParams = {'threshold': .0005, 'quantity': 1000000.0})
        assets = {'USDT': {'walletBalance': 100000.0, 'crossWalletBalance': 100000.0,
                           'availableBalance': 100000.0, 'allocationRatio': 1.0}}
        symbols = ('ETCUSDT',) + tuple('SYNTH%02dUSDT' % i for i in range(1, 50))
        # Public defaults from live Account.__formatNewPosition; fields selected
        # by trading_context._POSITION_FIELDS, plus its nested precisions.
        inactive = {'contractType': 'PERPETUAL', 'quoteAsset': 'USDT',
                    'precisions': {'price': 2, 'quantity': 3, 'quote': 8},
                    'tradeStatus': False, 'reduceOnly': False, 'stopTradeOnFSL': True,
                    'stopTradeOnUnknownTrade': True, 'tradable': False,
                    'currencyAnalysisCode': None, 'tradeConfigurationCode': None,
                    'quantity': None, 'entryPrice': None, 'leverage': 1, 'isolated': True,
                    'isolatedWalletBalance': None, 'positionInitialMargin': None,
                    'openOrderInitialMargin': None, 'maintenanceMargin': None,
                    'currentPrice': None, 'unrealizedPNL': None, 'liquidationPrice': None,
                    'assumedRatio': 0, 'allocatedBalance': 0,
                    'maxAllocatedBalance': float('inf'), 'weightedAssumedRatio': None,
                    'commitmentRate': None, 'riskLevel': None}
        active = {symbol: dict(inactive, tradeStatus = True, tradable = True,
                              quantity = 0.0, currentPrice = 101.0, leverage = 2,
                              isolated = False, currencyAnalysisCode = 'PAPER_' + symbol,
                              tradeConfigurationCode = 'PAPER_T03', assumedRatio = .02,
                              maxAllocatedBalance = 2000.0) for symbol in symbols}
        full = dict(active)
        full.update(('INACTIVE%03dUSDT' % i, dict(inactive)) for i in range(913))
        initial = {'OPENTIME': 140, 'KLINE_CLOSEPRICE': 100.0}
        analyses = tuple({'OPENTIME': 200 + 60 * i, 'KLINE_CLOSEPRICE': 101.0 + i}
                         for i in range(32))
        before = deepcopy((assets, full, config, analyses))
        baselines = {}
        for symbol in symbols[:32]:
            tracker = getInitializedTradeControlTracker()
            self.assertEqual(evaluateTradingDecision(symbol, 140, initial, assets,
                             active, config, tracker), ())
            baselines[symbol] = tracker
        started = time.perf_counter()
        reference = {}
        for batchSize in (1, 20, 25, 32):
            selected = symbols[:batchSize]
            for positionCount, positions in ((50, active), (963, full)):
                expected, expectedTrackers = [], {}
                for symbol, analysis in zip(selected, analyses):
                    ctx = createTradingContext(symbol, analysis['OPENTIME'], analysis, assets, positions)
                    self.assertEqual(len(ctx.positions), positionCount)
                    self.assertEqual(sum(p['tradeStatus'] for p in ctx.positions.values()), 50)
                    with self.assertRaises(TypeError):
                        ctx.position['quantity'] = 99
                    tracker = deepcopy(baselines[symbol])
                    expected.append(evaluateStrategy(ctx, config, tracker))
                    expectedTrackers[symbol] = tracker
                    del ctx
                if positionCount == 50:
                    reference[batchSize] = (expected, expectedTrackers)
                else:
                    self.assertEqual((expected, expectedTrackers), reference[batchSize])
                samples = {'context': [], 'decision': []}
                for repetition in range(10):
                    trackers = {symbol: deepcopy(baselines[symbol]) for symbol in selected}
                    for path in (('context', 'decision') if repetition % 2 == 0 else ('decision', 'context')):
                        results = []
                        tick = time.perf_counter_ns()
                        for symbol, analysis in zip(selected, analyses):
                            if path == 'context':
                                ctx = createTradingContext(symbol, analysis['OPENTIME'], analysis,
                                                           assets, positions)
                                del ctx
                            else:
                                results.append(evaluateTradingDecision(symbol, analysis['OPENTIME'],
                                               analysis, assets, positions, config, trackers[symbol]))
                        samples[path].append((time.perf_counter_ns() - tick) / 1000000)
                        if path == 'decision':
                            self.assertEqual(results, expected)
                            self.assertEqual(trackers, expectedTrackers)
                    # Fail explicitly instead of silently reporting fewer than ten samples.
                    self.assertLess(time.perf_counter() - started, 60,
                                    'Full account diagnostic exceeded its 60-second soft budget')
                def summary(values):
                    return {'repetitions': len(values), 'mean_ms': statistics.mean(values),
                            'median_ms': statistics.median(values), 'batch_ms_in_order': values,
                            'mean_per_decision_ms': statistics.mean(values) / batchSize}
                self.assertEqual((assets, full, config, analyses), before)
                print(json.dumps({'event': 'paper_context_full_account_timing', 'synthetic': True,
                      'strategy': 'example_momentum', 'positions': positionCount,
                      'active_positions': 50, 'inactive_positions': positionCount - 50,
                      'batch_size': batchSize, 'history_rows': 0,
                      'createTradingContext': summary(samples['context']),
                      'evaluateTradingDecision_including_context': summary(samples['decision']),
                      'decision_and_tracker_match_full_evaluation': True,
                      'same_active_inputs_50_vs_963': True, 'inputs_unchanged': True,
                      'context_immutable': True,
                      'scope': 'common functions only; excludes queue, persistence and handler execution'},
                      sort_keys = True), flush = True)

    def evaluateCustom(self, handlers, tracker = None, ctx = None, config = None, expired = False):
        tracker = getInitializedTradeControlTracker() if tracker is None else tracker
        ctx = context() if ctx is None else ctx
        config = configuration(strategyType = 'custom') if config is None else config
        with mock.patch.object(strategy_loader, 'getStrategy', return_value = ConstantStrategy(handlers)):
            return evaluateStrategy(ctx, config, tracker, expired = expired)

    def testLegacyTEFActionOrderSidesAndSignedExposure(self):
        expected = {
            (-2, 'SHORT'): (('EXIT', 'BUY'), ('ENTRY', 'SELL')),
            (-2, 'LONG'): (('CLEAR', 'BUY'), ('EXIT', 'SELL'), ('ENTRY', 'BUY')),
            (-2, None): (('CLEAR', 'BUY'), ('EXIT', 'BUY')),
            (0, 'SHORT'): (('EXIT', 'BUY'), ('ENTRY', 'SELL')),
            (0, 'LONG'): (('EXIT', 'SELL'), ('ENTRY', 'BUY')),
            (0, None): (),
            (2, 'SHORT'): (('CLEAR', 'SELL'), ('EXIT', 'BUY'), ('ENTRY', 'SELL')),
            (2, 'LONG'): (('EXIT', 'SELL'), ('ENTRY', 'BUY')),
            (2, None): (('CLEAR', 'SELL'), ('EXIT', 'SELL'))}
        for (quantity, direction), signatures in expected.items():
            for value in (-.65, 0, .75):
                with self.subTest(quantity = quantity, direction = direction, value = value):
                    tracker = getInitializedTradeControlTracker()
                    def getTEF(params, linearizedAnalysis, tcTracker_model):
                        self.assertEqual(params, (1, 2))
                        tcTracker_model['calls'] = tcTracker_model.get('calls', 0) + 1
                        return direction, value
                    with mock.patch.dict(teffunctions.TEFFUNCTIONS_GET_TEF, {'TEST': getTEF}):
                        result = evaluateStrategy(context(quantity), configuration(), tracker)
                    self.assertEqual(tuple((handler.action, handler.side) for handler in result), signatures)
                    self.assertTrue(all(handler.sizeValue == value for handler in result))
                    self.assertTrue(all(handler.strategyID == 'tef' for handler in result))
                    self.assertTrue(all(handler.reduceOnly == (handler.action != 'ENTRY') for handler in result))
                    self.assertEqual(tracker['teff_model'], {'calls': 1})
                    self.assertNotIn('strategyState', tracker)

    def testTEFNoneDirectionResetsStopLossButGenericNoSignalDoesNot(self):
        for stopLoss in (('SHORT', 100), ['SHORT', 100]):
            tracker = {'slExited': deepcopy(stopLoss), 'teff_model': {}}
            with mock.patch.dict(teffunctions.TEFFUNCTIONS_GET_TEF, {'TEST': lambda **kwargs: (None, 0)}):
                self.assertEqual(evaluateStrategy(context(), configuration(), tracker), ())
            self.assertIsNone(tracker['slExited'])
            tracker = {'slExited': deepcopy(stopLoss), 'teff_model': {}}
            self.assertEqual(self.evaluateCustom((), tracker), ())
            self.assertEqual(tracker['slExited'], stopLoss)

    def testStopLossDirectionTimestampAndExpirationControl(self):
        entry = TradeHandler('ENTRY', 'BUY', sizeValue = .5)
        for signalTime, stopSide, expectedEntry, expectedFlag in (
                (100, 'SHORT', False, ('SHORT', 100)),
                (200, 'SHORT', True, None),
                (200, 'LONG', False, ('LONG', 100))):
            tracker = {'slExited': (stopSide, 100), 'teff_model': {}}
            result = self.evaluateCustom((entry,), tracker, context(timestamp = signalTime))
            self.assertEqual(bool(result), expectedEntry)
            self.assertEqual(tracker['slExited'], expectedFlag)
        tracker = {'slExited': ('SHORT', 100), 'teff_model': {}}
        self.assertEqual(self.evaluateCustom((replace(entry, expiration = 200),), tracker), ())
        self.assertEqual(tracker['slExited'], ('SHORT', 100))
        tracker = {'slExited': ('SHORT', 100), 'teff_model': {}}
        self.assertEqual(self.evaluateCustom((replace(entry, sizeValue = 0),), tracker), ())
        self.assertEqual(tracker['slExited'], ('SHORT', 100))
        tracker = {'slExited': ['SHORT', 100], 'teff_model': {}}
        self.assertEqual(self.evaluateCustom((entry,), tracker, expired = True), ())
        self.assertEqual(tracker['slExited'], ['SHORT', 100])
        self.assertEqual(tracker['strategyState']['custom']['calls'], 1)

    def testTEFExpiredStillUpdatesModelWithoutClearingStopLoss(self):
        tracker = {'slExited': ('SHORT', 100), 'teff_model': {'value': 1}}
        def getTEF(**kwargs):
            kwargs['tcTracker_model']['value'] += 1
            return 'LONG', .5
        with mock.patch.dict(teffunctions.TEFFUNCTIONS_GET_TEF, {'TEST': getTEF}):
            self.assertEqual(evaluateStrategy(context(), configuration(), tracker, expired = True), ())
        self.assertEqual(tracker, {'slExited': ('SHORT', 100), 'teff_model': {'value': 2}})

    def testLightweightTEFMatchesFullEvaluationAndSkipsOtherPositions(self):
        class Unreadable:
            def __iter__(self):
                raise AssertionError('TEF inspected unrelated account data')
        for quantity in (-2, 0, 2):
            for direction in (None, 'SHORT', 'LONG'):
                for expired in (False, True):
                    with self.subTest(quantity = quantity, direction = direction, expired = expired):
                        fullTracker = {'slExited': ['SHORT', 100], 'teff_model': {'calls': 0}}
                        fastTracker = deepcopy(fullTracker)
                        def getTEF(**kwargs):
                            kwargs['tcTracker_model']['calls'] += 1
                            return direction, -.5
                        with mock.patch.dict(teffunctions.TEFFUNCTIONS_GET_TEF, {'TEST': getTEF}):
                            full = evaluateStrategy(context(quantity), configuration(), fullTracker, expired = expired)
                            fast = evaluateTradingDecision('BTCUSDT', 200, {'OPENTIME': 200, 'SIGNAL': 1},
                                                           Unreadable(), {'BTCUSDT': {'quantity': quantity, 'tradeStatus': True},
                                                                          'UNRELATED': Unreadable()},
                                                           configuration(), fastTracker, expired = expired)
                        self.assertEqual(fast, full)
                        self.assertEqual(fastTracker, fullTracker)

    def testLightweightTEFInputsAreDetachedAndImmutable(self):
        analysis = {'OPENTIME': 200, 'nested': {'values': [1, 2]}}
        config = configuration(teff_functionParams = {'weights': [1, 2]})
        tracker = {'slExited': None, 'teff_model': {'nested': [1]}}
        captured = []
        def getTEF(params, linearizedAnalysis, tcTracker_model):
            with self.assertRaises(TypeError):
                params['weights'][0] = 99
            with self.assertRaises(TypeError):
                linearizedAnalysis['nested']['values'][0] = 99
            tcTracker_model['nested'].append(2)
            captured.append(tcTracker_model)
            return 'LONG', .5
        with mock.patch.dict(teffunctions.TEFFUNCTIONS_GET_TEF, {'TEST': getTEF}):
            evaluateTradingDecision('BTCUSDT', 200, analysis, {}, {'BTCUSDT': {'quantity': 0}}, config, tracker)
        captured[0]['nested'].append(99)
        self.assertEqual(analysis['nested']['values'], [1, 2])
        self.assertEqual(config['teff_functionParams']['weights'], [1, 2])
        self.assertEqual(tracker['teff_model']['nested'], [1, 2])

    def testTradingDecisionProvidesCompleteContextToCustomStrategies(self):
        test = self
        class Custom(TradingStrategy):
            def evaluate(self, ctx, config, state):
                test.assertEqual(ctx.positions['ETHUSDT']['quantity'], 3)
                test.assertEqual(ctx.account['assets']['USDT']['walletBalance'], 1000)
                test.assertEqual(ctx.analysis['SIGNAL'], 1)
                return ()
        with mock.patch.object(strategy_loader, 'getStrategy', return_value = Custom()):
            result = evaluateTradingDecision('BTCUSDT', 200, {'OPENTIME': 200, 'SIGNAL': 1},
                                             {'USDT': {'walletBalance': 1000}},
                                             {'BTCUSDT': {'quantity': 0, 'quoteAsset': 'USDT'}, 'ETHUSDT': {'quantity': 3}},
                                             configuration(strategyType = 'custom'), getInitializedTradeControlTracker())
        self.assertEqual(result, ())

    def testGenericDirectionReduceOnlyAndTradeStatusAreControlled(self):
        entry = TradeHandler('ENTRY', 'BUY', sizeValue = .5)
        for ctx, config in ((context(), configuration(strategyType = 'custom', direction = 'SHORT')),
                            (context(reduceOnly = True), configuration(strategyType = 'custom')),
                            (context(tradeStatus = False), configuration(strategyType = 'custom'))):
            self.assertEqual(self.evaluateCustom((entry,), ctx = ctx, config = config), ())
        tracker = {'slExited': ('LONG', 100), 'teff_model': {}}
        config = configuration(strategyType = 'custom', postStopLossReentry = True)
        self.assertEqual(len(self.evaluateCustom((entry,), tracker, config = config)), 1)
        with mock.patch.dict(teffunctions.TEFFUNCTIONS_GET_TEF, {'TEST': lambda **kwargs: ('LONG', .5)}):
            result = evaluateStrategy(context(reduceOnly = True), configuration(), getInitializedTradeControlTracker())
        self.assertEqual(tuple(handler.action for handler in result), ('EXIT', 'ENTRY'))

    def testEntireOutputValidatedBeforeAnyTrackerChange(self):
        valid = TradeHandler('ENTRY', 'BUY', sizeValue = .5)
        badHandlers = (
            {'action': 'ENTRY'}, replace(valid, action = 'STOPLOSS'), replace(valid, side = 'LONG'),
            replace(valid, sizeType = 'UNKNOWN'), replace(valid, sizeValue = float('nan')),
            replace(valid, sizeValue = float('inf')), replace(valid, sizeValue = True),
            replace(valid, sizeValue = -.1), replace(valid, sizeValue = 1.1),
            replace(valid, sizeType = 'POSITION_RATIO', sizeValue = .5),
            replace(valid, orderType = 'MARKET', price = 100), replace(valid, orderType = 'LIMIT'),
            replace(valid, price = 100), replace(valid, orderType = 'LIMIT', price = -1),
            replace(valid, reduceOnly = True), replace(valid, priority = 1.5),
            replace(valid, expiration = float('nan')), replace(valid, expiration = -1),
            replace(valid, strategyID = 'another'),
            TradeHandler('CANCEL', 'BUY', sizeValue = 1),
            TradeHandler('CANCEL', 'BUY', orderType = 'LIMIT', price = 100))
        for bad in badHandlers:
            with self.subTest(handler = bad):
                tracker = {'slExited': ['SHORT', 100], 'teff_model': {}, 'strategyState': {'custom': {'calls': 4}}}
                before = deepcopy(tracker)
                with self.assertRaises((TypeError, ValueError)):
                    self.evaluateCustom((valid, bad), tracker)
                self.assertEqual(tracker, before)

    def testExceptionsAndLateGeneratorErrorsDoNotCommitState(self):
        tracker = {'slExited': None, 'teff_model': {}, 'strategyState': {'custom': {'nested': [1]}}}
        before = deepcopy(tracker)
        class BrokenStrategy(TradingStrategy):
            def evaluate(self, context, configuration, state):
                state['nested'].append(2)
                yield TradeHandler('ENTRY', 'BUY', sizeValue = .5)
                raise RuntimeError('late failure')
        with mock.patch.object(strategy_loader, 'getStrategy', return_value = BrokenStrategy()):
            with self.assertRaisesRegex(RuntimeError, 'late failure'):
                evaluateStrategy(context(), configuration(strategyType = 'custom'), tracker)
        self.assertEqual(tracker, before)

    def testCustomStateSelectionAndDetachedConfiguration(self):
        tracker = {'slExited': None, 'teff_model': {'legacy': 3},
                   'strategyState': {'custom': {'history': [1]}, 'other': {'history': [8]}}}
        config = configuration(strategyType = 'CUSTOM', strategyParams = {'weights': [1, 2]})
        beforeConfig = deepcopy(config)
        captured = []
        test = self
        class Custom(TradingStrategy):
            def evaluate(self, ctx, cfg, state):
                test.assertEqual(cfg['strategyParams']['weights'], (1, 2))
                with test.assertRaises(TypeError):
                    cfg['strategyParams']['weights'][0] = 99
                with test.assertRaises(TypeError):
                    ctx.analysis['SIGNAL'] = 99
                with test.assertRaises(TypeError):
                    ctx.position['quantity'] = 99
                state['history'].append(2)
                captured.append(state)
                return (TradeHandler('ENTRY', 'BUY', sizeValue = .25),)
        with mock.patch.object(strategy_loader, 'getStrategy', return_value = Custom()) as getter:
            result = evaluateStrategy(context(), config, tracker)
        getter.assert_called_once_with('custom')
        self.assertEqual(result[0].strategyID, 'custom')
        self.assertEqual(config, beforeConfig)
        self.assertEqual(tracker['strategyState'], {'custom': {'history': [1, 2]}, 'other': {'history': [8]}})
        self.assertEqual(tracker['teff_model'], {'legacy': 3})
        captured[0]['history'].append(99)
        self.assertEqual(tracker['strategyState']['custom']['history'], [1, 2])
        checkpoint = copyTradeControlTracker(tracker)
        checkpoint['strategyState']['custom']['history'].append(33)
        self.assertEqual(tracker['strategyState']['custom']['history'], [1, 2])

    def testLifecycleObservationsCommitWithStateAndFailureRollsBackBoth(self):
        calls = []
        class Custom(TradingStrategy):
            def initialize(self, ctx, cfg, state):
                calls.append('initialize')
                state['positionUpdates'] = 0
            def loadState(self, ctx, cfg, state):
                calls.append('load')
            def onPositionUpdate(self, ctx, cfg, state):
                state['positionUpdates'] += 1
            def evaluate(self, ctx, cfg, state):
                return ()
            def getState(self, ctx, cfg, state):
                return state
        tracker = getInitializedTradeControlTracker()
        cfg = configuration(strategyType = 'custom')
        with mock.patch.object(strategy_loader, 'getStrategy', side_effect = lambda name: Custom()):
            evaluateStrategy(context(1), cfg, tracker)
            evaluateStrategy(context(2), cfg, tracker)
        self.assertEqual(calls, ['initialize', 'load', 'load'])
        self.assertEqual(tracker['strategyState']['custom']['positionUpdates'], 1)
        self.assertEqual(tracker['strategyObservations']['custom']['position']['quantity'], 2)
        checkpoint = copyTradeControlTracker(tracker)
        checkpoint['strategyObservations']['custom']['position']['quantity'] = 99
        self.assertEqual(tracker['strategyObservations']['custom']['position']['quantity'], 2)
        before = deepcopy(tracker)
        class Broken(Custom):
            def getState(self, ctx, cfg, state):
                return {'bad': object()}
        with mock.patch.object(strategy_loader, 'getStrategy', return_value = Broken()):
            with self.assertRaises(TypeError):
                evaluateStrategy(context(3), cfg, tracker)
        self.assertEqual(tracker, before)

    def testLightweightPathStillValidatesArbitraryTEFModuleInstructions(self):
        class InvalidTEF(TradingStrategy):
            def evaluate(self, ctx, cfg, state):
                raise AssertionError('unexpected full-context path')
            def evaluateTEF(self, analysis, functionType, params, state, quantity):
                state['changed'] = True
                return _TEFResult('LONG', (TradeHandler('ENTRY', 'BUY', sizeValue = float('nan')),))
        tracker = getInitializedTradeControlTracker()
        before = deepcopy(tracker)
        with mock.patch.object(strategy_loader, 'getStrategy', return_value = InvalidTEF()):
            with self.assertRaises(ValueError):
                evaluateTradingDecision('BTCUSDT', 200, {}, {}, {'BTCUSDT': {'quantity': 0}}, configuration(), tracker)
        self.assertEqual(tracker, before)

    def testStablePriorityAndCanonicalImmutableInstructions(self):
        handlers = (TradeHandler('CANCEL', 'BUY', priority = 1),
                    TradeHandler('ENTRY', 'BUY', sizeValue = .5, priority = 2),
                    TradeHandler('CANCEL', 'SELL', priority = 1),
                    TradeHandler('EXIT', 'SELL', sizeType = 'POSITION_RATIO', sizeValue = .5, priority = 0))
        result = self.evaluateCustom(handlers, ctx = context(2))
        self.assertEqual(tuple((handler.action, handler.side) for handler in result),
                         (('EXIT', 'SELL'), ('CANCEL', 'BUY'), ('CANCEL', 'SELL'), ('ENTRY', 'BUY')))
        self.assertIsNot(result[-1], handlers[1])
        self.assertTrue(result[0].reduceOnly)
        with self.assertRaises(FrozenInstanceError):
            result[-1].action = 'CLEAR'

    def testOppositeEntryAndInvalidReductionCannotBypassSafety(self):
        for handlers in ((TradeHandler('ENTRY', 'SELL', sizeValue = .5),),
                         (TradeHandler('CLEAR', 'BUY'),),
                         (TradeHandler('EXIT', 'BUY', sizeValue = .5),),
                         (TradeHandler('ENTRY', 'BUY', sizeValue = .5), TradeHandler('ENTRY', 'SELL', sizeValue = .5)),
                         (TradeHandler('ENTRY', 'SELL', sizeValue = .5, priority = 0), TradeHandler('CLEAR', 'SELL', priority = 1))):
            with self.subTest(handlers = handlers):
                with self.assertRaises(ValueError):
                    self.evaluateCustom(handlers, ctx = context(2))
        result = self.evaluateCustom((TradeHandler('CLEAR', 'SELL', priority = 0),
                                      TradeHandler('ENTRY', 'SELL', sizeValue = .5, priority = 1)), ctx = context(2))
        self.assertEqual(tuple(handler.action for handler in result), ('CLEAR', 'ENTRY'))

    def testTEFRejectsInvalidResultsAndAcceptsNumpyRealScalars(self):
        for direction, value in (('BUY', .5), ('LONG', float('nan')), ('SHORT', float('inf')), ('LONG', True), ('LONG', 2)):
            tracker = {'slExited': None, 'teff_model': {}}
            with self.subTest(direction = direction, value = value):
                def getTEF(**kwargs):
                    kwargs['tcTracker_model']['changed'] = 1
                    return direction, value
                with mock.patch.dict(teffunctions.TEFFUNCTIONS_GET_TEF, {'TEST': getTEF}):
                    with self.assertRaises(ValueError):
                        evaluateStrategy(context(), configuration(), tracker)
                self.assertEqual(tracker, {'slExited': None, 'teff_model': {}})
        with mock.patch.dict(teffunctions.TEFFUNCTIONS_GET_TEF, {'TEST': lambda **kwargs: ('SHORT', numpy.float32(-.5))}):
            result = evaluateStrategy(context(), configuration(), getInitializedTradeControlTracker())
        self.assertEqual(result[-1].sizeValue, -.5)
        self.assertIs(type(result[-1].sizeValue), float)

    def testLoaderSelectsCustomClassAndCachesBeforeFilesystemAccess(self):
        class Custom(TradingStrategy):
            def evaluate(self, context, configuration, state):
                return ()
        class Loader:
            def create_module(self, spec):
                return None
            def exec_module(self, module):
                module.Strategy = Custom
        spec = ModuleSpec('data.common.trading_strategies.custom.strategy', Loader())
        with mock.patch.dict(strategy_loader._STRATEGIES, {}, clear = True):
            with mock.patch.object(Path, 'is_file', return_value = True), mock.patch.object(strategy_loader.importlib.util, 'spec_from_file_location', return_value = spec) as load:
                first = strategy_loader.getStrategy('CUSTOM')
            self.assertIsInstance(first, Custom)
            load.assert_called_once()
            with mock.patch.object(Path, 'resolve', side_effect = AssertionError('cached strategy resolved a path')), \
                 mock.patch.object(Path, 'is_file', side_effect = AssertionError('cached strategy inspected a file')):
                second = strategy_loader.getStrategy('custom')
            self.assertIsInstance(second, Custom)
            self.assertIsNot(first, second)

    def testLoaderRejectsTraversalMissingFilesAndWrongBaseClass(self):
        for name in ('../tef', 'tef/other', 'tef\\other', 'tef.py', '', 'CON', 12):
            with self.subTest(name = name):
                with self.assertRaises(ValueError):
                    strategy_loader.getStrategy(name)
        with mock.patch.object(Path, 'is_file', return_value = False):
            with self.assertRaisesRegex(ValueError, 'does not exist'):
                strategy_loader.getStrategy('missing_test_strategy')
        class Loader:
            def create_module(self, spec):
                return None
            def exec_module(self, module):
                module.Strategy = object
        spec = ModuleSpec('data.common.trading_strategies.wrong.strategy', Loader())
        with mock.patch.dict(strategy_loader._STRATEGIES, {}, clear = True), \
             mock.patch.object(Path, 'is_file', return_value = True), \
             mock.patch.object(strategy_loader.importlib.util, 'spec_from_file_location', return_value = spec):
            with self.assertRaises(TypeError):
                strategy_loader.getStrategy('wrong')

    def testAnalysisHistorySizeUsesActualLegacyAndNamedStrategySettings(self):
        legacy = copyStrategySettings(configuration(teff_functionType = 'SPDDEFAULT'))
        named = copyStrategySettings(configuration(strategyType = 'example_momentum',
                                     strategyParams = {'threshold': .01, 'quantity': 1}))
        explicitTEF = copyStrategySettings(configuration(strategyType = 'TEF', strategyParams = {},
                                           teff_functionType = 'MMACDDEFAULT'))
        self.assertNotIn('strategyType', legacy)
        for settings in (legacy, named, explicitTEF, {}, None):
            with self.subTest(settings = settings):
                self.assertEqual(strategy_loader.getAnalysisHistorySize(settings), 1440)
        self.assertEqual(teffunctions.TEFFUNCTIONS_ANALYSIS_HISTORY_SIZES['SPDDEFAULT'], 1440)
        self.assertEqual(teffunctions.TEFFUNCTIONS_ANALYSIS_HISTORY_SIZES['MMACDDEFAULT'], 1440)

    def testAnalysisHistorySizeSeparatesTEFFunctionsAndAcceptsZero(self):
        counts = {'COUNT_TWO': 2, 'COUNT_FIVE': 5, 'COUNT_ZERO': 0}
        with mock.patch.dict(teffunctions.TEFFUNCTIONS_ANALYSIS_HISTORY_SIZES, counts, clear = True):
            for name, expected in (*counts.items(), ('UNDECLARED', 1440)):
                for strategyFields in ({}, {'strategyType': 'TEF', 'strategyParams': {}}):
                    settings = copyStrategySettings(configuration(teff_functionType = name, **strategyFields))
                    with self.subTest(name = name, strategyFields = strategyFields):
                        self.assertEqual(strategy_loader.getAnalysisHistorySize(settings), expected)
        for invalid in (None, True, False, -1, 1.5, '20'):
            with self.subTest(invalid = invalid), \
                 mock.patch.dict(teffunctions.TEFFUNCTIONS_ANALYSIS_HISTORY_SIZES, {'INVALID': invalid}):
                self.assertEqual(strategy_loader.getAnalysisHistorySize(configuration(teff_functionType = 'INVALID')), 1440)

    def testAnalysisHistorySizeReadsStrategyModuleMetadataAndDefaultsWhenMissing(self):
        class Custom(TradingStrategy):
            def evaluate(self, context, configuration, state):
                return ()
        class Loader:
            def __init__(self, count):
                self.count = count
            def create_module(self, spec):
                return None
            def exec_module(self, module):
                module.Strategy = Custom
                if self.count != 'missing':
                    module.ANALYSIS_HISTORY_SIZE = self.count
        with mock.patch.dict(strategy_loader._STRATEGIES, {}, clear = True), \
             mock.patch.dict(strategy_loader._ANALYSIS_HISTORY_SIZES, {}, clear = True), \
             mock.patch.object(Path, 'is_file', return_value = True):
            for index, (count, expected) in enumerate(((2, 2), (5, 5), (0, 0), ('missing', 1440),
                                                       (True, 1440), (-1, 1440), (1.5, 1440))):
                name = 'count_test_' + str(index)
                spec = ModuleSpec('data.common.trading_strategies.' + name + '.strategy', Loader(count))
                with self.subTest(count = count), \
                     mock.patch.object(strategy_loader.importlib.util, 'spec_from_file_location', return_value = spec):
                    settings = copyStrategySettings(configuration(strategyType = name, strategyParams = {}))
                    self.assertEqual(strategy_loader.getAnalysisHistorySize(settings), expected)
            # Previous strategies retain their own metadata after other modules load.
            self.assertEqual(strategy_loader.getAnalysisHistorySize({'strategyType': 'COUNT_TEST_0'}), 2)
            self.assertEqual(strategy_loader.getAnalysisHistorySize({'strategyType': 'count_test_1'}), 5)
            self.assertEqual(strategy_loader.getAnalysisHistorySize({'strategyType': 'count_test_2'}), 0)


class StrategyContractTests(unittest.TestCase):
    def test_default_missing_order_id_and_explicit_strategy_selection(self):
        from common.trade_strat.contracts import (DEFAULT_STRATEGY_TYPE, getStrategyType,
            getConfiguredStrategyName, usesTargetExposure)
        self.assertEqual(getStrategyType({}), DEFAULT_STRATEGY_TYPE)
        self.assertTrue(usesTargetExposure(None))
        self.assertTrue(usesTargetExposure(DEFAULT_STRATEGY_TYPE))
        self.assertFalse(usesTargetExposure('uninstalled_handler_strategy'))
        self.assertEqual(getConfiguredStrategyName(configuration()), 'TEST')
        self.assertEqual(getConfiguredStrategyName(configuration(strategyType='custom')), 'custom')
        self.assertIsNone(getConfiguredStrategyName({'strategyType': None, 'teff_functionType': 'TEST'}))
        with self.assertRaises(ValueError):
            copyStrategySettings(configuration(strategyType=None, strategyParams={}))

    def test_declared_target_contract_is_reusable_without_strategy_name_checks(self):
        from common.trade_strat.contracts import TARGET_EXPOSURE_CONTRACT, usesTargetExposure
        class Alias(TradingStrategy):
            strategyContract = TARGET_EXPOSURE_CONTRACT
            def evaluate(self, context, configuration, state):
                state['count'] = state.get('count', 0) + 1
                return _TEFResult('SHORT', (TradeHandler('ENTRY', 'SELL', sizeValue=-.25,
                                                        strategyID='exposure_alias'),))
        key = (str(strategy_loader.STRATEGY_DIRECTORY), 'exposure_alias')
        tracker = getInitializedTradeControlTracker()
        settings = configuration(strategyType='exposure_alias')
        with mock.patch.dict(strategy_loader._STRATEGIES, {key: Alias}):
            self.assertTrue(usesTargetExposure('exposure_alias'))
            copied = copyStrategySettings(settings)
            self.assertEqual(copied['strategyParams'], {})
            handlers = evaluateStrategy(context(), settings, tracker)
        self.assertEqual(handlers[0].sizeValue, -.25)
        self.assertEqual(tracker['teff_model']['count'], 1)
        self.assertNotIn('exposure_alias', tracker.get('strategyState', {}))
        self.assertEqual(settings, configuration(strategyType='exposure_alias'))

    def test_configuration_cannot_select_a_more_permissive_execution_contract(self):
        tracker = getInitializedTradeControlTracker()
        original = deepcopy(tracker)
        settings = configuration(strategyType='custom', strategyParams={},
                                 strategyContract='target_exposure')
        with mock.patch.object(strategy_loader, 'getStrategy',
                               return_value=ConstantStrategy((TradeHandler('ENTRY', 'SELL', sizeValue=-.25),))):
            with self.assertRaisesRegex(ValueError, 'Target exposure'):
                evaluateStrategy(context(), settings, tracker)
        self.assertEqual(tracker, original)

    def test_diagnostic_contract_and_inputs_lookup_does_not_load_or_run_strategies(self):
        from common.trade_strat.contracts import getConfiguredStrategyName, usesTargetExposure
        with mock.patch.dict(strategy_loader._STRATEGIES, {}, clear=True), \
             mock.patch.object(strategy_loader, '_loadStrategy', side_effect=AssertionError('must not load')), \
             mock.patch.object(strategy_loader, 'getStrategy', side_effect=AssertionError('must not instantiate')):
            self.assertEqual(getConfiguredStrategyName(configuration(strategyType='custom')), 'custom')
            self.assertFalse(usesTargetExposure('custom'))
            self.assertIsNone(strategy_loader.getDeclaredAnalysisInputs(configuration(strategyType='custom')))
            with mock.patch.dict(sys.modules, {'common.trade_strat.teffunctions': None}):
                self.assertIsNone(strategy_loader.getDeclaredAnalysisInputs(configuration()))
