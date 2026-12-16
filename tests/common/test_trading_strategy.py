"""Shared strategy safety, legacy TEF decisions and loader selection."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from importlib.machinery import ModuleSpec
from pathlib import Path
import unittest
from unittest import mock

import numpy

from common.trade_core.trade_control_tracker import copyTradeControlTracker, getInitializedTradeControlTracker
from common.trade_core.trade_handler import TradeHandler
from common.trade_strat import strategy_loader, teffunctions
from common.trade_strat.configuration import copyStrategySettings
from common.trade_strat.strategy import TradingStrategy, _TEFResult, evaluateStrategy, evaluateTradingDecision
from common.trade_strat.trading_context import createTradingContext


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
