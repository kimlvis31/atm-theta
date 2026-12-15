"""Offline regressions for the strategy's detached current-time snapshot."""
import ast
import importlib.util
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
import unittest

import numpy

from common.trade_strat.trading_context import TradingContext, createTradingContext, freezeValue
from common.trade_strat.strategy_state import prepareStrategyState, finishStrategyState


_PROJECT = Path(__file__).resolve().parents[2]


def loadNode(relativePath, name, **dependencies):
    path = _PROJECT / relativePath
    tree = ast.parse(path.read_text(encoding = 'utf-8'))
    node = next(node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name)
    namespace = dict(dependencies, __name__ = 'trading_context_test_runtime')
    exec(compile(ast.Module(body = [node], type_ignores = []), str(path), 'exec'), namespace)
    return namespace[name]


class TradingContextTests(unittest.TestCase):
    def liveAccount(self):
        tracker = SimpleNamespace(getInitializedTradeControlTracker = lambda: {'slExited': None, 'teff_model': {}})
        from collections import deque
        accountType = loadNode('src/live/core/trading/accounts/account.py', 'Account',
                               trade_control_tracker = tracker, deque = deque)
        account = accountType.__new__(accountType)
        account._Account__assets, account._Account__positions = {}, {}
        account._Account__formatNewAsset('USDT')
        account._Account__formatNewPosition('BTCUSDT', 'PERPETUAL', 'USDT',
                                           {'price': 1, 'quantity': 3, 'quote': 8})
        assets, positions = account._Account__assets, account._Account__positions
        assets['USDT'].update(walletBalance = 1000, availableBalance = 900)
        positions['BTCUSDT'].update(quantity = 2, currentPrice = 100, tradeStatus = True, tradable = True)
        return assets, positions

    def testLiveSnapshotUsesRealAccountFormattingAndAttributeOrMappingReads(self):
        assets, positions = self.liveAccount()
        analysis = {'KLINE_CLOSEPRICE': numpy.float64(101), 'CLOSED_0': numpy.bool_(True),
                    'combined_TREND_0_VALUE': 2}
        context = createTradingContext('BTCUSDT', 120, analysis, assets, positions, slExited = ('LONG', 60))
        self.assertIsInstance(context, TradingContext)
        self.assertEqual(context.account.balance, 1000)
        self.assertEqual(context['account']['assets']['USDT'].availableBalance, 900)
        self.assertEqual(context.position.quantity, 2)
        self.assertIs(context.position, context.positions['BTCUSDT'])
        self.assertEqual(context.position.precisions.price, 1)
        self.assertEqual(context.market.currentPrice, 100)
        self.assertEqual(context.market.closePrice, 101)
        self.assertEqual(context.slExited, ('LONG', 60))
        self.assertIn('KLINE_CLOSEPRICE', context.analysis)
        self.assertEqual(dict(context.analysis), analysis)

    def testNestedWritesAndInputChangesCannotAffectEitherSide(self):
        assets, positions = self.liveAccount()
        profile = numpy.array([[1., 2.], [3., 4.]])
        analysis = {'profile': profile, 'nested': [{'values': [2, 3]}]}
        exited = ['LONG', 60]
        context = createTradingContext('BTCUSDT', 120, analysis, assets, positions, slExited = exited)
        operations = (
            lambda: setattr(context, 'timestamp', 999),
            lambda: context.__setitem__('timestamp', 999),
            lambda: setattr(context.position, 'quantity', 999),
            lambda: context.position.precisions.__setitem__('price', 999),
            lambda: context.analysis.nested[0].values.__setitem__(0, 999),
            lambda: context.analysis.profile[0].__setitem__(0, 999),
            lambda: setattr(context.account.assets.USDT, 'walletBalance', 999),
            lambda: object.__setattr__(context.position, 'quantity', 999),
        )
        for operation in operations:
            with self.subTest(operation = operation):
                with self.assertRaises((AttributeError, TypeError)):
                    operation()
        assets['USDT']['walletBalance'] = 7
        positions['BTCUSDT']['quantity'] = 8
        positions['BTCUSDT']['precisions']['price'] = 9
        analysis['nested'][0]['values'][0] = 10
        profile[0, 0] = 11
        exited[0] = 'SHORT'
        self.assertEqual(context.account.balance, 1000)
        self.assertEqual(context.position.quantity, 2)
        self.assertEqual(context.position.precisions.price, 1)
        self.assertEqual(context.analysis['nested'][0]['values'], (2, 3))
        numpy.testing.assert_array_equal(numpy.asarray(context.analysis.profile), [[1, 2], [3, 4]])
        self.assertEqual(context.slExited, ('LONG', 60))

    def testPrivateCredentialsTrackersObjectsAndFutureStoresAreExcluded(self):
        assets, positions = self.liveAccount()
        sensitive = object()
        assets['USDT'].update(apiKey = sensitive, WBTA = {'future': [999]})
        positions['BTCUSDT'].update(apiSecret = sensitive, GR = (0, 999999),
                                   dataRanges = {'kline': [(0, 999999)]},
                                   AE = {'data': [[999]]}, _linearizedAnalyses = [sensitive])
        positions['BTCUSDT']['tradeControlTracker']['secret'] = sensitive
        context = createTradingContext('BTCUSDT', 120, {}, assets, positions)
        self.assertNotIn('apiKey', context.account.assets.USDT)
        for key in ('apiSecret', 'GR', 'dataRanges', 'AE', '_linearizedAnalyses', 'tradeControlTracker'):
            self.assertNotIn(key, context.position)
        def inspect(value):
            self.assertNotIsInstance(value, (dict, list, set, numpy.ndarray))
            self.assertIsNot(value, sensitive)
            if isinstance(value, tuple):
                # Inspect tuple's actual storage, not just its public mapping.
                for child in tuple.__iter__(value):
                    inspect(child)
            elif isinstance(value, Mapping):
                for key, child in value.items():
                    inspect(key)
                    inspect(child)
            elif isinstance(value, frozenset):
                for child in value:
                    inspect(child)
        inspect(context)

    def testLiveAndResearchCurrentOrdersUseSameSymbolIndexedFields(self):
        assets, positions = self.liveAccount()
        params = {'symbol': 'BTCUSDT', 'side': 'BUY', 'type': 'LIMIT', 'quantity': 1,
                  'price': 99, 'newClientOrderId': 'private-client-id', 'apiKey': object(),
                  'strategyID': object(), 'tradeConfigurationCode': object()}
        positions['BTCUSDT']['_orderCreationRequest'] = {
            'status': 'RESTING', 'orderParams': params, 'dispatchID': object(),
            'strategyID': 'CUSTOM', 'tradeConfigurationCode': 'CONFIG',
            'tcTrackerUpdate': {'secret': object()}}
        live = createTradingContext('BTCUSDT', 120, {}, assets, positions)
        researchPosition = {'quantity': 2, 'currentPrice': 100,
                            '_orderCreationRequest': {'orderCode': ('BTCUSDT', 123),
                                                      'strategyID': 'CUSTOM', 'tradeConfigurationCode': 'CONFIG'}}
        definition = {'quoteAsset': 'USDT', 'leverage': 2, 'isolated': True, 'tradable': True,
                      'precisions': {'price': 1, 'quantity': 3, 'quote': 8},
                      'dataRanges': {'kline': [(0, 999999)]}, 'firstOpenTSs': {'kline': 0}}
        orders = {('BTCUSDT', 123): {'symbol': 'BTCUSDT', 'side': 'BUY', 'orderType': 'LIMIT',
                                   'quantity': 1, 'price': 99},
                  ('BTCUSDT', 999): {'symbol': 'BTCUSDT', 'price': 999999}}
        research = createTradingContext('BTCUSDT', 120, {}, assets, {'BTCUSDT': researchPosition},
                                        orders, {'BTCUSDT': definition})
        self.assertEqual(live.orders, research.orders)
        self.assertEqual(research.orders.BTCUSDT.orderType, 'LIMIT')
        for context in (live, research):
            self.assertEqual(context.orders.BTCUSDT.strategyID, 'CUSTOM')
            self.assertEqual(context.orders.BTCUSDT.tradeConfigurationCode, 'CONFIG')
            self.assertNotIn('orderParams', context.orders.BTCUSDT)
            self.assertNotIn('clientOrderID', context.orders.BTCUSDT)
            self.assertNotIn('apiKey', context.orders.BTCUSDT)
        self.assertNotIn('newClientOrderId', live.orders.BTCUSDT)
        self.assertEqual(research.position.leverage, 2)
        self.assertEqual(research.account.balance, 1000)
        self.assertNotIn('dataRanges', research.position)
        self.assertNotIn('firstOpenTSs', research.position)
        self.assertEqual(research.timestamp, 120)
        params['price'] = 1
        orders[('BTCUSDT', 123)]['price'] = 2
        positions['BTCUSDT']['_orderCreationRequest']['strategyID'] = 'OTHER'
        researchPosition['_orderCreationRequest']['tradeConfigurationCode'] = 'OTHER'
        self.assertEqual(live.orders.BTCUSDT.price, 99)
        self.assertEqual(research.orders.BTCUSDT.price, 99)
        self.assertEqual(live.orders.BTCUSDT.strategyID, 'CUSTOM')
        self.assertEqual(research.orders.BTCUSDT.tradeConfigurationCode, 'CONFIG')
        del orders[('BTCUSDT', 123)]
        missing = createTradingContext('BTCUSDT', 120, {}, assets, {'BTCUSDT': researchPosition}, orders,
                                       {'BTCUSDT': definition})
        self.assertEqual(dict(missing.orders), {})

    def testOrderOwnershipAllowsOnlyStringsOrNoneInBothCores(self):
        for research in (False, True):
            assets, positions = self.liveAccount()
            request = {'status': 'RESTING', 'orderCode': ('BTCUSDT', 123),
                       'orderParams': {'side': 'BUY', 'type': 'LIMIT', 'quantity': 1, 'price': 99}}
            positions['BTCUSDT']['_orderCreationRequest'] = request
            orders = {('BTCUSDT', 123): {'side': 'BUY', 'orderType': 'LIMIT', 'quantity': 1, 'price': 99}} if research else None
            def snapshot():
                return createTradingContext('BTCUSDT', 120, {}, assets, positions, orders = orders)
            initial = snapshot()
            self.assertIsNone(initial.orders.BTCUSDT.strategyID)
            self.assertIsNone(initial.orders.BTCUSDT.tradeConfigurationCode)
            for field in ('strategyID', 'tradeConfigurationCode'):
                for value in (None, '', 'CUSTOM'):
                    with self.subTest(research = research, field = field, value = value):
                        request[field] = value
                        self.assertEqual(snapshot().orders.BTCUSDT[field], value)
                for value in (1, True, ['credential'], {'apiKey': 'credential'}, object()):
                    with self.subTest(research = research, field = field, kind = type(value).__name__):
                        request[field] = value
                        with self.assertRaises(TypeError) as error:
                            snapshot()
                        self.assertNotIn('credential', str(error.exception))
                request[field] = None

    def testLifecycleOrderUpdateDetectsOwnershipChangesInBothCores(self):
        for research in (False, True):
            assets, positions = self.liveAccount()
            request = {'status': 'RESTING', 'orderCode': ('BTCUSDT', 123),
                       'strategyID': 'CUSTOM', 'tradeConfigurationCode': 'CONFIG',
                       'orderParams': {'side': 'BUY', 'type': 'LIMIT', 'quantity': 1, 'price': 99}}
            positions['BTCUSDT']['_orderCreationRequest'] = request
            orders = {('BTCUSDT', 123): {'side': 'BUY', 'orderType': 'LIMIT', 'quantity': 1, 'price': 99}} if research else None
            calls = []
            hooks = SimpleNamespace(onOrderUpdate = lambda *args: calls.append('order'))
            state, configuration = {}, freezeValue({})
            context = createTradingContext('BTCUSDT', 120, {}, assets, positions, orders = orders)
            observed = prepareStrategyState(hooks, context, configuration, state, False, None)
            for field in ('strategyID', 'tradeConfigurationCode'):
                with self.subTest(research = research, field = field):
                    request[field] = 'OTHER'
                    updated = createTradingContext('BTCUSDT', 180, {}, assets, positions, orders = orders)
                    observed = prepareStrategyState(hooks, updated, configuration, state, True, observed)
                    self.assertEqual(observed['order'][field], 'OTHER')
            self.assertEqual(calls, ['order', 'order'])

    def testLiveOrdersExcludeSettledCancelledAndFullyExecutedRequests(self):
        assets, positions = self.liveAccount()
        request = {'status': 'RESTING', 'executedQuantity': .5,
                   'orderParams': {'side': 'BUY', 'type': 'LIMIT', 'quantity': 2, 'price': 100}}
        positions['BTCUSDT']['_orderCreationRequest'] = request
        context = createTradingContext('BTCUSDT', 120, {}, assets, positions)
        self.assertEqual(context.orders.BTCUSDT.remainingQuantity, 1.5)
        self.assertEqual(context.orders.BTCUSDT.executedQuantity, .5)
        for status in ('SETTLED', 'CANCELLED', None):
            request['status'] = status
            self.assertEqual(dict(createTradingContext('BTCUSDT', 120, {}, assets, positions).orders), {})
        request.update(status = 'RESTING', executedQuantity = 2)
        self.assertEqual(dict(createTradingContext('BTCUSDT', 120, {}, assets, positions).orders), {})

    def testFreezeCopiesMappingProxyAndRejectsUninterpretableValuesOrKeys(self):
        source = {'params': {'weights': [1, numpy.int64(2)]}, 'labels': {'A', 'B'}}
        result = freezeValue(MappingProxyType(source))
        source['params']['weights'][0] = 999
        self.assertEqual(result.params.weights, (1, 2))
        self.assertEqual(result.labels, frozenset(('A', 'B')))
        class Key:
            pass
        cyclic = []
        cyclic.append(cyclic)
        for unsafe in (object(), SimpleNamespace(secret = 'credential'), {Key(): 1},
                       numpy.array([{'secret': 'credential'}], dtype = object), cyclic):
            with self.subTest(kind = type(unsafe).__name__):
                with self.assertRaises(TypeError) as error:
                    freezeValue(unsafe)
                self.assertNotIn('credential', str(error.exception))
        assets, positions = self.liveAccount()
        positions['BTCUSDT']['quantity'] = {'apiKey': 'credential'}
        with self.assertRaises(TypeError):
            createTradingContext('BTCUSDT', 120, {}, assets, positions)

    def testFrozenAnalysisWorksWithExistingTEFModelAndArrayOperations(self):
        path = _PROJECT / 'sys/data/common/trading_strategies/tef/functions/teff_MMACDDEFAULT.py'
        spec = importlib.util.spec_from_file_location('context_tef_model', path)
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
        analysis = {'0_MMACD_MSDELTAABSMAREL': numpy.float64(.4)}
        params = tuple(item['defaultValue'] for item in model.DESCRIPTOR)
        plainTracker, frozenTracker = {}, {}
        expected = model.getTEF(params, analysis, plainTracker)
        actual = model.getTEF(freezeValue(params), freezeValue(analysis), frozenTracker)
        self.assertEqual(actual, expected)
        self.assertEqual(frozenTracker, plainTracker)
        array = numpy.array([[1, 2], [3, 4]], dtype = numpy.float32)
        frozen = freezeValue(array)
        self.assertEqual(float(numpy.mean(frozen)), 2.5)
        self.assertEqual(frozen[1][0], 3)

    def testLifecycleHooksInitializeOnceRestoreEveryInstanceAndExportState(self):
        assets, positions = self.liveAccount()
        context = createTradingContext('BTCUSDT', 120, {}, assets, positions)
        configuration = freezeValue({'strategyType': 'CUSTOM', 'strategyParams': {'count': [1]}})
        calls = []
        class Hooks:
            def initialize(self, ctx, cfg, state):
                calls.append(('initialize', ctx, cfg))
                state['count'] = 1
            def loadState(self, ctx, cfg, state):
                calls.append(('load', ctx, cfg))
                self.count = state['count']
            def getState(self, ctx, cfg, state):
                calls.append(('get', ctx, cfg))
                return {'count': self.count + 1}
        instance, state = Hooks(), {}
        self.assertIsNone(prepareStrategyState(instance, context, configuration, state, False, None))
        saved = finishStrategyState(instance, context, configuration, state)
        self.assertEqual(saved, {'count': 2})
        nextInstance = Hooks()
        self.assertIsNone(prepareStrategyState(nextInstance, context, configuration, saved, True, None))
        self.assertEqual(nextInstance.count, 2)
        self.assertEqual([item[0] for item in calls], ['initialize', 'load', 'get', 'load'])
        self.assertTrue(all(item[1] is context and item[2] is configuration for item in calls))

    def testLifecycleObservationsAreMinimalCurrentSymbolScalarsAndDetectChanges(self):
        assets, positions = self.liveAccount()
        context = createTradingContext('BTCUSDT', 120, {}, assets, positions)
        calls = []
        class Hooks:
            def onOrderUpdate(self, ctx, cfg, state):
                calls.append('order')
                state['orderSeen'] = ctx.orders.get(ctx.symbol) is not None
            def onPositionUpdate(self, ctx, cfg, state):
                calls.append('position')
                state['quantity'] = ctx.position.quantity
        state, config = {}, freezeValue({})
        previous = prepareStrategyState(Hooks(), context, config, state, False, None)
        self.assertEqual(calls, [])
        self.assertEqual(set(previous), {'order', 'position'})
        self.assertEqual(set(previous['position']), {'quantity', 'entryPrice', 'leverage', 'isolated'})
        positions['BTCUSDT']['currentPrice'] = 102
        priceOnly = createTradingContext('BTCUSDT', 180, {}, assets, positions)
        self.assertEqual(prepareStrategyState(Hooks(), priceOnly, config, state, True, previous), previous)
        self.assertEqual(calls, [])
        positions['BTCUSDT']['quantity'] = 3
        positions['BTCUSDT']['_orderCreationRequest'] = {
            'status': 'RESTING', 'orderParams': {'side': 'BUY', 'type': 'LIMIT', 'quantity': 1, 'price': 100}}
        updated = createTradingContext('BTCUSDT', 240, {}, assets, positions)
        observed = prepareStrategyState(Hooks(), updated, config, state, True, previous)
        self.assertEqual(calls, ['order', 'position'])
        self.assertEqual(state, {'orderSeen': True, 'quantity': 3})
        self.assertEqual(previous['position']['quantity'], 2)
        import json
        self.assertEqual(json.loads(json.dumps(observed, allow_nan = False)), observed)
        calls.clear()
        positions['BTCUSDT']['_orderCreationRequest'] = None
        removed = createTradingContext('BTCUSDT', 300, {}, assets, positions)
        prepareStrategyState(Hooks(), removed, config, state, True, observed)
        self.assertEqual(calls, ['order'])

    def testLifecycleMissingHooksKeepNoObservationsAndFailuresPropagate(self):
        assets, positions = self.liveAccount()
        context = createTradingContext('BTCUSDT', 120, {}, assets, positions)
        state, config = {}, freezeValue({})
        self.assertIsNone(prepareStrategyState(object(), context, config, state, False, None))
        self.assertIs(finishStrategyState(object(), context, config, state), state)
        class Broken:
            def initialize(self, ctx, cfg, checkpoint):
                checkpoint['changed'] = True
                raise RuntimeError('hook failure')
        with self.assertRaisesRegex(RuntimeError, 'hook failure'):
            prepareStrategyState(Broken(), context, config, {}, False, None)
        with self.assertRaises(TypeError):
            prepareStrategyState(SimpleNamespace(loadState = 1), context, config, {}, False, None)
        with self.assertRaises(TypeError):
            finishStrategyState(SimpleNamespace(getState = lambda *args: []), context, config, {})
