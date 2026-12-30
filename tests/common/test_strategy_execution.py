"""Execute production sizing and order handlers with local order boundaries."""
import ast
import math
import time
import types
import unittest
from collections import deque
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import auxiliaries
from common import constants
from common.trade_core import order_filters, order_sizing, trade_control_tracker
from common.trade_strat.contracts import usesTargetExposure, getStrategyType


_PROJECT = Path(__file__).resolve().parents[2]


def _loadClass(path, name):
    source = _PROJECT / path
    tree = ast.parse(source.read_text(encoding = 'utf-8'))
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    namespace = {'__name__': 'strategy_execution_test_runtime', 'time': time, 'math': math,
                 'order_sizing': order_sizing, 'order_filters': order_filters,
                 'trade_control_tracker': trade_control_tracker,
                 'usesTargetExposure': usesTargetExposure, 'getStrategyType': getStrategyType,
                 'order_formatting': types.SimpleNamespace(getFormattedOCRString = lambda **kwargs: 'OCR'),
                 'auxiliaries': auxiliaries, 'KLINTERVAL': constants.KLINE_INTERVAL_ID_1m,
                 'KLINTERVAL_S': constants.KLINTERVAL_S,
                 'KLINDEX_OPENPRICE': constants.KLINDEX_OPENPRICE,
                 'KLINDEX_HIGHPRICE': constants.KLINDEX_HIGHPRICE,
                 'KLINDEX_LOWPRICE': constants.KLINDEX_LOWPRICE,
                 'KLINDEX_CLOSEPRICE': constants.KLINDEX_CLOSEPRICE}
    # Evaluate the source-defined trade constants rather than duplicating their
    # values in this class-only fixture as production safety limits evolve.
    constantDefinitions = [node for node in tree.body if isinstance(node, ast.Assign)
                           and all(isinstance(target, ast.Name) and
                                   (target.id.startswith('_TRADE_') or target.id.startswith('ACCOUNT_TYPE_'))
                                   for target in node.targets)]
    # Run the complete, unchanged production class; skip unrelated startup imports.
    exec(compile(ast.Module(body = [*constantDefinitions, definition], type_ignores = []), str(source), 'exec'), namespace)
    return namespace[name]


class StrategyExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Account = _loadClass('src/live/core/trading/accounts/account.py', 'Account')
        from research.core.simulation.simulation import Simulation
        cls.Simulation = Simulation

    def fixture(self, live = True, quantity = 0.0):
        klass = self.Account if live else self.Simulation
        instance = klass.__new__(klass)
        prefix = '_Account__' if live else '_Simulation__'
        position = {'quoteAsset': 'USDT', 'precisions': {'quantity': 3, 'price': 2, 'quote': 2},
                    'tradeConfigurationCode': 'CONFIG', 'quantity': quantity,
                    'entryPrice': 100.0 if quantity else None, 'currentPrice': 100.0,
                    'allocatedBalance': 100.0, 'reduceOnly': False,
                    'tradeControlTracker': trade_control_tracker.getInitializedTradeControlTracker(),
                    '_tradeHandlers': deque(),
                    '_orderCreationRequest': None, '_marginTypeControlRequest': None,
                    '_leverageControlRequest': None}
        configuration = {'leverage': 2, 'direction': 'BOTH', 'postStopLossReentry': False,
                         'orderType': 'MARKET', 'orderOffset': 0}
        values = {'positions': {'BTCUSDT': position}, 'assets': {'USDT': {'availableBalance': 100.0}},
                  'allocateBalance': Mock(return_value = 100.0), 'localID': 'LOCAL',
                  'accountType': 'VIRTUAL', 'logger': Mock(), 'virtualServer': Mock(),
                  'currencies': {'BTCUSDT': {'info_server': {'filters': []}}},
                  'tradeConfigurations_loaded': {'CONFIG': configuration},
                  'tradeConfigurations': {'CONFIG': configuration},
                  'positions_def': {'BTCUSDT': {'quoteAsset': 'USDT',
                                               'precisions': position['precisions'],
                                               'tradeConfigurationCode': 'CONFIG'}}, 'orders': {}}
        if live:
            observed = time.time()
            values['accountStorage'] = types.SimpleNamespace(queueWrite=Mock())
            # The snapshot predates any request created by the test. It cannot
            # authorize a retry requiring a newer post-response observation.
            values['orderSnapshot'] = {'started': observed-.002, 'completed': observed-.001,
                                       'quantities': {'BTCUSDT': quantity}}
        for key, value in values.items():
            setattr(instance, prefix+key, value)
        return instance, position

    def handler(self, action = 'ENTRY', side = 'BUY', sizeType = 'QUANTITY', sizeValue = 1.0, **updates):
        handler = {'type': action, 'side': side, 'sizeType': sizeType, 'sizeValue': sizeValue,
                   'tefVal': sizeValue, 'orderType': 'MARKET', 'price': None, 'reduceOnly': False,
                   'strategyID': 'custom', 'tradeConfigurationCode': 'CONFIG', 'expiration': None,
                   'timestamp': 1000, 'id': 2, 'generationTime_ns': time.time_ns(),
                   'suspendedTime_ns': 0}
        handler.update(updates)
        return handler

    def restingOrder(self, **updates):
        request = {'status': 'RESTING', 'tradeHandlerID': 1, 'strategyID': 'custom',
                   'tradeConfigurationCode': 'CONFIG', 'logicSource': 'ENTRY', 'result': None,
                   'orderCode': 'ORDER', 'clientOrderID': 'CLIENT', 'dispatchID': 'DISPATCH', 'results': [],
                   'orderParams': {'symbol': 'BTCUSDT', 'side': 'BUY'}}
        request.update(updates)
        return request

    def process(self, instance, live):
        if live:
            instance._Account__processTradeHandlers()
        else:
            instance._Simulation__processTradeHandlers('BTCUSDT', 1000)

    def testExplicitSizingClampsAllocationAndAvailableFunds(self):
        instance, position = self.fixture(quantity = 1)
        requested = self.handler(sizeValue = 100)
        self.assertEqual(order_sizing.getExplicitOrderQuantity(requested, position, 100, 10, 2, 3), 0.2)
        self.assertEqual(order_sizing.getExplicitOrderQuantity(requested, position, 55, 100, 2, 3), 0.1)
        requested['price'] = 200
        self.assertEqual(order_sizing.getExplicitOrderQuantity(requested, position, 100, 10, 2, 3), 0.1)

    def testExplicitSizeMeaningAndExitClamp(self):
        _, position = self.fixture(quantity = 2)
        for kind, value, expected in (('QUANTITY', 0.3, 0.3), ('AMOUNT', 20, 0.4),
                                      ('POSITION_RATIO', 0.25, 0.5), ('QUANTITY', 99, 2)):
            with self.subTest(kind = kind, value = value):
                handler = self.handler('EXIT', 'SELL', kind, value)
                self.assertEqual(order_sizing.getExplicitOrderQuantity(handler, position, 100, 100, 2, 3), expected)
        self.assertEqual(order_sizing.getExplicitOrderQuantity(self.handler(sizeType = 'POSITION_RATIO'), position, 100, 100, 2, 3), 0)

    def testExplicitLotDoesNotLoseAUnitWhenCheckedRepeatedly(self):
        _, position = self.fixture()
        handler = self.handler(sizeValue = 0.3)
        for _ in range(3):
            quantity = order_sizing.getExplicitOrderQuantity(handler, position, 100, 100, 2, 1)
            self.assertEqual(quantity, 0.3)
            handler['sizeValue'] = quantity

    def testBothExecutorsRejectOppositeEntryAndBoundExit(self):
        for live in (True, False):
            with self.subTest(live = live):
                instance, position = self.fixture(live, quantity = 1)
                position['_tradeHandlers'].append(self.handler(side = 'SELL'))
                self.process(instance, live)
                self.assertIsNone(position['_orderCreationRequest'])
                position['_tradeHandlers'].append(self.handler('EXIT', 'SELL', sizeValue = 999))
                self.process(instance, live)
                self.assertEqual(position['_orderCreationRequest']['orderParams']['quantity'], 1)
                self.assertEqual(position['_orderCreationRequest']['targetQuantity'], 0)

    def testBothExecutorsPropagateStrategyMetadataOutsideOrderParams(self):
        for live in (True, False):
            with self.subTest(live = live):
                instance, position = self.fixture(live)
                position['_tradeHandlers'].append(self.handler(sizeValue = 0.5))
                self.process(instance, live)
                request = position['_orderCreationRequest']
                self.assertEqual(request['strategyID'], 'custom')
                self.assertEqual(request['tradeConfigurationCode'], 'CONFIG')
                self.assertEqual(request['orderParams']['quantity'], 0.5)
                for key in ('strategyID', 'tradeConfigurationCode', 'expiration', 'sizeType', 'sizeValue'):
                    self.assertNotIn(key, request['orderParams'])

    def testEquivalentOrderRequestsAcrossCores(self):
        for orderType in ('MARKET', 'LIMIT'):
            for side in ('BUY', 'SELL'):
                for action, amount in (('ENTRY', .125), ('EXIT', .25), ('CLEAR', 0)):
                    with self.subTest(orderType = orderType, side = side, action = action):
                        requests = []
                        for live in (True, False):
                            quantity = 0 if action == 'ENTRY' else (-1 if side == 'BUY' else 1)
                            instance, position = self.fixture(live, quantity = quantity)
                            price = 99.5 if side == 'BUY' else 100.5
                            position['_tradeHandlers'].append(self.handler(
                                action, side, sizeValue = amount, orderType = orderType,
                                price = price if orderType == 'LIMIT' else None,
                                reduceOnly = action != 'ENTRY'))
                            self.process(instance, live)
                            request = position['_orderCreationRequest']
                            self.assertIsNotNone(request)
                            params = request['orderParams']
                            requests.append((request['logicSource'], request['targetQuantity'],
                                             params['symbol'], params['type'], params['side'],
                                             params['quantity'], params.get('price')))
                        self.assertEqual(*requests)

    def testBothExecutorsDiscardExpiredHandlerBeforeDispatch(self):
        for live in (True, False):
            instance, position = self.fixture(live)
            position['_tradeHandlers'].append(self.handler(expiration = 1))
            self.process(instance, live)
            self.assertIsNone(position['_orderCreationRequest'])

    def testLiveExplicitCancelMatchesAndDoesNotRepeat(self):
        instance, position = self.fixture()
        request = self.restingOrder()
        position['_orderCreationRequest'] = request
        position['_tradeHandlers'].extend((self.handler('CANCEL'), self.handler('CANCEL')))
        self.process(instance, True)
        self.assertEqual(request['status'], 'CANCELING')
        instance._Account__virtualServer.cancelOrder.assert_called_once()
        position['_tradeHandlers'].append(self.handler('CANCEL'))
        self.process(instance, True)
        instance._Account__virtualServer.cancelOrder.assert_called_once()

    def testCancellationProtectsForeignManualAndForcedOrders(self):
        changes = ({'strategyID': 'other'}, {'tradeConfigurationCode': 'OTHER'},
                   {'strategyID': None, 'tradeHandlerID': None}, {'logicSource': 'FSLIMMED'},
                   {'logicSource': 'FSLCLOSE'}, {'logicSource': 'FORCECLEAR'},
                   {'orderParams': {'symbol': 'ETHUSDT', 'side': 'BUY'}},
                   {'orderParams': {'symbol': 'BTCUSDT', 'side': 'SELL'}})
        for live in (True, False):
            for change in changes:
                with self.subTest(live = live, change = change):
                    instance, position = self.fixture(live)
                    request = self.restingOrder(**deepcopy(change))
                    position['_orderCreationRequest'] = request
                    if not live:
                        instance._Simulation__orders['ORDER'] = {}
                    position['_tradeHandlers'].append(self.handler('CANCEL'))
                    self.process(instance, live)
                    self.assertIs(position['_orderCreationRequest'], request)
                    if live:
                        instance._Account__virtualServer.cancelOrder.assert_not_called()
                    else:
                        self.assertIn('ORDER', instance._Simulation__orders)

    def testResearchExplicitCancelRemovesOnlyMatchingPendingOrder(self):
        instance, position = self.fixture(False)
        position['_orderCreationRequest'] = self.restingOrder()
        instance._Simulation__orders = {'ORDER': {}, 'UNRELATED': {}}
        position['_tradeHandlers'].extend((self.handler('CANCEL'), self.handler('CANCEL')))
        self.process(instance, False)
        self.assertIsNone(position['_orderCreationRequest'])
        self.assertEqual(instance._Simulation__orders, {'UNRELATED': {}})

    def testExpiredCancellationCannotRemovePendingOrder(self):
        for live in (True, False):
            instance, position = self.fixture(live)
            request = self.restingOrder()
            position['_orderCreationRequest'] = request
            position['_tradeHandlers'].append(self.handler('CANCEL', expiration = 1))
            self.process(instance, live)
            self.assertIs(position['_orderCreationRequest'], request)

    def testLiveGenericHandlersAndEmptyQueueDoNotAutomaticallyCancel(self):
        for strategyID in ('custom', 'tef'):
            for handlers in ((), (self.handler(),)):
                instance, position = self.fixture()
                request = self.restingOrder(strategyID = strategyID)
                position['_orderCreationRequest'] = request
                position['_tradeHandlers'].extend(deepcopy(handlers))
                self.process(instance, True)
                instance._Account__virtualServer.cancelOrder.assert_not_called()
                self.assertEqual(request['status'], 'RESTING')

    def testLiveExpiredGenericQueueIsPrunedWhileOCRIsResting(self):
        instance, position = self.fixture()
        request = self.restingOrder()
        position['_orderCreationRequest'] = request
        old = self.handler(generationTime_ns = time.time_ns()-20_000_000_000,
                           suspendedTime_ns = 100_000_000_000)
        expired = self.handler(expiration = 1)
        current = self.handler()
        position['_tradeHandlers'].extend((old, expired, current))
        self.process(instance, True)
        self.assertEqual(list(position['_tradeHandlers']), [current])
        self.assertIs(position['_orderCreationRequest'], request)
        instance._Account__virtualServer.cancelOrder.assert_not_called()

    def testLiveQueuePruningPreservesLegacySuspensionAndForcedHandler(self):
        instance, position = self.fixture(quantity = 1)
        request = self.restingOrder(strategyID = 'tef', tradeHandlerID = 99)
        position['_orderCreationRequest'] = request
        legacy = self.handler(strategyID = 'tef', generationTime_ns = time.time_ns()-20_000_000_000,
                              suspendedTime_ns = 100_000_000_000)
        position['_tradeHandlers'].append(legacy)
        self.process(instance, True)
        self.assertEqual(list(position['_tradeHandlers']), [legacy])
        forced = self.handler('FSLIMMED', 'SELL', strategyID = None, id = None)
        position['_tradeHandlers'].append(forced)
        self.process(instance, True)
        self.assertEqual(list(position['_tradeHandlers']), [forced])
        instance._Account__virtualServer.cancelOrder.assert_called_once()

    def testLiveTEFAutomaticReplacementStillCancels(self):
        instance, position = self.fixture()
        position['_orderCreationRequest'] = self.restingOrder(strategyID = 'tef')
        position['_tradeHandlers'].append(self.handler(strategyID = 'tef'))
        self.process(instance, True)
        instance._Account__virtualServer.cancelOrder.assert_called_once()

    def testResearchFSLPreemptsPersistentGenericOrder(self):
        instance, position = self.fixture(False, quantity = 1)
        position['_orderCreationRequest'] = self.restingOrder()
        instance._Simulation__orders['ORDER'] = {}
        position['_tradeHandlers'].extend((self.handler(),
            self.handler('FSLIMMED', 'SELL', strategyID = None, price = 90)))
        self.process(instance, False)
        self.assertNotIn('ORDER', instance._Simulation__orders)
        request = position['_orderCreationRequest']
        self.assertEqual(request['logicSource'], 'FSLIMMED')
        self.assertEqual(request['targetQuantity'], 0)
        self.assertEqual(request['tcTrackerUpdate']['slExited']['onComplete'], ('LONG', 1000))

    def testLiveFSLPreemptsGenericOrderButExplicitCancelCannot(self):
        instance, position = self.fixture(quantity = 1)
        position['_orderCreationRequest'] = self.restingOrder()
        position['_tradeHandlers'].append(self.handler('FSLIMMED', 'SELL', strategyID = None, id = None))
        self.process(instance, True)
        instance._Account__virtualServer.cancelOrder.assert_called_once()

    def prepareResearchExecution(self, instance, position, strategyID = 'custom', price = 100):
        request = self.restingOrder(strategyID = strategyID)
        position['_orderCreationRequest'] = request
        position['liquidationPrice'] = None
        instance._Simulation__considerSlippage = False
        instance._Simulation__processTrade = Mock()
        instance._Simulation__liquidatePosition = Mock()
        instance._Simulation__orders = {'ORDER': {'side': 'BUY', 'orderType': 'LIMIT',
            'quantity': 1, 'price': price, 'recompare': False}}
        instance._Simulation__data_raw = {'BTCUSDT': {'kline': {1020: {
            constants.KLINDEX_OPENPRICE: 100, constants.KLINDEX_LOWPRICE: 90,
            constants.KLINDEX_HIGHPRICE: 110, constants.KLINDEX_CLOSEPRICE: 100}}, 'depth': {}}}
        return request

    def testResearchUnfilledGenericLimitRemainsPending(self):
        instance, position = self.fixture(False)
        request = self.prepareResearchExecution(instance, position, price = 80)
        self.assertFalse(instance._Simulation__processTrades('BTCUSDT', 1020))
        self.assertIs(position['_orderCreationRequest'], request)
        self.assertIn('ORDER', instance._Simulation__orders)
        instance._Simulation__processTrade.assert_not_called()

    def testResearchPersistentEntryRechecksFundsWithoutCancelling(self):
        instance, position = self.fixture(False)
        request = self.prepareResearchExecution(instance, position)
        instance._Simulation__assets['USDT']['availableBalance'] = 10
        self.assertFalse(instance._Simulation__processTrades('BTCUSDT', 1020))
        self.assertIs(position['_orderCreationRequest'], request)
        self.assertIn('ORDER', instance._Simulation__orders)
        instance._Simulation__processTrade.assert_not_called()
        instance._Simulation__assets['USDT']['availableBalance'] = 100
        self.assertTrue(instance._Simulation__processTrades('BTCUSDT', 1020))
        instance._Simulation__processTrade.assert_called_once()

    def testResearchRevalidationLeavesLegacyTEFExecutionUnchanged(self):
        instance, position = self.fixture(False)
        self.prepareResearchExecution(instance, position, strategyID = 'tef')
        instance._Simulation__assets['USDT']['availableBalance'] = 0
        self.assertTrue(instance._Simulation__processTrades('BTCUSDT', 1020))
        instance._Simulation__processTrade.assert_called_once()

    def testResearchUnaffordableEntryCannotSuppressLiquidation(self):
        instance, position = self.fixture(False, quantity = 1)
        self.prepareResearchExecution(instance, position)
        position['liquidationPrice'] = 95
        instance._Simulation__assets['USDT']['availableBalance'] = 0
        self.assertTrue(instance._Simulation__processTrades('BTCUSDT', 1020))
        instance._Simulation__processTrade.assert_not_called()
        instance._Simulation__liquidatePosition.assert_called_once_with(timestamp = 1020, symbol = 'BTCUSDT')
