"""Offline checks for an optional, Git-ignored personal strategy and its TCs.

Run only through tests/run_tests.py. No account constructors, exchange calls,
network, storage, credentials or generated test files are used.
"""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from common.trade_core.trade_control_tracker import (
    copyTradeControlTracker, getInitializedTradeControlTracker)
from common.trade_strat.strategy import evaluateTradingDecision
from common.trade_strat.strategy_loader import getStrategy
import test_strategy_execution as execution


PROJECT = Path(__file__).resolve().parents[2]
STRATEGY = 'live_trade_test_momentum'
MODULE = PROJECT / 'sys/data/common/trading_strategies' / STRATEGY / 'strategy.py'
SYMBOLS = ('XRPUSDT', 'RKLBUSDT')
PRIVATE_REASON = 'Optional Git-ignored personal live_trade_test_momentum strategy is absent'


def configuration(symbol='XRPUSDT', interval=0, **changes):
    result = {'strategyType': STRATEGY,
              'strategyParams': {'symbol': symbol, 'threshold': .001,
                                 'minEntryIntervalMinutes': interval},
              'direction': 'BOTH', 'postStopLossReentry': False,
              'leverage': 1, 'isolated': True,
              'orderType': 'MARKET', 'orderOffset': .001}
    result.update(changes)
    return result


def position(**changes):
    result = {'quoteAsset': 'USDT', 'quantity': 0, 'leverage': 1,
              'isolated': True, 'maxAllocatedBalance': 10,
              'tradeStatus': True, 'reduceOnly': False}
    result.update(changes)
    return result


def decision(tracker, timestamp, close, *, symbol='XRPUSDT', config=None,
             current=None, orders=None, expired=False):
    return evaluateTradingDecision(
        symbol, timestamp, {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': close},
        {'USDT': {'availableBalance': 20, 'walletBalance': 20}},
        {symbol: position() if current is None else current},
        configuration(symbol) if config is None else config, tracker,
        orders=orders, expired=expired)


def signature(handlers):
    return [(handler.action, handler.side) for handler in handlers]


@unittest.skipUnless(MODULE.is_file(), PRIVATE_REASON)
class LiveTradeTestMomentumTests(unittest.TestCase):
    def testOfficialLoaderAndExampleSignalsMatchForBothSymbols(self):
        self.assertEqual(type(getStrategy(STRATEGY)).__name__, 'Strategy')
        for symbol in SYMBOLS:
            ours, example = getInitializedTradeControlTracker(), getInitializedTradeControlTracker()
            cfg = configuration(symbol)
            baseline = {**cfg, 'strategyType': 'example_momentum',
                        'strategyParams': {'threshold': .001, 'quantity': .1}}
            # Caller-supplied positions cover long/short entry, held positions,
            # full reversals and subthreshold moves without simulating fills.
            stream = ((60, 100, 0), (120, 100.2, 0), (180, 100.3, .1),
                      (240, 100.0, .1), (300, 99.8, 0), (360, 99.7, -.1),
                      (420, 100, -.1), (480, 100.01, 0))
            for timestamp, close, quantity in stream:
                with self.subTest(symbol=symbol, timestamp=timestamp):
                    current = position(quantity=quantity)
                    result = decision(ours, timestamp, close, symbol=symbol, config=cfg, current=current)
                    expected = decision(example, timestamp, close, symbol=symbol, config=baseline, current=current)
                    self.assertEqual(signature(result), signature(expected))
                    for actual, reference in zip(result, expected):
                        self.assertEqual(actual.orderType, reference.orderType)
                        self.assertEqual(actual.price, reference.price)
                        self.assertEqual(actual.reduceOnly, reference.reduceOnly)
                        self.assertEqual(actual.strategyID, STRATEGY)
                        self.assertIn(actual.action, ('ENTRY', 'CLEAR'))
                        if actual.action == 'ENTRY':
                            self.assertEqual((actual.sizeType, actual.sizeValue), ('AMOUNT', 10))
                        else:
                            self.assertEqual((actual.sizeType, actual.sizeValue),
                                             (reference.sizeType, reference.sizeValue))

    def testBaselineMissingCloseDuplicatesAndOutOfOrder(self):
        tracker = getInitializedTradeControlTracker()
        self.assertEqual(decision(tracker, 60, 100), ())
        self.assertEqual(decision(tracker, 60, 200), ())
        self.assertEqual(decision(tracker, 59, 300), ())
        self.assertEqual(signature(decision(tracker, 120, 100.2)), [('ENTRY', 'BUY')])
        before = deepcopy(tracker)
        with self.assertRaises(ValueError):
            decision(tracker, 180, None)
        self.assertEqual(tracker, before)

    def testCooldownBoundaryDuplicateAndClearDoNotChangeEntryClock(self):
        tracker = getInitializedTradeControlTracker()
        cfg = configuration(interval=10)
        decision(tracker, 60, 100, config=cfg)
        self.assertEqual(signature(decision(tracker, 120, 101, config=cfg)), [('ENTRY', 'BUY')])
        self.assertEqual(decision(tracker, 120, 150, config=cfg), ())
        self.assertEqual(decision(tracker, 119, 150, config=cfg), ())
        self.assertEqual(signature(decision(tracker, 180, 99, config=cfg,
                                            current=position(quantity=.1))), [('CLEAR', 'SELL')])
        self.assertEqual(decision(tracker, 719, 100, config=cfg), ())
        self.assertEqual(signature(decision(tracker, 720, 101, config=cfg)), [('ENTRY', 'BUY')])

    def testCooldownZeroDoesNotImposeAnExtraMinute(self):
        tracker = getInitializedTradeControlTracker()
        decision(tracker, 60, 100)
        self.assertTrue(decision(tracker, 120, 101))
        self.assertTrue(decision(tracker, 180, 102))

    def testPendingOrderSuppressesSignalWithoutCancellingAndAdvancesBaseline(self):
        tracker = getInitializedTradeControlTracker()
        decision(tracker, 60, 100)
        request = {'status': 'RESTING', 'strategyID': STRATEGY,
                   'tradeConfigurationCode': 'CONFIG',
                   'orderParams': {'symbol': 'XRPUSDT', 'side': 'BUY',
                                   'type': 'LIMIT', 'quantity': .1, 'price': 99}}
        current = position(_orderCreationRequest=request)
        before = deepcopy(current)
        self.assertEqual(decision(tracker, 120, 101,
                                  current=current), ())
        self.assertEqual(current, before)
        self.assertEqual(decision(tracker, 180, 101.01), ())
        self.assertEqual(signature(decision(tracker, 240, 102)), [('ENTRY', 'BUY')])

    def testStateCheckpointsAreDetachedAndReproduceContinuation(self):
        tracker = getInitializedTradeControlTracker()
        decision(tracker, 60, 100)
        checkpoint = copyTradeControlTracker(tracker)
        source = deepcopy(tracker)
        first = decision(tracker, 120, 101)
        self.assertEqual(checkpoint, source)
        self.assertEqual(first, decision(checkpoint, 120, 101))
        checkpoint['strategyState'][STRATEGY]['previousClose'] = 999
        self.assertNotEqual(checkpoint['strategyState'], tracker['strategyState'])

    def testInvalidParametersFailWithoutCommittingState(self):
        badParams = ({'symbol': 'BTCUSDT'}, {'threshold': 0}, {'threshold': True},
                     {'minEntryIntervalMinutes': -1}, {'minEntryIntervalMinutes': 1.5},
                     {'minEntryIntervalMinutes': True}, {'extra': 1})
        for updates in badParams:
            tracker = getInitializedTradeControlTracker()
            cfg = configuration()
            cfg['strategyParams'].update(updates)
            before = deepcopy(tracker)
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                decision(tracker, 60, 100, config=cfg)
            self.assertEqual(tracker, before)
        for missing in ('symbol', 'threshold', 'minEntryIntervalMinutes'):
            cfg = configuration()
            del cfg['strategyParams'][missing]
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                decision(getInitializedTradeControlTracker(), 60, 100, config=cfg)

    def testEntryControlsDoNotCreateEntriesButKeepClear(self):
        for updates in ({'leverage': 2}, {'isolated': False}, {'maxAllocatedBalance': 9},
                        {'maxAllocatedBalance': 11}, {'leverage': True},
                        {'isolated': None}, {'maxAllocatedBalance': None}):
            with self.subTest(updates=updates):
                tracker = getInitializedTradeControlTracker()
                decision(tracker, 60, 100)
                self.assertEqual(decision(tracker, 120, 101, current=position(**updates)), ())
                self.assertEqual(signature(decision(tracker, 180, 99,
                                                    current=position(quantity=.1, **updates))),
                                 [('CLEAR', 'SELL')])
        for cfg in (configuration(leverage=2), configuration(leverage=True),
                    configuration(isolated=None)):
            tracker = getInitializedTradeControlTracker()
            decision(tracker, 60, 100, config=cfg)
            self.assertEqual(decision(tracker, 120, 101, config=cfg), ())
        tracker = getInitializedTradeControlTracker()
        decision(tracker, 60, 100)
        before = deepcopy(tracker)
        with self.assertRaises(ValueError):
            decision(tracker, 120, 101, symbol='RKLBUSDT', config=configuration('XRPUSDT'))
        self.assertEqual(tracker, before)

    def testCrossModeRequiresMatchingActualPosition(self):
        tracker = getInitializedTradeControlTracker()
        cfg = configuration(isolated=False)
        decision(tracker, 60, 100, config=cfg, current=position(isolated=False))
        self.assertEqual(signature(decision(tracker, 120, 101, config=cfg,
                                            current=position(isolated=False))), [('ENTRY', 'BUY')])

    def testSharedEngineRejectsStoppedRestrictedReduceOnlyAndExpiredEntries(self):
        cases = ((configuration(direction='SHORT'), position(), False),
                 (configuration(), position(reduceOnly=True), False),
                 (configuration(), position(tradeStatus=False), False),
                 (configuration(), position(), True))
        for cfg, current, expired in cases:
            tracker = getInitializedTradeControlTracker()
            decision(tracker, 60, 100, config=cfg, current=current)
            self.assertEqual(decision(tracker, 120, 101, config=cfg, current=current,
                                      expired=expired), ())

    def testUnchangedLiveOrderHandlerResolvesMarketLimitAndAdaptive(self):
        fixture = execution.StrategyExecutionTests(methodName='runTest')
        fixture.Account = execution._loadClass('src/live/core/trading/accounts/account.py', 'Account')
        for mode in ('MARKET', 'LIMIT', 'ADAPTIVE'):
            for action in ('ENTRY', 'CLEAR', 'EXIT'):
                with self.subTest(mode=mode, action=action):
                    account, current = fixture.fixture(quantity=0 if action == 'ENTRY' else .1)
                    tc = account._Account__tradeConfigurations_loaded['CONFIG']
                    tc.update(leverage=1, orderType=mode, orderOffset=.001)
                    current['allocatedBalance'] = 10
                    current['_tradeHandlers'].append(fixture.handler(
                        action, 'BUY' if action == 'ENTRY' else 'SELL',
                        'AMOUNT' if action == 'ENTRY' else 'QUANTITY',
                        10 if action == 'ENTRY' else .05,
                        strategyID=STRATEGY, orderType=None))
                    account._Account__processTradeHandlers()
                    request = current['_orderCreationRequest']
                    self.assertIsNotNone(request)
                    expected = ('MARKET' if action == 'CLEAR' else 'LIMIT') if mode == 'ADAPTIVE' else mode
                    self.assertEqual(request['orderParams']['type'], expected)
                    if action == 'ENTRY':
                        self.assertLessEqual(request['orderParams']['quantity'] *
                                             request['orderParams'].get('price', 100), 10)
                    params = request['orderParams']
                    self.assertEqual(params['reduceOnly'], action != 'ENTRY')
                    if expected == 'LIMIT':
                        self.assertEqual(params['timeInForce'], 'GTX')
                        self.assertGreater(params['price'], 0)
                    else:
                        self.assertNotIn('timeInForce', params)
                        self.assertNotIn('price', params)
                    # Only a mock receives this request; no server is started.
                    account._Account__virtualServer.createOrder.assert_called_once_with(
                        localID='LOCAL', symbol='BTCUSDT', orderParams=params)

    def testAllTwelveTCSignalsReachLiveMockWithTheirActualSymbol(self):
        fixture = execution.StrategyExecutionTests(methodName='runTest')
        fixture.Account = execution._loadClass('src/live/core/trading/accounts/account.py', 'Account')
        directory = PROJECT / 'scripts/live/live_trade_test_momentum'
        for index in range(1, 7):
            for symbol in SYMBOLS:
                cfg = json.loads((directory / f'TS{index:02d}_{symbol}.tc').read_text(encoding='utf-8'))
                for action, quantity, close in (('ENTRY', 0, 101), ('CLEAR', .1, 99)):
                    with self.subTest(index=index, symbol=symbol, action=action):
                        account, current = fixture.fixture(quantity=quantity)
                        # Change fixture inputs only; both production function
                        # bodies and the returned strategy instructions stay intact.
                        for field in ('positions', 'currencies', 'positions_def'):
                            mapping = getattr(account, '_Account__' + field)
                            mapping[symbol] = mapping.pop('BTCUSDT')
                        quantities = account._Account__orderSnapshot['quantities']
                        quantities[symbol] = quantities.pop('BTCUSDT')
                        account._Account__tradeConfigurations_loaded = {'CONFIG': cfg}
                        account._Account__tradeConfigurations = {'CONFIG': cfg}
                        current.update(leverage=cfg['leverage'], isolated=cfg['isolated'],
                                       maxAllocatedBalance=10, allocatedBalance=10, tradeStatus=True)
                        tracker = current['tradeControlTracker']
                        for timestamp, price in ((60, 100), (120, close)):
                            current['currentPrice'] = price
                            handlers = evaluateTradingDecision(
                                symbol, timestamp,
                                {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': price},
                                account._Account__assets, account._Account__positions, cfg, tracker)
                            if timestamp == 60:
                                self.assertEqual(handlers, ())
                        self.assertEqual(signature(handlers), [(action, 'BUY' if action == 'ENTRY' else 'SELL')])
                        signal = handlers[0]
                        current['_tradeHandlers'].append(fixture.handler(
                            signal.action, signal.side, signal.sizeType, signal.sizeValue,
                            orderType=signal.orderType, price=signal.price, reduceOnly=signal.reduceOnly,
                            strategyID=signal.strategyID, expiration=signal.expiration,
                            priority=signal.priority, timestamp=120))
                        account._Account__processTradeHandlers()
                        request = current['_orderCreationRequest']
                        self.assertIsNotNone(request)
                        self.assertEqual(request['strategyID'], signal.strategyID)
                        self.assertEqual(request['logicSource'], signal.action)
                        params = request['orderParams']
                        expected = cfg['orderType']
                        if expected == 'ADAPTIVE':
                            expected = 'MARKET' if action == 'CLEAR' else 'LIMIT'
                        self.assertEqual((params['symbol'], params['side'], params['type']),
                                         (symbol, signal.side, expected))
                        self.assertEqual(params['reduceOnly'], action == 'CLEAR')
                        if expected == 'LIMIT':
                            self.assertEqual(params['timeInForce'], 'GTX')
                            self.assertGreater(params['price'], 0)
                        else:
                            self.assertNotIn('price', params)
                            self.assertNotIn('timeInForce', params)
                        if action == 'ENTRY':
                            self.assertEqual((signal.sizeType, signal.sizeValue), ('AMOUNT', 10))
                            self.assertGreater(params['quantity'], 0)
                            self.assertLessEqual(params['quantity'] * params.get('price', close), 10)
                        else:
                            self.assertEqual(params['quantity'], quantity)
                            self.assertEqual(request['targetQuantity'], 0)
                        account._Account__virtualServer.createOrder.assert_called_once_with(
                            localID='LOCAL', symbol=symbol, orderParams=params)

    def testLiveInsufficientFundsCannotTurnEntryIntoAnOrder(self):
        fixture = execution.StrategyExecutionTests(methodName='runTest')
        fixture.Account = execution._loadClass('src/live/core/trading/accounts/account.py', 'Account')
        account, current = fixture.fixture()
        account._Account__assets['USDT']['availableBalance'] = 0
        current['_tradeHandlers'].append(fixture.handler(
            sizeType='AMOUNT', sizeValue=10, strategyID=STRATEGY))
        account._Account__processTradeHandlers()
        self.assertIsNone(current['_orderCreationRequest'])

    def testAllTwelvePersonalTradeConfigurationsExistAndLoad(self):
        directory = PROJECT / 'scripts/live/live_trade_test_momentum'
        modes = {'XRPUSDT': ('MARKET', 'ADAPTIVE', 'LIMIT'),
                 'RKLBUSDT': ('ADAPTIVE', 'LIMIT', 'MARKET')}
        expected = {f'TS{index:02d}_{symbol}.tc'
                    for index in range(1, 7) for symbol in SYMBOLS}
        # Module presence opts into this contract: missing local TCs must fail,
        # rather than silently turning an incomplete setup into a green skip.
        self.assertTrue(directory.is_dir(), 'Personal TC directory is missing')
        actual = {path.name for path in directory.glob('*.tc')}
        self.assertEqual(actual, expected)
        for index in range(1, 7):
            for symbol in SYMBOLS:
                with self.subTest(index=index, symbol=symbol):
                    cfg = json.loads((directory / f'TS{index:02d}_{symbol}.tc').read_text(encoding='utf-8'))
                    self.assertEqual(cfg['strategyType'], STRATEGY)
                    self.assertEqual(cfg['strategyParams'], {
                        'symbol': symbol, 'threshold': .001, 'minEntryIntervalMinutes': 0})
                    self.assertEqual(cfg['leverage'], 1)
                    self.assertIs(cfg['isolated'], index <= 3)
                    self.assertEqual(cfg['direction'], 'BOTH')
                    self.assertEqual(cfg['orderType'], modes[symbol][(index - 1) % 3])
                    self.assertGreaterEqual(cfg['orderOffset'], 0)
                    tracker = getInitializedTradeControlTracker()
                    current = position(isolated=cfg['isolated'])
                    self.assertEqual(decision(tracker, 60, 100, symbol=symbol,
                                              config=cfg, current=current), ())
                    handlers = decision(tracker, 120, 101, symbol=symbol,
                                        config=cfg, current=current)
                    self.assertEqual(signature(handlers), [('ENTRY', 'BUY')])
                    self.assertIsNone(handlers[0].orderType)

    def testPersonalPlanKeepsSixNonoverlappingTwoDaySetsDisconnected(self):
        path = PROJECT / 'scripts/live/live_trade_test_momentum/plan.json'
        self.assertTrue(path.is_file(), 'Personal plan.json is missing')
        plan = json.loads(path.read_text(encoding='utf-8'))
        self.assertIsNone(plan['startDate'])
        self.assertIs(plan['automaticExecution'], False)
        self.assertIs(plan['connected'], False)
        self.assertEqual(plan['accountSettings']['maxAllocatedBalance'],
                         {'value': 10, 'currency': 'USDT'})
        schedule = plan['schedule']
        self.assertEqual(len(schedule), 6)
        previousEnd = 0
        for index, item in enumerate(schedule, start=1):
            with self.subTest(index=index):
                self.assertEqual(item['set'], f'TS{index:02d}')
                self.assertEqual(item['relativeDay'], (index - 1) * 2)
                self.assertGreaterEqual(item['durationHours'], 48)
                self.assertGreaterEqual(item['relativeDay'] * 24, previousEnd)
                previousEnd = item['relativeDay'] * 24 + item['durationHours']
                self.assertIs(item['isolated'], index <= 3)
                self.assertEqual(item['configurations'],
                                 [f'TS{index:02d}_{symbol}.tc' for symbol in SYMBOLS])
