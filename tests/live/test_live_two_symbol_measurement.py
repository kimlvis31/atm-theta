"""Offline production-loader measurement regressions; never exchange approval.

Unlike test_two_symbol_strategy's test-only strategy, these cases load the
production strategy unchanged. Control observations and fills are synthetic;
they do not prove live reconciliation, matching, fees, or profitability.
Run only with tests/run_tests.py test_live_two_symbol_measurement.
"""
from copy import deepcopy
import json
import os
import platform
import statistics
import subprocess
import time
import types
import unittest
from pathlib import Path
from collections import deque
from unittest.mock import Mock, patch

from common.trade_strat.configuration import copyStrategySettings

from common.trade_strat.strategy import TradingStrategy, evaluateStrategy
from common.trade_strat.strategy_loader import getStrategy
from common.trade_strat.trading_context import createTradingContext

import test_master_trade_orders as master
from live.core.trading.accounts.measurement_control import MeasurementControl
from common.trade_core import trade_control_tracker


TYPE = 'two_symbol_measurement'
SYMBOLS = ('XRPUSDT', 'RKLBUSDT')


def configuration(symbol, enabled=True):
    return dict(strategyType=TYPE, strategyParams={'enabled': enabled},
                leverage=1, isolated=symbol == SYMBOLS[0],
                direction='LONG', postStopLossReentry=False,
                orderType='MARKET' if symbol == SYMBOLS[0] else 'ADAPTIVE',
                orderOffset=0)


def positions():
    return {symbol: dict(quoteAsset='USDT', quantity=0.0, currentPrice=1.0,
                         entryPrice=None, tradeStatus=True, reduceOnly=False,
                         leverage=1, isolated=symbol == SYMBOLS[0],
                         maxAllocatedBalance=10.0, tradeConfigurationCode=symbol,
                         _orderCreationRequest=None)
            for symbol in SYMBOLS}


def control(timestamp=0, **updates):
    value = dict(enabled=True, state_known=True, risk_halted=False,
                 cleanup_pending=False, entry_cancel_confirmed=True,
                 fills_reconciled=True, new_entry_allowed=True,
                 round_trip_index=0, entry_due=True, clear_due=False,
                 position_revision=0, session_id='synthetic-session',
                 timestamp=timestamp)
    value.update(updates)
    return value


class ProductionMeasurementStrategyTests(master.OfflineTests):
    def setUp(self):
        super().setUp()
        self.positions = positions()
        self.trackers = {symbol: {'slExited': None} for symbol in SYMBOLS}

    def evaluate(self, symbol=SYMBOLS[0], timestamp=0, controls=None, config=None):
        tracker = self.trackers[symbol]
        if controls is not None:
            tracker.setdefault('strategyState', {}).setdefault(TYPE, {})[
                '_measurement_control'] = deepcopy(controls)
        context = createTradingContext(symbol, timestamp, {},
            {'USDT': {'walletBalance': 50.0, 'marginBalance': 50.0,
                      'availableBalance': 50.0}}, self.positions)
        return evaluateStrategy(context, configuration(symbol) if config is None else config, tracker)

    def test_production_loader_and_default_dual_lock(self):
        strategy = getStrategy(TYPE)
        self.assertIsInstance(strategy, TradingStrategy)
        self.assertEqual(type(strategy).__module__, 'data.common.trading_strategies.' + TYPE + '.strategy')
        self.assertEqual(self.evaluate(), ())
        self.assertEqual(self.evaluate(controls=control(enabled=False)), ())
        self.assertEqual(self.evaluate(controls=control(), config=configuration(SYMBOLS[0], False)), ())

    def test_approved_synthetic_entry_and_duplicate_slot(self):
        for slot, symbol in enumerate(SYMBOLS):
            with self.subTest(symbol=symbol):
                handlers = self.evaluate(symbol, controls=control(round_trip_index=slot))
                self.assertEqual(len(handlers), 1)
                entry = handlers[0]
                self.assertEqual((entry.action, entry.side, entry.sizeType, entry.sizeValue),
                                 ('ENTRY', 'BUY', 'AMOUNT', 10))
                self.assertFalse(entry.reduceOnly)
                self.assertEqual(self.evaluate(symbol, controls=control(round_trip_index=slot)), ())

    def test_unknown_unconfirmed_and_halted_entry_are_blocked(self):
        for update in ({'state_known': False}, {'fills_reconciled': False},
                       {'new_entry_allowed': False}, {'risk_halted': True},
                       {'cleanup_pending': True}, {'timestamp': -1}):
            with self.subTest(update=update):
                self.trackers = {symbol: {'slExited': None} for symbol in SYMBOLS}
                self.assertEqual(self.evaluate(controls=control(**update)), ())

    def test_clear_is_explicit_market_reduce_only_and_duplicate_safe(self):
        for symbol in SYMBOLS:
            with self.subTest(symbol=symbol):
                self.positions[symbol]['quantity'] = 2.0
                command = control(timestamp=180, entry_due=False, clear_due=True,
                                  position_revision=1)
                handlers = self.evaluate(symbol, 180, command)
                self.assertEqual(len(handlers), 1)
                self.assertEqual((handlers[0].action, handlers[0].side,
                                  handlers[0].orderType, handlers[0].reduceOnly),
                                 ('CLEAR', 'SELL', 'MARKET', True))
                self.assertEqual(self.evaluate(symbol, 180, command), ())

    def test_account_context_does_not_expose_identity_or_credentials(self):
        source = {'USDT': {'walletBalance': 50.0, 'localID': 'PRIVATE_ACCOUNT',
                           'apiKey': 'PRIVATE_KEY'}}
        context = createTradingContext(SYMBOLS[0], 0, {}, source, self.positions)
        serialized = repr(context)
        self.assertNotIn('PRIVATE_ACCOUNT', serialized)
        self.assertNotIn('PRIVATE_KEY', serialized)
        self.assertEqual(source['USDT']['apiKey'], 'PRIVATE_KEY')

    def test_virtual_day_alternates_240_round_trips_through_real_loader(self):
        entries, clears = [], []
        for slot in range(240):
            symbol = SYMBOLS[slot % 2]
            timestamp = slot * 360
            command = control(timestamp, round_trip_index=slot)
            handlers = self.evaluate(symbol, timestamp, command)
            self.assertEqual(len(handlers), 1)
            self.assertEqual(handlers[0].action, 'ENTRY')
            entries.append((timestamp, symbol))
            self.assertEqual(self.evaluate(symbol, timestamp, command), ())
            # Scripted fill is fixture data, never exchange/account evidence.
            self.positions[symbol]['quantity'] = 2.0
            command = control(timestamp + 180, round_trip_index=slot,
                              entry_due=False, clear_due=True, position_revision=slot + 1)
            handlers = self.evaluate(symbol, timestamp + 180, command)
            self.assertEqual(len(handlers), 1)
            self.assertEqual((handlers[0].action, handlers[0].reduceOnly), ('CLEAR', True))
            clears.append((timestamp + 180, symbol))
            self.positions[symbol]['quantity'] = 0.0
        self.assertEqual((len(entries), len(clears)), (240, 240))
        self.assertEqual([sum(symbol == value for _, value in entries) for symbol in SYMBOLS], [120, 120])
        self.assertTrue(all(closed[0] - opened[0] == 180
                            for opened, closed in zip(entries, clears)))
        self.assertLess(clears[-1][0], 86400)

    def resting_order(self, owner=TYPE, executed=0.0):
        self.positions[SYMBOLS[1]]['_orderCreationRequest'] = dict(
            status='RESTING', strategyID=owner, tradeConfigurationCode=SYMBOLS[1],
            executedQuantity=executed, orderParams=dict(
                symbol=SYMBOLS[1], type='LIMIT', side='BUY', quantity=2.0,
                price=1.0, reduceOnly=False, timeInForce='GTX'))

    def test_partial_entry_cancels_once_and_waits_for_confirmed_clear(self):
        symbol = SYMBOLS[1]
        self.positions[symbol]['quantity'] = 0.5
        self.resting_order(executed=0.5)
        command = control(180, round_trip_index=1, entry_due=False,
                          clear_due=True, entry_cancel_confirmed=False,
                          fills_reconciled=False, position_revision=1)
        handlers = self.evaluate(symbol, 180, command)
        self.assertEqual([handler.action for handler in handlers], ['CANCEL'])
        self.assertEqual(self.evaluate(symbol, 180, command), ())
        self.positions[symbol]['_orderCreationRequest'] = None
        self.assertEqual(self.evaluate(symbol, 180, command), ())
        command.update(entry_cancel_confirmed=True, fills_reconciled=True)
        handlers = self.evaluate(symbol, 180, command)
        self.assertEqual([handler.action for handler in handlers], ['CLEAR'])
        self.assertTrue(handlers[0].reduceOnly)

    def test_foreign_order_is_never_cancelled_or_cleared(self):
        self.resting_order(owner='manual_or_other_strategy')
        self.positions[SYMBOLS[1]]['quantity'] = 0.5
        command = control(180, round_trip_index=1, entry_due=False, clear_due=True)
        self.assertEqual(self.evaluate(SYMBOLS[1], 180, command), ())

    def test_risk_constraints_reject_wrong_allocation_leverage_and_margin(self):
        for field, value in (('leverage', 2), ('maxAllocatedBalance', 11), ('isolated', False)):
            with self.subTest(field=field):
                self.positions = positions()
                self.trackers = {symbol: {'slExited': None} for symbol in SYMBOLS}
                self.positions[SYMBOLS[0]][field] = value
                with self.assertRaises(ValueError):
                    self.evaluate(controls=control())

    def test_control_is_ephemeral_and_other_account_state_is_independent(self):
        self.assertEqual(len(self.evaluate(controls=control())), 1)
        saved = self.trackers[SYMBOLS[0]]['strategyState'][TYPE]
        self.assertNotIn('_measurement_control', saved)
        self.assertEqual(self.evaluate(), ())
        first = deepcopy(self.trackers)
        self.trackers = {symbol: {'slExited': None} for symbol in SYMBOLS}
        self.assertEqual(len(self.evaluate(controls=control())), 1)
        self.assertEqual(first[SYMBOLS[0]]['strategyState'][TYPE]['entryKey'],
                         self.trackers[SYMBOLS[0]]['strategyState'][TYPE]['entryKey'])

    def test_disabled_template_uses_real_trade_configuration_parser(self):
        template = json.loads((Path(__file__).resolve().parents[2] /
            'scripts/live/two_symbol_measurement.json').read_text(encoding='utf-8'))
        configs = template['tradeConfigurations']
        configuration_class = master.production_class(
            'src/live/core/trading/trade_configurations.py', 'TradeConfigurations',
            copyStrategySettings=copyStrategySettings)
        manager = configuration_class.__new__(configuration_class)
        manager._TradeConfigurations__configurations = configs
        self.assertEqual(set(template['positions']), set(SYMBOLS))
        for symbol, position in template['positions'].items():
            self.assertFalse(position['tradeStatus'])
            self.assertEqual(position['maxAllocatedBalance'], 10)
            parsed = manager.getConfiguration(position['tradeConfigurationCode'])
            self.assertEqual(parsed['strategyType'], TYPE)
            self.assertFalse(parsed['strategyParams']['enabled'])
            self.assertEqual(parsed['leverage'], 1)
            self.assertTrue(parsed['isolated'])
            self.assertEqual(parsed['orderType'], 'MARKET' if symbol == SYMBOLS[0] else 'ADAPTIVE')
        self.assertNotIn('localID', json.dumps(template))
        self.assertNotIn('accountID', json.dumps(template))


class MeasurementControlTests(master.OfflineTests):
    def test_entry_reservation_release_requires_confirmed_idle_current_slot(self):
        guard = MeasurementControl()
        current = positions()
        guard.observe(0, 50.0, current, completed=0)
        self.assertTrue(guard.resume(0, current))
        guard.slot = 7
        key = (guard.session, 7)
        state = dict(entryKey=key, clearKey=('clear',), cancelKey=('cancel',))
        current[SYMBOLS[1]]['_tradeHandlers'] = deque([{'strategyID': TYPE}])
        guard.release_entry_reservation(state, guard.snapshot(0, 0, SYMBOLS[1], current, True))
        self.assertEqual(state['entryKey'], key)
        current[SYMBOLS[1]]['_tradeHandlers'].clear()
        guard.uncertain = True
        guard.release_entry_reservation(state, guard.snapshot(0, 0, SYMBOLS[1], current, True))
        self.assertEqual(state['entryKey'], key)
        guard.uncertain = False
        guard.release_entry_reservation(state, guard.snapshot(0, 0, SYMBOLS[1], current, True))
        self.assertNotIn('entryKey', state)
        self.assertEqual(guard.slot, 7)
        self.assertEqual(state['clearKey'], ('clear',))
        self.assertEqual(state['cancelKey'], ('cancel',))

    def guard(self, balance=50.0):
        guard, current = MeasurementControl(), positions()
        guard.observe(0, balance, current, completed=0)
        self.assertTrue(guard.resume(0, current))
        return guard, current

    def test_decimal_decline_boundary_and_hourly_step_recovery(self):
        guard, current = self.guard()
        guard.observe(3600, 49.90, current, completed=3600)
        self.assertEqual(guard.status()['interval_multiplier'], 1)
        guard.observe(3601, 49.89, current, completed=3601)
        self.assertEqual(guard.status()['interval_multiplier'], 2)
        guard.observe(7201, 49.78, current, completed=7201)
        self.assertEqual(guard.status()['interval_multiplier'], 4)
        guard.observe(10801, 49.78, current, completed=10801)
        self.assertEqual(guard.status()['interval_multiplier'], 2)
        guard.observe(14401, 49.78, current, completed=14401)
        self.assertEqual(guard.status()['interval_multiplier'], 1)

    def test_slowdown_retains_monotonic_consumed_slot(self):
        guard, current = self.guard()
        guard.entry(3500, SYMBOLS[0])
        guard.observe(3600, 49.89, current, completed=3600)
        value = guard.snapshot(3600, 3600, SYMBOLS[1], current, True)
        self.assertEqual(value['round_trip_index'], 1)
        self.assertFalse(value['entry_due'])
        guard.observe(4220, 49.89, current, completed=4220)
        self.assertTrue(guard.snapshot(4220, 4220, SYMBOLS[1], current, True)['entry_due'])
        guard.entry(4220, SYMBOLS[1])
        self.assertEqual(guard.snapshot(4220, 4220, SYMBOLS[0], current, True)['round_trip_index'], 2)

    def test_forty_boundary_and_halt_requires_manual_resume(self):
        guard, current = self.guard(40.0)
        self.assertFalse(guard.status()['risk_halted'])
        guard.observe(1, 39.99, current, completed=1)
        self.assertTrue(guard.status()['risk_halted'])
        self.assertFalse(guard.snapshot(1, 1, SYMBOLS[0], current, True)['new_entry_allowed'])
        self.assertFalse(guard.resume(1, current))
        guard.observe(2, 40.0, current, completed=2)
        self.assertTrue(guard.status()['risk_halted'])
        self.assertTrue(guard.resume(2, current))
        self.assertFalse(guard.status()['risk_halted'])

    def test_both_symbols_must_be_idle_and_snapshot_fresh(self):
        for change in ('quantity', '_orderCreationRequest', '_tradeHandlers'):
            with self.subTest(change=change):
                guard, current = self.guard()
                current[SYMBOLS[1]][change] = 1 if change == 'quantity' else {'pending': True}
                self.assertFalse(guard.snapshot(0, 0, SYMBOLS[0], current, True)['new_entry_allowed'])
        guard, current = self.guard()
        self.assertFalse(guard.snapshot(11, 11, SYMBOLS[0], current, True)['state_known'])
        self.assertFalse(guard.snapshot(0, 0, SYMBOLS[0], current, False)['new_entry_allowed'])
        guard.observe(12, 50.0, current)
        self.assertFalse(guard.snapshot(12, 12, SYMBOLS[0], current, True)['state_known'])

    def test_restart_and_manual_holdings_are_never_adopted_for_clear(self):
        guard, current = self.guard()
        current[SYMBOLS[0]]['quantity'] = 1.0
        guard.observe(1, 39.99, current, completed=1)
        value = guard.snapshot(181, 181, SYMBOLS[0], current, True)
        self.assertFalse(value['state_known'])
        self.assertFalse(value['clear_due'])
        restarted = MeasurementControl()
        restarted.observe(182, 39.99, current, completed=182)
        self.assertFalse(restarted.resume(182, current))
        self.assertFalse(restarted.snapshot(182, 182, SYMBOLS[0], current, True)['clear_due'])
        self.assertTrue(restarted.status()['restart_requires_manual_resume'])

    def test_real_account_status_is_locked_isolated_and_anonymous(self):
        account_class = master.production_class(master.ACCOUNT_SOURCE, 'Account',
            MeasurementControl=MeasurementControl, MEASUREMENT_SYMBOLS=SYMBOLS)
        first, second = account_class.__new__(account_class), account_class.__new__(account_class)
        first._Account__localID = 'PRIVATE_ACCOUNT_A'
        first._Account__buid = 'PRIVATE_USER_ID'
        status = first.getTwoSymbolMeasurementStatus()
        self.assertFalse(status['armed'])
        self.assertTrue(status['restart_requires_manual_resume'])
        self.assertNotIn('PRIVATE', json.dumps(status))
        self.assertIsNot(first._Account__measurementGuard, second._Account__measurementControl())
        first._Account__measurementGuard.halted = True
        self.assertFalse(second.getTwoSymbolMeasurementStatus()['risk_halted'])


class RealAccountMeasurementTests(master.OfflineTests):
    def fixture(self, account_class=None):
        # Import classes only; no constructor, service owner, file writer or DB.
        from live.core.trading.accounts import account as production
        import test_strategy_execution as execution
        helper = execution.StrategyExecutionTests()
        helper.Account = production.Account if account_class is None else account_class
        account, template = helper.fixture()
        current = positions()
        for symbol, position in current.items():
            base = deepcopy(template)
            base.update(position)
            base.update(precisions={'quantity': 3, 'price': 2, 'quote': 2},
                        allocatedBalance=10.0, _tradeHandlers=deque(),
                        _tradeHandlers_genCounter=0,
                        tradeControlTracker=trade_control_tracker.getInitializedTradeControlTracker())
            current[symbol] = base
        account._Account__positions = current
        account._Account__assets = {'USDT': {'availableBalance': 50.0,
            'walletBalance': 50.0, 'marginBalance': 50.0}}
        account._Account__tradeConfigurations_loaded = {symbol: configuration(symbol) for symbol in SYMBOLS}
        account._Account__currencies = {symbol: {'info_server': {'filters': []}} for symbol in SYMBOLS}
        account._Account__tradeStatus = True
        account._Account__accountControlRequest = None
        account._Account__accountType = 'ACTUAL'
        account._Account__ipcA = master.IPC()
        account._Account__accountStorage = Mock()
        account._Account__allocateBalance.return_value = 10.0
        return account, production

    def test_expired_catchup_does_not_reserve_current_entry_slot(self):
        account, production = self.fixture()
        symbol = SYMBOLS[0]
        current = account._Account__positions
        guard = account._Account__measurementControl()
        now = 1800000000
        guard.observe(now, 50.0, current, completed=now)
        self.assertTrue(guard.resume(now, current))
        with patch.object(production.time, 'time', return_value=now):
            timestamp = production.auxiliaries.getNextIntervalTickTimestamp(
                intervalID=production.KLINTERVAL, timestamp=now, nTicks=0)
            account._Account__handleAnalysisResult(symbol,
                {'OPENTIME': timestamp-86400, 'KLINE_CLOSEPRICE': 1.0})
            self.assertFalse(current[symbol]['_tradeHandlers'])
            self.assertEqual(guard.slot, 0)
            state = current[symbol]['tradeControlTracker'].get('strategyState', {}).get(TYPE, {})
            self.assertNotIn('entryKey', state)
            account._Account__handleAnalysisResult(symbol,
                {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': 1.0})
            # Repeated evaluation before OCR retains exactly one pending entry.
            account._Account__handleAnalysisResult(symbol,
                {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': 1.0})
            self.assertEqual(len(current[symbol]['_tradeHandlers']), 1)
            self.assertEqual(guard.slot, 0)
            account._Account__processTradeHandlers()
            self.assertEqual(guard.slot, 1)
            self.assertEqual(len(account._Account__ipcA.matching('createOrder')), 1)

    def test_discarded_entry_reservation_retries_same_slot_without_duplicate_request(self):
        account, production = self.fixture()
        symbol = SYMBOLS[0]
        current = account._Account__positions
        guard = account._Account__measurementControl()
        now = 1800000000
        guard.observe(now, 50.0, current, completed=now)
        self.assertTrue(guard.resume(now, current))
        with patch.object(production.time, 'time', return_value=now):
            timestamp = production.auxiliaries.getNextIntervalTickTimestamp(
                intervalID=production.KLINTERVAL, timestamp=now, nTicks=0)
            analysis = {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': 1.0}
            account._Account__handleAnalysisResult(symbol, analysis)
            current[symbol]['_tradeHandlers'][0]['expiration'] = now-1
            account._Account__processTradeHandlers()
            self.assertFalse(current[symbol]['_tradeHandlers'])
            self.assertEqual(guard.slot, 0)
            self.assertEqual(account._Account__ipcA.matching('createOrder'), [])
            account._Account__handleAnalysisResult(symbol, analysis)
            self.assertEqual(len(current[symbol]['_tradeHandlers']), 1)
            account._Account__processTradeHandlers()
            self.assertEqual(guard.slot, 1)
            # The pending OCR and uncertain observations must retain protection.
            account._Account__handleAnalysisResult(symbol, analysis)
            guard.lock('synthetic_uncertain_response')
            account._Account__handleAnalysisResult(symbol, analysis)
            self.assertFalse(current[symbol]['_tradeHandlers'])
            self.assertEqual(len(account._Account__ipcA.matching('createOrder')), 1)

    def test_actual_account_analysis_to_memory_ipc_and_post_only_rklb(self):
        account, production = self.fixture()
        current = account._Account__positions
        guard = account._Account__measurementControl()
        with patch.object(production.time, 'time', return_value=1800000000):
            guard.observe(1800000000, 50.0, current, completed=1800000000)
            self.assertTrue(guard.resume(1800000000, current))
            for slot, symbol in enumerate(SYMBOLS):
                # Synthetic confirmed flat snapshot after the previous round.
                if slot:
                    current[SYMBOLS[0]]['_orderCreationRequest'] = None
                    guard.observe(1800000000 + 360, 50.0, current, completed=1800000000 + 360)
                with patch.object(production.time, 'time', return_value=1800000000 + slot * 360):
                    timestamp = production.auxiliaries.getNextIntervalTickTimestamp(
                        intervalID=production.KLINTERVAL, timestamp=production.time.time(), nTicks=0)
                    account._Account__handleAnalysisResult(symbol,
                        {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': 1.0})
                    self.assertEqual(len(current[symbol]['_tradeHandlers']), 1)
                    account._Account__processTradeHandlers()
                request = account._Account__ipcA.matching('createOrder')[-1]
                params = request['functionParams']['orderParams']
                self.assertEqual(params['symbol'], symbol)
                self.assertFalse(params['reduceOnly'])
                self.assertLessEqual(params['quantity'] * params.get('price', 1), 10)
                self.assertEqual(params['type'], 'MARKET' if slot == 0 else 'LIMIT')
                if slot:
                    self.assertEqual(params['timeInForce'], 'GTX')
                    self.assertEqual(request['functionParams']['measurementStrategyID'], TYPE)

    def test_real_account_restart_never_emits_entry_without_resume(self):
        account, production = self.fixture()
        with patch.object(production.time, 'time', return_value=1800000000):
            account._Account__handleAnalysisResult(SYMBOLS[0],
                {'OPENTIME': 1800000000, 'KLINE_CLOSEPRICE': 1.0})
            account._Account__processTradeHandlers()
        self.assertEqual(account._Account__ipcA.matching('createOrder'), [])

    def test_no_analysis_timer_clears_owned_position_through_memory_ipc(self):
        account, production = self.fixture()
        current = account._Account__positions
        guard = account._Account__measurementControl()
        guard.observe(0, 50.0, current, completed=0)
        self.assertTrue(guard.resume(0, current))
        guard.entry(0, SYMBOLS[0])
        current[SYMBOLS[0]]['quantity'] = 2.0
        current[SYMBOLS[0]]['entryPrice'] = 1.0
        account._Account__measurementCompletedAt = 180
        with patch.object(production.time, 'time', return_value=180):
            account._Account__processMeasurementControl()
            self.assertEqual([h['type'] for h in current[SYMBOLS[0]]['_tradeHandlers']], ['CLEAR'])
            account._Account__processTradeHandlers()
        params = account._Account__ipcA.matching('createOrder')[-1]['functionParams']['orderParams']
        self.assertEqual((params['type'], params['side'], params['reduceOnly']), ('MARKET', 'SELL', True))
        self.assertEqual(params['quantity'], 2.0)

    def test_no_analysis_risk_cancels_only_owned_entry_and_preserves_foreign_queue(self):
        account, production = self.fixture()
        current = account._Account__positions
        guard = account._Account__measurementControl()
        guard.observe(0, 50.0, current, completed=0)
        self.assertTrue(guard.resume(0, current))
        guard.entry(0, SYMBOLS[1])
        current[SYMBOLS[1]]['_orderCreationRequest'] = dict(
            strategyID=TYPE, logicSource='ENTRY', orderParams={'side': 'BUY'})
        foreign = {'type': 'ENTRY', 'strategyID': 'foreign', 'id': 987}
        current[SYMBOLS[0]]['_tradeHandlers'].append(foreign)
        current[SYMBOLS[0]]['quantity'] = 1.0  # unrelated manual holding
        account._Account__assets['USDT']['marginBalance'] = 39.99
        account._Account__measurementCompletedAt = 1
        with patch.object(production.time, 'time', return_value=1):
            account._Account__processMeasurementControl()
        self.assertTrue(guard.status()['risk_halted'])
        self.assertEqual(list(current[SYMBOLS[0]]['_tradeHandlers']), [foreign])
        self.assertEqual([h['type'] for h in current[SYMBOLS[1]]['_tradeHandlers']], ['CANCEL'])


@unittest.skipUnless(os.environ.get('ATM_MEASUREMENT_BENCHMARK') == '1',
                     'Opt in with ATM_MEASUREMENT_BENCHMARK=1')
class MeasurementPairedTimingTests(master.OfflineTests):
    fixture = RealAccountMeasurementTests.fixture
    def test_paired_measurement_timing(self):
        revision = '2684c92' if os.environ.get('ATM_DIAGNOSTICS_PERF') in ('OFF', 'ON') else '3ee65f0'
        from live.core.trading.accounts import account as production
        from common.trade_strat import strategy_loader
        root = Path(__file__).resolve().parents[2]
        baseline = {}
        paths = {
            'account': 'src/live/core/trading/accounts/account.py',
            'guard': 'src/live/core/trading/accounts/measurement_control.py',
            'strategy': 'sys/data/common/trading_strategies/two_symbol_measurement/strategy.py'}
        for name, path in paths.items():
            source = subprocess.check_output(
                ['git', '--no-replace-objects', 'show', revision + ':' + path], cwd=root)
            module = types.ModuleType('measurement_baseline_' + name)
            exec(compile(source, '<git-' + revision + '-' + name + '>', 'exec'), module.__dict__)
            baseline[name] = module
        implementations = {
            'before': (baseline['account'].Account, baseline['guard'].MeasurementControl,
                       baseline['strategy'].Strategy()),
            'after': (production.Account, MeasurementControl, getStrategy(TYPE))}
        samples = {name: {label: [] for label in implementations}
                   for name in ('handler', 'account_to_ocr')}
        now = 1800000000
        pairs = 31
        for pair in range(pairs+3):
            for label in (('before', 'after') if pair % 2 == 0 else ('after', 'before')):
                account_class, guard_class, strategy = implementations[label]
                context = createTradingContext(SYMBOLS[0], now, {},
                    {'USDT': {'walletBalance': 50.0, 'marginBalance': 50.0,
                              'availableBalance': 50.0}}, positions())
                tracker = {'slExited': None, 'strategyState': {
                    TYPE: {'_measurement_control': control(now)}}}
                started = time.perf_counter_ns()
                handlers = evaluateStrategy(context, configuration(SYMBOLS[0]), tracker,
                                            _strategy=strategy)
                handler_ns = time.perf_counter_ns()-started
                self.assertEqual(len(handlers), 1)
                account, _ = self.fixture(account_class)
                guard = guard_class()
                account._Account__measurementGuard = guard
                guard.observe(now, 50.0, account._Account__positions, completed=now)
                self.assertTrue(guard.resume(now, account._Account__positions))
                timestamp = production.auxiliaries.getNextIntervalTickTimestamp(
                    intervalID=production.KLINTERVAL, timestamp=now, nTicks=0)
                with patch.object(production.time, 'time', return_value=now), \
                        patch.object(strategy_loader, 'getStrategy', return_value=strategy):
                    started = time.perf_counter_ns()
                    account._Account__handleAnalysisResult(SYMBOLS[0],
                        {'OPENTIME': timestamp, 'KLINE_CLOSEPRICE': 1.0})
                    account._Account__processTradeHandlers()
                    account_ns = time.perf_counter_ns()-started
                self.assertEqual(len(account._Account__ipcA.matching('createOrder')), 1)
                self.assertEqual(guard.slot, 1)
                if pair >= 3:
                    samples['handler'][label].append(handler_ns/1000)
                    samples['account_to_ocr'][label].append(account_ns/1000)
        print(json.dumps({'benchmark': 'offline_measurement_paired', 'baseline': revision,
            'python': platform.python_version(), 'platform': platform.platform(),
            'processor': platform.processor(), 'pairs': pairs, 'warmup_pairs': 3,
            'unit': 'microseconds', 'synthetic_ipc': True,
            'results': {name: {label: {'median': statistics.median(values),
                'min': min(values), 'max': max(values)} for label, values in labels.items()}
                for name, labels in samples.items()}}, sort_keys=True), flush=True)


class MeasurementAnalysisTemplateTests(master.OfflineTests):
    """Read static inputs only; never register/start analysis or edit collection."""

    def test_real_cli_analysis_input_matches_disabled_position_references(self):
        from live.core.cli.launch import readInput, validate
        project = Path(__file__).resolve().parents[2]
        analyses = readInput(project, 'two_symbol_measurement.json')
        self.assertEqual(analyses, validate({'analyses': analyses}))
        self.assertEqual(len(analyses), 2)
        self.assertEqual({row['currencySymbol'] for row in analyses}, set(SYMBOLS))
        self.assertEqual(len({row['currencyAnalysisCode'] for row in analyses}), 2)
        self.assertEqual({row['currencyAnalysisConfigurationCode'] for row in analyses}, {'SMA20'})
        config = readInput(project, 'sma20.json', configuration=True)
        self.assertTrue(config[0]['SMA_Master'])
        self.assertEqual(config[0]['SMA_0_NSamples'], 20)
        trade = json.loads((project / 'scripts/live/two_symbol_measurement.json').read_text(encoding='utf-8'))
        for row in analyses:
            position = trade['positions'][row['currencySymbol']]
            self.assertEqual(position['currencyAnalysisCode'], row['currencyAnalysisCode'])
            self.assertFalse(position['tradeStatus'])
            self.assertFalse(trade['tradeConfigurations'][position['tradeConfigurationCode']]['strategyParams']['enabled'])

    def test_real_cli_rejects_trade_template_and_duplicate_analysis_codes(self):
        from live.core.cli.launch import readInput, validate
        project = Path(__file__).resolve().parents[2]
        trade_path = project / 'scripts/live/two_symbol_measurement.json'
        # The previous trade template is outside the CLI analysis input folder
        # and its object schema is also not an analysis-start schema.
        with self.assertRaises(ValueError):
            readInput(project, trade_path)
        with self.assertRaises(ValueError):
            validate(json.loads(trade_path.read_text(encoding='utf-8')))
        analyses = readInput(project, 'two_symbol_measurement.json')
        duplicate = deepcopy(analyses)
        duplicate[1]['currencyAnalysisCode'] = duplicate[0]['currencyAnalysisCode']
        with self.assertRaises(ValueError):
            validate({'analyses': duplicate})



class LiveMeasurementFailureTests(master.OfflineTests):
    fixture = RealAccountMeasurementTests.fixture

    def failed_order(self, fail_type, *, action='ENTRY', error='failure'):
        account, production = self.fixture()
        current = account._Account__positions
        guard = account._Account__measurementControl()
        guard.observe(1000, 50.0, current, completed=1000)
        self.assertTrue(guard.resume(1000, current))
        symbol = SYMBOLS[1]
        if action == 'CLEAR':
            current[symbol]['quantity'] = 2.0
            current[symbol]['entryPrice'] = 1.0
            guard.owned.add(symbol)
        with patch.object(production.time, 'time', return_value=1000):
            account._Account__orderCreationRequest_generate(
                symbol=symbol, logicSource=action,
                orderType='LIMIT' if action == 'ENTRY' else 'MARKET',
                side='BUY' if action == 'ENTRY' else 'SELL',
                quantity=2.0, price=1.0 if action == 'ENTRY' else None,
                tradeHandlerID=1, strategyID=TYPE)
            ocr = current[symbol]['_orderCreationRequest']
            ocr['status'] = 'SETTLED'
            ocr['results'].append(dict(requestType='CREATE', result=False,
                orderResult=None, failType=fail_type, errorMessage=error))
            count = len(account._Account__ipcA.matching('createOrder'))
            account._Account__trade_checkTrade(symbol,
                quantity_new=current[symbol]['quantity'],
                entryPrice_new=current[symbol]['entryPrice'])
        self.assertEqual(len(account._Account__ipcA.matching('createOrder')), count)
        self.assertIsNone(current[symbol]['_orderCreationRequest'])
        return account, production, guard, current

    def test_confirmed_post_only_rejection_consumes_slot_without_regeneration_or_lock(self):
        account, production, guard, current = self.failed_order('ORDERREJECTED')
        self.assertFalse(guard.uncertain)
        self.assertTrue(guard.armed)
        self.assertEqual(guard.slot, 1)
        guard.observe(1360, 50.0, current, completed=1360)
        control = guard.snapshot(1360, 1360, SYMBOLS[1], current, True)
        self.assertTrue(control['new_entry_allowed'])
        self.assertTrue(control['entry_due'])

    def test_ambiguous_duplicate_and_error_text_never_regenerate_or_unlock(self):
        for failure in ('ORDERSTATEUNKNOWN', 'DUPLICATECLIENTORDERID', 'APIERROR'):
            with self.subTest(failure=failure):
                account, production, guard, current = self.failed_order(
                    failure, error='APIError(code=-5022): text is not structured proof')
                self.assertTrue(guard.uncertain)
                self.assertFalse(guard.armed)
                account._Account__measurementCompletedAt = 1180
                with patch.object(production.time, 'time', return_value=1180):
                    account._Account__processMeasurementControl()
                self.assertFalse(any(p['_tradeHandlers'] for p in current.values()))

    def test_incomplete_clear_never_regenerates_and_blocks_later_clear(self):
        account, production, guard, current = self.failed_order('ORDERREJECTED', action='CLEAR')
        self.assertTrue(guard.uncertain)
        account._Account__measurementCompletedAt = 1180
        with patch.object(production.time, 'time', return_value=1180):
            account._Account__processMeasurementControl()
        self.assertFalse(any(p['_tradeHandlers'] for p in current.values()))
        self.assertEqual(len(account._Account__ipcA.matching('createOrder')), 1)

    def test_external_position_change_locks_actual_guard_without_new_order(self):
        account, production = self.fixture()
        current = account._Account__positions
        guard = account._Account__measurementControl()
        guard.observe(1000, 50.0, current, completed=1000)
        self.assertTrue(guard.resume(1000, current))
        # Reporting endpoints are independent of the guard/order path under test.
        account._Account__updatePeriodicReport_onTrade = Mock()
        account._Account__trade_onAbruptClearing = Mock()
        account._Account__trade_checkTrade(SYMBOLS[0], quantity_new=1.0, entryPrice_new=1.0)
        self.assertTrue(guard.uncertain)
        self.assertFalse(guard.snapshot(1000, 1000, SYMBOLS[0], current, True)['state_known'])
        self.assertEqual(account._Account__ipcA.matching('createOrder'), [])


class VirtualPaperMeasurementTests(master.OfflineTests):
    def fixture(self):
        account, production = RealAccountMeasurementTests.fixture(self)
        account._Account__accountType = 'VIRTUAL'
        account._Account__localID = 'ATM_PAPER_04'
        account._Account__virtualServer = Mock()
        return account, production

    def test_only_fourth_virtual_direct_update_has_freshness_evidence(self):
        for kind, identity, expected in (
                ('VIRTUAL', 'ATM_PAPER_04', 1000),
                ('VIRTUAL', 'ATM_PAPER_03', None),
                ('ACTUAL', 'ATM_PAPER_04', None)):
            with self.subTest(kind=kind, identity=identity):
                account, production = self.fixture()
                account._Account__accountType = kind
                account._Account__localID = identity
                # Isolate update's public input conversion from unrelated DB/UI sinks.
                account._Account__update = Mock()
                with patch.object(production.time, 'time', return_value=1000):
                    account.update([], [])
                self.assertEqual(account._Account__measurementCompletedAt, expected)
                if kind == 'VIRTUAL':
                    self.assertEqual(account._Account__measurementConfigured(), identity == 'ATM_PAPER_04')

    def test_manual_master_enables_paper_entry_and_false_disarms_it(self):
        account, production = self.fixture()
        current = account._Account__positions
        guard = account._Account__measurementControl()
        account._Account__tradeStatus = False
        guard.observe(1800000000, 50.0, current, completed=1800000000)
        with patch.object(production.time, 'time', return_value=1800000000):
            account._Account__announceAccountTradeStatus(True)
            self.assertTrue(guard.armed)
            account._Account__handleAnalysisResult(SYMBOLS[0],
                {'OPENTIME': 1800000000, 'KLINE_CLOSEPRICE': 1.0})
            account._Account__processTradeHandlers()
            account._Account__announceAccountTradeStatus(False)
        account._Account__virtualServer.createOrder.assert_called_once()
        self.assertFalse(guard.armed)
        self.assertEqual(account._Account__ipcA.matching('createOrder'), [])
        self.assertEqual(guard.status()['virtual_observations']['requests'], 1)

    def test_structured_virtual_gtx_rejection_does_not_lock_or_regenerate(self):
        for code, expected_locked in ((-5022, False), ('-5022', True), (-1007, True)):
            with self.subTest(code=code):
                account, production = self.fixture()
                current = account._Account__positions
                guard = account._Account__measurementControl()
                guard.observe(1000, 50.0, current, completed=1000)
                guard.resume(1000, current)
                with patch.object(production.time, 'time', return_value=1000):
                    account._Account__orderCreationRequest_generate(
                        symbol=SYMBOLS[1], logicSource='ENTRY', orderType='LIMIT',
                        side='BUY', quantity=2.0, price=1.0, tradeHandlerID=1, strategyID=TYPE)
                    account._Account__onPositionControlResponse(dict(
                        positionSymbol=SYMBOLS[1], responseOn='CREATEORDER',
                        result=False, orderResult=None, failType='APIERROR',
                        errorCode=code, errorMessage='untrusted error text'), requestID=None)
                    account._Account__trade_checkTrade(SYMBOLS[1], quantity_new=0, entryPrice_new=None)
                self.assertEqual(guard.uncertain, expected_locked)
                account._Account__virtualServer.createOrder.assert_called_once()
                self.assertEqual(guard.status()['virtual_observations']['post_only_rejected'],
                                 int(not expected_locked))

    def test_virtual_checkpoint_counts_fees_round_trips_and_latency_without_identity(self):
        account, production = self.fixture()
        guard = account._Account__measurementControl()
        guard.request(1, SYMBOLS[0], 'ENTRY')
        guard.response(1.025, SYMBOLS[0], True)
        guard.fill(SYMBOLS[0], 'ENTRY', 2, 0.002, 2, 0)
        guard.fill(SYMBOLS[0], 'CLEAR', 2, 0.003, 0, 0.1)
        status = account.getTwoSymbolMeasurementStatus()
        observed = status['virtual_observations']
        self.assertEqual(observed['round_trips'], 1)
        self.assertAlmostEqual(observed['fees'], 0.005)
        self.assertAlmostEqual(observed['response_latency_max_ms'], 25)
        self.assertNotIn('ATM_PAPER_04', json.dumps(status))
        self.assertNotIn(guard.session, json.dumps(status))


class VirtualPaperRetryTests(master.OfflineTests):
    fixture = VirtualPaperMeasurementTests.fixture

    def prepared(self, action='CLEAR'):
        account, production = self.fixture()
        current = account._Account__positions
        guard = account._Account__measurementControl()
        guard.observe(1000, 50.0, current, completed=1000)
        self.assertTrue(guard.resume(1000, current))
        symbol = SYMBOLS[0]
        if action == 'CLEAR':
            guard.entry(0, symbol)
            current[symbol]['quantity'] = 2.0
            current[symbol]['entryPrice'] = 1.0
        with patch.object(production.time, 'time', return_value=1000):
            account._Account__orderCreationRequest_generate(symbol, action,
                'MARKET', 'SELL' if action == 'CLEAR' else 'BUY', 2.0, None,
                tradeHandlerID=1, strategyID=TYPE)
        return account, production, guard, current, symbol

    def random_response(self, account, production, current, symbol, now, response='CREATEORDER'):
        with patch.object(production.time, 'time', return_value=now):
            account._Account__onPositionControlResponse(dict(
                positionSymbol=symbol, responseOn=response, result=False,
                orderResult=None, failType='VIRTUALRANDOM', errorMessage='Virtual Random Failure Return'), None)
            account._Account__trade_checkTrade(symbol,
                current[symbol]['quantity'], current[symbol]['entryPrice'])

    def test_virtual_random_entry_consumes_slot_without_retry_or_lock(self):
        account, production, guard, current, symbol = self.prepared('ENTRY')
        self.random_response(account, production, current, symbol, 1000)
        self.assertFalse(guard.uncertain)
        self.assertEqual(guard.slot, 1)
        self.assertIsNone(current[symbol]['_orderCreationRequest'])
        account._Account__virtualServer.createOrder.assert_called_once()

    def test_virtual_random_clear_retries_only_after_fresh_snapshot_and_locks_at_limit(self):
        account, production, guard, current, symbol = self.prepared()
        limit = production._TRADE_MAXIMUMOCRGENERATIONATTEMPTS
        for attempt in range(limit):
            now = 1000 + attempt
            self.random_response(account, production, current, symbol, now)
            self.assertIsNone(current[symbol]['_orderCreationRequest'])
            account._Account__measurementCompletedAt = now
            with patch.object(production.time, 'time', return_value=now):
                account._Account__processMeasurementControl()
            self.assertFalse(current[symbol]['_tradeHandlers'])
            if attempt == limit-1:
                self.assertTrue(guard.uncertain)
                break
            self.assertFalse(guard.uncertain)
            account._Account__measurementCompletedAt = now+1
            with patch.object(production.time, 'time', return_value=now+1):
                account._Account__processMeasurementControl()
                account._Account__processTradeHandlers()
            params = account._Account__virtualServer.createOrder.call_args.kwargs['orderParams']
            self.assertEqual((params['quantity'], params['reduceOnly']), (2.0, True))
        self.assertEqual(account._Account__virtualServer.createOrder.call_count, limit)

    def test_virtual_random_cancel_waits_for_fresh_snapshot_and_bounds_dispatch(self):
        account, production, guard, current, symbol = self.prepared('ENTRY')
        ocr = current[symbol]['_orderCreationRequest']
        ocr['status'] = 'RESTING'
        limit = production._TRADE_MAXIMUMOCRGENERATIONATTEMPTS
        for attempt in range(limit):
            now = 1000+attempt
            guard.observe(now, 50.0, current, completed=now)
            with patch.object(production.time, 'time', return_value=now):
                self.assertTrue(account._Account__orderCreationRequest_cancel(symbol))
            self.random_response(account, production, current, symbol, now, 'CANCELORDER')
            with patch.object(production.time, 'time', return_value=now):
                self.assertFalse(account._Account__orderCreationRequest_cancel(symbol))
            self.assertIs(current[symbol]['_orderCreationRequest'], ocr)
        guard.observe(1000+limit, 50.0, current, completed=1000+limit)
        with patch.object(production.time, 'time', return_value=1000+limit):
            self.assertFalse(account._Account__orderCreationRequest_cancel(symbol))
        self.assertTrue(guard.uncertain)
        self.assertEqual(account._Account__virtualServer.cancelOrder.call_count, limit)


class VirtualOnlyConfigurationTests(master.OfflineTests):
    def test_virtual_only_config_never_arms_an_actual_or_different_virtual_account(self):
        for kind, identity, expected in (('VIRTUAL', 'ATM_PAPER_04', True),
                ('ACTUAL', 'ATM_PAPER_04', False), ('ACTUAL', 'OTHER', False),
                ('VIRTUAL', 'ATM_PAPER_03', False)):
            with self.subTest(kind=kind, identity=identity):
                account, production = RealAccountMeasurementTests.fixture(self)
                account._Account__accountType = kind
                account._Account__localID = identity
                for config in account._Account__tradeConfigurations_loaded.values():
                    config['strategyParams']['virtualOnly'] = True
                self.assertEqual(account._Account__measurementConfigured(), expected)
                if not expected:
                    guard = account._Account__measurementControl()
                    guard.observe(1800000000, 50.0, account._Account__positions, completed=1800000000)
                    guard.resume(1800000000, account._Account__positions)
                    with patch.object(production.time, 'time', return_value=1800000000):
                        account._Account__handleAnalysisResult(SYMBOLS[0],
                            {'OPENTIME': 1800000000, 'KLINE_CLOSEPRICE': 1.0})
                        account._Account__processTradeHandlers()
                    self.assertEqual(account._Account__ipcA.matching('createOrder'), [])


class VirtualTerminalPartialClearTests(master.OfflineTests):
    fixture = VirtualPaperRetryTests.fixture
    prepared = VirtualPaperRetryTests.prepared

    def test_matched_terminal_partial_clear_retries_only_latest_remaining_quantity(self):
        account, production, guard, current, symbol = self.prepared()
        # XRP perpetual fee lookup needs the exchange contract metadata in the fixture.
        current[symbol]['contractType'] = 'PERPETUAL'
        account._Account__updatePeriodicReport_onTrade = Mock()
        ocr = current[symbol]['_orderCreationRequest']
        result = dict(clientOrderId=ocr['clientOrderID'], status='CANCELED',
            type='MARKET', side='SELL', averagePrice=1.0,
            originalQuantity=2.0, executedQuantity=1.0)
        ocr['status'] = 'SETTLED'
        ocr['results'].append(dict(requestType='CREATE', result=True, failType=None,
            orderResult=result, resultReceivalTime=1000, errorMessage=None))
        with patch.object(production.time, 'time', return_value=1000):
            account._Account__trade_checkTrade(symbol, quantity_new=1.0, entryPrice_new=1.0)
        self.assertFalse(guard.uncertain)
        self.assertEqual(guard.paper_retries[symbol]['remaining'], 1.0)
        self.assertIsNone(current[symbol]['_orderCreationRequest'])
        account._Account__measurementCompletedAt = 1001
        with patch.object(production.time, 'time', return_value=1001):
            account._Account__processMeasurementControl()
            account._Account__processTradeHandlers()
        params = account._Account__virtualServer.createOrder.call_args.kwargs['orderParams']
        self.assertEqual((params['quantity'], params['reduceOnly'], params['side']), (1.0, True, 'SELL'))
