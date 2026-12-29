"""Offline supervisor regressions: simulated time, no IPC, credentials or network."""

from decimal import Decimal
import copy
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / 'scripts/live/two_symbol_monitor'


def source_module(name):
    """Load production source without importing runtime clients or writing files."""
    module = types.ModuleType('offline_two_symbol_' + name)
    module.__file__ = str(DIRECTORY / (name + '.py'))
    exec(compile(Path(module.__file__).read_text(encoding='utf-8'), module.__file__, 'exec'), module.__dict__)
    return module


WATCH = source_module('watch')


def package_modules():
    package = types.ModuleType('offline_two_symbol_package')
    package.__path__ = [str(DIRECTORY)]
    modules = {'offline_two_symbol_package': package}
    with mock.patch.dict(sys.modules, modules):
        for name in ('evidence', 'transport', 'control', '__main__'):
            module = types.ModuleType(package.__name__ + '.' + name)
            module.__package__ = package.__name__
            module.__file__ = str(DIRECTORY / (name + '.py'))
            sys.modules[module.__name__] = module
            setattr(package, name, module)
            exec(compile(Path(module.__file__).read_text(encoding='utf-8'), module.__file__, 'exec'), module.__dict__)
            modules[name] = module
            modules[module.__name__] = module
    return modules


MODULES = package_modules()


class Clock:
    def __init__(self):
        self.value = 1_000_000.0
        self.sleeps = []
        self.on_sleep = None

    def __call__(self):
        return self.value

    def sleep(self, seconds):
        if not 0 < seconds <= 10:
            raise AssertionError('Supervisor must use positive bounded sleeps')
        self.sleeps.append(seconds)
        self.value += seconds
        if self.on_sleep:
            self.on_sleep(self)


class Exchange:
    def __init__(self, clock):
        self.clock = clock
        self.equity = lambda: Decimal('100')
        self.positions = lambda: {}
        self.orders = lambda: []
        self.reads = []
        self.fail = None

    def read(self, orders=False):
        self.reads.append((self.clock(), orders))
        if self.fail:
            raise self.fail
        return {'equity': self.equity(), 'positions': dict(self.positions()),
                'orders': list(self.orders()) if orders else None}


class Control:
    def __init__(self, clock, exchange):
        self.clock, self.exchange = clock, exchange
        self.master = False
        self.managed = False
        self.configurations = []
        self.holds = []
        self.offs = []
        self.checks = []
        self.finishes = 0
        self.on_configure = None
        self.on_hold = None
        self.on_check = None
        self.on_off = None
        self.wait_hook = None

    def configure(self, index, minutes):
        if self.master or self.exchange.positions() or self.exchange.orders():
            raise AssertionError('Every configure requires master OFF, flat positions and no orders')
        self.configurations.append((index, minutes, self.clock()))
        self.master = self.managed = True
        if self.on_configure:
            self.on_configure(self)

    def hold(self):
        self.holds.append(self.clock())
        if self.on_hold:
            self.on_hold(self)

    def check(self):
        self.checks.append(self.clock())
        if self.on_check:
            return self.on_check(self)
        return {'master': self.master, 'managed': self.managed, 'observedUtc': self.clock()}

    def off(self, emergency=False):
        self.offs.append((emergency, self.clock()))
        if self.on_off:
            self.on_off(self)
        self.master = False

    def finish(self):
        self.finishes += 1
        self.master = False
        self.exchange.positions = lambda: {}
        self.exchange.orders = lambda: []


class WatchTests(unittest.TestCase):
    def fixture(self):
        clock = Clock()
        exchange = Exchange(clock)
        control = Control(clock, exchange)
        events = []
        watch = WATCH.Watch(control, exchange, clock=clock, sleep=clock.sleep, output=events.append)
        return clock, exchange, control, events, watch

    def test_twelve_days_six_sets_require_off_and_keep_ten_second_polling(self):
        clock, exchange, control, events, watch = self.fixture()
        started = clock()
        result = watch.run()
        self.assertEqual(result, {'state': 'stopped', 'reason': 'deadline', 'verifiedFlat': True, 'set': 'TS06'})
        self.assertEqual([(index, minutes) for index, minutes, _ in control.configurations],
                         [(index, 0) for index in range(6)])
        self.assertEqual([at - started for _, _, at in control.configurations],
                         [index * 48 * 3600 for index in range(6)])
        self.assertEqual(clock() - started, 12 * 24 * 3600)
        self.assertEqual([emergency for emergency, _ in control.offs], [False] * 5)
        self.assertEqual(control.finishes, 1)
        self.assertEqual(events.count('MASTER_ON'), 1)
        self.assertIn('STOP_VERIFIED_FLAT', events)
        self.assertTrue(all(event in WATCH.EVENTS for event in events))
        ordinary = [at for at, orders in exchange.reads if not orders]
        self.assertLessEqual(max(b - a for a, b in zip(ordinary, ordinary[1:])), 10)
        self.assertLessEqual(sum(orders for _, orders in exchange.reads), 12)
        self.assertGreater(len(clock.sleeps), 0)
        self.assertTrue(all(0 < seconds <= 10 for seconds in clock.sleeps))
        self.assertLessEqual(max(b - a for a, b in zip(control.checks, control.checks[1:])), 60)

    def test_hourly_absolute_threshold_and_integer_floor(self):
        clock, exchange, control, events, watch = self.fixture()
        watch._hour_at = clock()
        watch._hour_equity = Decimal('100')
        watch._equity = Decimal('99.90')
        watch._hour(clock())
        self.assertEqual(watch._minutes, 0)
        clock.value = watch._hour_at
        watch._equity = Decimal('99.799')
        watch._hour(clock())
        self.assertEqual(watch._minutes, 1)
        for expected in (2, 4):
            clock.value = watch._hour_at
            watch._equity -= Decimal('0.101')
            watch._hour(clock())
            self.assertEqual(watch._minutes, expected)
        for expected in (3, 2, 1, 0):
            clock.value = watch._hour_at
            watch._hour(clock())
            self.assertEqual(watch._minutes, expected)

    def test_exact_equity_floor_is_allowed_and_below_floor_finishes(self):
        clock, exchange, control, events, watch = self.fixture()
        started = clock()
        exchange.equity = lambda: Decimal('40') if clock() - started < 20 else Decimal('39.999')
        result = watch.run()
        self.assertEqual(result['reason'], 'equity_floor')
        self.assertEqual(len(control.configurations), 1)
        self.assertEqual(control.finishes, 1)
        self.assertEqual(clock() - started, 20)
        self.assertIn('STOP_EQUITY_FLOOR', events)

    def test_cooldown_hold_waits_for_flat_without_disabling_ordinary_exits(self):
        clock, exchange, control, events, watch = self.fixture()
        started = clock()
        exchange.equity = lambda: (Decimal('39') if clock() - started >= 3650 else
                                  Decimal('99.89') if clock() - started >= 3600 else Decimal('100'))
        exchange.positions = lambda: ({'XRPUSDT': Decimal('1')} if 3590 <= clock() - started < 3630 else {})
        result = watch.run()
        self.assertEqual(result['reason'], 'equity_floor')
        self.assertEqual([(i, m) for i, m, _ in control.configurations], [(0, 0), (0, 1)])
        self.assertEqual(control.holds, [started + 3600])
        self.assertEqual(control.configurations[1][2], started + 3630)
        self.assertEqual(control.offs, [(False, started + 3630)])

    def test_open_order_wait_uses_sparse_checks_and_never_configures_over_orders(self):
        clock, exchange, control, events, watch = self.fixture()
        started = clock()
        exchange.equity = lambda: (Decimal('39') if clock() - started >= 3740 else
                                  Decimal('99.89') if clock() - started >= 3600 else Decimal('100'))
        exchange.orders = lambda: ([{'symbol': 'XRPUSDT', 'owned': True}]
                                  if 3590 <= clock() - started < 3700 else [])
        watch.run()
        self.assertEqual(control.configurations[1][2], started + 3720)
        order_checks = [at - started for at, orders in exchange.reads if orders and 3600 <= at - started < 3740]
        self.assertEqual(order_checks, [3600, 3660, 3720])

    def test_configuration_failure_and_keyboard_interrupt_attempt_one_emergency_off(self):
        for exception in (RuntimeError('PRIVATE_VALUE'), KeyboardInterrupt()):
            with self.subTest(exception=type(exception).__name__):
                clock, exchange, control, events, watch = self.fixture()
                control.on_configure = lambda unused, exc=exception: (_ for _ in ()).throw(exc)
                with self.assertRaises(WATCH.WatchError) as caught:
                    watch.run()
                self.assertEqual(control.offs, [(True, clock())])
                self.assertNotIn('PRIVATE_VALUE', str(caught.exception))
                self.assertIn('UNRESOLVED_RISK_POSITIONS_AND_ORDERS_REQUIRE_REVIEW', events)
                self.assertTrue(all(event in WATCH.EVENTS for event in events))

    def test_failed_emergency_off_is_loud_without_exception_text(self):
        clock, exchange, control, events, watch = self.fixture()
        control.on_configure = lambda unused: (_ for _ in ()).throw(RuntimeError('PRIVATE_VALUE'))
        control.on_off = lambda unused: (_ for _ in ()).throw(RuntimeError('PRIVATE_VALUE'))
        with self.assertRaises(WATCH.WatchError):
            watch.run()
        self.assertEqual(len(control.offs), 1)
        self.assertIn('UNRESOLVED_RISK_MASTER_OFF_UNCONFIRMED', events)
        self.assertTrue(all('PRIVATE_VALUE' not in event for event in events))

    def test_external_positions_or_orders_are_never_cleared(self):
        for positions, orders in (({'BTCUSDT': Decimal('1')}, []),
                                  ({}, [{'symbol': 'XRPUSDT', 'owned': False}]),
                                  ({}, [{'symbol': 'BTCUSDT', 'owned': True}])):
            with self.subTest(positions=positions, orders=orders):
                clock, exchange, control, events, watch = self.fixture()
                exchange.positions = lambda value=positions: value
                exchange.orders = lambda value=orders: value
                with self.assertRaises(WATCH.WatchError):
                    watch.run()
                self.assertEqual(control.finishes, 0)
                self.assertEqual(control.configurations, [])
                self.assertEqual(len(control.offs), 1)

    def test_binding_failure_stops_and_attempts_off(self):
        clock, exchange, control, events, watch = self.fixture()
        control.on_check = lambda obj: {'master': obj.master, 'managed': not obj.master, 'observedUtc': clock()}
        with self.assertRaises(WATCH.WatchError):
            watch.run()
        self.assertEqual(len(control.offs), 1)
        self.assertEqual(control.finishes, 0)

    def test_missed_hour_or_clock_regression_is_rejected(self):
        clock, exchange, control, events, watch = self.fixture()
        watch._hour_at = clock() - 3600
        watch._hour_equity = watch._equity = Decimal('100')
        with self.assertRaises(WATCH.WatchError):
            watch._hour(clock())
        watch._now()
        clock.value -= 1
        with self.assertRaises(WATCH.WatchError):
            watch._now()

    def test_no_automatic_restart(self):
        clock, exchange, control, events, watch = self.fixture()
        exchange.equity = lambda: Decimal('39')
        watch.run()
        with self.assertRaises(WATCH.WatchError):
            watch.run()
        self.assertEqual(control.finishes, 1)

    def test_invalid_exchange_or_stale_control_data_stops_without_clearing(self):
        for invalid in ('nan_equity', 'zero_quantity', 'stale_control'):
            with self.subTest(invalid=invalid):
                clock, exchange, control, events, watch = self.fixture()
                if invalid == 'nan_equity':
                    exchange.equity = lambda: Decimal('NaN')
                elif invalid == 'zero_quantity':
                    exchange.positions = lambda: {'XRPUSDT': Decimal('0')}
                else:
                    control.on_check = lambda obj: {'master': obj.master, 'managed': obj.managed,
                                                    'observedUtc': clock() - 91}
                with self.assertRaises(WATCH.WatchError):
                    watch.run()
                self.assertEqual(control.finishes, 0)
                self.assertEqual(len(control.offs), 1)

    def test_wait_guard_observes_equity_and_finishes_during_configuration(self):
        clock, exchange, control, events, watch = self.fixture()
        started = clock()
        exchange.equity = lambda: Decimal('39') if clock() - started >= 20 else Decimal('100')

        def configure_wait(obj):
            for unused in range(30):
                clock.sleep(1)
                obj.wait_hook()

        control.on_configure = configure_wait
        result = watch.run()
        self.assertEqual(result['reason'], 'equity_floor')
        self.assertEqual(clock() - started, 20)
        self.assertEqual(control.finishes, 1)
        self.assertNotIn('MASTER_ON', events)
        self.assertIsNone(control.wait_hook)


class IntegrityTests(unittest.TestCase):
    def control(self):
        module = MODULES['control']
        control = module.Control.__new__(module.Control)
        control.sets = [{symbol: module._expected(index, symbol) for symbol in module.SYMBOLS}
                        for index in range(6)]
        control.root = ROOT
        return module, control

    def test_configuration_clone_preserves_source_and_changes_only_entry_spacing(self):
        module, control = self.control()
        before = copy.deepcopy(control.sets)
        name, value = control._clone(4, 'XRPUSDT', 7)
        self.assertEqual(name, 'TS05_XRPUSDT_M7')
        self.assertEqual(control.sets, before)
        value['strategyParams']['minEntryIntervalMinutes'] = 0
        self.assertEqual(value, before[4]['XRPUSDT'])
        with self.assertRaises(module.ControlError):
            control._clone(0, 'XRPUSDT', True)

    def test_changed_persisted_configuration_is_rejected(self):
        module, control = self.control()
        name, expected = control._clone(0, 'XRPUSDT', 0)
        changed = copy.deepcopy(expected)
        changed['strategyParams']['threshold'] = .002
        with mock.patch.object(module, '_read', return_value=changed):
            with self.assertRaises(module.ControlError):
                control._saved(name, expected)

    def test_unrelated_stored_binding_is_rejected_without_any_client(self):
        module, control = self.control()
        state = {'settings': {'BTCUSDT': {'symbol': 'BTCUSDT', 'tradeStatus': 0,
                                          'currencyAnalysisCode': 'OTHER',
                                          'tradeConfigurationCode': None}},
                 'account': {'positions': {}}}
        with self.assertRaises(module.ControlError):
            control._scope(state)

    def test_mismatched_analysis_binding_fails_ready_guard(self):
        module, control = self.control()
        state = {'settings': {}, 'analyses': {}, 'account': {'positions': {}}}
        for symbol in module.SYMBOLS:
            name, expected = control._clone(0, symbol, 0)
            state['analyses'][symbol] = 'CA_' + symbol
            state['settings'][symbol] = {
                'symbol': symbol, 'tradeConfigurationCode': name,
                'currencyAnalysisCode': state['analyses'][symbol],
                'assumedRatio': .5, 'maxAllocatedBalance': 10,
                'leverage': 1, 'isolated': int(expected['isolated']),
                'tradeStatus': 1, 'reduceOnly': 0,
            }
            state['account']['positions'][symbol] = {
                'tradeStatus': True, 'code': state['analyses'][symbol],
                'strategyType': 'two_symbol_momentum',
                **{key: True for key in ('tradable', 'currencyAnalysisReady',
                                         'tradeConfigurationReady', 'openOrderReady',
                                         'marginModeMatches', 'leverageMatches')},
            }
        self.assertTrue(control._bindings(state, 0, 0, enabled=True))
        state['account']['positions']['XRPUSDT']['code'] = 'UNEXPECTED_ANALYSIS'
        self.assertFalse(control._bindings(state, 0, 0, enabled=True))


class IntegrationTests(unittest.TestCase):
    def test_real_watch_control_cooldown_and_managed_clear_reject_foreign_binding(self):
        module = MODULES['control']
        for foreign in (False, True):
            with self.subTest(foreign_binding=foreign):
                clock = Clock()
                started = clock()
                exchange = Exchange(clock)
                positions, persisted, calls, guards, snapshots, events = {}, {}, [], [], [], []
                state = {'master': False, 'enables': 0, 'floor_at': None,
                         'settings': {symbol: {'symbol': symbol, 'tradeStatus': 0, 'reduceOnly': 0,
                                               'currencyAnalysisCode': None, 'tradeConfigurationCode': None,
                                               'assumedRatio': 0, 'maxAllocatedBalance': 10}
                                      for symbol in module.SYMBOLS}}
                exchange.positions = lambda: positions
                exchange.equity = lambda: (Decimal('39') if state['floor_at'] is not None
                                           and clock() >= state['floor_at'] else
                                           Decimal('99.89') if clock() - started >= 3600 else Decimal('100'))

                class Client:
                    pid, created, failed, closed = 123, started, False, False

                    def verify_account(self, uid):
                        if uid != 7:
                            raise AssertionError('Synthetic account identity changed')

                    def pump(self):
                        pass

                    def call(self, function, **params):
                        calls.append((function, copy.deepcopy(params), state['master'], clock()))
                        symbol = params.get('positionSymbol')
                        if function == 'addTradeConfiguration':
                            persisted[params['tradeConfigurationCode']] = copy.deepcopy(params['tradeConfiguration'])
                        elif function == 'updatePositionTradeStatus':
                            state['settings'][symbol]['tradeStatus'] = int(params['newTradeStatus'])
                        elif function == 'updatePositionReduceOnly':
                            state['settings'][symbol]['reduceOnly'] = int(params['newReduceOnly'])
                        elif function == 'updatePositionTraderParams':
                            state['settings'][symbol].update(
                                currencyAnalysisCode=params['newCurrencyAnalysisCode'],
                                tradeConfigurationCode=params['newTradeConfigurationCode'],
                                assumedRatio=params['newAssumedRatio'],
                                maxAllocatedBalance=params['newMaxAllocatedBalance'])
                        elif function == 'setAccountTradeStatus':
                            state['master'] = params['newStatus']
                            if state['master']:
                                if positions or exchange.orders():
                                    raise AssertionError('Master enabled before flat/order-free confirmation')
                                state['enables'] += 1
                                if state['enables'] == 2:
                                    positions.update(XRPUSDT=Decimal('2'), RKLBUSDT=Decimal('-3'))
                                    state['floor_at'] = clock() + 20
                        elif function == 'forceClearPosition':
                            if state['master'] or symbol not in module.SYMBOLS:
                                raise AssertionError('Clear requested before OFF or outside managed symbols')
                            positions.pop(symbol, None)
                        else:
                            raise AssertionError('Unexpected synthetic operation')
                        return {'result': True}

                def snapshot(unused_root):
                    snapshots.append(clock())
                    settings = copy.deepcopy(state['settings'])
                    if foreign and state['floor_at'] is not None and clock() >= state['floor_at']:
                        settings['BTCUSDT'] = {'symbol': 'BTCUSDT', 'tradeStatus': 0,
                                               'currencyAnalysisCode': 'EXTERNAL',
                                               'tradeConfigurationCode': None}
                    diagnostics = {}
                    for symbol in module.SYMBOLS:
                        row = settings[symbol]
                        diagnostics[symbol] = {
                            'tradeStatus': bool(row['tradeStatus']), 'code': row['currencyAnalysisCode'],
                            'strategyType': 'two_symbol_momentum',
                            **{key: True for key in ('tradable', 'currencyAnalysisReady', 'tradeConfigurationReady',
                                                     'openOrderReady', 'marginModeMatches', 'leverageMatches')},
                            **{key: False for key in ('orderPending', 'orderUncertain', 'clearPending')},
                        }
                    return {'run': 'synthetic_run', 'observedUtc': clock(), 'settings': settings,
                            'analyses': {symbol: 'CA_' + symbol for symbol in module.SYMBOLS},
                            'account': {'virtual': False, 'tradeStatus': state['master'], 'positions': diagnostics}}

                sets = [{symbol: module._expected(index, symbol) for symbol in module.SYMBOLS}
                        for index in range(6)]
                timer = types.SimpleNamespace(time=clock, monotonic=clock, sleep=clock.sleep)
                with mock.patch.object(module, 'plan', return_value=sets), \
                        mock.patch.object(module, 'time', timer), \
                        mock.patch.object(module.evidence, 'snapshot', side_effect=snapshot), \
                        mock.patch.object(module, '_read', side_effect=lambda path: copy.deepcopy(persisted[path.stem])), \
                        mock.patch.object(module.Path, 'exists', autospec=True,
                                          side_effect=lambda path: path.stem in persisted), \
                        mock.patch.object(module.Path, 'resolve', autospec=True, side_effect=lambda path: path):
                    control = module.Control(ROOT, Client(), exchange, 'synthetic-not-a-credential', 7)
                    control.wait_hook = lambda: guards.append(clock())
                    watch = WATCH.Watch(control, exchange, clock=clock, sleep=clock.sleep, output=events.append)
                    if foreign:
                        with self.assertRaises(WATCH.WatchError):
                            watch.run()
                    else:
                        result = watch.run()
                        self.assertEqual((result['reason'], result['verifiedFlat']), ('equity_floor', True))
                        self.assertEqual(positions, {})
                        self.assertFalse(control.blocked)
                clears = [(params['positionSymbol'], was_on, at)
                          for function, params, was_on, at in calls if function == 'forceClearPosition']
                self.assertEqual(state['enables'], 2)
                self.assertEqual({row['tradeConfigurationCode'] for row in state['settings'].values()},
                                 {'TS01_XRPUSDT_M1', 'TS01_RKLBUSDT_M1'})
                self.assertFalse(state['master'])
                if foreign:
                    self.assertEqual(clears, [])
                    self.assertIn('UNRESOLVED_RISK_POSITIONS_AND_ORDERS_REQUIRE_REVIEW', events)
                else:
                    self.assertEqual({symbol for symbol, _, _ in clears}, set(module.SYMBOLS))
                    self.assertTrue(all(was_on is False for _, was_on, _ in clears))
                    off_times = [at for function, params, _, at in calls
                                 if function == 'setAccountTradeStatus' and params['newStatus'] is False]
                    self.assertTrue(all(any(off <= at for off in off_times) for _, _, at in clears))
                    self.assertIn('STOP_VERIFIED_FLAT', events)
                # Actual Control order-throttling waits invoke Watch's guard;
                # snapshots carry the simulated current time, including waits.
                self.assertTrue(any(at == started + 10 for at in guards))
                self.assertTrue(any(at == started + 20 for at in guards))
                self.assertGreater(len(set(snapshots)), 30)
                self.assertGreater(len([at for at, orders in exchange.reads if not orders]), 360)


@unittest.skipUnless(os.environ.get('ATM_TWO_SYMBOL_READONLY_ROOT'),
                     'Set ATM_TWO_SYMBOL_READONLY_ROOT for opt-in read-only local server readiness')
class ReadOnlyReadinessTests(unittest.TestCase):
    def test_server_readiness_without_ipc_or_activation_file_contents(self):
        root = Path(os.environ['ATM_TWO_SYMBOL_READONLY_ROOT']).resolve()
        launcher = MODULES['__main__']
        # _local performs only protected UID, plan, diagnostics and read-only DB
        # verification. It never opens AAF contents or connects to Live IPC.
        imports = {name: module for name, module in MODULES.items()
                   if name.startswith('offline_two_symbol_package')}
        with mock.patch.dict(sys.modules, imports):
            with mock.patch.object(MODULES['transport'].Client, '__init__',
                                   side_effect=AssertionError('Readiness must not construct an IPC client')):
                uid, evidence = launcher._local(root)
        self.assertIs(type(uid), int)
        self.assertGreater(uid, 0)
        self.assertEqual(set(evidence['analyses']), {'XRPUSDT', 'RKLBUSDT'})
        path = root / 'sys/data/common/aaf/MyAccount.aaf'
        self.assertTrue(path.is_file())
        self.assertFalse(path.is_symlink())


if __name__ == '__main__':
    unittest.main()
