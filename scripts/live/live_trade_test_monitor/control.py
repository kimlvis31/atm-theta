"""Explicitly launched live trade test monitor guard control; import performs no I/O."""
import copy
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import time

from . import evidence
from .transport import Client


SYMBOLS = ('XRPUSDT', 'RKLBUSDT')
ACCOUNT = 'MyAccount'
_CLONE = re.compile(r'TS(0[1-6])_(XRPUSDT|RKLBUSDT)_M(0|[1-9][0-9]*)')


class ControlError(RuntimeError):
    """Fixed, credential-free failure suitable for the standalone monitor."""


def _require(condition, message):
    if not condition:
        raise ControlError(message)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, 'Duplicate JSON field in configuration')
        result[key] = value
    return result


def _read(path):
    try:
        _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 32768,
                 'Required configuration file is unavailable or unsafe')
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique,
                           parse_constant=lambda _: (_ for _ in ()).throw(ControlError('Nonfinite JSON value')))
        _require(type(value) is dict, 'Configuration must be a JSON object')
        return value
    except ControlError:
        raise
    except Exception:
        raise ControlError('Unable to read a required configuration') from None


def _expected(index, symbol):
    orders = (('MARKET', 'ADAPTIVE'), ('ADAPTIVE', 'LIMIT'), ('LIMIT', 'MARKET'))
    order = orders[index % 3][SYMBOLS.index(symbol)]
    return {'strategyType': 'live_trade_test_momentum',
            'strategyParams': {'symbol': symbol, 'threshold': .001, 'minEntryIntervalMinutes': 0},
            'isolated': index < 3, 'direction': 'BOTH', 'leverage': 1,
            'orderType': order, 'orderOffset': {'MARKET': 0, 'ADAPTIVE': .0001, 'LIMIT': .0002}[order],
            'fullStopLossImmediate': .03, 'fullStopLossClose': .02, 'postStopLossReentry': False}


def _same(actual, expected):
    """JSON equality also checks Boolean/integer distinctions recursively."""
    if type(actual) is not type(expected):
        return type(actual) in (int, float) and type(expected) in (int, float) and actual == expected
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(_same(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_same(a, b) for a, b in zip(actual, expected))
    return actual == expected


def plan(root):
    """Validate the exact private six-set source plan, without connecting anywhere."""
    directory = Path(root) / 'scripts/live/live_trade_test_momentum'
    expected_schedule = [
        {'set': f'TS{index+1:02d}', 'relativeDay': index * 2, 'durationHours': 48,
         'configurations': [f'TS{index+1:02d}_{symbol}.tc' for symbol in SYMBOLS], 'isolated': index < 3}
        for index in range(6)]
    expected_plan = {'startDate': None, 'automaticExecution': False, 'connected': False,
                     'schedule': expected_schedule,
                     'accountSettings': {'maxAllocatedBalance': {'value': 10, 'currency': 'USDT'},
                                         'deferSwitchIf': ['position exists', 'open order exists']}}
    _require(_same(_read(directory / 'plan.json'), expected_plan), 'The private six-set plan differs from the approved plan')
    names = {name for row in expected_schedule for name in row['configurations']}
    _require({path.name for path in directory.glob('*.tc')} == names,
             'Exactly the twelve approved private source configurations are required')
    result = []
    for index in range(6):
        configurations = {}
        for symbol in SYMBOLS:
            value = _read(directory / f'TS{index+1:02d}_{symbol}.tc')
            _require(_same(value, _expected(index, symbol)), 'A private source configuration differs from its approved set')
            configurations[symbol] = value
        result.append(configurations)
    return result


class Control:
    def __init__(self, root, client, exchange, password, uid):
        self.root = Path(root).resolve()
        self.client, self.exchange = client, exchange
        self.password, self.uid = password, uid
        self.sets = plan(self.root)
        self.blocked = False
        self.run = None
        self.master_attempted = 0
        self.off_attempted = 0
        self.off_uncertain = False
        self.wait_hook = None
        self._finishing = False
        self.core_identity = (client.pid, client.created)
        self._last_orders = float('-inf')
        self._held = set()

    def _guard(self):
        if not self._finishing and self.wait_hook is not None:
            self.wait_hook()

    def _ready(self):
        _require(not self.blocked, 'Control stopped after an uncertain result; only a separate verified OFF is allowed')
        self.client.verify_account(self.uid)

    def _snapshot(self):
        state = evidence.snapshot(self.root)
        observed = state.get('observedUtc')
        _require(type(observed) in (int, float) and math.isfinite(observed) and
                 time.time() - 90 <= observed <= time.time(), 'Fresh live evidence is required')
        _require(type(state.get('run')) is str and bool(state['run']), 'Diagnostic runtime identity is missing')
        if self.run is None:
            self.run = state['run']
        _require(state['run'] == self.run, 'Diagnostic runtime changed; no further control is permitted')
        account, settings = state.get('account'), state.get('settings')
        _require(type(account) is dict and account.get('virtual') is False and
                 type(account.get('tradeStatus')) is bool and type(account.get('positions')) is dict and
                 type(settings) is dict and all(symbol in settings for symbol in SYMBOLS),
                 'Complete verified actual account evidence is required')
        _require(type(state.get('analyses')) is dict and set(state['analyses']) == set(SYMBOLS),
                 'Both existing analysis bindings must be verified')
        return state

    def _clone(self, index, symbol, minutes):
        _require(type(minutes) is int and minutes >= 0, 'Entry interval must be a nonnegative integer number of minutes')
        try:
            name = f'TS{index+1:02d}_{symbol}_M{minutes}'
        except Exception:
            raise ControlError('Entry interval cannot form a safe immutable configuration name') from None
        _require(len(name) <= 128, 'Entry interval configuration name is too long')
        value = copy.deepcopy(self.sets[index][symbol])
        value['strategyParams']['minEntryIntervalMinutes'] = minutes
        return name, value

    def _saved(self, name, expected):
        path = self.root / 'sys/data/live/core/tm/tc' / (name + '.tc')
        _require(_same(_read(path), expected), 'A persisted immutable configuration differs from the approved clone')

    def _scope(self, state):
        for symbol, row in state['settings'].items():
            _require(type(row) is dict and row.get('symbol') == symbol,
                     'Stored position configuration is incomplete')
            if symbol not in SYMBOLS:
                _require(row.get('tradeStatus') == 0 and not row.get('currencyAnalysisCode') and
                         not row.get('tradeConfigurationCode'), 'Unrelated account position settings are connected or enabled')
        _require(set(state['account']['positions']) <= set(SYMBOLS),
                 'Unrelated live account position activity is present')

    def _managed(self, state, *, partial=False):
        self._scope(state)
        identities = []
        for symbol in SYMBOLS:
            row = state['settings'][symbol]
            code = row.get('tradeConfigurationCode')
            if not code:
                _require(not row.get('tradeStatus') and not row.get('currencyAnalysisCode'),
                         'An unmanaged target position has external settings')
                identities.append(None)
                continue
            original = re.fullmatch(r'TS(0[1-6])_(XRPUSDT|RKLBUSDT)', code) if type(code) is str else None
            match = _CLONE.fullmatch(code) if type(code) is str else None
            if original is not None:
                match = _CLONE.fullmatch(code + '_M0')
            _require(match is not None and match[2] == symbol, 'A target uses an external trade configuration')
            index, minutes = int(match[1]) - 1, int(match[3])
            name, expected = self._clone(index, symbol, minutes)
            self._saved(code, expected)
            _require(row.get('currencyAnalysisCode') == state['analyses'][symbol] and
                     row.get('assumedRatio') == .5 and row.get('maxAllocatedBalance') == 10,
                     'Managed position analysis or allocation settings changed')
            diagnostic = state['account']['positions'].get(symbol)
            _require(type(diagnostic) is dict and diagnostic.get('marginModeMatches') is True and
                     diagnostic.get('leverageMatches') is True,
                     'Live managed margin mode or leverage no longer matches its approved configuration')
            identities.append((index, minutes))
        if not partial:
            _require(identities[0] == identities[1], 'The two positions use different or incomplete managed sets')
        return identities[0] if identities[0] is not None and identities[0] == identities[1] else None

    def _exchange(self, *, orders=True):
        while orders and time.monotonic() - self._last_orders < 15:
            self._guard()
            time.sleep(1)
        if orders:
            self._last_orders = time.monotonic()
        value = self.exchange.read(orders=orders)
        _require(type(value) is dict and isinstance(value.get('equity'), Decimal) and
                 value['equity'].is_finite() and type(value.get('positions')) is dict and
                 (type(value.get('orders')) is list if orders else value.get('orders') is None),
                 'Fresh exchange account and order evidence is required')
        _require(all(type(symbol) is str and isinstance(quantity, Decimal) and quantity.is_finite() and quantity != 0
                     for symbol, quantity in value['positions'].items()), 'Exchange position evidence is invalid')
        _require(set(value['positions']) <= set(SYMBOLS), 'Unrelated exchange positions are present')
        if orders:
            _require(all(type(order) is dict and type(order.get('symbol')) is str and
                         order['symbol'] in SYMBOLS and order.get('owned') is True
                         for order in value['orders']), 'Unrelated or unverified exchange orders are present')
        return value

    def _call(self, function, *, _precondition=None, **params):
        self._guard()
        self.client.verify_account(self.uid)
        current = self._snapshot()
        self._scope(current)
        if _precondition is not None:
            _require(_precondition(current), 'User trade state or protected bindings changed before control request')
        return self.client.call(function, localID=ACCOUNT, password=self.password, **params)

    def _wait(self, predicate, after):
        deadline = time.monotonic() + 180
        while True:
            self._guard()
            self.client.pump()
            state = self._snapshot()
            self._scope(state)
            if state['observedUtc'] >= after and predicate(state):
                return state
            _require(time.monotonic() < deadline, 'Fresh persisted live confirmation timed out; no mutation retry')
            time.sleep(1)

    def _wait_exchange(self, predicate):
        deadline = time.monotonic() + 180
        while True:
            self._guard()
            live = self._exchange()
            if predicate(live):
                return live
            _require(time.monotonic() < deadline, 'Fresh exchange confirmation timed out; no mutation retry')
            time.sleep(15)

    def _bindings(self, state, index, minutes, *, enabled, reduced=False, ready=True, transition_off=False, reduced_symbols=None):
        for symbol in SYMBOLS:
            row = state['settings'][symbol]
            diagnostic = state['account']['positions'].get(symbol)
            name, expected = self._clone(index, symbol, minutes)
            if (row.get('tradeConfigurationCode') not in (name, name[:-3]) if minutes == 0 else row.get('tradeConfigurationCode') != name):
                return False
            if (
                    row.get('currencyAnalysisCode') != state['analyses'][symbol] or
                    row.get('assumedRatio') != .5 or row.get('maxAllocatedBalance') != 10 or
                    row.get('tradeStatus') != int(enabled) or
                    row.get('reduceOnly') != int(symbol in reduced_symbols if reduced_symbols is not None else reduced) or
                    type(diagnostic) is not dict or
                    (diagnostic.get('tradeStatus') is not enabled and not (
                        transition_off and enabled and diagnostic.get('tradeStatus') is False)) or
                    diagnostic.get('code') != state['analyses'][symbol] or
                    diagnostic.get('strategyType') != 'live_trade_test_momentum' or
                    diagnostic.get('marginModeMatches') is not True or diagnostic.get('leverageMatches') is not True or
                    diagnostic.get('currencyAnalysisReady') is not True or diagnostic.get('tradeConfigurationReady') is not True):
                return False
            if ready and not all(diagnostic.get(key) is True for key in (
                    'tradable', 'currencyAnalysisReady', 'tradeConfigurationReady', 'openOrderReady',
                    'marginModeMatches', 'leverageMatches')):
                return False
        return True

    def start(self):
        """Adopt only the user's already running, verified initial TS01 state."""
        self._ready()
        state = self._snapshot()
        _require(self._managed(state) == (0, 0) and
                 state['account']['tradeStatus'] is True and
                 self._bindings(state, 0, 0, enabled=True),
                 'Start TS01 and both symbols manually through the supported interface first')
        observed = time.monotonic()
        live = self._exchange()
        _require(not live['positions'] and not live['orders'] and live['equity'] >= Decimal('40'),
                 'Startup requires flat positions, no open orders and at least 40 USDT equity')
        # No mutations are allowed before all initial evidence is verified.
        state = self._snapshot()
        _require(self._managed(state) == (0, 0) and
                 state['account']['tradeStatus'] is True and
                 self._bindings(state, 0, 0, enabled=True),
                 'Initial manual trade state changed during verification')
        _require(time.monotonic() - observed <= 30, 'Initial exchange evidence exceeded its freshness deadline')
        self.master_attempted = time.time()
        return live

    def configure(self, index, minutes):
        try:
            self._ready()
            _require(type(index) is int and 0 <= index < 6, 'Configuration set index must be zero through five')
            self._clone(index, SYMBOLS[0], minutes)
            state = self._snapshot()
            previous = self._managed(state)
            _require(previous is not None and self._held == set(SYMBOLS) and
                     state['account']['tradeStatus'] is True and
                     self._bindings(state, *previous, enabled=True, reduced=True),
                     'Verified running managed positions and monitor-owned hold are required')
            restore_transition = previous[0] == 2 and index == 3
            live = self._exchange()
            _require(not live['positions'] and not live['orders'] and live['equity'] >= Decimal('40'),
                     'Configuration requires a flat order-free account and at least 40 USDT equity')
            for symbol in SYMBOLS:
                name, value = self._clone(index, symbol, minutes)
                path = self.root / 'sys/data/live/core/tm/tc' / (name + '.tc')
                if path.exists():
                    self._saved(name, value)
                else:
                    self._guard()
                    self._scope(self._snapshot())
                    self.client.call('addTradeConfiguration', tradeConfigurationCode=name, tradeConfiguration=value)
                    self._saved(name, value)
            for symbol in SYMBOLS:
                current = self._snapshot()
                _require(current['account']['tradeStatus'] is True and all(
                    current['settings'][item].get('tradeStatus') == 1 and
                    current['settings'][item].get('reduceOnly') == 1 for item in SYMBOLS),
                    'User trade state changed during configuration')
                name, _ = self._clone(index, symbol, minutes)
                self._call('updatePositionTraderParams', positionSymbol=symbol,
                           newCurrencyAnalysisCode=state['analyses'][symbol], newTradeConfigurationCode=name,
                           newAssumedRatio=.5, newMaxAllocatedBalance=10)
            after = time.time()
            self._wait(lambda row: row['account']['tradeStatus'] is True and
                       self._bindings(row, index, minutes, enabled=True, reduced=True,
                                      transition_off=restore_transition), after)
            if restore_transition:
                # Only the approved isolated-to-cross transition can turn an
                # originally enabled symbol OFF inside the engine. Stored OFF
                # remains authoritative for user intent and forbids restoration.
                for symbol in SYMBOLS:
                    current = self._snapshot()
                    _require(self._held == set(SYMBOLS) and current['account']['tradeStatus'] is True and
                             self._bindings(current, index, minutes, enabled=True, reduced=True,
                                            transition_off=True),
                             'Transition or manual trade state changed; restoration is prohibited')
                    if current['account']['positions'][symbol]['tradeStatus'] is True:
                        continue
                    live = self._exchange()
                    _require(not live['positions'] and not live['orders'] and live['equity'] >= Decimal('40'),
                             'Restoration requires a flat order-free account and at least 40 USDT equity')
                    current = self._snapshot()
                    _require(current['account']['tradeStatus'] is True and
                             self._bindings(current, index, minutes, enabled=True, reduced=True,
                                            transition_off=True),
                             'User trade state changed; restoration is prohibited')
                    self._call('updatePositionTradeStatus', positionSymbol=symbol, newTradeStatus=True,
                               _precondition=lambda row: self._held == set(SYMBOLS) and
                               row['account']['tradeStatus'] is True and self._managed(row) == (index, minutes) and
                               self._bindings(row, index, minutes, enabled=True, reduced=True, transition_off=True) and
                               row['account']['positions'][symbol]['tradeStatus'] is False)
                    self._wait(lambda row: row['account']['tradeStatus'] is True and
                               self._bindings(row, index, minutes, enabled=True, reduced=True, transition_off=True) and
                               row['account']['positions'][symbol]['tradeStatus'] is True, time.time())
            live = self._exchange()
            _require(not live['positions'] and not live['orders'] and live['equity'] >= Decimal('40'),
                     'Exchange state changed before releasing entry hold')
            for symbol in SYMBOLS:
                current = self._snapshot()
                _require(current['account']['tradeStatus'] is True and all(
                    current['settings'][item].get('tradeStatus') == 1 for item in SYMBOLS),
                    'User disabled trading; hold must not be released')
                _require(symbol in self._held, 'Only monitor-owned hold may be released')
                self._call('updatePositionReduceOnly', positionSymbol=symbol, newReduceOnly=False,
                           _precondition=lambda row: symbol in self._held and
                           row['account']['tradeStatus'] is True and self._managed(row) == (index, minutes) and
                           self._bindings(row, index, minutes, enabled=True, reduced_symbols=self._held))
                self._held.remove(symbol)
                self._wait(lambda row: row['account']['tradeStatus'] is True and
                           self._bindings(row, index, minutes, enabled=True, reduced_symbols=self._held), time.time())
            after = time.time()
            self._wait(lambda row: row['account']['tradeStatus'] is True and
                       self._bindings(row, index, minutes, enabled=True), after)
        except BaseException:
            self.blocked = True
            raise

    def check(self):
        try:
            self._ready()
            state = self._snapshot()
            identity = self._managed(state)
            master = state['account']['tradeStatus']
            if identity is None:
                _require(master is False, 'An unmanaged account master is enabled')
            elif master:
                reduced = all(state['settings'][symbol].get('reduceOnly') == 1 for symbol in SYMBOLS)
                _require(self._bindings(state, *identity, enabled=True, reduced=reduced, ready=False),
                         'Running position bindings or tradability changed')
            return {'master': master, 'managed': identity is not None, 'observedUtc': state['observedUtc']}
        except BaseException:
            self.blocked = True
            raise

    def hold(self):
        try:
            self._ready()
            state = self._snapshot()
            identity = self._managed(state)
            _require(identity is not None, 'Only verified managed positions may enter reduce-only hold')
            _require(state['account']['tradeStatus'] is True and
                     self._bindings(state, *identity, enabled=True, reduced=False),
                     'Existing or external reduce-only hold must not be adopted')
            self._exchange(orders=False)
            for symbol in SYMBOLS:
                if state['settings'][symbol].get('reduceOnly') != 1:
                    self._call('updatePositionReduceOnly', positionSymbol=symbol, newReduceOnly=True)
                    self._held.add(symbol)
            self._wait(lambda row: self._managed(row) == identity and all(
                row['settings'][symbol].get('reduceOnly') == 1 for symbol in SYMBOLS), time.time())
        except BaseException:
            self.blocked = True
            raise

    def off(self, emergency=False):
        """Disable only the adopted account; emergency ignores analysis freshness."""
        _require(type(emergency) is bool, 'Emergency OFF flag must be Boolean')
        if emergency and not self.master_attempted:
            return
        if not emergency:
            self._ready()
        if getattr(self.client, 'failed', False) or getattr(self.client, 'closed', False):
            _require(emergency, 'A separate explicit emergency OFF is required for a failed client')
            self.client.close()
            self.client = Client(self.root)
        _require((self.client.pid, self.client.created) == self.core_identity,
                 'Emergency OFF cannot target a different Core runtime')
        self.client.verify_account(self.uid)
        if not emergency:
            state = self._snapshot()
            if state['account']['tradeStatus'] is False and state['observedUtc'] >= self.master_attempted:
                return
        _require(not self.off_uncertain, 'Previous OFF outcome is uncertain; inspect independently before another request')
        self.off_attempted = time.time()
        self.off_uncertain = True
        self.client.call('setAccountTradeStatus', localID=ACCOUNT, password=self.password, newStatus=False)
        self.off_uncertain = False
        self.master_attempted = 0
        if not emergency:
            self._wait(lambda row: row['account']['tradeStatus'] is False, self.off_attempted)

    def finish(self):
        self._finishing = True
        try:
            initial = self._snapshot()
            _require(initial['account']['tradeStatus'] is True and self._managed(initial) is not None and all(
                initial['settings'][symbol].get('tradeStatus') == 1 and
                initial['account']['positions'].get(symbol, {}).get('tradeStatus') is True for symbol in SYMBOLS),
                     'User disabled trading; automatic finishing is prohibited')
            self.off(emergency=True)
            self.client.verify_account(self.uid)
            state = self._wait(lambda row: row['account']['tradeStatus'] is False, self.off_attempted)
            identity = self._managed(state)
            live = self._exchange()
            if identity is None:
                _require(not live['positions'] and not live['orders'],
                         'An unmanaged account can finish only when already flat and order-free')
                self.blocked = False
                return
            _require(state['account']['tradeStatus'] is False,
                     'Master OFF must be independently verified before force clearing')
            if live['orders']:
                live = self._wait_exchange(lambda value: not value['orders'])
            for symbol in SYMBOLS:
                _require(not live['orders'], 'Open orders appeared before clearing; no mutation retry')
                if symbol not in live['positions']:
                    continue
                state = self._snapshot()
                _require(state['account']['tradeStatus'] is False and self._managed(state) == identity,
                         'Managed OFF state changed before clearing')
                diagnostic = state['account']['positions'].get(symbol)
                _require(type(diagnostic) is dict and all(diagnostic.get(key) is False for key in (
                    'orderPending', 'orderUncertain', 'clearPending')), 'An unsettled live operation prevents force clearing')
                self._call('forceClearPosition', positionSymbol=symbol)
                live = self._wait_exchange(lambda value: symbol not in value['positions'] and not value['orders'])
            _require(not live['positions'] and not live['orders'], 'Final flat exchange state is not confirmed')
            self._wait(lambda row: row['account']['tradeStatus'] is False and self._managed(row) == identity,
                       self.off_attempted)
            self.blocked = False
        except BaseException:
            self.blocked = True
            raise
        finally:
            self._finishing = False
