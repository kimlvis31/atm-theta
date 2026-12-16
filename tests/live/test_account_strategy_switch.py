"""Offline unchanged production classes; no startup, disk writes, IPC or orders.

Run: python tests/run_tests.py test_account_strategy_switch
HEAD is loaded using read-only git show, never rewritten or patched. Timings
exclude fixture creation and interleave revision order to reduce order bias.
"""
import ast
import json
from pathlib import Path
import statistics
import subprocess
import time
import unittest
from unittest.mock import Mock

from common.trade_core import trade_control_tracker
from common.trade_strat.configuration import copyStrategySettings
from common.trade_strat.strategy_loader import getAnalysisHistorySize


ROOT = Path(__file__).resolve().parents[2]
ACCOUNT = 'src/live/core/trading/accounts/account.py'
CONFIGS = 'src/live/core/trading/trade_configurations.py'
SYMBOLS = tuple('OFFLINE%02dUSDT' % index for index in range(50))


def source(path, revision):
    if revision == 'current':
        return (ROOT / path).read_text(encoding='utf-8')
    return subprocess.run(['git', 'show', 'HEAD:' + path], cwd=ROOT,
                          check=True, capture_output=True, text=True,
                          encoding='utf-8').stdout


def load_class(path, name, revision):
    tree = ast.parse(source(path, revision))
    definition = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == name)
    namespace = {'__name__': 'offline_strategy_switch', 'time': time,
                 'getAnalysisHistorySize': getAnalysisHistorySize,
                 'copyStrategySettings': copyStrategySettings,
                 'trade_control_tracker': trade_control_tracker,
                 'ACCOUNT_STATUS_ACTIVE': 'ACTIVE'}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith('_GUIANNOUCEMENT_'):
                    namespace[target.id] = ast.literal_eval(node.value)
    # Entire class compiled unchanged, matching existing strategy execution tests.
    exec(compile(ast.Module(body=[definition], type_ignores=[]),
                 revision + ':' + path, 'exec'), namespace)
    return namespace[name], namespace


def fixture(classes, identity='OFFLINE_A', configurations=None):
    account_class, namespace, configuration_class = classes
    if configurations is None:
        configurations = configuration_class.__new__(configuration_class)
        configuration = dict(leverage=2, isolated=False, orderType='MARKET',
                             orderOffset=0, direction='BOTH', fullStopLossImmediate=0,
                             fullStopLossClose=0, postStopLossReentry=False,
                             teff_functionType='LINEAR', teff_functionParams={})
        configurations._TradeConfigurations__configurations = {
            'A': dict(configuration), 'B': dict(configuration)}
        configurations._TradeConfigurations__attachedAccounts = {'A': set(), 'B': set()}
    account = account_class.__new__(account_class)
    positions = {}
    for symbol in SYMBOLS:
        position = dict.fromkeys(namespace['_GUIANNOUCEMENT_POSITIONDATANAMES'], 0)
        position.update(quoteAsset='USDT', tradeConfigurationCode=None,
                        currencyAnalysisCode='OFFLINE_ANALYSIS', isolated=False,
                        leverage=2, quantity=0, assumedRatio=0.01, maxAllocatedBalance=100,
                        openOrderInitialMargin=0.0, _orderCreationRequest=None,
                        _tradabilityTests={}, tradeStatus=True)
        positions[symbol] = position
    asset = dict.fromkeys(namespace['_GUIANNOUCEMENT_ASSETDATANAMES'], 0)
    asset['_positionSymbols'] = set(SYMBOLS)
    values = dict(localID=identity, positions=positions, assets={'USDT': asset},
                  tradeConfigurations=configurations, tradeConfigurations_loaded={},
                  tradeConfigurations_attached={}, currencyAnalyses=Mock(),
                  accountStorage=Mock(), ipcA=Mock(), status='ACTIVE',
                  accountType='VIRTUAL', virtualServer=Mock())
    values['currencyAnalyses'].isAttached.return_value = True
    for key, value in values.items():
        setattr(account, '_Account__' + key, value)
    account.verifyPassword = lambda password: password == 'offline'
    for symbol in SYMBOLS:
        account._Account__registerPositionTradeConfiguration(symbol, 'A')
    return account, configurations


def tradability(account):
    for symbol in SYMBOLS:
        account._Account__checkPositionTradability(symbol)
    return sum(position['tradable'] for position in account._Account__positions.values())


def switch(account, code):
    return account.updatePositionTraderParams('offline', SYMBOLS[0],
                                              'OFFLINE_ANALYSIS', code, 0.01, 100)


class AccountStrategySwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classes = {}
        for revision in ('HEAD', 'current'):
            account, namespace = load_class(ACCOUNT, 'Account', revision)
            configurations, _ = load_class(CONFIGS, 'TradeConfigurations', revision)
            cls.classes[revision] = account, namespace, configurations

    def test_shared_strategy_switch_restore_and_account_isolation(self):
        account, configurations = fixture(self.classes['current'])
        other, _ = fixture(self.classes['current'], 'OFFLINE_B', configurations)
        self.assertEqual(tradability(account), 50)
        self.assertTrue(switch(account, 'B')['result'])
        self.assertEqual(tradability(account), 50)
        self.assertEqual(tradability(other), 50)
        self.assertEqual(account._Account__tradeConfigurations_attached['A'], set(SYMBOLS[1:]))
        self.assertTrue(configurations.isAttached('A', 'OFFLINE_A'))
        self.assertTrue(configurations.isAttached('B', 'OFFLINE_A'))
        self.assertTrue(switch(account, 'A')['result'])
        self.assertEqual(tradability(account), 50)
        self.assertFalse(configurations.isAttached('B', 'OFFLINE_A'))
        self.assertNotIn('B', account._Account__tradeConfigurations_loaded)
        account._Account__accountStorage.queueWrite.assert_called()

    def test_last_unregister_and_none_are_safe(self):
        account, configurations = fixture(self.classes['current'])
        other, _ = fixture(self.classes['current'], 'OFFLINE_B', configurations)
        for index, symbol in enumerate(SYMBOLS):
            account._Account__unregisterPositionTradeConfiguration(symbol)
            self.assertEqual(bool(configurations.isAttached('A', 'OFFLINE_A')), index < 49)
        self.assertEqual(account._Account__tradeConfigurations_loaded, {})
        self.assertEqual(account._Account__tradeConfigurations_attached, {})
        self.assertEqual(tradability(account), 0)
        self.assertEqual(tradability(other), 50)
        account._Account__unregisterPositionTradeConfiguration(SYMBOLS[0])
        account._Account__registerPositionTradeConfiguration(SYMBOLS[0], None)
        self.assertIsNone(account._Account__positions[SYMBOLS[0]]['tradeConfigurationCode'])

    def test_interleaved_original_and_current_performance(self):
        samples = {revision: {'unregister': [], 'switch_restore': []}
                   for revision in self.classes}
        defects = {}
        for revision, classes in self.classes.items():
            account, _ = fixture(classes)
            switch(account, 'B')
            defects[revision] = {'tradable_after_single_switch': tradability(account)}
        for iteration in range(120):
            revisions = ('HEAD', 'current') if iteration % 2 == 0 else ('current', 'HEAD')
            for revision in revisions:
                for operation in ('unregister', 'switch_restore'):
                    account, _ = fixture(self.classes[revision])
                    started = time.perf_counter_ns()
                    if operation == 'unregister':
                        account._Account__unregisterPositionTradeConfiguration(SYMBOLS[0])
                    else:
                        switch(account, 'B')
                        switch(account, 'A')
                    elapsed = time.perf_counter_ns() - started
                    if iteration >= 20:
                        samples[revision][operation].append(elapsed)
        report = {'observations': defects, 'timings_ns': {}}
        for operation in ('unregister', 'switch_restore'):
            report['timings_ns'][operation] = {}
            for revision in self.classes:
                values = samples[revision][operation]
                report['timings_ns'][operation][revision] = {
                    'samples': len(values), 'mean': statistics.mean(values),
                    'median': statistics.median(values)}
            results = report['timings_ns'][operation]
            results['current_to_HEAD_mean_ratio'] = results['current']['mean'] / results['HEAD']['mean']
        print('ACCOUNT_STRATEGY_SWITCH ' + json.dumps(report, sort_keys=True))
        self.assertEqual(defects['current']['tradable_after_single_switch'], 50)
