"""Offline unchanged production classes; no startup, disk writes, IPC or orders.

Run: python tests/run_tests.py test_account_strategy_switch
5e4f620 is loaded using read-only git show, never rewritten or patched. Timings
exclude fixture creation and interleave revision order to reduce order bias.
"""
import ast
from collections import deque
import json
from pathlib import Path
import statistics
import subprocess
import time
import unittest
from unittest.mock import Mock

from common.trade_core import trade_control_tracker, order_filters, order_sizing, order_formatting
from common.trade_strat.contracts import usesTargetExposure, getStrategyType
from common.trade_strat.configuration import copyStrategySettings
from common.trade_strat.strategy_loader import getAnalysisHistorySize


ROOT = Path(__file__).resolve().parents[2]
ACCOUNT = 'src/live/core/trading/accounts/account.py'
CONFIGS = 'src/live/core/trading/trade_configurations.py'
SYMBOLS = tuple('OFFLINE%02dUSDT' % index for index in range(50))
BASELINE = '5e4f620'


def source(path, revision):
    if revision == 'current':
        return (ROOT / path).read_text(encoding='utf-8')
    return subprocess.run(['git', '--no-replace-objects', 'show', revision + ':' + path], cwd=ROOT,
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
                 'order_filters': order_filters, 'order_sizing': order_sizing,
                 'order_formatting': order_formatting,
                 'usesTargetExposure': usesTargetExposure, 'getStrategyType': getStrategyType,
                 '_TRADE_TRADEHANDLER_LIFETIME_NS': 12_000_000_000,
                 'ACCOUNT_TYPE_VIRTUAL': 'VIRTUAL', 'ACCOUNT_TYPE_ACTUAL': 'ACTUAL',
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
                        _tradabilityTests={}, tradeStatus=True, _tradeHandlers=deque(),
                        _marginTypeControlRequest=None, _leverageControlRequest=None,
                        precisions={'quantity': 3, 'price': 2}, currentPrice=100,
                        allocatedBalance=100, entryPrice=None, reduceOnly=False,
                        tradeControlTracker=trade_control_tracker.getInitializedTradeControlTracker())
        positions[symbol] = position
    asset = dict.fromkeys(namespace['_GUIANNOUCEMENT_ASSETDATANAMES'], 0)
    asset['_positionSymbols'] = set(SYMBOLS)
    asset['availableBalance'] = 1000
    values = dict(localID=identity, positions=positions, assets={'USDT': asset},
                  tradeConfigurations=configurations, tradeConfigurations_loaded={},
                  tradeConfigurations_attached={}, currencyAnalyses=Mock(),
                  accountStorage=Mock(), ipcA=Mock(), status='ACTIVE', tradeStatus=True,
                  accountControlRequest=None, accountControlResult=None,
                  tradeStatusClearRequired=False,
                  accountType='VIRTUAL', virtualServer=Mock(), logger=Mock(),
                  currencies={symbol: {'info_server': {'filters': []}} for symbol in SYMBOLS})
    values['currencyAnalyses'].isAttached.return_value = True
    for key, value in values.items():
        setattr(account, '_Account__' + key, value)
    account.verifyPassword = lambda password: password == 'offline'
    account._Account__allocateBalance = Mock(return_value=100)
    # Observe the final order-request boundary; never submit an order.
    account._Account__orderCreationRequest_generate = Mock(return_value=False)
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


def queued(account, strategy='tef', identifier=1):
    handler = dict(id=identifier, type='ENTRY', side='BUY', tefVal=1,
                   timestamp=time.time(), generationTime_ns=time.time_ns(),
                   suspendedTime_ns=0, expiration=None, strategyID=strategy,
                   tradeConfigurationCode='A')
    account._Account__positions[SYMBOLS[0]]['_tradeHandlers'].append(handler)
    return handler


def queue_change(account, code):
    queued(account)
    switch(account, code)
    account._Account__processTradeHandlers()


def unloaded(account, code='MISSING'):
    # Reproduce persisted code with no successfully loaded configuration.
    account._Account__unregisterPositionTradeConfiguration(SYMBOLS[0])
    account._Account__positions[SYMBOLS[0]]['tradeConfigurationCode'] = code


def recover_shared_unloaded(account, configurations):
    for symbol in SYMBOLS:
        account._Account__unregisterPositionTradeConfiguration(symbol)
        account._Account__positions[symbol]['tradeConfigurationCode'] = 'MISSING'
    configurations._TradeConfigurations__configurations['MISSING'] = dict(
        configurations._TradeConfigurations__configurations['A'])
    configurations._TradeConfigurations__attachedAccounts['MISSING'] = set()
    account.onTradeConfigurationAdd('MISSING')


class AccountStrategySwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classes = {}
        for revision in (BASELINE, 'current'):
            account, namespace = load_class(ACCOUNT, 'Account', revision)
            configurations, _ = load_class(CONFIGS, 'TradeConfigurations', revision)
            cls.classes[revision] = account, namespace, configurations

    def test_public_add_recovers_all_shared_unloaded_symbols(self):
        for account_type in ('VIRTUAL', 'ACTUAL'):
            account, configurations = fixture(self.classes['current'])
            account._Account__accountType = account_type
            recover_shared_unloaded(account, configurations)
            self.assertEqual(account._Account__tradeConfigurations_attached['MISSING'], set(SYMBOLS))
            self.assertEqual(tradability(account), 50)
            self.assertTrue(configurations.isAttached('MISSING', 'OFFLINE_A'))
            self.assertNotIn('A', account._Account__tradeConfigurations_loaded)

    def test_same_configuration_and_other_symbols_keep_their_queues(self):
        for account_type in ('VIRTUAL', 'ACTUAL'):
            account, _ = fixture(self.classes['current'])
            account._Account__accountType = account_type
            first = queued(account)
            other = dict(first, id=2)
            other_queue = account._Account__positions[SYMBOLS[1]]['_tradeHandlers']
            other_queue.append(other)
            account._Account__registerPositionTradeConfiguration(SYMBOLS[0], 'A')
            self.assertIs(account._Account__positions[SYMBOLS[0]]['_tradeHandlers'][0], first)
            switch(account, 'B')
            self.assertEqual(list(other_queue), [other])
            self.assertIs(other_queue[0], other)
            self.assertEqual(account._Account__positions[SYMBOLS[1]]['tradeConfigurationCode'], 'A')
            self.assertIn(SYMBOLS[1], account._Account__tradeConfigurations_attached['A'])

    def test_all_automatic_strategies_and_last_moment_mismatch_are_rejected(self):
        for account_type in ('VIRTUAL', 'ACTUAL'):
            for strategy_id in ('tef', None, 'named'):
                for late_mismatch in (False, True):
                    with self.subTest(account_type=account_type, strategy=strategy_id,
                                      late_mismatch=late_mismatch):
                        account, _ = fixture(self.classes['current'])
                        account._Account__accountType = account_type
                        if late_mismatch:
                            switch(account, 'B')
                            queued(account, strategy_id)  # stale A arrives just before processing
                        else:
                            queued(account, strategy_id)
                            switch(account, 'B')
                        account._Account__processTradeHandlers()
                        account._Account__orderCreationRequest_generate.assert_not_called()
                        self.assertFalse(account._Account__positions[SYMBOLS[0]]['_tradeHandlers'])

    def test_unloaded_configuration_becomes_available_and_recovers(self):
        for account_type in ('VIRTUAL', 'ACTUAL'):
            account, configurations = fixture(self.classes['current'])
            account._Account__accountType = account_type
            unloaded(account)
            account._Account__registerPositionTradeConfiguration(SYMBOLS[0], 'MISSING')
            self.assertNotIn('MISSING', account._Account__tradeConfigurations_loaded)
            configurations._TradeConfigurations__configurations['MISSING'] = dict(
                configurations._TradeConfigurations__configurations['A'])
            configurations._TradeConfigurations__attachedAccounts['MISSING'] = set()
            account._Account__registerPositionTradeConfiguration(SYMBOLS[0], 'MISSING')
            self.assertTrue(configurations.isAttached('MISSING', 'OFFLINE_A'))
            self.assertIn(SYMBOLS[0], account._Account__tradeConfigurations_attached['MISSING'])
            self.assertEqual(tradability(account), 50)
            handler = queued(account)
            handler['tradeConfigurationCode'] = 'MISSING'
            account._Account__processTradeHandlers()
            account._Account__orderCreationRequest_generate.assert_called_once()

    def test_stale_tef_queue_does_not_execute_after_switch_or_detach(self):
        for account_type in ('VIRTUAL', 'ACTUAL'):
            for code in ('B', None):
                with self.subTest(account_type=account_type, code=code):
                    account, _ = fixture(self.classes['current'])
                    account._Account__accountType = account_type
                    queue_change(account, code)
                    account._Account__orderCreationRequest_generate.assert_not_called()
                    self.assertFalse(account._Account__positions[SYMBOLS[0]]['_tradeHandlers'])
                    account._Account__virtualServer.assert_not_called()

    def test_switch_preserves_protection_manual_and_inflight_request(self):
        for account_type in ('VIRTUAL', 'ACTUAL'):
            for code in ('B', None):
                account, _ = fixture(self.classes['current'])
                account._Account__accountType = account_type
                position = account._Account__positions[SYMBOLS[0]]
                queued(account)
                protection = queued(account, None, None)
                protection['type'] = 'FSLIMMED'
                cancellation = queued(account, 'named', 5)
                cancellation['type'] = 'CANCEL'
                request = {'status': 'WAITING', 'tradeHandlerID': None,
                           'logicSource': 'MANUAL', 'strategyID': None}
                position['_orderCreationRequest'] = request
                switch(account, code)
                self.assertEqual(list(position['_tradeHandlers']), [protection, cancellation])
                self.assertIs(position['_orderCreationRequest'], request)
                account._Account__processTradeHandlers()
                self.assertIs(position['_orderCreationRequest'], request)
                self.assertEqual(list(position['_tradeHandlers']), [protection])
                account._Account__orderCreationRequest_generate.assert_not_called()

    def test_unloaded_saved_configuration_reregister_replace_detach(self):
        for account_type in ('VIRTUAL', 'ACTUAL'):
            for action in ('reregister', 'replace', 'detach'):
                account, _ = fixture(self.classes['current'])
                account._Account__accountType = account_type
                unloaded(account)
                if action == 'detach':
                    account._Account__unregisterPositionTradeConfiguration(SYMBOLS[0])
                    expected = None
                else:
                    expected = 'MISSING' if action == 'reregister' else 'B'
                    account._Account__registerPositionTradeConfiguration(SYMBOLS[0], expected)
                self.assertEqual(account._Account__positions[SYMBOLS[0]]['tradeConfigurationCode'], expected)
                account._Account__processTradeHandlers()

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
        operations = ('unregister', 'switch_restore', 'queued_switch_process',
                      'switch_fresh_queue_process')
        samples = {revision: {operation: [] for operation in operations}
                   for revision in self.classes}
        defects = {}
        for revision, classes in self.classes.items():
            account, _ = fixture(classes)
            switch(account, 'B')
            defects[revision] = {'tradable_after_single_switch': tradability(account)}
            for code in ('B', None):
                account, _ = fixture(classes)
                try:
                    queue_change(account, code)
                    observation = {'error': None, 'order_attempts':
                                   account._Account__orderCreationRequest_generate.call_count}
                except KeyError as error:
                    observation = {'error': 'KeyError', 'key': str(error)}
                defects[revision]['queued_' + str(code)] = observation
            for action in ('reregister', 'replace', 'detach'):
                account, _ = fixture(classes)
                unloaded(account)
                try:
                    if action == 'detach':
                        account._Account__unregisterPositionTradeConfiguration(SYMBOLS[0])
                    else:
                        account._Account__registerPositionTradeConfiguration(
                            SYMBOLS[0], 'MISSING' if action == 'reregister' else 'B')
                    observation = {'error': None}
                except KeyError as error:
                    observation = {'error': 'KeyError', 'key': str(error)}
                defects[revision]['unloaded_' + action] = observation
            account, configurations = fixture(classes)
            try:
                recover_shared_unloaded(account, configurations)
                observation = {'error': None, 'tradable': tradability(account)}
            except KeyError as error:
                observation = {'error': 'KeyError', 'key': str(error)}
            defects[revision]['unloaded_shared_public_add'] = observation
        print('ACCOUNT_STRATEGY_SWITCH_REPRODUCTION ' + json.dumps(defects, sort_keys=True))
        for iteration in range(120):
            revisions = (BASELINE, 'current') if iteration % 2 == 0 else ('current', BASELINE)
            for revision in revisions:
                for operation in operations:
                    account, _ = fixture(self.classes[revision])
                    if operation == 'queued_switch_process':
                        queued(account)
                    started = time.perf_counter_ns()
                    if operation == 'unregister':
                        account._Account__unregisterPositionTradeConfiguration(SYMBOLS[0])
                    elif operation == 'switch_restore':
                        switch(account, 'B')
                        switch(account, 'A')
                    elif operation == 'queued_switch_process':
                        switch(account, 'B')
                        account._Account__processTradeHandlers()
                    else:
                        switch(account, 'B')
                        handler = queued(account)
                        handler['tradeConfigurationCode'] = 'B'
                        account._Account__processTradeHandlers()
                    elapsed = time.perf_counter_ns() - started
                    if operation == 'switch_fresh_queue_process':
                        account._Account__orderCreationRequest_generate.assert_called_once()
                    if iteration >= 20:
                        samples[revision][operation].append(elapsed)
        report = {'observations': defects, 'timings_ns': {},
                  'comparison_notes': {
                      'queued_switch_process': 'Defect path: baseline may attempt stale order; current must discard. Work differs.',
                      'switch_fresh_queue_process': 'Both revisions change configuration then process a fresh matching command to one mocked order request.',
                      'boundaries': 'Unchanged production decisions; in-memory account, allocation and final order request only. Fixture setup excluded.'}}
        for operation in operations:
            report['timings_ns'][operation] = {}
            for revision in self.classes:
                values = samples[revision][operation]
                report['timings_ns'][operation][revision] = {
                    'samples': len(values), 'mean': statistics.mean(values),
                    'median': statistics.median(values)}
            results = report['timings_ns'][operation]
            results['current_to_baseline_mean_ratio'] = results['current']['mean'] / results[BASELINE]['mean']
        print('ACCOUNT_STRATEGY_SWITCH ' + json.dumps(report, sort_keys=True))
        self.assertEqual(defects['current']['tradable_after_single_switch'], 50)
