"""Delivery regression tests with local IPC and explicit worker acknowledgments.
Only IPC and filesystem boundaries are replaced, never manager/analyzer logic.
"""
import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, mock_open, patch

from live.core.market_analysis.analyzer import Analyzer
from live.core.market_analysis.currency_analyses import CurrencyAnalyses, caWorker


class RecordingIPC:
    def __init__(self):
        self.handlers = {}
        self.messages = []
        self.pending = []
        self.replies = {}
        self.serial = 0

    def addFARHandler(self, functionID, handler, **kwargs):
        self.handlers[functionID] = handler

    def sendFAR(self, **kwargs):
        handler = kwargs.pop('farrHandler', None)
        self.messages.append({'kind': 'FAR', **deepcopy(kwargs), 'farrHandler': 'ACK' if handler else None})
        if handler is not None:
            self.serial += 1
            self.pending.append((handler, self.serial, kwargs))
            return self.serial

    def sendFARR(self, targetProcess, functionResult, requestID, complete = True):
        if requestID in self.replies or not complete:
            raise AssertionError('Duplicate or non-terminal response')
        self.replies[requestID] = functionResult
        return True

    def cancelFAR(self, requestID):
        self.pending[:] = [row for row in self.pending if row[1] != requestID]
        return True

    def sendPRDEDIT(self, **kwargs):
        self.messages.append({'kind': 'PRDEDIT', **deepcopy(kwargs)})

    def sendPRDREMOVE(self, **kwargs):
        self.messages.append({'kind': 'PRDREMOVE', **deepcopy(kwargs)})

    def getPRD(self, *args, **kwargs):
        return {}


class AnalyzerDeliveryTests(unittest.TestCase):
    code = 'CA_DELIVERY'
    symbol = 'BTCUSDT'
    config = {}
    payload = {'OPENTIME': 1700000040, 'diagnostic': 'previous-instance-result'}

    def setUp(self):
        # Keep the real persistence callers, replacing their filesystem boundary.
        for boundary in (patch('live.core.market_analysis.currency_analyses.open', mock_open(read_data = '{}'), create = True),
                         patch.object(Path, 'mkdir')):
            boundary.start()
            self.addCleanup(boundary.stop)
        self.ipc = RecordingIPC()
        self.workerIPC = RecordingIPC()
        self.worker = Analyzer('', self.workerIPC, 0)
        self.configs = Mock()
        self.configs.getConfiguration.return_value = deepcopy(self.config)
        self.currencies = {self.symbol: {'info_server': {'status': 'TRADING'}}}
        self.manager = CurrencyAnalyses(str(Path(__file__).resolve().parents[2]), self.ipc,
            {'print_Update': False, 'print_Warning': False, 'print_Error': False},
            ['ANALYZER0', 'ANALYZER1'],
            self.currencies, self.configs)
        added = self.call('addCurrencyAnalysis', 'MAIN', None,
                          self.symbol, self.code, 'CONFIG')
        self.assertTrue(added['result'], added)
        self.assertEqual(self.analysis()['allocatedAnalyzer'], 0)
        self.callbacks = []
        self.ipc.messages.clear()

    def call(self, functionID, *args):
        if functionID in ('onAnalysisGeneration', 'onCurrencyAnalysisStatusUpdate'):
            return self.ipc.handlers[functionID](*args, generationID = self.generation)
        requester, _, *params = args
        self.ipc.handlers[functionID](requester, 42, *params)
        if self.ipc.pending:
            self.assertNotIn(42, self.ipc.replies)
            self.deliver()
        return self.ipc.replies.pop(42)

    def deliver(self):
        handler, rid, command = self.ipc.pending.pop(0)
        response = self.workerIPC.handlers[command['functionID']](
            'TRADEMANAGER', rid, **command['functionParams'])
        handler(command['targetProcess'], rid, response)
        return response

    @property
    def generation(self):
        return self.manager._CurrencyAnalyses__currencyAnalyses[self.code].generationID

    def analysis(self):
        return self.manager._CurrencyAnalyses__currencyAnalyses[self.code].descriptor()

    def attach(self, name, fails = False):
        def receive(**kwargs):
            self.callbacks.append({'account': name, **deepcopy(kwargs)})
            if fails:
                raise RuntimeError('diagnostic account failure')
        self.manager.attachAccount(self.code, name, receive)

    def observe(self, functionID, *args):
        result, error = None, None
        try:
            result = self.call(functionID, *args)
        except Exception as exception:
            error = {'type': type(exception).__name__, 'message': str(exception)}
        return self.snapshot(result, error)

    def snapshot(self, result = None, error = None):
        buffer = self.manager._CurrencyAnalyses__linearizedAnalyses[self.code]
        # JSON roundtrip normalizes integer map keys/tuples consistently on both sides.
        return json.loads(json.dumps({'return': result, 'exception': error,
            'status': self.analysis()['status'], 'owner': self.analysis()['allocatedAnalyzer'],
            'lastReceived': buffer['lastReceived'], 'data': buffer['data'],
            'timestamps': list(buffer['timestamps']), 'callbacks': self.callbacks,
            'ipc': self.ipc.messages}, ensure_ascii = True, allow_nan = False))

    def emit(self, case, inputs, expected, actual):
        print('DELIVERY ' + json.dumps({'case': case, 'input': inputs,
            'expected': expected, 'actual': actual, 'match': expected == actual},
            ensure_ascii = True, allow_nan = False), flush = True)

        self.assertEqual(expected, actual, case)

    def callback(self, account, payload):
        return {'account': account, 'currencyAnalysisCode': self.code,
                'symbol': self.symbol, 'linearizedAnalysis': payload}

    def restartResult(self):
        return {'result': True, 'responseOn': 'RESTARTCURRENCYANALYSIS',
                'currencyAnalysisCode': self.code,
                'message': f"Currency Analysis '{self.code}' Successfully Restarted!"}

    def restart(self, case):
        old = self.generation
        result = self.call('restartCurrencyAnalysis', 'MAIN', None, self.code)
        self.assertGreater(self.generation, old)
        self.assertEqual(self.restartResult(), result)
        commands = [m for m in self.ipc.messages if m.get('functionID') == 'restartCurrencyAnalysis']
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0]['functionParams']['generationID'], self.generation)
        self.assertEqual(commands[0]['farrHandler'], 'ACK')
        self.assertTrue(any(m.get('prdAddress') == ('CURRENCYANALYSIS', self.code, 'currencyAnalysisConfiguration')
                            and m['prdContent'] == self.config for m in self.ipc.messages))
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), [])
        self.emit(case, {'requester': 'MAIN', 'code': self.code}, self.restartResult(), result)
        return old

    def test_normal_and_wrong_owner_controls(self):
        self.attach('healthy')
        for requester in ('ANALYZER1', 'ANALYZER0'):
            expected = self.snapshot()
            if requester == 'ANALYZER0':
                expected.update(lastReceived = self.payload['OPENTIME'],
                    data = {str(self.payload['OPENTIME']): self.payload},
                    timestamps = [self.payload['OPENTIME']],
                    callbacks = [self.callback('healthy', self.payload)])
            actual = self.observe('onAnalysisGeneration', requester, self.code, deepcopy(self.payload))
            self.emit('result_' + requester, {'requester': requester, 'code': self.code,
                      'linearizedAnalysis': self.payload}, expected, actual)
            self.assertEqual(expected, actual)
        self.ipc.messages.clear()
        expected = self.snapshot()
        actual = self.observe('onCurrencyAnalysisStatusUpdate', 'ANALYZER1', self.code, caWorker.STATUS_ERROR)
        self.emit('status_wrong_owner', {'requester': 'ANALYZER1', 'code': self.code,
                  'newStatus': caWorker.STATUS_ERROR}, expected, actual)
        self.assertEqual(expected, actual)
        expected = self.snapshot()
        expected.update(status = 'ERROR', ipc = [
            {'kind': 'PRDEDIT', 'targetProcess': 'GUI',
             'prdAddress': ['CURRENCYANALYSIS', self.code, 'status'], 'prdContent': 'ERROR'},
            {'kind': 'FAR', 'targetProcess': 'GUI', 'functionID': 'onCurrencyAnalysisUpdate',
             'functionParams': {'updateType': 'UPDATE_STATUS', 'currencyAnalysisCode': self.code},
             'farrHandler': None}])
        actual = self.observe('onCurrencyAnalysisStatusUpdate', 'ANALYZER0', self.code, caWorker.STATUS_ERROR)
        self.emit('status_normal_owner', {'requester': 'ANALYZER0', 'code': self.code,
                  'newStatus': caWorker.STATUS_ERROR}, expected, actual)
        self.assertEqual(expected, actual)

    def test_late_delivery_after_restart(self):
        self.attach('healthy')
        old = self.restart('restart_dispatch_control')
        self.assertEqual(self.callbacks, [self.callback('healthy', None)])
        self.lateMessages('after_restart', old)

    def test_late_delivery_after_delete_and_code_reuse(self):
        old = self.generation
        removed = self.call('removeCurrencyAnalysis', 'MAIN', None, self.code)
        self.assertTrue(removed['result'], removed)
        removalIPC = deepcopy(self.ipc.messages)
        self.ipc.messages.clear()
        added = self.call('addCurrencyAnalysis', 'MAIN', None, self.symbol, self.code, 'CONFIG')
        self.assertTrue(added['result'], added)
        self.assertEqual(self.analysis()['allocatedAnalyzer'], 0)
        self.lifecycle = {'removeReturn': removed, 'removeIPC': removalIPC,
                          'addReturn': added, 'addIPC': deepcopy(self.ipc.messages)}
        self.attach('healthy')
        self.ipc.messages.clear()
        self.lateMessages('after_delete_reuse', old)

    def lateMessages(self, lifecycle, old):
        self.assertNotEqual(old, self.generation)
        inputs = {'lifecycle': lifecycle, 'requester': 'ANALYZER0', 'code': self.code,
                  'queuedBeforeLifecycle': True}
        for functionID, value in (('onAnalysisGeneration', self.payload),
                                  ('onCurrencyAnalysisStatusUpdate', caWorker.STATUS_ERROR)):
            self.ipc.messages.clear()
            self.callbacks.clear()
            expected = self.snapshot()
            self.ipc.handlers[functionID]('ANALYZER0', self.code, deepcopy(value), generationID = old)
            actual = self.snapshot()
            if hasattr(self, 'lifecycle'):
                expected['lifecycle'] = deepcopy(self.lifecycle)
                actual['lifecycle'] = deepcopy(self.lifecycle)
            self.emit(lifecycle + '_' + functionID,
                      {**inputs, 'functionID': functionID, 'payload': value}, expected, actual)

    def test_restart_when_worker_has_no_analysis(self):
        self.workerIPC = RecordingIPC()
        self.worker = Analyzer('', self.workerIPC, 0)
        self.ipc.handlers['restartCurrencyAnalysis']('MAIN', 42, self.code)
        self.assertNotIn(42, self.ipc.replies)
        response = self.deliver()
        reply = self.ipc.replies.pop(42)
        self.assertEqual(reply['responseOn'], 'RESTARTCURRENCYANALYSIS')
        self.assertIsNone(self.analysis()['allocatedAnalyzer'])
        self.assertEqual(self.analysis()['status'], 'ERROR')
        self.assertFalse(self.manager._CurrencyAnalyses__uncertainAnalyses)
        self.emit('restart_missing_worker_analysis', {'code': self.code, 'receiverInitialCodes': []},
                  [False, False], [response['result'], reply['result']])

    def test_account_failure_during_result(self):
        self.attach('failing', fails = True)
        self.attach('healthy')
        expected = self.snapshot()
        expected.update(lastReceived = self.payload['OPENTIME'],
            data = {str(self.payload['OPENTIME']): self.payload}, timestamps = [self.payload['OPENTIME']],
            callbacks = [self.callback('failing', self.payload), self.callback('healthy', self.payload)])
        actual = self.observe('onAnalysisGeneration', 'ANALYZER0', self.code, deepcopy(self.payload))
        self.emit('account_failure_result', {'requester': 'ANALYZER0', 'code': self.code,
            'accountOrder': ['failing', 'healthy'], 'failingRaises': 'RuntimeError',
            'linearizedAnalysis': self.payload}, expected, actual)

    def test_account_failure_during_restart(self):
        # A valid original delivery seeds the buffer before testing its reset.
        self.call('onAnalysisGeneration', 'ANALYZER0', self.code, deepcopy(self.payload))
        self.attach('failing', fails = True)
        self.attach('healthy')
        self.restart('account_failure_restart')
        self.assertEqual(self.callbacks, [self.callback('failing', None), self.callback('healthy', None)])
        self.callbacks.clear()
        self.call('onAnalysisGeneration', 'ANALYZER0', self.code, self.payload)
        self.assertEqual(self.callbacks, [self.callback('healthy', self.payload)])
        self.assertTrue(self.manager.isAttached(self.code, 'failing'))
        self.attach('failing')
        self.callbacks.clear()
        self.call('onAnalysisGeneration', 'ANALYZER0', self.code, {'OPENTIME': self.payload['OPENTIME'] + 60})
        self.assertEqual([item['account'] for item in self.callbacks], ['healthy'])
        self.ipc.messages.clear()
        self.callbacks.clear()
        self.restart('account_delivery_resumes_after_successful_reset')
        self.callbacks.clear()
        self.call('onAnalysisGeneration', 'ANALYZER0', self.code, self.payload)
        self.assertEqual([item['account'] for item in self.callbacks], ['failing', 'healthy'])

    def missingConfiguration(self, tradingStatus):
        removed = self.call('removeCurrencyAnalysis', 'MAIN', None, self.code)
        self.assertTrue(removed['result'], removed)
        self.configs.getConfiguration.return_value = None
        self.currencies[self.symbol]['info_server']['status'] = tradingStatus
        added = self.call('addCurrencyAnalysis', 'MAIN', None, self.symbol, self.code, 'CONFIG')
        self.assertTrue(added['result'], added)
        self.assertIsNone(self.analysis()['allocatedAnalyzer'])
        self.assertIsNone(self.analysis()['currencyAnalysisConfiguration'])
        self.configs.reset_mock()
        self.ipc.messages.clear()

    def configurationObservation(self, callback, *args):
        result, error = None, None
        try:
            result = callback(*args)
            if self.ipc.pending:
                self.deliver()
        except Exception as exception:
            error = {'type': type(exception).__name__, 'message': str(exception)}
        actual = self.snapshot(result, error)
        actual['configuration'] = deepcopy(self.analysis()['currencyAnalysisConfiguration'])
        actual['configurationAttachCalls'] = [call.kwargs for call in
            self.configs.attachCurrencyAnalysis.call_args_list]
        actual['configurationPRD'] = [message for message in actual['ipc']
            if message['kind'] == 'PRDEDIT' and message['targetProcess'] == 'GUI'
            and message['prdAddress'] == ['CURRENCYANALYSIS', self.code, 'currencyAnalysisConfiguration']]
        actual['allocationRequests'] = [message for message in actual['ipc']
            if message['kind'] == 'FAR' and message['functionID'] == 'addCurrencyAnalysis']
        return actual

    def test_late_configuration_while_waiting_trading(self):
        self.missingConfiguration('BREAK')
        self.assertEqual(self.analysis()['status'], 'WAITINGTRADING')
        self.configs.getConfiguration.return_value = deepcopy(self.config)
        bound = self.configurationObservation(self.manager.onNewCurrencyAnalysisConfiguration, 'CONFIG')
        self.assertEqual(bound['configuration'], self.config)
        self.assertEqual(bound['status'], 'WAITINGTRADING')
        self.assertIsNone(bound['owner'])
        self.ipc.messages.clear()
        self.configs.reset_mock()
        self.currencies[self.symbol]['info_server']['status'] = 'TRADING'
        trading = self.configurationObservation(self.manager.onCurrencyStatusUpdate, self.symbol, 'TRADING')
        self.assertEqual(trading['status'], 'WAITINGSTREAM')
        self.assertEqual(trading['owner'], 0)
        self.assertEqual(len(trading['allocationRequests']), 1)
        self.assertEqual(trading['allocationRequests'][0]['functionParams']['currencyAnalysisConfiguration'], self.config)
        actual = {'lateConfiguration': bound, 'subsequentTrading': trading}
        expected = deepcopy(actual)
        announcement = {'kind': 'PRDEDIT', 'targetProcess': 'GUI',
            'prdAddress': ['CURRENCYANALYSIS', self.code, 'currencyAnalysisConfiguration'],
            'prdContent': self.config}
        expected['lateConfiguration']['configurationPRD'] = [announcement]
        expected['lateConfiguration']['ipc'] = [announcement, {
            'kind': 'FAR', 'targetProcess': 'GUI', 'functionID': 'onCurrencyAnalysisUpdate',
            'functionParams': {'updateType': 'UPDATE_CURRENCYANALYSISCONFIGURATION',
                               'currencyAnalysisCode': self.code}, 'farrHandler': None}]
        self.emit('late_configuration_waiting_trading', {
            'initialCurrencyStatus': 'BREAK', 'initialConfiguration': None,
            'initialAnalysisStatus': 'WAITINGTRADING',
            'events': [{'onNewCurrencyAnalysisConfiguration': 'CONFIG', 'availableConfiguration': self.config},
                       {'onCurrencyStatusUpdate': [self.symbol, 'TRADING']}]}, expected, actual)

    def test_stale_new_configuration_event_after_removal(self):
        self.missingConfiguration('TRADING')
        self.assertEqual(self.analysis()['status'], 'CONFIGNOTFOUND')
        expected = self.configurationObservation(lambda: None)
        actual = self.configurationObservation(self.manager.onNewCurrencyAnalysisConfiguration, 'CONFIG')
        self.emit('stale_new_configuration_event_after_removal', {
            'initialCurrencyStatus': 'TRADING', 'initialAnalysisStatus': 'CONFIGNOTFOUND',
            'event': {'onNewCurrencyAnalysisConfiguration': 'CONFIG'},
            'configurationAtDelivery': None}, expected, actual)

    def test_real_account_reset_and_independent_delivery(self):
        from collections import deque
        from live.core.trading.accounts.account import Account
        accounts = []
        for index, previous in enumerate((None, deque([self.payload]))):
            account = Account.__new__(Account)
            position = {'currencyAnalysisCode': self.code, 'tradeStatus': True, '_linearizedAnalyses': previous}
            account._Account__positions = {self.symbol: position}
            account._Account__currencyAnalyses = self.manager
            self.manager.attachAccount(self.code, str(index), account.onAnalysisGeneration)
            accounts.append(position)
        self.restart('account_reset_real_callback')
        first, second = (position['_linearizedAnalyses'] for position in accounts)
        self.assertIsNot(first, second)
        self.assertEqual((first, second), (deque(), deque()))
        self.call('onAnalysisGeneration', 'ANALYZER0', self.code, self.payload)
        self.assertEqual((list(first), list(second)), ([self.payload], [self.payload]))

    def test_wrong_duplicate_and_overlapping_ack(self):
        self.call('onAnalysisGeneration', 'ANALYZER0', self.code, self.payload)
        self.ipc.handlers['restartCurrencyAnalysis']('MAIN', 20, self.code)
        handler, rid, command = self.ipc.pending[0]
        ack = {'result': True, 'generationID': command['functionParams']['generationID']}
        handler('ANALYZER1', rid, ack)
        handler('ANALYZER0', rid + 1, ack)
        self.assertNotIn(20, self.ipc.replies)
        self.ipc.handlers['removeCurrencyAnalysis']('MAIN', 21, self.code)
        self.assertFalse(self.ipc.replies[21]['result'])
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), [self.payload])
        done = []
        self.manager.rebalanceAnalyzers(done.append)
        self.assertFalse(done[0]['result'])
        self.deliver()
        handler('ANALYZER0', rid, ack)
        self.assertTrue(self.ipc.replies[20]['result'])
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), [])

    def test_lost_restart_ack_reconciles_on_next_request(self):
        self.ipc.handlers['restartCurrencyAnalysis']('MAIN', 50, self.code)
        handler, rid, command = self.ipc.pending.pop()
        ack = self.workerIPC.handlers[command['functionID']]('TRADEMANAGER', rid, **command['functionParams'])
        self.assertTrue(ack['result'])
        self.manager.processAnalyzerMoves()
        self.manager._CurrencyAnalyses__commands[self.code]['deadline'] = 0
        self.manager.processAnalyzerMoves()
        self.assertFalse(self.ipc.replies[50]['result'])
        handler('ANALYZER0', rid, ack)
        self.assertFalse(self.ipc.replies[50]['result'])
        self.assertFalse(self.ipc.pending)
        self.ipc.handlers['restartCurrencyAnalysis']('MAIN', 51, self.code)
        self.assertEqual(self.ipc.pending[0][2]['functionID'], 'getCurrencyAnalysisGeneration')
        self.deliver()
        self.assertNotIn(51, self.ipc.replies)
        self.assertEqual(self.ipc.pending[0][2]['functionID'], 'restartCurrencyAnalysis')
        self.deliver()
        self.assertTrue(self.ipc.replies[51]['result'])
        self.assertFalse(self.manager._CurrencyAnalyses__commands)

    def test_negative_ack_with_wrong_generation_keeps_results(self):
        self.call('onAnalysisGeneration', 'ANALYZER0', self.code, self.payload)
        self.ipc.handlers['restartCurrencyAnalysis']('MAIN', 52, self.code)
        handler, rid, command = self.ipc.pending.pop()
        handler('ANALYZER0', rid, {'result': True, 'generationID': command['functionParams']['generationID'] + 1})
        self.assertFalse(self.ipc.replies[52]['result'])
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), [self.payload])

    def test_failed_callback_logged_and_next_result_still_delivered(self):
        from live.core.market_analysis import currency_analyses
        self.attach('A01', fails = True)
        self.attach('B02')
        with patch.object(currency_analyses._LOGGER, 'error') as error:
            for i in range(2):
                self.call('onAnalysisGeneration', 'ANALYZER0', self.code, {'OPENTIME': 1700000040 + 60 * i})
        self.assertEqual(error.call_count, 2)
        for call in error.call_args_list:
            self.assertIn('A01', str(call))
            self.assertIn('diagnostic account failure', str(call))
        self.assertEqual([c['account'] for c in self.callbacks], ['A01', 'B02', 'A01', 'B02'])

    def test_rejected_restart_keeps_original_execution(self):
        self.call('onCurrencyAnalysisStatusUpdate', 'ANALYZER0', self.code, caWorker.STATUS_ANALYZING)
        self.call('onAnalysisGeneration', 'ANALYZER0', self.code, self.payload)
        old = self.generation
        self.attach('healthy')
        self.configs.getConfiguration.return_value = {'invalid': None}
        reply = self.call('restartCurrencyAnalysis', 'MAIN', None, self.code)
        self.assertFalse(reply['result'])
        self.assertEqual(self.generation, old)
        self.assertEqual(self.analysis()['status'], 'ANALYZING')
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), [self.payload])
        self.assertFalse(self.manager._CurrencyAnalyses__uncertainAnalyses)
        self.assertEqual(self.callbacks, [])
        self.call('onAnalysisGeneration', 'ANALYZER0', self.code, {'OPENTIME': 1700000100})
        self.assertEqual(len(self.callbacks), 1)

    def test_owner_exit_clears_ambiguous_command(self):
        self.ipc.handlers['restartCurrencyAnalysis']('MAIN', 56, self.code)
        self.manager.processAnalyzerMoves()
        self.manager._CurrencyAnalyses__commands[self.code]['deadline'] = 0
        self.manager.processAnalyzerMoves()
        self.assertIn(self.code, self.manager._CurrencyAnalyses__uncertainAnalyses)
        self.manager.setLiveAnalyzerNames(['ANALYZER1'])
        self.assertFalse(self.manager._CurrencyAnalyses__uncertainAnalyses)
        self.assertIsNone(self.analysis()['allocatedAnalyzer'])
        self.assertEqual(self.analysis()['status'], 'ERROR')

    def test_pending_remove_prevents_late_attachment(self):
        self.ipc.handlers['removeCurrencyAnalysis']('MAIN', 57, self.code)
        self.assertTrue(self.manager.exists(self.code))
        self.attach('late')
        self.assertFalse(self.manager.isAttached(self.code, 'late'))
        self.deliver()
        self.assertTrue(self.ipc.replies[57]['result'])
        self.assertFalse(self.manager.exists(self.code))

    def generate(self, *timestamps):
        rows = [{'OPENTIME': timestamp} for timestamp in timestamps]
        for row in rows:
            self.call('onAnalysisGeneration', 'ANALYZER0', self.code, row)
        return rows

    def realAccount(self, name, configurations = None):
        from live.core.trading.accounts.account import Account
        account = Account.__new__(Account)
        position = {'currencyAnalysisCode': None, 'tradeConfigurationCode': None,
                    'tradeStatus': True, '_linearizedAnalyses': None}
        account._Account__localID = name
        account._Account__positions = {self.symbol: position}
        account._Account__currencyAnalyses = self.manager
        account._Account__tradeConfigurations = Mock()
        configurations = configurations or {}
        account._Account__tradeConfigurations.getConfiguration.side_effect = lambda code: configurations.get(code)
        account._Account__tradeConfigurations_loaded = {}
        account._Account__tradeConfigurations_attached = {}
        return account, position

    def record(self):
        return self.manager._CurrencyAnalyses__currencyAnalyses[self.code]

    def test_history_retention_uses_maximum_account_count_and_dynamic_changes(self):
        self.manager.attachAccount(self.code, 'small', lambda **kwargs: None, initializationCount = 2)
        self.manager.attachAccount(self.code, 'large', lambda **kwargs: None, initializationCount = 4)
        rows = self.generate(60, 120, 60000, 90000, 180000, 900000)
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), rows[-4:])
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code, count = 2)), rows[-2:])
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code, count = 20)), rows[-4:])
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code, count = 0)), [])
        self.manager.updateAccountInitializationCount(self.code, 'large', 1)
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), rows[-2:])
        self.manager.updateAccountInitializationCount(self.code, 'small', 5)
        more = self.generate(1000000, 2000000, 3000000)
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), rows[-2:] + more)
        self.manager.detachAccount(self.code, 'small')
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), more[-1:])
        self.manager.detachAccount(self.code, 'large')
        self.assertEqual(self.record().initializationCount, 1440)
        self.assertEqual(self.record().accountInitializationCounts, {})
        self.manager.updateAccountInitializationCount(self.code, 'detached', 9000)
        self.assertEqual(self.record().initializationCount, 1440)
        self.assertNotIn('detached', self.record().accountInitializationCounts)

    def test_unattached_default_retains_latest_1440_results(self):
        rows = self.generate(*(60 * index for index in range(1, 1443)))
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), rows[-1440:])
        snapshot = self.manager.getLinearizedAnalysis(self.code)
        snapshot.clear()
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), rows[-1440:])
        self.manager.attachAccount(self.code, 'long-history', lambda **kwargs: None, initializationCount = 1500)
        rows = rows[-1440:] + self.generate(*(60 * index for index in range(1443, 1505)))
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), rows[-1500:])
        self.manager.detachAccount(self.code, 'long-history')
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), rows[-1440:])

    def test_real_accounts_receive_current_in_count_and_keep_live_queue(self):
        self.generate(60, 120, 90000, 180000)
        positions = []
        for name, count in (('large', 4), ('small', 2), ('zero', 0)):
            account, position = self.realAccount(name)
            position.update(currencyAnalysisCode = self.code, _analysisInitializationCount = count)
            self.manager.attachAccount(self.code, name, account.onAnalysisGeneration, initializationCount = count)
            positions.append(position)
        current = self.generate(900000)[0]
        large, small, zero = positions
        self.assertEqual(list(small['_linearizedAnalyses']), [{'OPENTIME': 180000}, current])
        self.assertEqual(list(large['_linearizedAnalyses']),
                         [{'OPENTIME': ts} for ts in (120, 90000, 180000, 900000)])
        self.assertEqual(list(zero['_linearizedAnalyses']), [current])
        expected = [list(position['_linearizedAnalyses']) for position in positions]
        # Duplicate manager events must neither consume history nor reach accounts twice.
        self.generate(900000)
        self.assertEqual([list(position['_linearizedAnalyses']) for position in positions], expected)
        live = self.generate(1000000, 1100000, 1200000, 1300000, 1400000)
        for position, initial in zip(positions, expected):
            self.assertEqual(list(position['_linearizedAnalyses']), initial + live)
            self.assertIsNone(position['_linearizedAnalyses'].maxlen)
        self.assertEqual(list(self.manager.getLinearizedAnalysis(self.code)), live[-4:])
        self.restart('counted_account_queues_reset')
        for position in positions:
            self.assertEqual(list(position['_linearizedAnalyses']), [])
        self.assertEqual(self.record().initializationCount, 4)
        fresh = self.generate(1500000)[0]
        for position in positions:
            self.assertEqual(list(position['_linearizedAnalyses']), [fresh])

    def test_real_account_starts_immediately_with_available_results(self):
        account, position = self.realAccount('short-history')
        position.update(currencyAnalysisCode = self.code, _analysisInitializationCount = 8)
        self.manager.attachAccount(self.code, 'short-history', account.onAnalysisGeneration, initializationCount = 8)
        rows = self.generate(60)
        self.assertEqual(list(position['_linearizedAnalyses']), rows)
        rows += self.generate(900000)
        self.assertEqual(list(position['_linearizedAnalyses']), rows)

    def test_real_account_registration_order_and_configuration_changes(self):
        from common.trade_strat import teffunctions
        configs = {'TWO': {'teff_functionType': 'COUNT_TWO'},
                   'FIVE': {'teff_functionType': 'COUNT_FIVE'},
                   'ZERO': {'teff_functionType': 'COUNT_ZERO'}}
        with patch.dict(teffunctions.TEFFUNCTIONS_INITIALIZATION_COUNTS,
                        {'COUNT_TWO': 2, 'COUNT_FIVE': 5, 'COUNT_ZERO': 0}):
            for order in ('analysis-first', 'configuration-first'):
                with self.subTest(order = order):
                    account, position = self.realAccount(order, configs)
                    registerCA = account._Account__registerPositionToCurrencyAnalysis
                    registerTC = account._Account__registerPositionTradeConfiguration
                    if order == 'analysis-first':
                        registerCA(self.symbol, self.code)
                        self.assertEqual(self.record().accountInitializationCounts[order], 1440)
                        registerTC(self.symbol, 'TWO')
                    else:
                        registerTC(self.symbol, 'TWO')
                        registerCA(self.symbol, self.code)
                    self.assertEqual(position['_analysisInitializationCount'], 2)
                    self.assertEqual(self.record().accountInitializationCounts[order], 2)
                    self.generate(60)
                    registerTC(self.symbol, 'FIVE')
                    self.assertIsNone(position['_linearizedAnalyses'])
                    self.assertEqual(self.record().accountInitializationCounts[order], 5)
                    registerTC(self.symbol, 'ZERO')
                    self.assertEqual(position['_analysisInitializationCount'], 0)
                    self.assertEqual(self.record().accountInitializationCounts[order], 0)
                    current = self.generate(120)[0]
                    self.assertEqual(list(position['_linearizedAnalyses']), [current])
                    account._Account__unregisterPositionTradeConfiguration(self.symbol)
                    self.assertEqual(self.record().accountInitializationCounts[order], 1440)
                    account._Account__unregisterPositionFromCurrencyAnalysis(self.symbol)
                    self.assertNotIn(order, self.record().accountInitializationCounts)
                    # Each order starts with a new generation, not duplicated timestamps.
                    self.ipc.messages.clear()
                    self.restart('registration_order_reset')
