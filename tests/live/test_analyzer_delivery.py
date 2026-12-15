"""Opt-in delivery diagnostics against original handlers; no processes or real I/O.

DELIVERY records compare desired behavior with observations. A unittest pass means
the controls held and evidence was collected; inspect match for product mismatches.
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

    def addFARHandler(self, functionID, handler, **kwargs):
        self.handlers[functionID] = handler

    def sendFAR(self, **kwargs):
        self.messages.append({'kind': 'FAR', **deepcopy(kwargs)})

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
        for boundary in (patch('builtins.open', mock_open(read_data = '{}')),
                         patch.object(Path, 'mkdir')):
            boundary.start()
            self.addCleanup(boundary.stop)
        self.ipc = RecordingIPC()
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
        return self.ipc.handlers[functionID](*args)

    def analysis(self):
        return self.manager._CurrencyAnalyses__currencyAnalyses[self.code]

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
        # A false match is deliberately retained as a diagnostic finding.
        print('DELIVERY ' + json.dumps({'case': case, 'input': inputs,
            'expected': expected, 'actual': actual, 'match': expected == actual},
            ensure_ascii = True, allow_nan = False), flush = True)

    def callback(self, account, payload):
        return {'account': account, 'currencyAnalysisCode': self.code,
                'symbol': self.symbol, 'linearizedAnalysis': payload}

    def restartResult(self):
        return {'result': True, 'responseOn': 'RESTARTCURRENCYANALYSIS',
                'currencyAnalysisCode': self.code,
                'message': f"Currency Analysis '{self.code}' Successfully Restarted!"}

    def restartMessages(self):
        return json.loads(json.dumps([
            {'kind': 'FAR', 'targetProcess': 'ANALYZER0', 'functionID': 'restartCurrencyAnalysis',
             'functionParams': {'currencyAnalysisCode': self.code,
                                'currencyAnalysisConfiguration': self.config}, 'farrHandler': None},
            {'kind': 'PRDEDIT', 'targetProcess': 'GUI',
             'prdAddress': ('CURRENCYANALYSIS', self.code, 'currencyAnalysisConfiguration'),
             'prdContent': self.config},
            {'kind': 'FAR', 'targetProcess': 'GUI', 'functionID': 'onCurrencyAnalysisUpdate',
             'functionParams': {'updateType': 'UPDATE_CURRENCYANALYSISCONFIGURATION',
                                'currencyAnalysisCode': self.code}, 'farrHandler': None}]))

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
        expected = self.snapshot(self.restartResult())
        expected.update(callbacks = [self.callback('healthy', None)], ipc = self.restartMessages())
        actual = self.observe('restartCurrencyAnalysis', 'MAIN', None, self.code)
        self.emit('restart_dispatch_control', {'requester': 'MAIN', 'code': self.code}, expected, actual)
        self.assertEqual(expected, actual)
        self.callbacks.clear()
        self.ipc.messages.clear()
        self.lateMessages('after_restart')

    def test_late_delivery_after_delete_and_code_reuse(self):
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
        self.lateMessages('after_delete_reuse')

    def lateMessages(self, lifecycle):
        inputs = {'lifecycle': lifecycle, 'requester': 'ANALYZER0', 'code': self.code,
                  'queuedBeforeLifecycle': True}
        for functionID, value in (('onAnalysisGeneration', self.payload),
                                  ('onCurrencyAnalysisStatusUpdate', caWorker.STATUS_ERROR)):
            self.ipc.messages.clear()
            self.callbacks.clear()
            expected = self.snapshot()
            actual = self.observe(functionID, 'ANALYZER0', self.code, deepcopy(value))
            if hasattr(self, 'lifecycle'):
                expected['lifecycle'] = deepcopy(self.lifecycle)
                actual['lifecycle'] = deepcopy(self.lifecycle)
            self.emit(lifecycle + '_' + functionID,
                      {**inputs, 'functionID': functionID, 'payload': value}, expected, actual)

    def test_restart_when_worker_has_no_analysis(self):
        receiverIPC = RecordingIPC()
        receiver = Analyzer(str(Path(__file__).resolve().parents[2]), receiverIPC, 0)
        self.assertEqual(receiver._Analyzer__currencyAnalysis, {})
        actual = self.observe('restartCurrencyAnalysis', 'MAIN', None, self.code)
        command = next(message for message in self.ipc.messages
                       if message.get('functionID') == 'restartCurrencyAnalysis')
        receiverReturn = receiverIPC.handlers[command['functionID']](
            'TRADEMANAGER', **command['functionParams'])
        actual.update(receiverReturn = receiverReturn, receiverIPC = receiverIPC.messages,
                      receiverHasAnalysis = self.code in receiver._Analyzer__currencyAnalysis)
        expected = deepcopy(actual)
        # Compare the success claim, without inventing a receiver error contract.
        expected['return']['result'] = False
        self.emit('restart_missing_worker_analysis', {'requester': 'MAIN', 'code': self.code,
            'receiverInitialCodes': [], 'command': command}, expected, actual)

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
        expected = self.snapshot(self.restartResult())
        expected.update(lastReceived = None, data = {}, timestamps = [],
            callbacks = [self.callback('failing', None), self.callback('healthy', None)],
            ipc = self.restartMessages())
        actual = self.observe('restartCurrencyAnalysis', 'MAIN', None, self.code)
        self.emit('account_failure_restart', {'requester': 'MAIN', 'code': self.code,
            'seedResult': self.payload, 'accountOrder': ['failing', 'healthy'],
            'failingRaises': 'RuntimeError'}, expected, actual)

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
        expected['lateConfiguration']['ipc'] = [announcement]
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
