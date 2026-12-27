"""Offline observations through unchanged production account methods.

Run through tests/run_tests.py test_order_diagnostics. No live services or files
are opened; the shared offline fixture rejects network access.
"""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import test_master_trade_orders as master


class OrderDiagnosticTests(master.OfflineTests):
    @classmethod
    def setUpClass(cls):
        cls.accountClass = master.production_class(master.ACCOUNT_SOURCE, 'Account',
            order_formatting=SimpleNamespace(getFormattedOCRString=lambda **kwargs: 'OCR'))

    def fixture(self, enabled=True, details=False):
        account = master.account_fixture(self.accountClass, trade_status=True)
        account._Account__tradeConfigurations_loaded = {'OFFLINE_CONFIG': {
            'orderType': 'ADAPTIVE', 'strategyType': 'example_momentum'}}
        diagnostic = Mock()
        diagnostic.enabled.return_value = enabled
        diagnostic.option.return_value = details
        diagnostic.trace_id.side_effect = lambda *values: 'a'*24
        account._Account__diagnostics = diagnostic
        return account, diagnostic

    def order(self):
        return dict(clientOrderID='PRIVATE_ORDER', tradeConfigurationCode='OFFLINE_CONFIG',
                    logicSource='CLEAR', nAttempts=2, executedQuantity=3.0,
                    _configuredOrderType='ADAPTIVE',
                    orderParams={'type':'MARKET', 'quantity':5.0}, results=[])

    def test_route_maps_configured_mode_actual_type_source_and_stages_without_identity(self):
        account, diagnostic = self.fixture()
        for stage in ('request_create','response_create','request_cancel','response_cancel','fill'):
            account._Account__observeOrderRoute(self.order(), stage, 'observed')
            args, tags = diagnostic.observe.call_args
            self.assertEqual(args, ('order_route',))
            self.assertEqual(tags, dict(mode='ADAPTIVE',type='MARKET',code='CLEAR',stage=stage,result='observed'))
            self.assertNotIn('PRIVATE', str(tags))

    def test_detail_defaults_hide_quantity_and_raw_configuration_identity(self):
        account, diagnostic = self.fixture()
        order = self.order()
        before = deepcopy(order)
        account._Account__diagnosticDetail('order_detail', master.SYMBOL, 'fill', 'confirmed_execution',
            ocr=order, fillQuantity=1.0, cumulativeFilledQuantity=3.0, remainingQuantity=2.0)
        tags = diagnostic.evidence.call_args.kwargs
        for key in ('requestedQuantity','fillQuantity','cumulativeFilledQuantity','remainingQuantity',
                    'tradeConfigurationCode','currencyAnalysisCode'):
            self.assertNotIn(key, tags)
        self.assertIn('configurationTrace', tags)
        self.assertNotIn('PRIVATE_ORDER', str(tags))
        order.pop('_diagnosticTrace')
        self.assertEqual(order, before)

    def test_details_retain_exact_cumulative_fill_and_remaining_quantity_when_opted_in(self):
        account, diagnostic = self.fixture(details=True)
        account._Account__diagnosticDetail('order_detail', master.SYMBOL, 'fill', 'confirmed_execution',
            ocr=self.order(), fillQuantity=1.0, cumulativeFilledQuantity=3.0, remainingQuantity=2.0)
        tags = diagnostic.evidence.call_args.kwargs
        self.assertEqual((tags['requestedQuantity'],tags['fillQuantity'],
                          tags['cumulativeFilledQuantity'],tags['remainingQuantity']), (5.0,1.0,3.0,2.0))
        self.assertEqual(tags['tradeConfigurationCode'], 'OFFLINE_CONFIG')

    def test_disabled_and_failed_observers_do_not_change_order_dispatch(self):
        for enabled in (False, True):
            account, diagnostic = self.fixture(enabled=enabled)
            diagnostic.evidence.side_effect = RuntimeError('observer unavailable')
            # Existing metrics remain enabled-safe; isolate failure in the new observer.
            self.assertTrue(account._Account__orderCreationRequest_generate(
                master.SYMBOL, 'ENTRY', 'MARKET', 'BUY', 1, None, tradeHandlerID=42))
            requests = master.account_ipc(account).matching('createOrder')
            self.assertEqual(len(requests),1)
            self.assertEqual(requests[0]['functionParams']['orderParams']['type'],'MARKET')
            if not enabled:
                diagnostic.evidence.assert_not_called()

    def test_new_observers_fail_safely_at_every_dependency_and_without_configurations(self):
        for method in ('enabled','option','trace_id','evidence','observe'):
            account, diagnostic = self.fixture()
            getattr(diagnostic, method).side_effect = RuntimeError('observer unavailable')
            account._Account__observeOrderRoute(self.order(), 'fill', 'observed')
            account._Account__diagnosticDetail('order_detail', master.SYMBOL, 'fill', 'confirmed_execution', ocr=self.order())
        account, diagnostic = self.fixture()
        del account._Account__tradeConfigurations_loaded
        account._Account__captureOrderDiagnosticContext(self.order(), master.SYMBOL, 42)
        account._Account__tradeConfigurations_loaded = object()
        account._Account__captureOrderDiagnosticContext(self.order(), master.SYMBOL, 42)

    def test_configuration_and_decision_observations_keep_real_reason_and_hashed_identity(self):
        account, diagnostic = self.fixture()
        account._Account__diagnosticDetail('configuration_switch', master.SYMBOL, 'after', 'configuration_loaded')
        self.assertEqual(diagnostic.evidence.call_args.args, ('configuration_switch',))
        account._Account__diagnosticDetail('decision_detail', master.SYMBOL, 'skip', 'reduce_only', analysisTimestamp=1000)
        self.assertEqual(diagnostic.evidence.call_args.kwargs['reason'], 'reduce_only')
        self.assertEqual(diagnostic.evidence.call_args.kwargs['analysisTimestamp'], 1000)


    def test_unconfigured_registration_emits_no_switch_but_keeps_normal_processing(self):
        account, diagnostic = self.fixture()
        position = account._Account__positions[master.SYMBOL]
        position['tradeConfigurationCode'] = None
        account._Account__tradeConfigurations = Mock()
        account._Account__tradeConfigurations_attached = {}
        account._Account__loadTradeConfiguration = Mock(return_value=False)
        account._Account__updatePositionAnalysisHistorySize = Mock()
        account._Account__registerPositionTradeConfiguration(master.SYMBOL, None)
        diagnostic.evidence.assert_not_called()
        account._Account__unregisterPositionTradeConfiguration.assert_called_once_with(
            symbol=master.SYMBOL, updateAnalysisHistorySize=False)
        account._Account__loadTradeConfiguration.assert_called_once_with(tradeConfigurationCode=None)
        account._Account__updatePositionAnalysisHistorySize.assert_called_once_with(master.SYMBOL, True)
        self.assertIsNone(position['tradeConfigurationCode'])
        self.assertIsNone(position['_linearizedAnalyses'])

    def test_real_configuration_lifecycle_records_load_change_reload_clear_and_failure(self):
        cases = ((None,'NEW',True,'configuration_loaded'),
                 ('OLD','NEW',True,'configuration_changed'),
                 ('NEW','NEW',True,'configuration_reloaded'),
                 ('OLD',None,False,'configuration_cleared'),
                 (None,'MISSING',False,'configuration_unavailable'),
                 ('OLD','MISSING',False,'configuration_unavailable'))
        for previous, requested, loaded, expected in cases:
            with self.subTest(previous=previous,requested=requested,loaded=loaded):
                account, diagnostic = self.fixture()
                position = account._Account__positions[master.SYMBOL]
                position['tradeConfigurationCode'] = previous
                account._Account__tradeConfigurations = Mock()
                account._Account__tradeConfigurations_attached = {requested:set()}
                account._Account__loadTradeConfiguration = Mock(return_value=loaded)
                account._Account__updatePositionAnalysisHistorySize = Mock()
                account._Account__registerPositionTradeConfiguration(master.SYMBOL, requested)
                events = [call.kwargs for call in diagnostic.evidence.call_args_list]
                self.assertEqual([(row['stage'],row['reason']) for row in events],
                    [('before','configuration_requested'),('after',expected)])
                self.assertEqual(position['tradeConfigurationCode'],requested)
                account._Account__loadTradeConfiguration.assert_called_once_with(tradeConfigurationCode=requested)
                self.assertEqual(account._Account__tradeConfigurations.attachAccount.call_count,int(loaded))
                account._Account__updatePositionAnalysisHistorySize.assert_called_once_with(master.SYMBOL, True)


    def test_status_exposes_actual_tradability_gates_and_setting_matches_without_mutation(self):
        account, diagnostic = self.fixture()
        position = account._Account__positions[master.SYMBOL]
        configuration = account._Account__tradeConfigurations_loaded['OFFLINE_CONFIG']
        configuration.update(isolated=False, leverage=2)
        position.update(tradable=True, isolated=False, leverage=2,
                        _tradabilityTests=dict(currencyAnalysis=True,tradeConfiguration=True,openOrder=True))
        fields = ('tradable','currencyAnalysisReady','tradeConfigurationReady',
                  'openOrderReady','marginModeMatches','leverageMatches')
        cases = ((None,None), ('currencyAnalysis','currencyAnalysisReady'),
                 ('tradeConfiguration','tradeConfigurationReady'), ('openOrder','openOrderReady'))
        for gate, expectedFalse in cases:
            with self.subTest(gate=gate):
                position['_tradabilityTests'] = dict(currencyAnalysis=True,tradeConfiguration=True,openOrder=True)
                if gate is not None:
                    position['_tradabilityTests'][gate] = False
                before = deepcopy(position)
                row = account.getDiagnosticStatus(symbols=[master.SYMBOL])['positions'][master.SYMBOL]
                for field in fields:
                    self.assertIs(type(row[field]),bool)
                    self.assertEqual(row[field],field != expectedFalse)
                self.assertEqual(position,before)
        position.update(isolated=True,leverage=3,tradable=False)
        row = account.getDiagnosticStatus(symbols=[master.SYMBOL])['positions'][master.SYMBOL]
        self.assertFalse(row['marginModeMatches'])
        self.assertFalse(row['leverageMatches'])
        self.assertFalse(row['tradable'])
        self.assertTrue(row['currencyAnalysisReady'])
        self.assertTrue(row['tradeConfigurationReady'])
        self.assertFalse(row['openOrderReady'])

    def test_status_missing_configuration_and_gate_observations_are_false_booleans(self):
        account, diagnostic = self.fixture()
        position = account._Account__positions[master.SYMBOL]
        position.pop('tradable',None)
        position.pop('_tradabilityTests',None)
        position.update(isolated=None,leverage=None)
        account._Account__tradeConfigurations_loaded = {}
        before = deepcopy(position)
        row = account.getDiagnosticStatus(symbols=[master.SYMBOL])['positions'][master.SYMBOL]
        for field in ('tradable','currencyAnalysisReady','tradeConfigurationReady',
                      'openOrderReady','marginModeMatches','leverageMatches'):
            self.assertIs(row[field],False)
        self.assertEqual(position,before)
