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
