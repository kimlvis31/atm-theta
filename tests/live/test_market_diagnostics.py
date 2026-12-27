"""Offline safeguards and diagnostic hooks; run only through tests/run_tests.py."""
from contextlib import ExitStack
from datetime import datetime, timezone
from email.utils import format_datetime
import unittest
from unittest.mock import Mock, patch

import test_live_multisymbol_http as checkpoints


class MarketDiagnosticsCheckpoint(unittest.TestCase):
    def test_general_status_batches_all_rows_and_observer_failure_is_isolated(self):
        from live.core.trading import trade_manager
        manager = trade_manager.TradeManager.__new__(trade_manager.TradeManager)
        analysis = {'code': 'GENERAL', 'symbol': 'BTCUSDT', 'nna': [], 'chronologicalStatus': 'empty'}
        analyses = Mock(getDiagnosticStatus=Mock(return_value=[dict(analysis, code='GENERAL'+str(i)) for i in range(51)]))
        accounts = Mock(getDiagnosticStatus=Mock(return_value={'accounts': [{'worker': 'ahash'+str(i)} for i in range(51)]}))
        manager._TradeManager__currencyAnalyses = analyses
        manager._TradeManager__accounts = accounts
        manager._TradeManager__tradeConfigurations = Mock(getCodes=Mock(return_value=[]))
        with patch.object(trade_manager.diagnostics, 'enabled', return_value=True), \
             patch.object(trade_manager.diagnostics, 'status') as status, \
             patch.object(trade_manager.diagnostics, 'trace_id', return_value='snapshot'), \
             patch.object(trade_manager.time, 'monotonic', return_value=1):
            manager._TradeManager__processDiagnosticStatus()
            manager._TradeManager__processDiagnosticStatus()
        self.assertEqual(status.call_count, 4)
        for name in ('analyses', 'accounts'):
            calls = [call for call in status.call_args_list if call.args[0] == name]
            self.assertEqual([len(call.args[1]) for call in calls], [50, 1])
            self.assertEqual([call.kwargs['batch'] for call in calls], [0, 1])
            self.assertTrue(all(call.kwargs['batches'] == 2 and call.kwargs['totalRows'] == 51 for call in calls))
        accounts.getDiagnosticStatus.assert_called_once_with(periodic=True)
        with patch.object(trade_manager.diagnostics, 'enabled', side_effect=RuntimeError('private failure')), \
             patch.object(trade_manager.diagnostics, 'observe') as observe:
            manager._TradeManager__processDiagnosticStatus()
        observe.assert_called_once_with('status_errors', stage='trade_manager', reason='RuntimeError')

    def test_general_read_only_status_separates_account_and_analysis_filters(self):
        from live.core.trading import trade_manager
        manager = trade_manager.TradeManager.__new__(trade_manager.TradeManager)
        manager._TradeManager__accounts = Mock(getDiagnosticStatus=Mock(return_value={'accounts': []}))
        manager._TradeManager__currencyAnalyses = Mock(getDiagnosticStatus=Mock(return_value=[]))
        manager._TradeManager__tradeConfigurations = Mock(getCodes=Mock(return_value=[]))
        get = manager._TradeManager__far_getLiveDiagnosticStatus
        self.assertFalse(get('live-gui/GUI')['result'])
        self.assertTrue(get('MAIN', accountCode='PRIVATE_ACCOUNT', analysisCode='GENERAL', symbols=['BTCUSDT'])['result'])
        manager._TradeManager__accounts.getDiagnosticStatus.assert_called_once_with(code='PRIVATE_ACCOUNT', symbols=['BTCUSDT'])
        manager._TradeManager__currencyAnalyses.getDiagnosticStatus.assert_called_once_with(
            symbols=['BTCUSDT'], code='GENERAL', strategyInputs={})

    def api(self):
        from live.core.exchange import binance_api
        api, _, _ = checkpoints.FirstOpen1122Checkpoint().api(binance_api)
        return binance_api, api

    def clock(self, module, now):
        stack = ExitStack()
        stack.enter_context(patch.object(module.time, 'time', return_value=now))
        stack.enter_context(patch.object(module.time, 'time_ns', return_value=int(now*10**9)))
        return stack

    def test_both_invalid_symbol_codes_defer_only_failed_symbol_for_one_hour(self):
        for code in (-1121, -1122):
            with self.subTest(code=code):
                module, api = self.api()
                failed = Mock(side_effect=checkpoints.FirstOpen1122Checkpoint().error(code))
                other = Mock(return_value=[])
                call = api._BinanceAPIManager__callREST
                with self.clock(module, 1000):
                    with self.assertRaises(module.binance.exceptions.BinanceAPIException):
                        call(failed, _stage='depth', _market=True, symbol='OLDUSDT')
                    self.assertFalse(api._BinanceAPIManager__binance_fetchBlock)
                    with self.assertRaises(module._RESTCooldownError):
                        call(failed, _stage='metric', _market=True, symbol='OLDUSDT')
                    self.assertEqual(call(other, _stage='metric', _market=True, symbol='NORMALUSDT'), [])
                    self.assertEqual(api._BinanceAPIManager__invalidSymbolCooldowns['OLDUSDT'], 4600)
                failed.assert_called_once()
                other.assert_called_once()

    def test_symbol_wait_expiry_is_not_recovery_until_real_success(self):
        module, api = self.api()
        api._BinanceAPIManager__invalidSymbolCooldowns = {'OLDUSDT': 1000}
        api._BinanceAPIManager__invalidSymbolDiagnosticPending = {'OLDUSDT'}
        with self.clock(module, 1001), patch.object(module, '_incident') as incident:
            self.assertFalse(api._BinanceAPIManager__marketRESTBlocked('OLDUSDT'))
            incident.assert_not_called()
            api._BinanceAPIManager__callREST(Mock(return_value=[]), _stage='depth', _market=True, symbol='OLDUSDT')
            self.assertIn(unittest.mock.call('market_invalid_symbol', recovered=True, symbol='OLDUSDT'), incident.call_args_list)

    def test_rate_limits_override_invalid_symbol_and_pause_account_order_cancel(self):
        for status, minimum in ((418, 900), (429, 120)):
            with self.subTest(status=status):
                module, api = self.api()
                error = checkpoints.FirstOpen1122Checkpoint().error(-1121, status)
                with self.clock(module, 1000), patch.object(module.time, 'sleep') as sleep:
                    self.assertFalse(api._BinanceAPIManager__applyRESTError(error, 'OLDUSDT'))
                    self.assertTrue(api._BinanceAPIManager__binance_fetchBlock)
                    self.assertEqual(api._BinanceAPIManager__binance_fetchRetryAfter, 1000+minimum)
                    for stage in ('futures_account', 'futures_create_order', 'futures_cancel_order'):
                        function = Mock()
                        with self.assertRaises(module._RESTCooldownError):
                            api._BinanceAPIManager__callREST(function, _stage=stage)
                        function.assert_not_called()
                    sleep.assert_not_called()

    def test_retry_after_seconds_date_case_and_latest_deadline(self):
        module, api = self.api()
        apply = api._BinanceAPIManager__applyMetricRetryAfter
        with self.clock(module, 1000):
            apply({'retry-after': '20'}, 400)
            self.assertEqual(api._BinanceAPIManager__binance_fetchRetryAfter, 1020)
            apply({'Retry-After': format_datetime(datetime.fromtimestamp(1100, timezone.utc), usegmt=True)}, 503)
            self.assertEqual(api._BinanceAPIManager__binance_fetchRetryAfter, 1100)
            apply({'Retry-After': '1'}, 429)
            self.assertEqual(api._BinanceAPIManager__binance_fetchRetryAfter, 1100)

    def test_malformed_headers_preserve_limit_protection(self):
        for value in (None, '', 'nan', 'inf', '-1', 'bad-date'):
            with self.subTest(value=value):
                module, api = self.api()
                with self.clock(module, 1000):
                    api._BinanceAPIManager__applyMetricRetryAfter({'Retry-After': value}, 429)
                    self.assertEqual(api._BinanceAPIManager__binance_fetchRetryAfter, 1120)
                    api._BinanceAPIManager__applyMetricRetryAfter({'Retry-After': value}, 500)
                    self.assertEqual(api._BinanceAPIManager__binance_fetchRetryAfter, 1120)

    def test_returned_http_error_records_sanitized_status_and_common_pause(self):
        import requests
        module, api = self.api()
        response = requests.Response()
        response.status_code = 503
        response.headers['Retry-After'] = '25'
        response._content = b'private-body-marker'
        observer = Mock()
        with self.clock(module, 1000), patch.object(module, '_diagnostic', observer):
            self.assertIs(api._BinanceAPIManager__callREST(Mock(return_value=response), _stage='vision'), response)
            self.assertEqual(api._BinanceAPIManager__binance_fetchRetryAfter, 1025)
        self.assertIn(unittest.mock.call('api_errors', stage='vision', code=503), observer.call_args_list)
        self.assertIn(unittest.mock.call('api_rest_operation_attempts', stage='vision'), observer.call_args_list)
        self.assertNotIn('private-body-marker', repr(observer.call_args_list))

    def test_nonlimit_order_rejection_does_not_block_market_or_replay(self):
        module, api = self.api()
        function = Mock(side_effect=checkpoints.FirstOpen1122Checkpoint().error(-5022))
        with self.assertRaises(module.binance.exceptions.BinanceAPIException):
            api._BinanceAPIManager__callREST(function, _stage='futures_create_order')
        function.assert_called_once()
        self.assertFalse(api._BinanceAPIManager__binance_fetchBlock)

    def test_diagnostic_failure_cannot_change_rest_result(self):
        module, api = self.api()
        result = {'safe': True}
        with patch.object(module.diagnostics, 'enabled', side_effect=RuntimeError('observer failed')):
            self.assertIs(api._BinanceAPIManager__callREST(Mock(return_value=result), _stage='account'), result)

    def test_generic_stream_sample_obeys_common_diagnostic_setting_for_every_analyzer(self):
        module, _ = self.api()
        symbol, opened = 'NORMALUSDT', 120
        phase = opened//60
        params = {'symbol': symbol, 'aggTrade': (opened, opened+59)}
        generic = {'subscriber': 'ANALYZER_GENERIC', 'paperTiming': False}
        with patch.object(module.diagnostics, 'enabled', return_value=False):
            self.assertIs(module._sampledStreamParams(params, generic, symbol, opened, phase, 'aggTrade'), params)
            legacy = module._sampledStreamParams(params, dict(generic, paperTiming=True), symbol, opened, phase, 'aggTrade')
            self.assertIs(legacy, params)
        with patch.object(module.diagnostics, 'enabled', return_value=True), patch.object(module.diagnostics, 'observe') as observe, \
             patch.object(module.diagnostics, 'trace_id') as trace:
            sampled = module._sampledStreamParams(params, generic, symbol, opened, phase, 'aggTrade')
            self.assertEqual(set(sampled), set(params)|{'apiSent_ns'})
            observe.assert_not_called()
            trace.assert_not_called()
            self.assertIs(module._sampledStreamParams(params, generic, symbol, opened+60, phase, 'aggTrade'), params)
            self.assertIs(module._sampledStreamParams(params, {'subscriber': 'TRADEMANAGER'}, symbol, opened, phase, 'aggTrade'), params)
            observe.assert_not_called()

    def test_db_eof_diagnostic_excludes_connection_text_and_survives_observer_error(self):
        from common.market_data import reader
        with patch.object(reader.diagnostics, 'enabled', return_value=True), patch.object(reader.diagnostics, 'observe') as observe:
            reader._storageError(RuntimeError('SSL SYSCALL EOF private-credential-marker'), 'read')
            observe.assert_called_once_with('market_db_errors', 1, stage='read', reason='eof')
            self.assertNotIn('private-credential-marker', repr(observe.call_args_list))
        with patch.object(reader.diagnostics, 'enabled', side_effect=RuntimeError('observer failed')):
            reader._storageError(RuntimeError('EOF'), 'read')

    def test_db_read_instrumentation_preserves_result_and_connection_return(self):
        from common.market_data import reader
        connection, cursor = Mock(), Mock()
        pool = Mock()
        pool.getconn.return_value = connection
        connection.cursor.return_value = cursor
        cursor.fetchall.return_value = [(1, 2)]
        metadata = {'NORMALUSDT': {'klines_availableRanges': [[0, 100]]}}
        formatter = Mock(return_value=[('unchanged',)])
        with patch.object(reader.diagnostics, 'enabled', return_value=False):
            result = reader.fetchMarketData(pool, metadata, 'NORMALUSDT', 'kline', (1, 2), rowFormatter=formatter)
        self.assertEqual(result, {'result': 'SDF', 'data': [('unchanged',)], 'fetchRange': (1, 2)})
        formatter.assert_called_once_with([(1, 2)], 'kline', (1, 2))
        cursor.close.assert_called_once()
        connection.rollback.assert_called_once()
        pool.putconn.assert_called_once_with(connection)

    def test_committed_input_rows_and_dml_actions_have_separate_units_without_kips(self):
        from common.market_data import reader
        from live.core.market_data import market
        worker = market.Worker.__new__(market.Worker)
        worker._Worker__diagnosticDMLRows = {}
        worker._Worker__recordStorageDML('kline', 2)
        worker._Worker__recordStorageDML('kline', 3)
        with patch.object(reader.diagnostics, 'enabled', return_value=True), patch.object(reader.diagnostics, 'observe') as observe, \
             patch.object(market.time, 'perf_counter', return_value=2):
            worker._Worker__reportStorageCommit('fetch', {'kline': [(), ()]}, 0)
        records = {call.args[0]: call.args[1] for call in observe.call_args_list}
        self.assertEqual(records['market_db_committed_input_rows'], 2)
        self.assertEqual(records['market_db_committed_input_rows_per_s'], 1)
        self.assertEqual(records['market_db_committed_input_krows_per_s'], .001)
        self.assertEqual(records['market_db_dml_rows_affected'], 5)
        self.assertEqual(records['market_db_dml_rows_per_s'], 2.5)
        self.assertFalse(any('kips' in name.lower() for name in records))
        worker._Worker__recordStorageDML('kline', -1)
        self.assertIsNone(worker._Worker__diagnosticDMLRows['kline'])

    def test_stream_counts_flush_once_without_creating_preparation_traces(self):
        module, api = self.api()
        api._BinanceAPIManager__diagnosticStreamMode = True
        with patch.object(module.diagnostics, 'enabled', return_value=True), \
             patch.object(module.diagnostics, 'observe') as observe, \
             patch.object(module.diagnostics, 'observe_many') as batch, \
             patch.object(module.diagnostics, 'trace_id') as trace:
            for _ in range(50):
                api._BinanceAPIManager__streamDiagnosticCount('market_provisional_close_prepared', 'aggTrade')
            observe.assert_not_called()
            batch.assert_not_called()
            api._BinanceAPIManager__flushStreamDiagnostics(100)
            batch.assert_called_once_with(('market_provisional_close_prepared',), (50,), stage='aggTrade')
            api._BinanceAPIManager__flushStreamDiagnostics(200)
            self.assertEqual(batch.call_count, 1)
            trace.assert_not_called()
