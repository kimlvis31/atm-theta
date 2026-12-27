"""Deterministic, offline pipeline diagnostics; tests/run_tests.py entry only."""
from collections import deque
import queue
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import test_live_analysis_latency as latency
from common.comm import ipc, ipc_socket
from live.core.market_analysis import analyzer, currency_analysis
from live.core import paper_timing
from live.core.trading.accounts.account import Account


class PipelineDiagnosticsCheckpoint(unittest.TestCase):
    def test_common_omission_evidence_keeps_prices_and_opaque_account(self):
        with patch.object(paper_timing.diagnostics, 'enabled', return_value=True), \
             patch.object(paper_timing.diagnostics, 'observe') as observe, \
             patch.object(paper_timing.diagnostics, 'evidence') as evidence:
            paper_timing.skip('private-real-account', 'BTCUSDT', 123, 'expired_price',
                              currentPrice=102, closePrice=100, deviation=.02, delay_ms=1500)
            tags = evidence.call_args.kwargs
            self.assertEqual(tags['currentPrice'], 102)
            self.assertEqual(tags['closePrice'], 100)
            self.assertEqual(tags['openTime'], 123)
            self.assertEqual(tags['delay_ms'], 1500)
            self.assertTrue(tags['worker'].startswith('a'))
            self.assertNotIn('private-real-account', repr(observe.call_args_list)+repr(evidence.call_args_list))

    def test_event_driven_account_round_has_valid_phases_without_timer_wait(self):
        row = ('BTCUSDT', 123, 1, True, None, 3)
        state = {'deadline': 2, 'started': 2, 'snapshot': 2, 'update': 4, 'handling': 5,
                 'legacy': False, 'timer': False, 'rows': []}
        with patch.object(paper_timing.diagnostics, 'enabled', return_value=True), \
             patch.object(paper_timing.diagnostics, 'observe_many') as observe, \
             patch.object(paper_timing.diagnostics, 'evidence') as evidence:
            paper_timing.decision((row, state, 6, 'real-account'), 7, 8)
            names = [name for call in observe.call_args_list for name in call.args[0]]
            self.assertIn('tm_to_decision_ms', names)
            self.assertIn('account_handling_to_pop_ms', names)
            self.assertNotIn('account_timer_wait_ms', names)
            self.assertNotIn('account_timer_late_ms', names)
            evidence.assert_not_called()

    def test_general_evaluation_getter_is_a_copy_and_paper_guard_remains(self):
        account = Account.__new__(Account)
        account._Account__localID = 'GENERAL_ACCOUNT'
        account._Account__accountType = 'ACTUAL'
        account._Account__strategyEvaluations = {'BTCUSDT': {'timestamp': 1, 'expired': False}}
        row = account.getStrategyEvaluation('BTCUSDT')
        row['timestamp'] = 999
        self.assertEqual(account.getStrategyEvaluation('BTCUSDT')['timestamp'], 1)
        self.assertIsNone(account.getPaperStrategyEvaluation('BTCUSDT'))

    def test_periodic_status_excludes_only_idle_unconfigured_symbols(self):
        account = Account.__new__(Account)
        account._Account__localID = 'private-account'
        account._Account__accountType = 'ACTUAL'
        account._Account__tradeStatus = False
        account._Account__diagnostics = paper_timing.diagnostics
        account._Account__tradeConfigurations_loaded = {'TC': {'strategyType': 'strategy'}}
        account._Account__positions = {
            'IDLEUSDT': {'tradeStatus': False, 'quantity': 0},
            'BTCUSDT': {'tradeStatus': False, 'quantity': 0, 'tradeConfigurationCode': 'TC'},
            'ETHUSDT': {'tradeStatus': False, 'quantity': 1},
            'XRPUSDT': {'tradeStatus': False, 'quantity': 0, '_uncertainOrder': {}},
        }
        originalKeys = {symbol: set(row) for symbol, row in account._Account__positions.items()}
        rpc = account.getDiagnosticStatus()
        periodic = account.getDiagnosticStatus(periodic=True)
        self.assertEqual(len(rpc['positions']), 4)
        self.assertEqual(set(periodic['positions']), {'BTCUSDT', 'ETHUSDT', 'XRPUSDT'})
        self.assertEqual(periodic['totalSymbolCount'], 4)
        self.assertEqual(periodic['unconfiguredSymbolCount'], 1)
        self.assertNotIn('private-account', repr(periodic))
        self.assertEqual(originalKeys, {symbol: set(row) for symbol, row in account._Account__positions.items()})

    def test_generic_analysis_routing_includes_timing_only_when_enabled(self):
        worker = analyzer.Analyzer.__new__(analyzer.Analyzer)
        analysis = Mock()
        worker._Analyzer__currencyAnalysis = {'GENERAL_ANALYSIS': analysis}
        worker._Analyzer__marketDataSubscription = {'BTCUSDT': {'GENERAL_ANALYSIS'}}
        targets = (('Kline', 'kline'), ('Depth', 'depth'), ('AggTrade', 'aggTrade'), ('Metric', 'metric'))
        for enabled in (False, True):
            with patch.object(currency_analysis.diagnostics, 'enabled', return_value=enabled):
                for suffix, target in targets:
                    analysis.reset_mock()
                    getattr(worker, '_Analyzer__far_on'+suffix+'StreamReceival')('BINANCEAPI', 'BTCUSDT', (), apiSent_ns=1)
                    params = analysis.onDataStreamReceival.call_args.kwargs
                    self.assertEqual(params['target'], target)
                    self.assertEqual('apiSent_ns' in params, enabled)
        analysis.reset_mock()
        worker._Analyzer__far_onKlineStreamReceival('UNAUTHORIZED', 'BTCUSDT', (), apiSent_ns=1)
        analysis.onDataStreamReceival.assert_not_called()

    def test_general_analysis_receives_sampled_data_generates_and_dispatches_same_trace(self):
        with patch.object(currency_analysis.diagnostics, 'enabled', return_value=True), \
             patch.object(currency_analysis.diagnostics, 'observe') as observe, \
             patch.object(currency_analysis.diagnostics, 'observe_many') as observe_many:
            item, output = latency.ready(currency_analysis, 'GENERAL_ANALYSIS')
            opened = 1767225600+item._CurrencyAnalysis__paperTimingPhase*60
            for target, row in latency.rows(opened).items():
                item.onDataStreamReceival(target, row, apiSent_ns=time.perf_counter_ns())
            item.process(False)
            self.assertEqual(len(output.outputs), 1)
            payload = output.outputs[0]
            self.assertEqual(set(payload['paperTiming']['samples']), set(latency.TARGETS))
            self.assertNotIn('paperTiming', payload['linearizedAnalysis'])
            manager = latency.receiver(latency.currency_analyses, 'GENERAL_ANALYSIS')
            manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', **payload)
            trace = currency_analysis.diagnostics.trace_id('BTCUSDT', opened, 'GENERAL_ANALYSIS')
            observed = [(call.args[0], call.kwargs.get('trace')) for call in observe.call_args_list]
            observed.extend((name, call.kwargs.get('trace')) for call in observe_many.call_args_list for name in call.args[0])
            for name in ('analysis_tm_received', 'analyzer_to_tm_ms', 'analysis_generation_ms',
                         'kline_api_to_analyzer_ms', 'depth_api_to_analyzer_ms',
                         'aggtrade_api_to_analyzer_ms', 'metric_api_to_analyzer_ms',
                         'kline_stream_to_tm_ms', 'depth_stream_to_tm_ms',
                         'aggtrade_stream_to_tm_ms', 'metric_stream_to_tm_ms'):
                self.assertIn((name, trace), observed)
            self.assertFalse(any(call.args[0] == 'analysis_dispatch_attempts' for call in observe.call_args_list))
            item.dispose()
            attempts = [call.args[1] for call in observe.call_args_list if call.args[0] == 'analysis_dispatch_attempts']
            self.assertEqual(attempts, [1])

    def test_off_preserves_general_analysis_payload(self):
        with patch.object(currency_analysis.diagnostics, 'enabled', return_value=False):
            item, output = latency.ready(currency_analysis, 'GENERAL_ANALYSIS')
            opened = 1767225600+item._CurrencyAnalysis__paperTimingPhase*60
            for target, row in latency.rows(opened).items():
                item.onDataStreamReceival(target, row, apiSent_ns=1)
            item.process(False)
            self.assertNotIn('paperTiming', output.outputs[0])
            self.assertIsNone(item._CurrencyAnalysis__paperTimings)
            item.dispose()

    def test_disabling_diagnostics_before_generation_does_not_publish_queued_timing(self):
        with patch.object(currency_analysis.diagnostics, 'enabled', return_value=True):
            item, output = latency.ready(currency_analysis, 'GENERAL_ANALYSIS')
            opened = 1767225600+item._CurrencyAnalysis__paperTimingPhase*60
            for target, row in latency.rows(opened).items():
                item.onDataStreamReceival(target, row, apiSent_ns=1)
        with patch.object(currency_analysis.diagnostics, 'enabled', return_value=False), \
             patch.object(currency_analysis.diagnostics, 'observe') as observe:
            item.process(False)
            self.assertNotIn('paperTiming', output.outputs[0])
            item.dispose()
            observe.assert_not_called()

    def test_general_provisional_close_and_duplicate_keep_existing_data_decisions(self):
        with patch.object(currency_analysis.diagnostics, 'enabled', return_value=True), \
             patch.object(currency_analysis.diagnostics, 'observe') as observe:
            item, _ = latency.ready(currency_analysis, 'GENERAL_ANALYSIS')
            opened = 1767225600+item._CurrencyAnalysis__paperTimingPhase*60
            row = latency.rows(opened)['aggTrade']
            item.onDataStreamReceival('aggTrade', row, apiSent_ns=1, paperEarlyClose=True)
            before = dict(item._CurrencyAnalysis__data_raw['aggTrade'])
            item.onDataStreamReceival('aggTrade', row)
            self.assertEqual(item._CurrencyAnalysis__data_raw['aggTrade'], before)
            self.assertTrue(any(call.args[0] == 'analysis_stream_suppressed' and call.kwargs.get('reason') == 'early_close_duplicate' for call in observe.call_args_list))
            item.dispose()

    def test_mt_queue_wait_uses_bounded_samples_without_changing_invocation_shape(self):
        assistant = ipc.IPCAssistant.__new__(ipc.IPCAssistant)
        handler = Mock(return_value='unchanged')
        fields = {'FARHandlers': {'work': (handler, ipc._THREADTYPE_MT, False)},
                  'FARs_MT': deque(), 'continueLoop': True, 'logger': Mock()}
        for name, value in fields.items():
            setattr(assistant, '_IPCAssistant__'+name, value)
        with patch.object(ipc.diagnostics, 'enabled', return_value=True), patch.object(ipc.diagnostics, 'observe') as observe, \
             patch.object(ipc.pickle, 'dumps', side_effect=AssertionError('No extra serialization')):
            assistant._IPCAssistant__messageInterpreter_FAR('MAIN', ('work', {'value': 7}, None))
            self.assertEqual(len(assistant._IPCAssistant__FARs_MT[0]), 5)
            assistant.processFARs()
            handler.assert_called_once_with('MAIN', value=7)
            self.assertEqual(assistant._IPCAssistant__diagnosticFARQueued, {})
            self.assertTrue(any(call.args[0] == 'ipc_mt_queue_wait_ms' for call in observe.call_args_list))

    def test_expired_remote_request_remains_unexecuted(self):
        assistant = ipc.IPCAssistant.__new__(ipc.IPCAssistant)
        assistant._IPCAssistant__remoteReady = True
        assistant._IPCAssistant__messageInterpreter_FAR = Mock()
        with patch.object(ipc.diagnostics, 'enabled', return_value=True), patch.object(ipc.diagnostics, 'observe') as observe:
            assistant._IPCAssistant__messageInterpreter_REMOTE('remote/MAIN', (ipc._MESSAGETYPE_FAR, ('work', {}, 1), 0))
            assistant._IPCAssistant__messageInterpreter_FAR.assert_not_called()
            observe.assert_called_with('ipc_expired', 1, stage='remote_receive')

    def test_socket_metrics_preserve_unknown_delivery_and_never_replay_payload(self):
        bridge = ipc_socket.SocketBridge.__new__(ipc_socket.SocketBridge)
        bridge.lock = threading.Lock()
        bridge.statistics = {'peer': {'sent': 0, 'received': 0, 'failures': 0}}
        bridge._transmit = Mock(side_effect=ipc_socket.DeliveryUnknown('private-message-marker'))
        with patch.object(ipc_socket.diagnostics, 'enabled', return_value=True), patch.object(ipc_socket.diagnostics, 'observe') as observe:
            with self.assertRaises(ipc_socket.DeliveryUnknown):
                bridge._sendToPeer('peer', b'private-payload-marker', time.monotonic()+1)
            bridge._transmit.assert_called_once()
            self.assertEqual(bridge.statistics['peer']['failures'], 1)
            self.assertNotIn('private-message-marker', repr(observe.call_args_list))
            self.assertNotIn('private-payload-marker', repr(observe.call_args_list))

    def test_full_socket_queue_remains_nonblocking_and_does_not_serialize(self):
        bridge = ipc_socket.SocketBridge.__new__(ipc_socket.SocketBridge)
        bridge.lock, bridge.stopped = threading.Lock(), threading.Event()
        bridge.outboxes = {'peer': queue.Queue(1)}
        bridge.outboxes['peer'].put_nowait(('original', 1, ()))
        with patch.object(ipc_socket.diagnostics, 'enabled', return_value=True):
            with self.assertRaises(queue.Full):
                bridge.send('peer', b'unchanged', 1, ())
        self.assertEqual(bridge.outboxes['peer'].get_nowait(), ('original', 1, ()))
        self.assertEqual(bridge._diagnosticQueued, {})

    def test_direct_inference_on_off_matches_without_cuda_synchronization(self):
        import torch
        from common.neural_networks import inference
        metadata = dict(formatVersion=1, neuralNetworkType='MLP', nKlines=2, hiddenSize=3, device='cpu')
        model = inference.createInferenceModel(dict(metadata, stateDict=inference.createModel(metadata).state_dict()))
        inputs = torch.ones((2, 6))
        with patch.object(inference.diagnostics, 'enabled', return_value=False):
            expected = model.forward(inputs)
        with patch.object(inference.diagnostics, 'enabled', return_value=True), patch.object(inference.diagnostics, 'observe') as observe, \
             patch.object(torch.cuda, 'synchronize', side_effect=AssertionError('No diagnostic synchronization')):
            actual = model.forward(inputs)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(any(call.args[0] == 'inference_forward_host_ms' and call.kwargs.get('device') == 'cpu' for call in observe.call_args_list))
            self.assertTrue(any(call.args[0] == 'inference_batch_size' and call.args[1] == 1 for call in observe.call_args_list))

    def test_diagnostic_errors_do_not_change_direct_inference(self):
        import torch
        from common.neural_networks import inference
        metadata = dict(formatVersion=1, neuralNetworkType='MLP', nKlines=1, hiddenSize=2, device='cpu')
        model = inference.createInferenceModel(dict(metadata, stateDict=inference.createModel(metadata).state_dict()))
        with patch.object(inference.diagnostics, 'enabled', side_effect=RuntimeError('observer failed')):
            self.assertEqual(tuple(model.forward(torch.ones((1, 6))).shape), (1,))
