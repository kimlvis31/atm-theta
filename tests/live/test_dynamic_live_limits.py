"""Offline lifecycle/diagnostic limits; run via tests/run_tests.py only.

Uses production methods with in-memory IPC, event, snapshot and clock fixtures.
No orders, network, files, performance workloads or external services are used.
"""
from collections import OrderedDict
import io
import json
import struct
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from common import diagnostics
from common.diagnostics.inspection import LiveStatusAccumulator
from common.diagnostics import producer as diagnostic_producer
from common.diagnostics.producer import _statusValue
from common.neural_networks.model_store import MAX_HEADER_BYTES
from common.trade_strat.strategy_loader import _declaredInputs
from live.core import paper_timing
from live.core.exchange import binance_api
from live.core.exchange.measurement_fills import MeasurementFills, _COMPLETED_RETENTION_NS
from live.core.market_analysis import analyzer_allocator, currency_analysis, currency_analyses
from live.core.trading.accounts.account import Account
from live.core.trading.accounts.accounts import Accounts
from live.core.trading.accounts.account_shadow import AccountShadow
from live.core.trading.paper.account_diagnostics import VirtualAccountDiagnostics
from live.core.trading.trade_manager import TradeManager
from test_account_shadow import order, snapshot
from test_live_analysis_latency import ready, receiver, rows
from test_live_bar_close import fixture, call


class DynamicLiveLimitsTests(unittest.TestCase):
    def setUp(self):
        self.observers = []
        for name in ('observe', 'observe_many', 'evidence', 'incident', 'recover', 'status'):
            observer = patch.object(diagnostics, name)
            self.observers.append(observer.start())
            self.addCleanup(observer.stop)
        enabled = patch.object(diagnostics, 'enabled', return_value=True)
        enabled.start()
        self.addCleanup(enabled.stop)

    def test_declared_inputs_preserve_more_than_256_and_validation(self):
        keys = [f'input_{index}' for index in range(300)]
        self.assertEqual(_declaredInputs(keys + keys), tuple(keys))
        self.assertIsNone(_declaredInputs(keys + [1]))
        self.assertIsNone(_declaredInputs(['x' * 129]))

    def test_quiet_ranges_retain_every_range_in_existing_24_hour_window(self):
        item, _ = ready(currency_analysis, 'DYNAMIC')
        start = 1767225600
        for index in range(720):
            item._CurrencyAnalysis__recordPaperNoTrade(start + index * 120)
        ranges = item._CurrencyAnalysis__paperNoTradeRanges
        self.assertEqual(len(ranges), 720)
        self.assertTrue(item._CurrencyAnalysis__paperNoTradeContains(start))
        item._CurrencyAnalysis__expirePaperNoTrade(start + 86460)
        self.assertFalse(item._CurrencyAnalysis__paperNoTradeContains(start))
        self.assertTrue(item._CurrencyAnalysis__paperNoTradeContains(start + 120))

    def test_pending_corrections_over_64_do_not_enter_error(self):
        item, _ = ready(currency_analysis, 'DYNAMIC')
        item._CurrencyAnalysis__combinedEngine = Mock()
        item._CurrencyAnalysis__stream['aggTrade']['lastStream'] = (1767225600, True)
        with patch('builtins.print'):
            for index in range(70):
                item._CurrencyAnalysis__recoverPaperNoTrade(rows(1767225600 + index * 60)['aggTrade'])
        self.assertEqual(len(item._CurrencyAnalysis__paperNoTradeCorrections), 70)
        self.assertEqual(item._CurrencyAnalysis__status, currency_analysis.STATUS_ANALYZING)
        item._CurrencyAnalysis__paperNoTradeQuarantined = True
        item._CurrencyAnalysis__retirePaperNoTradeCorrections(1767225600 + 86460)
        self.assertEqual(len(item._CurrencyAnalysis__paperNoTradeCorrections), 70)

    def test_only_published_closed_corrections_outside_raw_history_can_expire(self):
        item, _ = ready(currency_analysis, 'DYNAMIC')
        start = 1767225600
        corrections = {start + index * 60: rows(start + index * 60, closed=index != 1)['aggTrade']
                       for index in range(3)}
        item._CurrencyAnalysis__paperNoTradeCorrections = corrections
        item._CurrencyAnalysis__paperLastPublishedTS = start + 120
        item._CurrencyAnalysis__data_raw['aggTrade'][start + 120] = corrections[start + 120]
        item._CurrencyAnalysis__retirePaperNoTradeCorrections(start + 86460)
        self.assertEqual(set(corrections), {start + 60, start + 120})

    def test_analyzer_timing_samples_survive_more_than_64_pending_intervals(self):
        item, _ = ready(currency_analysis, 'DYNAMIC')
        phase = item._CurrencyAnalysis__paperTimingPhase
        start = 1767225600 // 300 * 300 + phase * 60
        for index in range(70):
            timestamp = start + index * 300
            item.onDataStreamReceival('kline', rows(timestamp)['kline'])
        self.assertEqual(len(item._CurrencyAnalysis__paperTimings), 70)
        self.assertIn(start, item._CurrencyAnalysis__paperTimings)

    def test_timing_lookup_preserves_more_than_4096_until_forget_reset_or_age(self):
        with patch.object(paper_timing, '_received', OrderedDict()), \
                patch.object(paper_timing, '_queued', OrderedDict()), \
                patch.object(paper_timing, '_rounds', {}), \
                patch.object(paper_timing, '_cleanup_due_ns', 0):
            received = time.perf_counter_ns()
            analyses = [{'OPENTIME': index * 60} for index in range(4100)]
            for analysis in analyses:
                paper_timing.receive(analysis, 'TESTUSDT', received, False)
                paper_timing.enqueue('account', 'TESTUSDT', analysis)
            self.assertEqual(len(paper_timing._received), 4100)
            self.assertEqual(len(paper_timing._queued), 4100)
            paper_timing.forget(analyses[0])
            self.assertEqual(len(paper_timing._received), 4099)
            paper_timing.begin('account', received, received, received, ())
            paper_timing.reset('account')
            self.assertFalse(paper_timing._queued)
            self.assertFalse(paper_timing.has_round('account'))
            paper_timing.enqueue('account', 'TESTUSDT', analyses[1])
            paper_timing.begin('account', received, received, received, ())
            paper_timing._expire(received + paper_timing._MAX_AGE_NS * 2)
            self.assertFalse(paper_timing._received)
            self.assertFalse(paper_timing._queued)
            self.assertFalse(paper_timing._rounds)

    def test_timing_cleanup_reuses_checkpoints_without_extra_clock_reads(self):
        with patch.object(paper_timing, '_received', OrderedDict()), \
                patch.object(paper_timing, '_queued', OrderedDict()), \
                patch.object(paper_timing, '_rounds', {}), \
                patch.object(paper_timing, '_cleanup_due_ns', 0), \
                patch.object(paper_timing.time, 'perf_counter_ns', return_value=20) as clock:
            analysis = {'OPENTIME': 120}
            paper_timing.receive(analysis, 'TESTUSDT', 10, False)
            paper_timing.enqueue('account', 'TESTUSDT', analysis)
            paper_timing.begin('account', 30, 30, 40, ())
            clock.assert_called_once_with()
            self.assertEqual(paper_timing._queued[('account', 'TESTUSDT', id(analysis))][-1], 20)

    def test_virtual_observations_keep_all_symbols_assets_and_active_cycles(self):
        observer = VirtualAccountDiagnostics()
        positions = {}
        for index in range(2050):
            symbol = f'TEST{index}USDT'
            positions[symbol] = dict(quantity=1, quoteAsset='USDT')
            observer.account(symbol, positions[symbol], {'crossWalletBalance': 1})
            observer.fill(symbol, 0, 1, 1, 0, 0, 'USDT', 'LIMIT')
        for index in range(40):
            observer.balance(f'ASSET{index}', {'crossWalletBalance': index})
        self.assertEqual(len(observer.pending), 2050)
        self.assertEqual(len(observer.cycles), 2050)
        self.assertEqual(len(observer.balances), 41)
        observer.check(positions, {'USDT': {'crossWalletBalance': 1}})
        self.assertFalse(observer.pending)
        self.assertEqual(len(observer.cycles), 2050)

    def test_active_shadow_orders_survive_old_capacity_and_duplicate_cache_stays_bounded(self):
        observer = AccountShadow(maxOrders=1)
        observer.compare(*snapshot())
        for index in range(4100):
            observer.onEvent(order(stamp=200 + index, identity=index))
        result = observer.compare(*snapshot(), virtual=True)
        self.assertEqual(result['activeOrders'], 4100)
        self.assertTrue(result['orderInventoryVerified'])
        self.assertEqual(len(observer._seen), 4096)
        observer.onEvent(order(stamp=4299, identity=4099))
        self.assertEqual(observer.getDiagnostics()['duplicates'], 1)

    def test_shadow_retires_old_completed_orders_but_keeps_pending_and_active(self):
        observer = AccountShadow(maxOrders=1)
        with patch('live.core.trading.accounts.account_shadow.time.monotonic', return_value=1):
            observer.onEvent(order(identity='completed', status='CANCELED'))
            observer.onEvent(order(identity='active'))
            observer.onEvent(order(identity='pending', status='FILLED', executed=2))
        with patch('live.core.trading.accounts.account_shadow.time.monotonic', return_value=86402):
            observer._retireCompleted()
        self.assertEqual(set(key[1] for key in observer._orders), {'completed', 'active', 'pending'})
        observer._pending.clear()
        with patch('live.core.trading.accounts.account_shadow.time.monotonic', return_value=86463):
            observer._retireCompleted()
        self.assertEqual(set(key[1] for key in observer._orders), {'active'})

    def test_measurement_preserves_more_than_4096_orders_positions_and_fill_dedup_keys(self):
        observer = MeasurementFills(capacity=1)
        positions = [dict(symbol=f'TEST{index}USDT', positionAmt='0') for index in range(4100)]
        prepared = observer.prepareSnapshot(positions)
        self.assertEqual(len(prepared), 4100)
        for index in range(4100):
            self.assertTrue(observer.register(f'order{index}', symbol=f'TEST{index}USDT'))
        self.assertEqual(len(observer._orders), 4100)
        self.assertEqual(len(observer._positions), 4100)
        for index in range(4100):
            event = dict(e='ORDER_TRADE_UPDATE', E=1000, o=dict(c='order0', s='TEST0USDT',
                x='TRADE', X='PARTIALLY_FILLED', t=index, S='BUY', m=True,
                n='0', N='USDT', rp='0', l='1', z=str(index + 1)))
            observer.observe(event, 1001)
        observer.observe(event, 1001)
        row = observer._orders['order0']
        self.assertEqual(row['fills'], 4100)
        self.assertEqual(row['duplicates'], 1)
        self.assertTrue(row['complete'])
        self.assertEqual(len(row['seen']), 4100)

    def test_measurement_rejected_response_is_terminal_and_only_safe_completed_orders_expire(self):
        observer = MeasurementFills()
        with patch('live.core.exchange.measurement_fills.time.perf_counter_ns', return_value=1):
            observer.register('rejected', symbol='TESTUSDT')
            observer.response('rejected', 1, outcome='rejected')
            observer.register('active', symbol='ACTIVEUSDT')
        self.assertEqual(observer._orders['rejected']['status'], 'REJECTED')
        with patch('live.core.exchange.measurement_fills.time.perf_counter_ns',
                   return_value=_COMPLETED_RETENTION_NS + 2):
            observer._retireCompleted()
        self.assertEqual(set(observer._orders), {'active'})

    def test_nna_status_preserves_more_than_256_lines(self):
        manager = receiver(currency_analyses, 'DYNAMIC')
        nna = {f'line{index}': {'input': 'ready', 'output': 'ready', 'model': 'loaded'}
               for index in range(300)}
        manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', 'DYNAMIC',
            {'OPENTIME': 1767225600}, generationID=1, nnaStatus=nna)
        self.assertEqual(len(manager._CurrencyAnalyses__linearizedAnalyses['DYNAMIC']['nnaStatus']), 300)

    def test_status_splits_oversized_details_and_reassembles_all_keys_without_overcounting(self):
        manager = TradeManager.__new__(TradeManager)
        analyses = Mock()
        nna = [dict(key=f'key{index}', value=None, inputStatus='unavailable',
                    outputStatus='unknown', modelStatus='unknown') for index in range(300)]
        analyses.getDiagnosticStatus.return_value = [dict(code=f'code{index}', symbol=f'TEST{index}USDT',
            nna=nna, chronologicalStatus='unknown', missingGeneralIndicators=list(range(300)),
            strategyInputsReady={f'key{key}': False for key in range(300)}) for index in range(51)]
        manager._TradeManager__currencyAnalyses = analyses
        manager._TradeManager__accounts = Mock()
        manager._TradeManager__accounts.getDiagnosticStatus.return_value = {'accounts': []}
        manager._TradeManager__tradeConfigurations = Mock()
        manager._TradeManager__tradeConfigurations.getCodes.return_value = []
        with patch.object(diagnostics, 'status') as status:
            manager._TradeManager__processDiagnosticStatus()
        batches = [call.args[1] for call in status.call_args_list if call.args[0] == 'analyses']
        self.assertEqual([len(batch) for batch in batches], [50, 50, 50, 50, 50, 5])
        fields = ('missingGeneralIndicators', 'nnaMissingKeys', 'nnaStatus', 'strategyInputsReady')
        for batch in batches:
            for row in batch:
                self.assertEqual(row['analysisDetailBatches'], 5)
                for field in fields:
                    self.assertLessEqual(len(row[field]), 64)

        def readback(missingPart=False):
            accumulator = LiveStatusAccumulator()
            packets = []
            for sequence, recorded in enumerate(status.call_args_list, 1):
                name, rows = recorded.args
                rows = [_statusValue(row) for row in rows]
                metadata = dict(recorded.kwargs)
                if missingPart and name == 'analyses':
                    rows = [row for row in rows if not (row['code'] == 'code0' and row['analysisDetailBatch'] == 2)]
                    # Transport batches are complete; only the nested part is absent.
                    metadata['totalRows'] -= 1
                packets.append(dict(name=name, rows=rows, process='TRADEMANAGER',
                                    instance='test', sequence=sequence, **metadata))
            for packet in reversed(packets):
                accumulator.feed(packet, 'test-run')
            return accumulator.result(packets[0]['observedUtc'])

        result = readback()
        self.assertEqual(result['status'], 'available')
        self.assertEqual(result['counts']['analysesRows'], 51)
        self.assertEqual(len(result['analyses']), 51)
        for row in result['analyses']:
            self.assertNotIn('analysisDetailBatch', row)
            for field in fields:
                self.assertEqual(len(row[field]), 300)
            self.assertEqual(row['missingGeneralIndicators'], list(range(300)))
            self.assertEqual(row['nnaMissingKeys'], [f'key{index}' for index in range(300)])
            self.assertEqual(row['strategyInputsReady'], {f'key{index}': False for index in range(300)})
        partial = readback(missingPart=True)
        self.assertEqual(partial['status'], 'partial')
        self.assertEqual(partial['counts']['analysesRows'], 51)
        self.assertEqual(partial['coverage']['analyses']['reason'], 'analysis_detail_batches_incomplete')

        analyses.getDiagnosticStatus.return_value = [dict(code='small', symbol='TESTUSDT', nna=[],
            chronologicalStatus='unknown', missingGeneralIndicators=['missing'], strategyInputsReady={'key': False})]
        manager._TradeManager__diagnosticStatusDue = 0
        with patch.object(diagnostics, 'status') as smallStatus:
            manager._TradeManager__processDiagnosticStatus()
        small = next(recorded.args[1][0] for recorded in smallStatus.call_args_list if recorded.args[0] == 'analyses')
        self.assertNotIn('analysisDetailBatch', small)
        self.assertNotIn('analysisDetailBatches', small)
        self.assertEqual(small['missingGeneralIndicators'], ['missing'])
        self.assertEqual(small['strategyInputsReady'], {'key': False})

    def test_status_transport_accepts_large_totals_keeps_50_rows_and_validates_indices(self):
        current = SimpleNamespace(closed=False, channel=SimpleNamespace(state=SimpleNamespace(value=1)), status=Mock())
        with patch.object(diagnostic_producer, '_producer', current):
            diagnostic_producer.status('analyses', [{'code': 'small'}] * 51,
                                       batch=65536, batches=65537, totalRows=10000001, observedUtc=1)
            name, rows, metadata = current.status.call_args.args
            self.assertEqual(name, 'analyses')
            self.assertEqual(len(rows), 50)
            self.assertEqual(metadata['totalRows'], 10000001)
            self.assertEqual(metadata['omittedRows'], 1)
            current.status.reset_mock()
            for values in (dict(batch=-1), dict(batch=1, batches=1), dict(batches=0),
                           dict(batch=True), dict(totalRows=-1), dict(totalRows=True)):
                diagnostic_producer.status('analyses', [], observedUtc=1, **values)
            current.status.assert_not_called()

    def test_status_inspector_tracks_only_received_parts_for_large_claimed_totals(self):
        accumulator = LiveStatusAccumulator()
        accumulator.feed(dict(name='analyses', observedUtc=1, batch=0, batches=10**12,
            totalRows=10**12, rows=[dict(code='large', symbol='TESTUSDT',
                analysisDetailBatch=0, analysisDetailBatches=10**12, missingGeneralIndicators=[],
                nnaMissingKeys=[], nnaStatus=[], strategyInputsReady={})]), 'test-run')
        result = accumulator.result(1)
        self.assertEqual(len(result['analyses']), 1)
        self.assertEqual(result['counts']['analysesRows'], 1)
        self.assertEqual(result['coverage']['analyses']['observedBatches'], 1)
        self.assertEqual(result['coverage']['analyses']['reason'], 'analysis_detail_batches_incomplete')

    def test_diagnostic_symbol_filters_accept_more_than_50_and_chunk_account_positions(self):
        symbols = [f'TEST{index}USDT' for index in range(51)]
        manager = TradeManager.__new__(TradeManager)
        manager._TradeManager__accounts = Mock()
        manager._TradeManager__currencyAnalyses = Mock()
        manager._TradeManager__diagnosticStrategyInputs = Mock(return_value={})
        self.assertTrue(manager._TradeManager__far_getLiveDiagnosticStatus('MAIN', symbols=symbols)['result'])
        accounts = Accounts.__new__(Accounts)
        account = Mock()
        account.getDiagnosticStatus.return_value = {'positions': dict.fromkeys(symbols, {})}
        accounts._Accounts__accounts = {'account': account}
        result = accounts.getDiagnosticStatus(symbols=symbols)
        self.assertTrue(result['result'])
        self.assertEqual([len(row['positions']) for row in result['accounts']], [50, 1])

    def test_removed_account_symbol_observations_are_cleaned_without_evicting_active_symbols(self):
        account = Account.__new__(Account)
        symbols = [f'TEST{index}USDT' for index in range(4100)]
        account._Account__positions = dict.fromkeys(symbols, {})
        account._Account__tradeConfigurations_loaded = {}
        account._Account__strategyHandlerCounts = dict.fromkeys(symbols + ['REMOVED'], 1)
        account._Account__strategyEvaluations = dict.fromkeys(symbols + ['REMOVED'],
            dict(timestamp=1, evaluatedAt=2))
        account._Account__diagnostics = diagnostics
        account._Account__localID = 'account'
        account._Account__accountType = 'VIRTUAL'
        account._Account__tradeStatus = False
        status = account.getDiagnosticStatus()
        self.assertEqual(len(status['positions']), 4100)
        self.assertEqual(len(account._Account__strategyHandlerCounts), 4100)
        self.assertEqual(len(account._Account__strategyEvaluations), 4100)

    def test_no_trade_emits_all_distinct_reasons_and_deduplicates_same_reason_in_minute(self):
        api, state, _, _, _ = fixture()
        state['subscriptions'] = [{'subscriber': 'ANALYZER0'}]
        with patch.object(binance_api, '_diagnosticsEnabled', return_value=True), \
                patch.object(binance_api, '_diagnostic') as observed, \
                patch.object(binance_api.time, 'time', return_value=120):
            for reason in [f'reason{index}' for index in range(10)] + ['reason0', 'reason1']:
                call(api, 'diagnosePaperNoTrade', state, 'guard', reason, symbol='TESTUSDT')
        self.assertEqual(observed.call_count, 10)

    def test_allocator_accepts_metadata_over_1_mib_with_shared_8_mib_header_guard(self):
        metadata = json.dumps(dict(neuralNetworkCode='CPU_MODEL', device='cpu', padding='x' * (1024 * 1024)))
        header = json.dumps({'__metadata__': {'metadata': metadata}}).encode()
        payload = struct.pack('<Q', len(header)) + header
        path = Mock()
        path.stat.return_value = SimpleNamespace(st_mtime_ns=1, st_ctime_ns=1, st_size=len(payload))
        path.open.side_effect = lambda *args: io.BytesIO(payload)
        records = {'analysis': SimpleNamespace(configuration={'combined': {
            'line': dict(analysisType='NNA', nnCode='CPU_MODEL')}})}
        with patch('common.neural_networks.model_store.inferenceModelPath', return_value=path):
            self.assertEqual(analyzer_allocator._cpuModelWeights(records), {'analysis': 1})
            payload = struct.pack('<Q', MAX_HEADER_BYTES + 1)
            self.assertEqual(analyzer_allocator._cpuModelWeights(records), {'analysis': 0})
