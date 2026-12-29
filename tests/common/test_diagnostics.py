"""Diagnostics isolation, bounds, storage ownership, and real spawn lifecycle.

All filesystem fixtures use the user-approved test-only temporary directory
under tests/common; no project configuration, account, or network is touched.
"""
from contextlib import nullcontext
from collections import deque
import io
import json
import multiprocessing
from pathlib import Path
import queue
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from common import diagnostics, program_config
from common.diagnostics import producer, runtime, sampler, storage
from common.diagnostics.settings import defaultSettings, normalize
from common.logs.archive import open_text, paths_for


_REAL_THREAD = threading.Thread


def _readText(path):
    with open_text(path) as stream:
        return stream.read()


def _childObserve(channel):
    from common import diagnostics
    diagnostics.attach(channel, 'SPAWN_TEST')
    for value in (2, 4, 6):
        diagnostics.observe('analysis.elapsed_ms', value, trace = diagnostics.trace_id('BTCUSDT', 1),
                            symbol = 'BTCUSDT', account = 'must_not_record')
    observed = time.time()
    snapshot = diagnostics.trace_id('status', observed)
    for batch in range(2):
        diagnostics.status('analyses', [{'code': 'GENERAL', 'symbol': '1000PEPEUSDT',
                           'latestOutputTimestamp': observed-60, 'chronologicalStatus': 'current',
                           'missingGeneralIndicators': ['0_SWING'], 'apiKey': 'must_not_record',
                           'nnaStatus': [{'key': '0_NNA', 'inputStatus': 'ready', 'outputStatus': 'ready',
                                          'modelStatus': 'loaded', 'secret': 'must_not_record'}]}],
                           snapshot=snapshot, batch=batch, batches=2, totalRows=2, observedUtc=observed)
    diagnostics.evidence('decision_skipped', symbol='BTCUSDT', reason='expired_price', currentPrice=102,
                         closePrice=100, openTime=observed-60, account='must_not_record')
    diagnostics.evidence('decision_skipped', symbol='BTCUSDT', reason='expired_price', currentPrice=103,
                         closePrice=100, openTime=observed-60)
    if not diagnostics.detach():
        raise RuntimeError('final diagnostics not confirmed')


class _Value:
    def __init__(self, value = 0):
        self.value = value
        self.lock = threading.Lock()

    def get_lock(self):
        return self.lock


class _MemoryQueue:
    def __init__(self):
        self.packets = []
        self.full = False
        self.cancelled = False
        self.channel = None

    def put_nowait(self, packet):
        if self.full:
            raise queue.Full
        self.packets.append(packet)

    def put(self, packet, timeout = None):
        self.put_nowait(packet)
        if packet.get('final'):
            self.channel.saved[packet['slot']] = packet['sequence']
            self.channel.received[packet['slot']] = packet['sequence']

    def cancel_join_thread(self):
        self.cancelled = True


def _channel(settings = None):
    value = SimpleNamespace(settings = normalize(settings), queue = _MemoryQueue(),
                            slots = _Value(), attachFailures = _Value(), state = _Value(1),
                            inUse = [0] * 256, received = [0] * 256,
                            saved = [0] * 256, unsaved = [0] * 256, finalFailures = [0] * 256)
    value.queue.channel = value
    return value


class DiagnosticsUnitTests(unittest.TestCase):
    def setUp(self):
        self.oldProducer = producer._producer
        producer._producer = None
        self.addCleanup(setattr, producer, '_producer', self.oldProducer)
        self.threadPatch = mock.patch.object(producer.threading, 'Thread')
        self.threadPatch.start()
        self.addCleanup(self.threadPatch.stop)
        self.finalizerPatch = mock.patch.object(producer, 'Finalize')
        self.finalizerPatch.start()
        self.addCleanup(self.finalizerPatch.stop)

    def testUnattachedCallsAreSafeAndUnavailableIsExplicit(self):
        diagnostics.observe('work_ms', 1)
        diagnostics.incident('failure')
        diagnostics.recover('failure')
        self.assertFalse(diagnostics.enabled())
        self.assertIsNone(diagnostics.channel())
        self.assertFalse(diagnostics.option('accountDetails'))
        with mock.patch.object(Path, 'exists', return_value = False):
            result = diagnostics.inspect('unused', 'live')
        self.assertEqual(result['status'], 'unavailable')
        self.assertEqual(result['coverage'][0]['reason'], 'no_diagnostics_records')

    def testAggregateReadsClockOnlyForFirstAndNewMaximum(self):
        aggregate = producer._Aggregate(8)
        with mock.patch.object(producer.time, 'time', side_effect = (100, 101)) as clock:
            aggregate.add(2)
            self.assertEqual((aggregate.firstUtc, aggregate.maxUtc), (100, 100))
            aggregate.add(2)
            aggregate.add(1)
            self.assertEqual(clock.call_count, 1)
            aggregate.add(3)
            self.assertEqual((aggregate.firstUtc, aggregate.maxUtc), (100, 101))
            self.assertEqual(clock.call_count, 2)
        explicit = producer._Aggregate(8)
        with mock.patch.object(producer.time, 'time', side_effect = AssertionError('explicit UTC read clock')):
            explicit.add(4, 200)
            explicit.add(5, 201)
        self.assertEqual((explicit.firstUtc, explicit.maxUtc), (200, 201))

    def testBatchSharesLazyObservationUtcAndPreservesDeferredUtc(self):
        value = producer._Producer(_channel(), 'UNIT')
        names = ('one_ms', 'two_ms', 'invalid_ms')
        with mock.patch.object(producer.time, 'time', side_effect = (100, 101)) as clock:
            value.observe_many(names, (2, 4, float('nan')), None, {})
            aggregates = [value.series[(name, ())] for name in names]
            self.assertEqual([(item.firstUtc, item.maxUtc) for item in aggregates],
                             [(100, 100), (100, 100), (None, None)])
            value.observe_many(names, (2, 3, float('nan')), None, {})
            self.assertEqual(clock.call_count, 1)
            value.observe_many(names, (1, 5, 6), None, {})
            self.assertEqual(clock.call_count, 2)
        self.assertEqual([(item.firstUtc, item.maxUtc) for item in aggregates],
                         [(100, 100), (100, 101), (101, 101)])
        value.recordUtc = 200
        with mock.patch.object(producer.time, 'time', side_effect = AssertionError('deferred UTC read clock')):
            value.observe_many(names, (7, 8, 9), None, {})
        value.recordUtc = None
        self.assertEqual([item.maxUtc for item in aggregates], [200, 200, 200])

    def testEvidenceReusesBoundedValidationCachesWithoutTrustingInvalidInput(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        trace = 'a' * 24
        with mock.patch.object(producer, '_name', wraps = producer._name) as nameCheck, \
             mock.patch.object(producer, '_TRACE', wraps = producer._TRACE) as traceCheck, \
             mock.patch.object(value, 'evidence') as record:
            for _ in range(2):
                diagnostics.evidence('decision_detail', trace = trace, symbol = 'BTCUSDT', apiKey = 'private')
            self.assertEqual(nameCheck.call_args_list.count(mock.call('decision_detail')), 1)
            traceCheck.fullmatch.assert_called_once_with(trace)
            self.assertEqual(record.call_args.args, ('decision_detail', trace, {'symbol': 'BTCUSDT'}))
            diagnostics.evidence('invalid name', trace = trace)
            self.assertEqual(record.call_count, 2)
            diagnostics.evidence('decision_detail', trace = 'private-account', apiKey = 'private')
            self.assertEqual(record.call_args.args, ('decision_detail', None, {}))
            for invalidTrace in ([], {}, 123):
                diagnostics.evidence('decision_detail', trace = invalidTrace)
                self.assertEqual(record.call_args.args, ('decision_detail', None, {}))
            count = record.call_count
            for invalidName in ([], {}, 123):
                diagnostics.evidence(invalidName, trace = trace)
            self.assertEqual(record.call_count, count)
        value.names = {'metric' + str(index): True for index in range(2048)}
        value.traces = {'%016x' % index: True for index in range(256)}
        with mock.patch.object(value, 'evidence') as record:
            diagnostics.evidence('decision_detail', trace = trace)
            self.assertEqual(record.call_args.args, ('decision_detail', trace, {}))
        self.assertEqual((len(value.names), len(value.traces)), (2048, 256))
        self.assertNotIn('invalid name', value.names)
        self.assertNotIn('private-account', value.traces)

    def testSettingsAreFreshBoundedAndPreserveExtensions(self):
        first, second = defaultSettings(), defaultSettings()
        first['enabled'] = False
        self.assertTrue(second['enabled'])
        result = normalize({'queueSize': 10 ** 9, 'resourceInterval_s': float('nan'),
                            'future': {'keep': [1]}, 'accountDetails': True})
        self.assertEqual(result['queueSize'], 4096)
        self.assertEqual(result['resourceInterval_s'], 30)
        self.assertEqual(result['future'], {'keep': [1]})
        self.assertTrue(result['accountDetails'])

    def testObsoleteSeriesSettingsAreRemovedAndAllTradeManagerSeriesAreObserved(self):
        legacy = dict(defaultSettings(), maxSeries=1024, rollupRetentionDays=90)
        self.assertEqual(normalize(legacy), defaultSettings())
        for settings in ({'maxSeries': 8}, {'maxSeriesByProcess': {'TRADEMANAGER': 2048}},
                         dict(legacy, queueSize=32)):
            result = normalize(settings)
            self.assertNotIn('maxSeries', result)
            self.assertNotIn('maxSeriesByProcess', result)
        tm = producer._Producer(_channel(), 'TRADEMANAGER')
        for _ in range(40):
            for symbol in range(51):
                for worker in range(4):
                    tm.observe_many(tuple('stage' + str(index) for index in range(12)), (1,) * 12, None,
                                    {'symbol': 'X' + str(symbol), 'worker': 'a' + str(worker)})
        self.assertEqual(len(tm.series), 2448)
        self.assertEqual(sum(row.count for row in tm.series.values()), 2448 * 40)
        self.assertTrue(all(len(row.samples) <= tm.settings['samplesPerSeries'] for row in tm.series.values()))
        self.assertEqual(tm.dropped, 0)

    def testObservationDropsExposeBoundedReasonsAndCumulativeCounts(self):
        value = producer._Producer(_channel({'maxSeries': 8}), 'UNIT')
        for index in range(9):
            value.observe('metric' + str(index), 1, None, {})
        value.lock.acquire()
        try:
            for _ in range(value.backlogCapacity):
                value.observe('metric0', 1, None, {})
            value.observe('busy', 1, None, {})
        finally:
            value.lock.release()
        value.flush()
        packet = value.channel.queue.packets[-1]
        self.assertEqual(packet['dropReasons']['series_capacity'], 0)
        self.assertEqual(packet['dropReasons']['lock_contention'], 1)
        self.assertEqual(sum(packet['dropReasons'].values()), packet['dropped'])
        value.flush()
        self.assertEqual(sum(value.channel.queue.packets[-1]['dropReasons'].values()), 0)
        self.assertEqual(sum(value.channel.queue.packets[-1]['totalDropReasons'].values()), 1)

    def testTraceIsOpaqueStableAndAnalysisSpecific(self):
        trace = diagnostics.trace_id('BTCUSDT', 123)
        self.assertEqual(trace, diagnostics.trace_id('BTCUSDT', 123))
        self.assertNotIn('BTC', trace)
        self.assertNotEqual(trace, diagnostics.trace_id('BTCUSDT', 124))
        self.assertNotEqual(diagnostics.trace_id('BTCUSDT', 123, 'a'),
                            diagnostics.trace_id('BTCUSDT', 123, 'b'))

    def testAnomalyEvidenceRotatesRepeatedAndNumericOnly(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        trace = diagnostics.trace_id('BTCUSDT', 1)
        for opened in range(10):
            diagnostics.evidence('decision_skipped', trace=trace, worker='a'+trace, symbol='BTCUSDT',
                                 reason='expired_price', currentPrice=123, closePrice=120,
                                 openTime=opened, account='private-account', payload={'secret': 1})
        packets = [p for p in value.channel.queue.packets if p['kind'] == 'evidence']
        self.assertEqual(len(packets), 1)
        self.assertEqual(packets[0]['tags']['currentPrice'], 123)
        self.assertNotIn('private-account', repr(packets))
        self.assertNotIn('secret', repr(packets))
        value.flush()
        packets = [p for p in value.channel.queue.packets if p['kind'] == 'evidence']
        self.assertEqual([p['repeatCount'] for p in packets], [1, 9])
        self.assertEqual(packets[-1]['tags']['openTime'], 9)
        for index in range(260):
            diagnostics.evidence('anomaly', worker='a'+str(index))
        self.assertEqual(len(value.evidenceRows), 4)
        self.assertEqual(value.dropReasons['evidence_capacity'], 0)

    def testRoutineDecisionSkipsPreserveFirstEmissionAndTotalsWithoutRiskCapacity(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        reasons = ('expired_price', 'expired_time', 'account_stopped', 'position_stopped')
        for index in range(600):
            for repetition in range(3):
                diagnostics.evidence('decision_skipped', worker='a'+str(index), symbol='BTCUSDT',
                                     reason=reasons[index % len(reasons)], openTime=repetition*60)
        initial = [packet for packet in value.channel.queue.packets if packet['kind'] == 'evidence']
        self.assertEqual((len(value.skipRows), len(value.evidenceRows)), (600, 0))
        self.assertEqual(len(initial), 600)
        self.assertTrue(all(packet['repeatCount'] == 1 for packet in initial))
        for index in range(256):
            diagnostics.evidence('risk_evidence', worker='risk'+str(index), reason='uncertain_order')
        self.assertEqual(len(value.evidenceRows), 256)
        self.assertEqual(value.dropReasons['evidence_capacity'], 0)
        value.flush()
        skips = [packet for packet in value.channel.queue.packets
                 if packet['kind'] == 'evidence' and packet['name'] == 'decision_skipped']
        self.assertEqual(sum(packet['repeatCount'] for packet in skips), 1800)
        self.assertEqual(sum(packet['repeatCount'] == 2 for packet in skips), 600)
        self.assertFalse(value.skipRows)

    def testLifecycleEvidencePreservesOpaqueIdentityAndHidesAccountDetails(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        trace = diagnostics.trace_id('order', 1)
        config = diagnostics.trace_id('configuration', 1)
        diagnostics.evidence('order_detail', trace=trace, worker='a'+trace, symbol='BTCUSDT',
            stage='partial_fill', result='PARTIALLY_FILLED', configurationTrace=config,
            decisionTrace=trace, analysisTrace=trace, strategyType='example_momentum',
            requestedQuantity=10, fillQuantity=2, cumulativeFilledQuantity=2, remainingQuantity=8,
            fillRatio=.2, tradeConfigurationCode='PRIVATE_TC', currencyAnalysisCode='PRIVATE_ANALYSIS',
            observedAt=100, analysisTimestamp=60, attempt=1, clientOrderID='private-id')
        self.assertFalse([p for p in value.channel.queue.packets if p['kind'] == 'evidence'])
        value.flush()
        batch = next(p for p in value.channel.queue.packets if p['kind'] == 'evidence_batch')
        event = batch['records'][0]
        self.assertEqual(event['trace'], trace)
        self.assertEqual(event['tags']['configurationTrace'], config)
        self.assertEqual(event['tags']['fillRatio'], .2)
        self.assertEqual(event['tags']['result'], 'PARTIALLY_FILLED')
        self.assertNotIn('PRIVATE_TC', repr(batch))
        self.assertNotIn('private-id', repr(batch))
        self.assertFalse(producer._EVIDENCE_DETAILS.intersection(event['tags']))

    def testLifecycleAccountDetailsAreExplicitAndScalar(self):
        tags = dict(requestedQuantity=10, fillQuantity=2, cumulativeFilledQuantity=2, remainingQuantity=8,
                    fillRatio=.2, tradeConfigurationCode='USER_TC', currencyAnalysisCode='USER_ANALYSIS',
                    configurationTrace='invalid-private-text', apiKey='secret')
        hidden, shown = producer._evidenceTags(tags), producer._evidenceTags(tags, True)
        self.assertEqual(hidden, {'fillRatio': .2})
        self.assertEqual(shown['remainingQuantity'], 8)
        self.assertEqual(shown['tradeConfigurationCode'], 'USER_TC')
        self.assertNotIn('configurationTrace', shown)
        self.assertNotIn('apiKey', shown)

    def testExpiredHistoryCoalescesOnlyMatchingPastEvaluationsAndKeepsExactCounts(self):
        from common.diagnostics.inspection import lifecycleSummary
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        common = dict(worker='opaque', symbol='BTCUSDT', stage='evaluation', reason='expired_analysis',
                      configurationTrace=diagnostics.trace_id('configuration', 1),
                      analysisTrace=diagnostics.trace_id('analysis', 1), count=0)
        for index in range(4000):
            diagnostics.evidence('decision_detail', trace=diagnostics.trace_id('past', index),
                                 analysisTimestamp=index*60, observedAt=300000+index, **common)
        grouped = next(iter(value.decisionRows.values()))
        self.assertEqual(len(value.decisionRows), 1)
        self.assertEqual(grouped['repeatCount'], 4000)
        self.assertEqual(grouped['trace'], diagnostics.trace_id('past', 3999))
        self.assertEqual(grouped['tags']['traceSemantics'], 'last_observation')
        self.assertEqual((grouped['tags']['firstAnalysisTimestamp'], grouped['tags']['lastAnalysisTimestamp']),
                         (0, 3999*60))
        for changed in (dict(worker='other'), dict(symbol='ETHUSDT'), dict(count=1),
                        dict(configurationTrace=diagnostics.trace_id('configuration', 2)),
                        dict(analysisTrace=diagnostics.trace_id('analysis', 2)), dict(stage='skip')):
            diagnostics.evidence('decision_detail', trace=diagnostics.trace_id('changed', str(changed)),
                                 analysisTimestamp=240000, observedAt=300000, **dict(common, **changed))
        for index in range(2):
            diagnostics.evidence('decision_detail', trace=diagnostics.trace_id('live', index),
                                 analysisTimestamp=240000+index*60, observedAt=300000, **dict(common, reason='no_handlers_returned'))
            diagnostics.evidence('decision_detail', trace=diagnostics.trace_id('error', index),
                                 analysisTimestamp=240000+index*60, observedAt=300000, **dict(common, reason='strategy_error'))
            diagnostics.evidence('order_detail', trace=diagnostics.trace_id('order', index),
                                 symbol='BTCUSDT', stage='request_create')
        self.assertEqual(len(value.decisionRows), 11)
        self.assertEqual(len(value.lifecycleRows), 2)
        self.assertEqual(value.dropReasons['decision_capacity'], 0)
        value.flush()
        events = [row for batch in value.channel.queue.packets if batch['kind'] == 'evidence_batch'
                  for row in batch['records']]
        summary = lifecycleSummary(events)
        self.assertEqual(summary['decisionObservations'], 4010)
        self.assertEqual(summary['stages']['decision_detail:evaluation:expired_analysis'], 4005)
        self.assertEqual(summary['ordersObserved'], 2)
        # Collector sanitization preserves the first/last window and latest-trace semantics.
        restored = producer._evidenceTags(grouped['tags'])
        self.assertEqual(restored['firstAnalysisTimestamp'], 0)
        self.assertEqual(restored['lastAnalysisTimestamp'], 3999*60)
        self.assertEqual(restored['traceSemantics'], 'last_observation')

    def testExpiredLivePriceEvaluationsAndUnknownTimestampsKeepTheirTraces(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        common = dict(worker='opaque', symbol='BTCUSDT', stage='evaluation', reason='expired_analysis',
                      configurationTrace=diagnostics.trace_id('configuration', 1),
                      analysisTrace=diagnostics.trace_id('analysis', 1), count=0)
        for index in range(2):
            for opened, observed in ((60, 179), (120, 179), (180, 179), (240, 179), (0, None)):
                details = dict(common, analysisTimestamp=opened)
                if observed is not None:
                    details['observedAt'] = observed
                diagnostics.evidence('decision_detail', trace=diagnostics.trace_id(str(opened), index), **details)
        self.assertEqual(len(value.decisionRows), 10)
        self.assertTrue(all(row['repeatCount'] == 1 for row in value.decisionRows.values()))
        self.assertTrue(all('firstAnalysisTimestamp' not in row['tags'] for row in value.decisionRows.values()))

    def testConfigurationSummaryCountsSuccessfulAfterReasonsOnly(self):
        from common.diagnostics.inspection import lifecycleSummary
        reasons = ('configuration_loaded', 'configuration_changed', 'configuration_reloaded',
                   'configuration_cleared', 'configuration_unavailable')
        events = [dict(name='configuration_switch', repeatCount=2, tags=dict(stage=stage, reason=reason))
                  for stage in ('before', 'after') for reason in reasons]
        self.assertEqual(lifecycleSummary(events)['configurationChanges'], 8)

    def testLifecycleTrafficRotatesSeparateWindowsAndKeepsAllObservations(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        for index in range(2050):
            diagnostics.evidence('decision_detail', trace=diagnostics.trace_id('decision', index),
                                 symbol='BTCUSDT', stage='evaluated')
        for index in range(1026):
            diagnostics.evidence('order_detail', trace=diagnostics.trace_id('order', index),
                                 symbol='BTCUSDT', stage='request_create')
        diagnostics.evidence('clear_risk', symbol='BTCUSDT', reason='uncertain')
        self.assertEqual((len(value.decisionRows), len(value.lifecycleRows), len(value.evidenceRows)), (2, 2, 1))
        self.assertEqual(value.dropReasons['decision_capacity'], 0)
        self.assertEqual(value.dropReasons['lifecycle_capacity'], 0)
        self.assertEqual(value.dropReasons['evidence_capacity'], 0)
        value.flush()
        batches = [p for p in value.channel.queue.packets if p['kind'] == 'evidence_batch']
        self.assertEqual(len(batches), 50)
        self.assertTrue(all(len(p['records']) <= 64 for p in batches))
        rows = [row for batch in batches for row in batch['records']]
        self.assertEqual(sum(row['repeatCount'] for row in rows if row['name'] == 'decision_detail'), 2050)
        self.assertEqual(sum(row['repeatCount'] for row in rows if row['name'] == 'order_detail'), 1026)
        self.assertEqual(batches[-2]['records'][0]['name'], 'order_detail')
        self.assertEqual(batches[-1]['records'][0]['name'], 'decision_detail')

    def testStatusCopiesAllowlistedBoundedSnapshots(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        rows = [{'worker': 'opaque', 'virtual': False, 'account': 'private-account',
                 'positions': {'BTCUSDT': {'tradeStatus': True, 'handlerQueueDepth': 1,
                                          'evaluation': {'timestamp': 1, 'expired': False},
                                          'apiKey': 'private-key'}},
                 'strategyInputsReady': {'strategy': None}, 'generation_ms': float('nan')}]
        flags = dict(tradable=True, currencyAnalysisReady=False, tradeConfigurationReady=True,
                     openOrderReady=False, marginModeMatches=True, leverageMatches=False)
        rows[0]['positions']['BTCUSDT'].update(flags)
        diagnostics.status('accounts', rows)
        rows[0]['positions']['BTCUSDT']['handlerQueueDepth'] = 999
        value.flush()
        packet = [p for p in value.channel.queue.packets if p['kind'] == 'status'][-1]
        self.assertEqual(packet['rows'][0]['positions']['BTCUSDT']['handlerQueueDepth'], 1)
        position = packet['rows'][0]['positions']['BTCUSDT']
        self.assertEqual({key: position[key] for key in flags}, flags)
        self.assertNotIn('private-', repr(packet))
        self.assertIsNone(packet['rows'][0]['generation_ms'])
        diagnostics.status('accounts', [{'worker': 'first'}])
        diagnostics.status('accounts', [{'worker': 'latest'}])
        value.flush()
        packets = [p for p in value.channel.queue.packets if p['kind'] == 'status']
        self.assertEqual(len(packets), 3)
        self.assertEqual(packets[-1]['rows'], [{'worker': 'latest'}])

    def testStatusRetainsAllBatchesAndNumericFirstTokens(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        rows = [{'symbol': '1000PEPEUSDT', 'missingGeneralIndicators': ['0_SWING'],
                 'strategyInputsReady': {'0_strategy': True}} for _ in range(51)]
        snapshot = diagnostics.trace_id('status', 1)
        for batch in range(2):
            diagnostics.status('analyses', rows[batch*50:(batch+1)*50], snapshot=snapshot,
                               batch=batch, batches=2, totalRows=51, observedUtc=123)
        value.flush()
        packets = [p for p in value.channel.queue.packets if p['kind'] == 'status']
        self.assertEqual(sum(len(p['rows']) for p in packets), 51)
        self.assertEqual([p['batch'] for p in packets], [0, 1])
        self.assertTrue(all(p['snapshot'] == snapshot and p['totalRows'] == 51 for p in packets))
        self.assertEqual(packets[0]['rows'][0]['symbol'], '1000PEPEUSDT')
        self.assertEqual(packets[0]['rows'][0]['missingGeneralIndicators'], ['0_SWING'])
        self.assertEqual(packets[0]['rows'][0]['strategyInputsReady'], {'0_strategy': True})

    def testBufferedEvidenceAndStatusPrecedeFinalAndKeepObservationUtc(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        with mock.patch.object(producer.time, 'time', return_value=100):
            diagnostics.evidence('anomaly', currentPrice=1)
            diagnostics.evidence('anomaly', currentPrice=2)
            diagnostics.status('accounts', [{'worker': 'opaque'}], observedUtc=99)
        with mock.patch.object(producer.time, 'time', return_value=200):
            finalSequence = value.flush(final=True)
        packets = value.channel.queue.packets
        self.assertEqual(packets[-1]['kind'], 'summary')
        self.assertTrue(packets[-1]['final'])
        self.assertEqual(packets[-1]['sequence'], finalSequence)
        self.assertEqual([p['sequence'] for p in packets], sorted(p['sequence'] for p in packets))
        self.assertEqual([p['utc'] for p in packets if p['kind'] == 'evidence'], [100, 100])
        self.assertEqual([p['utc'] for p in packets if p['kind'] == 'status'], [99])

    def testEvidenceAndStatusRemainNonblockingAndUnavailableSafe(self):
        diagnostics.evidence('anomaly', currentPrice=1)
        diagnostics.status('accounts', [])
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        value.lock.acquire()
        try:
            diagnostics.evidence('anomaly', currentPrice=1)
            diagnostics.status('accounts', [])
        finally:
            value.lock.release()
        self.assertEqual(value.dropReasons['lock_contention'], 0)
        value.flush()
        self.assertEqual(len([packet for packet in value.channel.queue.packets
                              if packet['kind'] in ('evidence', 'status')]), 2)

    def testEvidenceRetentionSeparatesAnomaliesAndRoutineInactiveSkips(self):
        value = storage.Storage.__new__(storage.Storage)
        value.settings = diagnostics.defaultSettings()
        value._maintain, value._append, value._metadata = mock.Mock(), mock.Mock(return_value='saved'), mock.Mock()
        value.observedStart = value.observedEnd = 100
        packet = {'kind': 'evidence', 'name': 'decision_skipped', 'utc': 100,
                  'repeatCount': 1, 'tags': {'reason': 'expired_price', 'currentPrice': 102, 'closePrice': 100,
                                            'account': 'must_not_record'}}
        self.assertTrue(value.write(packet))
        self.assertEqual(value._append.call_args.args[1], 'abnormal')
        self.assertNotIn('must_not_record', repr(value._append.call_args))
        self.assertTrue(value.write(dict(packet, tags={'reason': 'account_stopped'})))
        self.assertEqual(value._append.call_args.args[1], 'normal')
        self.assertTrue(value.write({'kind': 'status', 'name': 'accounts', 'utc': 101, 'observedUtc': 101,
                                     'rows': [{'worker': 'opaque', 'apiKey': 'must_not_record'}]}))
        self.assertEqual(value._append.call_args.args[1], 'normal')
        self.assertNotIn('must_not_record', repr(value._append.call_args))

    def testAggregationPercentilesThroughputAndBoundedSamples(self):
        channel = _channel({'maxSeries': 8, 'samplesPerSeries': 16, 'recentEvents': 4})
        value = producer._Producer(channel, 'UNIT')
        for item in range(10000):
            value.observe('latency_ms', item, None, {})
        for item in range(20):
            value.observe('series' + str(item), 1, None, {})
        self.assertEqual(len(value.series), 21)
        self.assertTrue(all(len(item.samples) <= 16 for item in value.series.values()))
        self.assertEqual(len(value.recent), 4)
        self.assertEqual(value.totalDropped, 0)
        value.flush()
        record = channel.queue.packets[-1]
        metric = next(item for item in record['metrics'] if item['name'] == 'latency_ms')
        self.assertEqual(metric['count'], 10000)
        self.assertEqual(metric['avg'], 4999.5)
        self.assertEqual(metric['max'], 9999)
        self.assertEqual(metric['sampleCount'], 16)
        self.assertTrue(metric['percentilesApproximate'])
        self.assertGreater(metric['throughput_s'], 0)

    def testNormal51SymbolsTimes10StagesFitDefaultBound(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        for symbol in range(51):
            for stage in range(10):
                value.observe('stage' + str(stage) + '_ms', 1, None, {'symbol': 'X' + str(symbol)})
        self.assertEqual(len(value.series), 510)
        self.assertEqual(value.totalDropped, 0)

    def testFullQueueDropsAreCountedAndDoNotEscape(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        channel.queue.full = True
        for _ in range(100):
            value.observe('work_ms', 1, None, {})
        value.flush()
        self.assertEqual(value.dropped, 101)
        channel.queue.full = False
        value.flush()
        self.assertEqual(channel.queue.packets[-1]['dropped'], 101)
        self.assertEqual(channel.queue.packets[-1]['totalDropped'], 101)

    def testBusyProducerLockDoesNotWait(self):
        value = producer._Producer(_channel(), 'UNIT')
        value.lock.acquire()
        try:
            value.observe('work_ms', 1, None, {})
            value.event('incident', 'fault', None, {})
        finally:
            value.lock.release()
        self.assertEqual(value.dropped, 0)
        value.flush()
        self.assertEqual(value.channel.queue.packets[-1]['metrics'][0]['count'], 1)
        self.assertEqual(len([packet for packet in value.channel.queue.packets if packet['kind'] == 'incident']), 1)

    def testBoundedBacklogRejectsWholeBatchAndCountsOnlyValidValues(self):
        value = producer._Producer(_channel({'maxSeries': 8}), 'UNIT')
        value.lock.acquire()
        try:
            for _ in range(value.backlogCapacity - 1):
                value.observe('work_ms', 1, None, {})
            value.observe_many(('work_ms', 'other_ms', 'invalid_ms'), (2, 3, float('nan')), None, {})
            value.observe('work_ms', 4, None, {})
            value.observe('work_ms', 5, None, {})
            self.assertEqual(value.backlog.qsize(), value.backlogCapacity)
        finally:
            value.lock.release()
        self.assertEqual(value.dropReasons['lock_contention'], 3)
        value.flush()
        packet = value.channel.queue.packets[-1]
        self.assertEqual(packet['metrics'][0]['count'], value.backlogCapacity)
        self.assertEqual(packet['metrics'][0]['sum'], value.backlogCapacity + 3)
        self.assertEqual(packet['dropped'], 3)
        self.assertEqual(packet['totalDropped'], 3)
        self.assertTrue(value.backlog.empty())
        self.assertTrue(value.backlogSlots.acquire(False))
        value.backlogSlots.release()

    def testDeferredObservationsAndRecoveryRetainOrderTimesAndFinalAck(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        value.lock.acquire()
        try:
            with mock.patch.object(producer.time, 'time', return_value = 100), \
                 mock.patch.object(producer.time, 'monotonic', return_value = 10):
                diagnostics.observe('work_ms', 2, symbol = 'BTCUSDT')
                diagnostics.incident('fault', symbol = 'BTCUSDT')
                diagnostics.incident('fault', symbol = 'BTCUSDT')
            with mock.patch.object(producer.time, 'time', return_value = 101), \
                 mock.patch.object(producer.time, 'monotonic', return_value = 11):
                diagnostics.observe_many(('work_ms', 'other_ms'), (4, 6), symbol = 'BTCUSDT')
                diagnostics.recover('fault', symbol = 'BTCUSDT')
        finally:
            value.lock.release()
        self.assertTrue(value.close())
        packets = value.channel.queue.packets
        self.assertEqual([packet['kind'] for packet in packets], ['register', 'incident', 'recovery', 'summary'])
        self.assertEqual([packet['utc'] for packet in packets[1:3]], [100, 101])
        self.assertEqual([packet['monotonic'] for packet in packets[1:3]], [10, 11])
        self.assertEqual(packets[2]['repeatCount'], 1)
        metric = packets[-1]['metrics'][0]
        self.assertEqual((metric['count'], metric['sum'], metric['first'], metric['last']), (2, 6, 2, 4))
        self.assertEqual((metric['firstUtc'], metric['maxUtc']), (100, 101))
        self.assertEqual(packets[-1]['dropped'], 0)
        self.assertTrue(packets[-1]['final'])
        self.assertEqual(value.channel.saved[value.slot], packets[-1]['sequence'])

    def testUnsafePayloadsAndNonFiniteValuesAreDiscarded(self):
        channel = _channel()
        producer._producer = producer._Producer(channel, 'UNIT')
        diagnostics.observe('work_ms', float('nan'))
        diagnostics.observe('work_ms', float('inf'))
        diagnostics.observe('work_ms', 2, trace = 'private-account', symbol = 'BTCUSDT',
                            account = 'secret', apiKey = 'secret', message = 'private exception', code = -1121)
        producer._producer.flush()
        record = channel.queue.packets[-1]
        self.assertEqual(record['metrics'][0]['count'], 1)
        self.assertEqual(record['metrics'][0]['tags'], {'symbol': 'BTCUSDT', 'code': -1121})
        self.assertNotIn('secret', json.dumps(record))
        self.assertIsNone(producer._producer.recent[-1][2])

    def testRepeatedIncidentsAreCoalescedAndRecoveryIncludesCount(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        for _ in range(1000):
            value.event('incident', 'fault', None, {})
        self.assertEqual(len(channel.queue.packets), 2)
        value.event('recovery', 'fault', None, {})
        self.assertEqual(channel.queue.packets[-1]['repeatCount'], 999)

    def testAccountOwnedOrderFailuresBypassGeneralCacheAndRecoverAfterThreeHundredOrders(self):
        channel = _channel()
        value = producer._Producer(channel, 'TRADEMANAGER')
        producer._producer = value
        tags = {'symbol': 'BTCUSDT', 'stage': 'create', 'reason': 'VIRTUALRANDOM'}
        for index in range(300):
            diagnostics.incident('order_request_failed', trace = '%016x' % index, **tags)
        self.assertEqual(value.events, {})
        self.assertEqual(value.eventNames, {})
        self.assertLessEqual(len(value.traces), 256)
        diagnostics.recover('order_request_failed', trace = '%016x' % 299, **tags)
        recovery = channel.queue.packets[-1]
        self.assertEqual((recovery['kind'], recovery['name'], recovery['trace'], recovery['repeatCount']),
                         ('recovery', 'order_request_failed', '%016x' % 299, 0))
        # Real clearing effects still use the bounded coalescing/recovery path.
        diagnostics.incident('clear_incomplete', trace = '%016x' % 299, symbol = 'BTCUSDT')
        self.assertEqual(len(value.events), 1)
        diagnostics.recover('clear_incomplete', trace = '%016x' % 299, symbol = 'BTCUSDT')
        self.assertEqual(channel.queue.packets[-1]['kind'], 'recovery')
        self.assertEqual(channel.queue.packets[-1]['name'], 'clear_incomplete')
        self.assertEqual(value.events, {})
        self.assertEqual(len([packet for packet in channel.queue.packets
                              if packet.get('name') == 'order_request_failed' and packet['kind'] == 'incident']), 300)

    def testAccountOwnedOrderRecoveryBypassesFullGeneralCacheWithoutEviction(self):
        channel = _channel()
        value = producer._Producer(channel, 'TRADEMANAGER')
        producer._producer = value
        for index in range(256):
            diagnostics.incident('fault', trace = '%016x' % index)
        self.assertEqual(len(value.events), 256)
        diagnostics.incident('order_request_failed', trace = 'a' * 24, stage = 'cancel')
        diagnostics.recover('order_request_failed', trace = 'a' * 24, stage = 'cancel')
        self.assertEqual(channel.queue.packets[-1]['kind'], 'recovery')
        self.assertEqual(channel.queue.packets[-1]['name'], 'order_request_failed')
        self.assertEqual(len(value.events), 256)
        self.assertNotIn('order_request_failed', value.eventNames)

    def testUntracedOrInvalidOrderFailureRetainsNormalCoalescingAndRecovery(self):
        channel = _channel()
        value = producer._Producer(channel, 'TRADEMANAGER')
        producer._producer = value
        for trace in (None, 'invalid-private-identifier'):
            diagnostics.incident('order_request_failed', trace = trace, stage = 'create')
            diagnostics.incident('order_request_failed', trace = trace, stage = 'create')
            self.assertEqual(len(value.events), 1)
            diagnostics.recover('order_request_failed', trace = trace, stage = 'create')
            self.assertIsNone(channel.queue.packets[-1]['trace'])
            self.assertEqual(channel.queue.packets[-1]['repeatCount'], 1)
            self.assertEqual(value.events, {})

    def testNormalRecoveriesDoNotSendIpcAndSymbolsAreIndependent(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        for _ in range(1000):
            value.event('recovery', 'fault', None, {'symbol': 'BTCUSDT'})
        self.assertEqual(len(channel.queue.packets), 1)
        value.event('incident', 'fault', None, {'symbol': 'BTCUSDT'})
        value.event('recovery', 'fault', None, {'symbol': 'ETHUSDT'})
        self.assertEqual(len(channel.queue.packets), 2)
        value.event('recovery', 'fault', None, {'symbol': 'BTCUSDT'})
        self.assertEqual(len(channel.queue.packets), 3)

    def testSuccessfulDetachAcknowledgesAndReusesSlotWithoutCancellingFeeder(self):
        channel = _channel()
        for _ in range(300):
            value = producer._Producer(channel, 'UNIT')
            self.assertEqual(value.slot, 0)
            self.assertTrue(value.close())
        self.assertFalse(channel.queue.cancelled)
        self.assertEqual(sum(channel.inUse), 0)

    def testFailedCollectorDetachesWithoutFeederHangAndExposesLoss(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        channel.state.value = -1
        channel.queue.full = True
        self.assertFalse(value.close())
        self.assertEqual(channel.unsaved[value.slot], 1)
        self.assertTrue(channel.queue.cancelled)

    def testUnsupportedGpuIsAGapNotInventedZero(self):
        resource = sampler.ResourceSampler.__new__(sampler.ResourceSampler)
        resource.gpuTool = None
        result = {'gpus': [], 'coverage': []}
        resource._gpu(result)
        self.assertEqual(result['gpus'], [])
        self.assertEqual(result['coverage'][0]['status'], 'unsupported')

    def testMemoryGrowthIsUnconfirmedAndDetailedInspectionIsOptInAndRateLimited(self):
        resource = sampler.ResourceSampler.__new__(sampler.ResourceSampler)
        resource.settings = normalize()
        resource.history = {7: deque((index * 30, (100 + index * 5) * 1024 ** 2, 2) for index in range(5))}
        resource.peaks, resource.detailTimes = {}, {}
        process = mock.Mock()
        process.memory_full_info.return_value = SimpleNamespace(uss = 10, pss = 20, swap = 0,
                                                                 private = 11, data = 30, path = 'private_path')
        item = {'pid': 7, 'rssBytes': 120 * 1024 ** 2, 'threads': 2}
        result = {'coverage': []}
        resource._memoryTrend(process, item, 120, result)
        self.assertEqual(item['memoryGrowth'], 'sustained_growth')
        self.assertEqual(item['memoryGrowthCause'], 'unconfirmed')
        self.assertEqual(item['memoryDetailStatus'], 'disabled')
        process.memory_full_info.assert_not_called()
        resource.settings['memoryDetails'] = True
        resource._memoryTrend(process, item, 120, result)
        self.assertEqual(item['memoryDetailStatus'], 'available')
        self.assertEqual(item['peakRssBytes'], 120 * 1024 ** 2)
        self.assertNotIn('path', item['memoryDetails'])
        resource._memoryTrend(process, item, 150, result)
        self.assertEqual(item['memoryDetailStatus'], 'rate_limited')
        process.memory_full_info.assert_called_once()

    def testMemoryDetailUnsupportedFailureIsACoverageGap(self):
        resource = sampler.ResourceSampler.__new__(sampler.ResourceSampler)
        resource.settings = normalize({'memoryDetails': True})
        resource.history = {7: deque((index * 30, (100 + index * 5) * 1024 ** 2, 2) for index in range(5))}
        resource.peaks, resource.detailTimes = {}, {}
        process = mock.Mock()
        process.memory_full_info.side_effect = PermissionError('private path')
        item = {'pid': 7, 'rssBytes': 120 * 1024 ** 2, 'threads': 2}
        result = {'coverage': []}
        resource._memoryTrend(process, item, 120, result)
        self.assertEqual(item['memoryDetailStatus'], 'unavailable')
        self.assertEqual(result['coverage'][0]['reason'], 'PermissionError')
        self.assertNotIn('private path', json.dumps(result))

    def testRepeatedFaultsAreIncludedInFinalPartialSummary(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        for _ in range(7):
            value.event('incident', 'fault', None, {})
        value.flush(final = True)
        self.assertEqual(channel.queue.packets[-1]['events'][0]['repeatCount'], 6)

    def testWindowRejectsInvalidRange(self):
        with self.assertRaises(ValueError):
            diagnostics.inspect('unused', 'live', 2, 1)
        with self.assertRaises(ValueError):
            diagnostics.inspect('unused', 'live', float('nan'), 1)

    def testRateMetricsHaveRateUnitsAndAreExcludedFromLatencyClassification(self):
        for name, expected in (('db.bytes_per_s', 'bytes/s'), ('db.rows_per_s', 'rows/s'),
                                ('db.krows_per_s', 'krows/s'), ('db.write_mb_per_s', 'MB/s'),
                                ('research_units_per_second', 'units/s'), ('work.events_per_s', 'count/s')):
            self.assertEqual(storage._unit(name), expected)
            self.assertEqual(storage._bottlenecks([{'name': name, 'p95': 100}]), [])

    def testAccumulatedCounterTotalsUseSumAndProducerWindowDenominator(self):
        names = ('market_stream_publish_attempt', 'market_provisional_close_prepared',
                 'market_verified_zero_publish_attempt', 'market_duplicate',
                 'analysis_rows_generated', 'analysis_dispatch_attempts')
        units = ('attempts', 'preparations', 'attempts', 'events', 'rows', 'attempts')
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        diagnostics.observe_many(names, (100,) * len(names))
        diagnostics.observe_many(names, (200,) * len(names))
        with mock.patch.object(producer.time, 'monotonic', return_value = value.since + 60):
            value.flush()
        packet = value.channel.queue.packets[-1]
        self.assertEqual(packet['throughputBasis'], 'observation_count_per_producer_window_second')
        for metric, unit in zip(packet['metrics'], units):
            metric['elapsed_s'] = packet['elapsed_s']
            storage._describeMetric(metric)
            self.assertEqual(metric['count'], 2)
            self.assertEqual(metric['observationCount'], 2)
            self.assertEqual(metric['sum'], 300)
            self.assertEqual(metric['total'], 300)
            self.assertEqual(metric['denominator_s'], 60)
            self.assertEqual(metric['denominatorBasis'], 'sum_of_producer_windows_containing_this_series')
            self.assertAlmostEqual(metric['observationRate_per_s'], 2 / 60)
            self.assertEqual(metric['total_per_s'], 5)
            self.assertEqual(metric['unit'], unit)
            self.assertEqual(metric['totalRateUnit'], unit + '/s')
        zero = {'name': 'analysis_rows_generated', 'count': 1, 'sum': 100, 'elapsed_s': 0}
        storage._describeMetric(zero)
        self.assertIsNone(zero['observationRate_per_s'])
        self.assertIsNone(zero['total_per_s'])

    def testRepeatedSafeTagsReuseCacheWithoutStoringForbiddenTags(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        for _ in range(100):
            value.observe('work_ms', 1, None, {'symbol': 'BTCUSDT', 'stage': 'analysis'})
        self.assertEqual(len(value.fast), 1)
        with mock.patch.object(producer, '_tags', side_effect = AssertionError('cache missed')):
            value.observe('work_ms', 1, None, {'symbol': 'BTCUSDT', 'stage': 'analysis'})
        value.observe('work_ms', 1, None, {'account': 'must_not_cache'})
        self.assertNotIn('must_not_cache', repr(value.fast))

    def testBatchMetricsAndOrderedContextEqualIndividualObservations(self):
        names = ('one_ms', 'two_ms', 'three_ms')
        tags = {'symbol': 'BTCUSDT', 'type': 'sampled'}
        trace = diagnostics.trace_id('BTCUSDT', 1)
        single = producer._Producer(_channel(), 'SINGLE')
        batch = producer._Producer(_channel(), 'BATCH')
        producer._producer = batch
        for index in range(1000):
            values = (index, index * 2, index / 2)
            for name, value in zip(names, values):
                single.observe(name, value, trace, tags)
            diagnostics.observe_many(names, values, trace = trace, **tags)
        keys = ('count', 'sum', 'avg', 'p95', 'p99', 'max', 'sampleCount', 'percentilesApproximate')
        self.assertEqual(set(single.series), set(batch.series))
        for key in single.series:
            left, right = single.series[key].summary(1), batch.series[key].summary(1)
            self.assertEqual({key: left[key] for key in keys}, {key: right[key] for key in keys})
        self.assertEqual([item[:4] for item in single.recent], [item[:4] for item in batch.recent])
        self.assertEqual(len(batch.batches), 1)

    def testBatchReusesNamesTagsAndOnlyAcquiresOneLock(self):
        names = ('one_ms', 'two_ms', 'three_ms', 'four_ms', 'five_ms', 'six_ms', 'seven_ms')
        value = producer._Producer(_channel(), 'BATCH')
        producer._producer = value
        diagnostics.observe_many(names, (1,) * 7, symbol = 'BTCUSDT')
        lock = mock.Mock(wraps = threading.Lock())
        value.lock = lock
        with mock.patch.object(producer, '_tags', side_effect = AssertionError('cache missed')), \
             mock.patch.object(producer, '_name', side_effect = AssertionError('names cache missed')):
            diagnostics.observe_many(names, (2,) * 7, symbol = 'BTCUSDT')
        lock.acquire.assert_called_once_with(False)
        lock.release.assert_called_once()
        self.assertTrue(all(aggregate.count == 2 for aggregate in value.series.values()))

    def testBatchShapeNonFiniteAndAllValidSeriesAreObserved(self):
        value = producer._Producer(_channel({'maxSeries': 8}), 'BATCH')
        producer._producer = value
        diagnostics.observe_many(('invalid_ms',), (float('nan'),))
        value.flush()
        self.assertEqual(value.channel.queue.packets[-1]['metrics'], [])
        diagnostics.observe_many(('bad_shape_ms',), ())
        self.assertNotIn('bad_shape_ms', repr(value.series))
        names = tuple('stage' + str(index) + '_ms' for index in range(10))
        diagnostics.observe_many(names, (1,) * 10)
        self.assertEqual(len(value.series), 10)
        self.assertEqual(value.dropped, 0)
        value.lock.acquire()
        try:
            diagnostics.observe_many(names, (1,) * 10)
        finally:
            value.lock.release()
        self.assertEqual(value.dropped, 0)
        value.flush()
        self.assertEqual(value.channel.queue.packets[-1]['dropped'], 0)
        self.assertTrue(all(row['count'] == 2 for row in value.channel.queue.packets[-1]['metrics']))

    def testHotCallsAvoidPidSyscallsAndForkResetRemovesInheritedProducer(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        with mock.patch.object(producer.os, 'getpid', side_effect = AssertionError('pid syscall')):
            self.assertTrue(diagnostics.enabled())
            diagnostics.observe('one_ms', 1)
            diagnostics.observe_many(('two_ms', 'three_ms'), (2, 3))
            diagnostics.incident('fault', symbol = 'BTCUSDT')
            diagnostics.recover('fault', symbol = 'BTCUSDT')
        self.assertEqual(sum(aggregate.count for aggregate in value.series.values()), 3)
        producer._afterFork()
        self.assertFalse(diagnostics.enabled())
        self.assertIsNone(diagnostics.channel())

    def testRepeatedIncidentAvoidsClocksAndRetainsAllOccurrences(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        diagnostics.incident('fault', symbol = 'BTCUSDT')
        with mock.patch.object(producer.time, 'monotonic', side_effect = AssertionError('clock syscall')):
            for _ in range(100):
                diagnostics.incident('fault', symbol = 'BTCUSDT')
        value.flush()
        self.assertEqual(value.channel.queue.packets[-1]['events'][0]['repeatCount'], 100)

    def testFinalAckPublicationCannotBeMistakenForMissingStorageAck(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        class ReceiveOnRead(list):
            pending = None
            def __getitem__(self, index):
                if self.pending is not None:
                    channel.saved[index] = self.pending
                    return self.pending
                return super().__getitem__(index)
        channel.received = ReceiveOnRead(channel.received)
        def putFinal(packet, timeout = None):
            channel.queue.packets.append(packet)
            channel.received.pending = packet['sequence']
        channel.queue.put = putFinal
        self.assertTrue(value.close())
        self.assertEqual(channel.unsaved[value.slot], 0)

    def testUnexpectedFinalFlushFailureRetainsLossFlagAndDoesNotJoinFeeder(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        with mock.patch.object(value, 'flush', side_effect = RuntimeError('private failure')):
            self.assertFalse(value.close())
        self.assertEqual(channel.unsaved[value.slot], 1)
        self.assertEqual(channel.finalFailures[value.slot], 5)
        self.assertTrue(channel.queue.cancelled)

    def testLargeFlushBuildsOutsideObservationLockAndFinalWindowKeepsNewSamples(self):
        value = producer._Producer(_channel(), 'UNIT')
        for index in range(552):
            value.observe('stage' + str(index) + '_ms', index, None, {})
        aggregate = next(iter(value.series.values()))
        original = aggregate.summary
        entered, release = threading.Event(), threading.Event()
        failures = []
        def slowSummary(elapsed):
            entered.set()
            if not release.wait(3):
                raise RuntimeError('summary test release missing')
            return original(elapsed)
        def flush():
            try:
                value.flush()
            except Exception as error:
                failures.append(type(error).__name__)
        with mock.patch.object(aggregate, 'summary', side_effect = slowSummary):
            worker = _REAL_THREAD(target = flush, daemon = True)
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                value.observe('next_ms', 7, None, {})
                value.observe_many(('next2_ms', 'next3_ms'), (8, 9), None, {})
                self.assertEqual(value.dropped, 0)
                self.assertEqual(sum(item.count for item in value.series.values()), 3)
            finally:
                release.set()
                worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(sum(item['count'] for item in value.channel.queue.packets[-1]['metrics']), 552)
        self.assertTrue(value.close())
        final = value.channel.queue.packets[-1]
        self.assertTrue(final['final'])
        self.assertEqual({item['name'] for item in final['metrics']}, {'next_ms', 'next2_ms', 'next3_ms'})
        self.assertEqual(sum(item['count'] for item in final['metrics']), 3)
        self.assertEqual(final['dropped'], 0)

    def testRecoveryDuringSummaryCannotOvertakeDetachedIncidentRepeats(self):
        value = producer._Producer(_channel(), 'UNIT')
        value.observe('work_ms', 1, None, {})
        value.event('incident', 'fault', None, {})
        value.event('incident', 'fault', None, {})
        aggregate = next(iter(value.series.values()))
        original = aggregate.summary
        entered, release = threading.Event(), threading.Event()
        def slowSummary(elapsed):
            entered.set()
            release.wait(3)
            return original(elapsed)
        with mock.patch.object(aggregate, 'summary', side_effect = slowSummary):
            worker = _REAL_THREAD(target = value.flush, daemon = True)
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                value.event('recovery', 'fault', None, {})
                self.assertEqual([item['kind'] for item in value.channel.queue.packets], ['register', 'incident'])
            finally:
                release.set()
                worker.join(3)
        self.assertFalse(worker.is_alive())
        packets = value.channel.queue.packets
        self.assertEqual([item['kind'] for item in packets], ['register', 'incident', 'summary', 'recovery'])
        self.assertEqual(packets[2]['events'][0]['repeatCount'], 1)
        self.assertLess(packets[2]['sequence'], packets[3]['sequence'])
        self.assertEqual(packets[3]['repeatCount'], 0)
        self.assertEqual(value.dropped, 0)

    def testFailedDetachedWindowCarriesExistingAndConcurrentLossExactlyOnce(self):
        channel = _channel()
        value = producer._Producer(channel, 'UNIT')
        for _ in range(100):
            value.observe('work_ms', 1, None, {})
        value.lock.acquire()
        try:
            for _ in range(4):
                value.observe('already_busy_ms', 1, None, {})
        finally:
            value.lock.release()
        aggregate = next(iter(value.series.values()))
        original = aggregate.summary
        entered, release = threading.Event(), threading.Event()
        def slowSummary(elapsed):
            entered.set()
            release.wait(3)
            return original(elapsed)
        with mock.patch.object(aggregate, 'summary', side_effect = slowSummary):
            worker = _REAL_THREAD(target = value.flush, daemon = True)
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                value.observe('next_ms', 7, None, {})
                value.lock.acquire()
                try:
                    for _ in range(3):
                        value.observe('new_busy_ms', 1, None, {})
                finally:
                    value.lock.release()
                channel.queue.full = True
            finally:
                release.set()
                worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(value.dropped, 105)  # 100 old + 4 buffered samples + 1 failed envelope.
        self.assertEqual(value.totalDropped, 105)
        channel.queue.full = False
        value.flush()
        packet = channel.queue.packets[-1]
        self.assertEqual(packet['dropped'], 105)
        self.assertEqual(packet['totalDropped'], 105)
        self.assertEqual(packet['metrics'][0]['name'], 'next_ms')
        self.assertEqual(packet['metrics'][0]['count'], 1)
        self.assertEqual(packet['metrics'][1]['name'], 'new_busy_ms')
        self.assertEqual(packet['metrics'][1]['count'], 3)
        self.assertEqual(value.dropped, 0)

    def testFinalFlushWaitsForPeriodicPacketAndRetainsFinalAck(self):
        value = producer._Producer(_channel(), 'UNIT')
        value.observe('old_ms', 1, None, {})
        aggregate = next(iter(value.series.values()))
        original = aggregate.summary
        entered, release, closing = threading.Event(), threading.Event(), threading.Event()
        result = []
        def slowSummary(elapsed):
            entered.set()
            release.wait(3)
            return original(elapsed)
        def close():
            closing.set()
            result.append(value.close())
        with mock.patch.object(aggregate, 'summary', side_effect = slowSummary):
            periodic = _REAL_THREAD(target = value.flush, daemon = True)
            periodic.start()
            finalizer = None
            try:
                self.assertTrue(entered.wait(2))
                value.observe('final_ms', 2, None, {})
                finalizer = _REAL_THREAD(target = close, daemon = True)
                finalizer.start()
                self.assertTrue(closing.wait(2))
                self.assertFalse(any(item.get('final') for item in value.channel.queue.packets))
            finally:
                release.set()
                periodic.join(3)
                if finalizer is not None:
                    finalizer.join(3)
        self.assertFalse(periodic.is_alive())
        self.assertFalse(finalizer.is_alive())
        self.assertEqual(result, [True])
        summaries = [item for item in value.channel.queue.packets if item['kind'] == 'summary']
        self.assertEqual([item['final'] for item in summaries], [False, True])
        self.assertEqual(summaries[0]['metrics'][0]['name'], 'old_ms')
        self.assertEqual(summaries[1]['metrics'][0]['name'], 'final_ms')
        self.assertLess(summaries[0]['sequence'], summaries[1]['sequence'])
        self.assertEqual(value.channel.saved[value.slot], summaries[1]['sequence'])
        self.assertEqual(value.channel.unsaved[value.slot], 0)

    def testDetachedSummaryConstructionFailureIsCountedAndNextWindowSurvives(self):
        value = producer._Producer(_channel(), 'UNIT')
        value.observe('old_ms', 3, None, {})
        aggregate = next(iter(value.series.values()))
        with mock.patch.object(aggregate, 'summary', side_effect = RuntimeError('summary failed')):
            self.assertIsNone(value.flush())
        self.assertEqual(value.dropped, 2)  # One detached observation and one failed envelope.
        self.assertEqual(value.totalDropped, 2)
        self.assertIsNone(value.deferred)
        value.observe('next_ms', 4, None, {})
        value.flush()
        packet = value.channel.queue.packets[-1]
        self.assertEqual(packet['dropped'], 2)
        self.assertEqual(packet['metrics'][0]['name'], 'next_ms')
        self.assertEqual(packet['metrics'][0]['count'], 1)


class DiagnosticsStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix = 'diagnostics-test-', dir = Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def makeStorage(self, run = '20200101T000000Z-000000000001', settings = None):
        value = storage.Storage(self.root, 'live', run, normalize(settings))
        self.addCleanup(value.finish)
        return value

    def summary(self, value = 4, utc = None):
        return {'kind': 'summary', 'utc': time.time() if utc is None else utc,
                'process': 'MAIN', 'elapsed_s': 2, 'dropped': 0,
                'metrics': [{'name': 'analysis.elapsed_ms', 'tags': {}, 'count': 2,
                             'sum': value * 2, 'avg': value, 'p95': value, 'p99': value,
                             'max': value, 'sampleCount': 2, 'percentilesApproximate': False}]}

    def testLifecycleStorageInspectionAndCliKeepFullCountsBeyondDetailCap(self):
        from common.diagnostics import cli
        value = self.makeStorage()
        now = time.time()
        common = dict(kind='evidence', utc=now, process='TRADEMANAGER', repeatCount=1)
        rows = [dict(common, name='decision_detail', trace=diagnostics.trace_id('decision', index),
                     tags=dict(worker='opaque', symbol='BTCUSDT', stage='evaluated', reason='no_signal'))
                for index in range(2050)]
        orderTrace = diagnostics.trace_id('order', 1)
        rows.extend(dict(common, name='decision_skipped', tags=dict(worker='skip'+str(index),
            symbol='BTCUSDT', reason='expired_time')) for index in range(1050))
        rows.extend([dict(common, name='order_detail', trace=orderTrace,
                          tags=dict(worker='opaque', symbol='BTCUSDT', stage='partial_fill',
                                    result='PARTIALLY_FILLED', fillRatio=.5, remainingQuantity=10,
                                    configurationTrace=diagnostics.trace_id('configuration', 1))),
                     dict(common, name='configuration_switch', tags=dict(stage='before', reason='configuration_requested')),
                     dict(common, name='configuration_switch', tags=dict(stage='after', reason='configuration_loaded')),
                     dict(common, name='clear_risk', tags=dict(reason='uncertain'))])
        for index in range(0, len(rows), 64):
            self.assertTrue(value.write(dict(kind='evidence_batch', records=rows[index:index+64])))
        flags = dict(tradable=True, currencyAnalysisReady=False, tradeConfigurationReady=True,
                     openOrderReady=False, marginModeMatches=True, leverageMatches=False)
        self.assertTrue(value.write(dict(kind='status', name='accounts', utc=now, observedUtc=now,
            process='TRADEMANAGER', snapshot='a'*24, batch=0, batches=1, totalRows=1, rows=[
                dict(worker='opaque', virtual=True, tradeStatus=True, positions={'BTCUSDT': dict(flags)})])))
        value.finish()
        report = diagnostics.inspect(self.root, 'live', now-1, now+1)
        self.assertEqual(report['lifecycleSummary']['decisionObservations'], 2050)
        self.assertEqual(report['lifecycleSummary']['configurationChanges'], 1)
        self.assertEqual(report['lifecycleSummary']['ordersObserved'], 1)
        self.assertTrue(report['evidenceDisplay']['truncated'])
        self.assertEqual(report['evidenceDisplay']['omittedRecords']['decision'], 2)
        self.assertEqual(report['evidenceDisplay']['omittedRecords']['routine_skip'], 26)
        self.assertNotIn('evidence_output_truncated', report['errors'])
        self.assertEqual(report['health']['producerDropped'], 0)
        self.assertTrue(report['evidenceCounts']['exact'])
        order = next(row for row in report['evidence'] if row['name'] == 'order_detail')
        self.assertEqual(order['tags']['fillRatio'], .5)
        self.assertNotIn('remainingQuantity', order['tags'])
        self.assertTrue(any(row['name'] == 'clear_risk' for row in report['evidence']))
        # Real CLI JSON performs a fresh read through the shared inspection API.
        output, _ = cli.runDiagnostics(self.root, 'live', ['--json', '--full'])
        document = json.loads(output)
        self.assertEqual(document['lifecycleSummary']['decisionObservations'], 2050)
        self.assertEqual(document['lifecycleSummary']['configurationChanges'], 1)
        position = document['liveStatus']['accounts'][0]['positions']['BTCUSDT']
        self.assertEqual({key: position[key] for key in flags}, flags)
        self.assertTrue(any(row['name'] == 'order_detail' for row in document['evidence']))
        self.assertTrue(any(row['name'] == 'decision_detail' for row in document['evidence']))
        self.assertTrue(any(row['name'] == 'clear_risk' for row in document['evidence']))
        compact = cli.compact(document)
        self.assertEqual(compact['lifecycleSummary']['decisionObservations'], 2050)
        self.assertTrue(any(row['name'] == 'clear_risk' for row in compact['evidence']))

    def testStorageFailureIsContainedAndCounted(self):
        value = self.makeStorage()
        with mock.patch.object(value, '_append', side_effect = OSError('private path must not be recorded')):
            self.assertFalse(value.write(self.summary()))
        self.assertEqual(value.dropped, 1)
        self.assertIn('storage_write_failed', value.warnings)

    def testFaultRepeatRecoveryLinksAndMonotonicDuration(self):
        value = self.makeStorage()
        event = {'kind': 'incident', 'name': 'fault', 'process': 'MAIN', 'instance': 'x',
                 'trace': None, 'eventId': 'a', 'monotonic': 10, 'utc': time.time(), 'recent': []}
        self.assertTrue(value.write(event))
        self.assertTrue(value.write({**event, 'eventId': 'b', 'monotonic': 12, 'repeatCount': 2}))
        self.assertTrue(value.write({**event, 'kind': 'recovery', 'eventId': 'c', 'monotonic': 15, 'repeatCount': 1}))
        records = [json.loads(line) for path in paths_for(value.directory, '*.abnormal.*.jsonl')
                   for line in _readText(path).splitlines()]
        self.assertEqual(records[-1]['incidentId'], 'a')
        self.assertEqual(records[-1]['duration_s'], 5)
        self.assertEqual(records[-1]['occurrences'], 4)

    def testExpectedRejectionsDoNotConsumeAbnormalCapacityAndKeepIndexedRecoveryLinks(self):
        value = self.makeStorage()
        now = time.time()
        base = {'kind': 'incident', 'name': 'order_request_failed', 'process': 'TRADEMANAGER',
                'instance': 'worker', 'monotonic': 10, 'utc': now, 'recent': [], 'repeatCount': 1,
                'tags': {'symbol': 'BTCUSDT', 'stage': 'create', 'reason': 'VIRTUALRANDOM'}}
        for index in range(300):
            self.assertTrue(value.write({**base, 'trace': '%016x' % index, 'eventId': 'expected-' + str(index)}))
        self.assertEqual(len(value.active), 0)
        self.assertNotIn('active_incident_capacity_exceeded', value.warnings)
        self.assertEqual(value.series.connection.execute('SELECT COUNT(*) FROM expected_links').fetchone()[0], 300)
        first = {**base, 'trace': '%016x' % 0, 'eventId': 'recovered', 'kind': 'recovery',
                 'monotonic': 20, 'repeatCount': 0}
        self.assertTrue(value.write(first))
        recovered = [json.loads(line) for path in paths_for(value.directory, '*.abnormal.*.jsonl')
                     for line in _readText(path).splitlines()][-1]
        self.assertEqual(recovered['incidentId'], 'expected-0')
        self.assertTrue(recovered['expectedOutcome'])
        self.assertEqual(recovered['level'], 'TRACE')
        self.assertEqual(value.series.connection.execute('SELECT COUNT(*) FROM expected_links').fetchone()[0], 299)
        self.assertTrue(paths_for(value.directory, '*.trace_events.*.jsonl'))
        self.assertTrue(value.write({**base, 'name': 'clear_incomplete', 'trace': '%016x' % 0,
                                     'eventId': 'real-effect', 'tags': {'symbol': 'BTCUSDT'}}))
        self.assertEqual(len(value.active), 1)

    def testExpectedRequestAndActualClearRemainOneEpisodeWithIndependentRecovery(self):
        from common.diagnostics.series import event_history
        value = self.makeStorage()
        now = time.time()
        request = {'kind': 'incident', 'name': 'order_request_failed', 'process': 'TRADEMANAGER',
                   'instance': 'worker', 'monotonic': 1, 'utc': now, 'repeatCount': 1,
                   'trace': 'a' * 24, 'eventId': 'request',
                   'tags': {'symbol': 'BTCUSDT', 'stage': 'create', 'code': 'GTX_REJECTED'}}
        clear = {**request, 'name': 'clear_incomplete', 'eventId': 'clear', 'tags': {'symbol': 'BTCUSDT'}}
        self.assertTrue(value.write(request))
        self.assertTrue(value.write(clear))
        self.assertEqual(len(value.active), 1)
        value.series.flush(force = True)
        error = event_history(self.root, 'live', now - 1, now + 1, level = 'ERROR')
        self.assertEqual(error['counts']['incidents'], 1)
        self.assertTrue(value.write({**request, 'kind': 'recovery', 'eventId': 'request-recovery', 'repeatCount': 0}))
        self.assertEqual(len(value.active), 1)
        self.assertTrue(value.write({**clear, 'kind': 'recovery', 'eventId': 'clear-recovery', 'repeatCount': 0}))
        self.assertEqual(len(value.active), 0)
        value.series.flush(force = True)
        combined = event_history(self.root, 'live', now - 1, now + 1)
        self.assertEqual(combined['counts'], {'incidents': 1, 'occurrences': 1, 'recoveries': 1})
        # Responses are observations of attempts; a first-failure incident is
        # one episode even when the authoritative response count is larger.
        packet = self.summary(utc = now)
        packet['metrics'] = [{'name': 'order_response', 'tags': {'stage': 'create'},
                              'count': 8, 'sum': 36, 'avg': 4.5, 'max': 8}]
        self.assertTrue(value.write(packet))
        value.series.flush(force = True)
        from common.diagnostics.series import query
        response = query(self.root, 'live', now - 60, now + 60, metric = 'order_response')
        self.assertEqual(sum(point['count'] for row in response['series'] for point in row['points']), 8)

    def testHourlyDailyRollupAndPreviousRunComparison(self):
        first = self.makeStorage()
        first.write(self.summary(4))
        first.finish()
        second = self.makeStorage('20200101T000001Z-000000000002')
        second.write(self.summary(8))
        second.finish()
        result = diagnostics.inspect(self.root, 'live', time.time() - 60, time.time() + 1)
        self.assertEqual(result['status'], 'available')
        self.assertEqual(result['comparison']['status'], 'available')
        self.assertEqual(result['comparison']['metrics'][0]['changePercent'], 100)
        self.assertTrue(paths_for(second.directory, '*.hourly.*.jsonl'))
        self.assertTrue(paths_for(second.directory, '*.daily.*.jsonl'))

    def testResourceRollupsKeepObservedPeaksAndExplicitUncertainty(self):
        value = self.makeStorage()
        for rss in (100, 200, 150):
            self.assertTrue(value.write({'kind': 'resource', 'utc': time.time(),
                                         'system': {'cpuPercent': 5, 'ramAvailableBytes': 1000},
                                         'processes': [{'process': 'MAIN', 'rssBytes': rss, 'cpuPercent': 10}],
                                         'gpus': [{'index': 0, 'vramUsedMiB': 4}], 'coverage': []}))
        value.finish()
        packet = json.loads(_readText(paths_for(value.directory, '*.daily.*.jsonl')[0]).splitlines()[-1])
        self.assertEqual(packet['resources']['processes']['MAIN']['rssBytes'], 200)
        self.assertEqual(packet['resources']['samples'], 3)
        self.assertIn('unobserved transient peaks', packet['resources']['semantics'])

    def testUnconfirmedFinalProducerRemainsVisibleInOfflineInspection(self):
        value = self.makeStorage()
        value.write(self.summary())
        value.finish(producerStatus = {'confirmed': False, 'activeSlots': [3], 'unsavedSlots': [3],
                                        'attachFailures': 0, 'finalFailures': {'3': 'storage_ack_missing'}})
        result = diagnostics.inspect(self.root, 'live', time.time() - 60, time.time() + 1)
        self.assertEqual(result['status'], 'partial')
        self.assertIn('producer_final_records_unconfirmed', result['errors'])
        self.assertEqual(result['health']['producerFinalization'][0]['finalFailures'], {'3': 'storage_ack_missing'})
        # A producer ACK failure and a final rollup storage failure are distinct;
        # both must remain partial after the collector's metadata is persisted.
        second = self.makeStorage('20200101T000001Z-000000000002')
        finalPacket = self.summary()
        second.write(finalPacket)
        second.totalBytes = 20_000_000_000
        second.finish(producerStatus = {'confirmed': True, 'activeSlots': [], 'unsavedSlots': [],
                                         'attachFailures': 0, 'finalFailures': {}})
        result = diagnostics.inspect(self.root, 'live', finalPacket['utc'], time.time() + 1)
        self.assertEqual(result['status'], 'partial')
        self.assertGreater(result['health']['storageDropped'], 0)
        self.assertTrue(result['health']['producerFinalization'][0]['confirmed'])
        self.assertNotIn('producer_final_records_unconfirmed', result['errors'])
        third = self.makeStorage('20200101T000002Z-000000000003')
        finalPacket = self.summary()
        third.write(finalPacket)
        with mock.patch.object(third, '_append', side_effect = OSError('private disk path')):
            third.finish(producerStatus = {'confirmed': True, 'activeSlots': [], 'unsavedSlots': [],
                                            'attachFailures': 0, 'finalFailures': {}})
        result = diagnostics.inspect(self.root, 'live', finalPacket['utc'], time.time() + 1)
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['runs'][0]['status'], 'failed')
        self.assertIn('final_storage_write_failed', result['runs'][0]['warnings'])
        self.assertNotIn('private disk path', json.dumps(result))

    def testAdjacentHalfOpenHourWindowsCountBoundaryOnceAndEmptyWindowReadsNothing(self):
        value = self.makeStorage()
        boundary = int(time.time() // 3600) * 3600
        value.write(self.summary(2, boundary - 1))
        value.write(self.summary(4, boundary))
        value.finish()
        before = diagnostics.inspect(self.root, 'live', boundary - 3600, boundary)
        after = diagnostics.inspect(self.root, 'live', boundary, boundary + 3600)
        combined = diagnostics.inspect(self.root, 'live', boundary - 3600, boundary + 3600)
        self.assertEqual(before['health']['recordsRead'], 1)
        self.assertEqual(after['health']['recordsRead'], 1)
        self.assertEqual(before['metrics'][0]['avg'], 2)
        self.assertEqual(after['metrics'][0]['avg'], 4)
        self.assertEqual(before['metrics'][0]['count'] + after['metrics'][0]['count'], combined['metrics'][0]['count'])
        self.assertTrue(before['window']['endExclusive'])
        with mock.patch.object(Path, 'exists', side_effect = AssertionError('empty window scanned files')):
            empty = diagnostics.inspect(self.root, 'live', boundary, boundary)
        self.assertEqual(empty['status'], 'unavailable')
        self.assertEqual(empty['health']['recordsRead'], 0)
        self.assertEqual(empty['metrics'], [])
        self.assertEqual(empty['coverage'][0]['reason'], 'empty_window')

    def testRetentionRemovesOnlyOwnedExpiredRecordsAndProtectsUnresolvedEvidence(self):
        first = self.makeStorage()
        stamp = time.time() - 8 * 86400
        first.write(self.summary(4, stamp))
        first.finish()
        owned = first.directory / (time.strftime('%Y%m%dT%H', time.gmtime(stamp)) + '.normal.0.jsonl')
        userFile = first.directory / 'user-notes.jsonl'
        userFile.write_text('keep', encoding = 'utf-8')
        unrelated = self.root / 'logs' / 'manual.log'
        unrelated.write_text('keep', encoding = 'utf-8')
        second = self.makeStorage('20200102T000000Z-000000000002')
        self.assertFalse(owned.exists())
        self.assertTrue(userFile.exists())
        self.assertTrue(unrelated.exists())
        event = {'kind': 'incident', 'name': 'fault', 'process': 'MAIN', 'instance': 'x',
                 'trace': None, 'eventId': 'protected', 'monotonic': 10, 'utc': stamp, 'recent': []}
        second.write(event)
        second.finish()
        protected = paths_for(second.directory, '*.abnormal.*.jsonl')[0]
        self.makeStorage('20200103T000000Z-000000000003')
        self.assertTrue(paths_for(second.directory, '*.abnormal.*.jsonl'))

    def testOverallBudgetIsDecimalAndNeverDeletesOtherOwners(self):
        value = self.makeStorage()
        value.totalBytes = 20_000_000_000
        self.assertFalse(value.write(self.summary()))
        self.assertIn('storage_budget_exhausted', value.warnings)

    def testActualSharedConfigurationPreservesExistingAndUnknownValues(self):
        common = self.root / 'sys' / 'configs' / 'common' / 'system.config'
        common.parent.mkdir(parents = True)
        common.write_text(json.dumps({'custom': {'keep': 1},
                                     'diagnostics': {'enabled': False, 'accountDetails': True,
                                                     'extension': {'keep': [1, 2]}}}), encoding = 'utf-8')
        result = program_config.loadProgramConfig(self.root, 'live-core')
        saved = json.loads(common.read_text(encoding = 'utf-8'))
        self.assertEqual(saved['custom'], {'keep': 1})
        self.assertFalse(result['diagnostics']['enabled'])
        self.assertTrue(saved['diagnostics']['accountDetails'])
        self.assertEqual(saved['diagnostics']['extension'], {'keep': [1, 2]})
        research = program_config.loadProgramConfig(self.root, 'research-core')
        self.assertEqual(result['diagnostics'], research['diagnostics'])


class DiagnosticsSpawnTests(unittest.TestCase):
    def setUp(self):
        diagnostics.detach()
        self.temporary = tempfile.TemporaryDirectory(prefix = 'diagnostics-spawn-', dir = Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.controllers = []
        self.addCleanup(self.closeControllers)

    def closeControllers(self):
        for controller in self.controllers:
            controller.close()

    def startController(self):
        controller = diagnostics.start(self.root, 'research', {'shutdownTimeout_s': 5})
        self.controllers.append(controller)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and controller.channel.state.value == 0:
            time.sleep(.02)
        self.assertEqual(controller.channel.state.value, 1, controller.status)
        return controller

    def testSpawnChildFinalPartialWindowIsSavedAndCollectorIsJoined(self):
        controller = self.startController()
        diagnostics.observe('main.elapsed_ms', 7)
        child = multiprocessing.get_context('spawn').Process(target = _childObserve,
                                                             args = (controller.channel,))
        child.start()
        child.join(15)
        if child.is_alive():
            child.terminate()
            child.join(5)
            self.fail('producer did not exit')
        self.assertEqual(child.exitcode, 0)
        self.assertTrue(controller.close(), controller.status)
        self.assertFalse(controller.process.is_alive())
        self.assertEqual(controller.process.exitcode, 0)
        self.assertTrue(controller.channel.shutdownAck.is_set())
        result = diagnostics.inspect(self.root, 'research', time.time() - 120, time.time() + 1)
        metric = next(item for item in result['metrics'] if item['name'] == 'analysis.elapsed_ms')
        self.assertEqual(metric['count'], 3)
        self.assertEqual(metric['avg'], 4)
        self.assertEqual(metric['max'], 6)
        self.assertEqual(len(result['liveStatus']['analyses']), 2)
        self.assertEqual(result['liveStatus']['coverage']['analyses']['observedBatches'], 2)
        self.assertEqual(result['liveStatus']['analyses'][0]['nnaStatus'][0]['modelStatus'], 'loaded')
        self.assertEqual(result['evidenceCounts']['observations'], 2)
        self.assertNotIn('must_not_record', json.dumps(result))

    def testCollectorEarlyDeathCannotReportSuccessfulShutdown(self):
        controller = self.startController()
        controller.process.terminate()
        controller.process.join(5)
        controller.channel.state.value = -1
        diagnostics.observe('work_ms', 1)
        self.assertFalse(controller.close())
        self.assertFalse(controller.process.is_alive())
        self.assertNotEqual(controller.process.exitcode, 0)
        self.assertFalse(controller.status['complete'])

    def testDisabledStartCreatesNoProcessOrDirectory(self):
        controller = diagnostics.start(self.root, 'live', {'enabled': False})
        self.assertIsNone(controller.process)
        self.assertIsNone(controller.channel)
        self.assertTrue(controller.close())
        self.assertFalse((self.root / 'logs').exists())
