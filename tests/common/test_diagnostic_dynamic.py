"""Memory-only checks for dynamic diagnostic identities and bounded packets."""
import unittest
from unittest import mock

from common import diagnostics
from common.diagnostics import producer
from common.diagnostics.rules import Evaluator
from test_diagnostics import _channel


class DiagnosticDynamicTests(unittest.TestCase):
    def setUp(self):
        self.previous = producer._producer
        producer._producer = None
        self.addCleanup(setattr, producer, '_producer', self.previous)
        for target in ('Thread',):
            patcher = mock.patch.object(producer.threading, target)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(producer, 'Finalize')
        patcher.start()
        self.addCleanup(patcher.stop)

    def current(self):
        value = producer._Producer(_channel(), 'UNIT')
        producer._producer = value
        return value

    def evidencePackets(self, value):
        rows = []
        for packet in value.channel.queue.packets:
            if packet['kind'] == 'evidence':
                rows.append(packet)
            elif packet['kind'] == 'evidence_batch':
                self.assertLessEqual(len(packet['records']), 64)
                rows.extend(packet['records'])
        return rows

    def metric(self, name, value=1, **tags):
        return {'name': name, 'avg': value, 'count': 20, 'tags': tags}

    def summary(self, utc, metrics=()):
        return {'kind': 'summary', 'utc': utc, 'process': 'UNIT', 'instance': 'first',
                'metrics': list(metrics), 'dropped': 0}

    def testSeriesSurviveHotCacheBoundsForSingleAndBatchObservations(self):
        value = self.current()
        for index in range(4200):
            diagnostics.observe('single_ms', index, worker='w'+str(index))
            diagnostics.observe_many(('batch_ms',), (index,), worker='w'+str(index))
        diagnostics.observe('single_ms', 4200, worker='w4199')
        diagnostics.observe_many(('batch_ms',), (4200,), worker='w4199')
        self.assertEqual(len(value.series), 8400)
        self.assertEqual((len(value.fast), len(value.batches), value.backlogCapacity), (2048, 1024, 2048))
        value.flush()
        metrics = value.channel.queue.packets[-1]['metrics']
        self.assertEqual(len(metrics), 8400)
        self.assertEqual(sum(row['count'] for row in metrics), 8402)
        self.assertEqual(value.totalDropped, 0)
        for name in ('single_ms', 'batch_ms'):
            last = next(row for row in metrics if row['name'] == name and row['tags']['worker'] == 'w4199')
            self.assertEqual((last['count'], last['sum']), (2, 8399))

    def testAllGeneralIncidentIdentitiesRepeatAndRecoverBeyondOldLimit(self):
        value = self.current()
        for index in range(600):
            for _ in range(2):
                diagnostics.incident('fault', trace='%016x' % index, component='worker')
        self.assertEqual(len(value.events), 600)
        self.assertEqual(value.eventNames, {'fault': 600})
        value.flush()
        summary = value.channel.queue.packets[-1]
        self.assertEqual(sum(row['repeatCount'] for row in summary['events']), 600)
        for index in range(600):
            diagnostics.recover('fault', trace='%016x' % index, component='worker')
        recoveries = [packet for packet in value.channel.queue.packets if packet['kind'] == 'recovery']
        self.assertEqual(len(recoveries), 600)
        self.assertEqual({packet['trace'] for packet in recoveries}, {'%016x' % index for index in range(600)})
        self.assertEqual(value.events, {})
        self.assertEqual(value.eventNames, {})
        self.assertLessEqual(len(value.traces), 256)

    def testEvidenceWindowsRotateWithoutLosingAnyIdentityOrRepetition(self):
        value = self.current()
        scenarios = (('decision_detail', 2051, 'evaluated'), ('order_detail', 1027, 'create'),
                     ('decision_skipped', 1027, 'evaluation'), ('other_evidence', 259, 'check'))
        for name, count, stage in scenarios:
            for index in range(count):
                for _ in range(3):
                    diagnostics.evidence(name, trace='%016x' % index, worker='w'+str(index), stage=stage,
                                         reason='expired_price', apiKey='private-key')
        value.flush()
        rows = self.evidencePackets(value)
        for name, count, _ in scenarios:
            selected = [row for row in rows if row['name'] == name]
            self.assertEqual(sum(row['repeatCount'] for row in selected), count*3)
            self.assertEqual({row['tags']['worker'] for row in selected}, {'w'+str(index) for index in range(count)})
        self.assertEqual(value.totalDropped, 0)
        self.assertNotIn('private-key', repr(rows))

    def testIntermediateEvidenceTransportLossCountsObservations(self):
        value = self.current()
        for index in range(2048):
            for _ in range(2):
                diagnostics.evidence('decision_detail', trace='%016x' % index)
        value.channel.queue.full = True
        diagnostics.evidence('decision_detail', trace='%016x' % 2048)
        self.assertEqual(value.totalDropReasons['transport'], 4096)
        self.assertEqual(value.totalDropReasons['decision_capacity'], 0)
        self.assertEqual(len(value.decisionRows), 1)
        value.channel.queue.full = False
        value.flush()
        self.assertEqual(sum(row['repeatCount'] for row in self.evidencePackets(value)), 1)
        self.assertEqual(value.channel.queue.packets[-1]['totalDropped'], 4096)

    def testIntermediateEvidenceDuringFlushRespectsDeferredQueueAndSequence(self):
        value = producer._Producer(_channel({'queueSize': 8}), 'UNIT')
        producer._producer = value
        diagnostics.observe('work_ms', 1)
        for index in range(2048):
            diagnostics.evidence('decision_detail', trace='%016x' % index)
        original = producer._Aggregate.summary
        def summarize(aggregate, elapsed):
            for index in range(2050):
                diagnostics.evidence('decision_detail', trace='%016x' % (index+2048))
            return original(aggregate, elapsed)
        with mock.patch.object(producer._Aggregate, 'summary', new=summarize):
            value.flush()
        self.assertEqual(value.totalDropReasons['transport'], 1536)
        self.assertIsNone(value.deferred)
        value.flush()
        self.assertEqual(sum(row['repeatCount'] for row in self.evidencePackets(value)), 2562)
        self.assertEqual(value.totalDropped, 1536)
        sequences = [packet['sequence'] for packet in value.channel.queue.packets]
        self.assertEqual(sequences, sorted(sequences))

    def testStatusWindowsRotateAndAllowedNestedCollectionsKeepEveryMember(self):
        value = self.current()
        row = {'positions': {'X'+str(index): {'tradeStatus': True} for index in range(100)},
               'strategyInputsReady': {'s'+str(index): True for index in range(100)},
               'nnaStatus': [{'key': 'n'+str(index), 'inputStatus': 'ready', 'secret': 'private'}
                             for index in range(100)],
               'nnaMissingKeys': ['n'+str(index) for index in range(100)], 'apiKey': 'private'}
        for index in range(300):
            diagnostics.status('accounts', [row], observedUtc=index)
        value.flush()
        packets = [packet for packet in value.channel.queue.packets if packet['kind'] == 'status']
        self.assertEqual(len(packets), 300)
        self.assertEqual([packet['observedUtc'] for packet in packets], list(range(300)))
        for packet in packets:
            self.assertLessEqual(len(packet['rows']), 50)
            clean = packet['rows'][0]
            for key in ('positions', 'strategyInputsReady', 'nnaStatus', 'nnaMissingKeys'):
                self.assertEqual(len(clean[key]), 100)
        self.assertNotIn('private', repr(packets))
        self.assertEqual(value.totalDropped, 0)

    def testRulesObserveEveryMetricAndExpireOnlyInactiveStates(self):
        rules = Evaluator('unused', 'live', {'summaryInterval_s': 60})
        metrics = [self.metric('work_ms', 1, worker='w'+str(index)) for index in range(5000)]
        metrics.append(self.metric('ipc_response_timeouts', 1, worker='last'))
        output = rules.feed(self.summary(0, metrics))
        self.assertEqual([row['name'] for row in output], ['rule.ipc_response_timeouts'])
        self.assertEqual(len(rules.states), 5002)
        self.assertEqual(rules.feed(self.summary(660)), [])
        self.assertEqual(len(rules.states), 2)
        self.assertTrue(next(state for key, state in rules.states.items() if key[0] == 'ipc_response_timeouts')['active'])
        for now in (720, 780):
            output = rules.feed(self.summary(now, [self.metric('ipc_response_timeouts', 0, worker='last')]))
        self.assertEqual([row['kind'] for row in output], ['recovery'])
        self.assertEqual(rules.feed(self.summary(1440)), [])
        self.assertFalse(any(key[0] == 'ipc_response_timeouts' for key in rules.states))

    def testResearchTracksEveryActiveJobAndClearsFinishedJobsAfterRecovery(self):
        rules = Evaluator('unused', 'research', {'summaryInterval_s': 60})
        prefix = [self.metric('unrelated') for _ in range(2048)]
        starts = [self.metric('research_job_started', type='j'+str(index), device='CPU') for index in range(160)]
        self.assertEqual(rules.feed(self.summary(0, prefix+starts)), [])
        self.assertEqual(len(rules.jobs), 160)
        self.assertEqual(rules.feed(self.summary(1860)), [])
        incidents = rules.feed(self.summary(1920))
        self.assertEqual(sum(row['name'] == 'rule.research_progress_unconfirmed' for row in incidents), 160)
        finished = [self.metric('research_job_finished', type='j'+str(index), device='CPU') for index in range(160)]
        recovered = rules.feed(self.summary(1980, prefix+finished))
        self.assertEqual(sum(row['kind'] == 'recovery' for row in recovered), 160)
        self.assertEqual(rules.jobs, {})
        self.assertEqual(rules.feed(self.summary(2040)), [])
