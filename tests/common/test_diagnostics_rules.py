"""Synthetic rule evidence only; no processes, network, storage or trading."""
import unittest

from common.diagnostics.rules import Evaluator, classifyEvent, identity
from common.diagnostics.inspection import assess, eventHistory
from unittest import mock


class DiagnosticsRuleTests(unittest.TestCase):
    def evaluator(self, mode = 'live'):
        return Evaluator('unused', mode, {'summaryInterval_s': 60})

    def resource(self, utc, **system):
        return {'kind': 'resource', 'utc': utc, 'system': system, 'processes': [], 'gpus': []}

    def summary(self, utc, metrics = (), **extra):
        return dict({'kind': 'summary', 'utc': utc, 'process': 'WORKER', 'instance': 'first',
                     'metrics': list(metrics), 'dropped': 0}, **extra)

    def metric(self, name, value, **tags):
        return {'name': name, 'avg': value, 'count': 20, 'sum': value * 20, 'tags': tags}

    def testSustainedPressureEmitsOneEpisodeAndTwoSampleRecovery(self):
        rules = self.evaluator()
        self.assertEqual(rules.feed(self.resource(0, cpuPercent = 99)), [])
        self.assertEqual(rules.feed(self.resource(60, cpuPercent = 99)), [])
        self.assertEqual(rules.feed(self.resource(120, cpuPercent = 99)), [])
        incident = rules.feed(self.resource(180, cpuPercent = 99))
        self.assertEqual([row['kind'] for row in incident], ['incident'])
        self.assertEqual(incident[0]['level'], 'WARNING')
        self.assertEqual(incident[0]['evidence']['firstObservedUtc'], 0)
        self.assertEqual(rules.feed(self.resource(240, cpuPercent = 100)), [])
        self.assertEqual(rules.feed(self.resource(300, cpuPercent = 1)), [])
        recovery = rules.feed(self.resource(360, cpuPercent = 1))
        self.assertEqual([row['kind'] for row in recovery], ['recovery'])
        self.assertEqual(recovery[0]['evidence']['recoveredUtc'], 360)

    def testMissingObservationDoesNotProveSustainedPressureOrRecovery(self):
        rules = self.evaluator()
        rules.feed(self.resource(0, cpuPercent = 99))
        self.assertEqual(rules.feed(self.resource(600, cpuPercent = 99)), [])
        self.assertEqual(rules.feed(self.resource(660)), [])
        self.assertFalse(any(state['active'] for state in rules.states.values()))

    def testFinalProducerExitIsExpectedButUnconfirmedExitIsError(self):
        rules = self.evaluator()
        packet = self.resource(0)
        packet['processes'] = [{'process': 'TM', 'pid': 123, 'alive': False, 'producerFinal': True}]
        self.assertEqual(rules.feed(packet), [])
        packet['processes'][0]['producerFinal'] = False
        result = rules.feed(packet)
        self.assertEqual(result[0]['name'], 'rule.process_unavailable')
        self.assertEqual(result[0]['level'], 'ERROR')

    def testExpectedRejectionDoesNotHideActualClearingEffect(self):
        for reason in ('VIRTUALRANDOM', 'gtx_rejection', 'virtual_random_error'):
            event = {'kind': 'incident', 'name': 'order_request_failed', 'tags': {'reason': reason}}
            self.assertEqual(classifyEvent(event), 'TRACE')
            event['name'] = 'clear_incomplete'
            self.assertEqual(classifyEvent(event), 'ERROR')

    def testOrderRequestAndClearingShareFrequencyIdentityOnlyWithTrace(self):
        request = {'kind': 'incident', 'name': 'order_request_failed', 'trace': 'a' * 16,
                   'process': 'ACCOUNT', 'tags': {'symbol': 'BTCUSDT', 'stage': 'create'}}
        clear = dict(request, name = 'clear_incomplete', tags = {'symbol': 'BTCUSDT'})
        self.assertEqual(identity(request), identity(clear))
        self.assertNotEqual(identity(dict(request, trace = None)), identity(dict(clear, trace = None)))
        report = assess({'status': 'available', 'runs': [{'status': 'running'}],
                         'incidents': [dict(request, eventId = 'request', incidentId = 'request', utc = 10),
                                       dict(clear, eventId = 'clear', incidentId = 'clear', utc = 11)],
                         'health': {}, 'window': {'start': 0, 'end': 60}})
        self.assertEqual(report['health']['incidentCounts']['incidents'], 1)
        self.assertEqual(report['health']['incidentCounts']['occurrences'], 1)
        self.assertEqual(report['health']['level'], 'ERROR')

    def testRelativeLatencyNeedsHealthyWindowsAndDoesNotLearnAbnormalBaseline(self):
        rules = self.evaluator()
        for now in range(0, 300, 60):
            self.assertEqual(rules.feed(self.summary(now, [self.metric('analysis_compute_ms', 100)])), [])
        for now in (300, 360):
            self.assertEqual(rules.feed(self.summary(now, [self.metric('analysis_compute_ms', 2000)])), [])
        result = rules.feed(self.summary(420, [self.metric('analysis_compute_ms', 2000)]))
        self.assertEqual(result[0]['evidence']['healthyBaseline'], 100)
        self.assertEqual(result[0]['evidence']['threshold'], 1000)

    def testExpectedExternalNoTradeAndAbsentMetricsDoNotBecomeFailures(self):
        rules = self.evaluator()
        for now in range(0, 600, 60):
            self.assertEqual(rules.feed(self.summary(now, [self.metric('market_data_missing', 10, reason = 'external_no_trade')])), [])
        self.assertEqual(len(rules.states), 1)  # diagnostics-loss coverage only

    def testMetricPublicationDelayIsAllowedBeforePersistentMissingEvidence(self):
        rules = self.evaluator()
        for now in range(0, 300, 60):
            self.assertEqual(rules.feed(self.summary(now, [self.metric('market_data_missing', 1, stage = 'metric')])), [])
        result = rules.feed(self.summary(300, [self.metric('market_data_missing', 1, stage = 'metric')]))
        self.assertEqual(result[0]['name'], 'rule.market_data_missing')

    def testStateIsBoundedAndCloseEmitsNoFalseRecovery(self):
        rules = self.evaluator()
        rules.limit = 16
        for index in range(700):
            rules.feed(self.summary(index, [self.metric('work_ms', 10, worker = str(index))]))
        self.assertLessEqual(len(rules.states), 16)
        rules.close()
        self.assertEqual(rules.feed(self.resource(1000, cpuPercent = 100)), [])

    def testOldUnresolvedRunIsUnknownAndTruncatedCountsAreLowerBound(self):
        report = assess({'status': 'available', 'runs': [{'status': 'complete'}],
                         'errors': ['incident_output_truncated'], 'health': {},
                         'incidents': [{'name': 'market_db_failure', 'kind': 'incident', 'utc': 10,
                                        'eventId': 'one', 'incidentId': 'one'}]})
        self.assertEqual(report['health']['level'], 'UNKNOWN')
        self.assertEqual(report['health']['observedLevel'], 'ERROR')
        self.assertFalse(report['health']['incidentCounts']['exact'])

    def testRepeatedCumulativeIncidentRowsAreNotSummedTwice(self):
        event = {'name': 'api_request_failure', 'kind': 'incident', 'eventId': 'event',
                 'incidentId': 'event', 'occurrence': 1, 'utc': 0}
        report = assess({'status': 'available', 'runs': [{'status': 'running'}],
                         'health': {}, 'incidents': [event, dict(event, occurrence = 5, utc = 60),
                                                    dict(event, kind = 'recovery', occurrences = 5, utc = 120)]})
        self.assertEqual(report['health']['incidentCounts']['occurrences'], 5)
        self.assertEqual(report['health']['incidentCounts']['recoveries'], 1)
        self.assertEqual(report['health']['level'], 'RECOVERED')

    def testExpectedTraceIncidentDoesNotMakeHealthUnknownOrAbnormal(self):
        report = assess({'status': 'available', 'runs': [{'status': 'running'}],
                         'health': {'unresolvedIncidents': 1}, 'incidents': [
                             {'kind': 'incident', 'eventId': 'rejected', 'name': 'order_request_failed',
                              'utc': 1, 'tags': {'reason': 'VIRTUALRANDOM'}}]})
        self.assertEqual(report['health']['level'], 'NORMAL')

    def testCapacityKeepsHealthyBaselineAndReportsUnobservedSeriesOnce(self):
        rules = self.evaluator()
        rules.limit = 2
        rules.feed(self.summary(0, [self.metric('work_ms', 100, worker = 'first')]))
        original = next(row for key, row in rules.states.items() if key[0] == 'latency.work_ms')
        output = rules.feed(self.summary(60, [self.metric('work_ms', 100, worker = 'second')]))
        self.assertEqual(output[0]['name'], 'rule.diagnostics_rule_capacity')
        self.assertEqual(len(original['history']), 1)
        self.assertEqual(len(rules.states), 2)
        self.assertEqual(rules.feed(self.summary(120, [self.metric('work_ms', 100, worker = 'third')])), [])

    def testMissingCpuTemperatureIsUnknownWithoutFabricatedPressure(self):
        report = assess({'status': 'available', 'health': {}, 'incidents': [],
                         'coverage': [{'metric': 'cpu_temperature', 'status': 'unsupported'}]})
        self.assertEqual(report['sensorCoverage'][0]['level'], 'UNKNOWN')
        self.assertEqual(report['incidents'], [])

    def testPersistentDatabaseIoWaitIsObservedSeparatelyFromHostByteRate(self):
        rules = self.evaluator()
        for now in (0, 60, 120):
            self.assertEqual(rules.feed(self.summary(now, [self.metric('market_db_io_waiting', 1, stage = 'write')])), [])
        result = rules.feed(self.summary(180, [self.metric('market_db_io_waiting', 1, stage = 'write')]))
        self.assertEqual(result[0]['name'], 'rule.market_db_io_waiting')
        self.assertEqual(self.evaluator().feed(self.resource(0, disk_write_bytes_s = 10**12)), [])

    def testIndexedHistorySupportsMultipleLevelsWithExactTotals(self):
        def indexed(root, mode, start, end, **filters):
            return {'status': 'available', 'hours': [{'utc': 0, 'level': filters['level'], 'name': 'issue',
                    'process': 'TM', 'incidents': 1, 'occurrences': 3, 'recoveries': 0}],
                    'counts': {'incidents': 1, 'occurrences': 3, 'recoveries': 0},
                    'exact': True, 'hoursTruncated': False, 'errors': []}
        with mock.patch('common.diagnostics.series.event_history', side_effect = indexed) as query:
            result = eventHistory('unused', 'live', 0, 3600, process = 'TM', level = ['ERROR', 'WARNING'])
        self.assertEqual(query.call_count, 2)
        self.assertEqual(result['counts']['occurrences'], 6)
        self.assertTrue(result['exact'])
