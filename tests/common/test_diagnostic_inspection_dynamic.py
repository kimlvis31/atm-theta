"""Dynamic diagnostic counts with retained packet and display safeguards."""
import datetime
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from common.diagnostics import inspection, series, storage
from common.diagnostics.settings import normalize


class DynamicInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='diagnostic-dynamic-', dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.now = time.time()

    def makeStorage(self, settings=None):
        value = storage.Storage(self.root, 'live', '20200102T000000Z-000000000001', normalize(settings))
        self.addCleanup(value.finish)
        return value

    def event(self, index, **changes):
        return dict({'kind': 'incident', 'name': 'fault', 'process': 'MAIN', 'instance': 'unit',
                     'trace': '%024x' % index, 'eventId': 'incident-' + str(index),
                     'monotonic': 10, 'utc': self.now, 'repeatCount': 1, 'tags': {}}, **changes)

    def testActiveAndRecurrenceHistoriesKeepEveryIncidentBeyond256(self):
        value = self.makeStorage()
        saved = []
        def append(packet, *args, **kwargs):
            saved.append(dict(packet))
            return value.directory / '20200102T00.abnormal.0.jsonl'
        with mock.patch.object(value, '_maintain'), mock.patch.object(value, '_metadata'), \
                mock.patch.object(value, '_append', side_effect=append), mock.patch.object(value.series, 'event'):
            for index in range(300):
                self.assertTrue(value.write(self.event(index)))
            self.assertEqual(len(value.active), 300)
            for index in range(300):
                self.assertTrue(value.write(self.event(index, kind='recovery', eventId='recovery-' + str(index),
                                                      monotonic=20, repeatCount=0)))
                self.assertEqual(saved[-1]['incidentId'], 'incident-' + str(index))
            self.assertEqual(len(value.recurrences), 300)
            self.assertTrue(value.write(self.event(0, eventId='repeat')))
            self.assertEqual(saved[-1]['recurrence'], 2)
            self.assertNotIn('active_incident_capacity_exceeded', value.warnings)

    def testRecurrencesExpireByAbnormalRetentionWithoutExpiringActiveIncidents(self):
        value = self.makeStorage({'abnormalRetentionDays': 2})
        with mock.patch.object(value, '_maintain'), mock.patch.object(value, '_metadata'), \
                mock.patch.object(value, '_append', return_value=value.directory / 'evidence'), \
                mock.patch.object(value.series, 'event'), mock.patch.object(storage.time, 'monotonic', return_value=0):
            value.write(self.event(0))
            value.write(self.event(0, kind='recovery', eventId='recovery', repeatCount=0))
            value.write(self.event(1))
        with mock.patch.object(storage.time, 'monotonic', return_value=2 * 86400 + 1):
            value._expireRecurrences()
            self.assertFalse(value.recurrences)
            self.assertEqual(len(value.active), 1)
            with mock.patch.object(value, '_maintain'), mock.patch.object(value, '_metadata'), \
                    mock.patch.object(value, '_append', return_value=value.directory / 'evidence') as append, \
                    mock.patch.object(value.series, 'event'):
                value.write(self.event(0, eventId='after-expiry'))
                self.assertEqual(append.call_args[0][0]['recurrence'], 1)

    def testSummaryIncidentBatchRecordsEveryEvent(self):
        value = self.makeStorage()
        with mock.patch.object(value, '_maintain'), mock.patch.object(value, '_metadata'), \
                mock.patch.object(value, '_append', return_value=value.directory / 'evidence'), \
                mock.patch.object(value.series, 'event') as save:
            self.assertTrue(value.write(dict(kind='summary', utc=self.now, process='MAIN', elapsed_s=30,
                                             metrics=[], events=[self.event(index) for index in range(300)])))
        self.assertEqual(len(value.active), 300)
        self.assertEqual(save.call_count, 300)

    def testFrequencyCountsEveryGroupAndEpisodeBeyondFormerCaps(self):
        state = inspection.FrequencyAccumulator()
        for index in range(5000):
            event = self.event(0, eventId=str(index))
            state.feed(event)
            state.feed({**event, 'kind': 'recovery', 'incidentId': str(index), 'repeatCount': 0})
        for index in range(1, 1101):
            state.feed(self.event(index))
        result = state.result()
        self.assertEqual(len(result['rows']), 1101)
        self.assertEqual(result['counts'], {'incidents': 6100, 'occurrences': 6100, 'recoveries': 5000})
        self.assertTrue(result['exact'])

    def testLifecycleCountsAllOrdersAndStagesBeforeDetailCaps(self):
        state = inspection.LifecycleAccumulator()
        for index in range(16385):
            state.feed({'name': 'order_detail', 'process': 'TRADEMANAGER', 'trace': str(index),
                        'tags': {'worker': 'opaque', 'stage': str(index % 300)}})
        result = state.result()
        self.assertEqual(result['ordersObserved'], 16385)
        self.assertEqual(len(result['stages']), 300)
        self.assertEqual(sum(result['stages'].values()), 16385)
        self.assertTrue(result['orderCountExact'])
        self.assertTrue(result['stageCountsExact'])

    def testStatusStorageAndInspectionKeepAllBatchesAndReadinessDetails(self):
        value = self.makeStorage()
        for index in range(257):
            self.assertTrue(value.write(dict(kind='status', name='accounts', process='TRADEMANAGER',
                utc=self.now, observedUtc=self.now, snapshot='a' * 24, batch=index, batches=257, totalRows=257,
                sequence=index, rows=[dict(worker='opaque', symbolBatch=index, symbolBatches=257,
                    positions={'S%03dUSDT' % index: dict(tradeStatus=True)})])))
        self.assertTrue(value.write(dict(kind='status', name='analyses', process='ANALYZER', utc=self.now,
            observedUtc=self.now, rows=[dict(symbol='BTCUSDT', code='unit',
                strategyInputsReady={'input' + str(index): True for index in range(65)},
                nnaStatus=[dict(key='nna' + str(index), inputStatus='ready') for index in range(65)])])))
        value.finish()
        result = inspection.inspect(self.root, 'live', self.now - 1, self.now + 1)['liveStatus']
        self.assertEqual(result['counts']['positions'], 257)
        self.assertTrue(result['coverage']['accounts']['complete'])
        self.assertEqual(len(result['analyses'][0]['strategyInputsReady']), 65)
        self.assertEqual(len(result['analyses'][0]['nnaStatus']), 65)

    def testLatestStatusSourceIsRetainedBeyond256Producers(self):
        state = inspection.LiveStatusAccumulator()
        for index in range(257):
            state.feed(dict(name='analyses', process=str(index), utc=self.now + index / 1000,
                            rows=[{'symbol': 'BTCUSDT', 'code': str(index)}]), str(index))
        result = state.result(self.now + 1)
        self.assertEqual(result['analyses'][0]['code'], '256')
        self.assertNotIn('truncated', result)

    def testInspectionScansAllRelevantRunsPast256DirectoriesAnd128Runs(self):
        base = self.root / 'logs' / 'live' / 'diagnostics'
        for index in range(387):
            relevant = index < 130
            utc = self.now - 7200 + index if relevant else self.now + 86400 + index
            run = datetime.datetime.fromtimestamp(utc, datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ-') + '%012x' % index
            directory = base / run
            directory.mkdir(parents=True)
            metadata = dict(schema=1, run=run, mode='live', start=utc, end=utc + 1,
                            observedStart=self.now if relevant else utc, observedEnd=self.now if relevant else utc,
                            status='complete')
            (directory / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
            if relevant:
                stamp = datetime.datetime.fromtimestamp(self.now, datetime.timezone.utc).strftime('%Y%m%dT%H')
                packet = dict(kind='summary', utc=self.now, process='MAIN', metrics=[dict(name='units', count=1, sum=1)])
                (directory / (stamp + '.normal.0.jsonl')).write_text(json.dumps(packet) + '\n', encoding='utf-8')
        result = storage.readInspection(self.root, 'live', self.now - 1, self.now + 1)
        self.assertEqual(len(result['runs']), 130)
        self.assertEqual(result['health']['recordsRead'], 130)
        self.assertEqual(result['metrics'][0]['count'], 130)
        self.assertFalse(any('run_limit' in error or 'run_scan_limit' in error for error in result['errors']))

    def testMetricsPersistRollUpInspectAndComparePast16384Series(self):
        value = self.makeStorage()
        previous = value.directory.parent / '20200101T000000Z-000000000001'
        previous.mkdir()
        metadata = dict(schema=1, run=previous.name, mode='live', start=self.now - 7200,
                        end=self.now - 3600, status='complete')
        (previous / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
        metrics = [dict(name='metric.%05d' % index, tags={}, count=1, sum=2, avg=2, max=2)
                   for index in range(16385)]
        baseline = dict(kind='daily', utc=self.now - 86400,
                        metrics=[dict(row, process='MAIN') for row in metrics])
        (previous / '20200101T00.daily.0.jsonl').write_text(json.dumps(baseline) + '\n', encoding='utf-8')
        self.assertTrue(value.write(dict(kind='summary', utc=self.now, process='MAIN', elapsed_s=30, metrics=metrics)))
        self.assertEqual(len(value.buckets['hourly']['metrics']), 16385)
        self.assertEqual(value.series.connection.execute('SELECT COUNT(*) FROM dimensions').fetchone()[0], 16385)
        value.finish()
        history = series.query(self.root, 'live', self.now - 60, self.now + 60, metric='metric.16384')
        self.assertEqual(history['series'][0]['points'][0]['count'], 1)
        report = storage.readInspection(self.root, 'live', self.now - 1, self.now + 1)
        self.assertEqual(len(report['metrics']), 16385)
        self.assertEqual(len(report['comparison']['metrics']), 16385)
        self.assertFalse(any('series_limit' in error for error in report['errors']))


if __name__ == '__main__':
    unittest.main()
