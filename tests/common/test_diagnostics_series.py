"""Persisted numeric history, tier compaction, indexed reads and restart safety."""
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import tempfile
import time
import unittest
from unittest import mock

from common.diagnostics import series
from common.diagnostics.settings import normalize


class DiagnosticsSeriesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix = 'diagnostics-series-', dir = Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.writer = series.Writer(self.root, 'live', normalize())
        self.addCleanup(self.writer.close)
        self.now = int(time.time() // 3600) * 3600

    def query(self, mode, start, end, **filters):
        self.writer.flush(force = True)
        return series.query(self.root, mode, start, end, **filters)

    def resource(self, utc, number):
        self.writer.feed({'kind': 'resource', 'utc': utc,
                          'system': {'cpuPercent': number, 'cpuTimes_s': {'user': number * 2},
                                     'disk_read_bytes_s': number * 3,
                                     'temperatures': [{'chip': 'cpu', 'temperatureC': number + 20}]},
                          'processes': [{'process': 'MAIN', 'instance': 'opaque', 'rssBytes': number * 100}],
                          'gpus': [{'index': 0, 'utilizationPercent': number, 'vramUsedMiB': number * 4}],
                          'coverage': [{'metric': 'process_network_io', 'status': 'unsupported'}]})

    def testAllNumericResourcesArePersistedAndOpaqueProcessInstancesRemainSeparate(self):
        self.resource(self.now + 10, 5)
        self.resource(self.now + 40, 9)
        result = self.query('live', self.now, self.now + 60)
        names = {row['metric'] for row in result['series']}
        self.assertIn('system.cpuTimes_s.user', names)
        self.assertIn('system.temperatures.0.temperatureC', names)
        self.assertIn('gpu.vramUsedMiB', names)
        self.assertIn('process.rssBytes', names)
        self.assertEqual(result['status'], 'available')
        self.assertEqual(result['coverage'][0]['status'], 'unsupported')
        json.dumps(result, allow_nan = False)

    def testCompressedBlocksRetainExtremaTimestampsAndTotalsAfterRestart(self):
        self.resource(self.now + 1, 3)
        self.resource(self.now + 11, 50)
        self.resource(self.now + 21, 4)
        self.writer.close()
        with closing(sqlite3.connect(str(self.writer.path))) as connection:
            payload = connection.execute('SELECT payload FROM blocks LIMIT 1').fetchone()[0]
            self.assertEqual(payload[:1], b'Z')
            self.assertEqual(connection.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
        replacement = series.Writer(self.root, 'live', normalize())
        self.addCleanup(replacement.close)
        result = self.query('live', self.now, self.now + 30, metric = 'system.cpuPercent')
        point = result['series'][0]['points'][0]
        self.assertEqual((point['min'], point['max'], point['first'], point['last']), (3, 50, 3, 4))
        self.assertEqual((point['sum'], point['count'], point['maxUtc']), (57, 3, self.now + 11))

    def testCompactionPreservesSpikesAndUsesExpectedFourAgeTiers(self):
        now = self.now
        for age in (0, 2, 10, 40):
            self.resource(now - age * 86400 + 1, age + 1)
            self.resource(now - age * 86400 + 31, 1000 + age)
        # One bounded pass can process the small fixture across all tiers.
        self.writer.maintain(now = now + 100, force = True)
        result = self.query('live', now - 41 * 86400, now + 120, metric = 'system.cpuPercent')
        points = result['series'][0]['points']
        self.assertEqual({point['resolution_s'] for point in points}, {30, 60, 300, 900})
        self.assertEqual(sum(point['count'] for point in points), 8)
        self.assertEqual(max(point['max'] for point in points), 1040)
        self.assertEqual(max(point['maxUtc'] for point in points), now + 31)

    def testCoarserSourceCadenceIsNeverUpsampledAndLegacyMissingExtremaAreUnknown(self):
        self.writer.feed({'kind': 'summary', 'utc': self.now + 60, 'process': 'RESEARCH', 'elapsed_s': 60,
                          'metrics': [{'name': 'research.units_per_s', 'count': 2, 'sum': 20, 'max': 15}]})
        result = self.query('live', self.now, self.now + 120, process = 'RESEARCH', resolution = 30)
        point = result['series'][0]['points'][0]
        self.assertEqual(point['resolution_s'], 60)
        self.assertIsNone(point['min'])
        self.assertIsNone(point['first'])
        self.assertEqual(point['sum'], 20)

    def testReadFiltersUseIndexedNarrowRangeAndMissingDataIsNotZero(self):
        self.resource(self.now + 1, 10)
        self.resource(self.now + 180, 30)
        with mock.patch.object(Path, 'rglob', side_effect = AssertionError('query scanned logs')):
            result = self.query('live', self.now, self.now + 300, metric = 'system.cpuPercent', resolution = 'minute')
        self.assertGreater(result['series'][0]['points'][-1]['gapBefore_s'], 60)
        with closing(sqlite3.connect(str(self.writer.path))) as connection:
            plan = connection.execute('EXPLAIN QUERY PLAN SELECT * FROM blocks WHERE utc>=? AND utc<?', (self.now, self.now + 300)).fetchall()
        self.assertTrue(any('SEARCH' in row[3] and 'blocks_time' in row[3] for row in plan))
        self.assertEqual(self.query('research', self.now, self.now + 1)['status'], 'unavailable')
        with self.assertRaises(ValueError):
            self.query('live', 2, 1)

    def testNinetyDayExpiryAndCorruptBlocksRemainExplicit(self):
        self.resource(self.now - 92 * 86400, 7)
        self.resource(self.now + 1, 8)
        self.writer.maintain(now = self.now + 100, force = True)
        with self.writer.connection:
            self.writer.connection.execute('UPDATE blocks SET payload=? WHERE utc>=?', (b'broken', self.now))
        result = self.query('live', self.now, self.now + 120)
        self.assertIn('series_unreadable', result['errors'])
        old = self.query('live', self.now - 93 * 86400, self.now - 91 * 86400)
        self.assertFalse(old['series'])

    def testLargeObservationCountDoesNotCreatePerPointDatabaseRows(self):
        for index in range(120):
            self.resource(self.now + index * 30, index)
        with self.writer.connection:
            count = self.writer.connection.execute('SELECT COUNT(*) FROM blocks b JOIN dimensions d ON d.id=b.series WHERE d.metric=?',
                                                   ('system.cpuPercent',)).fetchone()[0]
        self.assertEqual(count, 1)

    def testIncidentHistoryCountsLinkedOrderEffectsOnceAndIncludesPendingRecoveryRepeats(self):
        base = {'kind': 'incident', 'utc': self.now + 1, 'process': 'TRADEMANAGER', 'run': 'run',
                'trace': 'a' * 24, 'tags': {'symbol': 'BTCUSDT'}, 'repeatCount': 1}
        request = {**base, 'name': 'order_request_failed', 'eventId': 'request', 'incidentId': 'request'}
        clear = {**base, 'name': 'clear_incomplete', 'eventId': 'clear', 'incidentId': 'clear'}
        self.writer.event(request)
        self.writer.event(clear)
        self.writer.event({**request, 'eventId': 'repeat', 'repeatCount': 2, 'utc': self.now + 3601})
        self.writer.event({**request, 'kind': 'recovery', 'eventId': 'recovery1', 'repeatCount': 1, 'utc': self.now + 3602})
        self.writer.event({**clear, 'kind': 'recovery', 'eventId': 'recovery2', 'repeatCount': 0, 'utc': self.now + 3603})
        self.writer.flush(force = True)
        with mock.patch.object(Path, 'glob', side_effect = AssertionError('history read JSON')):
            result = series.event_history(self.root, 'live', self.now, self.now + 7200)
        self.assertEqual(result['counts'], {'incidents': 1, 'occurrences': 4, 'recoveries': 1})
        self.assertTrue(result['exact'])
        self.assertEqual({row['name'] for row in result['hours']}, {'order_effect'})
        later = series.event_history(self.root, 'live', self.now + 3600, self.now + 7200)
        self.assertEqual(later['counts']['incidents'], 0)
        self.assertEqual(later['counts']['occurrences'], 3)
        self.assertEqual(series.event_history(self.root, 'live', self.now, self.now + 7200, process = 'RESEARCH')['status'], 'unavailable')

    def testIncidentHistoryIsDurableAndIndependentOfPresentationLimits(self):
        for index in range(2005):
            self.writer.event({'kind': 'incident', 'utc': self.now + 1, 'name': 'fault',
                               'process': 'MAIN', 'eventId': 'event-' + str(index), 'run': 'run',
                               'tags': {}, 'repeatCount': 1})
        self.writer.close()
        result = series.event_history(self.root, 'live', self.now, self.now + 60, level = 'ERROR')
        self.assertEqual(result['counts']['incidents'], 2005)
        self.assertEqual(result['counts']['occurrences'], 2005)
        self.assertTrue(result['exact'])
        self.assertEqual(len(result['hours']), 1)

    def testExpectedCorrelationUsesIndexAndExpiresInBoundedNinetyDayMaintenance(self):
        old = {'utc': self.now - 91 * 86400, 'eventId': 'old', 'tags': {}, 'occurrences': 1}
        recent = {**old, 'utc': self.now, 'eventId': 'recent'}
        self.writer.expectedLink('old-key', old)
        self.writer.expectedLink('recent-key', recent)
        self.assertEqual(self.writer.expectedLink('recent-key')['eventId'], 'recent')
        self.writer.maintain(now = self.now + 1, force = True)
        self.assertIsNone(self.writer.expectedLink('old-key'))
        self.assertEqual(self.writer.expectedLink('recent-key')['eventId'], 'recent')
        plan = self.writer.connection.execute('EXPLAIN QUERY PLAN SELECT detail FROM expected_links WHERE identity=?', ('key',)).fetchall()
        self.assertTrue(any('SEARCH' in row[3] for row in plan))
        self.writer.expectedLink('recent-key', remove = True)
        self.assertIsNone(self.writer.expectedLink('recent-key'))

