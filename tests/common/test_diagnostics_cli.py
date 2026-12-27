"""Read-only KST command, bounded supplement, and checkpoint failure isolation."""
from contextlib import ExitStack
import json
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from common.cli.console import CoreConsole, safeConfig
from common.diagnostics import cli
from common.diagnostics import storage
from live.core.inspection import command, service


class DiagnosticsCLITests(unittest.TestCase):
    def testNaiveTimesUseKstAndAwareTimesKeepOffset(self):
        self.assertEqual(cli.parseTimestamp('2026-12-18T08:00'),
                         cli.parseTimestamp('2026-12-17T23:00Z'))
        self.assertEqual(cli.parseTimestamp('2026-12-18T08:00+09:00'),
                         cli.parseTimestamp('2026-12-17T23:00+00:00'))
        with self.assertRaises(ValueError):
            cli.parseTimestamp('2026-12-18T08:00:01')

    def testSharedJsonCommandReturnsUnavailableAndDoesNotInventSuccess(self):
        with mock.patch.object(cli, 'inspect', return_value = {'status': 'unavailable'}) as inspect:
            output, code = cli.runDiagnostics('unused', 'research', ['--from', '2026-12-18T08:00',
                                                                      '--to', '2026-12-18T09:00', '--json'])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output)['status'], 'unavailable')
        self.assertEqual(inspect.call_args.args[2:], (cli.parseTimestamp('2026-12-18T08:00'),
                                                     cli.parseTimestamp('2026-12-18T09:00')))

    def testInspectionFailureContainsOnlyErrorType(self):
        with mock.patch.object(cli, 'inspect', side_effect = OSError('API-KEY-private-path')):
            result = cli.inspectCompact('unused', 'live')
        self.assertEqual(result['status'], 'unavailable')
        self.assertEqual(result['errorType'], 'OSError')
        self.assertNotIn('private', json.dumps(result))

    def testCompactReportHasHardSizeCapAndLabelsWindowPercentiles(self):
        metrics = [{'name': 'work' + str(index) + '_ms', 'process': 'WORKER',
                    'tags': {'symbol': 'BTCUSDT'}, 'count': 100, 'avg': 4, 'p95': 7, 'p99': 9,
                    'max': 11, 'sampleCount': 100, 'unit': 'ms'} for index in range(100)]
        report = cli.compact({'status': 'available', 'metrics': metrics}, maxBytes = 1024)
        self.assertLessEqual(len(json.dumps(report, ensure_ascii = False, allow_nan = False).encode('utf-8')), 1024)
        self.assertTrue(report['truncated'])
        self.assertFalse(report.get('legacyCountsCombined', False))
        full = cli.compact({'status': 'available', 'metrics': metrics[:1]})
        self.assertEqual(full['metrics'][0]['windowP95Max'], 7)
        self.assertNotIn('p95', full['metrics'][0])
        self.assertIn('not whole-period', cli.formatReport(full))

    def testSafeConfigShowsOnlyKnownDiagnosticLeaves(self):
        result = safeConfig({'diagnostics': {'enabled': True, 'accountDetails': False, 'queueSize': 8,
                                             'privateExtension': 'secret'}})
        self.assertEqual(result['diagnostics'], {'enabled': True, 'accountDetails': False, 'queueSize': 8})
        self.assertNotIn('secret', json.dumps(result))

    def testCounterPresentationSeparatesTotalRateFromObservationFrequency(self):
        metric = {'name': 'analysis_rows_generated', 'process': 'ANALYZER0', 'tags': {},
                  'count': 2, 'sum': 300, 'avg': 150, 'max': 200, 'elapsed_s': 60}
        storage._describeMetric(metric)
        report = cli.compact({'status': 'available', 'metrics': [metric]})
        row = report['metrics'][0]
        self.assertEqual(row['total'], 300)
        self.assertEqual(row['total_per_s'], 5)
        self.assertEqual(row['totalRateUnit'], 'rows/s')
        self.assertEqual(row['observationCount'], 2)
        self.assertEqual(row['denominator_s'], 60)
        text = cli.formatReport(report)
        self.assertIn('total=300 rows, total rate=5.0 rows/s', text)
        self.assertIn('observations=2, observation rate=', text)
        self.assertIn('denominator=60s', text)

    def testBothCoreCommandsUseSameReadOnlyAdapter(self):
        for mode in ('live', 'research'):
            with self.subTest(mode = mode):
                console = CoreConsole.__new__(CoreConsole)
                console.programID = mode + '-core'
                console.pathProject = 'unused'
                console._closed = threading.Event()
                console._diagnosticsLock = threading.Lock()
                console.notify = mock.Mock()
                def immediateThread(*, target, **kwargs):
                    return SimpleNamespace(start = target)
                with mock.patch('common.cli.console.threading.Thread', side_effect = immediateThread), \
                     mock.patch.object(cli, 'runDiagnostics', return_value = ('safe report', 0)) as run:
                    console._execute('diagnostics --json')
                run.assert_called_once_with('unused', mode, ['--json'])
                console.notify.assert_called_once_with('safe report')

    def testConcurrentConsoleInspectionsDoNotSpawnMoreThreads(self):
        console = CoreConsole.__new__(CoreConsole)
        console._diagnosticsLock = threading.Lock()
        console._diagnosticsLock.acquire()
        console.notify = mock.Mock()
        try:
            with mock.patch('common.cli.console.threading.Thread') as thread:
                console._diagnostics([])
            thread.assert_not_called()
        finally:
            console._diagnosticsLock.release()

    def testCommonResourceSnapshotAvoidsAdditionalProbe(self):
        report = {'status': 'available', 'resources': {'lastUtc': 1, 'system': {
            'cpuPercent': 12, 'ramUsedBytes': 100, 'ramTotalBytes': 200},
            'processes': [{'process': 'MAIN', 'alive': True, 'cpuPercent': 5,
                            'rssBytes': 200, 'privateBytes': 100}], 'gpus': []}}
        result = cli.runtimeSnapshot(report)
        self.assertEqual(result['source'], 'common_diagnostics')
        self.assertEqual(result['live']['rssBytes'], 200)
        self.assertEqual(result['system']['memoryPercent'], 50)

    def testDiagnosticAdapterFailureCannotChangeCollectionCompletion(self):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(service, 'inspectLogs', return_value = {'coverage': {'complete': True}}))
            stack.enter_context(mock.patch.object(service, 'inspectMarket', return_value = {'complete': True}))
            runtime = stack.enter_context(mock.patch.object(service, 'inspectRuntime', return_value = {}))
            stack.enter_context(mock.patch.object(service, 'inspectPaper', return_value = {}))
            stack.enter_context(mock.patch.object(service, '_runtimeDelta'))
            stack.enter_context(mock.patch.object(service, '_snapshot', return_value = {}))
            stack.enter_context(mock.patch.object(service, '_compare', return_value = ({}, {})))
            stack.enter_context(mock.patch.object(cli, 'inspectCompact', side_effect = RuntimeError('private payload')))
            result, _, complete = service._scan('unused', 0, 60,
                                               {'outstanding': [], 'snapshot': None, 'checkpoint': 0}, 'hourly')
        self.assertTrue(complete)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['diagnostics']['status'], 'unavailable')
        self.assertEqual(result['checkpoint']['current'], 0)
        runtime.assert_called_once()
        self.assertNotIn('private payload', json.dumps(result))

    def testHumanCollectionReportDistinguishesUnavailableAndSeparateCounts(self):
        output = command.formatReport({'status': 'ok', 'diagnostics': {'status': 'unavailable'}})
        self.assertIn('Diagnostics: unavailable', output)
        self.assertIn('separate from legacy counts', output)
        self.assertIn('not whole-period percentiles', output)
