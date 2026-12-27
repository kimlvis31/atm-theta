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
from common.diagnostics.inspection import LiveStatusAccumulator
from live.core.inspection import command, service


class DiagnosticsCLITests(unittest.TestCase):
    def testLatestStatusBatchesMergeAllSymbolsAndKeepCanonicalFreshness(self):
        state = LiveStatusAccumulator()
        for batch in range(2):
            positions = {('S'+str(index)+'USDT'): {'code': 'GENERAL', 'tradeStatus': True,
                         'evaluation': {'timestamp': 60, 'evaluatedAt': 130, 'expired': False},
                         'analysisQueueDepth': 0, 'handlerCount': 0}
                         for index in range(batch*50, min(51, (batch+1)*50))}
            state.feed({'name': 'accounts', 'snapshot': 'first', 'observedUtc': 155, 'sequence': batch+1,
                        'batch': batch, 'batches': 2, 'totalRows': 2, 'rows': [
                            {'worker': 'opaque', 'tradeStatus': True, 'positions': positions,
                             'symbolBatch': batch, 'symbolBatches': 2}]}, 'run')
        state.feed({'name': 'analyses', 'observedUtc': 155, 'sequence': 3, 'rows': [
            {'code': 'GENERAL', 'symbol': 'S0USDT', 'lastReceived': 60,
             'latestOutputTimestamp': 60, 'chronologicalStatus': 'current'}]}, 'run')
        result = state.result(160)
        self.assertEqual(result['status'], 'available')
        self.assertTrue(result['coverage']['accounts']['complete'])
        self.assertTrue(result['coverage']['analyses']['complete'])
        self.assertEqual(len(result['accounts']), 1)
        self.assertEqual(len(result['accounts'][0]['positions']), 51)
        self.assertEqual(result['analyses'][0]['receivalStatus'], 'current')
        self.assertEqual(result['analyses'][0]['expectedCloseAgeAtSnapshot_s'], 35)
        self.assertEqual(result['accounts'][0]['positions']['S0USDT']['processingStatus'], 'evaluated_no_signal')

    def testStatusUsesSequenceAfterClockChangeAndMarksIncompleteBatches(self):
        state = LiveStatusAccumulator()
        for sequence, observed in ((10, 200), (20, 100), (9, 300)):
            state.feed({'name': 'analyses', 'snapshot': str(sequence), 'observedUtc': observed,
                        'sequence': sequence, 'rows': [{'symbol': 'BTCUSDT'}]}, 'run')
        result = state.result(220)
        self.assertEqual(result['coverage']['analyses']['observedUtc'], 100)
        self.assertTrue(result['coverage']['analyses']['clockChanged'])
        self.assertEqual(result['status'], 'partial')
        self.assertFalse(result['coverage']['analyses']['complete'])
        self.assertFalse(result['coverage']['accounts']['complete'])

    def testLifecycleJsonSummaryAndCompactRiskPriority(self):
        from common.diagnostics.inspection import lifecycleSummary
        trace = 'a'*24
        events = [dict(kind='evidence', name='order_detail', trace=trace, repeatCount=1,
                       tags=dict(worker='opaque', stage='partial_fill', fillRatio=.5,
                                 configurationTrace='b'*24, result='PARTIALLY_FILLED')),
                  dict(kind='evidence', name='decision_detail', repeatCount=3,
                       tags=dict(stage='evaluated', reason='no_signal')),
                  dict(kind='evidence', name='configuration_switch', repeatCount=1,
                       tags=dict(stage='after', reason='configuration_loaded'))]
        summary = lifecycleSummary(events)
        self.assertEqual((summary['ordersObserved'], summary['decisionObservations'], summary['configurationChanges']),
                         (1, 3, 1))
        risk = dict(name='clear_risk', tags=dict(reason='uncertain'))
        report = cli.compact({'status': 'available', 'evidence': [risk]+events*40,
                              'lifecycleSummary': summary})
        self.assertEqual(report['lifecycleSummary']['ordersObserved'], 1)
        self.assertIn(risk, report['evidence'])
        self.assertTrue(report['truncated'])
        output = json.loads(json.dumps(report, allow_nan=False))
        details = [event for event in output['evidence'] if event['name'] == 'order_detail']
        self.assertEqual(details[0]['tags']['fillRatio'], .5)

    def testCompactEvidenceRetainsCountsAndPlainNumericContext(self):
        report = cli.compact({'status': 'available', 'evidenceCounts': {'records': 100, 'observations': 500, 'exact': True},
            'evidence': [{'name': 'decision_skipped', 'utc': index, 'repeatCount': 5,
                          'tags': {'worker': 'opaque', 'symbol': 'BTCUSDT', 'currentPrice': 102,
                                   'closePrice': 100, 'deviation': .02, 'reason': 'expired_price'}} for index in range(100)]})
        self.assertEqual(report['evidenceCounts']['observations'], 500)
        self.assertEqual(len(report['evidence']), 30)
        self.assertTrue(report['truncated'])
        self.assertEqual(report['status'], 'partial')
        text = cli.formatReport(report)
        self.assertIn('currentPrice', text)
        self.assertIn('closePrice', text)
        self.assertIn('Display truncated', text)

    def testBulkStatusDoesNotCrowdOutLatenciesIncidentsOrAnomalyEvidence(self):
        state = LiveStatusAccumulator()
        accounts = [{'worker': 'a'+str(account), 'tradeStatus': True, 'virtual': False,
                     'positions': {'S'+str(symbol)+'USDT': {
                         'code': 'GENERAL', 'tradeStatus': True, 'hasCurrentPrice': True,
                         'analysisQueueDepth': 0, 'handlerQueueDepth': 0, 'handlerCount': 0,
                         'evaluation': {'timestamp': 60, 'evaluatedAt': 125, 'expired': False}}
                         for symbol in range(50)}, 'totalSymbolCount': 50} for account in range(4)]
        accounts[-1]['positions']['S49USDT']['orderUncertain'] = True
        state.feed({'name': 'accounts', 'observedUtc': 150, 'sequence': 1, 'rows': accounts}, 'run')
        analyses = [{'code': 'GENERAL', 'symbol': 'S'+str(index)+'USDT', 'chronologicalStatus': 'current',
                     'lastReceived': 60, 'latestOutputTimestamp': 60, 'strategyInputsReady': {'strategy': True}}
                    for index in range(51)]
        for batch in range(2):
            state.feed({'name': 'analyses', 'snapshot': 'snapshot', 'observedUtc': 150, 'sequence': batch+2,
                        'batch': batch, 'batches': 2, 'totalRows': 51, 'rows': analyses[batch*50:(batch+1)*50]}, 'run')
        report = cli.compact({'status': 'available', 'liveStatus': state.result(160),
            'metrics': [{'name': 'tm_to_decision_ms', 'avg': 10, 'max': 20, 'p95': 15, 'count': 100}],
            'incidents': [{'name': 'order_state_uncertain', 'level': 'ERROR', 'kind': 'incident'}],
            'evidence': [{'name': 'decision_skipped', 'tags': {'reason': 'expired_price', 'currentPrice': 123}}]})
        self.assertLessEqual(len(json.dumps(report, ensure_ascii=False, allow_nan=False).encode()), 32768)
        self.assertTrue(report['metrics'])
        self.assertTrue(report['incidents'])
        self.assertTrue(report['evidence'])
        self.assertEqual(report['liveStatus']['summary']['accounts'], 4)
        self.assertEqual(report['liveStatus']['summary']['positions'], 200)
        self.assertEqual(report['liveStatus']['summary']['uncertainOrders'], 1)
        self.assertEqual(len(report['liveStatus']['accountSummary']), 4)
        self.assertTrue(report['liveStatus']['accounts'][0]['positions']['S49USDT']['orderUncertain'])
        self.assertEqual(report['availableCounts']['analyses'], 51)

    def testFullJsonUsesRetainedInspectionAndRequiresJson(self):
        with mock.patch.object(cli, 'inspect', return_value={'status': 'available', 'liveStatus': {'accounts': [1]}}) as full, \
             mock.patch.object(cli, 'inspectCompact') as compact:
            output, code = cli.runDiagnostics('unused', 'live', ['--json', '--full'])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)['liveStatus']['accounts'], [1])
        full.assert_called_once()
        compact.assert_not_called()
        with self.assertRaises(ValueError):
            cli.runDiagnostics('unused', 'live', ['--full'])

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

    def testOrderAmountsKeepAssetUnitsAndRoundtripsKeepCountUnits(self):
        commission = {'name': 'order_fill_commission', 'count': 2, 'sum': .02, 'tags': {'code': 'BNB'}}
        storage._describeMetric(commission)
        self.assertEqual(commission['unit'], 'BNB')
        self.assertEqual(commission['valueSemantics'], 'asset_amount')
        trips = {'name': 'order_roundtrip', 'count': 2, 'sum': 2, 'elapsed_s': 60, 'tags': {}}
        storage._describeMetric(trips)
        self.assertEqual(trips['unit'], 'roundtrips')
        self.assertEqual(trips['total'], 2)
        self.assertNotEqual(storage._metricKey('ACCOUNT', commission),
                            storage._metricKey('ACCOUNT', dict(commission, tags={'code': 'USDT'})))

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

    def testHealthExitCodesRemainSeparateFromAvailability(self):
        for level, expected in (('NORMAL', 0), ('RECOVERED', 0), ('WARNING', 2), ('ERROR', 2),
                                ('CRITICAL', 2), ('UNKNOWN', 3)):
            with self.subTest(level = level):
                report = {'status': 'available', 'health': {'level': level}}
                self.assertEqual(cli.exitCode(report), 0)
                self.assertEqual(cli.exitCode(report, 'WARNING'), expected)
        self.assertEqual(cli.exitCode({'status': 'partial', 'health': {'level': 'NORMAL'}}, 'WARNING'), 1)

    def testPeriodFiltersAndGraphUseCommonReadOnlyApis(self):
        result = {'status': 'available', 'health': {'level': 'ERROR'}}
        with mock.patch.object(cli.time, 'time', return_value = 36000), \
             mock.patch.object(cli, 'inspectCompact', return_value = result) as inspect, \
             mock.patch.object(cli, 'query', return_value = {'status': 'available', 'series': []}) as query:
            output, code = cli.runDiagnostics('unused', 'research', ['--period', '2h', '--level', 'ERROR',
                '--unresolved', '--graph', '--metric', 'research_stage_ms', '--process', 'SIMULATOR0',
                '--resolution', 'minute', '--fail-on', 'WARNING', '--json'])
        self.assertEqual(code, 2)
        inspect.assert_called_once_with('unused', 'research', 28800, 36000, level = ['ERROR'],
                                        unresolved = True, process = 'SIMULATOR0', metric = 'research_stage_ms')
        query.assert_called_once_with('unused', 'research', 28800, 36000, metric = 'research_stage_ms',
                                      process = 'SIMULATOR0', resolution = 'minute')
        self.assertEqual(json.loads(output)['timeseries']['status'], 'available')

    def testContradictoryFilterArgumentsFailBeforeInspection(self):
        for arguments in (['--unresolved', '--recovery'],
                          ['--period', '1h', '--from', '2026-12-18T08:00'],
                          ['--compare-from', '2026-12-18T08:00'], ['--period', '91d']):
            with self.subTest(arguments = arguments), mock.patch.object(cli, 'inspectCompact') as inspect:
                with self.assertRaises(ValueError):
                    cli.runDiagnostics('unused', 'live', arguments)
                inspect.assert_not_called()

    def testStandaloneDiagnosticsSubcommandReusesSharedAdapter(self):
        with mock.patch.object(cli, 'runDiagnostics', return_value = ('diagnostic report', 2)) as run:
            result = command.runInspection('unused', ['diagnostics', '--period', '1h', '--json'])
        self.assertEqual(result, ('diagnostic report', 2))
        self.assertEqual(run.call_args.args[1:], ('live', ['--period', '1h', '--json']))

    def testCompactKeepsExactCountsWhenEvidenceDisplayIsTruncated(self):
        report = cli.compact({'status': 'available', 'health': {'level': 'ERROR',
            'incidentCounts': {'incidents': 150, 'occurrences': 1000, 'recoveries': 100, 'exact': True}},
            'incidents': [{'name': 'failure', 'kind': 'incident', 'level': 'ERROR', 'utc': i} for i in range(150)]})
        self.assertEqual(len(report['incidents']), 30)
        self.assertEqual(report['health']['incidentCounts']['occurrences'], 1000)
        self.assertTrue(report['health']['incidentCounts']['exact'])

    def testFrequencyGraphUsesOnlyIndexedHistoryAndPreservesCounts(self):
        history = {'status': 'available', 'window': {'start': 0, 'end': 7200},
                   'hours': [{'utc': 0, 'name': 'order_effect', 'level': 'ERROR', 'process': 'ACCOUNT',
                              'incidents': 1, 'occurrences': 8, 'recoveries': 1}],
                   'counts': {'incidents': 1, 'occurrences': 8, 'recoveries': 1},
                   'exact': True, 'hoursTruncated': False, 'errors': []}
        with mock.patch.object(cli, 'eventHistory', return_value = history) as indexed, \
             mock.patch.object(cli, 'inspectCompact') as raw, mock.patch.object(cli, 'query') as metrics:
            output, code = cli.runDiagnostics('unused', 'live', ['--period', '90d', '--frequencies',
                                                                '--graph', '--json', '--level', 'ERROR'])
        raw.assert_not_called()
        metrics.assert_not_called()
        self.assertEqual(indexed.call_args.kwargs['level'], ['ERROR'])
        result = json.loads(output)
        self.assertEqual(code, 0)
        self.assertEqual(result['health']['level'], 'UNKNOWN')
        self.assertEqual(result['eventHistory']['counts']['occurrences'], 8)
        self.assertIn('? = no recorded row/coverage unknown', '\n'.join(cli.formatHistory(history, graph = True)))

    def testLegacyFrequencyHistoryStaysPartialAndCannotPassAvailabilityGate(self):
        history = {'status': 'partial', 'window': {'start': 0, 'end': 60}, 'hours': [],
                   'counts': {'incidents': 0, 'occurrences': 0, 'recoveries': 0},
                   'exact': False, 'errors': ['legacy_or_index_coverage_unavailable']}
        with mock.patch.object(cli, 'eventHistory', return_value = history), mock.patch.object(cli, 'inspectCompact') as raw:
            output, code = cli.runDiagnostics('unused', 'research', ['--frequencies', '--json'])
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(output)['health']['incidentCounts']['exact'])
        raw.assert_not_called()
