"""Synthetic paper reports; no files, live IPC, database or exchange calls."""

import copy
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

from live.core.inspection import paper, service
from live.core.inspection.command import formatReport


def _sample(epoch, bar=0, delay=20):
    return {'schemaVersion': 1, 'event': 'paper_inspection_sample', 'epoch': epoch,
            'observedEpochSeconds': epoch+1, 'outcome': 'ok', 'intervalSeconds': 30,
            'nAnalyzers': 2, 'nRunningAnalyzers': 2, 'expectedAnalyzers': 2,
            'accounts': [{'id': 'ATM_PAPER_01', 'exists': True, 'enabled': True,
                          'status': 'ACTIVE', 'armed': False, 'nEnabledPositions': 2,
                          'nOpenPositions': 0, 'nPendingHandlers': 0, 'nPendingRequests': 0,
                          'pendingSymbols': [], 'risk': {'uncertain': False}}],
            'analysis': [{'symbol': 'BTCUSDT', 'latestOutputTimestamp': bar,
                          'lastReceived': bar, 'nnaCount': 2, 'nnaReady': True, 'analyzer': 'ANALYZER0',
                          'generalIndicatorCount': 2, 'generalIndicatorsReady': 2,
                          'missingGeneralIndicators': [], 'barCloseToReceive_ms': delay,
                          'strategyInputsReady': {'MMACDDEFAULT': True},
                          'averageAnalysisGenerationTime_ns': 1000000,
                          'paperTiming': {'generation_ms': 5,
                                          'dispatchToTradeManager_ms': 7,
                                          'dataTypes': {'K': {'apiToAnalyzer_ms': 11}}}}],
            'resources': {'host': {'cpuPercent': 20, 'ramUsedBytes': 100},
                          'processes': [{'pid': 123, 'created': 1, 'cpuPercent': 150,
                                         'rssBytes': 100, 'privateBytes': 80}],
                          'temperatures': {'status': 'ok', 'readings': [{'temperatureC': 40}]},
                          'gpu': {'status': 'ok', 'devices': [{'index': 0, 'utilizationPercent': 30,
                                                              'memoryUsedMiB': 100, 'temperatureC': 45}]}},
            'measurement': {'observations': {'requests': 3, 'fill_events': 1}}}


class PaperInspectionTests(unittest.TestCase):
    @staticmethod
    def armedIdleSample(epoch, requests=0):
        row = _sample(epoch)
        row.update(pid=123, created=1)
        row['accounts'] = [{'id': 'ATM_PAPER_04', 'exists': True, 'enabled': True,
                            'armed': True, 'status': 'ACTIVE', 'nEnabledPositions': 2,
                            'nOpenPositions': 0, 'nPendingHandlers': 0, 'nPendingRequests': 0,
                            'pendingSymbols': [], 'risk': {'risk_halted': False,
                                'uncertain': False, 'snapshot_known': True,
                                'restart_requires_manual_resume': False}}]
        row['measurement'] = {'exists': True, 'armed': True, 'observations': {
            'requests': requests, 'open_positions': 0, 'pending_orders': 0}}
        return row

    def inspect(self, rows, start=60, end=180, decisions=None):
        module = SimpleNamespace(inspectDecisions=mock.Mock(return_value=decisions or {'status': 'ok'}))
        with (mock.patch.object(paper, '_rows', side_effect=lambda path, diagnostics: iter(copy.deepcopy(rows.get(path.name, [])))),
              mock.patch.dict(sys.modules, {'live.core.inspection.paper_decisions': module})):
            return paper.inspectPaper(Path('/checkout'), start, end)

    def testCoverageSeparatesFailuresSkippedMissingAndDeduplicatesSlots(self):
        rows = [_sample(60), _sample(60), {**_sample(90), 'outcome': 'failure'},
                {**_sample(120), 'outcome': 'skipped'}, _sample(180)]
        report = self.inspect({'paper_samples_19700101.jsonl': rows})
        coverage = report['coverage']
        self.assertEqual([coverage[key] for key in ('expectedSamples', 'observedSamples', 'failedSamples',
                                                  'skippedSamples', 'missingSamples', 'duplicateSamples')], [4, 1, 1, 1, 1, 1])
        self.assertEqual([gap['reason'] for gap in coverage['gaps']], ['failure', 'skipped', 'missing'])
        self.assertEqual(report['status'], 'partial')
        self.assertEqual(report['accounts']['ATM_PAPER_01']['observations'], 1)

    def testArmedIdleReportsLongestObservedSpanInSlotOrder(self):
        rows = [self.armedIdleSample(epoch, 7) for epoch in (120, 60, 90)]
        report = self.inspect({'paper_samples_19700101.jsonl': rows}, end=150)
        self.assertEqual(report['armedIdleObservation']['longestContinuousSpan'], {
            'firstObservedEpoch': 61, 'lastObservedEpoch': 121,
            'observedDurationSeconds': 60, 'continuousObservedSamples': 3,
            'requestCount': 7, 'stillObservedAtWindowEnd': True})

    def testArmedIdleBreaksAtMissingResetRestartAndUnknownState(self):
        for boundary in ('gap', 'failure', 'reset', 'restart', 'unknown', 'risk', 'pending'):
            with self.subTest(boundary=boundary):
                rows = [self.armedIdleSample(epoch, 7) for epoch in (60, 90, 120, 150)]
                if boundary == 'gap':
                    rows.pop(2)
                elif boundary == 'failure':
                    rows[2]['outcome'] = 'failure'
                elif boundary == 'reset':
                    rows[2]['measurement']['observations']['requests'] = 0
                elif boundary == 'restart':
                    rows[2]['created'] = 2
                elif boundary == 'unknown':
                    del rows[2]['accounts'][0]['risk']['snapshot_known']
                elif boundary == 'risk':
                    rows[2]['accounts'][0]['risk']['uncertain'] = True
                else:
                    rows[2]['measurement']['observations']['pending_orders'] = 1
                report = self.inspect({'paper_samples_19700101.jsonl': rows}, end=180)
                span = report['armedIdleObservation']['longestContinuousSpan']
                self.assertEqual(span['continuousObservedSamples'], 2)
                self.assertEqual(span['observedDurationSeconds'], 30)
                self.assertFalse(span['stillObservedAtWindowEnd'])

    def testArmedIdleMissingFinalSampleAndMissingIdentityDoNotProveContinuity(self):
        rows = [self.armedIdleSample(epoch) for epoch in (60, 90)]
        report = self.inspect({'paper_samples_19700101.jsonl': rows}, end=150)
        self.assertFalse(report['armedIdleObservation']['longestContinuousSpan']['stillObservedAtWindowEnd'])
        for row in rows:
            del row['created']
        report = self.inspect({'paper_samples_19700101.jsonl': rows}, end=120)
        self.assertIsNone(report['armedIdleObservation']['longestContinuousSpan'])

    def testAlignedEpochsAndUtcMidnightUseBothFilesEndExclusive(self):
        rows = {'paper_samples_19700101.jsonl': [_sample(86370, 86280), _sample(86399)],
                'paper_samples_19700102.jsonl': [_sample(86400, 86340), _sample(86430)]}
        report = self.inspect(rows, 86370, 86430)
        self.assertEqual(report['coverage']['observedSamples'], 2)
        self.assertEqual(report['diagnostics']['invalidRows'], 1)
        # The malformed row is visible even when all requested slots exist.
        self.assertFalse(report['coverage']['complete'])

    def testFullMinuteLatencyAndRecoverySurviveDuplicateBarSamples(self):
        first = _sample(60, 0, 70000)
        first['analysis'][0]['paperTiming']['dataTypes']['K']['apiToAnalyzer_ms'] = 65000
        duplicate = _sample(90, 0, 70000)
        recovered = _sample(120, 60, 20)
        report = self.inspect({'paper_samples_19700101.jsonl': [first, duplicate, recovered]}, end=150)
        stages = report['latencies']['stages']
        delay = stages['barCloseToReceive']
        self.assertEqual(delay['count'], 2)
        self.assertEqual(delay['fullMinuteDelayCount'], 1)
        self.assertEqual(delay['recoveries'], 1)
        self.assertEqual(delay['worst'], {'epoch': 61, 'symbol': 'BTCUSDT', 'openTime': 0})
        self.assertEqual(stages['K.apiToAnalyzer']['fullMinuteDelayCount'], 1)
        self.assertEqual(stages['K.apiToAnalyzer']['recoveries'], 1)
        self.assertEqual(stages['generation']['max'], 5)
        self.assertEqual(stages['analysisGeneration']['max'], 1)
        self.assertEqual(report['symbols']['BTCUSDT']['stalledObservations'], 0)
        self.assertEqual(report['diagnostics']['duplicateBars'], 1)

    def testTransientPositionRiskAndResourceChangesRemainVisible(self):
        rows = [_sample(60, 0), _sample(90, 0), _sample(120, 60)]
        rows[1]['accounts'][0].update(nOpenPositions=1, nPendingRequests=1, pendingSymbols=['BTCUSDT'])
        rows[1]['accounts'][0]['risk']['uncertain'] = True
        rows[1]['resources']['host']['cpuPercent'] = 70
        report = self.inspect({'paper_samples_19700101.jsonl': rows}, end=150)
        account = report['accounts']['ATM_PAPER_01']
        self.assertEqual(account['metrics']['nOpenPositions']['max'], 1)
        self.assertEqual(account['metrics']['nOpenPositions']['changes'], 2)
        self.assertEqual(account['metrics']['uncertain']['max'], 1)
        self.assertEqual(account['pendingSymbols']['BTCUSDT']['observations'], 1)
        self.assertEqual(report['resources']['host.cpuPercent']['max'], 70)
        self.assertEqual(report['resources']['atm.cpuPercent']['last'], 150)
        self.assertEqual(report['resources']['process.123.1.rssBytes']['last'], 100)
        self.assertEqual(report['resources']['analyzers.nRunningAnalyzers']['min'], 2)
        self.assertEqual(report['resources']['temperature.0.C']['max'], 40)
        self.assertEqual(report['measurement']['requests']['last'], 3)

    def testUnavailableReadinessIsExplicitAndZeroNnaIsExpected(self):
        row = _sample(180, 0)
        row['analysis'][0].update(nnaCount=0, nnaReady=False, generalIndicatorsReady=1,
                                  missingGeneralIndicators=['1_DMIxADX_0', 'password=hidden'])
        row['analysis'][0].pop('latestOutputTimestamp')
        report = self.inspect({'paper_samples_19700101.jsonl': [row]}, start=180, end=210)
        symbol = report['symbols']['BTCUSDT']
        self.assertFalse(symbol['nnaExpected'])
        self.assertNotIn('nnaReady', symbol['ready'])
        self.assertEqual(symbol['ready']['generalIndicatorsReady']['ready'], 0)
        self.assertEqual(symbol['missingGeneralIndicatorCounts'], {'1_DMIxADX_0': 1})
        self.assertEqual(symbol['freshnessSource'], 'lastReceived')
        self.assertEqual(symbol['staleObservations'], 1)
        self.assertEqual(report['latencies']['stages']['barCloseToReceive']['count'], 0)
        self.assertNotIn('hidden', json.dumps(report))

    def testNormalMinuteBoundaryJitterIsNotStaleOrStalled(self):
        rows = [_sample(60, 0), _sample(90, 0), _sample(120, 0)]
        for row in rows:
            row['analysis'][0]['chronologicalStatus'] = 'current'
        report = self.inspect({'paper_samples_19700101.jsonl': rows}, end=150)
        symbol = report['symbols']['BTCUSDT']
        self.assertEqual(symbol['staleObservations'], 0)
        self.assertEqual(symbol['stalledObservations'], 0)
        self.assertEqual(symbol['analyzerObservations'], {'ANALYZER0': 3})

    def testRuntimeStaleAndRecoveryAreRetainedButGapsDoNotConfirmStalls(self):
        rows = [_sample(180, 0), _sample(210, 0), _sample(270, 0), _sample(300, 240)]
        for row in rows[:-1]:
            row['analysis'][0]['chronologicalStatus'] = 'stale'
        rows[-1]['analysis'][0]['chronologicalStatus'] = 'current'
        rows[-1]['analysis'].append({'symbol': 'RKLB', 'lastReceived': 240, 'nnaCount': 0})
        report = self.inspect({'paper_samples_19700101.jsonl': rows}, start=180, end=330)
        symbol = report['symbols']['BTCUSDT']
        self.assertEqual(symbol['staleObservations'], 3)
        self.assertEqual(symbol['staleRecoveries'], 1)
        self.assertEqual(symbol['stalledObservations'], 1)
        self.assertEqual(symbol['observationGaps'], 1)
        self.assertNotIn('analyzerObservations', report['symbols']['RKLB'])

    def testReceiptWindowExcludesPriorWindowBarsAndMismatchedTiming(self):
        old = _sample(60, 0, 70000)
        old['analysis'][0]['paperReceived_ns'] = 59000000000
        current = _sample(90, 60, 20)
        current['analysis'][0]['paperReceived_ns'] = 90500000000
        current['analysis'][0]['paperTiming']['openTime'] = 0
        endBoundary = _sample(120, 120, 20)
        endBoundary['analysis'][0]['paperReceived_ns'] = 150000000000
        report = self.inspect({'paper_samples_19700101.jsonl': [old, current, endBoundary]}, end=150)
        timing = report['latencies']['stages']['barCloseToReceive']
        self.assertEqual(timing['count'], 1)
        self.assertEqual(timing['worst']['epoch'], 90.5)
        self.assertEqual(report['latencies']['stages']['generation']['count'], 0)
        self.assertEqual(report['diagnostics']['outsideWindowReceipts'], 2)
        self.assertEqual(report['diagnostics']['mismatchedTimingBars'], 1)
        self.assertEqual(report['symbols']['BTCUSDT']['observations'], 3)

    def testStaleEpisodesRetainRecoveredSimultaneousStalls(self):
        rows = [_sample(180, 0), _sample(210, 0), _sample(240, 180)]
        for row in rows[:2]:
            row['analysis'][0]['chronologicalStatus'] = 'stale'
        second = copy.deepcopy(rows[1]['analysis'][0])
        second['symbol'] = 'ETHUSDT'
        rows[1]['analysis'].append(second)
        rows[2]['analysis'][0]['chronologicalStatus'] = 'current'
        recovered = copy.deepcopy(rows[2]['analysis'][0])
        recovered['symbol'] = 'ETHUSDT'
        rows[2]['analysis'].append(recovered)
        report = self.inspect({'paper_samples_19700101.jsonl': rows}, start=180, end=270)
        episode = report['delayIncidents']['staleEpisodes'][0]
        self.assertEqual(episode, {'firstObservedEpoch': 181, 'lastObservedEpoch': 211,
                                  'continuousObservedSamples': 2, 'peakBarCloseAgeSeconds': 151,
                                  'affectedSymbols': ['BTCUSDT', 'ETHUSDT'],
                                  'affectedSymbolsTruncated': False, 'simultaneousStaleSymbolsPeak': 2,
                                  'resolution': 'recovered', 'recoveryEpoch': 241, 'unresolved': False})

    def testStaleEpisodeGapsAndUnknownSymbolsDoNotImplyRecovery(self):
        rows = [_sample(180, 0), _sample(240, 0), _sample(270, 0), _sample(300, 0)]
        rows[2]['analysis'] = []
        report = self.inspect({'paper_samples_19700101.jsonl': rows}, start=180, end=330)
        episodes = report['delayIncidents']['staleEpisodes']
        self.assertEqual([value['resolution'] for value in episodes], ['unknown', 'unknown', 'window_end'])
        self.assertEqual([value['continuousObservedSamples'] for value in episodes], [1, 1, 1])
        self.assertTrue(all(value['unresolved'] and value['recoveryEpoch'] is None for value in episodes))

    def testHourlySubMinuteWorstUsesReceiptClockAndDeduplicatesBars(self):
        rows = [_sample(3540, 3480, 51000), _sample(3570, 3480, 59000),
                _sample(3600, 3540, 42000), _sample(3630, 3600, 60000),
                _sample(3660, 3660, -1)]
        rows[2]['analysis'][0]['paperReceived_ns'] = 3600500000000
        report = self.inspect({'paper_samples_19700101.jsonl': rows}, start=3540, end=3690)
        hourly = report['delayIncidents']['worstSubMinuteBarCloseToReceiveByHour']
        self.assertEqual(hourly, [
            {'hourStartEpoch': 0, 'epoch': 3541, 'symbol': 'BTCUSDT', 'openTime': 3480,
             'barCloseToReceiveMs': 51000},
            {'hourStartEpoch': 3600, 'epoch': 3600.5, 'symbol': 'BTCUSDT', 'openTime': 3540,
             'barCloseToReceiveMs': 42000}])

    def testDelayIncidentStorageIsBounded(self):
        incidents = paper._DelayIncidents()
        for index in range(paper._MAX_GAPS+1):
            incidents.observe(index*90, {'BTCUSDT': (True, index)})
            incidents.observe(index*90+30, {'BTCUSDT': (False, 0)})
            incidents.receipt(20, index*3600, 'BTCUSDT', index*3600-60)
        report = incidents.report()
        self.assertEqual(len(report['staleEpisodes']), paper._MAX_GAPS)
        self.assertEqual(report['staleEpisodeCount'], paper._MAX_GAPS+1)
        self.assertTrue(report['staleEpisodesTruncated'])
        self.assertEqual(len(report['worstSubMinuteBarCloseToReceiveByHour']), paper._MAX_GAPS)
        self.assertEqual(report['droppedSubMinuteHourlyIncidents'], 1)

    def testNoSamplesAreUnavailableAndDecisionsRemainSeparate(self):
        report = self.inspect({}, decisions={'status': 'ok', 'counts': {'decisions': 2}})
        self.assertEqual(report['status'], 'unavailable')
        self.assertEqual(report['coverage']['missingSamples'], 4)
        self.assertEqual(report['decisions']['counts']['decisions'], 2)
        self.assertEqual(report['accounts']['ATM_PAPER_04']['observations'], 0)

    def testDecisionFailureIsIsolatedWithoutRawException(self):
        module = SimpleNamespace(inspectDecisions=mock.Mock(side_effect=RuntimeError('password=hidden')))
        with (mock.patch.object(paper, '_rows', return_value=iter([_sample(60)])),
              mock.patch.dict(sys.modules, {'live.core.inspection.paper_decisions': module})):
            report = paper.inspectPaper(Path('/checkout'), 60, 90)
        self.assertEqual(report['status'], 'ok')
        self.assertEqual(report['decisions'], {'status': 'unavailable', 'errorType': 'RuntimeError'})
        self.assertNotIn('hidden', json.dumps(report))

    def testQuantileStorageIsBoundedAndMaxIsExact(self):
        stats = paper._Stats(True)
        for value in range(paper._RESERVOIR+100):
            stats.add(value, value, 'BTCUSDT')
        result = stats.report()
        self.assertEqual(len(stats.values), paper._RESERVOIR)
        self.assertTrue(result['p95Estimated'])
        self.assertEqual(result['max'], paper._RESERVOIR+99)

    def testMalformedAndOversizedLinesAreSkippedWithoutRawData(self):
        diagnostics = {'invalidRows': 0, 'oversizedRows': 0, 'missingFiles': 0, 'unreadableFiles': 0}
        content = '{invalid password=hidden}\n'+json.dumps(_sample(60))+'\n'+'x'*(paper._MAX_LINE+1)+'\n'
        with mock.patch.object(paper, 'open_text', return_value=io.StringIO(content)):
            rows = list(paper._rows(Path('unused'), diagnostics))
        self.assertEqual(len(rows), 1)
        self.assertEqual(diagnostics['invalidRows'], 1)
        self.assertEqual(diagnostics['oversizedRows'], 1)

    def testPaperFailureNeverChangesMarketCheckpointCompletion(self):
        state = service._emptyState()
        market = {'complete': True, 'history': {}, 'outstanding_gaps': []}
        with (mock.patch.object(service, 'inspectLogs', return_value={'coverage': {'complete': True}}),
              mock.patch.object(service, 'inspectMarket', return_value=market),
              mock.patch.object(service, 'inspectRuntime', return_value={}),
              mock.patch.object(service, '_physicalLogs', return_value=0),
              mock.patch.object(service, 'inspectPaper', side_effect=RuntimeError('password=hidden'))):
            report, _, complete = service._scan(Path('/checkout'), 60, 120, state, 'hourly', legacyPaper=True)
        self.assertTrue(complete)
        self.assertEqual(report['status'], 'ok')
        self.assertEqual(report['paper'], {'status': 'unavailable', 'errorType': 'RuntimeError'})
        self.assertNotIn('hidden', json.dumps(report))

    def testHistoricalSamplerPreservesEveryDeclaredAnalysisStatus(self):
        from paper_sampling import _status
        from live.core.market_analysis.currency_analysis_record import CurrencyAnalysisStatus
        for status in CurrencyAnalysisStatus:
            self.assertEqual(_status(status.value), status.value)

    def testShortDisplayIncludesPaperCoverageAndRetainedDelay(self):
        report = self.inspect({'paper_samples_19700101.jsonl': [_sample(60, 0, 70000)]}, end=90)
        output = formatReport({'status': 'ok', 'paper': report})
        self.assertIn('Paper stability: ok; samples=1/1', output)
        self.assertIn('Paper delay barCloseToReceive: full-minute=1', output)


if __name__ == '__main__':
    unittest.main()
