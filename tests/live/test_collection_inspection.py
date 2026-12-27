"""Synthetic inspection tests. No files, database sessions or exchange connections."""

import asyncio
import copy
import io
import json
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from live.core.inspection import service
from live.core.inspection.command import formatReport, main, parseTimestamp, runInspection
from live.core.inspection.runtime import _isLive


class CollectionInspectionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[2]
        self.states = {}
        self.market = {'status': 'complete', 'complete': True, 'collection': {'BTCUSDT': [True, True]},
                       'history': {'BTCUSDT': {target: {'good_seconds': 60000} for target in service._ROW_BYTES}},
                       'database_size_bytes': 1000000, 'outstanding_gaps': [], 'hourly': []}
        self.logs = {'coverage': {'complete': True}, 'counts': {'error': 0}}
        self.runtime = {'kind': 'runtime_snapshot', 'observedAt': 10000, 'live': {
            'processCount': 2, 'observedProcessCount': 2, 'cpuSeconds': 12.0,
            'processIdentities': [{'pid': 10, 'startedAt': 1}, {'pid': 11, 'startedAt': 2}],
            'rssBytes': 100, 'privateBytes': 80}}
        self.save = mock.Mock(side_effect=self.saveState)
        self.marketScan = mock.Mock(side_effect=lambda *args, **kwargs: copy.deepcopy(self.market))
        for name, value in (
                ('_stateLock', mock.Mock(return_value=nullcontext())),
                ('_loadState', mock.Mock(side_effect=lambda path: copy.deepcopy(self.states.get(str(path), service._emptyState())))),
                ('_saveState', self.save), ('_physicalLogs', mock.Mock(return_value=1000)),
                ('inspectMarket', self.marketScan),
                ('inspectLogs', mock.Mock(side_effect=lambda *args: copy.deepcopy(self.logs))),
                ('inspectPaper', mock.Mock(return_value={'status': 'unavailable'})),
                ('inspectRuntime', mock.Mock(side_effect=lambda *args: copy.deepcopy(self.runtime)))):
            patch = mock.patch.object(service, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.clock = mock.patch.object(service.time, 'time', return_value=10000).start()
        self.addCleanup(mock.patch.stopall)

    def saveState(self, path, state):
        self.states[str(path)] = copy.deepcopy(state)

    def inspect(self, **kwargs):
        return service.inspectCollection(self.root, **kwargs)

    def testFirstDefaultUsesOneHourThenResumesAtClosedMinute(self):
        first = self.inspect(now=10031)
        self.assertEqual(first['window'], {'start': 6420, 'end': 10020, 'endExclusive': True})
        self.assertTrue(first['checkpoint']['advanced'])
        self.assertFalse(first['rates']['available'])
        self.clock.return_value = 10100
        second = self.inspect(now=10111)
        self.assertEqual(second['window']['start'], 10020)
        self.assertEqual(second['window']['end'], 10080)

    def testGeneralLiveStatusDoesNotRequirePaperMonitorOrGateCheckpoint(self):
        live = {'status': 'partial', 'accounts': [{'worker': 'ahashed'}], 'analyses': [],
                'coverage': {'accounts': {'complete': True, 'observedRows': 1, 'expectedRows': 1},
                             'analyses': {'complete': False, 'reason': 'status_not_observed'}}}
        with mock.patch.object(service, 'inspectDiagnostics', return_value={'status': 'available', 'liveStatus': live}):
            report = self.inspect(now=10031, legacyPaper=False)
        service.inspectPaper.assert_not_called()
        self.assertTrue(report['checkpoint']['advanced'])
        self.assertEqual(report['status'], 'ok')
        self.assertEqual(report['live']['status'], 'partial')
        self.assertEqual(report['paper']['status'], 'not_requested')
        output = formatReport(report)
        self.assertIn('Live accounts/analysis: partial', output)
        self.assertIn('status_not_observed', output)

    def testUnavailableGeneralStatusHasExplicitUnknownCoverage(self):
        with mock.patch.object(service, 'inspectDiagnostics', return_value={'status': 'unavailable'}):
            report = self.inspect(now=10031)
        self.assertEqual(report['live']['status'], 'unavailable')
        self.assertFalse(report['live']['coverage']['accounts']['complete'])
        self.assertTrue(report['checkpoint']['advanced'])

    def testDefaultInspectionStillIncludesHistoricalPaperEvidence(self):
        service.inspectPaper.return_value = {'status': 'ok', 'coverage': {'observedSamples': 1}}
        report = self.inspect(now=10031)
        service.inspectPaper.assert_called_once()
        self.assertEqual(report['paper']['coverage']['observedSamples'], 1)

    def testHourlyCheckpointIsIndependentAndClosesAtHour(self):
        self.inspect(now=10031)
        hourly = self.inspect(hourly=True, resumeFrom=3600, now=10931)
        self.assertEqual(hourly['window']['start'], 3600)
        self.assertEqual(hourly['window']['end'], 10800)
        self.assertEqual(hourly['mode'], 'hourly')
        self.assertEqual(len(self.states), 2)

    def testLastNeverScansOrWrites(self):
        expected = self.inspect(now=10031)
        self.marketScan.reset_mock()
        self.save.reset_mock()
        self.assertEqual(self.inspect(last=True), expected)
        self.marketScan.assert_not_called()
        self.save.assert_not_called()
        service.inspectRuntime.assert_called_once()

    def testLastWithoutStateReturnsNoReport(self):
        self.assertEqual(self.inspect(last=True)['status'], 'no_report')
        self.marketScan.assert_not_called()

    def testExplicitWindowIsReadOnlyAndNeverReportsKips(self):
        self.inspect(now=10031)
        before = copy.deepcopy(self.states)
        self.save.reset_mock()
        report = self.inspect(start=3600, end=7200, now=11000)
        self.assertEqual(report['mode'], 'manual')
        self.assertEqual(report['rates']['reason'], 'manual_window')
        self.assertFalse(report['checkpoint']['advanced'])
        self.assertEqual(self.states, before)
        self.save.assert_not_called()
        self.assertEqual(self.marketScan.call_args.kwargs['previous_gaps'], [])

    def testGapAdvancesButQueueIsPassedBackForLateRows(self):
        gap = {'symbol': 'BTCUSDT', 'target': 'depth', 'start': 6480, 'end': 6540, 'reasons': ['missing']}
        self.market['outstanding_gaps'] = [gap]
        first = self.inspect(now=10031)
        self.assertTrue(first['checkpoint']['advanced'])
        self.market['outstanding_gaps'] = []
        second = self.inspect(now=10111)
        self.assertEqual(self.marketScan.call_args.kwargs['previous_gaps'], [gap])
        self.assertTrue(second['checkpoint']['advanced'])
        state = next(iter(self.states.values()))
        self.assertEqual(state['outstanding'], [])

    def testReadFailurePreservesCheckpointAndDoesNotLeakDriverText(self):
        self.inspect(now=10031)
        self.marketScan.side_effect = RuntimeError('password=not-for-output')
        report = self.inspect(now=10111)
        self.assertEqual(report['status'], 'partial')
        self.assertFalse(report['checkpoint']['advanced'])
        self.assertEqual(report['checkpoint']['current'], 10020)
        self.assertNotIn('not-for-output', json.dumps(report))

    def testFirstFailureRetainsOriginalStartOnNextAttempt(self):
        self.logs['coverage']['complete'] = False
        first = self.inspect(now=10031)
        self.assertFalse(first['checkpoint']['advanced'])
        self.logs['coverage']['complete'] = True
        second = self.inspect(now=14031)
        self.assertEqual(second['window']['start'], first['window']['start'])

    def testRatesUseObservedElapsedAndGoodSecondsDelta(self):
        self.inspect(now=10031)
        self.clock.return_value = 10010
        for row in self.market['history']['BTCUSDT'].values():
            row['good_seconds'] += 20000
        self.market['database_size_bytes'] += 500000
        report = self.inspect(now=10111)
        self.assertEqual(report['rates']['elapsedSeconds'], 10)
        self.assertEqual(report['rates']['kips'], {target: 2.0 for target in service._ROW_BYTES})
        self.assertAlmostEqual(report['rates']['logicalMBps'], 2 * (132 + 156 + 105 + 81) / 60000)
        self.assertEqual(report['physical']['database']['deltaBytes'], 500000)
        self.assertEqual(report['physical']['database']['MBps'], .05)

    def testScopeChangeAndCounterDecreaseDoNotInventRates(self):
        self.inspect(now=10031)
        self.clock.return_value = 10010
        self.market['history']['BTCUSDT']['depth']['good_seconds'] = 1
        decreased = self.inspect(now=10111)
        self.assertEqual(decreased['rates']['reason'], 'valid_seconds_decreased')
        self.clock.return_value = 10020
        self.market['collection']['ETHUSDT'] = [True, True]
        changed = self.inspect(now=10211)
        self.assertEqual(changed['rates']['reason'], 'scope_changed')

    def testRuntimeCpuRequiresSamePidAndStartTimes(self):
        self.inspect(now=10031)
        self.runtime['observedAt'] += 10
        self.runtime['live']['cpuSeconds'] += 15
        report = self.inspect(now=10111)
        self.assertEqual(report['runtime']['live']['cpuPercent'], 150)
        self.runtime['observedAt'] += 10
        self.runtime['live']['processIdentities'][0]['startedAt'] = 30
        report = self.inspect(now=10211)
        self.assertNotIn('cpuPercent', report['runtime']['live'])

    def testSaveFailureReportsUnchangedCheckpoint(self):
        self.save.side_effect = OSError('sensitive local path')
        report = self.inspect(now=10031)
        self.assertFalse(report['checkpoint']['advanced'])
        self.assertEqual(report['status'], 'partial')
        self.assertEqual(report['issues'][-1]['code'], 'save_failed')

    def testSameMinuteAndRegressedClockNeverRegressState(self):
        self.inspect(now=10031)
        before = copy.deepcopy(self.states)
        self.marketScan.reset_mock()
        report = self.inspect(now=9000)
        self.assertTrue(report['cached'])
        self.assertFalse(report['checkpoint']['advanced'])
        self.assertEqual(self.states, before)
        self.marketScan.assert_not_called()

    def testInvalidWindowsAreRejectedBeforeScanning(self):
        for arguments in ({'start': 61, 'end': 120}, {'start': 120, 'end': 60},
                          {'start': 60, 'end': 120, 'hourly': True}, {'resumeFrom': 10800}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.inspect(now=10031, **arguments)
        self.marketScan.assert_not_called()

    def testCheckpointLockRejectsConcurrentScan(self):
        service._stateLock.side_effect = ValueError('Another inspection is running')
        with self.assertRaises(ValueError):
            self.inspect(now=10031)
        self.marketScan.assert_not_called()
        self.save.assert_not_called()


class InspectionAdapterTests(unittest.TestCase):
    def testKstAndExplicitOffsetRepresentSameMinute(self):
        self.assertEqual(parseTimestamp('2026-12-18T08:00'), parseTimestamp('2026-12-17T23:00+00:00'))
        self.assertEqual(parseTimestamp('2026-12-18T08:00+09:00'), parseTimestamp('2026-12-17T23:00Z'))
        for value in ('invalid', '2026-12-18T08:00:01', '2026-12-18T08:00:00.123'):
            with self.assertRaises(ValueError):
                parseTimestamp(value)

    def testAdaptersUseSameApiAndJsonWithoutRawExceptions(self):
        root = Path(__file__).resolve().parents[2]
        with mock.patch('live.core.inspection.command.inspectCollection', return_value={'status': 'ok'}) as inspect:
            output, code = runInspection(root, ['--json', '--hourly', '--resume-from', '2026-12-18T08:00'])
        self.assertEqual(json.loads(output), {'status': 'ok'})
        self.assertEqual(code, 0)
        self.assertTrue(inspect.call_args.kwargs['hourly'])
        self.assertEqual(inspect.call_args.kwargs['resumeFrom'], parseTimestamp('2026-12-18T08:00'))
        with (mock.patch('live.core.inspection.command.runInspection', side_effect=RuntimeError('password=hidden')),
              mock.patch('sys.stdout', new_callable=io.StringIO) as output):
            self.assertEqual(main(['--json'], root=root), 2)
        self.assertEqual(json.loads(output.getvalue()), {'status': 'error', 'errorType': 'RuntimeError'})

    def testHourlyFromAliasIsRejectedAndHelpDoesNotScan(self):
        with mock.patch('live.core.inspection.command.inspectCollection') as inspect:
            with self.assertRaises(ValueError):
                runInspection('.', ['--hourly', '--from', '2026-12-18T08:00'])
            output, code = runInspection('.', ['--help'])
        self.assertIn('--resume-from', output)
        self.assertEqual(code, 0)
        inspect.assert_not_called()

    def testSummaryCountsUnexplainedMinutesOnceAndUsesKlineNoTrade(self):
        report = {'status': 'ok', 'market': {'hourly': [
            {'start': 0, 'end': 3600, 'targets': {'kline': {'expected_minutes': 60, 'valid_minutes': 57,
              'invalid_minutes': 3, 'missing_minutes': 2, 'zero_trade_minutes': 4},
              'aggTrade': {'expected_minutes': 60, 'valid_minutes': 57, 'invalid_minutes': 3,
              'missing_minutes': 2, 'expected_no_trade_minutes': 2}}},
            {'start': 3600, 'end': 7200, 'targets': {}}]}}
        output = formatReport(report)
        self.assertIn('kline minutes: valid=57/60, missing=2, incomplete=0, no-trade=4', output)
        self.assertIn('invalid/missing target-minutes=4', output)

    def testCliDispatchDoesNotScanOnMainOrInputThread(self):
        from live.core.cli.commands import LiveCommands
        console = SimpleNamespace(pathProject='.', _closed=threading.Event(), notify=mock.Mock())
        role = LiveCommands(console)
        with mock.patch('live.core.cli.commands.threading.Thread') as worker:
            self.assertTrue(role.execute('market', ['inspect', '--json']))
        worker.return_value.start.assert_called_once()
        console.notify.assert_not_called()
        with mock.patch('live.core.inspection.command.runInspection', return_value=('{}', 0)) as inspect:
            worker.call_args.kwargs['target']()
        inspect.assert_called_once_with('.', ['--json'])
        console.notify.assert_called_once_with('{}')
        with mock.patch.object(role, '_startInspection') as start:
            self.assertTrue(asyncio.run(role.readCommand('market inspect --last', mock.Mock())))
        start.assert_called_once_with(['--last'])

    def testRuntimeMatchesOnlyThisCheckoutLiveMain(self):
        root = Path(__file__).resolve().parents[2]
        process = SimpleNamespace(cmdline=lambda: ['python', str(root / 'src/live/core/main.py')], cwd=lambda: str(root))
        self.assertTrue(_isLive(process, root))
        process.cmdline = lambda: ['python', '-m', 'live.core.main']
        self.assertTrue(_isLive(process, root))
        process.cwd = lambda: str(root.parent)
        self.assertFalse(_isLive(process, root))


class InspectionLogFastPathTests(unittest.TestCase):
    def record(self, message, process='ANALYZER0', pid=1, module='worker'):
        return {'timestamp': '1970-01-01T00:01:00+00:00', 'message': message,
                'process': process, 'pid': pid, 'module': module, 'level': 'INFO'}

    def testUnrelatedPaperSourcesSkipHashingAndRegexAfterValidation(self):
        from live.core.inspection import logs
        pending = {}
        logs._parse(self.record('market websocket connected', 'DATAMANAGER'), pending)
        with (mock.patch.object(logs.hashlib, 'sha256', side_effect=AssertionError('unexpected hash')),
              mock.patch.object(logs.re, 'search', side_effect=AssertionError('unexpected regex'))):
            for process in ('ANALYZER0', 'TRADEMANAGER', 'MASTER'):
                self.assertIsNone(logs._parse(self.record('paper account processed', process), pending))
            with self.assertRaises(ValueError):
                logs._parse(self.record(None), pending)
            malformed = self.record('paper account processed')
            malformed['timestamp'] = 'invalid'
            with self.assertRaises(ValueError):
                logs._parse(malformed, pending)

    def testTaggedNonMarketSourceKeepsIsolatedContinuationsAndClearsOnPrivateRows(self):
        from live.core.inspection import logs
        pending = {}
        event = logs._parse(self.record('[DATAMANAGER-MARKETDATAWORKER] market error'), pending)
        logs._parse(self.record('* HTTP Status: 429', pid=2), pending, 61)
        self.assertNotIn('http_status', event)
        logs._parse(self.record('* HTTP Status: 503'), pending, 61)
        self.assertEqual(event['http_status'], 503)
        logs._parse(self.record('paper account updated'), pending, 61)
        logs._parse(self.record('* HTTP Status: 429'), pending, 62)
        self.assertEqual(event['http_status'], 503)
        self.assertFalse(pending)

    def testContinuationDeadlineAndNonContinuationStillClearPending(self):
        from live.core.inspection import logs
        for message, epoch in (('* HTTP Status: 429', 63), ('unrelated normal message', 61)):
            with self.subTest(message=message):
                pending = {}
                event = logs._parse(self.record('[DATAMANAGER-MARKETDATAWORKER] market error'), pending)
                logs._parse(self.record(message), pending, epoch)
                self.assertNotIn('http_status', event)
                if not message.startswith('*'):
                    self.assertFalse(pending)

    def testAlreadyValidatedEpochAvoidsSecondTimestampParse(self):
        from live.core.inspection import logs
        record = self.record('market Timestamp=301, Count=4', 'DATAMANAGER')
        expected = logs._parse(record, {})
        with mock.patch.object(logs, 'datetime') as timestamp:
            actual = logs._parse(record, {}, 60)
        timestamp.fromisoformat.assert_not_called()
        self.assertEqual(actual, expected)
        self.assertEqual(actual['bucket'], 300)
        self.assertEqual(actual['extra_rows'], 4)

    def testFieldSkipRetainsUnicodeCaseInsensitiveAndBoundarySemantics(self):
        from live.core.inspection import logs
        self.assertEqual(logs._value('SYMBOL=BTCUSDT', 'symbol'), 'BTCUSDT')
        self.assertEqual(logs._value('\u017fymbol=ETHUSDT', 'symbol'), 'ETHUSDT')
        self.assertIsNone(logs._value('other_symbol=BTCUSDT', 'symbol'))
        self.assertIsNone(logs._numeric('market connected', 'Retry-After'))


class InspectionAtomicStateTests(unittest.TestCase):
    def legacyState(self):
        history = {'BTCUSDT': {target: {'first_open': 60, 'good_seconds': 60000}
                               for target in service._ROW_BYTES}}
        state = service._emptyState()
        state.update(checkpoint=7200,
                     snapshot={'observedAt': 7210, 'end': 7200,
                               'scope': [['BTCUSDT', target] for target in service._ROW_BYTES]},
                     lastReport={'status': 'ok', 'observedAt': 7210, 'window': {'start': 3600, 'end': 7200},
                                 'market': {'complete': True, 'history': history}})
        return state

    def testLegacyScopeRestoresFromSameSuccessfulObservationWithoutWriting(self):
        state = self.legacyState()
        encoded = json.dumps(state)
        with (mock.patch.object(Path, 'read_text', return_value=encoded),
              mock.patch.object(Path, 'open') as opened,
              mock.patch.object(service, '_saveState') as save):
            loaded = service._loadState(Path('unused.json'))
        self.assertEqual(loaded['snapshot']['scope'],
                         [['BTCUSDT', target, 60] for target in service._ROW_BYTES])
        self.assertEqual(state['snapshot']['scope'],
                         [['BTCUSDT', target] for target in service._ROW_BYTES])
        previous = loaded['snapshot']
        previous.update(collection={}, validSeconds={target: 60000 for target in service._ROW_BYTES})
        current = copy.deepcopy(previous)
        current.update(observedAt=7270, end=7260,
                       validSeconds={target: 120000 for target in service._ROW_BYTES})
        rates, _ = service._compare(current, previous)
        self.assertTrue(rates['available'])
        self.assertEqual(rates['kips'], {target: 1.0 for target in service._ROW_BYTES})
        opened.assert_not_called()
        save.assert_not_called()

    def testLegacyScopeStaysUncomparableWithoutCompleteMatchingEvidence(self):
        mutations = (
            lambda state: state['lastReport'].update(status='partial'),
            lambda state: state['lastReport'].update(observedAt=7211),
            lambda state: state['lastReport']['window'].update(end=7140),
            lambda state: state['snapshot']['scope'].pop(),
            lambda state: state['snapshot']['scope'].append(['ETHUSDT', 'kline']),
            lambda state: state['lastReport']['market']['history']['BTCUSDT']['depth'].pop('first_open'),
            lambda state: state['lastReport']['market']['history']['BTCUSDT']['depth'].update(first_open=None),
            lambda state: state['lastReport']['market']['history']['BTCUSDT'].pop('depth'),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(case=index):
                state = self.legacyState()
                mutate(state)
                original = copy.deepcopy(state['snapshot']['scope'])
                with mock.patch.object(Path, 'read_text', return_value=json.dumps(state)):
                    loaded = service._loadState(Path('unused.json'))
                self.assertEqual(loaded['snapshot']['scope'], original)

    def testStateReplacementFollowsFlushAndFsync(self):
        path = Path(__file__).resolve().parent / 'unused_inspection_state.json'
        handle = mock.mock_open()
        handle.return_value.fileno.return_value = 77
        events = []
        with mock.patch.object(Path, 'open', handle), mock.patch.object(service.os, 'fsync', side_effect=lambda descriptor: events.append(('sync', descriptor))), mock.patch.object(service.os, 'replace', side_effect=lambda *args: events.append(('replace', args))):
            service._saveState(path, service._emptyState())
        self.assertEqual(events[0], ('sync', 77))
        self.assertEqual(events[1], ('replace', (path.with_suffix('.pending'), path)))
        handle.return_value.flush.assert_called_once()

    def testCorruptStateIsNotSilentlyReset(self):
        with mock.patch.object(Path, 'read_text', return_value='{"version":999}'):
            with self.assertRaises(ValueError):
                service._loadState(Path('unused.json'))
