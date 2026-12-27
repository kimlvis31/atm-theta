"""Offline paper timing evidence; all logs and SQLite fixtures remain in memory."""

from datetime import datetime, timezone
import fnmatch
import gzip
import io
import json
from pathlib import Path
import sqlite3
import stat
from types import SimpleNamespace
import unittest
from unittest import mock

from live.core.inspection import paper_decisions as decisions


START = int(datetime(2026, 11, 29, tzinfo=timezone.utc).timestamp())


def record(offset, message, process='TRADEMANAGER', level='INFO', module='stdout'):
    return (json.dumps(dict(timestamp=datetime.fromtimestamp(START+offset, timezone.utc).isoformat(),
        message=message, process=process, pid=1, level=level, module=module))+'\n').encode()


def row(symbol='BTCUSDT', multiplier=1, sampled=False):
    phases = [value*multiplier*1000000 for value in (1, 100, 2, 3, 4, 5, 6, 7, 8)]
    return [symbol, START-60, sampled, *phases, sum(phases)]


def timing(offset, account='ATM_PAPER_01', rows=None):
    payload = dict(version=1, unit='ns', priorAccount_ns=[['UNRELATED_PRIVATE', 100]],
                   priorAccountsOther_ns=20, rows=rows if rows is not None else [row()])
    return record(offset, '[TRADEMANAGER-ACCOUNTSWORKER-date] PaperDecisionTiming account='+account+' data='+json.dumps(payload))


class MemoryPath:
    def __init__(self, filesystem, name='repo'):
        self.filesystem, self.path = filesystem, name

    def __truediv__(self, name):
        return MemoryPath(self.filesystem, self.path+'/'+name)

    def __str__(self):
        return self.path

    @property
    def name(self):
        return self.path.rsplit('/', 1)[-1]

    @property
    def parent(self):
        return MemoryPath(self.filesystem, self.path.rsplit('/', 1)[0])

    def resolve(self):
        return self

    def glob(self, pattern):
        return [MemoryPath(self.filesystem, name) for name in list(self.filesystem.files)
                if name.startswith(self.path+'/') and fnmatch.fnmatch(name.rsplit('/', 1)[-1], pattern)]

    def stat(self):
        item = self.filesystem.files[self.path]
        if isinstance(item, OSError):
            raise item
        return SimpleNamespace(st_size=len(item['data']), st_dev=1, st_ino=item['inode'],
                               st_mtime_ns=item.get('mtime_ns', item['version']), st_mode=stat.S_IFREG)


class MemoryLogs:
    def __init__(self):
        self.files, self.sequence, self.opens = {}, 0, 0

    def put(self, name, data):
        self.sequence += 1
        self.files['repo/logs/live/core/'+name] = dict(data=data, inode=self.sequence, version=self.sequence)

    def open(self, path, mode):
        self.opens += 1
        data = self.files[str(path)]['data']
        return io.BytesIO(gzip.decompress(data) if path.name.endswith('.gz') else data)


class PaperDecisionTests(unittest.TestCase):
    def setUp(self):
        decisions._CACHE.clear()
        self.fs = MemoryLogs()
        for patch in (mock.patch.object(decisions, 'Path', return_value=MemoryPath(self.fs)),
                      mock.patch.object(decisions, 'open', side_effect=self.fs.open, create=True),
                      mock.patch.object(decisions.gzip, 'open', side_effect=self.fs.open),
                      mock.patch.object(decisions, '_fills', return_value={'status': 'unavailable'})):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(decisions._CACHE.clear)

    def inspect(self, start=0, end=60):
        return decisions.inspectDecisions(Path('repo'), START+start, START+end)

    def testBoundedOmissionsPreserveTimingCounts(self):
        payload = dict(version=1, unit='ns', rows=[row()], omissions=dict(
            counts={'expired_price': 2, 'queued_after_round_start': 1}, omitted=1,
            evidence=[dict(symbol='ZILUSDT', openTime=START-60, reason='expired_price',
                           deviation=.006, delay_ms=927.83, private='discard'),
                      dict(symbol='BTCUSDT', openTime=START-60, reason='queued_after_round_start',
                           queued_after_start_ms=2)]))
        self.fs.put('2026-11-29.log', record(1, 'PaperDecisionTiming account=ATM_PAPER_01 data='+json.dumps(payload)))
        result = self.inspect()['accounts']['ATM_PAPER_01']
        self.assertEqual(result['measured_decisions'], 1)
        self.assertEqual(result['timing_records'], 1)
        self.assertEqual(result['diagnostic_counts'], payload['omissions']['counts'])
        self.assertEqual(result['diagnostic_evidence_omitted'], 1)
        self.assertNotIn('private', result['diagnostic_evidence'][0])
        payload['rows'] = []
        self.fs.put('2026-11-29.log', record(1, 'PaperDecisionTiming account=ATM_PAPER_01 data='+json.dumps(payload)))
        decisions._CACHE.clear()
        result = self.inspect()['accounts']['ATM_PAPER_01']
        self.assertEqual(result['measured_decisions'], 0)
        self.assertEqual(result['timing_records'], 0)
        self.assertEqual(result['diagnostic_counts']['expired_price'], 2)

    def testWindowPhasesStatisticsAndUnknownFourthAccount(self):
        self.fs.put('2026-11-29.log', timing(-1)+timing(0, rows=[row(), row('XRPUSDT', 2, True)])+
                    timing(30, 'ATM_PAPER_02')+timing(60))
        result = self.inspect()
        first = result['accounts']['ATM_PAPER_01']
        self.assertEqual(first['measured_decisions'], 2)
        self.assertEqual(first['sampled_decisions'], 1)
        self.assertEqual(first['timings']['total']['mean_ms'], 204)
        self.assertEqual(first['timings']['total']['p95_ms'], 272)
        self.assertEqual(first['timings']['timer_wait']['mean_ms'], 150)
        self.assertEqual(first['timings']['active_path']['max_ms'], 72)
        self.assertEqual(first['timings']['strategy']['slowest'],
                         {'symbol': 'XRPUSDT', 'time': START, 'open_time': START-60})
        fourth = result['accounts']['ATM_PAPER_04']
        self.assertEqual(fourth['status'], 'unmeasured')
        self.assertEqual(fourth['unavailable_reason'], 'account_not_instrumented')
        self.assertIsNone(fourth['timings']['total']['mean_ms'])
        self.assertIsNone(first['unmeasured_decisions'])
        self.assertNotIn('UNRELATED_PRIVATE', json.dumps(result))
        self.assertNotIn('UNRELATED_PRIVATE', repr(decisions._CACHE))
        json.dumps(result, allow_nan=False)

    def testInvalidRowsDoNotBecomeZeroLatencyAndErrorsRemainSeparate(self):
        bad = row()
        bad[3] = -1
        self.fs.put('2026-11-29.log', timing(1, rows=[bad, row()])+record(2, 'PaperDecisionTiming checkpoint failed: decision',
                    level='ERROR', module='live.core.paper_timing')+record(3, 'PaperDecisionTiming account=ATM_PAPER_01 data={}'))
        result = self.inspect()
        self.assertEqual(result['accounts']['ATM_PAPER_01']['invalid_rows'], 1)
        self.assertEqual(result['accounts']['ATM_PAPER_01']['measured_decisions'], 1)
        self.assertEqual(result['counts']['timing_checkpoint_error'], 1)
        self.assertEqual(result['coverage']['invalid_records'], 1)
        self.assertFalse(result['coverage']['complete'])

    def testRotationsGzipCacheAndOtherDates(self):
        self.fs.put('2020-01-01.log', b'old logs must never open')
        self.fs.put('2026-11-29.1.log.gz', gzip.compress(timing(1)))
        self.fs.put('2026-11-29.log', timing(2, 'ATM_PAPER_02'))
        first = self.inspect()
        opens = self.fs.opens
        second = self.inspect()
        self.assertEqual(self.fs.opens, opens)
        self.assertEqual(len(second['coverage']['files']), 2)
        self.assertTrue(all(item['cached'] for item in second['coverage']['files']))
        self.assertEqual(first['accounts'], second['accounts'])

    def testCompressedNewerHeadCannotConsumeBudgetBeforeTargetRotation(self):
        later = record(7200, 'Later data ' + 'x'*2000, process='DATAMANAGER')*300
        self.fs.put('2026-11-29.2.log.gz', gzip.compress(later))
        self.fs.put('2026-11-29.1.log.gz', gzip.compress(timing(1)))
        for item in self.fs.files.values():
            item['mtime_ns'] = (START+7500)*10**9
        with mock.patch.object(decisions, '_MAX_BYTES', 160*1024):
            result = self.inspect()
        self.assertEqual(result['accounts']['ATM_PAPER_01']['measured_decisions'], 1)
        self.assertTrue(result['coverage']['scan_limited'])
        self.assertFalse(result['coverage']['complete'])
        deferred = result['coverage']['deferred_compressed_files']
        self.assertTrue(deferred)
        self.assertEqual(deferred[0]['file'], '2026-11-29.2.log.gz')
        self.assertFalse(deferred[0]['complete'])
        self.assertLess(deferred[0]['sampled_bytes'], len(later))

    def testAppendPartialLineAndWindowAdvance(self):
        content = timing(1)+timing(70)
        self.fs.put('2026-11-29.log', content+timing(80)[:-1])
        self.assertEqual(self.inspect()['coverage']['partial_lines'], 1)
        item = self.fs.files['repo/logs/live/core/2026-11-29.log']
        item['data'] += b'\n'
        item['version'] += 1
        later = self.inspect(start=60, end=90)
        self.assertEqual(later['accounts']['ATM_PAPER_01']['measured_decisions'], 2)
        self.assertEqual(later['coverage']['partial_lines'], 0)

    def testSameWindowAppendAfterOutOfOrderFutureRecordCountsOnce(self):
        self.fs.put('2026-11-29.log', timing(1)+timing(70)+timing(2))
        self.assertEqual(self.inspect()['accounts']['ATM_PAPER_01']['measured_decisions'], 2)
        item = self.fs.files['repo/logs/live/core/2026-11-29.log']
        item['data'] += timing(3)
        item['version'] += 1
        result = self.inspect()
        self.assertEqual(result['accounts']['ATM_PAPER_01']['measured_decisions'], 3)
        self.assertEqual(result['accounts']['ATM_PAPER_01']['timing_records'], 3)

    def testSlowIncidentsKeepOnlyAllowedScalars(self):
        data = record(1, 'Paper Test Analysis Result Processing Was Slow.', level='WARNING')
        for line in ('Local ID: ATM_PAPER_01', 'Queue Depth Before: 400', 'Queue Depth After: 0',
                     'Elapsed [ms]: 310.123', 'Slowest Symbol: BTCUSDT', 'Error: secret=do-not-return'):
            data += record(1, ' * '+line, level='WARNING')
        data += record(3, 'Paper Test Trade Handler Processing Was Slow.', level='WARNING')
        data += record(3, ' * Local ID: PRIVATE_ACCOUNT', level='WARNING')
        data += record(4, 'Manager process failed\nTraceback private-secret', level='ERROR')
        data += record(5, 'Analyzer process failed\nTraceback private-secret', process='ANALYZER2', level='ERROR')
        data += record(6, 'Inference service exited with code 1 secret=private-secret', level='ERROR',
                       module='common.neural_networks.inference_service')
        data += record(7, 'Account Data Read Failed: password=private-secret', level='ERROR')
        self.fs.put('2026-11-29.log', data)
        result = self.inspect()
        self.assertEqual(len(result['incidents']), 4)
        slow = result['incidents'][0]
        self.assertEqual(slow['account'], 'ATM_PAPER_01')
        self.assertEqual(slow['elapsed_ms'], 310.123)
        self.assertEqual(slow['queue_before'], 400)
        self.assertEqual(slow['queue_after'], 0)
        self.assertEqual(result['counts']['analyzer_crash'], 1)
        self.assertEqual(result['counts']['inference_crash'], 1)
        for value in ('PRIVATE_ACCOUNT', 'private-secret', 'do-not-return', 'Traceback'):
            self.assertNotIn(value, json.dumps(result))
            self.assertNotIn(value, repr(decisions._CACHE))

    def testScanAndRetentionLimitsAreExplicit(self):
        self.fs.put('2026-11-29.log', timing(1, rows=[row(), row(), row()]))
        with mock.patch.object(decisions, '_MAX_DECISIONS', 2):
            result = self.inspect()
        self.assertGreater(result['coverage']['omitted_records'], 0)
        self.assertFalse(result['coverage']['complete'])
        decisions._CACHE.clear()
        with mock.patch.object(decisions, '_MAX_BYTES', 10):
            result = self.inspect()
        self.assertTrue(result['coverage']['scan_limited'])

    def testDecisionSamplesBeyondEventLimitKeepExactStatistics(self):
        chunks = [timing(1, rows=[row()]*1000)]*150
        chunks.append(timing(2, rows=[row('XRPUSDT', 2, True)]))
        self.fs.put('2026-11-29.log', b''.join(chunks))
        result = self.inspect()
        account = result['accounts']['ATM_PAPER_01']
        self.assertEqual(account['measured_decisions'], 150001)
        self.assertEqual(account['sampled_decisions'], 1)
        self.assertEqual(account['timings']['total']['p95_ms'], 136)
        self.assertEqual(account['timings']['total']['max_ms'], 272)
        self.assertEqual(account['timings']['total']['slowest']['symbol'], 'XRPUSDT')
        self.assertEqual(result['coverage']['omitted_records'], 0)
        self.assertTrue(result['coverage']['complete'])

    def testMultiHourScanBudgetScalesAndHasHardCeiling(self):
        self.fs.put('2026-11-29.log', timing(1)+timing(3601))
        with mock.patch.object(decisions, '_MAX_BYTES', len(timing(1))+10):
            result = self.inspect(end=7200)
        self.assertTrue(result['coverage']['complete'])
        self.assertEqual(result['accounts']['ATM_PAPER_01']['measured_decisions'], 2)
        decisions._CACHE.clear()
        with mock.patch.object(decisions, '_MAX_BYTES', 100), mock.patch.object(decisions, '_MAX_SCAN_BYTES', 150):
            result = self.inspect(end=7*3600)
        self.assertEqual(result['coverage']['scan_budget_bytes'], 150)
        self.assertTrue(result['coverage']['scan_limited'])

    def testExpectedValidationRejectionsAreNotExceptions(self):
        quantity = "A Trade Handler Failed Quantity Test And Will Be Discarded. - 'ZERO QUANTITY'"
        server = 'A Trade Handler Failed Server Filter Test And Will Be Discarded.'
        self.fs.put('2026-11-29.log', record(1, quantity)+record(1, ' * Local ID: ATM_PAPER_01')+
                    record(2, server, level='WARNING')+record(2, ' * Local ID: ATM_PAPER_02')+
                    record(3, quantity)+record(3, ' * Local ID: PRIVATE_ACCOUNT')+
                    record(4, 'An Unexpected Error Occurred While Evaluating Strategy.', level='ERROR'))
        result = self.inspect()
        self.assertEqual(result['counts']['trade_manager_error'], 1)
        self.assertEqual(result['counts']['trade_handler_quantity_rejected'], 1)
        self.assertEqual(result['counts']['trade_handler_server_filter_rejected'], 1)
        self.assertEqual(result['validation_rejections'], {'count': 2,
            'counts': {'trade_handler_quantity_rejected': 1, 'trade_handler_server_filter_rejected': 1},
            'first_time': START+1, 'last_time': START+2})
        self.assertEqual([item['category'] for item in result['incidents']], ['trade_manager_error'])
        self.assertNotIn('PRIVATE_ACCOUNT', json.dumps(result))

    def testMarketOnlyBytesAreSkippedBeforeJsonParsing(self):
        self.fs.put('2026-11-29.log', record(1, 'Market stream data', process='DATAMANAGER')+
                    record(1, 'Normal account worker update')+
                    record(2, 'Manager process failed', level='ERROR'))
        original = json.loads
        decoded = []
        def loads(value, *args, **kwargs):
            decoded.append(value)
            return original(value, *args, **kwargs)
        with mock.patch.object(decisions.json, 'loads', side_effect=loads):
            result = self.inspect()
        self.assertEqual(result['counts']['trade_manager_crash'], 1)
        self.assertEqual(len(decoded), 1)
        self.assertNotIn(b'DATAMANAGER', decoded[0])

    def testEscapedContinuationStillAssociatesVirtualIdentity(self):
        self.fs.put('2026-11-29.log', record(1, 'Paper Test Analysis Result Processing Was Slow.')+
                    record(1, '\t* Local ID: ATM_PAPER_02'))
        result = self.inspect()
        self.assertEqual(result['incidents'][0]['account'], 'ATM_PAPER_02')

    def testOrdinaryMessageInvalidatesPendingContinuation(self):
        self.fs.put('2026-11-29.log', record(1, 'Paper Test Analysis Result Processing Was Slow.')+
                    record(1, 'Normal worker update\n')+record(1, ' * Local ID: ATM_PAPER_02'))
        result = self.inspect()
        self.assertNotIn('account', result['incidents'][0])

    def testOrdinaryOtherSourceAvoidsGenericParsingAndRepeatedSourceHashing(self):
        content = record(1, 'Paper Test Analysis Result Processing Was Slow.', module='pending.module')
        content += record(1, 'Normal worker update\n', module='worker.module')*40
        content += record(1, ' * Local ID: ATM_PAPER_02', module='pending.module')
        self.fs.put('2026-11-29.log', content)
        with mock.patch.object(decisions, '_parse', wraps=decisions._parse) as parsed, \
                mock.patch.object(decisions.hashlib, 'sha256', wraps=decisions.hashlib.sha256) as hashed:
            result = self.inspect()
        self.assertEqual(parsed.call_count, 2)
        self.assertEqual(hashed.call_count, 2)
        self.assertEqual(result['incidents'][0]['account'], 'ATM_PAPER_02')

    def testMalformedOrdinaryRecordWithPendingEvidenceRemainsInvalid(self):
        self.fs.put('2026-11-29.log', record(1, 'Paper Test Analysis Result Processing Was Slow.')+
                    b'{"process":"TRADEMANAGER","message":"ordinary",broken}\n')
        result = self.inspect()
        self.assertEqual(result['coverage']['invalid_records'], 1)
        self.assertFalse(result['coverage']['complete'])

    def testStableOldRotationDoesNotConsumeWindowScanBudget(self):
        old = record(-900, 'Old market evidence '+'x'*2000, process='DATAMANAGER')*200
        self.fs.put('2026-11-29.1.log', old)
        self.fs.files['repo/logs/live/core/2026-11-29.1.log']['mtime_ns'] = (START-600)*10**9
        self.fs.put('2026-11-29.log', timing(1))
        descriptors = {}
        class RegularStream(io.BytesIO):
            def fileno(self):
                return self.descriptor
        def opened(path, mode):
            item = self.fs.files[str(path)]
            stream = RegularStream(item['data'])
            stream.descriptor = item['inode']+10000
            descriptors[stream.descriptor] = path.stat()
            return stream
        with mock.patch.object(decisions, 'open', side_effect=opened), \
                mock.patch.object(decisions.os, 'fstat', side_effect=lambda descriptor: descriptors[descriptor]), \
                mock.patch.object(decisions, '_MAX_BYTES', 160*1024):
            result = self.inspect()
        self.assertFalse(result['coverage']['scan_limited'])
        self.assertTrue(result['coverage']['complete'])
        self.assertEqual(result['accounts']['ATM_PAPER_01']['measured_decisions'], 1)
        skipped = result['coverage']['skipped_old_files']
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]['file'], '2026-11-29.1.log')
        self.assertLess(skipped[0]['sampled_bytes'], len(old))
        self.assertLess(skipped[0]['sampled_max_time'], START-decisions._OLD_OVERLAP)

    def testOldMetadataCannotHideCurrentOrPreviouslyTruncatedEvidence(self):
        self.fs.put('2026-11-29.1.log', timing(1))
        path = MemoryPath(self.fs, 'repo/logs/live/core/2026-11-29.1.log')
        self.fs.files[str(path)]['mtime_ns'] = (START-600)*10**9
        class RegularStream(io.BytesIO):
            def fileno(self):
                return 10000
        with mock.patch.object(decisions, 'open', side_effect=lambda value, mode: RegularStream(self.fs.files[str(value)]['data'])), \
                mock.patch.object(decisions.os, 'fstat', side_effect=lambda descriptor: path.stat()):
            result = self.inspect()
            self.assertEqual(result['coverage']['skipped_old_files'], [])
            self.assertEqual(result['accounts']['ATM_PAPER_01']['measured_decisions'], 1)
            identity = ('repo/logs/live/core', 1, self.fs.files[str(path)]['inode'])
            decisions._CACHE[identity]['limited'] = True
            decisions._CACHE[identity]['events'] = []
            # A previous truncated read must be completed rather than reclassified
            # as covered from age metadata and new edge samples alone.
            self.assertIsNone(decisions._oldRotation(path, START+3600, [160*1024]))

    def testStableNewerActiveFileDoesNotHideEarlierHour(self):
        later = record(7200, 'Later market evidence '+'x'*2000, process='DATAMANAGER')*200
        self.fs.put('2026-11-29.log', later)
        self.fs.files['repo/logs/live/core/2026-11-29.log']['mtime_ns'] = (START+7500)*10**9
        self.fs.put('2026-11-29.1.log', timing(1))
        descriptors = {}
        class RegularStream(io.BytesIO):
            def fileno(self):
                return self.descriptor
        def opened(path, mode):
            stream = RegularStream(self.fs.files[str(path)]['data'])
            stream.descriptor = self.fs.files[str(path)]['inode']+10000
            descriptors[stream.descriptor] = path.stat()
            return stream
        with mock.patch.object(decisions, 'open', side_effect=opened), \
                mock.patch.object(decisions.os, 'fstat', side_effect=lambda descriptor: descriptors[descriptor]), \
                mock.patch.object(decisions, '_MAX_BYTES', 160*1024):
            result = self.inspect()
        self.assertTrue(result['coverage']['complete'])
        self.assertEqual(result['accounts']['ATM_PAPER_01']['measured_decisions'], 1)
        self.assertEqual(result['coverage']['skipped_new_files'][0]['file'], '2026-11-29.log')

    def testNewerMetadataDoesNotHideCurrentEdgeEvidence(self):
        self.fs.put('2026-11-29.log', timing(1)+timing(7200))
        path = MemoryPath(self.fs, 'repo/logs/live/core/2026-11-29.log')
        self.fs.files[str(path)]['mtime_ns'] = (START+7500)*10**9
        class RegularStream(io.BytesIO):
            def fileno(self):
                return 10000
        with mock.patch.object(decisions, 'open', side_effect=lambda value, mode: RegularStream(self.fs.files[str(value)]['data'])), \
                mock.patch.object(decisions.os, 'fstat', side_effect=lambda descriptor: path.stat()):
            result = self.inspect()
        self.assertEqual(result['coverage']['skipped_new_files'], [])
        self.assertEqual(result['accounts']['ATM_PAPER_01']['measured_decisions'], 1)

    def testMissingDateAndInvalidWindow(self):
        result = self.inspect()
        self.assertEqual(result['coverage']['missing_date_count'], 1)
        self.assertFalse(result['coverage']['complete'])
        for left, right in ((0, 0), (True, 60), (-1, 60), (0, 0.5)):
            with self.assertRaises(ValueError):
                decisions.inspectDecisions(Path('repo'), left, right)


class PaperFillTests(unittest.TestCase):
    def database(self, virtual=True, mapping='atlt_ATM_PAPER_01'):
        connection = sqlite3.connect(':memory:')
        connection.execute('CREATE TABLE accountDescriptions (localID TEXT,accountType TEXT,buid INTEGER,tradeLogsTableName TEXT)')
        connection.execute('INSERT INTO accountDescriptions VALUES (?,?,?,?)',
                           ('ATM_PAPER_01', 'VIRTUAL' if virtual else 'ACTUAL', None, mapping))
        connection.execute('CREATE TABLE atlt_ATM_PAPER_01 (id INTEGER PRIMARY KEY,tradeLog TEXT)')
        connection.execute('CREATE TABLE PRIVATE_TRADES (secret TEXT)')
        connection.commit()
        return connection

    def inspect(self, connection):
        path = mock.MagicMock()
        path.__truediv__.return_value = path
        path.is_file.return_value = True
        path.resolve.return_value.as_uri.return_value = 'file:///in-memory-fixture'
        with mock.patch.object(decisions, 'Path', return_value=path), mock.patch.object(decisions.sqlite3, 'connect', return_value=connection) as connect:
            result = decisions._fills(Path('repo'), START, START+60)
        self.assertEqual(connect.call_args.args[0], 'file:///in-memory-fixture?mode=ro')
        self.assertTrue(connect.call_args.kwargs['uri'])
        return result

    def testConfirmedFillsWindowAndUnknownChanges(self):
        connection = self.database()
        for index, offset, source in ((1, -1, 'ENTRY'), (2, 1, 'ENTRY'), (3, 2, 'UNKNOWN'), (4, 60, 'ENTRY')):
            encoded = json.dumps(dict(timestamp=START+offset, logicSource=source, side='BUY',
                                      requestComplete=True, quantity=1, price=2, walletBalance='private-balance'))
            connection.execute('INSERT INTO atlt_ATM_PAPER_01 VALUES (?,?)', (index, encoded))
        connection.commit()
        result = self.inspect(connection)
        item = result['accounts']['ATM_PAPER_01']
        self.assertEqual(item['confirmed_executions'], 1)
        self.assertEqual(item['unconfirmed_records'], 1)
        self.assertEqual(item['first_execution_time'], START+1)
        self.assertNotIn('private-balance', json.dumps(result))

    def testRealOrRemappedAccountNeverReadsTrades(self):
        for virtual, mapping in ((False, 'atlt_ATM_PAPER_01'), (True, 'PRIVATE_TRADES')):
            connection = self.database(virtual, mapping)
            statements = []
            connection.set_trace_callback(statements.append)
            result = self.inspect(connection)
            self.assertEqual(result['accounts']['ATM_PAPER_01']['unavailable_reason'], 'virtual_identity_not_proven')
            self.assertFalse(any('SELECT id,substr(tradeLog' in sql for sql in statements))
            self.assertFalse(any('FROM "PRIVATE_TRADES"' in sql for sql in statements))

    def testRecentIdTruncationIsVisible(self):
        connection = self.database()
        encoded = json.dumps(dict(timestamp=START+1, logicSource='ENTRY', side='BUY', requestComplete=False, quantity=1, price=2))
        connection.executemany('INSERT INTO atlt_ATM_PAPER_01 VALUES (?,?)', [(index, encoded) for index in range(3)])
        connection.commit()
        with mock.patch.object(decisions, '_FILL_LIMIT', 2):
            result = self.inspect(connection)
        self.assertTrue(result['accounts']['ATM_PAPER_01']['truncated'])
        self.assertEqual(result['accounts']['ATM_PAPER_01']['confirmed_executions'], 2)
        self.assertFalse(result['complete'])

    def testHistoricalHourBeyondTenThousandRecentIdsAndUnorderedTimes(self):
        connection = self.database()
        def encoded(offset):
            return json.dumps(dict(timestamp=START+offset, logicSource='ENTRY', side='BUY',
                                   requestComplete=True, quantity=1, price=2))
        # Even the earliest id has a future timestamp: stopping at a time
        # boundary would silently miss the older requested-hour record.
        connection.executemany('INSERT INTO atlt_ATM_PAPER_01 VALUES (?,?)',
                               ((index, encoded(1 if index == 7 else 7200)) for index in range(25001)))
        connection.commit()
        statements = []
        connection.set_trace_callback(statements.append)
        result = self.inspect(connection)
        account = result['accounts']['ATM_PAPER_01']
        self.assertEqual(account['confirmed_executions'], 1)
        self.assertEqual(account['examined_records'], 25001)
        self.assertFalse(account['truncated'])
        self.assertEqual(account['id_high_watermark'], 25000)
        selects = [sql for sql in statements if sql.startswith('SELECT id,substr(tradeLog')]
        self.assertGreater(len(selects), 1)
        self.assertTrue(all('ORDER BY id DESC LIMIT 64' in sql for sql in selects))
        self.assertEqual(statements.count('BEGIN'), statements.count('ROLLBACK'))


if __name__ == '__main__':
    unittest.main()
