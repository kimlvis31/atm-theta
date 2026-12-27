"""Offline inspection fixtures live in memory and never start application code."""

from datetime import datetime, timezone
import fnmatch
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import importlib.util

from common.logs import archive
import paper_statistics
import test_live_multisymbol_review as multisymbol_review

from live.core.inspection import logs


START = int(datetime(2026, 11, 29, 0, 0, tzinfo=timezone.utc).timestamp())
CONNECTION_TRANSITION = (
    '[BINANCEAPI-2026/11/29 00:00:01] Connection State Transition: '
    'unix_s=1795910401.0 pid=1234 available_before=False available_after=True '
    'network=True network_exception=None binance_skipped=False binance_status=0 '
    'binance_exception=None onServerUnavailable_entering=False '
    'market_cleanup_deferred=False market_cleanup_was_deferred=False')


def record(offset, message, process='BINANCEAPI', level='INFO'):
    return (json.dumps({'timestamp': datetime.fromtimestamp(START+offset, timezone.utc).isoformat(),
                        'message': message, 'process': process, 'level': level,
                        'pid': 1, 'module': 'stdout'})+'\n').encode()


def recovery(offset, event, request='a', rows=None, serial=1, symbol='BTCUSDT', **extra):
    values = dict(event=event, symbol=symbol, serial=serial, requestID=request,
                  attempts=1, rangeCount=1, rangeSample=[[START-60, START-1]],
                  observedFields={'rows': rows} if rows is not None else None)
    values.update(extra)
    return record(offset, '[DATAMANAGER-MARKETDATAWORKER] Metric Recovery: '+
                  ', '.join(name+'='+str(value) for name, value in values.items()), 'DATAMANAGER')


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
                               st_mtime_ns=item['version'])

    def is_file(self):
        return self.path in self.filesystem.files and not isinstance(self.filesystem.files[self.path], OSError)


class MemoryLogs:
    def __init__(self):
        self.files = {}
        self.sequence = 0
        self.opens = 0

    def put(self, name, data):
        self.sequence += 1
        self.files['repo/logs/live/core/'+name] = dict(data=data, inode=self.sequence, version=self.sequence)

    def open(self, path, mode):
        self.opens += 1
        data = self.files[str(path)]['data']
        return io.BytesIO(gzip.decompress(data) if path.name.endswith('.gz') else data)


class InspectionLogTests(unittest.TestCase):
    def setUp(self):
        logs._CACHE.clear()
        self.fs = MemoryLogs()
        self.stack = []
        for patch in (mock.patch.object(logs, 'Path', return_value=MemoryPath(self.fs)),
                      mock.patch.object(logs, 'open', side_effect=self.fs.open, create=True),
                      mock.patch.object(logs.gzip, 'open', side_effect=self.fs.open)):
            self.stack.append(patch)
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(logs._CACHE.clear)

    def inspect(self, end=60, start=0):
        return logs.inspectLogs(Path('repo'), START+start, START+end)

    def testConnectionTransitionWithoutExceptionsIsOnlyWarning(self):
        self.fs.put('2026-11-29.log', record(1, CONNECTION_TRANSITION, level='WARNING'))
        for cached in (False, True):
            with self.subTest(cached=cached):
                result = self.inspect()
                self.assertEqual(result['counts']['market_records'], 1)
                self.assertEqual(result['counts']['warning'], 1)
                self.assertEqual(result['counts'].get('error', 0), 0)
                self.assertEqual(result['incidents'][0]['categories'], ['warning'])
                self.assertTrue(result['coverage']['complete'])
                self.assertEqual(result['coverage']['files'][0]['cached'], cached)

    def testConnectionTransitionPreservesErrorEvidence(self):
        cases = [(CONNECTION_TRANSITION, level) for level in ('ERROR', 'CRITICAL')]
        for field in ('network_exception', 'binance_exception'):
            for value in ('TimeoutError()', 'False', '0', 'NoneType', 'None.failure'):
                cases.append((CONNECTION_TRANSITION.replace(field+'=None', field+'='+value), 'WARNING'))
        for evidence in ('error', 'exception', 'failed', 'Traceback'):
            cases.append((CONNECTION_TRANSITION+' '+evidence, 'WARNING'))
        cases.append(('Market network_exception=None binance_exception=None', 'WARNING'))
        cases.append((CONNECTION_TRANSITION+' other_exception=None', 'WARNING'))
        for message, level in cases:
            with self.subTest(message=message, level=level):
                event = logs._parse(json.loads(record(1, message, level=level)), {})
                self.assertIn('error', event['tags'])

    def testSplitHttpAndRequestedMissingAreSafeAndDistinctFromExtras(self):
        data = record(1, 'An Unexpected Error Ocurred While Attempting To Fetch Metric Data.', level='WARNING')
        for field in ('Symbol: BTCUSDT', 'Endpoint: openInterestHist', 'HTTP Status: 503',
                      'Retry-After: 120', 'Error: APIError(code=-1000) secret=do-not-return'):
            data += record(1, ' * '+field, level='WARNING')
        for stamp in (START, START+60):
            data += record(2, 'An Expected Metric Was Partially Or Not Fetched.', level='WARNING')
            data += record(2, ' * Symbol: BTCUSDT', level='WARNING')
            data += record(2, ' * Timestamp: '+str(stamp), level='WARNING')
        data += record(3, 'Historical Metric Extras With Missing Fields Outside Requested Ranges Were Disposed. '
                       'Symbol: BTCUSDT, Count: 3, Missing Fields: openInterest', level='WARNING')
        data += record(4, 'Account Data Read Failed: password=private-account', level='ERROR')
        self.fs.put('2026-11-29.log', data)
        result = self.inspect()
        self.assertTrue(result['coverage']['complete'])
        self.assertEqual(result['counts']['http_503_retry_after'], 1)
        self.assertEqual(result['metric_missing']['requested_missing_buckets'], 1)
        self.assertEqual(result['counts']['metric_out_of_range_rows'], 3)
        self.assertEqual(result['incidents'][0]['symbol'], 'BTCUSDT')
        self.assertEqual(result['incidents'][0]['endpoint'], 'openInterestHist')
        self.assertEqual(result['incidents'][0]['code'], -1000)
        serialized = json.dumps(result)
        for text in ('do-not-return', 'private-account', 'password', 'APIError', 'Available Fields'):
            self.assertNotIn(text, serialized)
        self.assertNotIn('do-not-return', repr(logs._CACHE))

    def testReadThroughCorrelatesRequestsAndMarksCommitEstimate(self):
        self.fs.put('2026-11-29.log',
                    recovery(1, 'dispatch', mode='recent', modeAttempts=1)+
                    recovery(4, 'ipc_received', rows=1)+
                    recovery(5, 'request_complete', serial=90)+
                    recovery(6, 'db_committed', request=None, rows=1, serial=100))
        result = self.inspect(end=5)
        self.assertEqual(result['counts']['market_records'], 2)
        self.assertEqual(result['timings']['metric_dispatch_to_complete']['mean_s'], 4)
        self.assertEqual(result['timings']['metric_ipc_to_commit']['mean_s'], 2)
        self.assertTrue(result['timings']['metric_ipc_to_commit']['estimated'])
        self.assertEqual(result['timings']['metric_recovery_close_to_commit']['mean_s'], 6)
        self.assertEqual(result['timings']['candle_close_to_commit']['count'], 0)

    def testLatestIpcAndFiveSecondLimitPreventStaleMatches(self):
        self.fs.put('2026-11-29.log',
                    recovery(1, 'dispatch')+recovery(2, 'ipc_received', rows=1)+
                    recovery(3, 'ipc_received', request='b', rows=2)+
                    recovery(4, 'db_committed', request=None, rows=1)+
                    recovery(5, 'ipc_received', rows=1)+
                    recovery(11, 'db_committed', request=None, rows=1))
        result = self.inspect()
        self.assertEqual(result['timings']['metric_ipc_to_commit']['count'], 0)
        self.assertEqual(result['recovery']['unmatched']['db_committed'], 2)

    def testKstDateRotationsGzipAndCache(self):
        # 15:00 UTC belongs to the following filename date in Korea.
        self.fs.put('2026-11-30.1.log.gz', gzip.compress(record(15*3600, 'WebSocket Connection Expired For Renewal.')))
        self.fs.put('2026-11-30.log', record(15*3600+1, 'An Unexpected TWM Error: EOFError connection lost', level='ERROR'))
        result = self.inspect(start=15*3600, end=15*3600+60)
        self.assertTrue(result['coverage']['complete'])
        self.assertEqual(result['counts']['websocket_renewal'], 1)
        self.assertEqual(result['counts']['eof'], 1)
        opens = self.fs.opens
        self.inspect(start=15*3600, end=15*3600+60)
        self.assertEqual(self.fs.opens, opens)

    def testIncrementalAppendAndRotationDoNotDuplicate(self):
        self.fs.put('2026-11-29.log', record(1, 'WebSocket Connection Generated.'))
        self.inspect()
        path = 'repo/logs/live/core/2026-11-29.log'
        self.fs.files[path]['data'] += record(2, 'WebSocket Connection Generated.')
        self.fs.files[path]['version'] += 1
        with mock.patch.object(logs, '_parse', wraps=logs._parse) as parser:
            result = self.inspect()
            self.assertEqual(parser.call_count, 1)
        self.assertEqual(result['counts']['websocket_connected'], 2)
        self.fs.files['repo/logs/live/core/2026-11-29.1.log'] = self.fs.files.pop(path)
        self.fs.put('2026-11-29.log', record(3, 'WebSocket Connection Generated.'))
        self.assertEqual(self.inspect()['counts']['websocket_connected'], 3)

    def testOnlyRequestedWindowIsParsedAndCountsAreHourly(self):
        self.fs.put('2026-11-29.log', record(-1, 'Market old failure')+
                    record(1, 'Market fetch failed')+record(3601, 'Market fetch failed')+
                    record(8000, 'Market future failure'))
        with mock.patch.object(logs, '_parse', wraps=logs._parse) as parser:
            result = self.inspect(end=3602)
            self.assertEqual(parser.call_count, 2)
        self.assertEqual(len(result['hourly_counts']), 2)
        self.assertEqual([item['counts']['error'] for item in result['hourly_counts']], [1, 1])

    def testMissingInvalidUnreadableAndPartialEvidence(self):
        self.assertFalse(self.inspect()['coverage']['complete'])
        self.fs.put('2026-11-29.log', b'not json\n'+record(1, 'Market fetch failed')+b'{"timestamp":')
        self.fs.files['repo/logs/live/core/2026-11-29.1.log'] = PermissionError('private filesystem details')
        result = self.inspect()
        self.assertFalse(result['coverage']['complete'])
        self.assertEqual(result['coverage']['invalid_records'], 1)
        self.assertEqual(result['coverage']['partial_lines'], 1)
        self.assertEqual(result['coverage']['errors'][0]['error_type'], 'PermissionError')
        self.assertNotIn('private filesystem details', json.dumps(result))

    def testRecoveryWaitBlockAndResourcesHaveAllowlistedFields(self):
        data = recovery(1, 'waiting_buffer')
        data += record(2, "Recent Metric Recovery Queue Summary (30s) pending=3 block_reasons=['retry_after', 'fetch_block', 'secret'] dispatch_rows=14")
        data += record(3, "[DATAMANAGER-MARKETDATAWORKER] Market Worker Memory: rssBytes=120, queuedRows=20, bufferedRows=4, pause=True, taskQueues={'stream': 7, 'private': 99}", 'DATAMANAGER')
        self.fs.put('2026-11-29.log', data)
        result = self.inspect()
        self.assertEqual(result['recovery']['wait_reasons']['buffer'], 1)
        self.assertEqual(result['recovery']['block_reasons'], {'fetch_block': 1, 'retry_after': 1})
        self.assertEqual(result['resources']['rssBytes']['max'], 120)
        self.assertEqual(result['resources']['taskQueues'], {'stream': 7})

    def testHttpDetailsSurviveFrequentMissingWarningsAndRecovery(self):
        data = b''.join(recovery(1, 'dispatch', request=str(index)) for index in range(220))
        data += b''.join(record(2, 'An Expected Metric Was Partially Or Not Fetched.', level='WARNING')
                         for _ in range(220))
        for index, symbol in enumerate(('BANDUSDT', 'SUSHIUSDT', 'ZECUSDT')):
            data += record(3+index, 'An Unexpected Error Ocurred While Attempting To Fetch Metric Data.', level='WARNING')
            for field in ('Symbol: '+symbol, 'HTTP Status: 503', 'Retry-After: 120',
                          'Start Time Ms: 1000', 'End Time Ms: 2000', 'Error Code: 4'):
                data += record(3+index, ' * '+field, level='WARNING')
        self.fs.put('2026-11-29.log', data)
        result = self.inspect()
        failures = [item for item in result['incidents'] if item.get('http_status') == 503]
        self.assertEqual({item['symbol'] for item in failures}, {'BANDUSDT', 'SUSHIUSDT', 'ZECUSDT'})
        self.assertTrue(all(item['code'] == 4 and item['request_start_ms'] == 1000 and
                            item['request_end_ms'] == 2000 for item in failures))
        self.assertEqual(len(result['incidents']), 200)
        self.assertEqual(result['counts']['http_503'], 3)

    def testInvalidIntervalsAreRejected(self):
        for start, end in ((START, START), (True, START), (-1, START), (START, 1.0)):
            with self.assertRaises(ValueError):
                logs.inspectLogs(Path('repo'), start, end)


@unittest.skipUnless(importlib.util.find_spec('zstandard'), 'zstandard unavailable')
class PhysicalArchiveInspectionTests(unittest.TestCase):
    """Real Path/archive reader code; only filesystem and catalog I/O are virtual."""
    def setUp(self):
        logs._CACHE.clear()
        self.fs = MemoryLogs()
        self.bytesOpened = 0

        def key(path):
            return str(path).replace('\\', '/')

        def stat(path, *args, **kwargs):
            item = self.fs.files[key(path)]
            return SimpleNamespace(st_size=len(item['data']), st_dev=1,
                                   st_ino=item['inode'], st_mtime_ns=item['version'])

        def openPath(path, *args, **kwargs):
            data = self.fs.files[key(path)]['data']
            self.fs.opens += 1
            self.bytesOpened += len(data)
            return io.BytesIO(data)

        def glob(path, pattern):
            prefix = key(path)+'/'
            return [Path(name) for name in list(self.fs.files)
                    if name.startswith(prefix) and '/' not in name[len(prefix):]
                    and fnmatch.fnmatch(name[len(prefix):], pattern)]

        def row(query, params):
            item = self.fs.files[key(params[0])]
            return SimpleNamespace(fetchone=lambda: (
                item.get('source_size', len(item['data'])), 1,
                item.get('source_inode', item['inode']), 1, item['inode'],
                len(item['data']), item['version']))

        connection = mock.MagicMock()
        connection.__enter__.return_value.execute.side_effect = row
        for patch in (mock.patch.object(Path, 'stat', stat),
                      mock.patch.object(Path, 'open', openPath),
                      mock.patch.object(Path, 'glob', glob),
                      mock.patch.object(Path, 'resolve', lambda path, *args, **kwargs: path),
                      mock.patch.object(Path, 'as_uri', return_value='file:///memory-archive.sqlite3'),
                      mock.patch.object(Path, 'is_file', lambda path: path.name == '.archive.sqlite3'
                                        or key(path) in self.fs.files),
                      mock.patch.object(archive.sqlite3, 'connect', return_value=connection)):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(logs._CACHE.clear)

    def putArchive(self, name, data, source_inode):
        self.fs.put(name, archive.compress_bytes(data))
        item = self.fs.files['repo/logs/live/core/'+name]
        item.update(source_inode=source_inode, source_size=len(data))

    def inspect(self):
        return logs.inspectLogs(Path('repo'), START, START+60)

    def testArchivedSourceInodeReuseDoesNotMergeActiveFilesOrCursors(self):
        archived = record(1, 'WebSocket Connection Generated.')
        self.putArchive('2026-11-29.16.log.zst', archived, 101)
        self.putArchive('2026-11-29.18.log.zst', archived, 102)
        self.fs.put('2026-11-29.log', record(2, 'WebSocket Connection Generated.'))
        self.fs.put('2026-11-29.abnormal.log',
                    record(3, 'Market fetch failed with synthetic diagnostic padding', level='ERROR')+
                    record(4, 'WebSocket Connection Generated.'))
        self.fs.files['repo/logs/live/core/2026-11-29.log']['inode'] = 101
        self.fs.files['repo/logs/live/core/2026-11-29.abnormal.log']['inode'] = 102
        # Assert the actual archive catalog path exposes historical source IDs.
        for number, inode in ((16, 101), (18, 102)):
            self.assertEqual(archive.source_stat(Path('repo/logs/live/core/'+
                             f'2026-11-29.{number}.log.zst')).st_ino, inode)
        for cached in (False, True):
            result = self.inspect()
            self.assertEqual(len(result['coverage']['files']), 4)
            self.assertEqual(result['counts']['market_records'], 5)
            self.assertEqual(result['counts']['websocket_connected'], 4)
            self.assertEqual(result['coverage']['invalid_records'], 0)
            self.assertTrue(result['coverage']['complete'])
            self.assertTrue(all(item['cached'] == cached for item in result['coverage']['files']))

    def testCompressionBetweenDiscoveryPassesDoesNotDoubleCount(self):
        data = record(1, 'WebSocket Connection Generated.')
        self.fs.put('2026-11-29.1.log', data)
        original = logs._read
        rotated = False

        def read(path, start, stop):
            nonlocal rotated
            result = original(path, start, stop)
            if not rotated:
                rotated = True
                source = self.fs.files.pop('repo/logs/live/core/2026-11-29.1.log')
                self.putArchive('2026-11-29.1.log.zst', data, source['inode'])
            return result

        with mock.patch.object(logs, '_read', side_effect=read):
            result = self.inspect()
        self.assertEqual(result['counts']['market_records'], 1)
        self.assertEqual([item['file'] for item in result['coverage']['files']],
                         ['2026-11-29.1.log.zst'])

    def testPublishedPlainAndCompressedCopiesCountOnce(self):
        data = record(1, 'WebSocket Connection Generated.')
        self.fs.put('2026-11-29.1.log', data)
        self.putArchive('2026-11-29.1.log.zst', data, 1)
        result = self.inspect()
        self.assertEqual(result['counts']['market_records'], 1)
        self.assertEqual([item['file'] for item in result['coverage']['files']],
                         ['2026-11-29.1.log'])

    def testRotationBetweenPassesKeepsNumberedAndNewActiveFiles(self):
        for compressed, newActive in ((False, True), (True, True), (True, False)):
            with self.subTest(compressed=compressed, new_active=newActive):
                self.fs.files.clear()
                logs._CACHE.clear()
                data = record(1, 'WebSocket Connection Generated.')
                self.fs.put('2026-11-29.log', data)
                original = logs._read
                rotated = False

                def read(path, start, stop):
                    nonlocal rotated
                    result = original(path, start, stop)
                    if not rotated:
                        rotated = True
                        source = self.fs.files.pop('repo/logs/live/core/2026-11-29.log')
                        if compressed:
                            self.putArchive('2026-11-29.1.log.zst', data, source['inode'])
                        else:
                            self.fs.files['repo/logs/live/core/2026-11-29.1.log'] = source
                        if newActive:
                            self.fs.put('2026-11-29.log', record(2, 'WebSocket Connection Generated.'))
                    return result

                with mock.patch.object(logs, '_read', side_effect=read):
                    result = self.inspect()
                self.assertEqual(result['counts']['market_records'], 2 if newActive else 1)
                self.assertEqual(len(result['coverage']['files']), 2 if newActive else 1)
                self.assertEqual(result['coverage']['invalid_records'], 0)


@unittest.skipUnless(os.environ.get('ATM_INSPECTION_LOGS_BENCHMARK') == '1',
                     'set ATM_INSPECTION_LOGS_BENCHMARK=1 for the offline benchmark')
class InspectionLogBenchmark(PhysicalArchiveInspectionTests):
    # Do not inherit regression methods: the opt-in class measures fixed normal
    # inputs on either implementation, including the pre-fix implementation.
    testArchivedSourceInodeReuseDoesNotMergeActiveFilesOrCursors = None
    testCompressionBetweenDiscoveryPassesDoesNotDoubleCount = None
    testPublishedPlainAndCompressedCopiesCountOnce = None
    testRotationBetweenPassesKeepsNumberedAndNewActiveFiles = None

    def testFixedInputOfflineBenchmark(self):
        rows = [record(index % 50, 'WebSocket Connection Generated.' if index % 4 == 0 else
                       'Market fetch failed' if index % 4 == 1 else
                       'unrelated synthetic message', process='BINANCEAPI' if index % 4 < 2 else 'ANALYZER')
                for index in range(1024)]
        data = b''.join(rows)
        self.fs.put('2026-11-29.log', data)
        self.putArchive('2026-11-29.1.log.zst', data, 10001)
        path = Path('repo/logs/live/core/2026-11-29.log')

        def stable(result):
            if isinstance(result, tuple):
                state = result[0]
                return dict(events=len(state['events']), invalid=state['invalid'],
                            offset=state['offset'], partial=state['partial'])
            if isinstance(result, dict) and 'coverage' in result:
                result = json.loads(json.dumps(result))
                for item in result['coverage']['files']:
                    item.pop('cached', None)
            return result

        def parseRows():
            pending = {}
            return sum(logs._parse(json.loads(line), pending) is not None for line in rows)

        def measure(name, prepare, action):
            elapsed, outputs, opens, byteCounts = [], [], [], []
            for _ in range(7):
                prepare()
                beforeOpens, beforeBytes = self.fs.opens, self.bytesOpened
                started = time.perf_counter()
                output = action()
                elapsed.append((time.perf_counter()-started)*1000)
                opens.append(self.fs.opens-beforeOpens)
                byteCounts.append(self.bytesOpened-beforeBytes)
                outputs.append(hashlib.sha256(json.dumps(stable(output), sort_keys=True).encode()).hexdigest())
            self.assertEqual(len(set(outputs)), 1)
            print('INSPECTION_BENCH '+json.dumps(dict(
                path=name, samples=7, median_ms=statistics.median(elapsed),
                fixture_sha256=hashlib.sha256(data).hexdigest(), rows_per_file=len(rows),
                plain_bytes_per_file=len(data), output_sha256=outputs[0],
                open_calls=opens, encoded_bytes_opened=byteCounts), sort_keys=True))

        def warmRead():
            logs._CACHE.clear()
            logs._read(path, START, START+3660)

        def warmInspect():
            logs._CACHE.clear()
            self.inspect()

        measure('parse_normal', logs._CACHE.clear, parseRows)
        measure('read_cold_plain', logs._CACHE.clear, lambda: logs._read(path, START, START+3660))
        measure('read_cached_plain', warmRead, lambda: logs._read(path, START, START+3660))
        measure('inspect_cold_plain_and_zstd', logs._CACHE.clear, self.inspect)
        measure('inspect_cached_plain_and_zstd', warmInspect, self.inspect)


class LegacyArchiveReaderTests(unittest.TestCase):
    def encoded(self, data, codec):
        if codec == 'gz':
            return gzip.compress(data)
        if codec == 'zst':
            if importlib.util.find_spec('zstandard') is None:
                self.skipTest('zstandard unavailable')
            return archive.compress_bytes(data)
        return data

    def budget(self, maximum=4096):
        return dict(maxBytes=maximum, bytesRead=0, recordsRead=0, recordsScanned=0,
                    recordsDroppedFromHead=0, invalidLines=0, incompleteTailLines=0,
                    boundedStop=False, tailFiles=0, files=[])

    def testLegacyReviewReadsPlainGzipZstdThroughCommonArchiveWithoutFiles(self):
        data = b'{"observed_at":1}\n{"observed_at":2}\n{"partial":'
        for codec in ('plain', 'gz', 'zst'):
            encoded = self.encoded(data, codec)
            path = Path('memory.jsonl'+('' if codec == 'plain' else '.'+codec))
            report = {}
            with mock.patch.object(Path, 'open', autospec=True, side_effect=lambda *args: io.BytesIO(encoded)):
                rows = list(multisymbol_review.backwards(path, report))
            self.assertEqual([row['observed_at'] for row in rows], [2, 1])
            self.assertTrue(report['incomplete_final_line_deferred'])
            self.assertFalse(report['size_limit_reached'])

    def testCompressedReviewNeverClaimsRecentTailBeyondDecompressionBound(self):
        data = b'{"observed_at":1}\n'*100
        for codec in ('gz', 'zst'):
            encoded = self.encoded(data, codec)
            report = {}
            path = Path('memory.jsonl.'+codec)
            with mock.patch.object(Path, 'open', autospec=True, side_effect=lambda *args: io.BytesIO(encoded)), \
                 mock.patch.object(multisymbol_review, 'LIMIT', 64):
                list(multisymbol_review.backwards(path, report))
            self.assertLessEqual(report['bytes_read'], 64)
            self.assertTrue(report['recent_tail_unavailable'])

    def testStatisticsCompressedReadsUseDecompressedBudgetAndPreserveOldEvents(self):
        data = b'{"event":"paper_monitor_sample","epoch":1}\n{"event":"paper_monitor_sample","epoch":2}\n'
        for codec in ('gz', 'zst'):
            encoded = self.encoded(data, codec)
            path = Path('paper_monitor_001.jsonl.'+codec)
            budget = self.budget()
            with mock.patch.object(Path, 'open', autospec=True, side_effect=lambda *args: io.BytesIO(encoded)), \
                 mock.patch.object(Path, 'is_symlink', return_value=False), \
                 mock.patch.object(Path, 'stat', return_value=SimpleNamespace(st_size=len(encoded))):
                rows = list(paper_statistics._read([path], budget))
            self.assertEqual([row[2]['epoch'] for row in rows], [1, 2])
            self.assertEqual(budget['bytesRead'], len(data))
            self.assertFalse(budget['files'][0]['recentTailUnavailable'])
            small = self.budget(50)
            with mock.patch.object(Path, 'open', autospec=True, side_effect=lambda *args: io.BytesIO(encoded)), \
                 mock.patch.object(Path, 'is_symlink', return_value=False), \
                 mock.patch.object(Path, 'stat', return_value=SimpleNamespace(st_size=len(encoded))):
                list(paper_statistics._read([path], small))
            self.assertLessEqual(small['bytesRead'], 50)
            self.assertTrue(small['boundedStop'])

    def testTierDiscoveryAndStatisticsPreferSinglePlainCopyPerLogicalFile(self):
        fs = MemoryLogs()
        for name in ('2026-11-29.log', '2026-11-29.log.zst', '2026-11-29.abnormal.log.gz',
                     '2026-11-29.trace.log.zst', 'paper_monitor_001.jsonl',
                     'paper_monitor_001.jsonl.gz', 'db_timing_001.jsonl.zst', 'paper_monitor_002.jsonl'):
            fs.put(name, b'')
        directory = MemoryPath(fs, 'repo/logs/live/core')
        selected = multisymbol_review.shutdown_paths(directory/'2026-11-29.log')
        self.assertEqual({path.name for path in selected},
                         {'2026-11-29.log', '2026-11-29.abnormal.log.gz', '2026-11-29.trace.log.zst'})
        selected = paper_statistics._files(directory, 1)
        self.assertEqual({path.name for path in selected}, {'paper_monitor_001.jsonl', 'db_timing_001.jsonl.zst'})
