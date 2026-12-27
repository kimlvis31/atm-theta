"""Offline inspection fixtures live in memory and never start application code."""

from datetime import datetime, timezone
import fnmatch
import gzip
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock
import importlib.util

from common.logs import archive
import paper_statistics
import test_live_multisymbol_review as multisymbol_review

from live.core.inspection import logs


START = int(datetime(2026, 11, 29, 0, 0, tzinfo=timezone.utc).timestamp())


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
