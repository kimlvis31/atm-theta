"""Core logging tests use only memory queues/files, never application startup."""
import datetime
import ast
import io
import json
import multiprocessing
import queue
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from common.logs import logger
from common.logs.writer import CoreLogRuntime, LogWriter
from common.logs.viewer import LogTail


def spawnedLogWorker(logQueue, dropped):
    logger.configureProducer(logQueue, 'TESTWORKER', dropped)
    try:
        logType = 'Warning'
        print('\n\x1b[93mWorker checkpoint - 기존 경고\x1b[0m\n')
        print('password=left&right')
    finally:
        logger.closeProducer()


class Counter:
    def __init__(self):
        self.value = 0
        self.lock = threading.RLock()

    def get_lock(self):
        return self.lock


class MemoryFile:
    def __init__(self, filesystem, name):
        self.filesystem = filesystem
        self.name = name
        self.closed = False

    def write(self, text):
        if self.closed:
            raise ValueError('closed file')
        self.filesystem[self.name] = self.filesystem.get(self.name, '') + text

    def flush(self):
        pass

    def close(self):
        self.closed = True


class MemoryPath:
    def __init__(self, files, name = ''):
        self.files = files
        self.name = name

    def __truediv__(self, name):
        return MemoryPath(self.files, name)

    def mkdir(self, **kwargs):
        pass

    def glob(self, pattern):
        return [MemoryPath(self.files, name) for name in list(self.files) if name.endswith('.log')]

    def open(self, mode, **kwargs):
        self.files.setdefault(self.name, '')
        return MemoryFile(self.files, self.name)

    def stat(self):
        return types.SimpleNamespace(st_size = len(self.files[self.name].encode('utf-8')))

    def exists(self):
        return self.name in self.files

    def rename(self, destination):
        self.files[destination.name] = self.files.pop(self.name)

    def unlink(self):
        del self.files[self.name]


class CoreLogTests(unittest.TestCase):
    def testTraceRequiresExplicitMinimumLevelAndKeepsStructuredContext(self):
        records = queue.Queue()
        producer = logger.LogProducer(records, 'MAIN')
        producer.emit('TRACE', 'module', 'hidden')
        self.assertTrue(records.empty())
        with mock.patch.object(logger, '_producer', logger.LogProducer(records, 'MAIN', level = 'TRACE')):
            logger.getLogger('module').trace('trace detail', operation = 'checkpoint')
        record = records.get_nowait()
        self.assertEqual(record['level'], 'TRACE')
        self.assertEqual(record['context']['operation'], 'checkpoint')

    def testWriterSeparatesRetentionTiersWithoutChangingRecords(self):
        files = {}
        writer = LogWriter(queue.Queue(), 'unused')
        writer.directory = MemoryPath(files)
        for level in ('TRACE', 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'):
            writer.write({'level': level, 'message': level, 'styled': level + '\n'})
        today = datetime.date.today().isoformat()
        self.assertEqual(set(files), {f'{today}.trace.log', f'{today}.log', f'{today}.abnormal.log'})
        self.assertEqual([json.loads(line)['level'] for line in files[f'{today}.trace.log'].splitlines()], ['TRACE'])
        self.assertEqual([json.loads(line)['level'] for line in files[f'{today}.log'].splitlines()], ['DEBUG', 'INFO'])
        self.assertEqual([json.loads(line)['level'] for line in files[f'{today}.abnormal.log'].splitlines()],
                         ['WARNING', 'ERROR', 'CRITICAL'])

    def testMultilineStylesRestoreAtFilterAndInterleavedThreadBoundaries(self):
        records = queue.Queue()
        stream = logger.LogStream(logger.LogProducer(records, 'DATAMANAGER'), 'INFO', 'stdout')
        with mock.patch.object(logger.threading, 'get_ident', side_effect = [1, 2, 1]):
            stream.write('\x1b[1;31merror header\n')
            stream.write('unrelated checkpoint\n')
            stream.write('error detail\x1b[0m\n')
        captured = list(records.queue)
        self.assertEqual(''.join(item['styled'] for item in captured),
                         '\x1b[1;31merror header\nunrelated checkpoint\nerror detail\x1b[0m\n')
        tail = LogTail('unused')
        tail._consume(b''.join((json.dumps(item) + '\n').encode() for item in captured))
        state = {'process': 'ALL', 'level': 'DEBUG', 'search': '', 'lines': 100}
        self.assertEqual(''.join(tail.visible(state)),
                         '\x1b[1;31merror header\n\x1b[0munrelated checkpoint\n\x1b[1m\x1b[31merror detail\x1b[0m\n')
        state.update(search = 'detail')
        self.assertEqual(tail.visible(state), ['\x1b[1m\x1b[31merror detail\x1b[0m\n'])

    def testUnfilteredMultilineStyledBytesAndStandaloneResetArePreserved(self):
        records = queue.Queue()
        stream = logger.LogStream(logger.LogProducer(records, 'MAIN'), 'INFO', 'stdout')
        original = '\x1b[1;2;38;2;31;93;0mfirst\n\nlast\x1b[0m\n'
        stream.write(original)
        stream.write('\x1b[0m')
        stream.flush()
        captured = list(records.queue)
        tail = LogTail('unused')
        tail._consume(b''.join((json.dumps(item) + '\n').encode() for item in captured))
        self.assertEqual(''.join(item['styled'] for item in captured), original + '\x1b[0m')
        self.assertEqual(''.join(tail.visible({'lines': 100})), original + '\x1b[0m')
        self.assertTrue(all(item['level'] == 'INFO' for item in captured))

    def testLegacyColorsClassifyErrorsAndWarningsButExplicitUpdateWins(self):
        records = queue.Queue()
        stream = logger.LogStream(logger.LogProducer(records, 'MAIN'), 'INFO', 'stdout')
        def legacy(message, logType = None):
            print(message, file = stream)
        legacy('\x1b[91merror\x1b[0m')
        legacy('\x1b[33mwarning\x1b[0m')
        legacy('\x1b[31mrate limit update\x1b[0m', 'Update')
        legacy('\x1b[31mexplicit warning\x1b[0m', 'Warning')
        self.assertEqual([item['level'] for item in records.queue], ['ERROR', 'WARNING', 'INFO', 'WARNING'])

    def testResearchMarketErrorLoggerRetainsTextAndErrorLevel(self):
        path = Path(__file__).resolve().parents[2] / 'src/research/core/market_data/market.py'
        source = ast.parse(path.read_text(encoding = 'utf-8'))
        worker = next(item for item in source.body if isinstance(item, ast.ClassDef) and item.name == 'Worker')
        method = next(item for item in worker.body if isinstance(item, ast.FunctionDef) and item.name == '__logger')
        namespace = {'__name__': 'research.core.market_data.market'}
        exec(compile(ast.Module(body = [method], type_ignores = []), str(path), 'exec'), namespace)
        records = queue.Queue()
        stream = logger.LogStream(logger.LogProducer(records, 'DATAMANAGER'), 'INFO', 'stdout')
        with mock.patch('sys.stdout', stream):
            namespace['__logger'](types.SimpleNamespace(__dmConfig = {}), 'Query failed', 'traceback details')
        actual = list(records.queue)
        self.assertEqual([item['level'] for item in actual], ['ERROR', 'ERROR'])
        self.assertEqual(''.join(item['styled'] for item in actual),
                         '[DATAMANAGER-MARKETDATAWORKER] Query failed\ntraceback details\n')

    def testProducerFlushTimeoutIsReportedThroughOriginalErrorStream(self):
        producer = logger.LogProducer(mock.Mock(), 'SIMULATOR0')
        finished = mock.Mock()
        finished.wait.return_value = False
        output = io.StringIO()
        with mock.patch.object(logger, '_producer', producer), \
                mock.patch.object(logger, 'flushProducer'), \
                mock.patch.object(logger.threading, 'Event', return_value = finished), \
                mock.patch.object(logger.threading, 'Thread'), \
                mock.patch('sys.__stderr__', output):
            self.assertFalse(logger.closeProducer())
        producer.queue.cancel_join_thread.assert_called_once()
        self.assertIn('SIMULATOR0', output.getvalue())
        self.assertIn('final records may be missing', output.getvalue())

    def testRuntimeShutdownReportsIncompleteDrainAndReturnsWriterStopped(self):
        runtime = object.__new__(CoreLogRuntime)
        runtime.closed, runtime.shutdownComplete = False, False
        runtime.stdout, runtime.stderr = sys.stdout, sys.stderr
        runtime.queue = mock.Mock()
        runtime.queue.put.side_effect = queue.Full()
        runtime.writer = types.SimpleNamespace(thread = mock.Mock(), stop = mock.Mock(), drained = False)
        runtime.writer.thread.is_alive.return_value = False
        runtime.processDiagnostics = mock.Mock()
        runtime.consoleMessage = mock.Mock()
        with mock.patch('common.logs.writer.flushProducer'):
            self.assertTrue(runtime.shutdown())
            self.assertTrue(runtime.shutdown())
        messages = [call.args[0] for call in runtime.consoleMessage.call_args_list]
        self.assertTrue(any('Unable to queue' in message for message in messages))
        self.assertTrue(any('final drain' in message for message in messages))
        runtime.queue.close.assert_called_once()

    def testOriginalStyleCheckpointsAndInlinePrintArePreserved(self):
        records = queue.Queue()
        stream = logger.LogStream(logger.LogProducer(records, 'MAIN'), 'INFO', 'stdout')
        original = '\n\x1b[32m[1/4] Verifying System Requirements...\x1b[0m\n\n'
        print(original, end = '', file = stream)
        print(' *', '\x1b[92m<PASS>\x1b[0m', '기존 체크포인트', file = stream)
        print('partial', end = '', file = stream)
        stream.flush()
        actual = list(records.queue)
        self.assertEqual(''.join(record['styled'] for record in actual),
                         original + ' * \x1b[92m<PASS>\x1b[0m 기존 체크포인트\npartial')
        self.assertTrue(all('\x1b' not in record['message'] for record in actual))
        self.assertEqual(actual[0]['message'], '\n')
        self.assertTrue(all(record['process'] == 'MAIN' for record in actual))

    def testLegacyLogTypeBecomesMetadataWithoutChangingText(self):
        records = queue.Queue()
        stream = logger.LogStream(logger.LogProducer(records, 'DATAMANAGER'), 'INFO', 'stdout')
        def originalLogger(message, logType):
            print(message, file = stream)
        originalLogger('DataManager - 기존 문구', 'Warning')
        record = records.get_nowait()
        self.assertEqual(record['level'], 'WARNING')
        self.assertEqual(record['styled'], 'DataManager - 기존 문구\n')
        self.assertEqual(record['module'], __name__)

    def testSplitPrintSecretsAndSensitiveURLCredentialsAreMasked(self):
        records = queue.Queue()
        stream = logger.LogStream(logger.LogProducer(records, 'MAIN'), 'INFO', 'stdout')
        print('password=', 'private-value', file = stream)
        record = records.get_nowait()
        for field in ('styled', 'message'):
            self.assertNotIn('private-value', record[field])
        value = logger.sanitize({'authKey': 'ipc-secret', 'controlKey': 'control-secret',
                                 'nested': {'apiKey': 'api-secret'},
                                 'url': 'https://alice:pw@example.org/api?token=secret-token&symbol=BTC',
                                 'public': 'https://example.org/docs'})
        encoded = json.dumps(value)
        for secret in ('ipc-secret', 'control-secret', 'api-secret', 'alice', 'pw', 'secret-token'):
            self.assertNotIn(secret, encoded)
        self.assertEqual(value['public'], 'https://example.org/docs')
        self.assertIn('symbol=BTC', value['url'])

    def testFullQueueDropsWithoutWaitingAndCountsFailure(self):
        records = queue.Queue(maxsize = 1)
        counter = Counter()
        producer = logger.LogProducer(records, 'SIMULATOR0', counter)
        producer.emit('INFO', 'module', 'first')
        producer.emit('ERROR', 'module', 'second')
        self.assertEqual(records.qsize(), 1)
        self.assertEqual(counter.value, 1)

    def testStyledSecretsCannotHideBehindSGROrPlaceholderCharacters(self):
        text = '\ue000123\ue001 pa\x1b[31mssword=private-value\x1b[0m\n'
        styled = logger.sanitizeStyled(text)
        self.assertNotIn('private-value', styled)
        self.assertIn('\ue000123\ue001', styled)
        self.assertIn('\x1b[31m', styled)

    def testRawCredentialAmpersandsAreMaskedWhilePublicURLQueriesRemain(self):
        for key in ('password', 'authKey', 'apiKey', 'controlKey', 'token'):
            value = logger.sanitize(f'{key}=left&right')
            self.assertNotIn('left', value)
            self.assertNotIn('right', value)
        value = logger.sanitize('https://example.org/api?token=left%26right&symbol=BTC')
        self.assertNotIn('left', value)
        self.assertNotIn('right', value)
        self.assertIn('symbol=BTC', value)
        self.assertEqual(logger.sanitize(value), value)

    def testUnchangedStyledLinesSkipReplacementMatching(self):
        with mock.patch.object(logger.difflib, 'SequenceMatcher', side_effect = AssertionError('unnecessary matcher')):
            self.assertEqual(logger.sanitizeStyled('\x1b[32mcheckpoint\x1b[0m\n'),
                             '\x1b[32mcheckpoint\x1b[0m\n')

    def testMinimumLevelAndStructuredContext(self):
        records = queue.Queue()
        producer = logger.LogProducer(records, 'ANALYZER0', level = 'WARNING')
        producer.emit('INFO', 'module', 'hidden')
        producer.emit('ERROR', 'module', 'kept', {'password': 'hidden'})
        record = records.get_nowait()
        self.assertEqual(record['context']['password'], '[REDACTED]')
        self.assertTrue(records.empty())
        self.assertEqual(set(record) - {'context', 'styled'},
                         {'timestamp', 'level', 'process', 'pid', 'module', 'message'})

    def testExceptionDetailsAreVisibleAndMaskedInViewerText(self):
        records = queue.Queue()
        producer = logger.LogProducer(records, 'TESTWORKER')
        with mock.patch.object(logger, '_producer', producer):
            try:
                raise ValueError('password=private-value')
            except ValueError:
                logger.getLogger(__name__).exception('Manager process failed')
        record = records.get_nowait()
        self.assertIn('Traceback (most recent call last)', record['styled'])
        self.assertIn('ValueError', record['styled'])
        self.assertNotIn('private-value', record['styled'])

    def testUTF8JSONLineSizeRotationAndStyleSurviveWriter(self):
        files = {}
        writer = LogWriter(queue.Queue(), 'unused', maxBytes = 1)
        writer.directory = MemoryPath(files)
        record = {'timestamp': 'now', 'level': 'INFO', 'process': 'MAIN', 'pid': 1,
                  'module': 'module', 'message': '한글\n', 'styled': '\x1b[32m한글\x1b[0m\n'}
        writer.write(record)
        writer.write(record)
        today = datetime.datetime.now().date().isoformat()
        self.assertEqual(set(files), {f'{today}.log', f'{today}.1.log'})
        for text in files.values():
            self.assertEqual(len(text.splitlines()), 1)
            self.assertEqual(json.loads(text)['styled'], record['styled'])
            self.assertIn('한글', text)
        writer.file.close()

    def testRetentionOnlyRemovesOwnedOldLogNames(self):
        files = {'2000-01-01.log': '', '2000-01-01.2.log': '', '2000-01-01.other.log': '',
                 'other.log': '', '2026-12-12.log': ''}
        writer = LogWriter(queue.Queue(), 'unused', retentionDays = 30)
        writer.directory = MemoryPath(files)
        writer._prune(datetime.date(2026, 12, 12))
        self.assertEqual(set(files), {'2000-01-01.other.log', 'other.log', '2026-12-12.log'})

    def testWriterFailureIsReportedWithoutConsoleWritesFromWriter(self):
        records = queue.Queue()
        records.put({'message': 'event'})
        writer = LogWriter(records, 'unused')
        writer.file = io.StringIO()
        with mock.patch.object(writer, 'write', side_effect = OSError('disk unavailable')):
            writer.run()
        self.assertIn('disk unavailable', writer.failure)

    def testRuntimeDiagnosticsUseCallerSuppliedConsole(self):
        runtime = object.__new__(CoreLogRuntime)
        runtime.dropped = Counter()
        runtime.dropped.value = 3
        runtime.lastDropped = 0
        runtime.reportedFailure = None
        runtime.reportedWarning = None
        runtime.writer = types.SimpleNamespace(failure = 'disk unavailable', warning = None)
        notifications = []
        runtime.processDiagnostics(notifications.append)
        runtime.processDiagnostics(notifications.append)
        self.assertEqual(len(notifications), 2)
        self.assertIn('3 records dropped', notifications[0])
        self.assertIn('disk unavailable', notifications[1])

    def testWriterDrainsAllRecordsBeforeShutdownSentinel(self):
        records = queue.Queue()
        records.put({'message': 'first'})
        records.put({'message': 'last'})
        records.put(None)
        writer = LogWriter(records, 'unused')
        writer.file = io.StringIO()
        seen = []
        with mock.patch.object(writer, 'write', side_effect = seen.append):
            writer.run()
        self.assertEqual([record['message'] for record in seen], ['first', 'last'])

    def testOriginalWarningAndCheckpointsSurviveCaptureJSONAndViewer(self):
        records = queue.Queue()
        stream = logger.LogStream(logger.LogProducer(records, 'DATAMANAGER'), 'INFO', 'stdout')
        checkpoint = '\x1b[32m[1/4] Verifying System Requirements...\x1b[0m'
        warning = '\x1b[93mDataManager - 기존 경고 체크포인트\x1b[0m'
        print('\n' + checkpoint, file = stream)
        def originalLogger(message, logType):
            print(message, file = stream)
        originalLogger(warning, 'Warning')
        print('', file = stream)
        files = {}
        writer = LogWriter(records, 'unused')
        writer.directory = MemoryPath(files)
        while not records.empty():
            writer.write(records.get_nowait())
        writer.file.close()
        tail = LogTail('unused')
        tail._consume(''.join(files.values()).encode('utf-8'))
        state = {'process': 'ALL', 'level': 'DEBUG', 'search': '', 'lines': 100}
        self.assertEqual(''.join(tail.visible(state)), '\n' + checkpoint + '\n' + warning + '\n\n')
        state.update(level = 'WARNING', search = '기존 경고')
        self.assertEqual(tail.visible(state), [warning + '\n'])

    def testSpawnedProducerFlushesFinalStyledLogsIntoMemoryWriter(self):
        context = multiprocessing.get_context('spawn')
        records = context.Queue(maxsize = 32)
        dropped = context.Value('Q', 0)
        files = {}
        writer = LogWriter(records, 'unused')
        writer.directory = MemoryPath(files)
        worker = context.Process(target = spawnedLogWorker, args = (records, dropped))
        try:
            worker.start()
            writer.start()
            worker.join(10)
            self.assertFalse(worker.is_alive(), 'Child feeder shutdown did not finish')
            self.assertEqual(worker.exitcode, 0)
            records.put(None, timeout = 2)
            writer.thread.join(3)
            self.assertFalse(writer.thread.is_alive(), 'Writer final drain did not finish')
            self.assertIsNone(writer.failure)
            values = [json.loads(line) for text in files.values() for line in text.splitlines()]
            self.assertEqual(''.join(value['styled'] for value in values),
                             '\n\x1b[93mWorker checkpoint - 기존 경고\x1b[0m\n\npassword=[REDACTED]\n')
            self.assertTrue(all(value['process'] == 'TESTWORKER' for value in values))
            self.assertTrue(all(value['level'] == 'WARNING' for value in values))
            self.assertEqual(dropped.value, 0)
        finally:
            if worker.pid is not None:
                if worker.is_alive():
                    worker.kill()
                worker.join(2)
                worker.close()
            writer.stop.set()
            if writer.thread is not None:
                writer.thread.join(2)
            records.cancel_join_thread()
            records.close()
