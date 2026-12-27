"""Offline archive regression fixtures: in-memory SQLite and filesystem only."""
import importlib.util
import io
import os
import queue
import sqlite3
import threading
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from common.logs import archive


class MemoryFile(io.BytesIO):
    def __init__(self, filesystem, name, mode):
        self.filesystem, self.name, self.writableMode = filesystem, name, mode != 'rb'
        if mode == 'xb':
            if name in filesystem.files:
                raise FileExistsError(name)
            filesystem.put(name, b'')
        if name not in filesystem.files:
            raise FileNotFoundError(name)
        super().__init__(filesystem.files[name]['data'])

    def flush(self):
        if self.writableMode and not self.closed:
            self.filesystem.files[self.name]['data'] = self.getvalue()
        super().flush()

    def fileno(self):
        return 0

    def close(self):
        if not self.closed:
            self.flush()
        super().close()


class MemoryPath:
    def __init__(self, filesystem, name):
        self.filesystem, self.path = filesystem, str(name)

    def __str__(self):
        return self.path

    def __eq__(self, other):
        return str(self) == str(other)

    def __hash__(self):
        return hash(self.path)

    @property
    def name(self):
        return self.path.rsplit('/', 1)[-1]

    @property
    def parent(self):
        return MemoryPath(self.filesystem, self.path.rsplit('/', 1)[0])

    def exists(self):
        return self.path in self.filesystem.files

    def is_file(self):
        return self.exists()

    def is_symlink(self):
        return False

    def stat(self):
        if not self.exists():
            raise FileNotFoundError(self.path)
        item = self.filesystem.files[self.path]
        return SimpleNamespace(st_dev=1, st_ino=item['inode'], st_size=len(item['data']), st_mtime_ns=item['mtime'])

    def open(self, mode):
        return MemoryFile(self.filesystem, self.path, mode)

    def unlink(self, missing_ok=False):
        if not self.exists() and not missing_ok:
            raise FileNotFoundError(self.path)
        self.filesystem.files.pop(self.path, None)


class MemoryFiles:
    def __init__(self):
        self.files, self.serial = {}, 0

    def put(self, name, data):
        self.serial += 1
        self.files[str(name)] = dict(data=data, inode=self.serial, mtime=self.serial)
        return MemoryPath(self, name)

    def link(self, source, destination):
        if str(destination) in self.files:
            raise FileExistsError(str(destination))
        self.files[str(destination)] = self.files[str(source)]


@unittest.skipUnless(importlib.util.find_spec('zstandard'), 'zstandard dependency is required')
class LogArchiveTests(unittest.TestCase):
    def setUp(self):
        self.files = MemoryFiles()
        self.db = sqlite3.connect(':memory:')
        self.db.row_factory = sqlite3.Row
        self.addCleanup(self.db.close)
        self.runtime = object.__new__(archive.Archive)
        self.runtime.mode = 'live'
        self.runtime.settings = {'archiveRate_MB_s': 1000000}
        self.runtime.owner = '123:offline'
        self.runtime.budget = 20 * 10 ** 9
        self.runtime._total = 0
        self.runtime._nextUnknown = time.time() + 3600
        self.runtime._stop = threading.Event()
        self.runtime._wake = threading.Event()
        self.runtime._lock = threading.Lock()
        self.runtime._observed = {}
        self.runtime._sealed = queue.Queue(maxsize=256)
        self.runtime._disabled, self.runtime.closed = False, False
        self.runtime.warning = None
        self.runtime._connect = lambda: self.db
        self.runtime._initialize()
        self.runtime._safe = lambda path: path
        for patch in (mock.patch.object(archive, 'Path', side_effect=lambda path: MemoryPath(self.files, path)),
                      mock.patch.object(archive.os, 'link', side_effect=self.files.link),
                      mock.patch.object(archive, '_syncDirectory'),
                      mock.patch.object(archive.os, 'fsync')):
            patch.start()
            self.addCleanup(patch.stop)

    def register(self, name, data=b'checkpoint\n', kind='normal', age=0, state='sealed', protected=False):
        path = self.files.put('/repo/logs/live/core/'+name, data)
        self.runtime._upsert(self.db, path, kind, time.time()-age, state, protected=protected)
        self.db.commit()
        return path

    def row(self, path):
        return self.db.execute('SELECT * FROM files WHERE path=?', (str(path),)).fetchone()

    def testLosslessVerificationPrecedesSourceRemovalAndPreservesSourceIdentity(self):
        payload = ('한글 checkpoint\n' * 200).encode()
        source = self.register('today.1.log', payload)
        original = self.row(source)
        self.runtime._compress(self.db, original)
        destination = MemoryPath(self.files, str(source)+'.zst')
        self.assertFalse(source.exists())
        self.assertEqual(archive.decompress_bytes(self.files.files[str(destination)]['data']), payload)
        row = self.row(destination)
        self.assertEqual(row['state'], 'compressed')
        self.assertEqual((row['source_size'], row['source_dev'], row['source_ino']),
                         (len(payload), original['dev'], original['ino']))
        self.assertEqual(self.db.execute('SELECT bytes FROM totals').fetchone()[0], destination.stat().st_size)
        self.assertFalse(any('.archive-' in name for name in self.files.files))

    def testCorruptCompressedOutputRetainsOriginalAndRetriesWithoutOverwrite(self):
        source = self.register('today.1.log', b'important evidence\n')
        with mock.patch('zstandard.ZstdDecompressor', side_effect=OSError('verification unavailable')):
            with self.assertRaisesRegex(OSError, 'verification'):
                self.runtime._compress(self.db, self.row(source))
        self.assertTrue(source.exists())
        self.assertEqual(self.row(source)['state'], 'sealed')
        self.assertFalse(any(name.endswith('.zst') or '.archive-' in name for name in self.files.files))

    def testExistingUnownedDestinationIsNeverOverwritten(self):
        source = self.register('today.1.log', b'original')
        other = self.files.put(str(source)+'.zst', b'unowned bytes')
        self.runtime._compress(self.db, self.row(source))
        self.assertTrue(source.exists())
        self.assertEqual(self.files.files[str(other)]['data'], b'unowned bytes')
        self.assertGreater(self.row(source)['retry'], time.time())

    def testChangedSealedSourceBecomesProtectedUnknown(self):
        source = self.register('today.1.log', b'original')
        row = self.row(source)
        self.files.put(str(source), b'replaced by another owner')
        self.runtime._compress(self.db, row)
        self.assertTrue(source.exists())
        self.assertEqual(self.row(source)['state'], 'unknown')

    def testExpiryUsesTierEndTimeAndLeavesActiveUnknownAndProtectedUnexpired(self):
        day = 86400
        normal = self.register('old.log', age=8*day)
        trace = self.register('old.trace.log', kind='trace', age=2*day)
        abnormal = self.register('keep.abnormal.log', kind='abnormal', age=8*day)
        active = self.register('active.log', age=100*day, state='active')
        unknown = self.register('unknown.txt', age=100*day, state='unknown')
        protected = self.register('pinned.abnormal.log', kind='abnormal', age=8*day, protected=True)
        self.runtime._maintain(self.db)
        self.assertFalse(normal.exists())
        self.assertFalse(trace.exists())
        self.assertTrue(all(path.exists() for path in (abnormal, active, unknown, protected)))

    def testBudgetEvictsTraceThenNormalAndProtectsUnresolvedEvidence(self):
        trace = self.register('trace.log', b't'*20, kind='trace')
        normal = self.register('normal.log', b'n'*20)
        abnormal = self.register('abnormal.log', b'a'*20, kind='abnormal')
        pinned = self.register('pinned.log', b'p'*20, kind='abnormal', protected=True)
        self.runtime.budget = 60
        self.runtime._maintain(self.db)
        self.assertFalse(trace.exists())
        self.assertTrue(normal.exists())
        self.runtime.budget = 40
        self.runtime._maintain(self.db)
        self.assertFalse(normal.exists())
        self.assertTrue(abnormal.exists())
        self.runtime.budget = 1
        self.runtime._maintain(self.db)
        self.assertFalse(abnormal.exists())
        self.assertTrue(pinned.exists())
        self.assertIn('protected', self.runtime.warning)

    def testConfigurableRetentionAndFinalDrainApplyExpiryBeforeShutdown(self):
        self.runtime.settings['retentionDays'] = 2
        path = self.files.put('/repo/logs/live/core/closed.jsonl', b'old')
        self.runtime.seal(path, 'normal', time.time()-3*86400)
        self.runtime._drain(self.db)
        self.runtime._maintain(self.db)
        self.assertFalse(path.exists())

    def testObservedSizesCoalesceAndSealingCancelsPendingActiveUpdate(self):
        path = self.files.put('/repo/logs/live/core/closed.log', b'closed')
        self.runtime.observe(path, 1)
        self.runtime.observe(path, 6)
        self.runtime.seal(path, 'abnormal', time.time(), protected=True)
        self.runtime._drain(self.db)
        row = self.row(path)
        self.assertEqual(row['state'], 'sealed')
        self.assertEqual(row['size'], 6)
        self.assertEqual(row['protected'], 1)

    def testInterruptedCompressionKeepsOriginalRecoverable(self):
        source = self.register('today.1.log', b'a'*100000)
        self.runtime.settings['archiveRate_MB_s'] = 0.001
        self.runtime._stop.set()
        with self.assertRaises(InterruptedError):
            self.runtime._compress(self.db, self.row(source))
        self.assertTrue(source.exists())
        self.assertEqual(self.row(source)['state'], 'sealed')
        self.assertFalse(any('.archive-' in name for name in self.files.files))

    def testCrashAfterPublishRecoversOnlyItsLinkedVerifiedOutput(self):
        source = self.register('today.1.log', b'crash-safe evidence')
        temporary = self.files.put(str(source)+'.archive-owned.tmp', archive.compress_bytes(b'crash-safe evidence'))
        destination = MemoryPath(self.files, str(source)+'.zst')
        self.files.link(temporary, destination)
        self.db.execute('UPDATE files SET state=?,owner=?,temp=? WHERE path=?',
                        ('working', '999999:dead', str(temporary), str(source)))
        self.db.commit()
        with mock.patch('psutil.pid_exists', return_value=False):
            self.runtime._recover(self.db)
        self.assertFalse(source.exists())
        self.assertFalse(temporary.exists())
        self.assertEqual(self.row(destination)['state'], 'compressed')


class ArchiveReaderTests(unittest.TestCase):
    def testDiscoveryDeduplicatesPublishedCopiesAndPreservesLegacyGzip(self):
        from pathlib import Path
        directory = mock.Mock()
        paths = [Path('2026-12-12.1.log'), Path('2026-12-12.1.log.zst'), Path('2026-12-11.log.gz')]
        directory.glob.side_effect = lambda pattern: [path for path in paths if __import__('fnmatch').fnmatch(path.name, pattern)]
        self.assertEqual(set(archive.paths_for(directory, '*.log')), {paths[0], paths[2]})

    def testVirtualBinaryOpenerPreservesExistingInspectionAdapters(self):
        path = SimpleNamespace(name='virtual.log')
        opener = mock.Mock(return_value=io.BytesIO(b'checkpoint\n'))
        with archive.open_binary(path, opener=opener) as stream:
            self.assertEqual(stream.readline(), b'checkpoint\n')
        opener.assert_called_once_with(path, 'rb')

    def testCatalogFailureDegradesToExplicitWarningWithoutCreatingFiles(self):
        with mock.patch.object(archive.Path, 'mkdir'), \
                mock.patch.object(archive.Archive, '_initialize', side_effect=sqlite3.DatabaseError('invalid catalog')):
            runtime = archive.Archive('/offline', 'live')
        self.assertFalse(runtime.status()['running'])
        self.assertIn('originals retained', runtime.warning)
        self.assertFalse(runtime.observe('/offline/logs/live/core/active.log'))
        self.assertFalse(runtime.close())


@unittest.skipUnless(importlib.util.find_spec('zstandard'), 'zstandard dependency is required')
class ArchiveFilesystemTests(unittest.TestCase):
    """Actual file/SQLite/codec integration within the authorised tests folder."""
    def setUp(self):
        from pathlib import Path
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix='archive-')
        self.root = Path(self.temporary.name)
        self.directory = self.root/'logs/live/core'
        self.directory.mkdir(parents=True)
        self.runtimes = []
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(self.closeRuntimes)

    def closeRuntimes(self):
        for runtime in self.runtimes:
            runtime.close(timeout_s=5)

    def makeArchive(self, mode='live', settings=None):
        runtime = archive.Archive(self.root, mode, settings)
        self.runtimes.append(runtime)
        return runtime

    def awaitCondition(self, condition, runtime):
        deadline = time.monotonic()+5
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(condition(), runtime.warning)

    def testRealCompressionTransparentUTF8ReaderAndSharedCatalog(self):
        payload = ('한글 checkpoint\n'*1000).encode()
        path = self.directory/'closed.1.log'
        path.write_bytes(payload)
        runtime = self.makeArchive()
        runtime.seal(path, 'normal', time.time())
        destination = path.with_name(path.name+'.zst')
        self.awaitCondition(lambda: destination.exists() and not path.exists(), runtime)
        with archive.open_text(path) as stream:
            self.assertEqual(stream.read(), payload.decode())
        self.assertEqual(archive.paths_for(self.directory, '*.log'), [destination])
        research = self.makeArchive('research')
        self.awaitCondition(lambda: research.status()['ready'], research)
        self.assertEqual(research.database, runtime.database)
        self.assertEqual(archive.source_stat(destination).st_size, len(payload))

    def testRealShutdownSealsAndRestartCompressesWithoutReopeningArchiveNames(self):
        import datetime
        from common.logs.writer import LogWriter
        runtime = self.makeArchive()
        writer = LogWriter(queue.Queue(), self.directory, archive=runtime)
        writer.write({'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      'level': 'INFO', 'message': 'before shutdown'})
        writer._closeFile()
        runtime.close()
        with sqlite3.connect(runtime.database) as db:
            row = db.execute('SELECT path,state FROM files WHERE kind=?', ('normal',)).fetchone()
        self.assertIsNotNone(row, runtime.warning)
        restarted = self.makeArchive()
        second = LogWriter(queue.Queue(), self.directory, archive=restarted)
        second.write({'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      'level': 'INFO', 'message': 'after restart'})
        second.file.flush()
        try:
            self.awaitCondition(lambda: bool(list(self.directory.glob('*.log.zst'))), restarted)
            with archive.open_text(next(self.directory.glob('*.log.zst'))) as stream:
                self.assertIn('before shutdown', stream.read())
            self.assertIn('after restart', second.path.read_text(encoding='utf-8'))
        finally:
            second._closeFile()

    def testRealCompressedRotationKeepsViewerCursorAndRecordOrder(self):
        import datetime
        from common.logs.writer import LogWriter
        from common.logs.viewer import LogTail
        runtime = self.makeArchive()
        writer = LogWriter(queue.Queue(), self.directory, maxBytes=1, archive=runtime)
        def event(text):
            return {'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'level': 'INFO', 'message': text}
        writer.write(event('before rotation'))
        writer.file.flush()
        tail = LogTail(self.directory)
        tail.poll()
        writer.write(event('after rotation'))
        writer.file.flush()
        try:
            self.awaitCondition(lambda: bool(list(self.directory.glob('*.log.zst'))), runtime)
            tail.poll()
            self.assertEqual([record['message'] for record, _ in tail.records], ['before rotation', 'after rotation'],
                             repr({'error': tail.error, 'path': str(tail.path), 'offset': tail.offset,
                                   'identity': tail.identity, 'current': writer.path.read_text(encoding='utf-8'),
                                   'candidates': [(path.name, (archive.source_stat(path).st_dev,
                                                             archive.source_stat(path).st_ino,
                                                             archive.source_stat(path).st_size))
                                                  for path in tail._rotationPaths(writer.path)]}))
        finally:
            writer._closeFile()

    def testRealCorruptDestinationPreservesOriginalAndNoOverwrite(self):
        path = self.directory/'closed.log'
        path.write_bytes(b'original evidence\n')
        destination = path.with_name(path.name+'.zst')
        destination.write_bytes(b'unowned corrupt bytes')
        runtime = self.makeArchive()
        runtime.seal(path, 'abnormal', time.time())
        self.awaitCondition(lambda: runtime.warning is not None, runtime)
        self.assertEqual(path.read_bytes(), b'original evidence\n')
        self.assertEqual(destination.read_bytes(), b'unowned corrupt bytes')
        with self.assertRaises(OSError):
            with archive.open_text(destination) as stream:
                stream.read()

    def testRealCompressedPaperReaderAndPlainLegacyDiscovery(self):
        import json
        from live.core.inspection.paper import _rows
        path = self.directory/'paper_samples_20261212.jsonl.zst'
        value = {'schemaVersion': 1, 'event': 'paper_inspection_sample', 'epoch': 60}
        path.write_bytes(archive.compress_bytes((json.dumps(value)+'\n').encode()))
        diagnostics = dict(invalidRows=0, oversizedRows=0, missingFiles=0, unreadableFiles=0)
        self.assertEqual(list(_rows(path.with_suffix(''), diagnostics)), [value])
        self.assertEqual(sum(diagnostics.values()), 0)

    def testStartupInventoryRotationRaceKeepsWorkerAndSubsequentSealsAlive(self):
        import datetime
        from pathlib import Path
        path = self.directory/(datetime.date.today().isoformat()+'.log')
        path.write_bytes(b'checkpoint\n')
        originalStat, calls = Path.stat, [0]
        def rotatedStat(candidate, *args, **kwargs):
            if candidate == path:
                calls[0] += 1
                if calls[0] == 2:
                    raise FileNotFoundError(str(path))
            return originalStat(candidate, *args, **kwargs)
        with mock.patch.object(Path, 'stat', new=rotatedStat):
            runtime = self.makeArchive()
            self.awaitCondition(lambda: runtime.status()['ready'], runtime)
        self.assertTrue(runtime.status()['running'], runtime.warning)
        closed = path.with_name(path.stem+'.1.log')
        path.rename(closed)
        runtime.seal(closed, 'normal', time.time())
        self.awaitCondition(lambda: closed.with_name(closed.name+'.zst').exists(), runtime)
