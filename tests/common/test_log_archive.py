"""Offline archive regression fixtures: in-memory SQLite and filesystem only."""
import importlib.util
from contextlib import closing
import io
import json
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

    def __truediv__(self, name):
        return MemoryPath(self.filesystem, self.path+'/'+str(name))

    @property
    def name(self):
        return self.path.rsplit('/', 1)[-1]

    @property
    def parent(self):
        return MemoryPath(self.filesystem, self.path.rsplit('/', 1)[0])

    def exists(self):
        return self.path in self.filesystem.files or any(
            name.startswith(self.path+'/') for name in self.filesystem.files)

    def is_file(self):
        return self.path in self.filesystem.files

    def is_symlink(self):
        return False

    def stat(self):
        if not self.exists():
            raise FileNotFoundError(self.path)
        item = self.filesystem.files[self.path]
        return SimpleNamespace(st_dev=item['device'], st_ino=item['inode'], st_size=len(item['data']), st_mtime_ns=item['mtime'])

    def open(self, mode):
        return MemoryFile(self.filesystem, self.path, mode)

    def unlink(self, missing_ok=False):
        if not self.exists() and not missing_ok:
            raise FileNotFoundError(self.path)
        self.filesystem.files.pop(self.path, None)


class MemoryFiles:
    def __init__(self):
        self.files, self.serial = {}, 0
        self.identityOffset = 0

    def put(self, name, data, device=1, inode=None):
        self.serial += 1
        self.files[str(name)] = dict(data=data, device=device,
                                    inode=self.serial + self.identityOffset if inode is None else inode, mtime=self.serial)
        return MemoryPath(self, name)

    def link(self, source, destination):
        if str(destination) in self.files:
            raise FileExistsError(str(destination))
        self.files[str(destination)] = self.files[str(source)]


@unittest.skipUnless(importlib.util.find_spec('zstandard'), 'zstandard dependency is required')
class LogArchiveTests(unittest.TestCase):
    def setUp(self):
        self.files = MemoryFiles()
        self.databaseURI = 'file:archive-' + str(id(self)) + '?mode=memory&cache=shared'
        self.db = sqlite3.connect(self.databaseURI, uri=True)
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
        def connect():
            db = sqlite3.connect(self.databaseURI, uri=True)
            db.row_factory = sqlite3.Row
            return db
        self.runtime._connect = connect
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

    def testLargeFileIdentitiesSurviveRegistrationObservationClosureAndCompression(self):
        for index, (device, inode) in enumerate(((2**63, 2**64 - 1), (2**80 + 3, 2**127 + 7))):
            with self.subTest(device=device, inode=inode):
                payload = b'large identity evidence\n'
                path = self.files.put('/repo/logs/live/core/large-' + str(index), payload,
                                      device=device, inode=inode)
                with mock.patch.object(archive.time, 'time', return_value=50):
                    self.assertTrue(self.runtime.register(path, 'normal', 100))
                    self.runtime._drain(self.db)
                    self.assertTrue(self.runtime._same(path, self.row(path)))
                    self.runtime.observe(path)
                    self.runtime._drain(self.db)
                    self.assertEqual(self.row(path)['state'], 'registered')
                self.assertEqual(tuple(int(self.row(path)[key]) for key in ('dev', 'ino', 'source_dev', 'source_ino')),
                                 (device, inode, device, inode))
                with mock.patch.object(archive.time, 'time', return_value=100):
                    self.runtime._sealRegistered(self.db)
                self.assertEqual(self.row(path)['state'], 'sealed')
                # The output/temp file must also have an out-of-range identity.
                self.files.identityOffset = 2**100
                self.runtime._compress(self.db, self.row(path))
                destination = MemoryPath(self.files, str(path) + '.zst')
                row = self.row(destination)
                self.assertEqual((int(row['source_dev']), int(row['source_ino'])), (device, inode))
                self.assertGreater(int(row['ino']), 2**63 - 1)
                self.assertTrue(self.runtime._same(destination, row))
                self.assertEqual(archive.decompress_bytes(self.files.files[str(destination)]['data']), payload)
                self.assertFalse(path.exists())
                self.assertIsNone(self.runtime.warning)

    def testLargeIdentityReplacementWithMatchingSizeAndTimeRemainsProtected(self):
        path = self.files.put('/repo/logs/live/core/large-replaced', b'original',
                              device=2**80, inode=2**120)
        self.runtime._upsert(self.db, path, 'normal', time.time(), 'sealed')
        self.db.commit()
        original = self.row(path)
        for field in ('device', 'inode'):
            with self.subTest(field=field):
                self.files.files[str(path)][field] += 1
                self.assertFalse(self.runtime._same(path, original))
                self.files.files[str(path)][field] -= 1
        self.files.files[str(path)]['inode'] += 1
        self.runtime._compress(self.db, original)
        self.assertEqual(self.row(path)['state'], 'unknown')
        self.assertTrue(path.exists())
        self.assertFalse(MemoryPath(self.files, str(path) + '.zst').exists())

    def testSignedInt64IdentityRowsKeepIntegerStorageAndLegacyComparison(self):
        for index, value in enumerate((0, 1, 2**63 - 1)):
            with self.subTest(value=value):
                path = self.files.put('/repo/logs/live/core/legacy-' + str(index), b'legacy',
                                      device=value, inode=value)
                self.runtime._upsert(self.db, path, 'normal', time.time(), 'sealed')
                self.db.commit()
                types = self.db.execute('SELECT typeof(dev),typeof(ino),typeof(source_dev),typeof(source_ino) '
                                        'FROM files WHERE path=?', (str(path),)).fetchone()
                self.assertEqual(tuple(types), ('integer',) * 4)
                self.assertTrue(self.runtime._same(path, self.row(path)))
                self.runtime._compress(self.db, self.row(path))
                self.assertFalse(path.exists())

    def testInventoryPreservesLargeRegisteredIdentityAndDetectsReplacement(self):
        path = self.files.put('/repo/logs/live/core/opaque-large.data', b'evidence',
                              device=2**80 + 1, inode=2**120 + 1)
        self.runtime.root = MemoryPath(self.files, '/repo/logs')
        def inventory():
            with mock.patch.object(archive.os, 'walk', return_value=[
                    ('/repo/logs/live/core', [], [path.name])]):
                self.runtime._inventory(self.db)
        inventory()
        self.assertEqual(self.row(path)['state'], 'unknown')
        self.assertTrue(self.runtime._same(path, self.row(path)))
        self.runtime.register(path, 'normal', time.time() + 3600)
        self.runtime._drain(self.db)
        inventory()
        self.assertEqual(self.row(path)['state'], 'registered')
        self.files.files[str(path)]['device'] += 1
        inventory()
        self.assertEqual(self.row(path)['state'], 'unknown')
        self.assertEqual(int(self.row(path)['dev']), path.stat().st_dev)
        self.assertTrue(path.exists())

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

    def testFilenameIndependentRegistrationProtectsOpenPeriodAndThenCompresses(self):
        payload = b'generic writer evidence\n'
        path = self.files.put('/repo/logs/live/core/arbitrary-name.data', payload)
        with mock.patch.object(archive.time, 'time', return_value=50):
            self.assertTrue(self.runtime.register(path, 'normal', 100, len(payload)))
            self.runtime._drain(self.db)
            self.runtime._sealRegistered(self.db)
            self.runtime.budget = 1
            self.runtime._maintain(self.db)
        self.assertTrue(path.exists())
        self.assertEqual(self.row(path)['state'], 'registered')
        self.assertEqual(self.row(path)['end'], 100)
        self.assertEqual(self.row(path)['expires'], 100+7*86400)
        with mock.patch.object(archive.time, 'time', return_value=100):
            self.runtime._sealRegistered(self.db)
        self.assertEqual(self.row(path)['state'], 'sealed')
        self.runtime._compress(self.db, self.row(path))
        destination = MemoryPath(self.files, str(path)+'.zst')
        self.assertFalse(path.exists())
        self.assertEqual(archive.decompress_bytes(self.files.files[str(destination)]['data']), payload)

    def testRegistrationSurvivesRestartWithoutFilenameInferenceOrPendingUpdates(self):
        path = self.files.put('/repo/logs/live/core/opaque.bin', b'persisted evidence')
        self.runtime.register(path, 'abnormal', 200, protected=True)
        self.runtime._drain(self.db)
        restarted = object.__new__(archive.Archive)
        restarted.__dict__.update(self.runtime.__dict__)
        restarted.owner = '456:restart'
        restarted._observed = {}
        restarted._sealed = queue.Queue(maxsize=256)
        restarted._initialize()
        with mock.patch.object(archive.time, 'time', return_value=199):
            restarted._sealRegistered(self.db)
        self.assertEqual(self.row(path)['state'], 'registered')
        with mock.patch.object(archive.time, 'time', return_value=200):
            restarted._sealRegistered(self.db)
        row = self.row(path)
        self.assertEqual((row['state'], row['kind'], row['end'], row['protected']),
                         ('sealed', 'abnormal', 200, 1))
        restarted._compress(self.db, row)
        destination = MemoryPath(self.files, str(path)+'.zst')
        self.assertEqual(self.row(destination)['protected'], 1)
        self.assertEqual(archive.decompress_bytes(self.files.files[str(destination)]['data']), b'persisted evidence')

    def testInventoryLeavesUnregisteredToolNamesUnknownAndProtectsChangedRegistration(self):
        legacy = self.files.put('/repo/logs/live/core/paper_samples_20000101.jsonl', b'legacy evidence')
        path = self.files.put('/repo/logs/live/core/opaque.data', b'initial')
        self.runtime.register(path, 'normal', 100)
        self.runtime._drain(self.db)
        self.files.put(str(path), b'replacement evidence')
        self.runtime.root = MemoryPath(self.files, '/repo/logs')
        with mock.patch.object(archive.os, 'walk', return_value=[
                ('/repo/logs/live/core', [], [legacy.name, path.name])]):
            self.runtime._inventory(self.db)
        with mock.patch.object(archive.time, 'time', return_value=100+100*86400):
            self.runtime._sealRegistered(self.db)
            self.runtime.budget = 1
            self.runtime._maintain(self.db)
        self.assertEqual(self.row(legacy)['state'], 'unknown')
        self.assertEqual(self.row(path)['state'], 'unknown')
        self.assertEqual(self.row(path)['size'], len(b'replacement evidence'))
        self.assertTrue(legacy.exists())
        self.assertTrue(path.exists())

    def testReplacementBeforeRegistrationDrainStaysUnknownAndCannotExpire(self):
        path = self.files.put('/repo/logs/live/core/opaque.data', b'old')
        self.runtime.register(path, 'trace', 100)
        self.files.put(str(path), b'new writer evidence')
        self.runtime._drain(self.db)
        with mock.patch.object(archive.time, 'time', return_value=100+100*86400):
            self.runtime._sealRegistered(self.db)
            self.runtime.budget = 1
            self.runtime._maintain(self.db)
        self.assertEqual(self.row(path)['state'], 'unknown')
        self.assertEqual(self.row(path)['size'], len(b'new writer evidence'))
        self.assertEqual(self.files.files[str(path)]['data'], b'new writer evidence')

    def testReplacementAfterRegistrationStaysUnknownAtClosingTime(self):
        path = self.files.put('/repo/logs/live/core/opaque.data', b'original')
        self.runtime.register(path, 'normal', 100)
        self.runtime._drain(self.db)
        replacement = self.files.put(str(path), b'replacement evidence')
        with mock.patch.object(archive.time, 'time', return_value=100):
            self.runtime._sealRegistered(self.db)
            self.runtime.budget = 1
            self.runtime._maintain(self.db)
        self.assertEqual(self.row(path)['state'], 'unknown')
        self.assertEqual(self.row(path)['ino'], replacement.stat().st_ino)
        self.assertTrue(path.exists())
        self.assertFalse(MemoryPath(self.files, str(path)+'.zst').exists())

    def testObservationsPreservePendingAndPersistedRegistrationUntilClosing(self):
        path = self.files.put('/repo/logs/live/core/opaque.data', b'a')
        with mock.patch.object(archive.time, 'time', return_value=50):
            self.runtime.register(path, 'series', 100, protected=True)
            self.files.files[str(path)]['data'] = b'ab'
            self.files.files[str(path)]['mtime'] += 1
            self.runtime.observe(path, 2)
            self.runtime._drain(self.db)
            self.assertEqual(self.row(path)['size'], 2)
            self.files.files[str(path)]['data'] = b'abc'
            self.files.files[str(path)]['mtime'] += 1
            self.runtime.observe(path, 3)
            self.runtime._drain(self.db)
            self.runtime._sealRegistered(self.db)
        row = self.row(path)
        self.assertEqual((row['state'], row['kind'], row['end'], row['size'], row['protected']),
                         ('registered', 'series', 100, 3, 1))
        with mock.patch.object(archive.time, 'time', return_value=100):
            self.runtime._sealRegistered(self.db)
        self.assertEqual(self.row(path)['state'], 'sealed')

    def testObservationAfterClosingCannotDeclareChangedFileClosed(self):
        path = self.files.put('/repo/logs/live/core/opaque.data', b'a')
        self.runtime.register(path, 'normal', 100)
        self.runtime._drain(self.db)
        self.files.files[str(path)]['data'] = b'late append'
        self.files.files[str(path)]['mtime'] += 1
        with mock.patch.object(archive.time, 'time', return_value=100):
            self.runtime.observe(path)
            self.runtime._drain(self.db)
            self.runtime._sealRegistered(self.db)
        self.assertEqual(self.row(path)['state'], 'unknown')
        self.assertTrue(path.exists())

    def testExplicitSealOverridesRegistrationAndLateRegistrationCannotReactivateIt(self):
        path = self.files.put('/repo/logs/live/core/opaque.data', b'closed evidence')
        self.runtime.register(path, 'normal', 200)
        self.runtime.seal(path, 'abnormal', 100, protected=True)
        self.runtime._drain(self.db)
        self.runtime.register(path, 'normal', 300)
        self.runtime._drain(self.db)
        row = self.row(path)
        self.assertEqual((row['state'], row['kind'], row['end'], row['protected']),
                         ('sealed', 'abnormal', 100, 1))

    def testRegistrationClosureLocksOutConcurrentReregistrationAndSeal(self):
        path = self.files.put('/repo/logs/live/core/opaque.data', b'closed evidence')
        self.runtime.register(path, 'normal', 100)
        self.runtime._drain(self.db)
        second = sqlite3.connect(self.databaseURI, uri=True)
        self.addCleanup(second.close)
        same = self.runtime._same
        attempts = []
        def checkUnderLock(candidate, row):
            for state, end in (('registered', 300), ('sealed', 150)):
                try:
                    with self.assertRaisesRegex(sqlite3.OperationalError, 'locked'):
                        second.execute('UPDATE files SET state=?,end=? WHERE path=?', (state, end, str(path)))
                    attempts.append(state)
                finally:
                    second.rollback()
            return same(candidate, row)
        with mock.patch.object(archive.time, 'time', return_value=100), \
                mock.patch.object(self.runtime, '_same', side_effect=checkUnderLock):
            self.runtime._sealRegistered(self.db)
        self.assertEqual(attempts, ['registered', 'sealed'])
        self.assertEqual((self.row(path)['state'], self.row(path)['end']), ('sealed', 100))

    def testRegisteredRetentionUsesClosingTimeAndNeverOverwritesExistingArchive(self):
        payload = b'original closed evidence'
        path = self.files.put('/repo/logs/live/core/opaque.data', payload)
        destination = self.files.put(str(path)+'.zst', b'previous archive evidence')
        self.runtime.settings['retentionDays'] = 2
        self.runtime.register(path, 'normal', 100)
        self.runtime._drain(self.db)
        with mock.patch.object(archive.time, 'time', return_value=100):
            self.runtime._sealRegistered(self.db)
            self.runtime._compress(self.db, self.row(path))
        self.assertEqual(self.files.files[str(path)]['data'], payload)
        self.assertEqual(self.files.files[str(destination)]['data'], b'previous archive evidence')
        self.assertEqual(self.row(path)['expires'], 100+2*86400)
        with mock.patch.object(archive.time, 'time', return_value=100+2*86400+1):
            self.runtime._maintain(self.db)
        self.assertFalse(path.exists())
        self.assertTrue(destination.exists())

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

    def testLargeRealFileIdentityRestoresIntegerSourceCursorAndRejectsReplacement(self):
        from pathlib import Path
        payload = ('large source cursor 한글\n' * 100).encode()
        path = self.directory/'large-cursor.log'
        destination = path.with_name(path.name + '.zst')
        path.write_bytes(payload)
        originalStat = Path.stat
        replacement = [False]
        def largeStat(candidate, *args, **kwargs):
            info = originalStat(candidate, *args, **kwargs)
            if candidate.parent != self.directory:
                return info
            values = {key: getattr(info, key) for key in dir(info) if key.startswith('st_')}
            values['st_dev'] += 2**80
            values['st_ino'] += 2**120 + int(replacement[0] and candidate == destination)
            return SimpleNamespace(**values)
        with mock.patch.object(Path, 'stat', new=largeStat), mock.patch.object(archive.Archive, '_run'):
            runtime = self.makeArchive(settings={'archiveRate_MB_s': 1000000})
            source = path.stat()
            with closing(runtime._connect()) as db, db:
                runtime._upsert(db, path, 'normal', time.time(), 'sealed')
                db.commit()
                runtime._compress(db, db.execute('SELECT * FROM files WHERE path=?', (str(path),)).fetchone())
            self.assertFalse(path.exists())
            with archive.open_text(path) as stream:
                self.assertEqual(stream.read(), payload.decode())
            restored = archive.source_stat(destination)
            self.assertEqual((restored.st_dev, restored.st_ino, restored.st_size),
                             (source.st_dev, source.st_ino, len(payload)))
            self.assertIs(type(restored.st_dev), int)
            self.assertIs(type(restored.st_ino), int)
            replacement[0] = True
            actual = destination.stat()
            rejected = archive.source_stat(destination)
            self.assertEqual((rejected.st_dev, rejected.st_ino, rejected.st_size),
                             (actual.st_dev, actual.st_ino, actual.st_size))
            self.assertIsNone(runtime.warning)

    def testDiagnosticsLateHoursAndRotationNeverReopenQueuedOrCompressedNames(self):
        from common.diagnostics.storage import Storage
        writer = object.__new__(Storage)
        writer.directory = self.directory
        writer.settings = {'maxTotalLogs_GB': 20, 'maxFileSize_MB': 1}
        writer.currentFiles, writer.sequences, writer.fileEnds, writer.active = {}, {}, {}, {}
        writer.totalBytes, writer.dropped, writer.warnings = 0, 0, set()
        writer.archive = mock.Mock()
        stamp = 1798369200
        def append(hour, value):
            return writer._append({'kind': 'status', 'utc': stamp + hour * 3600, 'value': value})
        first = append(0, 'original')
        append(1, 'next hour')
        late = append(0, 'late before compression')
        self.assertNotEqual(first, late)
        self.assertEqual(json.loads(first.read_text())['value'], 'original')
        self.assertEqual(append(0, 'same active file'), late)
        writer.settings['maxFileSize_MB'] = 0
        rotated = append(0, 'rotated')
        self.assertNotIn(rotated, (first, late))
        destination = first.with_name(first.name + '.zst')
        destination.write_bytes(archive.compress_bytes(first.read_bytes()))
        first.unlink()
        append(2, 'later hour')
        afterCompression = append(0, 'late after compression')
        self.assertNotIn(afterCompression, (first, late, rotated))
        self.assertFalse(first.exists())
        with archive.open_text(destination) as stream:
            self.assertEqual(json.loads(stream.read())['value'], 'original')
        destination.unlink()
        append(3, 'after retention')
        afterRetention = append(0, 'late after retention')
        self.assertNotIn(afterRetention, (first, late, rotated, afterCompression))
        self.assertEqual(set(writer.sequences), {'normal'})
        self.assertEqual(len(writer.currentFiles), 1)
        self.assertEqual(len(writer.fileEnds), 1)
        sealed = [call.args[0] for call in writer.archive.seal.call_args_list]
        self.assertEqual(len(sealed), len(set(sealed)))

    def testDiagnosticsReadsAllDistinctCollidingRecordsAndDeduplicatesIdenticalCopies(self):
        from common.diagnostics.storage import _records
        stamp = 1798369200
        path = self.directory/'20261227T11.normal.0.jsonl'
        archived = [{'kind': 'resource', 'utc': stamp, 'number': index} for index in range(17)]
        current = [{'kind': 'status', 'utc': stamp, 'number': index} for index in range(17, 21)]
        def payload(records):
            return ''.join(json.dumps(record) + '\n' for record in records).encode()
        destination = path.with_name(path.name + '.zst')
        destination.write_bytes(archive.compress_bytes(payload(archived)))
        path.write_bytes(payload(current))
        errors = set()
        rows = list(_records(self.directory, stamp - 3600, stamp + 7200, errors))
        self.assertEqual(sorted(row['number'] for row in rows), list(range(21)))
        self.assertFalse(errors)
        # Preserve the default discovery contract for unrelated log readers.
        self.assertEqual(archive.paths_for(self.directory, '*.jsonl'), [path])
        path.write_bytes(payload(archived))
        rows = list(_records(self.directory, stamp - 3600, stamp + 7200, errors))
        self.assertEqual(len(rows), 17)
        self.assertEqual(archive.paths_for(self.directory, '*.jsonl', preserve_distinct=True), [destination])
        self.assertFalse(errors)

    def testDiagnosticsPublishDuringDiscoveryCountsVerifiedCopyOnce(self):
        from common.diagnostics.storage import _records
        stamp = 1798369200
        path = self.directory/'20261227T11.normal.0.jsonl'
        payload = (json.dumps({'kind': 'status', 'utc': stamp}) + '\n').encode()
        path.write_bytes(payload)
        destination = path.with_name(path.name + '.zst')
        def discover(pattern):
            if pattern == '*.normal.*.jsonl.zst':
                destination.write_bytes(archive.compress_bytes(payload))
                path.unlink()
            return list(self.directory.glob(pattern))
        directory = mock.Mock()
        directory.glob.side_effect = discover
        errors = set()
        rows = list(_records(directory, stamp - 3600, stamp + 7200, errors))
        self.assertEqual(len(rows), 1)
        self.assertFalse(errors)

    def testDiagnosticsDistinctCopiesNeverFallBackToEachOtherAfterDiscovery(self):
        from common.diagnostics import storage
        stamp = 1798369200
        path = self.directory/'20261227T11.normal.0.jsonl'
        destination = path.with_name(path.name + '.zst')
        for removed, expected in ((path, 'archived'), (destination, 'current')):
            with self.subTest(removed=removed.name):
                path.write_text(json.dumps({'kind': 'status', 'utc': stamp, 'value': 'current'}) + '\n')
                destination.write_bytes(archive.compress_bytes(
                    (json.dumps({'kind': 'resource', 'utc': stamp, 'value': 'archived'}) + '\n').encode()))
                def discover(directory, pattern, **kwargs):
                    found = archive.paths_for(directory, pattern, **kwargs)
                    if pattern == '*.normal.*.jsonl':
                        removed.unlink()
                    return found
                errors = set()
                with mock.patch.object(storage, 'paths_for', side_effect=discover):
                    rows = list(storage._records(self.directory, stamp - 3600, stamp + 7200, errors))
                self.assertEqual([row['value'] for row in rows], [expected])
                self.assertEqual(errors, {'record_unreadable'})

    def testHistoricalDiagnosticCollisionKeepsCatalogIdentityAndRetentionWithoutRetryWarnings(self):
        with mock.patch.object(archive.Archive, '_run'):
            runtime = self.makeArchive(settings={'archiveRate_MB_s': 1000000})
        directory = self.root/'logs/live/diagnostics/20261227T110000Z-abcdef123456'
        directory.mkdir(parents=True)
        source = directory/'20261227T11.normal.0.jsonl'
        destination = source.with_name(source.name + '.zst')
        original, current = b'{"number":1}\n', b'{"number":2}\n'
        source.write_bytes(original)
        with closing(runtime._connect()) as db, db:
            runtime._upsert(db, source, 'normal', time.time() - 3600, 'sealed', protected=True)
            db.commit()
            runtime._compress(db, db.execute('SELECT * FROM files WHERE path=?', (str(source),)).fetchone())
            archived = dict(db.execute('SELECT * FROM files WHERE path=?', (str(destination),)).fetchone())
            source.write_bytes(current)
            runtime._upsert(db, source, 'normal', time.time(), 'sealed', protected=True)
            db.commit()
            before = dict(db.execute('SELECT * FROM files WHERE path=?', (str(source),)).fetchone())
            runtime._compress(db, before)
            after = dict(db.execute('SELECT * FROM files WHERE path=?', (str(source),)).fetchone())
            self.assertGreater(after.pop('retry'), before['expires'])
            before.pop('retry')
            # Only retry changes; source and compressed retention/protection
            # and the compressed file's original source identity stay intact.
            self.assertEqual(after, before)
            self.assertEqual(dict(db.execute('SELECT * FROM files WHERE path=?', (str(destination),)).fetchone()), archived)
            self.assertIsNone(db.execute('SELECT path FROM files WHERE state=? AND retry<=?', ('sealed', time.time())).fetchone())
            self.assertIsNone(runtime.warning)
            self.assertEqual(source.read_bytes(), current)
            self.assertEqual(archive.decompress_bytes(destination.read_bytes()), original)
            db.execute('UPDATE files SET expires=?', (time.time() - 1,))
            db.commit()
            runtime._maintain(db)
            self.assertFalse(source.exists())
            self.assertFalse(destination.exists())

    def testDiagnosticCollisionStillReportsCorruptOrUnownedDestination(self):
        with mock.patch.object(archive.Archive, '_run'):
            runtime = self.makeArchive(settings={'archiveRate_MB_s': 1000000})
        directory = self.root/'logs/live/diagnostics/20261227T110000Z-abcdef123456'
        directory.mkdir(parents=True)
        source = directory/'20261227T11.normal.0.jsonl'
        destination = source.with_name(source.name + '.zst')
        source.write_bytes(b'current evidence\n')
        destination.write_bytes(b'corrupt compressed evidence')
        with closing(runtime._connect()) as db, db:
            runtime._upsert(db, source, 'normal', time.time(), 'sealed')
            db.commit()
            row = db.execute('SELECT * FROM files WHERE path=?', (str(source),)).fetchone()
            runtime._compress(db, row)
            self.assertIn('destination already exists', runtime.warning)
            runtime.warning = None
            runtime._upsert(db, destination, 'normal', time.time(), 'compressed')
            db.commit()
            with self.assertRaises(OSError):
                runtime._compress(db, row)
            self.assertTrue(source.exists())
            self.assertEqual(destination.read_bytes(), b'corrupt compressed evidence')

    def testDiagnosticsFiltersOutOfWindowFilesBeforeComparingDuplicates(self):
        from common.diagnostics.storage import _records
        stamp = 1798369200
        old = self.directory/'20261226T11.normal.0.jsonl'
        old.write_bytes(b'old evidence\n')
        old.with_name(old.name + '.zst').write_bytes(b'outside-window corrupt archive')
        current = self.directory/'20261227T11.normal.0.jsonl'
        current.write_text(json.dumps({'kind': 'status', 'utc': stamp}) + '\n')
        errors = set()
        with mock.patch.object(archive, 'open_binary', wraps=archive.open_binary) as opened:
            rows = list(_records(self.directory, stamp, stamp + 3600, errors))
        self.assertEqual(len(rows), 1)
        self.assertFalse(errors)
        self.assertTrue(opened.called)
        self.assertTrue(all('20261226' not in str(call.args[0]) for call in opened.call_args_list))

    def testRealShutdownSealsAndRestartCompressesWithoutReopeningArchiveNames(self):
        import datetime
        from common.logs.writer import LogWriter
        runtime = self.makeArchive()
        writer = LogWriter(queue.Queue(), self.directory, archive=runtime)
        writer.write({'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      'level': 'INFO', 'message': 'before shutdown'})
        writer._closeFile()
        runtime.close()
        with closing(sqlite3.connect(runtime.database)) as db, db:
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
        from paper_history import _rows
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
