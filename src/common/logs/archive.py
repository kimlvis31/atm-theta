"""Shared, incremental log catalog and a bounded background zstd archiver.

Only explicitly sealed, unchanged files can be compressed or removed. Writers
may register a fixed closing time, after which an unchanged file is sealed.
Active and unrecognised files count towards the budget but remain protected.
The one startup inventory is followed by writer supplied size deltas; hourly
maintenance queries indexed catalog rows and never walks the log tree again.
"""
from contextlib import closing, contextmanager
import datetime
import gzip
import hashlib
import io
import math
import os
from pathlib import Path
import queue
import re
import sqlite3
import threading
import time
import uuid


_DAYS = {'trace': 1, 'normal': 7, 'abnormal': 90, 'series': 90}
_CORE_NAME = re.compile(r'^(\d{4}-\d{2}-\d{2})(?:\.(\d+))?(?:\.(trace|abnormal))?\.log$')
_DIAGNOSTIC_RUN = re.compile(r'^\d{8}T\d{6}Z-[a-f0-9]{12}$')
_DIAGNOSTIC_NAME = re.compile(r'^\d{8}T\d{2}\.(records|normal|trace|trace_events|abnormal|hourly|daily)\.\d+\.jsonl$')
_CHUNK = 256 * 1024


def _storeIdentity(value):
    """Keep ordinary SQLite integers; store wider filesystem IDs losslessly.

    BLOB storage avoids INTEGER affinity converting decimal text to a rounded
    REAL. This is local to identity fields and needs no catalog migration.
    """
    return value if -(1 << 63) <= value < (1 << 63) else str(value).encode('ascii')


def _loadIdentity(value):
    """Read both existing INTEGER identities and wider BLOB identities."""
    return int(value) if isinstance(value, bytes) else value


class _ForwardReader(io.BufferedReader):
    """Buffered line reader with explicit forward-only decompression cursors."""
    def seekable(self):
        return True

    def seek(self, offset, whence = os.SEEK_SET):
        current = self.tell()
        target = offset if whence == os.SEEK_SET else current + offset if whence == os.SEEK_CUR else -1
        if target < current:
            raise io.UnsupportedOperation('Compressed logs support forward cursors only')
        remaining = target - current
        while remaining:
            block = self.read(min(_CHUNK, remaining))
            if not block:
                break
            remaining -= len(block)
        return self.tell()


def _syncDirectory(path):
    if os.name == 'nt':
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def compress_bytes(data):
    import zstandard
    return zstandard.ZstdCompressor(level = 1, threads = 0, write_checksum = True).compress(data)


def decompress_bytes(data):
    import zstandard
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as reader:
        return reader.read()


def paths_for(directory, glob_pattern, preserve_distinct = False, path_filter = None):
    """Return one actual path per logical file, preferring the plain copy.

    During the verified publish/delete window both names can exist. Returning
    both would double count evidence. Diagnostics can opt into comparing copies
    to retain historical filename collisions containing different evidence.
    An optional path filter runs before any copy comparison or content reads.
    No path is created by this read helper.
    """
    directory = directory if hasattr(directory, 'glob') else Path(directory)
    selected = {}
    for pattern in (glob_pattern, glob_pattern + '.zst', glob_pattern + '.gz'):
        for path in directory.glob(pattern):
            if path_filter is not None and not path_filter(path):
                continue
            if preserve_distinct and path.is_symlink():
                continue
            logical = path.name
            compressed = logical.endswith(('.zst', '.gz'))
            if compressed:
                logical = logical.rsplit('.', 1)[0]
            if preserve_distinct:
                copies = selected.setdefault(logical, [])
                for index, other in enumerate(copies):
                    try:
                        with open_binary(other, fallback = False) as first, open_binary(path, fallback = False) as second:
                            while True:
                                left, right = first.read(_CHUNK), second.read(_CHUNK)
                                if left != right or not left:
                                    break
                        if left == right:
                            # The compressed copy survives the publisher's
                            # source deletion, unlike its identical plain copy.
                            if compressed:
                                copies[index] = path
                            break
                    except FileNotFoundError:
                        if not other.exists():
                            copies[index] = path
                            break
                    except OSError:
                        # Retain unreadable evidence for the caller to report.
                        pass
                else:
                    copies.append(path)
            elif logical not in selected or not compressed:
                selected[logical] = path
    if preserve_distinct:
        return [path for copies in selected.values() for path in copies]
    return list(selected.values())


def _signature(path):
    """Read through the checksum/footer before trusting a historical archive."""
    digest, length = hashlib.sha256(), 0
    with open_binary(path, fallback = False) as stream:
        while block := stream.read(_CHUNK):
            digest.update(block)
            length += len(block)
    return length, digest.digest()


@contextmanager
def open_binary(path, opener = None, fallback = True):
    """Read a log as bytes, including an atomic plain -> zstd rotation race."""
    if not isinstance(path, (str, os.PathLike)):
        if opener is None:
            raise TypeError('A virtual path requires its binary opener')
        with opener(path, 'rb') as stream:
            yield stream
        return
    path = Path(path)
    candidates = [path]
    if fallback:
        if path.suffix not in ('.zst', '.gz'):
            candidates.extend((Path(str(path) + '.zst'), Path(str(path) + '.gz')))
        else:
            candidates.append(path.with_suffix(''))
    raw = None
    for candidate in candidates:
        try:
            raw = candidate.open('rb')
            path = candidate
            break
        except FileNotFoundError:
            continue
    if raw is None:
        raise FileNotFoundError(path)
    try:
        if path.suffix == '.zst':
            import zstandard
            try:
                with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                    with _ForwardReader(reader) as stream:
                        yield stream
            except zstandard.ZstdError as error:
                raise OSError('Unable to decode compressed log') from error
        elif path.suffix == '.gz':
            with gzip.GzipFile(fileobj = raw, mode = 'rb') as stream:
                yield stream
        else:
            yield raw
    finally:
        raw.close()


@contextmanager
def open_text(path, fallback = True):
    with open_binary(path, fallback = fallback) as stream:
        with io.TextIOWrapper(stream, encoding = 'utf-8') as text:
            yield text


def source_stat(path):
    """Keep a rotated zstd file's original inode/byte cursor for log viewers."""
    if not isinstance(path, (str, os.PathLike)):
        return path.stat()
    path = Path(path)
    stat = path.stat()
    if path.suffix != '.zst':
        return stat
    for parent in path.parents:
        if parent.name == 'logs':
            database = parent / '.archive.sqlite3'
            if not database.is_file():
                break
            try:
                with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri = True, timeout = 0.1)) as connection, connection as db:
                    row = db.execute('SELECT source_size, source_dev, source_ino,dev,ino,size,mtime FROM files WHERE path=? AND state=?',
                                     (str(path.resolve()), 'compressed')).fetchone()
                if row is not None and (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) == (
                        _loadIdentity(row[3]), _loadIdentity(row[4]), row[5], row[6]):
                    from types import SimpleNamespace
                    return SimpleNamespace(st_size = row[0], st_dev = _loadIdentity(row[1]), st_ino = _loadIdentity(row[2]),
                                           st_mtime_ns = stat.st_mtime_ns)
            except sqlite3.Error:
                pass
            break
    return stat


class Archive:
    def __init__(self, root, mode, settings = None):
        if mode not in ('live', 'research'):
            raise ValueError('Unknown log archive mode')
        self.root = Path(root).resolve() / 'logs'
        self.mode = mode
        self.settings = settings or {}
        budget = self.settings.get('maxTotalLogs_GB', 20)
        if type(budget) not in (int, float) or not 0 < budget < math.inf:
            raise ValueError('maxTotalLogs_GB must be finite and positive')
        self.budget = int(budget * 10 ** 9)
        self.database = self.root / '.archive.sqlite3'
        import psutil
        self.owner = str(os.getpid()) + ':' + str(psutil.Process(os.getpid()).create_time()) + ':' + uuid.uuid4().hex
        self.warning = None
        self.closed = False
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._observed = {}
        self._sealed = queue.Queue(maxsize = 256)
        self._total = 0
        self._catalogBytes = 0
        self._ready = False
        self._nextUnknown = 0
        self._disabled = False
        self.thread = None
        try:
            self.root.mkdir(parents = True, exist_ok = True)
            self._initialize()
            self.thread = threading.Thread(target = self._run, name = 'LogArchive', daemon = True)
            self.thread.start()
        except (OSError, sqlite3.Error) as error:
            self._disabled = True
            self.warning = f'Log archive unavailable; originals retained: {type(error).__name__}: {error}'

    def _connect(self):
        db = sqlite3.connect(self.database, timeout = 1.0)
        try:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA busy_timeout=1000')
        except BaseException:
            db.close()
            raise
        return db

    def _initialize(self):
        with closing(self._connect()) as connection, connection as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=FULL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS files (
                    path TEXT PRIMARY KEY, mode TEXT NOT NULL, kind TEXT NOT NULL,
                    end REAL NOT NULL DEFAULT 0, expires REAL NOT NULL DEFAULT 0,
                    state TEXT NOT NULL, size INTEGER NOT NULL, source_size INTEGER NOT NULL,
                    dev INTEGER NOT NULL, ino INTEGER NOT NULL, mtime INTEGER NOT NULL,
                    source_dev INTEGER NOT NULL, source_ino INTEGER NOT NULL,
                    temp TEXT, owner TEXT, claimed REAL NOT NULL DEFAULT 0, retry REAL NOT NULL DEFAULT 0,
                    protected INTEGER NOT NULL DEFAULT 0, checked REAL NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS archive_expiry ON files(state, expires);
                CREATE INDEX IF NOT EXISTS archive_oldest ON files(state, kind, end);
                CREATE INDEX IF NOT EXISTS archive_work ON files(state, mode, retry, end);
                CREATE INDEX IF NOT EXISTS archive_unknown ON files(state, checked);
                CREATE INDEX IF NOT EXISTS archive_registration ON files(state, mode, end);
                CREATE TABLE IF NOT EXISTS totals (id INTEGER PRIMARY KEY CHECK(id=1), bytes INTEGER NOT NULL);
                INSERT OR IGNORE INTO totals VALUES(1, 0);
                CREATE TRIGGER IF NOT EXISTS archive_insert AFTER INSERT ON files
                    BEGIN UPDATE totals SET bytes=bytes+new.size WHERE id=1; END;
                CREATE TRIGGER IF NOT EXISTS archive_update AFTER UPDATE OF size ON files
                    BEGIN UPDATE totals SET bytes=bytes+new.size-old.size WHERE id=1; END;
                CREATE TRIGGER IF NOT EXISTS archive_delete AFTER DELETE ON files
                    BEGIN UPDATE totals SET bytes=bytes-old.size WHERE id=1; END;
            ''')
            self._total = db.execute('SELECT bytes FROM totals WHERE id=1').fetchone()[0]

    def _safe(self, path):
        path = Path(path).absolute()
        resolved = path.resolve()
        if path != resolved or not resolved.is_relative_to(self.root / self.mode):
            raise ValueError('Archive paths must be regular owned files below this mode log directory')
        return resolved

    def observe(self, path, size = None):
        """Coalesce active file sizes; called after flush/commit, never per record."""
        return self._observe(path, size)

    def register(self, path, kind, end, size = None, protected = False):
        """Register a flushed file that its writer will never append after end.

        The finite Unix closing time and retention kind survive restarts. Until
        that time the file stays active; afterwards only its unchanged registered
        identity can be sealed. Filename and record formats belong to writers.
        """
        if kind not in _DAYS or type(end) not in (int, float) or not math.isfinite(end):
            raise ValueError('register requires a known kind and a finite closing Unix timestamp')
        return self._observe(path, size, kind, end, bool(protected))

    def _observe(self, path, size, kind = None, end = None, protected = False):
        if self.closed or self._disabled:
            return False
        path = self._safe(path)
        snapshot = None
        with self._lock:
            if len(self._observed) >= 4096 and path not in self._observed:
                self.warning = 'Archive active file observation capacity exceeded; files remain protected'
                return False
            previous = self._observed.get(path)
            if kind is None and previous is not None:
                _, kind, end, protected, snapshot = previous
            if kind is not None:
                try:
                    info = path.stat()
                except FileNotFoundError:
                    return False
                snapshot = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            self._observed[path] = (size, kind, end, protected, snapshot)
        self._wake.set()
        return True

    def forget_active(self, path):
        """Forget a renamed active name; the closed name must then be sealed."""
        return self.observe(path)

    def seal(self, path, kind, end, protected = False):
        if kind not in _DAYS or type(end) not in (int, float) or not math.isfinite(end):
            raise ValueError('seal requires a known kind and a finite last Unix timestamp')
        if self.closed or self._disabled:
            return False
        path = self._safe(path)
        # A pending active size update must never reactivate this closed path.
        with self._lock:
            self._observed.pop(path, None)
        try:
            self._sealed.put_nowait((path, kind, end, bool(protected)))
        except queue.Full:
            self.warning = 'Archive seal queue full; original files are retained for recovery'
            self.observe(path)
            return False
        self._wake.set()
        return True

    def status(self):
        return {'totalBytes': self._total + self._catalogBytes, 'budgetBytes': self.budget, 'warning': self.warning,
                'pending': self._sealed.qsize(), 'running': self.thread is not None and self.thread.is_alive(), 'ready': self._ready}

    def _catalogSize(self):
        database = getattr(self, 'database', None)
        if database is None:
            return 0
        total = 0
        for path in (database, Path(str(database) + '-wal'), Path(str(database) + '-shm')):
            try:
                total += path.stat().st_size
            except FileNotFoundError:
                pass
        return total

    def close(self, timeout_s = 3.0):
        if not self.closed:
            self.closed = True
            self._stop.set()
            self._wake.set()
        if self.thread is None:
            return False
        self.thread.join(timeout_s)
        if self.thread.is_alive():
            self.warning = 'Archive shutdown pending; uncompressed originals remain recoverable'
            return False
        return True

    def _upsert(self, db, path, kind = 'unknown', end = 0, state = 'active', size = None, protected = False,
                snapshot = None):
        try:
            info = path.stat()
        except FileNotFoundError:
            db.execute('DELETE FROM files WHERE path=? AND state IN (?,?,?)',
                       (str(path), 'active', 'registered', 'unknown'))
            return
        if not path.is_file() or path.is_symlink():
            return
        if snapshot is not None and snapshot != (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns):
            return False
        size = info.st_size if size is None else max(info.st_size, int(size))
        field = {'normal': 'retentionDays', 'trace': 'traceRetentionDays', 'abnormal': 'abnormalRetentionDays',
                 'series': 'seriesRetentionDays'}.get(kind)
        days = self.settings.get(field, _DAYS.get(kind, 90))
        if type(days) not in (int, float) or not 0 < days < math.inf:
            raise ValueError('Archive retention days must be finite and positive')
        expires = end + days * 86400 if end else 0
        db.execute('''INSERT INTO files(path,mode,kind,end,expires,state,size,source_size,dev,ino,mtime,source_dev,source_ino)
                      VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET
                      mode=excluded.mode,kind=excluded.kind,end=excluded.end,expires=excluded.expires,
                      state=excluded.state,size=excluded.size,source_size=excluded.source_size,
                      dev=excluded.dev,ino=excluded.ino,mtime=excluded.mtime,
                      source_dev=excluded.source_dev,source_ino=excluded.source_ino,temp=NULL,owner=NULL,claimed=0''',
                   (str(path), self.mode, kind, end, expires, state, size, info.st_size,
                    _storeIdentity(info.st_dev), _storeIdentity(info.st_ino), info.st_mtime_ns,
                    _storeIdentity(info.st_dev), _storeIdentity(info.st_ino)))
        db.execute('UPDATE files SET protected=MAX(protected,?) WHERE path=?', (int(protected), str(path)))
        return True

    def _inventory(self, db):
        """One bounded-memory startup inventory; unknown files are never adopted."""
        today = datetime.date.today().isoformat()
        for mode in ('live', 'research'):
            directory = self.root / mode
            if not directory.exists():
                continue
            for parent, dirs, names in os.walk(directory, followlinks = False):
                dirs[:] = [name for name in dirs if not (Path(parent) / name).is_symlink()]
                for name in names:
                    path = Path(parent) / name
                    try:
                        if path.is_symlink() or not path.is_file():
                            continue
                        stat = path.stat()
                    except FileNotFoundError:
                        # The live writer can rotate between discovery and
                        # stat. Its seal/observe updates provide the new names.
                        continue
                    except OSError as error:
                        self.warning = f'Log inventory skipped {name}: {type(error).__name__}'
                        continue
                    existing = db.execute('SELECT * FROM files WHERE path=?', (str(path),)).fetchone()
                    if existing is None:
                        db.execute('''INSERT OR IGNORE INTO files(path,mode,kind,state,size,source_size,dev,ino,mtime,source_dev,source_ino)
                                  VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
                                   (str(path), mode, 'unknown', 'unknown', stat.st_size, stat.st_size,
                                    _storeIdentity(stat.st_dev), _storeIdentity(stat.st_ino), stat.st_mtime_ns,
                                    _storeIdentity(stat.st_dev), _storeIdentity(stat.st_ino)))
                    elif existing['state'] == 'registered':
                        if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != (
                                _loadIdentity(existing['dev']), _loadIdentity(existing['ino']), existing['size'], existing['mtime']):
                            db.execute('''UPDATE files SET state=?,kind=?,end=0,expires=0,size=?,dev=?,ino=?,mtime=?
                                          WHERE path=? AND state=? AND dev=? AND ino=? AND size=? AND mtime=?''',
                                       ('unknown', 'unknown', stat.st_size, _storeIdentity(stat.st_dev), _storeIdentity(stat.st_ino), stat.st_mtime_ns,
                                        str(path), 'registered', existing['dev'], existing['ino'], existing['size'], existing['mtime']))
                        continue
                    elif existing['state'] not in ('unknown', 'active'):
                        continue
                    else:
                        db.execute('UPDATE files SET size=?,dev=?,ino=?,mtime=? WHERE path=? AND state IN (?,?)',
                                   (stat.st_size, _storeIdentity(stat.st_dev), _storeIdentity(stat.st_ino), stat.st_mtime_ns,
                                    str(path), 'unknown', 'active'))
                    match = _CORE_NAME.fullmatch(name) if path.parent == directory / 'core' else None
                    if mode == self.mode and match and (match[1] < today or match[2] is not None):
                        try:
                            # Legacy files can mix severities. Preserve them for
                            # the longest tier rather than discard old warnings.
                            kind = match[3] or 'abnormal'
                            end = datetime.datetime.combine(datetime.date.fromisoformat(match[1]), datetime.time.max).timestamp()
                            self._upsert(db, path, kind, end, 'sealed')
                        except ValueError:
                            pass
                db.commit()

    def _drain(self, db):
        with self._lock:
            observed, self._observed = self._observed, {}
        db.execute('BEGIN IMMEDIATE')
        for path, (size, kind, end, protected, snapshot) in observed.items():
            existing = db.execute('SELECT * FROM files WHERE path=?', (str(path),)).fetchone()
            if kind is None:
                if existing is not None and existing['state'] == 'registered':
                    kind, end, protected = existing['kind'], existing['end'], existing['protected']
                    # Ordinary observations retain registration only for the
                    # same file while its writer still owns the open period.
                    try:
                        info = path.stat()
                    except FileNotFoundError:
                        self._upsert(db, path, state = 'unknown')
                        continue
                    snapshot = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
                    unchanged = snapshot == (_loadIdentity(existing['dev']), _loadIdentity(existing['ino']), existing['size'], existing['mtime'])
                    if end <= time.time() or snapshot[:2] != (_loadIdentity(existing['dev']), _loadIdentity(existing['ino'])):
                        if not unchanged:
                            self._upsert(db, path, state = 'unknown')
                        continue
            if kind is None:
                self._upsert(db, path, size = size)
            else:
                if existing is not None and existing['state'] not in ('active', 'unknown', 'registered'):
                    continue
                applied = self._upsert(db, path, kind, end, 'registered', size, protected, snapshot)
                if applied is False and (existing is None or existing['state'] in ('active', 'unknown')):
                    self._upsert(db, path, state = 'unknown')
        count = 0
        while count < 256:
            try:
                path, kind, end, protected = self._sealed.get_nowait()
            except queue.Empty:
                break
            self._upsert(db, path, kind, end, 'sealed', protected = protected)
            count += 1
        db.commit()

    def _sealRegistered(self, db):
        """Honor writer supplied closing times without interpreting file names."""
        # Hold the catalog write lock from selection through transition. A
        # second Archive must not replace this registration between those steps.
        db.execute('BEGIN IMMEDIATE')
        rows = db.execute('SELECT * FROM files WHERE state=? AND mode=? AND end<=? ORDER BY end LIMIT 128',
                          ('registered', self.mode, time.time())).fetchall()
        for row in rows:
            path = Path(row['path'])
            if self._same(path, row):
                db.execute('UPDATE files SET state=? WHERE path=? AND state=?',
                           ('sealed', str(path), 'registered'))
            else:
                # Changes outside the writer's registered snapshot cannot be
                # trusted as closed. Keep existing evidence protected.
                self._upsert(db, path, state = 'unknown')
        db.commit()

    @staticmethod
    def _same(path, row):
        try:
            info = path.stat()
            return (not path.is_symlink() and
                    (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) ==
                    (_loadIdentity(row['dev']), _loadIdentity(row['ino']), row['size'], row['mtime']))
        except FileNotFoundError:
            return False

    def _recover(self, db):
        # A dead process's claim can be retried immediately. Live processes own
        # their work regardless of its age, so a long file never has two writers.
        rows = db.execute('SELECT * FROM files WHERE state=?', ('working',)).fetchall()
        for row in rows:
            try:
                import psutil
                identity = row['owner'].split(':')
                pid = int(identity[0])
                alive = psutil.pid_exists(pid)
                if alive and len(identity) == 3:
                    alive = psutil.Process(pid).create_time() == float(identity[1])
            except (ValueError, AttributeError):
                alive = False
            except psutil.NoSuchProcess:
                alive = False
            except psutil.AccessDenied:
                alive = True
            if alive:
                continue
            path = Path(row['path'])
            temp = Path(row['temp']) if row['temp'] else None
            destination = Path(str(path) + '.zst')
            if temp and temp.exists() and destination.exists() and self._same(path, row):
                try:
                    tempInfo, outputInfo = temp.stat(), destination.stat()
                except FileNotFoundError:
                    tempInfo = None
                if (tempInfo is not None and (tempInfo.st_dev, tempInfo.st_ino) == (outputInfo.st_dev, outputInfo.st_ino)
                        and self._verify(path, destination) and self._same(path, row)):
                    # Crash after link(), before the catalog commit. The shared
                    # inode proves this is our exclusively created output.
                    db.execute('DELETE FROM files WHERE path=? AND state=?', (str(destination), 'unknown'))
                    db.execute('''UPDATE files SET path=?,state=?,size=?,dev=?,ino=?,mtime=?,owner=NULL
                                  WHERE path=? AND state=?''',
                               (str(destination), 'compressed', outputInfo.st_size, _storeIdentity(outputInfo.st_dev),
                                _storeIdentity(outputInfo.st_ino), outputInfo.st_mtime_ns, str(path), 'working'))
                    db.commit()
                    _syncDirectory(destination.parent)
                    path.unlink(missing_ok = True)
                    _syncDirectory(destination.parent)
                    temp.unlink(missing_ok = True)
                    db.execute('DELETE FROM files WHERE path=? AND state=?', (str(temp), 'unknown'))
                    db.execute('UPDATE files SET temp=NULL WHERE path=?', (str(destination),))
                    continue
            if temp and temp.parent == path.parent and temp.name.startswith(path.name + '.archive-'):
                temp.unlink(missing_ok = True)
                db.execute('DELETE FROM files WHERE path=? AND state=?', (str(temp), 'unknown'))
            if self._same(path, row):
                db.execute('UPDATE files SET state=?,owner=NULL,temp=NULL,claimed=0 WHERE path=? AND state=?',
                           ('sealed', str(path), 'working'))
            else:
                # A published output is only adopted by verifying it against
                # its original below. Unknown orphan outputs stay protected.
                db.execute('UPDATE files SET state=?,owner=NULL,temp=NULL WHERE path=? AND state=?',
                           ('unknown', str(path), 'working'))
        # Crash after a verified catalog commit but before source/temp removal.
        # Inspect only indexed candidates and only remove byte-verified copies.
        for row in db.execute('SELECT * FROM files WHERE state=?', ('compressed',)).fetchall():
            destination = Path(row['path'])
            original = Path(str(destination)[:-4])
            if destination.exists() and row['temp']:
                temp = Path(row['temp'])
                if temp.exists() and temp.parent == destination.parent:
                    try:
                        a, b = temp.stat(), destination.stat()
                    except FileNotFoundError:
                        a = None
                    if a is not None and (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
                        temp.unlink(missing_ok = True)
                        db.execute('DELETE FROM files WHERE path=? AND state=?', (str(temp), 'unknown'))
                db.execute('UPDATE files SET temp=NULL WHERE path=?', (str(destination),))
            source = db.execute('SELECT * FROM files WHERE path=? AND state=?', (str(original), 'unknown')).fetchone()
            if source and (_loadIdentity(source['dev']), _loadIdentity(source['ino']), source['size']) == (
                    _loadIdentity(row['source_dev']), _loadIdentity(row['source_ino']), row['source_size']):
                if self._same(destination, row) and self._verify(original, destination) and self._same(original, source):
                    _syncDirectory(destination.parent)
                    original.unlink(missing_ok = True)
                    _syncDirectory(destination.parent)
                    db.execute('DELETE FROM files WHERE path=? AND state=?', (str(original), 'unknown'))
        db.commit()

    @staticmethod
    def _verify(source, compressed):
        import zstandard
        def digest(stream):
            value, length = hashlib.sha256(), 0
            while block := stream.read(_CHUNK):
                value.update(block)
                length += len(block)
            return length, value.digest()
        try:
            with source.open('rb') as original:
                expected = digest(original)
            with compressed.open('rb') as raw, zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                return expected == digest(reader)
        except (OSError, zstandard.ZstdError):
            return False

    def _compress(self, db, row):
        import zstandard
        path = Path(row['path'])
        if not self._same(path, row):
            db.execute('UPDATE files SET state=? WHERE path=? AND state=?', ('unknown', str(path), 'sealed'))
            db.commit()
            return
        destination = Path(str(path) + '.zst')
        if destination.exists():
            if (path.parent.parent.name == 'diagnostics' and path.parent.parent == self.root / self.mode / 'diagnostics'
                    and _DIAGNOSTIC_RUN.fullmatch(path.parent.name)
                    and _DIAGNOSTIC_NAME.fullmatch(path.name)):
                archived = db.execute('SELECT * FROM files WHERE path=? AND state=?',
                                      (str(destination), 'compressed')).fetchone()
                if archived is not None and self._same(destination, archived):
                    if (_signature(path) != _signature(destination) and self._same(path, row)
                            and self._same(destination, archived)):
                        # A historical diagnostic writer reused a compressed
                        # name. Both are valid, different evidence. Keep the
                        # archive row/identity/retention intact and leave this
                        # sealed source to its existing retention, not retries.
                        with db:
                            db.execute('UPDATE files SET retry=MAX(retry,expires+1) WHERE path=? AND state=?',
                                       (str(path), 'sealed'))
                        return
            self.warning = 'Archive destination already exists; both copies remain protected: ' + path.name
            with db:
                db.execute('UPDATE files SET retry=? WHERE path=? AND state=?',
                           (time.time() + 3600, str(path), 'sealed'))
            return
        temp = Path(str(path) + '.archive-' + uuid.uuid4().hex + '.tmp')
        with db:
            claimed = db.execute('UPDATE files SET state=?,owner=?,temp=?,claimed=? WHERE path=? AND state=?',
                                 ('working', self.owner, str(temp), time.time(), str(path), 'sealed')).rowcount
        if not claimed:
            return
        published = False
        try:
            digest, length = hashlib.sha256(), 0
            started = time.monotonic()
            rate = self.settings.get('archiveRate_MB_s', 8)
            if type(rate) not in (int, float) or not 0 < rate < math.inf:
                raise ValueError('archiveRate_MB_s must be finite and positive')
            with path.open('rb') as source, temp.open('xb') as output:
                compressor = zstandard.ZstdCompressor(level = 1, threads = 0, write_checksum = True)
                with compressor.stream_writer(output, closefd = False) as sink:
                    while block := source.read(_CHUNK):
                        digest.update(block)
                        length += len(block)
                        sink.write(block)
                        delay = length / (rate * 1024 * 1024) - (time.monotonic() - started)
                        if delay > 0 and self._stop.wait(delay):
                            raise InterruptedError('Archive compression stopped for shutdown')
                output.flush()
                os.fsync(output.fileno())
            verified, verifiedLength = hashlib.sha256(), 0
            with temp.open('rb') as raw:
                with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                    while block := reader.read(_CHUNK):
                        verified.update(block)
                        verifiedLength += len(block)
            if length != verifiedLength or digest.digest() != verified.digest():
                raise OSError('zstd verification did not match the original bytes')
            if not self._same(path, row):
                raise OSError('sealed source changed during compression')
            # Hold the shared catalog transaction only for publication/deletion,
            # not compression or verification. link() never overwrites a file.
            db.execute('BEGIN IMMEDIATE')
            current = db.execute('SELECT state,owner FROM files WHERE path=?', (str(path),)).fetchone()
            if not current or current['state'] != 'working' or current['owner'] != self.owner:
                db.rollback()
                return
            if not self._same(path, row):
                raise OSError('sealed source changed before publication')
            os.link(temp, destination)
            published = True
            _syncDirectory(destination.parent)
            info = destination.stat()
            db.execute('''UPDATE files SET path=?,state=?,size=?,dev=?,ino=?,mtime=?,owner=NULL,claimed=0
                          WHERE path=? AND owner=?''',
                       (str(destination), 'compressed', info.st_size, _storeIdentity(info.st_dev), _storeIdentity(info.st_ino),
                        info.st_mtime_ns, str(path), self.owner))
            # Commit the recoverable verified catalog entry before removal.
            db.commit()
            if self._same(path, row):
                path.unlink(missing_ok = True)
                _syncDirectory(destination.parent)
        except BaseException:
            db.rollback()
            with db:
                db.execute('UPDATE files SET state=?,owner=NULL,temp=NULL,claimed=0 WHERE path=? AND owner=?',
                           ('sealed', str(path), self.owner))
            raise
        finally:
            temp.unlink(missing_ok = True)
            with db:
                db.execute('UPDATE files SET temp=NULL WHERE path=? AND state=?', (str(destination), 'compressed'))
            if published and path.exists():
                # Deletion failure is safe; account for the extra protected copy.
                with db:
                    self._upsert(db, path, state = 'unknown')

    def _remove(self, db, row):
        path = Path(row['path'])
        if not self._same(path, row):
            if path.exists():
                self._upsert(db, path, state = 'unknown')
            else:
                db.execute('DELETE FROM files WHERE path=?', (str(path),))
            return False
        path.unlink()
        db.execute('DELETE FROM files WHERE path=?', (str(path),))
        return True

    def _maintain(self, db):
        # The indexed query limits each pass. No active, unknown or working row
        # is eligible. Normal evidence is evicted before trace/90 day evidence.
        now = time.time()
        db.execute('BEGIN IMMEDIATE')
        try:
            # Refresh a small indexed page of already known unmanaged files.
            # This discovers byte deltas/deletions without directory traversal.
            if now >= self._nextUnknown:
                for row in db.execute('SELECT * FROM files WHERE state=? ORDER BY checked LIMIT 128', ('unknown',)).fetchall():
                    path = Path(row['path'])
                    try:
                        info = path.stat()
                        db.execute('UPDATE files SET size=?,checked=? WHERE path=? AND state=?',
                                   (info.st_size, now, str(path), 'unknown'))
                    except FileNotFoundError:
                        db.execute('DELETE FROM files WHERE path=? AND state=?', (str(path), 'unknown'))
                    except OSError as error:
                        self.warning = f'Log inventory skipped {path.name}: {type(error).__name__}'
                        db.execute('UPDATE files SET checked=? WHERE path=? AND state=?', (now, str(path), 'unknown'))
                self._nextUnknown = now + 3600
            expired = db.execute('SELECT * FROM files WHERE state IN (?,?) AND expires<? ORDER BY expires LIMIT 128',
                                 ('sealed', 'compressed', now)).fetchall()
            for row in expired:
                self._remove(db, row)
            self._catalogBytes = self._catalogSize()
            total = db.execute('SELECT bytes FROM totals WHERE id=1').fetchone()[0] + self._catalogBytes
            for kind in ('trace', 'normal', 'series', 'abnormal'):
                if total <= self.budget:
                    break
                rows = db.execute('SELECT * FROM files WHERE state IN (?,?) AND kind=? AND protected=0 ORDER BY end LIMIT 128',
                                  ('sealed', 'compressed', kind)).fetchall()
                for row in rows:
                    if total <= self.budget:
                        break
                    if self._remove(db, row):
                        total -= row['size']
            db.commit()
            self._total = total - self._catalogBytes
            if total > self.budget:
                self.warning = 'Shared log budget exceeded; active or unowned files are protected'
        except BaseException:
            db.rollback()
            raise

    def _run(self):
        db = None
        try:
            db = self._connect()
            self._inventory(db)
            self._recover(db)
            self._ready = True
            nextMaintenance = 0
            while True:
                self._wake.clear()
                self._drain(db)
                self._sealRegistered(db)
                self._total = db.execute('SELECT bytes FROM totals WHERE id=1').fetchone()[0]
                if time.monotonic() >= nextMaintenance:
                    self._maintain(db)
                    nextMaintenance = time.monotonic() + 3600
                if self._total + self._catalogBytes > self.budget:
                    self._maintain(db)
                row = db.execute('SELECT * FROM files WHERE state=? AND mode=? AND retry<=? ORDER BY end LIMIT 1',
                                 ('sealed', self.mode, time.time())).fetchone()
                if row is not None:
                    try:
                        if not self._stop.is_set():
                            self._compress(db, row)
                    except Exception as error:
                        if not self._stop.is_set():
                            self.warning = f'Log archive kept original: {type(error).__name__}: {error}'
                        # A broken codec or destination must not spin or prevent
                        # unrelated closed files from being archived.
                            with db:
                                db.execute('UPDATE files SET retry=? WHERE path=? AND state=?',
                                           (time.time() + 3600, row['path'], 'sealed'))
                    self._maintain(db)
                self._total = db.execute('SELECT bytes FROM totals WHERE id=1').fetchone()[0]
                if self._stop.is_set():
                    self._drain(db)
                    self._sealRegistered(db)
                    self._maintain(db)
                    break
                if row is None:
                    registeredEnd = db.execute('SELECT MIN(end) FROM files WHERE state=? AND mode=?',
                                               ('registered', self.mode)).fetchone()[0]
                    closingDelay = registeredEnd - time.time() if registeredEnd is not None else 3600
                    self._wake.wait(max(0.1, min(3600, nextMaintenance - time.monotonic(), closingDelay)))
                else:
                    # Yield IO/CPU between files; never parallelise compression.
                    self._stop.wait(0.05)
        except Exception as error:
            self._disabled = True
            self.warning = f'Log archive stopped; original files retained: {type(error).__name__}: {error}'
        finally:
            if db is not None:
                db.close()
