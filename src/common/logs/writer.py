"""MAIN-owned bounded queue and rotating UTF-8 JSONL writer."""
import datetime
import json
import multiprocessing
from pathlib import Path
import queue
import sys
import threading
import time

from common.logs.logger import configureProducer, flushProducer, sanitize, sanitizeStyled


class LogWriter:
    def __init__(self, logQueue, directory, maxBytes = 100 * 1024 * 1024,
                 retentionDays = 30, flushInterval_s = 1.0):
        self.queue = logQueue
        self.directory = Path(directory)
        self.maxBytes = maxBytes
        self.retentionDays = retentionDays
        self.flushInterval_s = flushInterval_s
        self.file = None
        self.date = None
        self.size = 0
        self.failure = None
        self.warning = None
        self.stop = threading.Event()
        self.thread = None
        self.drained = False

    def _prune(self, today):
        cutoff = today - datetime.timedelta(days = self.retentionDays)
        for path in self.directory.glob('*.log'):
            try:
                fileDate = datetime.date.fromisoformat(path.name[:10])
            except ValueError:
                continue
            # Do not remove files unrelated to this writer's naming scheme.
            suffix = path.name[10:-4]
            if suffix and not (suffix.startswith('.') and suffix[1:].isdigit()):
                continue
            if fileDate < cutoff:
                try:
                    path.unlink()
                except OSError as error:
                    self.warning = sanitize(f'Unable to prune {path.name}: {error}')

    def _open(self, day):
        if self.file is not None:
            self.file.close()
        self.directory.mkdir(parents = True, exist_ok = True)
        self._prune(datetime.date.fromisoformat(day))
        path = self.directory / f'{day}.log'
        self.file = path.open('a', encoding = 'utf-8', newline = '\n')
        self.date = day
        self.size = path.stat().st_size

    def write(self, record):
        day = datetime.datetime.now().date().isoformat()
        if self.date != day:
            self._open(day)
        record = dict(record)
        styled = record.get('styled')
        stylePrefix = record.get('stylePrefix')
        styleAfter = record.get('styleAfter')
        record = sanitize(record)
        if styled is not None:
            record['styled'] = sanitizeStyled(styled)
        if stylePrefix is not None:
            record['stylePrefix'] = sanitizeStyled(stylePrefix)
        if styleAfter is not None:
            record['styleAfter'] = sanitizeStyled(styleAfter)
        line = json.dumps(record, ensure_ascii = False, default = str) + '\n'
        length = len(line.encode('utf-8'))
        if self.size and self.size + length > self.maxBytes:
            self.file.close()
            self.file = None
            path = self.directory / f'{day}.log'
            sequence = 1
            while (self.directory / f'{day}.{sequence}.log').exists():
                sequence += 1
            try:
                path.rename(self.directory / f'{day}.{sequence}.log')
            except OSError as error:
                # A viewer can briefly hold the active file open on Windows.
                # Keep logging and report the size limit violation to MAIN.
                self.warning = sanitize(f'Unable to rotate {path.name}: {error}')
            self._open(day)
        self.file.write(line)
        self.size += length

    def start(self):
        # Open synchronously so an unwritable log location fails before startup.
        self._open(datetime.datetime.now().date().isoformat())
        self.thread = threading.Thread(target = self.run, name = 'CoreLogWriter', daemon = True)
        self.thread.start()

    def run(self):
        lastFlush = time.monotonic()
        try:
            while True:
                try:
                    record = self.queue.get(timeout = min(0.1, self.flushInterval_s))
                except queue.Empty:
                    if self.stop.is_set():
                        break
                else:
                    if record is None:
                        self.drained = True
                        break
                    self.write(record)
                if time.monotonic() - lastFlush >= self.flushInterval_s:
                    self.file.flush()
                    lastFlush = time.monotonic()
        except BaseException as error:
            self.failure = sanitize(f'{type(error).__name__}: {error}')
        finally:
            if self.file is not None:
                try:
                    self.file.close()
                except Exception as error:
                    self.failure = sanitize(f'{type(error).__name__}: {error}')


class CoreLogRuntime:
    def __init__(self, programPath, core, settings = None):
        settings = settings or {}
        self.settings = settings
        context = multiprocessing.get_context('spawn')
        self.queue = context.Queue(maxsize = max(1, int(settings.get('queueSize', 10000))))
        self.dropped = context.Value('Q', 0)
        core = core.removesuffix('-core')
        if core not in ('live', 'research'):
            raise ValueError('Unknown core log directory')
        self.directory = Path(programPath) / 'logs' / core / 'core'
        self.writer = LogWriter(self.queue, self.directory,
                                maxBytes = max(1024, int(float(settings.get('maxFileSize_MB', 100)) * 1024 * 1024)),
                                retentionDays = max(1, int(settings.get('retentionDays', 30))),
                                flushInterval_s = max(0.05, float(settings.get('flushInterval_s', 1.0))))
        self.stdout = sys.stdout
        self.stderr = sys.stderr
        self.console = sys.__stdout__ or sys.stdout
        self.lastDropped = 0
        self.lastDropReport = 0.0
        self.reportedFailure = None
        self.reportedWarning = None
        self.closed = False
        self.shutdownComplete = False

    def start(self):
        self.writer.start()
        configureProducer(self.queue, 'MAIN', self.dropped, self.settings.get('level', 'INFO'))
        return self

    def consoleMessage(self, message):
        self.console.write(str(sanitize(message)) + '\n')
        self.console.flush()

    def processDiagnostics(self, notify = None, force = False):
        notify = notify or self.consoleMessage
        lock = self.dropped.get_lock()
        if lock.acquire(False):
            try:
                count = self.dropped.value
            finally:
                lock.release()
            now = time.monotonic()
            if count != self.lastDropped and (force or self.lastDropped == 0
                                              or now - getattr(self, 'lastDropReport', 0.0) >= 5.0):
                notify(f'Log queue full or unavailable: {count - self.lastDropped} records dropped ({count} total).')
                self.lastDropped = count
                self.lastDropReport = now
        if self.writer.failure and self.writer.failure != self.reportedFailure:
            notify(f'Core log writer failed: {self.writer.failure}')
            self.reportedFailure = self.writer.failure
        if self.writer.warning and self.writer.warning != self.reportedWarning:
            notify(f'Core log maintenance warning: {self.writer.warning}')
            self.reportedWarning = self.writer.warning

    def shutdown(self, timeout_s = 3.0):
        if self.closed:
            return self.shutdownComplete
        self.closed = True
        try:
            flushProducer()
            deadline = time.monotonic() + timeout_s
            try:
                # Children have completed their feeder joins before this point.
                self.queue.put(None, timeout = max(0, min(1.0, deadline - time.monotonic())))
            except (queue.Full, OSError, ValueError):
                self.writer.stop.set()
                self.consoleMessage('Unable to queue log shutdown; final records may be missing.')
            if self.writer.thread is not None:
                self.writer.thread.join(max(0, deadline - time.monotonic()))
                if self.writer.thread.is_alive():
                    self.consoleMessage('Log shutdown timed out; some final records may be missing.')
            self.processDiagnostics(force = True)
            self.shutdownComplete = (self.writer.thread is None or not self.writer.thread.is_alive())
            if self.shutdownComplete and self.writer.thread is not None and not self.writer.drained:
                self.consoleMessage('Log writer stopped before its final drain completed; some final records may be missing.')
            return self.shutdownComplete
        finally:
            sys.stdout, sys.stderr = self.stdout, self.stderr
            self.queue.cancel_join_thread()
            self.queue.close()
