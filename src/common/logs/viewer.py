"""Read-only, bounded JSON-lines log console. Does not import application code."""
import argparse
import ctypes
import hashlib
import json
import os
import re
import sys
import time
from collections import deque
from datetime import date
from pathlib import Path

try:
    from common.logs.archive import open_binary, paths_for, source_stat
except ModuleNotFoundError:  # Also launched directly as a standalone console.
    from archive import open_binary, paths_for, source_stat


LEVELS = {'TRACE': 5, 'DEBUG': 10, 'INFO': 20, 'WARNING': 30, 'ERROR': 40, 'CRITICAL': 50}
SLOT_SIZE = 32768
_ESCAPE = re.compile(r'\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-_])')
_SGR = re.compile(r'\x1b\[[0-9;:]*m\Z')
CONTROL_INTERVAL = 0.1
HEARTBEAT_TIMEOUT = 8


def sanitizeStyled(text):
    """Preserve SGR colors and line layout, remove terminal commands/control bytes."""
    def plain(value):
        return ''.join(char for char in value
                       if char in '\n\t' or (ord(char) >= 32 and not 127 <= ord(char) <= 159))
    result, cursor = [], 0
    for match in _ESCAPE.finditer(text):
        result.append(plain(text[cursor:match.start()]))
        if _SGR.fullmatch(match[0]):
            result.append(match[0])
        cursor = match.end()
    result.append(plain(text[cursor:]))
    return ''.join(result)


def readSlot(buffer, slot):
    start = slot * SLOT_SIZE
    snapshot = bytes(buffer[start:start + SLOT_SIZE])
    length = int.from_bytes(snapshot[:4], 'little')
    if not 0 < length <= SLOT_SIZE - 36:
        return None
    payload = snapshot[36:36 + length]
    if hashlib.sha256(payload).digest() != snapshot[4:36]:
        return None
    try:
        return json.loads(payload.decode('utf-8'))
    except (ValueError, UnicodeError):
        return None


def writeSlot(buffer, slot, value):
    payload = json.dumps(value, ensure_ascii = False).encode('utf-8')
    if len(payload) > SLOT_SIZE - 36:
        raise ValueError('Log viewer control state exceeds its bounded channel')
    start = slot * SLOT_SIZE
    buffer[start:start + 4] = b'\0' * 4
    buffer[start + 36:start + 36 + len(payload)] = payload
    buffer[start + 4:start + 36] = hashlib.sha256(payload).digest()
    buffer[start:start + 4] = len(payload).to_bytes(4, 'little')


def _openRead(path):
    if path.suffix in ('.zst', '.gz') or not path.exists():
        return open_binary(path)
    if os.name != 'nt':
        return path.open('rb')
    # Ordinary Python opens can block Windows rename/delete during rotation.
    import msvcrt
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error = True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    handle = create(str(path), 0x80000000, 0x1 | 0x2 | 0x4, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle(handle)
        raise
    return os.fdopen(descriptor, 'rb')


class LogTail:
    """Short-lived file handles, rotation cursor and bounded complete-record history."""
    def __init__(self, directory, historyLimit = 5000, maxHistoryBytes = 8 * 1024 * 1024,
                 clock = date.today, opener = _openRead, tier = 'normal'):
        self.directory = Path(directory)
        self.records = deque()
        self.historyLimit = historyLimit
        self.maxHistoryBytes = maxHistoryBytes
        self.clock = clock
        self.opener = opener
        self.path = None
        self.identity = None
        self.offset = 0
        self.fragment = b''
        self.discarding = False
        self.historyBytes = 0
        self.error = ''
        self.revision = 0
        self.tier = '' if tier == 'normal' else '.' + tier

    def _currentPath(self):
        return self.directory / (self.clock().isoformat() + self.tier + '.log')

    def _stat(self, path):
        info = source_stat(path)
        return info, (info.st_dev, info.st_ino)

    def _consume(self, data):
        data = self.fragment + data
        lines = data.split(b'\n')
        self.fragment = lines.pop()
        for line in lines:
            if self.discarding:
                self.discarding = False
                continue
            if len(line) > 1024 * 1024:
                continue
            try:
                record = json.loads(line.decode('utf-8'))
            except (ValueError, UnicodeError):
                continue
            if not isinstance(record, dict) or not isinstance(record.get('message'), str):
                continue
            size = len(line)
            self.records.append((record, size))
            if (len(self.records) > 1 and isinstance(record.get('writerOrder'), int)
                    and self.records[-2][0].get('writerStarted') == record.get('writerStarted')
                    and self.records[-2][0].get('writerOrder', 0) > record['writerOrder']):
                self.records = deque(sorted(self.records, key = lambda item: (
                    item[0].get('writerStarted', 0), item[0].get('writerOrder', 0))))
            self.historyBytes += size
            while len(self.records) > self.historyLimit or self.historyBytes > self.maxHistoryBytes:
                _, oldSize = self.records.popleft()
                self.historyBytes -= oldSize
            self.revision += 1
        if len(self.fragment) > 1024 * 1024:
            self.fragment = b''
            self.discarding = True

    def _read(self, path, budget = 1024 * 1024):
        with self.opener(path) as stream:
            stream.seek(self.offset)
            data = stream.read(budget)
            self.offset = stream.tell()
        self._consume(data)
        return len(data)

    def _rotationPaths(self, target):
        firstDay, lastDay = self.path.name[:10], target.name[:10]
        ordered = []
        for path in paths_for(self.directory, '*.log'):
            match = re.fullmatch(r'(\d{4}-\d{2}-\d{2})(?:\.(\d+))?' + re.escape(self.tier) + r'\.log(?:\.(?:zst|gz))?', path.name)
            if match and firstDay <= match[1] <= lastDay:
                # Size archives precede the active file of the same date.
                ordered.append(((match[1], int(match[2]) if match[2] else float('inf')), path))
        return [path for _, path in sorted(ordered)]

    def poll(self):
        target = self._currentPath()
        try:
            info, identity = self._stat(target)
            if self.path is None:
                self.path, self.identity = target, identity
                self.offset = max(0, info.st_size - 4 * 1024 * 1024)
                self.discarding = self.offset > 0
            elif target != self.path or identity != self.identity:
                # Follow every intervening archive in numeric sequence. A writer
                # can rotate several times between two viewer refreshes.
                candidates = self._rotationPaths(target)
                found, budget = False, 1024 * 1024
                for previous in candidates:
                    try:
                        oldInfo, oldIdentity = self._stat(previous)
                        if oldIdentity == self.identity:
                            found = True
                        elif found:
                            self.path = self.directory / (previous.name[:10] + self.tier + '.log')
                            self.identity = oldIdentity
                            self.offset, self.fragment, self.discarding = 0, b'', False
                        else:
                            continue
                        budget -= self._read(previous, budget)
                        if self.offset < oldInfo.st_size or budget <= 0:
                            return
                    except FileNotFoundError:
                        continue
                if found:
                    self.error = ''
                    return
                self.path, self.identity = target, identity
                self.offset, self.fragment, self.discarding = 0, b'', False
            elif info.st_size < self.offset:
                self.offset, self.fragment, self.discarding = 0, b'', False
            self._read(target)
            self.error = ''
        except FileNotFoundError:
            # Midnight's file may not exist until the next record is written.
            if self.path is not None and self.path != target:
                try:
                    self._read(self.path)
                except OSError:
                    pass
            self.error = 'Waiting for log file: ' + str(target)
        except OSError as error:
            self.error = 'Cannot read log file: ' + str(error)

    def clear(self):
        self.records.clear()
        self.historyBytes = 0
        self.fragment = b''
        self.revision += 1
        target = self._currentPath()
        try:
            info, self.identity = self._stat(target)
            self.path, self.offset = target, info.st_size
            self.discarding = False
            if self.offset:
                with self.opener(target) as stream:
                    stream.seek(-1, 2)
                    self.discarding = stream.read(1) != b'\n'
        except FileNotFoundError:
            self.path, self.identity, self.offset = target, None, 0
            self.discarding = False

    def caughtUp(self):
        try:
            info, identity = self._stat(self._currentPath())
            return identity == self.identity and self.offset >= info.st_size
        except FileNotFoundError:
            return True
        except OSError:
            return False

    def visible(self, state, identities = False):
        process = state.get('process', 'ALL').upper()
        threshold = LEVELS[state.get('level', 'DEBUG')]
        search = state.get('search', '').casefold()
        result = []
        for record, _ in self.records:
            actual = str(record.get('process', '')).upper()
            if process != 'ALL' and actual != process:
                if process not in ('ANALYZER', 'SIMULATOR') or not actual.startswith(process) or not actual[len(process):].isdigit():
                    continue
            if LEVELS.get(str(record.get('level', 'INFO')).upper(), 20) < threshold:
                continue
            if search and search not in record['message'].casefold():
                continue
            result.append(record)
        rendered, active = [], ''
        for record in result[-state.get('lines', 200):]:
            styled = record.get('styled', record['message'])
            text = sanitizeStyled(styled if isinstance(styled, str) else record['message'])
            prefix = record.get('stylePrefix', '')
            prefix = sanitizeStyled(prefix) if isinstance(prefix, str) else ''
            if prefix != active:
                text = ('\x1b[0m' if active else '') + prefix + text
            after = record.get('styleAfter', '')
            active = sanitizeStyled(after) if isinstance(after, str) else ''
            rendered.append((id(record), text) if identities else text)
        if rendered and active:
            if identities:
                identity, text = rendered[-1]
                rendered[-1] = (identity, text + '\x1b[0m')
            else:
                rendered[-1] += '\x1b[0m'
        return rendered


class TierLogTail(LogTail):
    """Merge the three retention streams into one bounded viewer history."""
    def __init__(self, directory):
        super().__init__(directory)
        self.tails = [LogTail(directory, tier = tier) for tier in ('normal', 'trace', 'abnormal')]
        self._revisions = None

    def poll(self):
        for tail in self.tails:
            tail.poll()
        revisions = tuple(tail.revision for tail in self.tails)
        if revisions != self._revisions:
            records = sorted((item for tail in self.tails for item in tail.records),
                             key = lambda item: (item[0].get('writerStarted', 0), item[0].get('writerOrder', 0),
                                                 str(item[0].get('timestamp', ''))))
            self.records = deque(records[-self.historyLimit:])
            self.historyBytes = sum(size for _, size in self.records)
            while self.records and self.historyBytes > self.maxHistoryBytes:
                self.historyBytes -= self.records.popleft()[1]
            self._revisions = revisions
            self.revision += 1
        self.error = '; '.join(tail.error for tail in self.tails
                               if tail.error and not tail.error.startswith('Waiting for log file:'))

    def clear(self):
        for tail in self.tails:
            tail.clear()
        self.records.clear()
        self.historyBytes = 0
        self.revision += 1

    def caughtUp(self):
        return all(tail.caughtUp() for tail in self.tails)


def _attachMemory(name):
    from multiprocessing import shared_memory
    try:
        return shared_memory.SharedMemory(name = name, track = False)
    except TypeError:  # Python 3.12: only the creating core owns POSIX unlink.
        memory = shared_memory.SharedMemory(name = name)
        if os.name != 'nt':
            from multiprocessing import resource_tracker
            resource_tracker.unregister(memory._name, 'shared_memory')
        return memory


def runViewer(directory, memory = None, token = None, initialLines = 200, interval = 0.1):
    state = {'process': 'ALL', 'level': 'DEBUG', 'search': '', 'lines': initialLines,
             'paused': False, 'clear': 0}
    tail = TierLogTail(directory)
    previous, clearCounter, previousKey = None, 0, None
    nextRefresh, controlKey = 0, None
    closingAt, finalRenderedAt, finalDrained = None, None, False
    if os.name == 'nt':
        # Enable virtual-terminal SGR on the newly created console only.
        kernel = ctypes.windll.kernel32
        from ctypes import wintypes
        kernel.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel.GetStdHandle.restype = wintypes.HANDLE
        kernel.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        handle = kernel.GetStdHandle(-11)
        mode = wintypes.DWORD()
        if kernel.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel.SetConsoleMode(handle, mode.value | 4)
    try:
        while True:
            if memory is not None:
                command = readSlot(memory.buf, 0)
                if command is not None:
                    if command.get('token') != token:
                        break
                    if command.get('closing'):
                        if not command.get('final'):
                            break
                        if closingAt is None:
                            closingAt = time.monotonic()
                    if time.monotonic() - command.get('heartbeat', 0) > HEARTBEAT_TIMEOUT:
                        break
                    state = command
                writeSlot(memory.buf, 1, {'token': token, 'pid': os.getpid(),
                                          'heartbeat': time.monotonic(), 'error': tail.error})
            now = time.monotonic()
            controls = tuple(state.get(key) for key in ('process', 'level', 'search', 'lines', 'paused', 'clear'))
            if closingAt is None and now < nextRefresh and controls == controlKey:
                time.sleep(min(CONTROL_INTERVAL, nextRefresh - now))
                continue
            controlKey = controls
            nextRefresh = now + interval
            if state['clear'] != clearCounter:
                tail.clear()
                clearCounter = state['clear']
                sys.stdout.write('\x1b[2J\x1b[H')
                sys.stdout.flush()
                previous = None
            # Continue collecting into bounded history while display is paused.
            tail.poll()
            key = (tail.revision, tail.error, state['process'], state['level'], state['search'],
                   state['lines'], clearCounter, state.get('paused'))
            if not state.get('paused') and key != previousKey:
                visible = tail.visible(state, identities = True)
                screen = (visible, tail.error, clearCounter)
                if screen != previous:
                    append = None
                    if previous is not None and not tail.error and not previous[1] and previousKey is not None and previousKey[2:] == key[2:]:
                        old = previous[0]
                        if not old:
                            append = visible
                        elif visible:
                            starts = [index for index, item in enumerate(old) if item[0] == visible[0][0]]
                            if starts:
                                overlap = old[starts[0]:]
                                if visible[:len(overlap)] == overlap:
                                    append = visible[len(overlap):]
                    if append is None:
                        sys.stdout.write('\x1b[2J\x1b[H')
                    for _, text in visible if append is None else append:
                        sys.stdout.write(text)
                    if tail.error:
                        sys.stdout.write('\n[Log viewer] ' + tail.error + '\n')
                    sys.stdout.flush()
                    previous = screen
                previousKey = key
            if closingAt is not None:
                finalDrained = tail.caughtUp()
                if finalDrained and finalRenderedAt is None:
                    finalRenderedAt = time.monotonic()
                if ((finalRenderedAt is not None and time.monotonic() - finalRenderedAt >= 1)
                        or time.monotonic() - closingAt >= 2):
                    break
            time.sleep(min(interval, CONTROL_INTERVAL))
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        if memory is not None:
            try:
                writeSlot(memory.buf, 1, {'token': token, 'closed': True,
                                          'finalDrained': finalDrained,
                                          'heartbeat': time.monotonic()})
            finally:
                memory.close()


def main():
    parser = argparse.ArgumentParser(description='Read-only ATM core log viewer; Ctrl+C closes this window.')
    parser.add_argument('--directory', required = True)
    parser.add_argument('--shared-memory')
    parser.add_argument('--token')
    parser.add_argument('--lines', type = int, default = 200)
    parser.add_argument('--interval', type = float, default = 0.1)
    args = parser.parse_args()
    if not 1 <= args.lines <= 5000 or not 0.02 <= args.interval <= 10:
        parser.error('lines must be 1..5000 and interval must be 0.02..10 seconds')
    if bool(args.shared_memory) != bool(args.token):
        parser.error('--shared-memory and --token must be supplied together')
    runViewer(args.directory, _attachMemory(args.shared_memory) if args.shared_memory else None,
              args.token, args.lines, args.interval)


if __name__ == '__main__':
    main()
