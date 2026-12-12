"""One independently hosted log console per running core, controlled without sockets."""
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
from multiprocessing import shared_memory
from pathlib import Path

from .viewer import LEVELS, SLOT_SIZE, readSlot, writeSlot


class LogViewerManager:
    def __init__(self, pathProject, programID, config = None):
        if programID not in ('live-core', 'research-core'):
            raise ValueError('Log viewer requires live-core or research-core')
        config = config or {}
        self.directory = Path(pathProject) / 'logs' / programID.split('-')[0] / 'core'
        self.programID = programID
        self.interval = config.get('refreshInterval_ms', 100) / 1000
        self.initialLines = config.get('initialLines', 200)
        if type(self.initialLines) is not int or not 1 <= self.initialLines <= 5000:
            raise ValueError('LogViewer.initialLines must be an integer between 1 and 5000')
        if not 0.02 <= self.interval <= 10:
            raise ValueError('LogViewer.refreshInterval_ms must be between 20 and 10000')
        self._state = self._defaults()
        self._memory = None
        self._process = None
        self._token = None
        self._started = 0
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._thread = None
        self._message = 'Log viewer is closed.'

    def _defaults(self):
        return {'process': 'ALL', 'level': 'DEBUG', 'search': '',
                'lines': self.initialLines, 'paused': False, 'clear': 0}

    def _arguments(self):
        return [sys.executable, '-B', str(Path(__file__).with_name('viewer.py')),
                '--directory', str(self.directory), '--lines', str(self.initialLines),
                '--interval', str(self.interval)]

    def _terminal(self, arguments):
        if os.name == 'nt':
            return arguments, {'creationflags': subprocess.CREATE_NEW_CONSOLE}
        if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            return None, {}
        for terminal, flags in (('x-terminal-emulator', ['-e']),
                                 ('gnome-terminal', ['--wait', '--']),
                                 ('konsole', ['--nofork', '-e']), ('xterm', ['-e'])):
            executable = shutil.which(terminal)
            if executable:
                return [executable, *flags, *arguments], {}
        return None, {}

    def _publish(self):
        if self._memory is not None:
            writeSlot(self._memory.buf, 0, dict(self._state, token = self._token,
                                               heartbeat = time.monotonic(), closing = False))

    def _release(self):
        memory, self._memory = self._memory, None
        if memory is not None:
            try:
                memory.close()
            finally:
                try:
                    memory.unlink()
                except FileNotFoundError:
                    pass
        self._process = None

    def _check(self):
        if self._memory is None:
            return False
        status = readSlot(self._memory.buf, 1)
        now = time.monotonic()
        exited = self._process is not None and self._process.poll() is not None
        dead = os.name == 'nt' and exited
        valid = status is not None and status.get('token') == self._token
        # Some Linux terminal launchers hand off to a daemon before Python starts.
        if valid:
            dead = dead or status.get('closed', False) or now - status.get('heartbeat', 0) > 8
        elif now - self._started > 8:
            dead = True
        if dead:
            self._release()
            self._message = 'Log viewer closed or failed to start; use logs open to reopen it.'
            return False
        return True

    def _heartbeat(self, wake, token):
        while not wake.wait(0.5):
            with self._lock:
                if token != self._token or not self._check():
                    return
                self._publish()

    def _open(self):
        if self._check():
            return 'Log viewer is already open; controls apply to the existing window.'
        arguments, options = self._terminal(self._arguments())
        if arguments is None:
            manual = shlex.join(self._arguments())
            return ('No graphical terminal is available. Run this read-only viewer in another terminal: '
                    + manual)
        self._memory = shared_memory.SharedMemory(create = True, size = SLOT_SIZE * 2)
        # Clear only applies to the previous window; a new viewer starts at history.
        self._state['clear'] = 0
        self._token = secrets.token_hex(32)
        self._started = time.monotonic()
        self._publish()
        arguments += ['--shared-memory', self._memory.name, '--token', self._token]
        try:
            self._process = subprocess.Popen(arguments, **options)
        except OSError as error:
            self._release()
            return 'Cannot open log viewer: ' + str(error)
        self._wake = threading.Event()
        self._thread = threading.Thread(target = self._heartbeat, args = (self._wake, self._token),
                                        name = 'LogViewer-control', daemon = True)
        self._thread.start()
        self._message = 'Log viewer launch requested.'
        return self._message

    def command(self, action, **options):
        with self._lock:
            if action == 'open':
                if options:
                    self.command('filter', **options)
                return self._open()
            if action == 'close':
                return self.close()
            if action == 'status':
                opened = self._check()
                return ('Log viewer ' + ('open' if opened else 'closed')
                        + (' (paused)' if self._state['paused'] else '')
                        + f"; process={self._state['process']}, level={self._state['level']}, "
                        + f"search={self._state['search']!r}, lines={self._state['lines']}."
                        + ('' if opened else ' ' + self._message))
            if action == 'filter':
                unknown = set(options) - {'process', 'level', 'search', 'lines'}
                if unknown:
                    raise ValueError('Unknown log filter: ' + ', '.join(sorted(unknown)))
                updates = options.copy()
                if 'process' in updates:
                    value = updates['process']
                    if not isinstance(value, str) or not value.strip() or len(value) > 128:
                        raise ValueError('Log process must be ALL or a process name (maximum 128 characters)')
                    updates['process'] = value.strip().upper()
                if 'level' in updates:
                    value = str(updates['level']).upper()
                    if value not in LEVELS:
                        raise ValueError('Log level must be DEBUG, INFO, WARNING, ERROR or CRITICAL')
                    updates['level'] = value
                if 'search' in updates and (not isinstance(updates['search'], str)
                                             or len(updates['search']) > 4096):
                    raise ValueError('Log search must be a string of at most 4096 characters')
                if 'lines' in updates and (type(updates['lines']) is not int
                                            or not 1 <= updates['lines'] <= 5000):
                    raise ValueError('Log lines must be an integer between 1 and 5000')
                self._state.update(updates)
            elif action == 'clear':
                self._state['clear'] += 1
            elif action in ('pause', 'resume'):
                self._state['paused'] = action == 'pause'
            elif action == 'reset':
                clearCounter = self._state['clear']
                self._state = self._defaults()
                self._state['clear'] = clearCounter
            else:
                raise ValueError('Unknown log viewer action: ' + str(action))
            self._publish()
            return 'Log viewer controls updated.'

    def close(self):
        with self._lock:
            self._wake.set()
            if self._memory is not None:
                writeSlot(self._memory.buf, 0, dict(self._state, token = self._token,
                                                   heartbeat = time.monotonic(), closing = True))
                self._release()
            self._message = 'Log viewer is closed.'
            return self._message
