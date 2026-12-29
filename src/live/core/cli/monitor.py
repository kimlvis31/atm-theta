"""Explicit terminal launch of the independent two-symbol user monitor."""
import json
import os
from pathlib import Path
import queue
import re
import stat
import subprocess
import sys
import threading

from live.core.cli.aaf import readAAF


_EVENTS = frozenset((
    'STARTING', 'MASTER_ON', 'MONITOR_HEARTBEAT', 'ENTRY_HOLD', 'SET_CHANGED',
    'COOLDOWN_CHANGED', 'STOP_DEADLINE', 'STOP_EQUITY_FLOOR', 'STOP_VERIFIED_FLAT',
    'EMERGENCY_MASTER_OFF_CONFIRMED', 'UNRESOLVED_RISK_MASTER_OFF_UNCONFIRMED',
    'UNRESOLVED_RISK_POSITIONS_AND_ORDERS_REQUIRE_REVIEW', 'STOPPED', 'FAILED_INSPECT_CORE'))
_WARNING = ('REAL trading: MyAccount will trade XRPUSDT and RKLBUSDT with a 10 USDT cap each at 1x. '
            'Equity below 40 USDT or the 12-day deadline stops trading and attempts verified managed-position liquidation. '
            'Use account stop-two-symbol for early OFF only; residual positions need your inspection. '
            'Do not use Ctrl+D while running: it shuts down Core and may prevent confirmed emergency OFF.')


def _read_uid(root):
    path = Path(root) / 'sys/data/live/core/tm/.two_symbol_uid'
    before = os.lstat(path)
    if (not stat.S_ISREG(before.st_mode) or stat.S_IMODE(before.st_mode) != 0o600 or
            getattr(before, 'st_file_attributes', 0) & 0x400 or before.st_size > 19 or
            (hasattr(os, 'getuid') and before.st_uid != os.getuid())):
        raise ValueError('Protected monitor UID metadata is unavailable')
    with path.open('r', encoding='ascii') as stream:
        opened = os.fstat(stream.fileno())
        text = stream.read(20)
    after = os.lstat(path)
    if ((before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino) or
            (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) !=
            (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size) or
            re.fullmatch(r'[1-9][0-9]{0,18}', text) is None):
        raise ValueError('Protected monitor UID metadata is invalid')
    uid = int(text)
    if not 1 <= uid <= 2**63 - 1:
        raise ValueError('Protected monitor UID metadata is invalid')
    return uid


def _account_state(result):
    if (type(result) is not dict or result.get('result') is not True or
            type(result.get('items')) is not list):
        raise ValueError('Account status is unavailable')
    rows = result['items']
    if not rows:
        return 'absent'
    if (len(rows) != 1 or type(rows[0]) is not dict or rows[0].get('id') != 'MyAccount' or
            rows[0].get('virtual') is not False or rows[0].get('tradeStatus') is not False or
            rows[0].get('status') not in ('INACTIVE', 'ACTIVE')):
        raise ValueError('Account state is not eligible')
    return 'inactive' if rows[0]['status'] == 'INACTIVE' else 'active'


class MonitorLaunch:
    """MAIN-thread IPC callbacks with a background child-stdout reader only."""
    def __init__(self, console):
        self.console = console
        self.child = None
        self.reserved = False
        self.phase = None
        self.deadline = None
        self._password = None
        self._messages = queue.Queue(maxsize=128)
        self._reader_fault = threading.Event()
        self._stopping = False
        self._confirmed_off = False
        self._lock = threading.RLock()

    @property
    def active(self):
        return self.reserved or self.child is not None and self.child.poll() is None

    async def prompt(self, ask, submit):
        if self.active:
            self.console.notify('Two-symbol monitor launch is already pending or running.')
            return
        if not (self.console.input and self.console.output and self.console.input.isatty() and self.console.output.isatty()):
            self.console.notify('Two-symbol launch requires the interactive terminal and a private password prompt.')
            return
        self.reserved = True
        self.phase = 'prompting'
        self.console.notify(_WARNING)
        password = None
        try:
            password = await ask('MyAccount password (hidden): ', secret=True)
            if type(password) is not str or not 1 <= len(password.encode('utf-8')) <= 72:
                raise ValueError()
            if not submit(password):
                self.reserved = False
        except (KeyboardInterrupt, EOFError):
            self.reserved = False
            self.console.notify('Two-symbol launch canceled; no worker was started.')
        except Exception:
            self.reserved = False
            self.console.notify('Two-symbol password input rejected; no worker was started.')
        finally:
            password = None

    def start(self, password):
        with self._lock:
            self._start(password)

    def _start(self, password):
        if self.phase == 'stopping' and not self.reserved:
            return
        if self.child is not None and self.child.poll() is None:
            self.console.notify('Two-symbol monitor is already running; no second worker was started.')
            return
        try:
            if type(password) is not str or not 1 <= len(password.encode('utf-8')) <= 72:
                raise ValueError()
            if self.console._closed.is_set() or self.console._shutdownRequested.is_set():
                raise ValueError()
            self.reserved = True
            self.phase = 'ready'
            self._password = password
            self._stopping = False
            self._confirmed_off = False
            self._messages = queue.Queue(maxsize=128)
            self._reader_fault.clear()
            self.child = subprocess.Popen(
                [sys.executable, '-B', '-m', 'scripts.live.two_symbol_monitor', '--cli-worker'],
                cwd=str(self.console.pathProject), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding='utf-8', bufsize=1)
            self.child.stdin.write(json.dumps({'password': password}) + '\n')
            self.child.stdin.flush()
            self.deadline = self.console.clock() + 60
            threading.Thread(target=self._read, args=(self.child, self._messages),
                             name='two-symbol-monitor-output', daemon=True).start()
            self.console.notify('Two-symbol worker started; awaiting verified readiness before activation.')
        except Exception:
            self._fail()
        finally:
            password = None

    def _read(self, child, messages):
        try:
            while True:
                line = child.stdout.readline(1025)
                if not line:
                    messages.put_nowait(None)
                    return
                if len(line) > 1024 or not line.endswith('\n'):
                    self._reader_fault.set()
                    return
                messages.put_nowait(line.rstrip('\r\n'))
        except Exception:
            self._reader_fault.set()

    def _fail(self):
        self._password = None
        self.phase = 'failed'
        self.deadline = None
        self.console.notify('Two-symbol launch or status is uncertain. No automatic retry; inspect Core and residual positions.')
        self.stop()

    def stop(self):
        with self._lock:
            self._stop()

    def _stop(self):
        self._password = None
        self._stopping = True
        self.phase = 'stopping'
        self.deadline = None
        if self.child is not None and self.child.stdin is not None:
            try:
                self.child.stdin.close()
            except Exception:
                pass
        if self.child is None or self.child.poll() is not None:
            self.reserved = False
        self.console.notify('Two-symbol stop requested by closing its private input pipe. This requests OFF only; inspect residual positions and wait for confirmation.')

    def cancel(self):
        if self.active:
            self.stop()
            return 'Core shutdown overlaps the monitor stop; confirmed OFF is not guaranteed. Inspect MyAccount and residual positions.'
        self._password = None
        self.reserved = False
        return None

    def _request(self, function, params, callback):
        if self._stopping or self.console._closed.is_set() or self.console._shutdownRequested.is_set():
            return
        if not self.console.request('Two-symbol activation verification', function, params, callback,
                                    sensitive=True, quiet=True):
            self._fail()

    def _before_activation(self, result):
        if self.phase != 'before' or self._stopping:
            return
        try:
            state = _account_state(result)
            if state not in ('absent', 'inactive'):
                raise ValueError()
            uid = _read_uid(self.console.pathProject)
            params = {'localID': 'MyAccount', 'password': self._password,
                      **readAAF(self.console.pathProject, 'MyAccount')}
            if state == 'absent':
                params['uid'] = uid
            self._password = None
            self.phase = 'activating'
            self._request('activateAccountAAF', params, self._activated)
        except Exception:
            self._fail()

    def _activated(self, result):
        if self.phase != 'activating' or self._stopping:
            return
        self._password = None
        if (type(result) is not dict or set(result) != {'result', 'failType'} or
                result.get('result') is not True or result.get('failType') is not None):
            self._fail()
            return
        self.phase = 'after'
        self._request('getLiveStatus', {'section': 'account', 'code': 'MyAccount'}, self._after_activation)

    def _after_activation(self, result):
        if self.phase != 'after' or self._stopping:
            return
        try:
            if _account_state(result) != 'active':
                raise ValueError()
            self.child.stdin.write('ACTIVE\n')
            self.child.stdin.flush()
            self.phase = 'running'
            self.deadline = None
            self.console.notify('Two-symbol activation verified ACTIVE with Master OFF; worker configuration may now proceed.')
        except Exception:
            self._fail()

    def process(self, now):
        if self.child is None:
            return
        if self._reader_fault.is_set():
            self._reader_fault.clear()
            self._fail()
        if self.deadline is not None and now >= self.deadline:
            self._fail()
        for _ in range(16):
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                break
            if message is None:
                if not self._confirmed_off:
                    self.console.notify('Two-symbol worker output closed; OFF is unconfirmed. Inspect residual positions.')
                self._password = None
                self.phase = 'exited'
                self.deadline = None
                break
            if message == 'READY' and self.phase == 'ready' and not self._stopping:
                self.phase = 'before'
                self.deadline = now + 60
                self._request('getLiveStatus', {'section': 'account', 'code': 'MyAccount'}, self._before_activation)
            elif message in _EVENTS:
                if message == 'MASTER_ON':
                    self._confirmed_off = False
                if message in ('EMERGENCY_MASTER_OFF_CONFIRMED', 'STOP_VERIFIED_FLAT'):
                    self._confirmed_off = True
                self.console.notify('Two-symbol monitor: ' + message)
                if message == 'FAILED_INSPECT_CORE':
                    self._fail()
            else:
                self._fail()
        if self.child.poll() is not None:
            self._password = None
            self.reserved = False
            self.deadline = None
