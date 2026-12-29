"""Read-only check and private worker for the interactive official Live CLI."""
import argparse
import json
import os
from pathlib import Path
import stat
import sys
import time


class LaunchError(RuntimeError):
    pass


_EVENTS = frozenset((
    'STARTING', 'MASTER_ON', 'MONITOR_HEARTBEAT', 'ENTRY_HOLD', 'SET_CHANGED',
    'COOLDOWN_CHANGED', 'STOP_DEADLINE', 'STOP_EQUITY_FLOOR', 'STOP_VERIFIED_FLAT',
    'EMERGENCY_MASTER_OFF_CONFIRMED', 'UNRESOLVED_RISK_MASTER_OFF_UNCONFIRMED',
    'UNRESOLVED_RISK_POSITIONS_AND_ORDERS_REQUIRE_REVIEW', 'STOPPED',
))


def _require(condition, message):
    if not condition:
        raise LaunchError(message)


def _uid(root):
    path = root / 'sys/data/live/core/tm/.two_symbol_uid'
    # UID is authoritative only in this exact owner-protected local file.
    for parent in (path.parent, *path.parent.parents):
        _require(not parent.is_symlink(), 'Protected UID location contains a symbolic link')
        if parent == root:
            break
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(descriptor)
        _require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
                 and stat.S_IMODE(info.st_mode) == 0o600 and info.st_nlink == 1,
                 'Protected UID requires its current owner and mode 0600')
        raw = os.read(descriptor, 64)
        _require(1 <= len(raw) <= 32 and raw.isdigit() and int(raw) > 0,
                 'Protected UID must contain only positive integer digits')
        return int(raw)
    finally:
        os.close(descriptor)


def _local(root):
    from .control import plan
    from .evidence import snapshot
    uid = _uid(root)
    plan(root)
    evidence = snapshot(root)
    account = evidence['account']
    _require(account is None or account['tradeStatus'] is False,
             'MyAccount Master must already be OFF')
    for symbol, row in evidence['settings'].items():
        if symbol not in ('XRPUSDT', 'RKLBUSDT'):
            _require(row.get('tradeStatus') == 0
                     and row.get('currencyAnalysisCode') in (None, '')
                     and row.get('tradeConfigurationCode') in (None, ''),
                     'MyAccount has an unexpected configured symbol')
    return uid, evidence


def _log(root):
    directory = root / 'logs/live'
    _require(directory.is_dir(), 'Existing live log directory is required')
    for parent in (directory, *directory.parents):
        _require(not parent.is_symlink(), 'Live log location contains a symbolic link')
        if parent == root:
            break
    path = directory / 'two_symbol_monitor.log'
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    info = os.fstat(descriptor)
    if not (stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600 and info.st_nlink == 1):
        os.close(descriptor)
        raise LaunchError('Monitor log requires current ownership and mode 0600')
    return descriptor


def _line(timeout=60):
    import select
    deadline = time.monotonic() + timeout
    buffer = bytearray()
    while len(buffer) < 8192:
        remaining = deadline - time.monotonic()
        _require(remaining > 0, 'Private CLI protocol timed out')
        ready, _, _ = select.select([0], [], [], remaining)
        _require(bool(ready), 'Private CLI protocol timed out')
        value = os.read(0, 1)
        _require(bool(value), 'Private CLI pipe was closed')
        if value == b'\n':
            return bytes(buffer).decode('utf-8')
        buffer.extend(value)
    raise LaunchError('Private CLI message exceeded its size limit')


def _alive():
    import select
    ready, _, _ = select.select([0], [], [], 0)
    # After ACTIVE no further input is allowed; EOF means the owning CLI exited.
    _require(not ready, 'Private CLI pipe closed or sent an unexpected message')


def _sleep(seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        _alive()
        time.sleep(min(.25, max(0, deadline - time.monotonic())))
    _alive()


def _flat(exchange):
    state = exchange.read(orders=True)
    _require(not state['positions'] and state['orders'] == [] and state['equity'] >= 40,
             'Startup requires globally flat exchange, no open orders and at least 40 USDT equity')


def _worker(root):
    import fcntl
    import signal
    from .transport import Client
    from .exchange import Exchange
    from .control import Control
    from .watch import Watch
    from .evidence import EvidenceError
    def interrupted(signum, frame):
        raise LaunchError('CLI worker received a stop signal')
    for stop_signal in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(stop_signal, interrupted)
    _require(stat.S_ISFIFO(os.fstat(0).st_mode) and stat.S_ISFIFO(os.fstat(1).st_mode),
             'The CLI worker requires private input and output pipes')
    lock = os.open(root / 'scripts/live/two_symbol_monitor', os.O_RDONLY | os.O_DIRECTORY)
    client = exchange = control = None
    log = None
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise LaunchError('A two-symbol monitor is already running') from None
        # Duplicate JSON keys are rejected instead of silently choosing one.
        def unique(pairs):
            _require(len(pairs) == len(dict(pairs)), 'Private CLI payload is invalid')
            return dict(pairs)
        payload = json.loads(_line(), object_pairs_hook=unique)
        _require(type(payload) is dict and set(payload) == {'password'}, 'Private CLI payload is invalid')
        password = payload['password']
        _require(type(password) is str and 1 <= len(password.encode('utf-8')) <= 72,
                 'Private CLI password format is invalid')
        payload = None
        uid, evidence = _local(root)
        log = _log(root)

        def output(event):
            message = event if type(event) is str and event in _EVENTS else 'MONITOR_EVENT'
            os.write(log, (time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                           + ' ' + message + '\n').encode('ascii'))
            # The CLI deliberately closes stdin to request STOP while keeping
            # stdout open to receive the OFF/risk confirmation.
            if message not in ('EMERGENCY_MASTER_OFF_CONFIRMED',
                               'UNRESOLVED_RISK_MASTER_OFF_UNCONFIRMED',
                               'UNRESOLVED_RISK_POSITIONS_AND_ORDERS_REQUIRE_REVIEW',
                               'STOP_VERIFIED_FLAT', 'STOPPED'):
                _alive()
            print(message, flush=True)

        client = Client(root)
        client.validate()
        exchange = Exchange(root, uid, password)
        exchange.preflight()
        _flat(exchange)
        again_uid, evidence = _local(root)
        _require(again_uid == uid, 'Protected account UID changed')
        client.validate()
        if evidence['account'] is not None:
            client.verify_account(uid)
        print('READY', flush=True)
        _require(_line() == 'ACTIVE', 'Private CLI activation acknowledgment is required')
        # Registration/activation is performed solely by the official CLI. Its
        # acknowledged result is cross-checked against fresh persisted evidence.
        deadline = time.monotonic() + 60
        while True:
            _alive()
            try:
                again_uid, evidence = _local(root)
            except EvidenceError as error:
                # Registration is saved before its first periodic diagnostic
                # row. Only this precise expected transition is retried.
                if str(error) != 'Stored and diagnostic account registration differs':
                    raise
                _require(time.monotonic() < deadline, 'Activated account diagnostics were not observed')
                _sleep(1)
                continue
            _require(again_uid == uid, 'Protected account UID changed')
            client.validate()
            if evidence['account'] is not None:
                client.verify_account(uid)
                break
            _require(time.monotonic() < deadline, 'Activated account registration was not observed')
            _sleep(1)
        _flat(exchange)
        _alive()
        control = Control(root, client, exchange, password, uid)
        control.wait_hook = _alive
        Watch(control, exchange, sleep=_sleep, output=output).run()
        output('STOPPED')
        return 0
    except BaseException:
        # Master has not been attempted before Watch.run(). Watch owns the
        # emergency OFF after it takes responsibility for trade controls.
        if log is not None:
            try:
                os.write(log, (time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                               + ' STOPPED_ERROR_INSPECT_CORE\n').encode('ascii'))
            except OSError:
                pass
        try:
            print('FAILED_INSPECT_CORE', flush=True)
        except (OSError, ValueError):
            pass
        return 1
    finally:
        for resource in (client, exchange):
            if resource is not None:
                try:
                    resource.close()
                except BaseException:
                    pass
        for descriptor in (log, lock):
            if descriptor is not None:
                os.close(descriptor)


def main():
    parser = argparse.ArgumentParser(description='Read-only check; real starts are owned by the interactive Live CLI')
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument('--check', action='store_true', help='Read-only local readiness check (default)')
    choices.add_argument('--cli-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'src'))
    _require(sys.platform.startswith('linux'), 'This launcher requires the server Linux runtime')
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if args.cli_worker:
        return _worker(root)
    _local(root)
    print('Read-only local check passed; activation is unverified. Use the interactive Live CLI to authorize real trading.')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except LaunchError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print('Launch interrupted. Inspect Core status before retrying.', file=sys.stderr)
        raise SystemExit(1)
    except Exception:
        print('Readiness or startup failed. No automatic retry; inspect local prerequisites and Core status.', file=sys.stderr)
        raise SystemExit(1)
