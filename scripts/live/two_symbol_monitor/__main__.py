"""Read-only local check and explicitly launched independent supervision."""
import argparse
import os
from pathlib import Path
import stat
import sys
import time


class LaunchError(RuntimeError):
    pass


_EVENTS = frozenset((
    'STARTING', 'MONITOR_STARTED', 'MONITOR_HEARTBEAT', 'ENTRY_HOLD', 'SET_CHANGED',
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


def _password():
    import getpass
    import warnings
    _require(sys.stdin.isatty() and sys.stderr.isatty(),
             'Independent supervision requires an interactive terminal')
    # getpass must fail rather than fall back to echoed input.
    with warnings.catch_warnings():
        warnings.simplefilter('error', getpass.GetPassWarning)
        password = getpass.getpass('MyAccount password: ')
    _require(type(password) is str and 1 <= len(password.encode('utf-8')) <= 72,
             'Password format is invalid')
    return password


def _run(root):
    import fcntl
    import signal
    from .transport import Client
    from .exchange import Exchange
    from .control import Control
    from .watch import Watch

    def interrupted(signum, frame):
        raise LaunchError('Independent monitor received a stop signal')

    for stop_signal in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(stop_signal, interrupted)
    lock = os.open(root / 'scripts/live/two_symbol_monitor', os.O_RDONLY | os.O_DIRECTORY)
    client = exchange = None
    log = None
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise LaunchError('A two-symbol monitor is already running') from None
        uid, _ = _local(root)
        password = _password()
        log = _log(root)

        def output(event):
            message = event if type(event) is str and event in _EVENTS else 'MONITOR_EVENT'
            os.write(log, (time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                           + ' ' + message + '\n').encode('ascii'))
            print(message, flush=True)

        client = Client(root)
        client.verify_account(uid)
        client.call('verifyPassword', localID='MyAccount', password=password)
        exchange = Exchange(root, uid, password)
        exchange.preflight()
        again_uid, _ = _local(root)
        _require(again_uid == uid, 'Protected account UID changed')
        client.verify_account(uid)
        control = Control(root, client, exchange, password, uid)
        Watch(control, exchange, output=output).run()
        output('STOPPED')
        return 0
    except BaseException:
        # Watch arms only after verifying the user's existing running TS01.
        # Startup failures therefore never change any account's trade state.
        if log is not None:
            try:
                os.write(log, (time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                               + ' STOPPED_ERROR_INSPECT_CORE\n').encode('ascii'))
            except OSError:
                pass
        print('FAILED_INSPECT_CORE', file=sys.stderr, flush=True)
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
    parser = argparse.ArgumentParser(description='Read-only local check or explicit independent supervision of manually started TS01')
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument('--check', action='store_true', help='Read-only local readiness check (default)')
    choices.add_argument('--run', action='store_true', help='Supervise manually activated and enabled TS01 using terminal password input')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'src'))
    _require(sys.platform.startswith('linux'), 'This launcher requires the server Linux runtime')
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if args.run:
        return _run(root)
    _local(root)
    print('Read-only local check passed; activation and running TS01 are unverified. Start them manually before explicit --run.')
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
