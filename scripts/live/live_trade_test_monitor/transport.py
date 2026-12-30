"""Bounded ordinary Live GUI IPC; importing this module performs no I/O.

The current Core routes account activation completion and account PRD to its
local GUI queue. Activation and registration are deliberately not exposed here;
the user must handle those through the existing supported CLI separately.
"""
import ipaddress
import json
import math
from pathlib import Path
import queue
import re
import sqlite3
import time
from contextlib import closing


ACCOUNT = 'MyAccount'
SYMBOLS = frozenset(('XRPUSDT', 'RKLBUSDT'))


class TransportError(RuntimeError):
    """Only fixed, credential-free messages may cross this boundary."""


def _require(condition, message):
    if not condition:
        raise TransportError(message)


def _code(value):
    return type(value) is str and re.fullmatch(r'[A-Za-z0-9_]{1,128}', value) is not None


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _password(value):
    try:
        return type(value) is str and 1 <= len(value.encode('utf-8')) <= 72
    except UnicodeError:
        return False


def account_uid(root, uid=None):
    """Read the unique actual target UID; optionally recheck an existing binding."""
    if uid is not None:
        _require(type(uid) is int and 0 < uid <= 2**63 - 1, 'Invalid protected account UID')
    path = Path(root) / 'sys/data/live/core/tm/atmTheta_accounts.db'
    _require(path.is_file(), 'Account identity database is unavailable')
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro',
                                    uri=True, timeout=5)) as connection:
            connection.execute('PRAGMA query_only=ON')
            connection.execute('PRAGMA trusted_schema=OFF')
            connection.execute('BEGIN')
            rows = connection.execute(
                'SELECT localID,accountType,buid,positionsTableName FROM accountDescriptions').fetchall()
        names = [row[0] for row in rows]
        _require(all(type(name) is str and name for name in names) and
                 len({name.casefold() for name in names}) == len(names),
                 'Stored account identities are duplicated or inconsistent')
        actual_uids = []
        target = None
        for local_id, account_type, stored_uid, table in rows:
            _require(account_type in ('ACTUAL', 'VIRTUAL'), 'Stored account type is invalid')
            if account_type == 'ACTUAL':
                _require(type(stored_uid) is int and 0 < stored_uid <= 2**63 - 1,
                         'A stored actual account UID is invalid')
                actual_uids.append(stored_uid)
            else:
                _require(stored_uid is None, 'A virtual account has an inconsistent UID')
            _require(not (local_id.casefold() == ACCOUNT.casefold() and local_id != ACCOUNT),
                     'The target account identity is ambiguous')
            if uid is not None and stored_uid == uid:
                _require(local_id == ACCOUNT and account_type == 'ACTUAL',
                         'The protected UID belongs to another stored account')
            if local_id == ACCOUNT:
                _require(account_type == 'ACTUAL' and (uid is None or stored_uid == uid) and table == 'apt_' + ACCOUNT,
                         'The target is not the matching protected actual account')
                target = stored_uid
        _require(len(actual_uids) == len(set(actual_uids)), 'Stored actual account UIDs are duplicated')
        return target
    except TransportError:
        raise
    except Exception:
        raise TransportError('Read-only account identity verification failed') from None


class Client:
    """Attach as live-gui/GUI to exactly one local repository Live Core.

    No Core start/stop, credential file writes, remote status impersonation,
    mutation retries, or raw response logging are provided.
    """
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.assistants = []
        self.failed = False
        self.closed = False
        self.uid = None
        self.last_request_completed = None
        try:
            import psutil
            from common.comm import ipc
            from common.program_config import normalizeProgramConfig
            self.psutil = psutil
            candidates = []
            for process in psutil.process_iter():
                try:
                    command = process.cmdline()
                    for argument in command[1:]:
                        if argument.startswith('-'):
                            continue
                        script = Path(argument)
                        if not script.is_absolute():
                            script = Path(process.cwd()) / script
                        if script.resolve() == (self.root / 'src/live/core/main.py').resolve():
                            candidates.append(process)
                        break
                except (psutil.Error, OSError, ValueError):
                    continue
            _require(len(candidates) == 1,
                     'Exactly one repository Live Core MAIN must already be running')
            self.process = candidates[0]
            self.pid = self.process.pid
            self.created = self.process.create_time()
            shared = json.loads((self.root / 'sys/configs/common/system.config').read_text(encoding='utf-8'))
            self.config = normalizeProgramConfig(shared, 'live-gui', shared['IPC']['authKey'])['IPC']
            self.validate()
            queues = {name: queue.Queue() for name in ('MAIN', 'GUI')}
            for name in ('MAIN', 'GUI'):
                assistant = ipc.IPCAssistant(name, queues, programID='live-gui',
                                             socketConfig=self.config, remoteReady=False)
                self.assistants.append(assistant)
            self.main, self.gui = self.assistants
            _require(self.main.startRemote() and self.gui.startRemote(),
                     'Ordinary GUI listener is unavailable; another GUI client may own it')
            self.validate()
        except TransportError:
            self.close()
            raise
        except Exception:
            self.close()
            raise TransportError('Unable to initialize the ordinary local GUI IPC client') from None

    def validate(self):
        try:
            _require(not self.failed and not self.closed and self.process.is_running() and
                     abs(self.process.create_time() - self.created) < .1,
                     'Core identity changed or client stopped; inspect status before continuing')
            host = '127.0.0.1' if self.config['host'] == 'localhost' else self.config['host']
            _require(ipaddress.IPv4Address(host).is_loopback,
                     'Only IPv4 loopback GUI IPC is permitted')
            _require(any(row.status == self.psutil.CONN_LISTEN and row.laddr and
                         row.laddr.port == self.config['ports']['live-core'] and row.laddr.ip == host
                         for row in self.process.net_connections(kind='tcp')),
                     'The repository Core loopback listener identity is unverified')
        except TransportError:
            self.failed = True
            raise
        except Exception:
            self.failed = True
            raise TransportError('Unable to verify the repository Core process and listener') from None

    def pump(self):
        self.validate()
        try:
            for assistant in self.assistants:
                assistant.processFARs()
                assistant.processFARRs()
        except Exception:
            self.failed = True
            raise TransportError('GUI IPC processing failed; inspect status before continuing') from None

    def close(self):
        for assistant in reversed(self.assistants):
            try:
                assistant.terminate()
            except Exception:
                self.failed = True
        self.assistants.clear()
        self.closed = True

    def _account_identity(self, uid):
        """Recheck the bound target through the shared read-only identity reader."""
        _require(type(uid) is int and 0 < uid <= 2**63 - 1, 'Invalid protected account UID')
        return account_uid(self.root, uid) == uid

    def verify_account(self, uid: int) -> bool:
        """Bind only the existing actual MyAccount matching protected metadata."""
        self.validate()
        _require(self._account_identity(uid),
                 'The protected actual account is not registered; use the supported CLI first')
        self.uid = uid
        return True

    def _parameters(self, function, parameters):
        fields = {
            'verifyPassword': {'localID', 'password'},
            'addTradeConfiguration': {'tradeConfigurationCode', 'tradeConfiguration'},
            'updatePositionTraderParams': {'localID', 'password', 'positionSymbol', 'newCurrencyAnalysisCode',
                                           'newTradeConfigurationCode', 'newAssumedRatio', 'newMaxAllocatedBalance'},
            'updatePositionTradeStatus': {'localID', 'password', 'positionSymbol', 'newTradeStatus'},
            'updatePositionReduceOnly': {'localID', 'password', 'positionSymbol', 'newReduceOnly'},
            'setAccountTradeStatus': {'localID', 'password', 'newStatus'},
            'forceClearPosition': {'localID', 'password', 'positionSymbol'},
        }
        _require(type(function) is str and function in fields and set(parameters) == fields[function],
                 'Unsupported ordinary GUI operation or parameter fields')
        if function == 'addTradeConfiguration':
            _require(_code(parameters['tradeConfigurationCode']) and
                     isinstance(parameters['tradeConfiguration'], dict), 'Invalid trade configuration parameters')
            return
        _require(parameters['localID'] == ACCOUNT and _password(parameters['password']),
                 'Operation is outside the protected target account or password format is invalid')
        if 'positionSymbol' in parameters:
            _require(type(parameters['positionSymbol']) is str and parameters['positionSymbol'] in SYMBOLS,
                     'Operation is outside the two permitted symbols')
        for key in ('newTradeStatus', 'newReduceOnly', 'newStatus'):
            if key in parameters:
                _require(type(parameters[key]) is bool, 'Trade control status must be Boolean')
        if function == 'setAccountTradeStatus':
            _require(parameters['newStatus'] is False, 'The monitor cannot enable account trading')
        if function == 'updatePositionTraderParams':
            _require(_code(parameters['newCurrencyAnalysisCode']) and
                     _code(parameters['newTradeConfigurationCode']) and
                     _number(parameters['newAssumedRatio']) and 0 < parameters['newAssumedRatio'] <= 1 and
                     _number(parameters['newMaxAllocatedBalance']) and parameters['newMaxAllocatedBalance'] > 0,
                     'Invalid position trader parameters for the two tracked symbols')

    def call(self, function, **parameters):
        """Send once and accept only a matching, explicit success response."""
        self._parameters(function, parameters)
        self.validate()
        _require(self.uid is not None and self._account_identity(self.uid),
                 'Verify the protected actual account UID before ordinary GUI operations')
        responses = []

        def receive(responder, request_id, function_result):
            if responder != 'live-core/TRADEMANAGER':
                self.failed = True
                responses.append(None)
            else:
                responses.append(function_result)

        try:
            request = self.gui.sendFAR(targetProcess='live-core/TRADEMANAGER', functionID=function,
                                       functionParams=parameters, farrHandler=receive)
            if request is None:
                self.failed = True
                raise TransportError('GUI dispatch outcome is uncertain; no retry')
            deadline = time.monotonic() + self.config['requestTimeout_s'] + 2
            while not responses and time.monotonic() < deadline:
                self.pump()
                time.sleep(.02)
            _require(len(responses) == 1 and isinstance(responses[0], dict) and
                     responses[0].get('result') is True,
                     'GUI operation was rejected or its outcome is uncertain; inspect status, no retry')
            result = responses[0]
            if function != 'addTradeConfiguration':
                _require(result.get('responseOn') == function.upper() and result.get('localID') == ACCOUNT,
                         'GUI response operation or account identity does not match')
            if 'positionSymbol' in parameters:
                _require(result.get('positionSymbol') == parameters['positionSymbol'],
                         'GUI response symbol does not match')
            if function == 'verifyPassword':
                _require(isinstance(result.get('result_detailed'), dict) and
                         result['result_detailed'].get('isPasswordCorrect') is True,
                         'Account password verification failed')
            self.validate()
            self.last_request_completed = time.time()
            # Engine messages can contain arbitrary strings. Return only validated fields.
            safe = {'result': True}
            if function != 'addTradeConfiguration':
                safe.update(responseOn=function.upper(), localID=ACCOUNT)
            if 'positionSymbol' in parameters:
                safe['positionSymbol'] = parameters['positionSymbol']
            if function == 'verifyPassword':
                safe['result_detailed'] = {'isPasswordCorrect': True}
            return safe
        except TransportError:
            self.failed = True
            raise
        except Exception:
            self.failed = True
            raise TransportError('GUI operation failed or its outcome is uncertain; inspect status, no retry') from None
