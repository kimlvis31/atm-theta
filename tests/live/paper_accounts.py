"""Offline account evidence and reusable protected local account storage.

Importing this module performs no I/O. Retired live provisioning and history-switch entrypoints have been removed. No exchange credentials are accepted.
"""
import ctypes
from contextlib import closing
import json
import math
import os
from pathlib import Path
import random
import secrets
import sqlite3
import stat
import time


ACCOUNT_IDS = ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')
TRADE_CODES = ('PAPER_T01', 'PAPER_T02', 'PAPER_T03')
VIRTUAL_BALANCE = 100000.0
SEED = 20261215
_ROOT = Path(__file__).resolve().parents[2]


class PaperSafetyError(RuntimeError):
    """An unproven paper-only condition prevents further mutation."""


class PaperCallError(PaperSafetyError):
    """Safe operation context; deliberately excludes transport error text/params."""
    def __init__(self, function_id, outcome):
        self.safe_diagnostics = {
            'paper_stage': 'paper_diagnostic' if function_id == 'getLiveDiagnosticStatus' else 'paper_virtual_mutation',
            'paper_function': function_id,
            'paper_outcome': outcome,
            'paper_mutation': function_id != 'getLiveDiagnosticStatus'}
        super().__init__('Paper IPC ' + outcome + ': ' + function_id)


def _symbols(symbols):
    values = tuple(symbols)
    if (len(values) != 50 or len(set(values)) != 50 or
        any(type(value) is not str or not value.isascii() or not value.isalnum() or
            value != value.upper() or not value.endswith('USDT') for value in values)):
        raise PaperSafetyError('Exactly 50 distinct uppercase USDT symbols are required')
    return values


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _database(repository_root):
    return Path(repository_root) / 'sys/data/live/core/tm/atmTheta_accounts.db'


def _read_database(repository_root, include_evidence = False, symbol_evidence = None, *, allow_mixed_read_only = False):
    """Read a consistent SQLite snapshot without creating a missing database."""
    path = _database(repository_root).resolve()
    if not path.is_file():
        raise PaperSafetyError('Account database is missing; restart safety cannot be proven')
    try:
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri = True, timeout = 5)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute('PRAGMA query_only=ON')
            connection.execute('BEGIN')
            if type(allow_mixed_read_only) is not bool:
                raise PaperSafetyError('Mixed account observation requires an explicit boolean flag')
            if allow_mixed_read_only:
                identities = connection.execute('SELECT localID,accountType FROM accountDescriptions').fetchall()
                ids = [row['localID'] for row in identities]
                if (len(ids) != len(set(ids)) or any(type(identity) is not str for identity in ids) or
                    any(row['localID'] in ACCOUNT_IDS and row['accountType'] != 'VIRTUAL' for row in identities) or
                    any(row['localID'] == 'ATM_PAPER_04' and row['accountType'] != 'VIRTUAL' for row in identities) or
                    any(row['localID'] not in (*ACCOUNT_IDS, 'ATM_PAPER_04') and (row['accountType'] != 'ACTUAL' or
                        row['localID'].casefold() in {name.casefold() for name in (*ACCOUNT_IDS, 'ATM_PAPER_04')}) for row in identities) or
                    any(name not in ids for name in ACCOUNT_IDS)):
                    raise PaperSafetyError('Mixed account observation identities are invalid')
                if 'ATM_PAPER_04' in ids:
                    # Read UID only for the exact, already type-validated virtual 04.
                    fourth = connection.execute(
                        'SELECT localID,accountType,buid FROM accountDescriptions '
                        'WHERE localID = ? COLLATE BINARY', ('ATM_PAPER_04',)).fetchall()
                    if (len(fourth) != 1 or fourth[0]['localID'] != 'ATM_PAPER_04' or
                            fourth[0]['accountType'] != 'VIRTUAL' or fourth[0]['buid'] is not None):
                        raise PaperSafetyError('Fourth virtual observation account identity is invalid')
                # Only the three named virtual rows supply storage data below.
                rows = connection.execute(
                    'SELECT localID, accountType, buid, assetsTableName, positionsTableName, '
                    'tradeLogsTableName FROM accountDescriptions WHERE localID IN (?,?,?)', ACCOUNT_IDS).fetchall()
            else:
                rows = connection.execute(
                    'SELECT localID, accountType, buid, assetsTableName, positionsTableName, '
                    'tradeLogsTableName FROM accountDescriptions').fetchall()
            identifiers = [row['localID'] for row in rows]
            if len(identifiers) != len(set(identifiers)):
                raise PaperSafetyError('Duplicate stored account identities')
            result = []
            for row in rows:
                local_id = row['localID']
                if local_id not in ACCOUNT_IDS or row['accountType'] != 'VIRTUAL' or row['buid'] is not None:
                    raise PaperSafetyError('Account database contains an account outside the isolated paper test')
                expected = {'assetsTableName': 'aat_' + local_id,
                            'positionsTableName': 'apt_' + local_id,
                            'tradeLogsTableName': 'atlt_' + local_id}
                if any(row[key] != name for key, name in expected.items()):
                    raise PaperSafetyError('Unexpected paper account storage mapping')
                # Identifiers are exact constants above; never interpolate user input.
                positions = [dict(value) for value in connection.execute(
                    'SELECT symbol, tradeStatus, quantity, currencyAnalysisCode, tradeConfigurationCode '
                    'FROM "' + expected['positionsTableName'] + '"')]
                if any(value['tradeStatus'] not in (0, 1) or not _number(value['quantity'])
                       for value in positions):
                    raise PaperSafetyError('Stored paper position state is malformed')
                item = {'id': local_id, 'virtual': True, 'positions': positions}
                if include_evidence:
                    item['assets'] = [dict(value) for value in connection.execute(
                        'SELECT asset,crossWalletBalance,allocationRatio FROM "' + expected['assetsTableName'] + '"')]
                    count = connection.execute('SELECT COUNT(*) FROM "' + expected['tradeLogsTableName'] + '"').fetchone()[0]
                    logs = connection.execute('SELECT id,tradeLog FROM "' + expected['tradeLogsTableName'] +
                                              '" ORDER BY id DESC LIMIT 200').fetchall()
                    item['storedTradeLogCount'] = count
                    item['recentTradeLogs'] = [_fill_evidence(value[0], json.loads(value[1])) for value in logs]
                    if symbol_evidence is not None:
                        candidates = connection.execute(
                            'SELECT id,tradeLog FROM "' + expected['tradeLogsTableName'] +
                            '" WHERE id IN (SELECT id FROM "' + expected['tradeLogsTableName'] +
                            '" ORDER BY id DESC LIMIT ?) ORDER BY id DESC', (10000,)).fetchall()
                        matching = []
                        for value in candidates:
                            log = json.loads(value['tradeLog'])
                            if isinstance(log, dict) and log.get('positionSymbol') == symbol_evidence:
                                matching.append(_fill_evidence(value['id'], log))
                                if len(matching) == 200:
                                    break
                        item['selectedSymbolTradeLogs'] = {
                            'symbol': symbol_evidence, 'recentIdWindow': 10000,
                            'logs': matching}
                result.append(item)
            return {'result': True, 'accounts': result, 'databaseReadOnly': True}
    except PaperSafetyError:
        raise
    except Exception:
        raise PaperSafetyError('Read-only account database verification failed') from None


def preflight_accounts(repository_root = _ROOT, symbols = ()):
    """Restart guard: never start a core with unknown or real stored accounts."""
    state = _read_database(repository_root)
    selected = set(symbols)
    for account in state['accounts']:
        for position in account['positions']:
            if position['tradeStatus'] and (not selected or position['symbol'] not in selected):
                raise PaperSafetyError('Stored enabled paper position is outside the selected test symbols')
            if position['tradeStatus'] and (position['currencyAnalysisCode'] != 'PAPER_' + position['symbol'] or
                                            position['tradeConfigurationCode'] != TRADE_CODES[ACCOUNT_IDS.index(account['id'])]):
                raise PaperSafetyError('Stored enabled paper position has an unexpected configuration')
    return state


def _fill_evidence(index, log):
    """Unknown balance changes are not counted as execution proof."""
    if not isinstance(log, dict):
        raise PaperSafetyError('Stored trade log is malformed')
    known = (log.get('logicSource') not in (None, 'UNKNOWN') and
             log.get('side') in ('BUY', 'SELL') and type(log.get('requestComplete')) is bool and
             _number(log.get('quantity')) and log['quantity'] > 0 and
             _number(log.get('price')) and log['price'] > 0 and
             _number(log.get('timestamp')) and log['timestamp'] > 0)
    fields = ('timestamp', 'positionSymbol', 'logicSource', 'requestComplete', 'side', 'quantity',
              'price', 'profit', 'tradingFee', 'totalQuantity', 'walletBalance')
    return {'logIndex': index, 'confirmedExecution': known, **{key: log.get(key) for key in fields}}


def _expected_positions(index, symbols):
    rng = random.Random(SEED + index)
    weights = [rng.uniform(0.8, 1.2) for symbol in symbols]
    total = sum(weights)
    ratios = [weight / total for weight in weights]
    return {symbol: ('PAPER_' + symbol, TRADE_CODES[index], ratio,
                     min(2000.0, VIRTUAL_BALANCE * ratio))
            for symbol, ratio in zip(symbols, ratios)}


def _position_matches(position, expected):
    return isinstance(position, dict) and tuple(position.get(key) for key in
        ('currencyAnalysisCode', 'tradeConfigurationCode', 'assumedRatio', 'maxAllocatedBalance')) == expected


def _account_prepared(account, expected, enabled = False):
    positions = account.get('positions', {})
    return (set(positions) == set(expected) and account['assets']['USDT']['allocationRatio'] == 1.0 and
            all(_position_matches(positions[symbol], values) and positions[symbol].get('tradable') is True and
                (not enabled or positions[symbol].get('tradeStatus') is True)
                for symbol, values in expected.items()))


def _dpapi(data, decrypt = False):
    """Protect secrets for this Windows user; no portable/plaintext fallback."""
    if os.name != 'nt':
        raise PaperSafetyError('Windows DPAPI is required for paper account passwords')
    from ctypes import wintypes
    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]
    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = Blob(len(data), buffer)
    output = Blob()
    crypt = ctypes.WinDLL('crypt32', use_last_error = True)
    kernel = ctypes.WinDLL('kernel32', use_last_error = True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    if decrypt:
        function = crypt.CryptUnprotectData
        function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                             ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
        args = (ctypes.byref(source), None, None, None, None, 1, ctypes.byref(output))
    else:
        function = crypt.CryptProtectData
        function.argtypes = [ctypes.POINTER(Blob), wintypes.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p,
                             ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
        args = (ctypes.byref(source), 'ATM isolated virtual test', None, None, None, 1, ctypes.byref(output))
    function.restype = wintypes.BOOL
    if not function(*args):
        raise PaperSafetyError('Windows DPAPI protection operation failed')
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        kernel.LocalFree(output.data)


class _ProtectedFile:
    """DPAPI on Windows; owner-only authenticated encrypted storage on Linux."""
    def __init__(self, path):
        self.path = Path(path)
        self.key_path = None
        if os.name == 'posix':
            directory = self.path.parent.stat()
            if directory.st_uid != os.getuid() or directory.st_mode & 0o022:
                raise PaperSafetyError('Protected log directory must be owned and writable only by this user')
            if self.path.exists() or self.path.is_symlink():
                raise PaperSafetyError('Windows protected artifact exists; explicit migration review required')
            self.path = self.path.with_suffix('.fernet')
            self.key_path = self.path.with_suffix('.key')
        elif os.name != 'nt':
            raise PaperSafetyError('Unsupported protected storage platform')

    def _open(self, path, flags):
        descriptor = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            info = os.fstat(descriptor)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
                    stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1):
                raise PaperSafetyError('Protected artifact must be a private regular file owned by this user')
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise

    def _cipher(self, create = False):
        from cryptography.fernet import Fernet
        try:
            descriptor = self._open(self.key_path, os.O_RDONLY)
        except FileNotFoundError:
            if not create or self.path.exists() or self.path.is_symlink():
                raise PaperSafetyError('Existing encrypted artifact requires its original private key') from None
            key = Fernet.generate_key()
            descriptor = self._open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(key)
                stream.flush()
                os.fsync(stream.fileno())
            return Fernet(key)
        with os.fdopen(descriptor, 'rb') as stream:
            return Fernet(stream.read())

    def read(self):
        if self.key_path is None:
            return _dpapi(self.path.read_bytes(), decrypt = True) if self.path.exists() else None
        try:
            descriptor = self._open(self.path, os.O_RDONLY)
        except FileNotFoundError:
            return None
        with os.fdopen(descriptor, 'rb') as stream:
            protected = stream.read()
        return self._cipher().decrypt(protected)

    def write(self, data):
        if self.key_path is None:
            protected = _dpapi(data)
            stream = self.path.open('wb')
        else:
            protected = self._cipher(create = True).encrypt(data)
            try:
                descriptor = self._open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            except FileExistsError:
                descriptor = self._open(self.path, os.O_WRONLY)
            stream = os.fdopen(descriptor, 'wb')
        with stream:
            stream.write(protected)
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
        if self.key_path is not None:
            descriptor = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)


class _Vault:
    def __init__(self, log_dir, symbols):
        directory = Path(log_dir).resolve()
        if not directory.is_dir():
            raise PaperSafetyError('An existing authorized log directory is required')
        try:
            self.storage = _ProtectedFile(directory / 'paper_accounts.dpapi')
            self.path = self.storage.path
            protected = self.storage.read()
            self.state = json.loads(protected) if protected is not None else {
                'version': 1, 'symbols': list(symbols), 'seed': SEED, 'accounts': {}}
        except Exception:
            raise PaperSafetyError('Paper password vault cannot be read by this user') from None
        if (self.state.get('version') != 1 or self.state.get('symbols') != list(symbols) or
            self.state.get('seed') != SEED or not isinstance(self.state.get('accounts'), dict) or
            any(key not in ACCOUNT_IDS for key in self.state['accounts'])):
            raise PaperSafetyError('Paper password vault belongs to a different test selection')

    def save(self):
        # Durable authorized encrypted storage; no temporary or plaintext files.
        try:
            self.storage.write(json.dumps(self.state).encode('utf-8'))
        except Exception:
            raise PaperSafetyError('Paper password vault could not be durably saved') from None


def trade_configurations():
    """Three existing strategies with deterministic valid parameter variation."""
    rng = random.Random(SEED)
    common = {'isolated': False, 'direction': 'BOTH', 'orderOffset': 0.0002,
              'fullStopLossImmediate': 0.04, 'fullStopLossClose': 0.025, 'postStopLossReentry': True}
    return {
        'PAPER_T01': dict(common, leverage = 3, orderType = 'MARKET', strategyType = 'tef', strategyParams = {},
                         teff_functionType = 'MMACDDEFAULT', teff_functionParams =
                         [round(rng.uniform(0.6, 1.4), 4), 1.4, 0.0, 0.9, 0.95, 0.75]),
        'PAPER_T02': dict(common, leverage = 4, orderType = 'ADAPTIVE', strategyType = 'tef', strategyParams = {},
                         teff_functionType = 'SPDDEFAULT', teff_functionParams = [0.0, 0.9, 0.025, 0.0, 0.95, 0.03]),
        'PAPER_T03': dict(common, leverage = 2, orderType = 'MARKET', strategyType = 'example_momentum',
                         strategyParams = {'threshold': 0.0005, 'quantity': 1000000.0})}
