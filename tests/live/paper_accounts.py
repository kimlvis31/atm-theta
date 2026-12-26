"""Isolated live paper account provisioning and read-only evidence.

Importing this module performs no I/O. Explicit start and history-switch modes
may change the named virtual accounts. No exchange credentials are accepted.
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
            'paper_stage': 'paper_diagnostic' if function_id == 'getPaperTestStatus' else 'paper_virtual_mutation',
            'paper_function': function_id,
            'paper_outcome': outcome,
            'paper_mutation': function_id != 'getPaperTestStatus'}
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


def _call(client, function_id, **parameters):
    try:
        result = client.call(function_id, **parameters)
    except Exception:
        # Neither parameters nor arbitrary transport exceptions may expose a password.
        raise PaperCallError(function_id, 'uncertain') from None
    if not isinstance(result, dict) or result.get('result') is not True:
        raise PaperCallError(function_id, 'rejected')
    return result


def _status(client, symbols, code = None, *, allow_mixed_read_only = False):
    parameters = {'symbols': list(symbols)}
    if type(allow_mixed_read_only) is not bool:
        raise PaperSafetyError('Mixed account observation requires an explicit boolean flag')
    if allow_mixed_read_only:
        parameters['allowMixedReadOnly'] = True
    if code is not None:
        if code not in ACCOUNT_IDS:
            raise PaperSafetyError('Paper status account identity is not permitted')
        parameters['code'] = code
    reply = _call(client, 'getPaperTestStatus', **parameters)
    account_result = reply.get('accounts', reply)
    if not isinstance(account_result, dict) or account_result.get('result') is not True:
        raise PaperSafetyError('Paper account diagnostic rejected the account set')
    items = account_result.get('items')
    if not isinstance(items, list):
        raise PaperSafetyError('Paper account diagnostic has no account list')
    ids = []
    for item in items:
        if (not isinstance(item, dict) or item.get('id') not in ACCOUNT_IDS or item.get('virtual') is not True or
            item.get('virtualServerConfirmed') is not True or item.get('status') != 'ACTIVE' or
            type(item.get('tradeStatus')) is not bool or item.get('enabledOutsideSelection', 0) != 0):
            raise PaperSafetyError('Active virtual server identity could not be proven')
        ids.append(item['id'])
        if code is not None and item['id'] != code:
            raise PaperSafetyError('Paper diagnostic returned a different requested account')
    if len(ids) != len(set(ids)):
        raise PaperSafetyError('Duplicate runtime paper account identities')
    if allow_mixed_read_only and set(ids) != ({code} if code is not None else set(ACCOUNT_IDS)):
        raise PaperSafetyError('Mixed account observation requires the complete requested paper account set')
    return reply, account_result


def _wait(client, symbols, predicate, description, timeout = 30, code = None):
    deadline = time.monotonic() + timeout
    while True:
        outer, state = _status(client, symbols, code = code)
        if predicate(outer, state):
            return outer, state
        if time.monotonic() >= deadline:
            raise PaperSafetyError('Paper state confirmation timed out: ' + description)
        time.sleep(0.25)


def _virtual_call(client, account_id, function_id, **parameters):
    """Recheck global paper identity and stopped target using a small response.

    The full selected-position guard is checked at each batch boundary. An
    empty symbols list intentionally omits position/analysis payload here.
    client.call still performs its normal validation on every individual call.
    """
    _, state = _status(client, (), code = account_id)
    if len(state['items']) != 1 or state['items'][0]['tradeStatus'] is not False:
        raise PaperSafetyError('Paper setup mutation requires the exact stopped virtual account')
    return _call(client, function_id, localID = account_id, **parameters)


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


def run_history_switch(client, emit, symbols, *, repository_root, log_dir, reconnect):
    """Switch one flat paper03 symbol, prove a fresh evaluation, detach, and restore safely.

    The encrypted existing vault journals the baseline before the first dispatch.
    A later invocation with a pending journal performs recovery only.
    """
    selected = _symbols(symbols)
    account_id, symbol = 'ATM_PAPER_03', 'ETCUSDT'
    vault = _Vault(log_dir, selected)
    if set(vault.state['accounts']) != set(ACCOUNT_IDS):
        raise PaperSafetyError('History switch requires the existing three-account vault')
    entry = vault.state['accounts'][account_id]
    password = entry.get('password')
    if type(password) is not str or not 0 < len(password) <= 72 or entry.get('funding') != 'complete':
        raise PaperSafetyError('History switch password vault entry is invalid')
    active = client
    identity = (client.pid, client.created)
    journal = vault.state.get('historySwitch')
    recovering = journal is not None
    if isinstance(journal, dict):
        symbol = journal.get('symbol')
    baseline = journal.get('baseline') if isinstance(journal, dict) else None
    fields = ('currencyAnalysisCode', 'tradeConfigurationCode', 'assumedRatio', 'maxAllocatedBalance')

    def reconnect_failed():
        nonlocal active
        if active.failed:
            active.close()
            active = reconnect()
        if (active.pid, active.created) != identity:
            raise PaperSafetyError('History switch process identity changed; recovery requires inspection')

    def snapshot(recovery = False):
        reconnect_failed()
        outer, state = _status(active, selected)
        accounts = {item['id']: item for item in state['items']}
        if set(accounts) != set(ACCOUNT_IDS):
            raise PaperSafetyError('History switch requires exactly three runtime virtual accounts')
        for code, item in accounts.items():
            positions = item.get('positions', {})
            if item['tradeStatus'] is not False or set(positions) != set(selected):
                raise PaperSafetyError('History switch requires three globally stopped 50-symbol accounts')
            for name, position in positions.items():
                target = (code, name) == (account_id, symbol)
                values = [position.get(key) for key in fields]
                if baseline is not None:
                    expected = baseline[code][name]
                    allowed = [expected]
                    if target:
                        allowed.append([expected[0], 'PAPER_T01', expected[2], expected[3]])
                        allowed.append([expected[0], None, expected[2], expected[3]])
                    if values not in allowed and (target or not recovery):
                        raise PaperSafetyError('History switch found an unexpected position configuration')
                if not recovery and not target and position.get('tradeStatus') is not True:
                    raise PaperSafetyError('History switch detected a change among the other 149 enabled positions')
                if target and baseline is not None and (position.get('quantity') != 0 or
                        position.get('openOrderInitialMargin') != 0 or
                        position.get('orderRequestPending') is not False or position.get('pendingHandlers') != 0):
                    raise PaperSafetyError('History switch target must remain flat and free of order margin')
        return outer, accounts

    storage = _read_database(repository_root)
    if {item['id'] for item in storage['accounts']} != set(ACCOUNT_IDS):
        raise PaperSafetyError('History switch requires exactly three stored virtual accounts')
    if recovering:
        if (not isinstance(journal, dict) or journal.get('version') != 1 or
                journal.get('symbols') != list(selected) or symbol not in selected or not isinstance(baseline, dict) or
                set(baseline) != set(ACCOUNT_IDS) or any(set(rows) != set(selected) for rows in baseline.values()) or
                any(not isinstance(values, list) or len(values) != 4 or
                    values[:2] != ['PAPER_' + name, TRADE_CODES[ACCOUNT_IDS.index(code)]]
                    for code, rows in baseline.items() for name, values in rows.items())):
            raise PaperSafetyError('History switch recovery journal is malformed')
    else:
        preflight_accounts(repository_root, selected)
    outer, accounts = snapshot(recovery = recovering)
    if not recovering:
        if any(position.get('tradeStatus') is not True or position.get('tradable') is not True
               for item in accounts.values() for position in item['positions'].values()):
            raise PaperSafetyError('History switch requires the current 150 enabled tradable positions')
        baseline = {code: {name: [position.get(key) for key in fields]
                          for name, position in item['positions'].items()} for code, item in accounts.items()}
        if any(values[:2] != ['PAPER_' + name, TRADE_CODES[ACCOUNT_IDS.index(code)]]
               for code, rows in baseline.items() for name, values in rows.items()):
            raise PaperSafetyError('History switch requires the original strategy assignments')
        analyses = {item.get('symbol'): item for item in outer.get('analysis', [])}
        candidates = sorted(selected, key = lambda name: (name != 'ETCUSDT', name))
        symbol = next((name for name in candidates
                       if accounts[account_id]['positions'][name].get('quantity') == 0 and
                       accounts[account_id]['positions'][name].get('openOrderInitialMargin') == 0 and
                       accounts[account_id]['positions'][name].get('orderRequestPending') is False and
                       accounts[account_id]['positions'][name].get('pendingHandlers') == 0 and
                       analyses.get(name, {}).get('chronologicalStatus') == 'current' and
                       analyses.get(name, {}).get('strategyInputsReady', {}).get('MMACDDEFAULT') is True and
                       _number(analyses.get(name, {}).get('lastReceived'))), None)
        if symbol is None:
            raise PaperSafetyError('No flat T03 symbol has current TEF-ready analysis')
        configs = outer['accounts'].get('tradeConfigurations', {})
        if (configs.get('PAPER_T01', {}).get('teff_functionType') != 'MMACDDEFAULT' or
                configs.get('PAPER_T03', {}).get('strategyType') != 'example_momentum' or
                configs.get('PAPER_T03', {}).get('leverage') != 2 or
                configs.get('PAPER_T01', {}).get('leverage') != 3):
            raise PaperSafetyError('History switch strategy definitions differ from the authorized test')
    original = baseline[account_id][symbol]
    changed = [original[0], 'PAPER_T01', original[2], original[3]]
    detached = [original[0], None, original[2], original[3]]
    verification = _call(active, 'verifyPassword', localID=account_id, password=password)
    if verification.get('result_detailed', {}).get('isPasswordCorrect') is not True:
        raise PaperSafetyError('History switch virtual account password was rejected')

    def change(values, recovery = False):
        snapshot(recovery = recovery)
        _virtual_call(active, account_id, 'updatePositionTraderParams', password=password,
                      positionSymbol=symbol, newCurrencyAnalysisCode=values[0],
                      newTradeConfigurationCode=values[1], newAssumedRatio=values[2],
                      newMaxAllocatedBalance=values[3])

    def restore():
        _, items = snapshot(recovery = True)
        position = items[account_id]['positions'][symbol]
        if not _position_matches(position, tuple(original)):
            try:
                change(original, recovery = True)
            except PaperCallError:
                reconnect_failed()
                # Uncertain restoration is inspected, never blindly repeated.
        deadline = time.monotonic() + 45
        while True:
            _, items = snapshot(recovery = True)
            position = items[account_id]['positions'][symbol]
            if not _position_matches(position, tuple(original)):
                raise PaperSafetyError('History switch restoration is unconfirmed; journal retained')
            if position.get('tradable') is True and position.get('leverage') == 2:
                break
            if time.monotonic() >= deadline:
                raise PaperSafetyError('History switch original leverage did not synchronize; journal retained')
            time.sleep(1)
        if position.get('tradeStatus') is not True:
            try:
                _virtual_call(active, account_id, 'updatePositionTradeStatus', password=password,
                              positionSymbol=symbol, newTradeStatus=True)
            except PaperCallError:
                reconnect_failed()
        while True:
            _, items = snapshot(recovery = True)
            restored = items[account_id]['positions'][symbol]
            stored = _read_database(repository_root)
            stored_ok = {item['id'] for item in stored['accounts']} == set(ACCOUNT_IDS)
            for item in stored['accounts']:
                enabled = {row['symbol']: row for row in item['positions'] if row['tradeStatus']}
                stored_ok = stored_ok and set(enabled) == set(selected) and all(
                    [row['currencyAnalysisCode'], row['tradeConfigurationCode']] == baseline[item['id']][name][:2]
                    for name, row in enabled.items())
            other_ok = all(position.get('tradeStatus') is True and
                           [position.get(key) for key in fields] == baseline[code][name]
                           for code, item in items.items() for name, position in item['positions'].items()
                           if (code, name) != (account_id, symbol))
            if restored.get('tradeStatus') is True and stored_ok and other_ok:
                break
            if time.monotonic() >= deadline:
                raise PaperSafetyError('History switch runtime/storage restoration unconfirmed; journal retained')
            time.sleep(1)
        vault.state.pop('historySwitch', None)
        vault.save()
        emit('paper_history_switch_restored', id=account_id, symbol=symbol,
             configuration=original[1], accounts=3, enabled_symbols=50,
             runtime_verified=True, storage_verified=True, leverage=restored.get('leverage'),
             tradable=restored.get('tradable'), other_enabled_positions=149, account_trade_status=False)

    try:
        if recovering:
            emit('paper_history_switch_recovery_started', id=account_id, symbol=symbol)
            restore()
            return
        analysis = next((item for item in outer.get('analysis', []) if item.get('symbol') == symbol), {})
        before_timestamp = analysis.get('lastReceived')
        if (not _number(before_timestamp) or analysis.get('chronologicalStatus') != 'current' or
                analysis.get('strategyInputsReady', {}).get('MMACDDEFAULT') is not True):
            raise PaperSafetyError('History switch requires current TEF-ready selected analysis')
        vault.state['historySwitch'] = {'version': 1, 'symbols': list(selected), 'symbol': symbol, 'baseline': baseline}
        vault.save()
        try:
            switched_at = time.time()
            emit('paper_history_switch_started', id=account_id, symbol=symbol,
                 switched_at=switched_at, original_configuration=original[1],
                 temporary_configuration='PAPER_T01', before_timestamp=before_timestamp,
                 other_enabled_positions=149, account_trade_status=False)
            change(changed)

            def target_evidence(event, current, items, stage):
                position = items[account_id]['positions'][symbol]
                proof = position.get('strategyEvaluation') or {}
                analysis = next((item for item in current.get('analysis', [])
                                 if item.get('symbol') == symbol), {})
                emit(event, id=account_id, symbol=symbol, stage=stage,
                     configuration=position.get('tradeConfigurationCode'),
                     positionTrading=position.get('tradeStatus'),
                     leverage=position.get('leverage'), tradable=position.get('tradable'),
                     evaluationConfiguration=proof.get('configuration'),
                     evaluationTimestamp=proof.get('timestamp'), evaluatedAt=proof.get('evaluatedAt'),
                     lastReceived=analysis.get('lastReceived'),
                     model_present=bool((position.get('decisionState') or {}).get('teff_model')),
                     switched_at=switched_at, other_enabled_positions=149, account_trade_status=False)

            sync_deadline = time.monotonic() + 45
            while True:
                current, items = snapshot()
                position = items[account_id]['positions'][symbol]
                if (_position_matches(position, tuple(changed)) and
                        position.get('leverage') == 3 and position.get('tradable') is True):
                    target_evidence('paper_history_switch_synchronized', current, items, 'temporary_leverage')
                    break
                if time.monotonic() >= sync_deadline:
                    target_evidence('paper_history_switch_timeout', current, items, 'temporary_leverage')
                    raise PaperSafetyError('History switch temporary configuration/leverage did not synchronize')
                time.sleep(1)
            if position.get('tradeStatus') is not True:
                # A synchronized leverage change normally disables this one symbol.
                # Global trading stays OFF; dispatch activation only once.
                try:
                    _virtual_call(active, account_id, 'updatePositionTradeStatus', password=password,
                                  positionSymbol=symbol, newTradeStatus=True)
                except PaperCallError:
                    reconnect_failed()
            while True:
                current, items = snapshot()
                position = items[account_id]['positions'][symbol]
                if (_position_matches(position, tuple(changed)) and
                        position.get('leverage') == 3 and position.get('tradable') is True and
                        position.get('tradeStatus') is True):
                    target_evidence('paper_history_switch_target_enabled', current, items, 'temporary_enabled')
                    break
                if time.monotonic() >= sync_deadline:
                    target_evidence('paper_history_switch_timeout', current, items, 'temporary_enabled')
                    raise PaperSafetyError('History switch temporary symbol activation was not confirmed')
                time.sleep(1)
            observation_after = time.time()
            deadline = time.monotonic() + 155
            while True:
                current, items = snapshot()
                position = items[account_id]['positions'][symbol]
                proof = position.get('strategyEvaluation') or {}
                model = (position.get('decisionState') or {}).get('teff_model') or {}
                if (_position_matches(position, tuple(changed)) and
                        proof.get('configuration') == 'PAPER_T01' and
                        _number(proof.get('timestamp')) and proof['timestamp'] > max(before_timestamp, observation_after) and
                        _number(proof.get('evaluatedAt')) and proof['evaluatedAt'] >= observation_after and
                        position.get('tradeStatus') is True and position.get('leverage') == 3 and
                        position.get('tradable') is True and model):
                    emit('paper_history_switch_new_bar_verified', id=account_id, symbol=symbol,
                         strategy='MMACDDEFAULT', before_timestamp=before_timestamp,
                         observed_timestamp=proof['timestamp'], switched_at=switched_at,
                         evaluatedAt=proof['evaluatedAt'], leverage=position.get('leverage'),
                         tradable=position.get('tradable'), positionTrading=position.get('tradeStatus'),
                         observation_after=observation_after, other_enabled_positions=149,
                         account_trade_status=False)
                    break
                if time.monotonic() >= deadline:
                    target_evidence('paper_history_switch_timeout', current, items, 'fresh_evaluation')
                    raise PaperSafetyError('History switch fresh TEF evaluation was not proven')
                time.sleep(2)
            # Unbind only after the replacement strategy processed a fresh bar.
            # The same durable baseline also recovers a process interrupted here.
            vault.state['historySwitch']['stage'] = 'detach_pending'
            vault.save()
            change(detached)
            detach_deadline = time.monotonic() + 45
            while True:
                current, items = snapshot()
                position = items[account_id]['positions'][symbol]
                decision = position.get('decisionState') or {}
                storage = _read_database(repository_root)
                stored_target = next((row for item in storage['accounts'] if item['id'] == account_id
                                      for row in item['positions'] if row['symbol'] == symbol), {})
                runtime_detached = (_position_matches(position, tuple(detached)) and
                                    not any(decision.get(key) for key in
                                            ('teff_model', 'strategyState', 'strategyObservations')))
                stored_detached = (stored_target.get('currencyAnalysisCode') == original[0] and
                                   'tradeConfigurationCode' in stored_target and
                                   stored_target['tradeConfigurationCode'] is None)
                if runtime_detached and stored_detached:
                    target_evidence('paper_history_switch_detached', current, items, 'detached_verified')
                    emit('paper_history_switch_detach_storage_verified', id=account_id, symbol=symbol,
                         configuration=None, runtime_verified=True, storage_verified=True,
                         orderRequestPending=position.get('orderRequestPending'),
                         pendingHandlers=position.get('pendingHandlers'),
                         other_enabled_positions=149, account_trade_status=False)
                    break
                if time.monotonic() >= detach_deadline:
                    target_evidence('paper_history_switch_timeout', current, items, 'detach_confirmation')
                    raise PaperSafetyError('History switch strategy detachment was not proven in runtime/storage')
                time.sleep(1)
        finally:
            restore()
    except Exception:
        emit('paper_history_switch_failed', id=account_id, symbol=symbol,
             recovery_pending='historySwitch' in vault.state, account_trade_status=False)
        raise
    finally:
        if active is not client:
            active.close()


def run_history_inspect(client, emit, symbols, *, repository_root):
    """Read mismatches only; this deliberately does not require a clean preflight."""
    selected = _symbols(symbols)
    storage = _read_database(repository_root)
    outer, state = _status(client, selected)
    if ({item['id'] for item in state['items']} != set(ACCOUNT_IDS) or
            {item['id'] for item in storage['accounts']} != set(ACCOUNT_IDS)):
        raise PaperSafetyError('History inspection requires exactly three runtime and stored virtual accounts')
    stored = {item['id']: {row['symbol']: row for row in item['positions']}
              for item in storage['accounts']}
    analyses = {item.get('symbol'): item for item in outer.get('analysis', [])}
    mismatches = []
    for item in state['items']:
        code = item['id']
        expected_tc = TRADE_CODES[ACCOUNT_IDS.index(code)]
        for symbol in selected:
            position = item.get('positions', {}).get(symbol, {})
            row = stored.get(code, {}).get(symbol, {})
            if (position.get('tradeConfigurationCode') == expected_tc and
                    row.get('tradeConfigurationCode') == expected_tc and
                    position.get('currencyAnalysisCode') == row.get('currencyAnalysisCode') == 'PAPER_' + symbol and
                    position.get('tradeStatus') is True and row.get('tradeStatus') == 1 and
                    position.get('tradable') is True):
                continue
            decision = position.get('decisionState') or {}
            strategies = decision.get('strategyState') or {}
            timestamps = {name: {key: value for key, value in model.items()
                                if 'timestamp' in key.lower() and _number(value)}
                          for name, model in strategies.items() if isinstance(model, dict)}
            mismatches.append({'id': code, 'symbol': symbol, 'originalTC': expected_tc,
                'actualTC': position.get('tradeConfigurationCode'), 'storedTC': row.get('tradeConfigurationCode'),
                'CA': position.get('currencyAnalysisCode'), 'storedCA': row.get('currencyAnalysisCode'),
                'tradable': position.get('tradable'), 'positionTrading': position.get('tradeStatus'),
                'storedPositionTrading': row.get('tradeStatus'), 'globalTrading': item['tradeStatus'],
                'leverage': position.get('leverage'), 'quantity': position.get('quantity'),
                'openOrderInitialMargin': position.get('openOrderInitialMargin'),
                'tefStateKeys': sorted((decision.get('teff_model') or {}).keys()),
                'strategyStateKeys': {name: sorted(model.keys()) for name, model in strategies.items()
                                      if isinstance(model, dict)},
                'strategyTimestamps': timestamps, 'latestAnalysisTimestamp': analyses.get(symbol, {}).get('lastReceived')})
    emit('paper_history_inspection', pid=client.pid, created=client.created,
         runtime_accounts=len(state['items']), stored_accounts=len(storage['accounts']),
         trading_accounts=[item['id'] for item in state['items'] if item['tradeStatus']],
         mismatch_count=len(mismatches), mismatches=mismatches, mutation=False)
    return mismatches




def evidence(client, symbols, repository_root = _ROOT, *, allow_mixed_read_only = False):
    selected = _symbols(symbols)
    symbol_evidence = os.environ.get('ATM_PAPER_LOG_EVIDENCE_SYMBOL')
    if symbol_evidence is not None and symbol_evidence not in selected:
        raise PaperSafetyError('Trade-log evidence symbol must be one of the selected symbols')
    _, state = _status(client, selected, allow_mixed_read_only = allow_mixed_read_only)
    stored = _read_database(repository_root, include_evidence = True,
                            symbol_evidence = symbol_evidence, allow_mixed_read_only = allow_mixed_read_only)
    return {'result': True, 'runtime': state, 'storage': stored,
            'note': 'Recent 200 persisted logs per account; enabled state alone does not prove a fill'}


def run_accounts(client, emit, symbols, mode, *, repository_root = None, log_dir = None,
                 trade_configurations = None, allow_mixed_read_only = False):
    """Provision/start exactly three named virtual accounts, or read status only."""
    root = Path(repository_root) if repository_root is not None else _ROOT
    selected = _symbols(symbols)
    if type(allow_mixed_read_only) is not bool or (allow_mixed_read_only and mode != 'status'):
        raise PaperSafetyError('Mixed account observation is available only for read-only account status')
    if mode == 'status' and allow_mixed_read_only:
        result = evidence(client, selected, root, allow_mixed_read_only = True)
        emit('paper_account_evidence', **result)
        return result
    preflight = preflight_accounts(root, selected)
    if mode == 'preflight':
        emit('paper_account_preflight', **preflight)
        return preflight
    if mode == 'status':
        result = evidence(client, selected, root)
        emit('paper_account_evidence', **result)
        return result
    if mode != 'start' or log_dir is None:
        raise PaperSafetyError('Use status, or start with an authorized log directory')
    configs = trade_configurations if trade_configurations is not None else globals()['trade_configurations']()
    if set(configs) != set(TRADE_CODES):
        raise PaperSafetyError('Exactly the three named paper trade configurations are required')
    outer, state = _status(client, selected)
    analyses = outer.get('analysis')
    if not isinstance(analyses, list) or any(
        not any(item.get('code') == 'PAPER_' + symbol and item.get('symbol') == symbol for item in analyses)
        for symbol in selected):
        raise PaperSafetyError('Selected paper analyses are missing or have mismatched symbols')
    vault = _Vault(log_dir, selected)
    accounts = {item['id']: item for item in state['items']}
    for account_id in ACCOUNT_IDS:
        entry = vault.state['accounts'].get(account_id)
        if entry is None:
            if account_id in accounts:
                raise PaperSafetyError('Existing paper account has no protected test password')
            entry = {'password': secrets.token_urlsafe(32), 'funding': 'not_started'}
            vault.state['accounts'][account_id] = entry
            vault.save()
        if not isinstance(entry.get('password'), str) or len(entry['password']) > 72:
            raise PaperSafetyError('Paper password vault entry is malformed')
        if account_id not in accounts:
            _status(client, ())
            _call(client, 'addAccount', localID = account_id, buid = None, accountType = 'VIRTUAL', password = entry['password'])
            _, state = _wait(client, selected, lambda outer, value: any(item['id'] == account_id for item in value['items']), 'account creation', code = account_id)
            accounts.update({item['id']: item for item in state['items']})
        item = accounts[account_id]
        if (not _number(item['assets']['USDT']['crossWalletBalance']) or len(item['positions']) != 50 or
            any(not _number(position.get('quantity')) for position in item['positions'].values())):
            _, state = _wait(client, selected, lambda outer, value: any(
                item['id'] == account_id and _number(item['assets']['USDT']['crossWalletBalance']) and
                len(item['positions']) == 50 and all(_number(position.get('quantity')) for position in item['positions'].values())
                for item in value['items']), 'virtual account balance initialization', code = account_id)
            accounts.update({item['id']: item for item in state['items']})
        verification = _call(client, 'verifyPassword', localID = account_id, password = entry['password'])
        if verification.get('result_detailed', {}).get('isPasswordCorrect') is not True:
            raise PaperSafetyError('Protected paper password does not match the named virtual account')
        if entry.get('funding') == 'pending':
            raise PaperSafetyError('A previous virtual funding call has an uncertain result; inspect evidence before resuming')
        if entry.get('funding') == 'not_started':
            _, current = _status(client, selected, code = account_id)
            item = next(value for value in current['items'] if value['id'] == account_id)
            balance = item.get('assets', {}).get('USDT', {}).get('crossWalletBalance')
            if balance != 0 or item['tradeStatus'] or any(value.get('quantity') != 0 for value in item['positions'].values()):
                raise PaperSafetyError('An unfunded paper account is not empty and stopped')
            entry['funding'] = 'pending'
            vault.save()
            _virtual_call(client, account_id, 'transferBalance', password = entry['password'], asset = 'USDT', amount = VIRTUAL_BALANCE)
            _wait(client, selected, lambda outer, value: any(
                item['id'] == account_id and item['assets']['USDT']['crossWalletBalance'] == VIRTUAL_BALANCE
                for item in value['items']), 'virtual funding', code = account_id)
            entry['funding'] = 'complete'
            vault.save()
        elif entry.get('funding') != 'complete':
            raise PaperSafetyError('Paper funding marker is malformed')
    existing = state.get('tradeConfigurations', {})
    for code in TRADE_CODES:
        current = existing.get(code)
        if current is None:
            _status(client, ())
            _call(client, 'addTradeConfiguration', tradeConfigurationCode = code, tradeConfiguration = configs[code])
        elif json.dumps(current, sort_keys = True) != json.dumps(configs[code], sort_keys = True):
            raise PaperSafetyError('Existing paper trade configuration differs from the requested test')
    for index, account_id in enumerate(ACCOUNT_IDS):
        password = vault.state['accounts'][account_id]['password']
        expected_positions = _expected_positions(index, selected)
        _, state = _status(client, selected, code = account_id)
        account = next(item for item in state['items'] if item['id'] == account_id)
        if account['tradeStatus']:
            if not _account_prepared(account, expected_positions, enabled = True):
                raise PaperSafetyError('Already running paper account does not match the full expected configuration')
            emit('paper_account_verified_running', id = account_id, virtual = True, symbols = len(selected),
                 tradeConfigurationCode = TRADE_CODES[index])
            continue
        if account['assets']['USDT']['allocationRatio'] != 1.0:
            _virtual_call(client, account_id, 'updateAllocationRatio', password = password,
                          asset = 'USDT', newAllocationRatio = 1.0)
        # Configure the stopped target from one account snapshot. Every mutation
        # still rechecks its identity/stopped state; full positions are checked
        # once after this batch instead of several times for every symbol.
        for symbol, expected in expected_positions.items():
            position = account['positions'].get(symbol)
            if position is None:
                raise PaperSafetyError('Selected symbol is missing from the virtual account')
            if not _position_matches(position, expected):
                if position.get('tradeStatus') or position.get('quantity') != 0:
                    raise PaperSafetyError('Cannot change a running or exposed paper position configuration')
                _virtual_call(client, account_id, 'updatePositionTraderParams', password = password, positionSymbol = symbol,
                              newCurrencyAnalysisCode = expected[0], newTradeConfigurationCode = expected[1],
                              newAssumedRatio = expected[2], newMaxAllocatedBalance = expected[3])
        _, state = _wait(client, selected, lambda outer, value: len(value['items']) == 1 and
                        _account_prepared(value['items'][0], expected_positions),
                        'paper account position configuration and tradability', code = account_id)
        account = state['items'][0]
        for symbol in selected:
            if account['positions'][symbol].get('tradeStatus') is not True:
                _virtual_call(client, account_id, 'updatePositionTradeStatus', password = password,
                              positionSymbol = symbol, newTradeStatus = True)
        _wait(client, selected, lambda outer, value: len(value['items']) == 1 and
              _account_prepared(value['items'][0], expected_positions, enabled = True),
              'all selected paper positions enabled', code = account_id)
        _virtual_call(client, account_id, 'setAccountTradeStatus', password = password, newStatus = True)
        emit('paper_account_started', id = account_id, virtual = True, symbols = len(selected), tradeConfigurationCode = TRADE_CODES[index])
    _wait(client, (), lambda outer, value: len(value['items']) == 3 and all(
        item['tradeStatus'] is True for item in value['items']), 'three paper accounts trading')
    return evidence(client, selected, root)
