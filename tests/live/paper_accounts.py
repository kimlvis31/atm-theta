"""Isolated live paper account provisioning and read-only evidence.

Importing this module performs no I/O. Only run_accounts(..., mode='start')
changes the live paper test state. No exchange credentials are accepted.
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
import time


ACCOUNT_IDS = ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')
TRADE_CODES = ('PAPER_T01', 'PAPER_T02', 'PAPER_T03')
VIRTUAL_BALANCE = 100000.0
SEED = 20261215
_ROOT = Path(__file__).resolve().parents[2]


class PaperSafetyError(RuntimeError):
    """An unproven paper-only condition prevents further mutation."""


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


def _read_database(repository_root, include_evidence = False):
    """Read a consistent SQLite snapshot without creating a missing database."""
    path = _database(repository_root).resolve()
    if not path.is_file():
        raise PaperSafetyError('Account database is missing; restart safety cannot be proven')
    try:
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri = True, timeout = 5)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute('PRAGMA query_only=ON')
            connection.execute('BEGIN')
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
        raise PaperSafetyError('Paper IPC operation failed: ' + function_id) from None
    if not isinstance(result, dict) or result.get('result') is not True:
        raise PaperSafetyError('Paper IPC operation was rejected: ' + function_id)
    return result


def _status(client, symbols):
    reply = _call(client, 'getPaperTestStatus', symbols = list(symbols))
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
    if len(ids) != len(set(ids)):
        raise PaperSafetyError('Duplicate runtime paper account identities')
    return reply, account_result


def _wait(client, symbols, predicate, description, timeout = 30):
    deadline = time.monotonic() + timeout
    while True:
        outer, state = _status(client, symbols)
        if predicate(outer, state):
            return outer, state
        if time.monotonic() >= deadline:
            raise PaperSafetyError('Paper state confirmation timed out: ' + description)
        time.sleep(0.25)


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


class _Vault:
    def __init__(self, log_dir, symbols):
        directory = Path(log_dir).resolve()
        if not directory.is_dir():
            raise PaperSafetyError('An existing authorized log directory is required')
        self.path = directory / 'paper_accounts.dpapi'
        try:
            self.state = json.loads(_dpapi(self.path.read_bytes(), decrypt = True)) if self.path.exists() else {
                'version': 1, 'symbols': list(symbols), 'seed': SEED, 'accounts': {}}
        except Exception:
            raise PaperSafetyError('Paper password vault cannot be read by this Windows user') from None
        if (self.state.get('version') != 1 or self.state.get('symbols') != list(symbols) or
            self.state.get('seed') != SEED or not isinstance(self.state.get('accounts'), dict) or
            any(key not in ACCOUNT_IDS for key in self.state['accounts'])):
            raise PaperSafetyError('Paper password vault belongs to a different test selection')

    def save(self):
        # One durable, authorized artifact; no temporary files or plaintext secrets.
        try:
            protected = _dpapi(json.dumps(self.state).encode('utf-8'))
            with self.path.open('wb') as stream:
                stream.write(protected)
                stream.flush()
                os.fsync(stream.fileno())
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


def evidence(client, symbols, repository_root = _ROOT):
    selected = _symbols(symbols)
    _, state = _status(client, selected)
    stored = _read_database(repository_root, include_evidence = True)
    return {'result': True, 'runtime': state, 'storage': stored,
            'note': 'Recent 200 persisted logs per account; enabled state alone does not prove a fill'}


def run_accounts(client, emit, symbols, mode, *, repository_root = None, log_dir = None,
                 trade_configurations = None):
    """Provision/start exactly three named virtual accounts, or read status only."""
    root = Path(repository_root) if repository_root is not None else _ROOT
    selected = _symbols(symbols)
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
            _status(client, selected)
            _call(client, 'addAccount', localID = account_id, buid = None, accountType = 'VIRTUAL', password = entry['password'])
            _, state = _wait(client, selected, lambda outer, value: any(item['id'] == account_id for item in value['items']), 'account creation')
            accounts = {item['id']: item for item in state['items']}
        _wait(client, selected, lambda outer, value: any(
            item['id'] == account_id and _number(item['assets']['USDT']['crossWalletBalance']) and
            len(item['positions']) == 50 and all(_number(position.get('quantity')) for position in item['positions'].values())
            for item in value['items']), 'virtual account balance initialization')
        verification = _call(client, 'verifyPassword', localID = account_id, password = entry['password'])
        if verification.get('result_detailed', {}).get('isPasswordCorrect') is not True:
            raise PaperSafetyError('Protected paper password does not match the named virtual account')
        if entry.get('funding') == 'pending':
            raise PaperSafetyError('A previous virtual funding call has an uncertain result; inspect evidence before resuming')
        if entry.get('funding') == 'not_started':
            _, current = _status(client, selected)
            item = next(value for value in current['items'] if value['id'] == account_id)
            balance = item.get('assets', {}).get('USDT', {}).get('crossWalletBalance')
            if balance != 0 or item['tradeStatus'] or any(value.get('quantity') != 0 for value in item['positions'].values()):
                raise PaperSafetyError('An unfunded paper account is not empty and stopped')
            entry['funding'] = 'pending'
            vault.save()
            _call(client, 'transferBalance', localID = account_id, password = entry['password'], asset = 'USDT', amount = VIRTUAL_BALANCE)
            _wait(client, selected, lambda outer, value: any(
                item['id'] == account_id and item['assets']['USDT']['crossWalletBalance'] == VIRTUAL_BALANCE
                for item in value['items']), 'virtual funding')
            entry['funding'] = 'complete'
            vault.save()
        elif entry.get('funding') != 'complete':
            raise PaperSafetyError('Paper funding marker is malformed')
    _, state = _status(client, selected)
    existing = state.get('tradeConfigurations', {})
    for code in TRADE_CODES:
        current = existing.get(code)
        if current is None:
            _status(client, selected)
            _call(client, 'addTradeConfiguration', tradeConfigurationCode = code, tradeConfiguration = configs[code])
        elif json.dumps(current, sort_keys = True) != json.dumps(configs[code], sort_keys = True):
            raise PaperSafetyError('Existing paper trade configuration differs from the requested test')
    for index, account_id in enumerate(ACCOUNT_IDS):
        password = vault.state['accounts'][account_id]['password']
        _, state = _status(client, selected)
        account = next(item for item in state['items'] if item['id'] == account_id)
        if account['assets']['USDT']['allocationRatio'] != 1.0:
            if account['tradeStatus']:
                raise PaperSafetyError('Cannot change allocation of an already running paper account')
            _call(client, 'updateAllocationRatio', localID = account_id, password = password,
                  asset = 'USDT', newAllocationRatio = 1.0)
        rng = random.Random(SEED + index)
        weights = [rng.uniform(0.8, 1.2) for symbol in selected]
        ratios = [value / sum(weights) for value in weights]
        for symbol, ratio in zip(selected, ratios):
            _, state = _status(client, selected)
            account = next(item for item in state['items'] if item['id'] == account_id)
            position = account['positions'].get(symbol)
            if position is None:
                raise PaperSafetyError('Selected symbol is missing from the virtual account')
            expected = ('PAPER_' + symbol, TRADE_CODES[index], ratio, min(2000.0, VIRTUAL_BALANCE * ratio))
            actual = tuple(position.get(key) for key in ('currencyAnalysisCode', 'tradeConfigurationCode', 'assumedRatio', 'maxAllocatedBalance'))
            if actual != expected:
                if account['tradeStatus'] or position.get('tradeStatus') or position.get('quantity') != 0:
                    raise PaperSafetyError('Cannot change a running or exposed paper position configuration')
                _call(client, 'updatePositionTraderParams', localID = account_id, password = password, positionSymbol = symbol,
                      newCurrencyAnalysisCode = expected[0], newTradeConfigurationCode = expected[1],
                      newAssumedRatio = expected[2], newMaxAllocatedBalance = expected[3])
            _wait(client, selected, lambda outer, value: any(
                item['id'] == account_id and item['positions'].get(symbol, {}).get('tradable') is True
                for item in value['items']), 'paper position tradability')
            _, state = _status(client, selected)
            account = next(item for item in state['items'] if item['id'] == account_id)
            if account['positions'][symbol].get('tradeStatus') is not True:
                _call(client, 'updatePositionTradeStatus', localID = account_id, password = password,
                      positionSymbol = symbol, newTradeStatus = True)
        _, state = _status(client, selected)
        account = next(item for item in state['items'] if item['id'] == account_id)
        if account['tradeStatus'] is not True:
            _call(client, 'setAccountTradeStatus', localID = account_id, password = password, newStatus = True)
        emit('paper_account_started', id = account_id, virtual = True, symbols = len(selected), tradeConfigurationCode = TRADE_CODES[index])
    _wait(client, selected, lambda outer, value: len(value['items']) == 3 and all(
        item['tradeStatus'] is True and len(item['positions']) == 50 and
        all(position.get('tradeStatus') is True and position.get('tradable') is True for position in item['positions'].values())
        for item in value['items']), 'three paper accounts trading')
    return evidence(client, selected, root)
