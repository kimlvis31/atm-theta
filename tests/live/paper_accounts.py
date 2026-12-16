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


def _read_database(repository_root, include_evidence = False, symbol_evidence = None):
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


def _status(client, symbols, code = None):
    parameters = {'symbols': list(symbols)}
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


def run_history_switch(client, emit, symbols, *, repository_root, log_dir, reconnect):
    """Observe one stopped, flat paper position on a new strategy, then restore it."""
    selected = _symbols(symbols)
    started = time.monotonic()
    deadline = started + 180
    stored = preflight_accounts(repository_root, selected)
    if {item['id'] for item in stored['accounts']} != set(ACCOUNT_IDS):
        raise PaperSafetyError('History switch requires exactly three stored virtual accounts')
    for item in stored['accounts']:
        if {row['symbol'] for row in item['positions'] if row['tradeStatus']} != set(selected):
            raise PaperSafetyError('History switch requires the stored enabled 50-symbol selection')
    vault = _Vault(log_dir, selected)
    if set(vault.state['accounts']) != set(ACCOUNT_IDS):
        raise PaperSafetyError('History switch requires the existing three-account password vault')

    active = client
    identity = (client.pid, client.created)
    baseline = None
    account_id = symbol = None
    original = changed = None

    def snapshot(override = None):
        outer, state = _status(active, selected)
        accounts = {item['id']: item for item in state['items']}
        if set(accounts) != set(ACCOUNT_IDS):
            raise PaperSafetyError('History switch runtime and stored account identities differ')
        for code, item in accounts.items():
            positions = item.get('positions', {})
            if (item['tradeStatus'] is not False or set(positions) != set(selected) or
                    any(position.get('tradeStatus') is not True for position in positions.values())):
                raise PaperSafetyError('History switch requires three stopped accounts with all 50 positions enabled')
            for name, position in positions.items():
                values = tuple(position.get(key) for key in
                    ('currencyAnalysisCode', 'tradeConfigurationCode', 'assumedRatio', 'maxAllocatedBalance'))
                expected = override if override is not None and (code, name) == (account_id, symbol) else (
                    baseline[code][name] if baseline is not None else None)
                if expected is not None and values != expected:
                    raise PaperSafetyError('History switch detected an unexpected position configuration')
        return outer, accounts

    outer, accounts = snapshot()
    baseline = {code: {name: tuple(position.get(key) for key in
        ('currencyAnalysisCode', 'tradeConfigurationCode', 'assumedRatio', 'maxAllocatedBalance'))
        for name, position in item['positions'].items()} for code, item in accounts.items()}
    for index, code in enumerate(ACCOUNT_IDS):
        if any(values[:2] != ('PAPER_' + name, TRADE_CODES[index])
               for name, values in baseline[code].items()):
            raise PaperSafetyError('History switch requires the original paper strategy assignments')
    configs = outer['accounts'].get('tradeConfigurations', {})
    if (not isinstance(configs.get('PAPER_T03'), dict) or
            configs['PAPER_T03'].get('strategyType') != 'example_momentum' or
            configs.get('PAPER_T01', {}).get('teff_functionType') != 'MMACDDEFAULT' or
            configs.get('PAPER_T02', {}).get('teff_functionType') != 'SPDDEFAULT'):
        raise PaperSafetyError('History switch requires the original three strategy definitions')
    analyses = {item.get('symbol'): item for item in outer.get('analysis', [])}
    alternatives = (('ATM_PAPER_01', 'PAPER_T03', 'MMACDDEFAULT', 'example_momentum'),
                    ('ATM_PAPER_02', 'PAPER_T03', 'SPDDEFAULT', 'example_momentum'),
                    ('ATM_PAPER_03', 'PAPER_T01', 'example_momentum', 'MMACDDEFAULT'))
    for code, target_code, source_strategy, target_strategy in alternatives:
        for name, position in accounts[code]['positions'].items():
            analysis = analyses.get(name, {})
            if (position.get('quantity') == 0 and position.get('openOrderInitialMargin') == 0 and
                    position.get('tradable') is True and analysis.get('code') == 'PAPER_' + name and
                    analysis.get('chronologicalStatus') == 'current' and
                    analysis.get('strategyInputsReady', {}).get(source_strategy) is True and
                    analysis.get('strategyInputsReady', {}).get(target_strategy) is True and
                    type(analysis.get('lastReceived')) in (int, float)):
                account_id, symbol = code, name
                break
        if symbol is not None:
            break
    if symbol is None:
        raise PaperSafetyError('No flat tradable paper position has a current analysis')
    entry = vault.state['accounts'][account_id]
    password = entry.get('password')
    if type(password) is not str or not 0 < len(password) <= 72 or entry.get('funding') != 'complete':
        raise PaperSafetyError('History switch password vault entry is invalid')
    verification = _call(active, 'verifyPassword', localID=account_id, password=password)
    if verification.get('result_detailed', {}).get('isPasswordCorrect') is not True:
        raise PaperSafetyError('History switch password does not match the virtual account')
    original = baseline[account_id][symbol]
    changed = (original[0], target_code, original[2], original[3])
    before_timestamp = analyses[symbol]['lastReceived']

    def change(values):
        position = snapshot(changed if values == original else original)[1][account_id]['positions'][symbol]
        if position.get('quantity') != 0 or position.get('openOrderInitialMargin') != 0:
            raise PaperSafetyError('History switch position is no longer flat and free of open-order margin')
        return _virtual_call(active, account_id, 'updatePositionTraderParams', password=password,
                             positionSymbol=symbol, newCurrencyAnalysisCode=values[0],
                             newTradeConfigurationCode=values[1], newAssumedRatio=values[2],
                             newMaxAllocatedBalance=values[3])

    emit('paper_history_switch_started', id=account_id, symbol=symbol, before_timestamp=before_timestamp,
         original_configuration=original[1], temporary_configuration=target_code,
         accounts=3, enabled_symbols=50, account_trade_status=False, order_requests=False)
    attempted = False
    try:
        attempted = True
        change(changed)
        snapshot(changed)
        emit('paper_history_switch_configuration_verified', id=account_id, symbol=symbol,
             configuration=target_code, account_trade_status=False)
        observed = False
        while time.monotonic() < min(deadline - 55, started + 110):
            current, items = snapshot(changed)
            position = items[account_id]['positions'][symbol]
            analysis = next(item for item in current['analysis'] if item.get('code') == original[0])
            decision = position.get('decisionState', {})
            state = (decision.get('strategyState') or {}).get('example_momentum', {})
            timestamp = (state.get('previousTimestamp') if target_strategy == 'example_momentum'
                         else analysis.get('lastReceived'))
            model = decision.get('teff_model') or {}
            ready = target_strategy == 'example_momentum' or 'tefVal_absMax' in model
            if _number(timestamp) and timestamp > before_timestamp and ready:
                emit('paper_history_switch_new_bar_verified', id=account_id, symbol=symbol,
                     strategy=target_strategy, observed_timestamp=timestamp,
                     model_timestamp_available=target_strategy == 'example_momentum',
                     before_timestamp=before_timestamp, account_trade_status=False)
                observed = True
                break
            time.sleep(2)
        if not observed:
            raise PaperSafetyError('History switch new strategy did not evaluate a fresh bar within the probe window')
    finally:
        try:
            if attempted:
                if active.failed:
                    active.close()
                    active = reconnect()
                    if (active.pid, active.created) != identity:
                        raise PaperSafetyError('History switch recovery target identity changed')
                # Inspect first, including after an uncertain response. Never repeat the switch.
                current, items = _status(active, selected)
                position = next(item for item in items['items'] if item['id'] == account_id)['positions'][symbol]
                if _position_matches(position, changed):
                    try:
                        change(original)
                    except PaperCallError:
                        # Restoration is also single-dispatch: inspect, never repeat it.
                        if active.failed:
                            active.close()
                            active = reconnect()
                            if (active.pid, active.created) != identity:
                                raise PaperSafetyError('History switch recovery target identity changed')
                        snapshot()
                elif not _position_matches(position, original):
                    raise PaperSafetyError('History switch recovery found an unrecognized configuration')
                restored, _ = snapshot()
                restored_timestamp = next(item['lastReceived'] for item in restored['analysis']
                                          if item.get('code') == original[0])
                # Storage writes are asynchronous; keep the bounded read-only confirmation explicit.
                while True:
                    storage = _read_database(repository_root)
                    matches = {item['id'] for item in storage['accounts']} == set(ACCOUNT_IDS)
                    for item in storage['accounts']:
                        enabled = {row['symbol']: row for row in item['positions'] if row['tradeStatus']}
                        matches = matches and set(enabled) == set(selected) and all(
                            (row['currencyAnalysisCode'], row['tradeConfigurationCode']) == baseline[item['id']][name][:2]
                            for name, row in enabled.items())
                    if matches:
                        break
                    if time.monotonic() >= deadline:
                        raise PaperSafetyError('History switch restored runtime but storage confirmation timed out')
                    time.sleep(1)
                preflight_accounts(repository_root, selected)
                emit('paper_history_switch_restored', id=account_id, symbol=symbol,
                     configuration=original[1], accounts=3, enabled_symbols=50,
                     runtime_verified=True, storage_verified=True, account_trade_status=False)
                tef_verified = False
                while time.monotonic() < deadline:
                    current, items = snapshot()
                    analysis = next(item for item in current['analysis'] if item.get('code') == original[0])
                    decision = items[account_id]['positions'][symbol].get('decisionState', {})
                    model = decision.get('teff_model') or {}
                    if source_strategy == 'example_momentum':
                        model = (decision.get('strategyState') or {}).get('example_momentum', {})
                        ready = _number(model.get('previousTimestamp')) and model['previousTimestamp'] > restored_timestamp
                    else:
                        ready = ('tefVal_absMax' if source_strategy == 'MMACDDEFAULT' else 'la_swing0_lsType_prev') in model
                    if _number(analysis.get('lastReceived')) and analysis['lastReceived'] > restored_timestamp and ready:
                        tef_verified = True
                        emit('paper_history_switch_original_strategy_observed', id=account_id, symbol=symbol,
                             strategy=source_strategy, analysis_timestamp=analysis['lastReceived'], model_present=True,
                             model_timestamp_available=source_strategy == 'example_momentum', account_trade_status=False)
                        break
                    time.sleep(2)
                emit('paper_history_switch_finished', id=account_id, symbol=symbol,
                     restored=True, next_bar_original_strategy_observed=tef_verified,
                     elapsed_seconds=time.monotonic()-started, account_trade_status=False)
        except Exception:
            emit('paper_history_switch_recovery_unverified', id=account_id, symbol=symbol,
                 manual_inspection_required=True, mutation_retry=False)
            raise
        finally:
            if active is not client:
                active.close()


def evidence(client, symbols, repository_root = _ROOT):
    selected = _symbols(symbols)
    symbol_evidence = os.environ.get('ATM_PAPER_LOG_EVIDENCE_SYMBOL')
    if symbol_evidence is not None and symbol_evidence not in selected:
        raise PaperSafetyError('Trade-log evidence symbol must be one of the selected symbols')
    _, state = _status(client, selected)
    stored = _read_database(repository_root, include_evidence = True,
                            symbol_evidence = symbol_evidence)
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
