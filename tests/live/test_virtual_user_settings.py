"""Explicit ordinary-GUI virtual settings client; never starts or stops Core.

On kbeeshome, after stopping the other GUI monitor, run with .venv-core:
ATM_VIRTUAL_USER_SETTINGS=confirm ATM_VIRTUAL_USER_MODE=status \
  .venv-core/bin/python tests/run_tests.py test_virtual_user_settings
Modes: status (read only), prepare, enable, clear_mismatched, remove04.
clear_mismatched additionally requires ATM_VIRTUAL_CLEAR_TARGETS as a JSON
object mapping explicitly named virtual account IDs to symbol lists.
Each invocation attaches
to the unique repository MAIN. A restart or uncertain response stops this run;
inspect status before a new explicit invocation. No automatic mutation retries.
"""
import copy
import getpass
import ipaddress
import json
import math
import os
from pathlib import Path
import queue
import sqlite3
import time
import unittest
from contextlib import closing

from paper_accounts import _Vault, _ProtectedFile


ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / 'scripts/live/virtual_accounts.json'
LOG_DIR = ROOT / 'logs/live/core/collection50_20261214_2321'
ACCOUNTS = ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03')
FOURTH = 'ATM_PAPER_04'
FIELDS = ('currencyAnalysisCode', 'tradeConfigurationCode', 'assumedRatio', 'maxAllocatedBalance')
RETIRED_CONFIGS = {'PAPER04_MEASUREMENT_XRP': 'MARKET', 'PAPER04_MEASUREMENT_RKLB': 'ADAPTIVE'}


class SettingsError(RuntimeError):
    """Only bounded, credential-free messages may leave this runner."""


def require(condition, message):
    if not condition:
        raise SettingsError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        raise SettingsError('Required settings file is unavailable or invalid') from None


def load_settings():
    value = read_json(SETTINGS)
    require(isinstance(value, dict) and value.get('version') == 1, 'Invalid settings version')
    configs, policy, assignments = value.get('tradeConfigurations'), value.get('policy'), value.get('assignments')
    require(isinstance(configs, dict) and configs and isinstance(policy, dict) and isinstance(assignments, dict),
            'Invalid settings structure')
    for code, config in configs.items():
        require(type(code) is str and code and len(code) <= 128 and
                all(character.isascii() and (character.isalnum() or character == '_') for character in code)
                and isinstance(config, dict), 'Invalid trade configuration')
    require(policy.get('accountIDs') == list(ACCOUNTS) and
            policy.get('positionCounts') == [51, 51, 50] and
            all(policy.get(key) is True for key in ('preserveHeldPositions', 'preserveAnalyses', 'assignOnlyFlat')),
            'Virtual-only preservation policy is invalid')
    require(policy.get('additionalSymbols') == {ACCOUNTS[0]: ['RKLBUSDT'], ACCOUNTS[1]: ['RKLBUSDT']},
            'Only the first two virtual accounts may add RKLB')
    require(assignments.get('strategies') == ['MMACDDEFAULT', 'SPDDEFAULT', 'example_momentum'] and
            assignments.get('orderTypes') == ['MARKET', 'LIMIT', 'ADAPTIVE'] and assignments.get('roundRobin') is True,
            'Expected ordinary strategy/order matrix is invalid')
    new = policy.get('newPositionSettings')
    require(isinstance(new, dict) and number(new.get('assumedRatio')) and 0 < new['assumedRatio'] <= 1 and
            new.get('maxAllocatedBalance') == 10 and new.get('leverage') == 1 and
            policy.get('additionalAnalysisCodes') == {'RKLBUSDT': 'MEASUREMENT_RKLB_ANALYSIS'},
            'Explicit RKLB cap 10 and leverage 1 are required')
    variants = {variant(config) for config in configs.values()}
    require(variants == {(strategy, order, isolated) for strategy in assignments['strategies']
                         for order in assignments['orderTypes'] for isolated in (False, True)},
            'Trade configurations must cover each strategy, order type and margin type')
    return value


def variant(config):
    strategy = config.get('strategyType')
    if strategy == 'tef':
        strategy = config.get('teff_functionType')
    return strategy, config.get('orderType'), config.get('isolated')


def database():
    """Read account identity and settings only; never opens a writable connection."""
    path = ROOT / 'sys/data/live/core/tm/atmTheta_accounts.db'
    require(path.is_file(), 'Account database is missing')
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute('PRAGMA query_only=ON')
            connection.execute('BEGIN')
            descriptions = connection.execute(
                'SELECT localID,accountType,buid,positionsTableName FROM accountDescriptions').fetchall()
            names = [row['localID'] for row in descriptions]
            require(len(names) == len(set(names)), 'Duplicate stored account identities')
            require(all(type(name) is str for name in names), 'Invalid stored account identity')
            result = {}
            for row in descriptions:
                name = row['localID']
                require(not any(name.casefold() == target.casefold() and name != target
                                for target in (*ACCOUNTS, FOURTH)), 'Ambiguous target account identity')
                if name not in (*ACCOUNTS, FOURTH):
                    continue
                require(row['accountType'] == 'VIRTUAL' and row['buid'] is None and
                        row['positionsTableName'] == 'apt_' + name, 'Target account is not verified virtual')
                table = 'apt_' + name  # Exact fixed account constants, never user SQL identifiers.
                positions = [dict(position) for position in connection.execute(
                    'SELECT symbol,quantity,tradeStatus,currencyAnalysisCode,tradeConfigurationCode,'
                    'assumedRatio,maxAllocatedBalance,leverage,isolated FROM "' + table + '"')]
                require(len({position['symbol'] for position in positions}) == len(positions) and
                        all(number(position['quantity']) and position['tradeStatus'] in (0, 1)
                            for position in positions), 'Invalid stored position settings')
                result[name] = {position['symbol']: position for position in positions}
            require(all(name in result for name in ACCOUNTS), 'An intended virtual account is missing')
            return result
    except SettingsError:
        raise
    except Exception:
        raise SettingsError('Read-only database verification failed') from None


class UserClient:
    """Use existing authenticated GUI IPC without production test endpoints."""
    def __init__(self):
        import psutil
        from common.comm import ipc
        from common.program_config import normalizeProgramConfig
        self.psutil, self.ipc = psutil, ipc
        self.assistants, self.failed = [], False
        self.minimum_observed = 0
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
                    if script.resolve() == (ROOT / 'src/live/core/main.py').resolve():
                        candidates.append(process)
                    break
            except (psutil.Error, OSError):
                continue
        require(len(candidates) == 1, 'Exactly one repository Live Core MAIN must be running')
        self.process = candidates[0]
        self.pid, self.created = self.process.pid, self.process.create_time()
        shared = read_json(ROOT / 'sys/configs/common/system.config')
        self.config = normalizeProgramConfig(shared, 'live-gui', shared['IPC']['authKey'])['IPC']
        self.validate()
        queues = {name: queue.Queue() for name in ('MAIN', 'GUI')}
        try:
            for name in ('MAIN', 'GUI'):
                assistant = ipc.IPCAssistant(name, queues, programID='live-gui',
                                            socketConfig=self.config, remoteReady=False)
                self.assistants.append(assistant)
            self.main, self.gui = self.assistants
            require(self.main.startRemote() and self.gui.startRemote(),
                    'GUI listener is busy; stop the monitor before using this client')
            self.validate()
        except BaseException:
            self.close()
            raise

    def validate(self):
        require(not self.failed and self.process.is_running() and
                abs(self.process.create_time() - self.created) < .1,
                'Core restarted or client stopped; inspect status before continuing')
        host = '127.0.0.1' if self.config['host'] == 'localhost' else self.config['host']
        require(ipaddress.ip_address(host).is_loopback, 'Only loopback GUI IPC is permitted')
        require(any(row.status == self.psutil.CONN_LISTEN and row.laddr and
                    row.laddr.port == self.config['ports']['live-core'] and row.laddr.ip == host
                    for row in self.process.net_connections(kind='tcp')), 'Core listener identity is unverified')

    def pump(self):
        for assistant in self.assistants:
            assistant.processFARs()
            assistant.processFARRs()

    def close(self):
        for assistant in reversed(self.assistants):
            assistant.terminate()
        self.assistants.clear()

    def call(self, function, **parameters):
        allowed = {'verifyPassword', 'addTradeConfiguration', 'updatePositionTraderParams',
                   'updatePositionTradeStatus', 'setAccountTradeStatus', 'removeAccount', 'removeTradeConfiguration',
                   'forceClearPosition'}
        require(function in allowed, 'Unsupported ordinary GUI operation')
        require(function in ('addTradeConfiguration', 'removeTradeConfiguration') or parameters.get('localID') in (*ACCOUNTS, FOURTH),
                'Operation is outside intended virtual accounts')
        require(function != 'removeTradeConfiguration' or parameters.get('tradeConfigurationCode') in RETIRED_CONFIGS,
                'Only the two retired fourth-account configurations may be removed')
        require(function != 'removeAccount' or parameters.get('localID') == FOURTH,
                'Only the fourth virtual account may be removed')
        require(function != 'setAccountTradeStatus' or (parameters.get('localID') in ACCOUNTS and
                parameters.get('newStatus') is True), 'Only the first three virtual masters may be enabled')
        require(function != 'forceClearPosition' or
                (parameters.get('localID'), parameters.get('positionSymbol')) in getattr(self, 'clear_targets', set()),
                'Clear request is outside the explicit virtual target list')
        self.validate()
        responses = []

        def receive(responder, requestID, functionResult):
            if responder != 'live-core/TRADEMANAGER':
                self.failed = True
                responses.append(None)
            else:
                responses.append(functionResult)

        request = self.gui.sendFAR(targetProcess='live-core/TRADEMANAGER', functionID=function,
                                   functionParams=parameters, farrHandler=receive)
        if request is None:
            self.failed = True
            raise SettingsError('GUI dispatch outcome uncertain; no retry')
        deadline = time.monotonic() + self.config['requestTimeout_s'] + 2
        while not responses and time.monotonic() < deadline:
            self.validate()
            self.pump()
            time.sleep(.02)
        if not responses or not isinstance(responses[0], dict) or responses[0].get('result') is not True:
            self.failed = True
            raise SettingsError('GUI operation rejected or uncertain; inspect status, no retry')
        expected = {'verifyPassword': 'VERIFYPASSWORD', 'updatePositionTraderParams': 'UPDATEPOSITIONTRADERPARAMS',
                    'updatePositionTradeStatus': 'UPDATEPOSITIONTRADESTATUS',
                    'setAccountTradeStatus': 'SETACCOUNTTRADESTATUS', 'removeAccount': 'REMOVEACCOUNT',
                    'forceClearPosition': 'FORCECLEARPOSITION'}
        if function in expected:
            require(responses[0].get('responseOn') == expected[function] and
                    responses[0].get('localID') == parameters['localID'], 'Unexpected GUI response operation or identity')
        if 'positionSymbol' in parameters:
            require(responses[0].get('positionSymbol') == parameters['positionSymbol'], 'Unexpected GUI response position')
        self.last_request_completed = time.time()
        if function in ('setAccountTradeStatus', 'removeAccount'):
            self.minimum_observed = self.last_request_completed
        return responses[0]


def snapshot(client, settings, *, fourth_absent=False):
    stored = database()
    observed_accounts = diagnostic_accounts(client)
    require(set(observed_accounts) == set(stored), 'Database and latest diagnostic virtual identities disagree')
    accounts = {}
    for name, positions in stored.items():
        observed = observed_accounts[name]
        accounts[name] = {'tradeStatus': observed['tradeStatus'], 'positions': positions,
                          'diagnosticPositions': observed.get('positions', {})}
    configs = {}
    directory = ROOT / 'sys/data/live/core/tm/tc'
    for code in {row['tradeConfigurationCode'] for positions in stored.values() for row in positions.values()
                 if row.get('tradeConfigurationCode')} | set(settings['tradeConfigurations']):
        require(type(code) is str and code and all(character.isascii() and
                (character.isalnum() or character == '_') for character in code), 'Unsafe existing configuration code')
        path = directory / (code + '.tc')
        if path.is_file():
            config = read_json(path)
            require(isinstance(config, dict), 'Invalid saved ordinary trade configuration')
            configs[code] = config
    analyses = read_json(ROOT / 'sys/data/live/core/tm/cal.json')
    require(isinstance(analyses, dict), 'Existing analysis registrations are unavailable')
    for name in (*ACCOUNTS, FOURTH):
        if name not in accounts:
            continue
        if name == FOURTH:
            require(accounts[name]['tradeStatus'] is False, 'Fourth virtual master must remain OFF')
    if fourth_absent:
        require(FOURTH not in accounts, 'Fourth account removal is not yet confirmed')
    analysis_identity = {code: (row.get('currencySymbol'), row.get('currencyAnalysisConfigurationCode'))
                         for code, row in analyses.items() if isinstance(row, dict)}
    require(len(analysis_identity) == 51 and len(analyses) == 51,
            'Exactly the existing 51 analysis registrations are required')
    if hasattr(client, 'analysis_identity'):
        require(analysis_identity == client.analysis_identity, 'Existing analysis registrations changed')
    else:
        client.analysis_identity = analysis_identity
    for account in settings['accounts']:
        name = account['localID']
        live_positions = accounts[name]['positions']
        expected_symbols = {row['symbol'] for row in account['positions']}
        require(all(symbol in live_positions for symbol in expected_symbols), 'An intended GUI position is missing')
        for row in account['positions']:
            symbol, analysis = row['symbol'], row['currencyAnalysisCode']
            descriptor = analyses.get(analysis)
            require(isinstance(descriptor, dict) and descriptor.get('currencySymbol') == symbol,
                    'Existing analysis registration is unavailable or differs')
            current = live_positions[symbol]
            require(number(current.get('quantity')) and current.get('tradeStatus') in (0, 1),
                    'Invalid stored position state')
            if symbol != 'RKLBUSDT':
                require(current.get('currencyAnalysisCode') == analysis and
                        stored[name].get(symbol, {}).get('currencyAnalysisCode') == analysis,
                        'Original fifty analysis bindings must be preserved')
        require(not any(row.get('tradeStatus') == 1 and symbol not in expected_symbols
                        for symbol, row in live_positions.items()), 'Unexpected enabled virtual position')
    return accounts, configs, stored


def diagnostic_accounts(client):
    """Require complete current-run ordinary diagnostic account snapshots."""
    from common import diagnostics
    cached = getattr(client, 'diagnostic_cache', None)
    if cached and time.monotonic() - cached[0] < 5 and cached[1] >= client.minimum_observed:
        client.validate()
        return copy.deepcopy(cached[2])
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        client.validate()
        client.pump()
        now = time.time()
        report = diagnostics.inspect(ROOT, 'live', max(client.created, now - 180), now)
        live = report.get('liveStatus', {})
        coverage = live.get('coverage', {}).get('accounts', {})
        observed = coverage.get('observedUtc')
        if (coverage.get('status') == 'available' and not coverage.get('reason') and
                number(observed) and max(client.created, client.minimum_observed, now - 90) <= observed <= now):
            run = coverage.get('run')
            require(type(run) is str and '/' not in run and '\\' not in run, 'Diagnostic run identity is invalid')
            metadata = read_json(ROOT / 'logs/live/diagnostics' / run / 'metadata.json')
            owner_pid, owner_created = metadata.get('ownerPid'), metadata.get('ownerCreated')
            require(type(owner_pid) is int and number(owner_created), 'Diagnostic collector identity is missing')
            collector = client.psutil.Process(owner_pid)
            require(collector.is_running() and abs(collector.create_time() - owner_created) < .1 and
                    owner_created >= client.created and client.pid in {parent.pid for parent in collector.parents()} and
                    metadata.get('status') == 'running', 'Diagnostic snapshot belongs to another Core runtime')
            rows = live.get('accounts')
            require(isinstance(rows, list) and all(isinstance(row, dict) and row.get('virtual') is True
                    and type(row.get('tradeStatus')) is bool for row in rows),
                    'Latest account diagnostic identities are not all verified virtual')
            workers = {row.get('worker'): row for row in rows}
            require(len(workers) == len(rows), 'Duplicate diagnostic account workers')
            names = {name: 'a' + diagnostics.trace_id('account', name) for name in (*ACCOUNTS, FOURTH)}
            require(set(workers) <= set(names.values()) and all(names[name] in workers for name in ACCOUNTS),
                    'Diagnostic account identity does not match intended virtual accounts')
            result = {name: workers[worker] for name, worker in names.items() if worker in workers}
            client.diagnostic_cache = time.monotonic(), observed, copy.deepcopy(result)
            return result
        time.sleep(5)
    raise SettingsError('Fresh complete current-run account diagnostics unavailable; no action permitted')


def passwords(settings, include_fourth=False):
    require(getpass.getuser() == 'kbeeshome', 'Existing protected passwords may only be read by kbeeshome')
    protected = _ProtectedFile(LOG_DIR / 'paper_accounts.dpapi').read()
    require(protected is not None, 'Existing virtual password vault is required')
    vault_state = json.loads(protected)
    symbols = vault_state.get('symbols')
    require(isinstance(symbols, list) and len(symbols) == 50 and len(set(symbols)) == 50 and
            set(symbols) == {row['symbol'] for row in settings['accounts'][2]['positions']},
            'Protected vault belongs to a different original symbol selection')
    vault = _Vault(LOG_DIR, symbols)
    require(vault.path.is_file(), 'Existing virtual password vault is required')
    result = {}
    for name in ACCOUNTS:
        entry = vault.state['accounts'].get(name)
        require(isinstance(entry, dict) and type(entry.get('password')) is str and
                0 < len(entry['password']) <= 72, 'An existing virtual password is unavailable')
        result[name] = entry['password']
    if include_fourth:
        protected = _ProtectedFile(ROOT / 'logs/live/core/measurement_paper04.dpapi').read()
        require(protected is not None, 'Existing fourth-account receipt is required')
        receipt = json.loads(protected)
        require(receipt.get('version') == 1 and receipt.get('id') == FOURTH and
                type(receipt.get('password')) is str and 0 < len(receipt['password']) <= 72,
                'Existing fourth-account receipt identity is invalid')
        result[FOURTH] = receipt['password']
    return result


def wait_state(client, settings, predicate):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        state = snapshot(client, settings)
        if predicate(state):
            return state
        time.sleep(.1)
    raise SettingsError('GUI/database verification timed out; inspect status, no mutation retry')


def matches(current, expected):
    return all(current.get(key) == expected[key] for key in FIELDS)


def original_settings(settings, stored):
    """Keep the server's original fifty bindings, ratios and caps in memory only."""
    result = copy.deepcopy(settings)
    result['accounts'] = []
    originals = None
    for index, name in enumerate(ACCOUNTS):
        rows = [dict(position) for symbol, position in sorted(stored[name].items())
                if symbol != 'RKLBUSDT' and position.get('currencyAnalysisCode') is not None]
        require(len(rows) == 50 and all(row.get('tradeConfigurationCode') is not None for row in rows),
                'Exactly fifty original analysis bindings are required in every account')
        symbols = {row['symbol'] for row in rows}
        require(originals is None or originals == symbols, 'Original symbol selections disagree')
        originals = symbols
        if index < 2:
            current = stored[name].get('RKLBUSDT')
            require(current is not None and current.get('currencyAnalysisCode') in (None, 'MEASUREMENT_RKLB_ANALYSIS'),
                    'RKLB position or its existing analysis is invalid')
            new = result['policy']['newPositionSettings']
            rows.append(dict(symbol='RKLBUSDT', currencyAnalysisCode='MEASUREMENT_RKLB_ANALYSIS',
                             tradeConfigurationCode=current.get('tradeConfigurationCode'),
                             assumedRatio=new['assumedRatio'], maxAllocatedBalance=new['maxAllocatedBalance']))
        for row in rows:
            require(number(row['assumedRatio']) and 0 <= row['assumedRatio'] <= 1 and
                    number(row['maxAllocatedBalance']) and row['maxAllocatedBalance'] >= 0,
                    'Existing allocation settings are invalid')
            row['tradeStatus'] = True
        result['accounts'].append({'localID': name, 'positions': rows})
    return result


def plan_settings(settings, state, *, assign=False, preserve_status=False):
    effective = copy.deepcopy(settings)
    accounts, existing, _ = state
    configs = settings['tradeConfigurations']
    # One configuration per matrix cell; public policy, no private account data.
    extra_codes = {code for mapping in settings['policy'].get('additionalTradeConfigurationCodes', {}).values()
                   for code in mapping.values()}
    codes = sorted((code for code in configs if code not in extra_codes), key=lambda code: variant(configs[code]))
    require(len(codes) == 18, 'Exactly eighteen ordinary matrix configurations are required')
    cursor = 0
    held = []
    for account in effective['accounts']:
        name = account['localID']
        for row in account['positions']:
            current = accounts[name]['positions'][row['symbol']]
            if preserve_status:
                # A resume preserves the initial stored stops; preparation still requests ON.
                row['tradeStatus'] = state[2][name][row['symbol']]['tradeStatus'] == 1
            if current['quantity'] != 0:
                require(current.get('currencyAnalysisCode') == row['currencyAnalysisCode'] and
                        current.get('tradeConfigurationCode') in existing, 'Held position binding cannot be verified')
                for key in FIELDS:
                    row[key] = current[key]
                held.append((name, row['symbol']))
            elif assign:
                observation = accounts[name]['diagnosticPositions'].get(row['symbol'])
                if observation is not None and any(observation.get(key) is not False
                        for key in ('orderPending', 'orderUncertain', 'clearPending')):
                    for key in FIELDS:
                        row[key] = current[key]
                    continue
                if row['symbol'] == 'RKLBUSDT':
                    code = settings['policy'].get('additionalTradeConfigurationCodes', {}).get(name, {}).get('RKLBUSDT')
                    require(code in configs and configs[code].get('leverage') == 1,
                            'No explicit ordinary leverage-one RKLB configuration is available')
                    row['tradeConfigurationCode'] = code
                else:
                    row['tradeConfigurationCode'] = codes[cursor % len(codes)]
                    cursor += 1
            else:
                for key in FIELDS:
                    row[key] = current[key]
    return effective, held


def matrix_coverage(state, settings):
    accounts, configs, _ = state
    coverage = set()
    for account in settings['accounts']:
        for row in account['positions']:
            current = accounts[account['localID']]['positions'][row['symbol']]
            configuration = configs.get(current.get('tradeConfigurationCode'))
            if isinstance(configuration, dict):
                coverage.add(variant(configuration))
    expected = {variant(config) for config in settings['tradeConfigurations'].values()}
    return expected & coverage, expected


def prepared(state, settings, *, enabled=False, runtime=True):
    accounts, configs, stored = state
    if any(configs.get(code) != config for code, config in settings['tradeConfigurations'].items()):
        return False
    for account in settings['accounts']:
        name = account['localID']
        if enabled and accounts[name]['tradeStatus'] is not True:
            return False
        for row in account['positions']:
            current = accounts[name]['positions'][row['symbol']]
            persisted = stored[name].get(row['symbol'], {})
            expected_status = row.get('tradeStatus')
            if (not matches(current, row) or not matches(persisted, row) or
                    type(expected_status) is not bool or
                    current.get('tradeStatus') != expected_status or persisted.get('tradeStatus') != expected_status or
                    row['tradeConfigurationCode'] not in configs):
                return False
            if runtime and accounts[name]['diagnosticPositions'].get(row['symbol'], {}).get('tradeStatus') is not expected_status:
                return False
            if row['symbol'] == 'RKLBUSDT' and (current.get('maxAllocatedBalance') != 10 or
                    configs[row['tradeConfigurationCode']].get('leverage') != 1):
                return False
    coverage, expected = matrix_coverage(state, settings)
    if coverage != expected:
        return False
    return True


def emit_status(state, settings, held):
    accounts, configs, stored = state
    output = {'event': 'virtual_user_settings', 'virtualOnly': True,
              'intendedBindings': [len(row['positions']) for row in settings['accounts']],
              'heldBindingsPreserved': len(held), 'prepared': prepared(state, settings),
              'storedPrepared': prepared(state, settings, runtime=False),
              'matrixCells': len(matrix_coverage(state, settings)[0]), 'requiredMatrixCells': 18,
              'accounts': [{'localID': name, 'master': accounts[name]['tradeStatus'],
                            'storedEnabledPositions': sum(stored[name].get(row['symbol'], {}).get('tradeStatus') == 1
                                                          for row in account['positions']),
                            'runtimeEnabledPositions': sum(accounts[name]['diagnosticPositions'].get(row['symbol'], {}).get('tradeStatus') is True
                                                           for row in account['positions']),
                            'runtimeDisabledPositions': sum(accounts[name]['diagnosticPositions'].get(row['symbol'], {}).get('tradeStatus') is False
                                                            for row in account['positions']),
                            'runtimeUnknownPositions': sum(type(accounts[name]['diagnosticPositions'].get(row['symbol'], {}).get('tradeStatus')) is not bool
                                                           for row in account['positions'])}
                           for account in settings['accounts'] for name in (account['localID'],)],
              'fourthPresent': FOURTH in accounts,
              'fourthMasterOff': FOURTH not in accounts or accounts[FOURTH]['tradeStatus'] is False}
    print(json.dumps(output, sort_keys=True))


def wait_completion(client, settings, held, *, enabled=False):
    """Observe after the last request; never repeat a request to repair a result."""
    client.minimum_observed = max(client.minimum_observed, getattr(client, 'last_request_completed', 0))
    deadline = time.monotonic() + 180
    while True:
        state = snapshot(client, settings)
        if prepared(state, settings, enabled=enabled):
            return state
        if time.monotonic() >= deadline:
            emit_status(state, settings, held)
            raise SettingsError('Stored and runtime enabled counts differ or settings are incomplete; no retry')
        time.sleep(5)


def runtime_enable_allowed(state, name, expected):
    account, configs, stored = state[0][name], state[1], state[2]
    current = stored[name].get(expected['symbol'], {})
    observation = account['diagnosticPositions'].get(expected['symbol'], {})
    config = configs.get(current.get('tradeConfigurationCode'), {})
    return (expected.get('tradeStatus') is True and current.get('tradeStatus') == 1 and matches(current, expected) and
            observation.get('tradeStatus') is False and observation.get('code') == expected['currencyAnalysisCode'] and
            observation.get('hasCurrentPrice') is True and observation.get('processingStatus') == 'trading_inactive' and
            observation.get('strategyType') == config.get('strategyType') and
            observation.get('teff_functionType') == config.get('teff_functionType') and
            variant(config)[0] in ('MMACDDEFAULT', 'SPDDEFAULT', 'example_momentum') and
            all(observation.get(key) is True for key in ('tradable', 'currencyAnalysisReady',
                'tradeConfigurationReady', 'openOrderReady', 'marginModeMatches', 'leverageMatches')) and
            all(observation.get(key) is False for key in ('orderPending', 'orderUncertain', 'clearPending')))


def mutation_ready(state, name, row):
    account = state[0][name]
    current = account['positions'][row['symbol']]
    require(current['quantity'] == 0, 'Position became held; stop and inspect status')
    observation = account['diagnosticPositions'].get(row['symbol'])
    if observation is None:
        require(current.get('currencyAnalysisCode') is None and current.get('tradeConfigurationCode') is None and
                current.get('tradeStatus') == 0, 'Position request state is unavailable')
    else:
        require(all(observation.get(key) is False for key in ('orderPending', 'orderUncertain', 'clearPending')),
                'Position has pending or uncertain orders; preserve it and inspect status')


def retired_configurations(stored, *, fourth_removed=False):
    directory = ROOT / 'sys/data/live/core/tm/tc'
    found = {}
    for path in directory.glob('*.tc'):
        config = read_json(path)
        if isinstance(config, dict) and config.get('strategyType') == 'two_symbol_measurement':
            found[path.stem] = config
    require(set(found) == set(RETIRED_CONFIGS), 'Exactly the two known retired strategy references must exist')
    for code, order_type in RETIRED_CONFIGS.items():
        config = found[code]
        require(config.get('orderType') == order_type and config.get('isolated') is True and
                config.get('leverage') == 1 and config.get('strategyParams') == {'enabled': True, 'virtualOnly': True},
                'Retired configuration definition differs from the reviewed fourth-account setup')
        require(not any(position.get('tradeConfigurationCode') == code
                        for name, positions in stored.items() if fourth_removed or name != FOURTH
                        for position in positions.values()), 'A retained account references a retired configuration')
    if fourth_removed:
        require(FOURTH not in stored, 'Fourth account must be absent before configuration cleanup')


def masters_off(state):
    require(all(state[0][name]['tradeStatus'] is False for name in ACCOUNTS),
            'All three virtual masters must be OFF before settings changes or clearing')


def clear_targets(settings):
    try:
        targets = json.loads(os.environ.get('ATM_VIRTUAL_CLEAR_TARGETS', ''))
    except Exception:
        raise SettingsError('Explicit JSON virtual account and symbol lists are required') from None
    require(isinstance(targets, dict) and targets and set(targets) <= set(ACCOUNTS),
            'Clear targets must name only intended virtual accounts')
    intended = {account['localID']: {row['symbol'] for row in account['positions']}
                for account in settings['accounts']}
    selected = set()
    for name, symbols in targets.items():
        require(isinstance(symbols, list) and symbols and all(type(symbol) is str for symbol in symbols) and
                len(symbols) == len(set(symbols)) and set(symbols) <= intended[name],
                'Clear targets must contain distinct intended symbols')
        selected.update((name, symbol) for symbol in symbols)
    return selected


def clear_ready(state, settings, targets):
    masters_off(state)
    require(FOURTH not in state[0] and FOURTH not in state[2], 'Fourth account must already be removed')
    for name in ACCOUNTS:
        observations = state[0][name]['diagnosticPositions']
        require(all(all(row.get(key) is False for key in ('orderPending', 'orderUncertain', 'clearPending'))
                    for row in observations.values()), 'Pending or uncertain orders prohibit virtual clearing')
    for name, symbol in targets:
        current = state[2][name].get(symbol, {})
        observation = state[0][name]['diagnosticPositions'].get(symbol, {})
        code = current.get('tradeConfigurationCode')
        config = state[1].get(code, {})
        require(type(code) is str and code.startswith('USER_') and
                code in settings['tradeConfigurations'] and config == settings['tradeConfigurations'][code],
                'Only positions bound to the approved new USER configurations may be cleared')
        require(number(current.get('quantity')) and current['quantity'] != 0 and
                observation.get('code') == current.get('currencyAnalysisCode') and
                observation.get('strategyType') == config.get('strategyType') and
                observation.get('teff_functionType') == config.get('teff_functionType') and
                all(observation.get(key) is False for key in ('tradeConfigurationReady', 'tradable', 'tradeStatus')) and
                all(observation.get(key) is True for key in
                    ('currencyAnalysisReady', 'openOrderReady', 'hasCurrentPrice')) and
                all(type(observation.get(key)) is bool for key in ('marginModeMatches', 'leverageMatches')),
                'Nonzero position and safe current configuration evidence are required')
        margin_mismatch = (current.get('isolated') in (0, 1) and
                           bool(current['isolated']) != config.get('isolated') and
                           observation['marginModeMatches'] is False)
        leverage_mismatch = (number(current.get('leverage')) and
                             current['leverage'] != config.get('leverage') and
                             observation['leverageMatches'] is False)
        require(margin_mismatch or leverage_mismatch, 'Actual margin or leverage mismatch must be confirmed')


def run(mode):
    require(mode in {'status', 'prepare', 'enable', 'clear_mismatched', 'remove04'}, 'Unsupported virtual settings mode')
    settings = original_settings(load_settings(), database())
    client = UserClient()
    try:
        initial = snapshot(client, settings)
        print(json.dumps({'event': 'virtual_user_target', 'mainPid': client.pid,
                          'mainCreated': client.created, 'guiListenerOwned': True,
                          'readOnlyEvidence': 'sqlite+cal+tc+current_run_diagnostics'}, sort_keys=True))
        effective, held = plan_settings(settings, initial, assign=mode == 'prepare',
                                        preserve_status=mode in ('status', 'enable'))
        if mode == 'status':
            emit_status(initial, effective, held)
            return
        if mode == 'clear_mismatched':
            client.clear_targets = clear_targets(settings)
            client.minimum_observed = time.time()
            clear_ready(snapshot(client, settings), settings, client.clear_targets)
        secrets = passwords(settings, include_fourth=mode == 'remove04')
        for name in ACCOUNTS + ((FOURTH,) if mode == 'remove04' else ()):
            require(name in initial[0], 'Required virtual account is missing')
            snapshot(client, settings)
            result = client.call('verifyPassword', localID=name, password=secrets[name])
            require(result.get('result_detailed', {}).get('isPasswordCorrect') is True,
                    'Existing virtual password verification failed')
        if mode == 'prepare':
            changes = (any(initial[1].get(code) != config for code, config in settings['tradeConfigurations'].items()) or
                       any(not matches(initial[2][account['localID']][row['symbol']], row) or
                           initial[2][account['localID']][row['symbol']]['tradeStatus'] != 1 or
                           any(initial[0][account['localID']]['diagnosticPositions'].get(row['symbol'], {}).get(key) is False
                               for key in ('marginModeMatches', 'leverageMatches'))
                           for account in effective['accounts'] for row in account['positions']))
            if changes:
                masters_off(initial)
            projected = copy.deepcopy(initial)
            projected[1].update(settings['tradeConfigurations'])
            for account in effective['accounts']:
                for row in account['positions']:
                    projected[0][account['localID']]['positions'][row['symbol']].update(row)
            coverage, expected = matrix_coverage(projected, effective)
            require(coverage == expected, 'Not enough current flat positions for the complete ordinary strategy/order matrix')
            for code, config in settings['tradeConfigurations'].items():
                state = snapshot(client, settings)
                existing = state[1].get(code)
                require(existing is None or existing == config, 'Existing configuration differs; manual review required')
                if existing is None:
                    masters_off(state)
                    client.call('addTradeConfiguration', tradeConfigurationCode=code, tradeConfiguration=config)
                    wait_state(client, settings, lambda value: value[1].get(code) == config)
            for account in effective['accounts']:
                name = account['localID']
                for row in account['positions']:
                    state = snapshot(client, settings)
                    current = state[0][name]['positions'][row['symbol']]
                    if not matches(current, row):
                        masters_off(state)
                        mutation_ready(state, name, row)
                        client.call('updatePositionTraderParams', localID=name, password=secrets[name],
                                    positionSymbol=row['symbol'], newCurrencyAnalysisCode=row['currencyAnalysisCode'],
                                    newTradeConfigurationCode=row['tradeConfigurationCode'],
                                    newAssumedRatio=row['assumedRatio'], newMaxAllocatedBalance=row['maxAllocatedBalance'])
                        state = wait_state(client, settings, lambda value: matches(value[0][name]['positions'][row['symbol']], row))
                    if state[0][name]['positions'][row['symbol']]['tradeStatus'] != 1:
                        masters_off(snapshot(client, settings))
                        client.call('updatePositionTradeStatus', localID=name, password=secrets[name],
                                    positionSymbol=row['symbol'], newTradeStatus=True)
                        wait_state(client, settings, lambda value: value[0][name]['positions'][row['symbol']]['tradeStatus'] == 1)
            final = wait_completion(client, effective, held)
        elif mode == 'enable':
            require(prepared(initial, effective, runtime=False), 'Prepare and verify all 152 stored bindings before enabling')
            candidates = {(account['localID'], row['symbol']) for account in effective['accounts']
                          for row in account['positions']
                          if row.get('tradeStatus') is True and
                          initial[2][account['localID']][row['symbol']].get('tradeStatus') == 1 and
                          initial[0][account['localID']]['diagnosticPositions'].get(row['symbol'], {}).get('tradeStatus') is False}
            for account in effective['accounts']:
                name = account['localID']
                for row in account['positions']:
                    if (name, row['symbol']) not in candidates:
                        continue
                    state = snapshot(client, settings)
                    if runtime_enable_allowed(state, name, row):
                        client.call('updatePositionTradeStatus', localID=name, password=secrets[name],
                                    positionSymbol=row['symbol'], newTradeStatus=True)
            verified = wait_completion(client, effective, held)
            for name in ACCOUNTS:
                client.validate()
                stored = database()
                require(set(stored) == set(verified[2]) and
                        prepared((verified[0], verified[1], stored), effective, runtime=False),
                        'Stored settings or virtual identities changed before master enable')
                if verified[0][name]['tradeStatus'] is False:
                    client.call('setAccountTradeStatus', localID=name, password=secrets[name], newStatus=True)
            final = wait_completion(client, effective, held, enabled=True)
        elif mode == 'clear_mismatched':
            remaining = set(client.clear_targets)
            for name, symbol in sorted(client.clear_targets):
                state = snapshot(client, settings)
                clear_ready(state, settings, remaining)
                client.call('forceClearPosition', localID=name, password=secrets[name], positionSymbol=symbol)
                wait_state(client, settings, lambda value: value[2][name][symbol]['quantity'] == 0)
                remaining.remove((name, symbol))
            client.minimum_observed = max(client.minimum_observed, client.last_request_completed)
            final = snapshot(client, settings, fourth_absent=True)
            masters_off(final)
            require(all(final[2][name][symbol]['quantity'] == 0 for name, symbol in client.clear_targets),
                    'Stored flat confirmation failed; no retry')
        else:
            require(prepared(initial, effective, enabled=True), 'Three enabled accounts and 152 bindings must be verified first')
            retired_configurations(initial[2])
            snapshot(client, settings)
            client.call('removeAccount', localID=FOURTH, password=secrets[FOURTH])
            deadline = time.monotonic() + 30
            while True:
                client.validate()
                if FOURTH not in database() and FOURTH not in diagnostic_accounts(client):
                    break
                require(time.monotonic() < deadline, 'Fourth removal unconfirmed; no retry')
                time.sleep(.1)
            final = snapshot(client, settings, fourth_absent=True)
            require(prepared(final, effective, enabled=True), 'Settings changed during fourth removal')
            retired_configurations(final[2], fourth_removed=True)
            for code in RETIRED_CONFIGS:
                state = snapshot(client, settings, fourth_absent=True)
                require(prepared(state, effective, enabled=True), 'Retained settings changed before configuration cleanup')
                require(not any(position.get('tradeConfigurationCode') == code for positions in state[2].values()
                                for position in positions.values()), 'Retired configuration acquired a live binding')
                client.call('removeTradeConfiguration', tradeConfigurationCode=code)
                require(not (ROOT / 'sys/data/live/core/tm/tc' / (code + '.tc')).exists(),
                        'Retired configuration file removal unconfirmed; no retry')
            final = snapshot(client, settings, fourth_absent=True)
        emit_status(final, effective, held)
    finally:
        client.close()  # Release GUI listener before a monitor or ordinary GUI takes over.


class VirtualUserSettingsResumeGuards(unittest.TestCase):
    """Offline regressions for preserving stored stops during an ordinary resume."""

    def fixture(self):
        configs = {}
        for strategy in ('MMACDDEFAULT', 'SPDDEFAULT', 'example_momentum'):
            for order in ('MARKET', 'LIMIT', 'ADAPTIVE'):
                for isolated in (False, True):
                    configs['USER_' + str(len(configs))] = dict(
                        strategyType=strategy, orderType=order, isolated=isolated, leverage=1)
        settings = {'tradeConfigurations': configs, 'policy': {}, 'accounts': []}
        accounts, stored = {}, {}
        cursor = 0
        for index, name in enumerate(ACCOUNTS):
            rows = []
            positions, observations = {}, {}
            symbols = ['SYM' + str(number) + 'USDT' for number in range(50)]
            if index < 2:
                symbols.append('RKLBUSDT')
            for number, symbol in enumerate(symbols):
                code = 'USER_' + str(cursor % 18)
                row = dict(symbol=symbol, currencyAnalysisCode='ANALYSIS_' + symbol,
                           tradeConfigurationCode=code, assumedRatio=.1,
                           maxAllocatedBalance=10 if symbol == 'RKLBUSDT' else 20,
                           tradeStatus=True)
                current = dict(row, quantity=1 if number % 7 == 0 else 0,
                               tradeStatus=int(cursor >= 11), leverage=1,
                               isolated=configs[code]['isolated'])
                positions[symbol] = current
                observations[symbol] = dict(
                    tradeStatus=bool(current['tradeStatus']), code=row['currencyAnalysisCode'],
                    strategyType=configs[code]['strategyType'], teff_functionType=None,
                    hasCurrentPrice=True, processingStatus='trading_inactive', tradable=True,
                    currencyAnalysisReady=True, tradeConfigurationReady=True, openOrderReady=True,
                    marginModeMatches=True, leverageMatches=True,
                    orderPending=False, orderUncertain=False, clearPending=False)
                rows.append(row)
                cursor += 1
            settings['accounts'].append({'localID': name, 'positions': rows})
            accounts[name] = dict(tradeStatus=False, positions=copy.deepcopy(positions),
                                  diagnosticPositions=observations)
            stored[name] = copy.deepcopy(positions)
        return settings, (accounts, copy.deepcopy(configs), stored)

    def test_resume_preserves_141_enabled_and_11_stopped_bindings(self):
        settings, state = self.fixture()
        for account in settings['accounts']:
            for row in account['positions']:
                row.update(tradeConfigurationCode='USER_17', assumedRatio=.9, maxAllocatedBalance=999)
        before = copy.deepcopy(state)
        effective, held = plan_settings(settings, state, preserve_status=True)
        self.assertTrue(held)
        self.assertEqual(state, before)
        statuses = [row['tradeStatus'] for account in effective['accounts'] for row in account['positions']]
        self.assertEqual((statuses.count(True), statuses.count(False)), (141, 11))
        for account in effective['accounts']:
            for row in account['positions']:
                self.assertTrue(matches(state[2][account['localID']][row['symbol']], row))
        self.assertTrue(prepared(state, effective, runtime=False))
        self.assertTrue(prepared(state, effective))
        self.assertFalse(prepared(state, effective, enabled=True))
        enabled_state = copy.deepcopy(state)
        for account in enabled_state[0].values():
            account['tradeStatus'] = True
        self.assertTrue(prepared(enabled_state, effective, enabled=True))
        original, _ = plan_settings(settings, state)
        self.assertFalse(prepared(state, original, runtime=False))

    def test_resume_rejects_changed_stored_runtime_status_or_binding(self):
        settings, state = self.fixture()
        effective, _ = plan_settings(settings, state, preserve_status=True)
        name, symbol = ACCOUNTS[0], 'SYM0USDT'
        cases = ((0, 'positions', 'tradeStatus', 1),
                 (2, None, 'tradeStatus', 1),
                 (0, 'diagnosticPositions', 'tradeStatus', True),
                 (0, 'diagnosticPositions', 'tradeStatus', None),
                 (0, 'positions', 'tradeConfigurationCode', 'USER_1'),
                 (2, None, 'assumedRatio', .2),
                 (2, None, 'maxAllocatedBalance', 21),
                 (2, None, 'currencyAnalysisCode', 'ANALYSIS_OTHER'))
        for location, section, key, value in cases:
            with self.subTest(location=location, section=section, key=key):
                changed = copy.deepcopy(state)
                target = changed[location][name]
                if section is not None:
                    target = target[section]
                target[symbol][key] = value
                self.assertFalse(prepared(changed, effective))

    def test_runtime_enable_never_accepts_an_initially_stopped_symbol(self):
        settings, state = self.fixture()
        effective, _ = plan_settings(settings, state, preserve_status=True)
        name = ACCOUNTS[0]
        stopped, enabled = effective['accounts'][0]['positions'][0], effective['accounts'][0]['positions'][11]
        state[2][name][stopped['symbol']]['tradeStatus'] = 1
        self.assertFalse(runtime_enable_allowed(state, name, stopped))
        state[0][name]['diagnosticPositions'][enabled['symbol']]['tradeStatus'] = False
        self.assertTrue(runtime_enable_allowed(state, name, enabled))


class VirtualUserSettings(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_VIRTUAL_USER_SETTINGS') == 'confirm',
                         'Explicit virtual user settings invocation required')
    def test_apply_user_settings(self):
        try:
            run(os.environ.get('ATM_VIRTUAL_USER_MODE', 'status'))
        except SettingsError as error:
            self.fail(str(error))
        except Exception:
            self.fail('Virtual settings operation stopped; inspect sanitized status before retrying')
