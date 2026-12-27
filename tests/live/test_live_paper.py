"""Explicit, opt-in paper setup against the already running Live Core.

Only invoke through tests/run_tests.py test_live_paper. ATM_PAPER=confirm is
required, and ATM_PAPER_MODE selects status (default), scale, model_prepare,
analysis_configure, analysis_status, accounts, resume_accounts, resume_virtual_only,
account_status, history_inspect, history_switch or monitor.
ATM_PAPER_LIMIT=1..50 bounds incremental analysis creation (default 1).
No shutdown, real-account activation, process launch, or automatic mutation retry.

Only monitor/account_status may opt into ATM_PAPER_ALLOW_MIXED_READ_ONLY=confirm.
Those two read-only modes may also select a manual target using the complete
ATM_PAPER_TARGET_PID + ATM_PAPER_TARGET_CREATED pair. Path, loopback listener,
process creation time and the fixed 50-symbol collection remain validated.
resume_virtual_only separately requires that PID/time pair and
ATM_PAPER_CONFIRM_VIRTUAL_RESUME=confirm; the mixed observation flag is forbidden.
ATM_PAPER_SERVER_RESUME=confirm additionally selects the existing Linux server
layout: all 50 position switches in each virtual01..03 must already be ON,
with the original analysis/strategy bindings and the guarded extra RKLB collection.
It changes only those three master switches once; virtual04 is outside this mode.
ATM_PAPER_MONITOR_MEASUREMENT=confirm adds guarded virtual04 observation to the
same monitor client; mixed-read confirmation and ATM_MULTI_EXTRA_RKLB=confirm
are required. Do not run the separate virtual04 monitor concurrently.
ATM_PAPER_INSPECTION=confirm additionally persists sanitized 30-second Linux
samples in logs/live/core/paper_samples_YYYYMMDD.jsonl with singleton ownership.

Fresh Linux attachment requires ATM_PAPER_CONFIRM_ATTACH=confirm,
ATM_MULTI_EXTRA_RKLB=confirm and the explicit PID/time pair. Only status, scale,
preflight, analysis_attach and accounts accept this authorization. analysis_attach
uses the fifty saved PAPER_A01..50 configurations plus SMA20 for RKLB, validates
existing model files, and never generates weights. It requires empty paper
analysis registrations; a partial failure requires manual inspection, not retry.
"""
import copy
import errno
import ipaddress
import json
import math
import os
from pathlib import Path
import queue
import sys
import time
import unittest
from unittest.mock import MagicMock, Mock, mock_open, patch


ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / 'logs/live/core/collection50_20261214_2321'
MODES = {'status', 'scale', 'model_prepare', 'analysis_configure',
         'analysis_status', 'accounts', 'resume_accounts', 'account_status', 'monitor', 'preflight',
         'history_inspect', 'history_switch', 'resume_virtual_only'}
MODES.add('analysis_attach')
ATTACH_MODES = {'status', 'scale', 'analysis_attach', 'accounts', 'preflight'}
READ_ONLY_QUERIES = {'getAnalyzerStatus', 'getPaperTestStatus', 'getMeasurementPaperStatus'}
OBSERVATION_MODES = {'monitor', 'account_status'}


def measurement_observation(mode, environment=None):
    environment = os.environ if environment is None else environment
    flag = environment.get('ATM_PAPER_MONITOR_MEASUREMENT')
    if flag is None:
        return False
    if (flag != 'confirm' or mode != 'monitor'
            or environment.get('ATM_PAPER_ALLOW_MIXED_READ_ONLY') != 'confirm'
            or environment.get('ATM_MULTI_EXTRA_RKLB') != 'confirm'
            or environment.get('ATM_MEASUREMENT_PAPER') == 'confirm'):
        raise ValueError('Combined virtual04 observation requires monitor and both read-only confirmations; do not run the separate virtual04 monitor')
    return True


def measurement_monitor_sample(client, token=None, *, state_sink=None):
    from test_live_measurement_paper import guarded_status, emit_status
    state = client.call('getMeasurementPaperStatus')
    if not isinstance(state, dict) or state.get('result') is not True:
        raise RuntimeError('Virtual04 read-only evidence unavailable')
    if state.get('exists') is False:
        if token is not None:
            raise RuntimeError('Previously observed virtual04 disappeared')
        emit_status({'exists': False})
        if state_sink is not None:
            state_sink(state)
        return None
    guarded_status(state, token=token)
    emit_status(state)
    if state_sink is not None:
        state_sink(state)
    return state['runtimeToken']


def collection_matches(settings, symbols, mode, environment=None):
    environment = os.environ if environment is None else environment
    server_resume = server_resume_mode(mode, environment)
    original = set(symbols)
    flag = environment.get('ATM_MULTI_EXTRA_RKLB')
    if flag is not None and (flag != 'confirm' or mode not in
            ('monitor', 'account_status', 'resume_virtual_only') and not
            (mode in ATTACH_MODES and environment.get('ATM_PAPER_CONFIRM_ATTACH') == 'confirm')):
        raise ValueError('Extra RKLB requires confirm in an authorized observation or resume mode')
    if len(symbols) != 50 or len(original) != 50:
        raise ValueError('Original fifty-symbol selection must remain unchanged')
    allowed = [original]
    if flag == 'confirm':
        if 'RKLBUSDT' in original:
            raise ValueError('RKLB must be outside the original selection')
        allowed.append(original | {'RKLBUSDT'})
        if server_resume:
            allowed = [original | {'RKLBUSDT'}]
        if mode in ATTACH_MODES and environment.get('ATM_PAPER_CONFIRM_ATTACH') == 'confirm':
            allowed = [original | {'RKLBUSDT'}]
    for key in ('collectingStream', 'collectingHistorical'):
        if {symbol for symbol, value in settings.items() if value.get(key, False)} not in allowed:
            return False
    return True


def server_resume_mode(mode, environment=None):
    """Only the explicitly selected Linux server resume may use the all-ON layout."""
    environment = os.environ if environment is None else environment
    if 'ATM_PAPER_SERVER_RESUME' not in environment:
        return False
    if (environment.get('ATM_PAPER_SERVER_RESUME') != 'confirm'
            or environment.get('ATM_PAPER') != 'confirm'
            or environment.get('ATM_PAPER_MODE') != 'resume_virtual_only'
            or mode != 'resume_virtual_only'
            or environment.get('ATM_PAPER_CONFIRM_VIRTUAL_RESUME') != 'confirm'
            or environment.get('ATM_MULTI_EXTRA_RKLB') != 'confirm'
            or 'ATM_PAPER_ALLOW_MIXED_READ_ONLY' in environment
            or os.name != 'posix' or sys.platform != 'linux'
            or manual_target('account_status', environment) is None):
        raise ValueError('Server resume requires Linux, its explicit mode, PID/time and every virtual/RKLB confirmation')
    return True


def virtual_resume_target(environment = None):
    """Separate, explicit authorization; observation target rules stay unchanged."""
    environment = os.environ if environment is None else environment
    if environment.get('ATM_PAPER_CONFIRM_VIRTUAL_RESUME') != 'confirm':
        raise ValueError('Virtual resume requires explicit confirmation')
    if 'ATM_PAPER_ALLOW_MIXED_READ_ONLY' in environment:
        raise ValueError('Virtual resume cannot use the mixed observation environment flag')
    # Reuse the strict pair parser without granting mutation to observation modes.
    target = manual_target('account_status', environment)
    if target is None:
        raise ValueError('Virtual resume requires an explicit PID and creation time')
    server_resume_mode('resume_virtual_only', environment)
    return target


def manual_target(mode, environment = None):
    """An explicit PID/time pair can select only a read-only observer target."""
    environment = os.environ if environment is None else environment
    pid = environment.get('ATM_PAPER_TARGET_PID')
    created = environment.get('ATM_PAPER_TARGET_CREATED')
    if pid is None and created is None:
        return None
    if mode not in OBSERVATION_MODES or pid is None or created is None:
        raise ValueError('Manual target requires both PID and creation time in an observation mode')
    if not isinstance(pid, str) or not pid.isascii() or not pid.isdecimal() or int(pid) <= 0:
        raise ValueError('Invalid manual target PID')
    try:
        created = float(created)
    except (TypeError, ValueError):
        raise ValueError('Invalid manual target creation time') from None
    if not math.isfinite(created) or created <= 0:
        raise ValueError('Invalid manual target creation time')
    return {'main': int(pid), 'created': created, 'selection_count': 50}


def attach_target(mode, environment=None):
    environment = os.environ if environment is None else environment
    if 'ATM_PAPER_CONFIRM_ATTACH' not in environment:
        return None
    if (environment.get('ATM_PAPER_CONFIRM_ATTACH') != 'confirm' or mode not in ATTACH_MODES
            or environment.get('ATM_MULTI_EXTRA_RKLB') != 'confirm'
            or 'ATM_PAPER_ALLOW_MIXED_READ_ONLY' in environment):
        raise ValueError('Fresh paper attachment requires its explicit mode and confirmations')
    target = manual_target('account_status', environment)
    if target is None:
        raise ValueError('Fresh paper attachment requires explicit PID and creation time')
    return target


def mixed_observation(mode, environment = None):
    environment = os.environ if environment is None else environment
    flag = environment.get('ATM_PAPER_ALLOW_MIXED_READ_ONLY')
    if flag is None:
        return False
    if flag != 'confirm' or mode not in OBSERVATION_MODES:
        raise ValueError('Mixed account observation requires confirm in monitor or account_status mode')
    return True


class ReadOnlyQueryTimeout(RuntimeError):
    """Only a confirmed read timeout can be a missing monitor sample."""
    def __init__(self, function_id, timeout_kind):
        self.safe_diagnostics = {'paper_stage': 'paper_diagnostic', 'paper_function': function_id,
                                 'paper_outcome': timeout_kind, 'paper_mutation': False}
        super().__init__('Read-only IPC query timed out')


def emit(event, **values):
    """Only deliberately selected evidence belongs in this stream."""
    print(json.dumps({'event': event, 'observerEpochSeconds': time.time(), **values}, ensure_ascii=True,
                     allow_nan=False), flush=True)


def resume_accounts(client, symbols, launch):
    """Only restore the three previously running virtual account switches after a restart."""
    from paper_accounts import (ACCOUNT_IDS, _Vault, _account_prepared, _expected_positions,
                                _status, _virtual_call, _wait, preflight_accounts, PaperSafetyError)
    path = LOG_DIR / f'ctx{launch}_pre_status.jsonl'
    with (LOG_DIR / f'launch_{launch}.json').open(encoding='utf-8-sig') as source:
        target = json.load(source)
    with path.open(encoding='utf-8-sig') as source:
        records = [json.loads(line) for line in source if line.strip()]
    reports = [row for row in records if row.get('event') == 'paper_account_evidence']
    if (target['main'] != client.pid or target['created'] != client.created or
            not any(row.get('event') == 'paper_target_validated' and row.get('pid') == target['previous']
                    and row['observerEpochSeconds'] < target['launch_epoch'] for row in records)):
        raise PaperSafetyError('Pre-restart evidence belongs to another launch')
    if len(reports) != 1 or reports[0]['result'] is not True or not 0 < time.time()-reports[0]['observerEpochSeconds'] < 1800:
        raise PaperSafetyError('Recent pre-restart account evidence required')
    previous = {row['id']: row for row in reports[0]['runtime']['items']}
    stored = {row['id']: row for row in preflight_accounts(ROOT, symbols)['accounts']}
    outer, state = _status(client, symbols)
    current = {row['id']: row for row in state['items']}
    vault = _Vault(LOG_DIR, symbols).state['accounts']
    if any(set(group) != set(ACCOUNT_IDS) for group in (previous, stored, current, vault)):
        raise PaperSafetyError('Only the complete existing virtual account set can resume')
    if {(row['code'], row['symbol']) for row in outer['analysis']} != {('PAPER_'+s, s) for s in symbols}:
        raise PaperSafetyError('Paper analysis selection changed')
    switches = {}
    for index, name in enumerate(ACCOUNT_IDS):
        old, account = previous[name], current[name]
        if (old['tradeStatus'] is not True or old['virtual'] is not True or old['virtualServerConfirmed'] is not True
                or old['enabledOutsideSelection'] or account['tradeStatus'] is not False
                or not _account_prepared(account, _expected_positions(index, symbols))
                or not account['assets']['USDT']['crossWalletBalance'] > 0
                or vault[name]['funding'] != 'complete' or not vault[name]['password']):
            raise PaperSafetyError('Paper account is not ready to resume')
        persisted = {p['symbol']: bool(p['tradeStatus']) for p in stored[name]['positions']}
        switches[name] = {s: account['positions'][s]['tradeStatus'] for s in symbols}
        if any(type(flag) is not bool or flag is not persisted[s] or
               (flag and old['positions'][s]['tradeStatus'] is not True) for s, flag in switches[name].items()):
            raise PaperSafetyError('Refusing to reactivate a stopped paper position')
    for name in ACCOUNT_IDS:
        _virtual_call(client, name, 'setAccountTradeStatus', password=vault[name]['password'], newStatus=True)
        emit('paper_account_resumed', id=name, virtual=True, enabled=sum(switches[name].values()))
    _, after = _wait(client, symbols, lambda outer, value: len(value['items']) == 3 and
                     all(item['tradeStatus'] for item in value['items']), 'existing accounts resumed')
    if any(flag is False and row['positions'][s]['tradeStatus'] is not False
           for row in after['items'] for s, flag in switches[row['id']].items()):
        raise PaperSafetyError('Unexpected position activation on resume')


def resume_virtual_only(client, symbols):
    """Resume existing virtual masters once, preserving every position switch."""
    from paper_accounts import (ACCOUNT_IDS, TRADE_CODES, _Vault, _account_prepared,
                                _expected_positions, _read_database, _status, _call,
                                _symbols, _number, trade_configurations, PaperSafetyError)
    target = virtual_resume_target()
    if (not getattr(client, 'resume_virtual_only', False) or
            (client.pid, client.created) != (target['main'], target['created'])):
        raise PaperSafetyError('Virtual resume target does not match the explicit identity')
    selected = _symbols(symbols)
    server_resume = server_resume_mode(getattr(client, 'mode', None))
    baseline = None
    resumed = set()
    vault = _Vault(LOG_DIR, selected).state['accounts']
    if set(vault) != set(ACCOUNT_IDS) or any(
            not isinstance(vault[name], dict) or vault[name].get('funding') != 'complete' or
            not isinstance(vault[name].get('password'), str) or
            not 0 < len(vault[name]['password']) <= 72 for name in ACCOUNT_IDS):
        raise PaperSafetyError('Complete protected virtual funding evidence is required')

    def verify():
        if server_resume and (not server_resume_mode(getattr(client, 'mode', None)) or
                (client.pid, client.created) != (target['main'], target['created'])):
            raise PaperSafetyError('Server resume authorization or target identity changed')
        outer, state = _status(client, selected, allow_mixed_read_only=True)
        storage = _read_database(ROOT, allow_mixed_read_only=True)
        stored = {row['id']: row for row in storage['accounts']}
        accounts = {row['id']: row for row in state['items']}
        analyses = outer.get('analysis')
        configs = state.get('tradeConfigurations')
        if (set(accounts) != set(ACCOUNT_IDS) or set(stored) != set(ACCOUNT_IDS) or
                len(storage['accounts']) != 3 or storage.get('result') is not True or
                storage.get('databaseReadOnly') is not True or
                not isinstance(analyses, list) or len(analyses) != 50 or
                {(row.get('code'), row.get('symbol')) for row in analyses} !=
                {('PAPER_'+s, s) for s in selected} or not isinstance(configs, dict) or
                any(configs.get(code) != trade_configurations()[code] for code in TRADE_CODES)):
            raise PaperSafetyError('Virtual resume selection or configuration evidence changed')
        if server_resume and any(row.get('configurationCode') != 'PAPER_A%02d' % index
                for index, symbol in enumerate(selected, 1)
                for row in analyses if row.get('symbol') == symbol):
            raise PaperSafetyError('Server resume requires the original fifty analysis configurations')
        switches = {}
        for index, name in enumerate(ACCOUNT_IDS):
            account = accounts[name]
            if (account['tradeStatus'] is not (name in resumed) or
                    not _account_prepared(account, _expected_positions(index, selected), enabled=server_resume)):
                raise PaperSafetyError('Virtual resume requires the expected prepared account state')
            balance = account['assets']['USDT']['crossWalletBalance']
            rows = stored[name]['positions']
            if (not _number(balance) or balance <= 0 or
                    any(not isinstance(row.get('symbol'), str) or not row['symbol'].strip() or
                        row.get('tradeStatus') not in (0, 1)
                        for row in rows) or
                    len({row['symbol'] for row in rows}) != len(rows) or
                    not set(selected).issubset({row['symbol'] for row in rows}) or
                    any(row['tradeStatus'] != 0 for row in rows if row['symbol'] not in selected)):
                raise PaperSafetyError('Virtual balance or stored position evidence is invalid')
            persisted = {row['symbol']: row for row in rows}
            switches[name] = {}
            for symbol in selected:
                flag = account['positions'][symbol].get('tradeStatus')
                row = persisted[symbol]
                if (type(flag) is not bool or row.get('tradeStatus') not in (0, 1) or
                        flag != bool(row['tradeStatus']) or
                        row.get('currencyAnalysisCode') != 'PAPER_'+symbol or
                        row.get('tradeConfigurationCode') != TRADE_CODES[index]):
                    raise PaperSafetyError('Virtual runtime and stored position switches differ')
                switches[name][symbol] = flag
            if not server_resume:
                protected = ('KAVAUSDT', 'EGLDUSDT') if index == 0 else ('EGLDUSDT',)
                if any(switches[name].get(symbol) is not False for symbol in protected):
                    raise PaperSafetyError('Protected stopped virtual positions must remain disabled')
        if baseline is not None and switches != baseline:
            raise PaperSafetyError('Virtual position switches changed during resume')
        return switches

    try:
        baseline = verify()  # All three masters must be OFF before any request.
        for name in ACCOUNT_IDS:
            verify()  # Full virtual-only evidence immediately before each request.
            _call(client, 'setAccountTradeStatus', localID=name,
                  password=vault[name]['password'], newStatus=True)
            resumed.add(name)
            verify()  # No polling, mutation retry, repair, or other command.
            emit('paper_account_resumed', id=name, virtual=True, enabled=sum(baseline[name].values()))
    except Exception:
        client.failed = True
        raise


def safe_error(error):
    """Report only static local guard messages and numeric/location diagnostics."""
    trace = error.__traceback__
    while trace is not None and trace.tb_next is not None:
        trace = trace.tb_next
    reason = 'Raw error text omitted'
    safe_sources = {Path(__file__).resolve(), Path(__file__).resolve().with_name('paper_sampling.py')}
    if trace is not None and Path(trace.tb_frame.f_code.co_filename).resolve() in safe_sources:
        message = str(error)
        if type(error) in (RuntimeError, ValueError) and message in trace.tb_frame.f_code.co_consts and len(message) <= 180:
            reason = message
    details = {'error_type': type(error).__name__, 'reason': reason,
            'errno': error.errno if isinstance(error, OSError) and type(error.errno) is int else None,
            'winerror': getattr(error, 'winerror', None) if type(getattr(error, 'winerror', None)) is int else None,
            'filename': Path(trace.tb_frame.f_code.co_filename).name if trace is not None else None,
            'lineno': trace.tb_lineno if trace is not None else None}
    from paper_accounts import PaperCallError
    if isinstance(error, (PaperCallError, ReadOnlyQueryTimeout)):
        values = error.safe_diagnostics
        # Copy only recognized values from our concrete exception classes.
        for key, allowed in (
                ('paper_stage', {'paper_diagnostic', 'paper_virtual_mutation'}),
                ('paper_function', READ_ONLY_QUERIES | {'addAccount', 'verifyPassword', 'transferBalance',
                    'updateAllocationRatio', 'addTradeConfiguration', 'updatePositionTraderParams',
                    'updatePositionTradeStatus', 'setAccountTradeStatus'}),
                ('paper_outcome', {'uncertain', 'rejected', 'remote_read_timeout', 'local_read_deadline'})):
            if type(values.get(key)) is str and values[key] in allowed:
                details[key] = values[key]
        if type(values.get('paper_mutation')) is bool:
            details['paper_mutation'] = values['paper_mutation']
    return details


def checked_monitor_contention(error, client):
    """Only an occupied loopback GUI listener may excuse a read-only sample."""
    if (not isinstance(error, OSError) or
            getattr(error, '_paper_stage', None) != 'live-gui IPC listener setup' or
            getattr(error, '_paper_gui_port', None) != client.config['ports']['live-gui'] or
            getattr(error, '_paper_gui_host', None) != client.config['host'] or
            not (error.errno == errno.EADDRINUSE or getattr(error, 'winerror', None) == 10048)):
        return False
    # Recheck identity and collection guards even while yielding the GUI port.
    client.validate()
    host = '127.0.0.1' if client.config['host'] == 'localhost' else client.config['host']
    return any(connection.status == client.psutil.CONN_LISTEN and connection.laddr and
               connection.laddr.ip == host and ipaddress.ip_address(connection.laddr.ip).is_loopback and
               connection.laddr.port == client.config['ports']['live-gui'] and
               connection.pid is not None and connection.pid != os.getpid()
               for connection in client.psutil.net_connections(kind='tcp'))


def selection():
    with (LOG_DIR / 'selection.jsonl').open(encoding='utf-8') as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    summaries = [item for item in records if item.get('event') == 'selection_summary']
    records = [item for item in records if item.get('event') == 'selection']
    if len(records) != 50 or len(summaries) != 1:
        raise ValueError('Expected the fixed 50-symbol selection')
    if {item.get('rank') for item in records} != set(range(1, 51)):
        raise ValueError('Selection ranks are invalid')
    symbols = [item['symbol'] for item in sorted(records, key=lambda item: item['rank'])]
    if summaries[0].get('symbols') != symbols:
        raise ValueError('Selection summary differs from ranked selection')
    if len(set(symbols)) != 50 or any(not isinstance(symbol, str) or
            not 0 < len(symbol) <= 64 or not symbol.isascii() or
            not symbol.isalnum() for symbol in symbols):
        raise ValueError('Selection symbols are invalid')
    return symbols


def log_bytes():
    total = sum(path.stat().st_size for path in (ROOT / 'logs').rglob('*') if path.is_file())
    if total >= 20_000_000_000:
        raise RuntimeError('20 GB log ceiling reached; no deletion or shutdown attempted')
    return total


class LiveClient:
    """One request at a time; uncertain dispatch poisons further commands."""
    def __init__(self, symbols, connect=True, *, mode=None, allow_mixed_read_only=False):
        import psutil
        from common.comm import ipc
        from common.program_config import normalizeProgramConfig

        self.ipc = ipc
        self.psutil = psutil
        self.mode = mode
        server_resume_mode(mode)
        self.observe_measurement = measurement_observation(mode)
        if type(allow_mixed_read_only) is not bool or (allow_mixed_read_only and mode not in OBSERVATION_MODES):
            raise ValueError('Mixed account observation requires an observation mode')
        self.read_only = mode in OBSERVATION_MODES
        self.resume_virtual_only = mode == 'resume_virtual_only'
        self.resumed_requests = set()
        self.allow_mixed_read_only = allow_mixed_read_only
        self.symbols = symbols
        self.assistants = []
        self.failed = False
        self.attempted_mutations = 0
        self.operation = 'connect'
        self.stage = 'launch identity validation'
        self.log_size = log_bytes()
        attached = attach_target(mode)
        launch = attached or (virtual_resume_target() if self.resume_virtual_only else manual_target(mode))
        launch_record = 'explicit_read_only_target'
        if launch is None:
            candidates = [path for path in LOG_DIR.glob('launch_*.json')
                          if path.stem.removeprefix('launch_').isdigit()]
            if not candidates:
                raise ValueError('No launch identity record')
            launch_path = max(candidates, key=lambda path: int(path.stem.removeprefix('launch_')))
            with launch_path.open(encoding='utf-8') as stream:
                launch = json.load(stream)
            launch_record = launch_path.name
        elif len(symbols) != 50 or len(set(symbols)) != 50:
            raise ValueError('Manual observation requires the fixed 50-symbol selection')
        if self.resume_virtual_only:
            launch_record = 'explicit_virtual_resume_target'
        elif attached is not None:
            launch_record = 'explicit_fresh_paper_target'
        self.pid = int(launch['main'])
        self.created = float(launch['created'])
        if self.pid <= 0 or not math.isfinite(self.created) or self.created <= 0:
            raise ValueError('Invalid launch identity')
        if launch.get('selection_count') != 50:
            raise ValueError('Launch selection count mismatch')
        self.process = psutil.Process(self.pid)
        with (ROOT / 'sys/configs/common/system.config').open(encoding='utf-8') as stream:
            shared = json.load(stream)
        self.config = normalizeProgramConfig(shared, 'live-gui', shared['IPC']['authKey'])['IPC']
        self.validate()
        if not connect:
            return
        queues = {name: queue.Queue() for name in ('MAIN', 'GUI')}
        try:
            for name in ('MAIN', 'GUI'):
                assistant = ipc.IPCAssistant(name, queues, programID='live-gui',
                                            socketConfig=self.config, remoteReady=False)
                # Transport diagnostics must never echo sensitive FAR parameters.
                assistant._IPCAssistant__logger = lambda *args, **kwargs: None
                self.assistants.append(assistant)
            self.main, self.gui = self.assistants
            self.stage = 'live-gui IPC listener setup'
            if not self.main.startRemote() or not self.gui.startRemote():
                raise RuntimeError('GUI IPC endpoint unavailable')
            self.validate()
            emit('paper_target_validated', pid=self.pid, created=self.created,
                 launch_record=launch_record, symbols=len(symbols),
                 log_bytes=self.log_size, shutdown=False, real_trading=False)
        except BaseException as error:
            error._paper_stage = self.stage
            error._paper_operation = self.operation
            error._paper_gui_port = self.config['ports']['live-gui']
            error._paper_gui_host = self.config['host']
            self.close()
            raise

    def validate(self):
        self.stage = 'target process and loopback listener validation'
        process = self.process
        if not process.is_running() or abs(process.create_time() - self.created) > 0.1:
            raise RuntimeError('Target process identity changed')
        command = process.cmdline()
        executable = Path(command[0]).stem.lower() if command else ''
        version = executable.removeprefix('python')
        if not command or not (executable in ('python', 'pythonw') or
                (os.name == 'posix' and executable.startswith('python') and version
                 and version.replace('.', '').isascii()
                 and version.replace('.', '').isdecimal())):
            raise RuntimeError('Target is not Python MAIN')
        arguments = command[1:]
        while arguments and arguments[0] in {'-u', '-B', '-E', '-I', '-s', '-S', '-O', '-OO', '-q'}:
            arguments = arguments[1:]
        if not arguments:
            raise RuntimeError('Target script unavailable')
        script = Path(arguments[0])
        if not script.is_absolute():
            script = Path(process.cwd()) / script
        if script.resolve() != (ROOT / 'src/live/core/main.py').resolve():
            raise RuntimeError('Target is not this repository Live Core MAIN')
        host = '127.0.0.1' if self.config['host'] == 'localhost' else self.config['host']
        if not any(connection.status == self.psutil.CONN_LISTEN and connection.laddr and
                   connection.laddr.port == self.config['ports']['live-core'] and
                   connection.laddr.ip == host and
                   ipaddress.ip_address(connection.laddr.ip).is_loopback
                   for connection in process.net_connections(kind='tcp')):
            raise RuntimeError('Target does not own Live Core listener')
        with (ROOT / 'sys/configs/live/core/dmConfig_cSymbols.config').open(encoding='utf-8') as stream:
            settings = json.load(stream)
        if not isinstance(settings, dict) or any(not isinstance(value, dict) or
                any(type(value.get(key, False)) is not bool
                    for key in ('collectingStream', 'collectingHistorical'))
                for value in settings.values()):
            raise ValueError('Invalid collection flags')
        if not self.collection_matches(settings):
            raise RuntimeError('Collection flags differ from the authorized fixed selection')

    def collection_matches(self, settings):
        return collection_matches(settings, self.symbols, getattr(self, 'mode', None))

    def pump(self):
        for assistant in self.assistants:
            assistant.processFARs()
            assistant.processFARRs()

    def call(self, functionID, **params):
        started = time.monotonic()
        self._last_call_outcome = 'validation_or_transport_error'
        self._last_call_timings = {'validation_ms': None, 'response_wait_ms': None}
        outcome = 'validation_or_transport_error'
        try:
            result = self._call(functionID, **params)
            outcome = 'accepted' if result.get('result') is True else 'rejected'
            return result
        except ReadOnlyQueryTimeout as error:
            outcome = error.safe_diagnostics['paper_outcome']
            raise
        finally:
            if functionID in READ_ONLY_QUERIES:
                emit('paper_read_query', function=functionID, outcome=outcome,
                     failure_kind=self._last_call_outcome if outcome == 'validation_or_transport_error' else None,
                     elapsed_ms=(time.monotonic()-started)*1000,
                     **self._last_call_timings,
                     mutation=False, mutation_retry=False)

    def _call(self, functionID, **params):
        self.operation = functionID
        if self.failed:
            raise RuntimeError('IPC client stopped after an uncertain request; no retry')
        if functionID == 'getMeasurementPaperStatus' and (
                params or not getattr(self, 'read_only', False)
                or not getattr(self, 'allow_mixed_read_only', False)
                or not getattr(self, 'observe_measurement', False)
                or not measurement_observation(getattr(self, 'mode', None))):
            raise ValueError('Virtual04 query requires the combined monitor opt-in and no arguments')
        virtual_resume = getattr(self, 'resume_virtual_only', False)
        if virtual_resume:
            if functionID == 'getPaperTestStatus':
                if params != {'symbols': list(self.symbols), 'allowMixedReadOnly': True}:
                    raise ValueError('Virtual resume permits only the complete virtual diagnostic')
            elif functionID == 'setAccountTradeStatus':
                if (set(params) != {'localID', 'password', 'newStatus'} or
                        params.get('localID') not in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03') or
                        params.get('newStatus') is not True or
                        not isinstance(params.get('password'), str) or not 0 < len(params['password']) <= 72 or
                        params['localID'] in self.resumed_requests):
                    raise ValueError('Virtual resume permits each fixed virtual master ON only once')
            else:
                raise ValueError('Function is outside the virtual resume allowlist')
        allowed = {'getAnalyzerStatus', 'setAnalyzerCount', 'getPaperTestStatus', 'getMeasurementPaperStatus',
                   'addCurrencyAnalysisConfiguration', 'addCurrencyAnalysis', 'addTradeConfiguration',
                   'addAccount', 'verifyPassword', 'transferBalance', 'updateAllocationRatio',
                   'updatePositionTraderParams', 'updatePositionTradeStatus', 'setAccountTradeStatus'}
        if functionID not in allowed:
            raise ValueError('Function is outside paper runner allowlist')
        if getattr(self, 'read_only', False) and functionID not in READ_ONLY_QUERIES:
            raise ValueError('Observation client permits read-only queries only')
        if params.get('allowMixedReadOnly') is not None and (
                functionID != 'getPaperTestStatus' or params['allowMixedReadOnly'] is not True or
                (not virtual_resume and (not getattr(self, 'read_only', False) or
                                        not getattr(self, 'allow_mixed_read_only', False)))):
            raise ValueError('Mixed account query requires an explicitly enabled observation client')
        mutation = not functionID.startswith('get')
        if functionID == 'setAnalyzerCount' and params != {'nAnalyzers': 10}:
            raise ValueError('Only the authorized target of ten Analyzers is allowed')
        if functionID in ('addAccount', 'verifyPassword', 'transferBalance',
                          'updateAllocationRatio', 'updatePositionTraderParams',
                          'updatePositionTradeStatus', 'setAccountTradeStatus'):
            if params.get('localID') not in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03'):
                raise ValueError('Account request is outside the three paper accounts')
            if functionID == 'addAccount' and (params.get('accountType') != 'VIRTUAL' or
                    params.get('buid', 'missing') is not None):
                raise ValueError('Only an explicitly virtual account with no exchange ID may be added')
            if any(key.lower().replace('_', '') in ('apikey', 'secretkey', 'apisecret', 'encryption') for key in params):
                raise ValueError('Exchange credentials are prohibited')
        validation_started = time.monotonic()
        try:
            self.validate()
        finally:
            self._last_call_timings['validation_ms'] = (time.monotonic()-validation_started)*1000
        self.stage = 'IPC ' + functionID
        response = []
        invalid_responder = []

        def receive(responder, requestID, functionResult):
            if responder != 'live-core/TRADEMANAGER':
                self.failed = True
                invalid_responder.append(True)
                response.append(None)
            else:
                response.append(functionResult)

        if mutation:
            self.attempted_mutations += 1
            if virtual_resume:
                self.resumed_requests.add(params['localID'])
        request = self.gui.sendFAR(targetProcess='live-core/TRADEMANAGER',
                                   functionID=functionID, functionParams=params,
                                   farrHandler=receive)
        if request is None:
            self.failed = True
            self._last_call_outcome = 'dispatch_not_confirmed'
            raise RuntimeError('IPC dispatch was not confirmed; no retry')
        wait_started = time.monotonic()
        deadline = time.monotonic() + self.config['requestTimeout_s'] + 2
        while not response and time.monotonic() < deadline:
            self.pump()
            time.sleep(0.01)
        self._last_call_timings['response_wait_ms'] = (time.monotonic()-wait_started)*1000
        if not response or response[0] == self.ipc._FAR_TIMEOUT:
            self.gui.cancelFAR(request)
            self.failed = True
            if functionID in READ_ONLY_QUERIES and self.attempted_mutations == 0 and not invalid_responder:
                raise ReadOnlyQueryTimeout(functionID, 'local_read_deadline' if not response else 'remote_read_timeout')
            raise RuntimeError('IPC response unavailable or uncertain; no retry')
        if invalid_responder:
            self.failed = True
            self._last_call_outcome = 'invalid_responder'
            raise RuntimeError('IPC response came from an invalid responder; no retry')
        if response[0] == self.ipc._FAR_INVALIDFUNCTIONID:
            self.failed = True
            self._last_call_outcome = 'invalid_function'
            raise RuntimeError('IPC function is not available; no retry')
        if response[0] == self.ipc._FAR_DELIVERYFAILED:
            self.failed = True
            self._last_call_outcome = 'delivery_failed'
            raise RuntimeError('IPC delivery failed; no retry')
        if response[0] == self.ipc._FAR_DELIVERYUNKNOWN:
            self.failed = True
            self._last_call_outcome = 'delivery_unknown'
            raise RuntimeError('IPC delivery outcome is unknown; no retry')
        if response[0] is None:
            self.failed = True
            self._last_call_outcome = 'empty_response'
            raise RuntimeError('IPC returned an empty response; no retry')
        if not isinstance(response[0], dict):
            self.failed = True
            self._last_call_outcome = 'unexpected_response_shape'
            raise RuntimeError('Unexpected IPC response shape')
        if virtual_resume and response[0].get('result') is not True:
            self.failed = True
        return response[0]

    def read_prd(self, address):
        """Read authenticated snapshots only; absence is never an empty state."""
        if getattr(self, 'resume_virtual_only', False):
            raise ValueError('Virtual resume does not permit GUI snapshot reads')
        self.validate()
        deadline = time.monotonic() + self.config['requestTimeout_s']
        while time.monotonic() < deadline:
            self.pump()
            value = self.gui.getPRD('live-core/TRADEMANAGER', address)
            if value != self.ipc._PRD_INVALIDADDRESS:
                return copy.deepcopy(value)
            time.sleep(0.02)
        raise RuntimeError('Required authenticated GUI snapshot unavailable')

    def close(self):
        for assistant in reversed(self.assistants):
            assistant.terminate()
        self.assistants.clear()


def analyzer_status(client):
    status = client.call('getAnalyzerStatus')
    if status.get('result') is not True:
        raise RuntimeError('Analyzer status rejected')
    emit('paper_analyzer_status', **status)
    return status


def monitor_sample(client, symbols, analyzer, missing_samples=0, completed_samples=0, *, allow_mixed_read_only=False):
    parameters = {'symbols': symbols}
    if allow_mixed_read_only:
        parameters['allowMixedReadOnly'] = True
    diagnostic = client.call('getPaperTestStatus', **parameters)
    if diagnostic.get('result') is not True:
        raise RuntimeError('Paper diagnostic rejected')
    account_state = diagnostic.get('accounts')
    if not isinstance(account_state, dict) or account_state.get('result') is not True or not isinstance(account_state.get('items'), list):
        raise RuntimeError('Paper monitor account safety evidence is missing or rejected')
    accounts = account_state['items']
    if any(not isinstance(item, dict) or item.get('id') not in ('ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03') or
           item.get('virtual') is not True or item.get('virtualServerConfirmed') is not True for item in accounts):
        raise RuntimeError('Paper monitor virtual account safety evidence was rejected')
    ids = [item['id'] for item in accounts]
    if len(ids) != len(set(ids)) or (allow_mixed_read_only and set(ids) != {'ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03'}):
        raise RuntimeError('Paper monitor account set is incomplete or duplicated')
    emit('paper_monitor_sample', sampleEpochSeconds=diagnostic.get('sampleEpochSeconds'),
         missing_samples=missing_samples, completed_samples=completed_samples + 1,
         nAnalyzers=analyzer.get('nAnalyzers'), nRunningAnalyzers=analyzer.get('nRunningAnalyzers'),
         log_bytes=client.log_size,
         accounts=[{'id': item.get('id'), 'status': item.get('status'),
                    'tradeStatus': item.get('tradeStatus'), 'assets': item.get('assets'),
                    'nPositions': len(item.get('positions', {})),
                    'nEnabledPositions': sum(position.get('tradeStatus') is True
                                             for position in item.get('positions', {}).values()),
                    'nStrategyTrackedPositions': sum(any(bool(position.get('decisionState', {}).get(key))
                                                        for key in ('teff_model', 'strategyState', 'strategyObservations'))
                                                     for position in item.get('positions', {}).values()),
                    'nOpenPositions': sum(bool(position.get('quantity'))
                                          for position in item.get('positions', {}).values())}
                   for item in accounts],
         analysis=[{key: item.get(key) for key in ('code', 'symbol', 'configurationCode', 'status', 'analyzer',
                     'lastReceived', 'nnaReady', 'generalIndicatorCount', 'generalIndicatorsReady',
                     'missingGeneralIndicators',
                     'strategyInputsReady',
                     'paperReceived_ns', 'paperPrevReceived_ns', 'paperEarlierReceived_ns', 'chronologicalStatus', 'barCloseToReceive_ms', 'paperTiming',
                     'paperTimingSampleIntervalMinutes',
                     'latestOutputTimestamp', 'averageAnalysisGenerationTime_ns')}
                   for item in diagnostic.get('analysis', [])])
    return diagnostic


def attach_analyses(client, symbols):
    """Register only the transferred settings; never create or replace models."""
    from common.market_analysis.configuration import decodeConfiguration
    from common.neural_networks.model_store import loadInferenceData
    from paper_models import _guard
    if attach_target('analysis_attach') is None or client.mode != 'analysis_attach':
        raise ValueError('Analysis attachment requires explicit fresh attachment authorization')
    plan = [('PAPER_'+symbol, symbol, f'PAPER_A{index:02d}')
            for index, symbol in enumerate(symbols, 1)]
    plan.append(('MEASUREMENT_RKLB_ANALYSIS', 'RKLBUSDT', 'SMA20'))
    configurations, models = {}, set()

    def inspect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if (str(key).endswith('NeuralNetworkCode') or key == 'nnCode') and item is not None:
                    if not isinstance(item, str) or not item:
                        raise ValueError('Transferred neural model identity is invalid')
                    models.add(item)
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)

    for _, _, name in plan:
        path = ROOT / 'sys/data/live/core/tm/cac' / (name+'.cac')
        raw = json.loads(path.read_text(encoding='utf-8'))
        configurations[name] = decodeConfiguration(raw, allowExecutionMode=True)
        inspect(configurations[name])
    for name in sorted(models):
        if loadInferenceData(ROOT, name) is None:
            raise RuntimeError('A transferred neural model is missing; no generation attempted')
    state = _guard(client, symbols)
    if state.get('analysis') or state.get('analysisConfigurations'):
        raise RuntimeError('Fresh attachment requires empty paper analysis registrations')
    # All files and model snapshots are validated before the first IPC mutation.
    for code, symbol, name in plan:
        _guard(client, symbols)
        result = client.call('addCurrencyAnalysisConfiguration',
                             currencyAnalysisConfigurationCode=name,
                             currencyAnalysisConfiguration=configurations[name])
        if result.get('result') is not True:
            raise RuntimeError('Transferred analysis configuration registration rejected; no retry')
        result = client.call('addCurrencyAnalysis', currencySymbol=symbol,
                             currencyAnalysisCode=code, currencyAnalysisConfigurationCode=name)
        if result.get('result') is not True:
            raise RuntimeError('Transferred analysis registration rejected; no retry')
        emit('paper_analysis_attached', code=code, symbol=symbol, configurationCode=name,
             modelsGenerated=False)


def scale(client):
    status = analyzer_status(client)
    if status.get('busy') or status.get('placement', {}).get('busy'):
        raise RuntimeError('Existing Analyzer operation is busy; no mutation')
    current = status.get('nRunningAnalyzers')
    if type(current) is not int or status.get('nAnalyzers') != current or not 1 <= current <= 10:
        raise RuntimeError('Unexpected Analyzer count; no shrink or repair attempted')
    if current == 10:
        emit('paper_scale_verified', nAnalyzers=10, changed=False)
        return
    acceptance = client.call('setAnalyzerCount', nAnalyzers=10)
    if acceptance.get('result') is not True or type(acceptance.get('operationID')) is not int:
        raise RuntimeError('Analyzer resize rejected; no retry')
    operation = acceptance['operationID']
    emit('paper_scale_accepted', operationID=operation, target=10, retry=False)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        status = client.call('getAnalyzerStatus')
        if status.get('result') is not True or status.get('operationID') != operation:
            raise RuntimeError('Analyzer operation identity changed; no retry')
        if not status.get('busy'):
            result = status.get('lastResult') or {}
            if result.get('operationID') != operation or result.get('result') is not True or \
                    result.get('persisted') is not True or status.get('nAnalyzers') != 10 or \
                    status.get('nRunningAnalyzers') != 10 or \
                    {item.get('name') for item in status.get('analyzers', [])} != \
                    {f'ANALYZER{i}' for i in range(10)}:
                raise RuntimeError('Analyzer resize outcome not verified; no retry')
            emit('paper_scale_verified', operationID=operation, nAnalyzers=10, changed=True)
            analyzer_status(client)
            return
        time.sleep(1)
    raise RuntimeError('Analyzer resize observation timed out; no retry')


class CombinedMeasurementMonitorTests(unittest.TestCase):
    def environment(self):
        return dict(ATM_PAPER_MONITOR_MEASUREMENT='confirm',
                    ATM_PAPER_ALLOW_MIXED_READ_ONLY='confirm', ATM_MULTI_EXTRA_RKLB='confirm')

    def test_combined_monitor_requires_every_explicit_guard(self):
        self.assertFalse(measurement_observation('monitor', {}))
        environment = self.environment()
        self.assertTrue(measurement_observation('monitor', environment))
        for key in environment:
            invalid = dict(environment)
            invalid[key] = 'no'
            with self.assertRaises(ValueError):
                measurement_observation('monitor', invalid)
        for mode in ('account_status', 'resume_virtual_only', 'accounts', None):
            with self.assertRaises(ValueError):
                measurement_observation(mode, environment)
        with self.assertRaises(ValueError):
            measurement_observation('monitor', dict(environment, ATM_MEASUREMENT_PAPER='confirm'))

    def test_query_accepts_no_overrides_and_never_grants_mutations(self):
        client = LiveClient.__new__(LiveClient)
        client.failed = False
        client.read_only = client.allow_mixed_read_only = client.observe_measurement = True
        client.mode = 'monitor'
        client.resume_virtual_only = False
        client.validate = Mock(side_effect=RuntimeError('offline validation boundary'))
        with patch.dict(os.environ, self.environment(), clear=True):
            with self.assertRaisesRegex(RuntimeError, 'offline validation boundary'):
                client.call('getMeasurementPaperStatus')
            client.validate.assert_called_once()
            client.validate.reset_mock()
            for function, parameters in (
                    ('getMeasurementPaperStatus', {'code': 'ACTUAL'}),
                    ('getMeasurementPaperStatus', {'allowMixedReadOnly': True}),
                    ('setAccountTradeStatus', {'localID': 'ATM_PAPER_04', 'newStatus': True})):
                with self.assertRaises(ValueError):
                    client.call(function, **parameters)
            client.validate.assert_not_called()

    def test_same_client_sample_uses_guarded_anonymous_emitter_and_runtime_identity(self):
        state = dict(result=True, exists=True, id='ATM_PAPER_04', virtual=True,
                     uidAbsent=True, virtualServerConfirmed=True, status='ACTIVE', tradeStatus=True,
                     runtimeToken='PRIVATE_RUNTIME_TOKEN', enabledOutsideSelection=0,
                     nonzeroOutsideSelection=0, unknownOutsideSelection=0, pendingOutsideSelection=0,
                     positions={'XRPUSDT': {}, 'RKLBUSDT': {}}, assets={}, measurement={})
        client = Mock()
        client.call.return_value = state
        with patch('builtins.print') as output:
            token = measurement_monitor_sample(client)
        client.call.assert_called_once_with('getMeasurementPaperStatus')
        self.assertEqual(token, 'PRIVATE_RUNTIME_TOKEN')
        self.assertNotIn('PRIVATE_RUNTIME_TOKEN', output.call_args.args[0])
        with self.assertRaises(RuntimeError):
            # The shared guarded_status rejects any changed account identity.
            measurement_monitor_sample(client, 'OTHER_RUNTIME_TOKEN')


class PaperInspectionTests(unittest.TestCase):
    def environment(self):
        return dict(ATM_PAPER='confirm', ATM_PAPER_INSPECTION='confirm',
                    ATM_PAPER_MONITOR_MEASUREMENT='confirm',
                    ATM_PAPER_ALLOW_MIXED_READ_ONLY='confirm', ATM_MULTI_EXTRA_RKLB='confirm')

    def test_inspection_requires_linux_and_all_existing_read_only_guards(self):
        from paper_sampling import inspection_enabled
        with patch('paper_sampling.sys.platform', 'linux'):
            self.assertFalse(inspection_enabled('monitor', {}))
            self.assertTrue(inspection_enabled('monitor', self.environment()))
            for key in self.environment():
                environment = self.environment()
                environment[key] = 'no'
                with self.subTest(key=key), self.assertRaises(ValueError):
                    inspection_enabled('monitor', environment)
            for mode in ('account_status', 'accounts', 'resume_virtual_only'):
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    inspection_enabled(mode, self.environment())
            for extra in ({'ATM_MEASUREMENT_PAPER': 'confirm'}, {'ATM_PAPER_MONITOR_INTERVAL': '5'}):
                with self.assertRaises(ValueError):
                    inspection_enabled('monitor', dict(self.environment(), **extra))
        with patch('paper_sampling.sys.platform', 'win32'), self.assertRaises(ValueError):
            inspection_enabled('monitor', self.environment())

    def sampler(self):
        from paper_sampling import PaperSampler
        sampler = PaperSampler.__new__(PaperSampler)
        sampler.directory = ROOT / 'logs/live/core'
        sampler.pid, sampler.created, sampler.symbols = 123, 100.0, {'XRPUSDT', 'RKLBUSDT'}
        sampler.resources = Mock()
        sampler.resources.sample.return_value = {'host': {'cpuPercent': None}}
        sampler.budget = Mock(return_value=123)
        return sampler

    def test_daily_record_is_sanitized_and_durable_without_creating_test_files(self):
        sampler = self.sampler()
        account = {'id': 'ATM_PAPER_01', 'virtual': True, 'tradeStatus': True, 'status': 'ACTIVE',
                   'assets': {'USDT': {'walletBalance': 12345}}, 'password': 'PRIVATE_PASSWORD',
                   'positions': {'XRPUSDT': {'quantity': 1, 'tradeStatus': True,
                       'pendingHandlers': 2, 'orderRequestPending': True, 'entryPrice': 98765}}}
        diagnostic = {'accounts': {'items': [account]}, 'analysis': [{'code': 'PAPER_XRPUSDT',
            'symbol': 'XRPUSDT', 'analyzer': 'ANALYZER3', 'status': 'ANALYZING',
            'chronologicalStatus': 'current', 'lastReceived': 120,
            'latestOutputTimestamp': 120, 'paperReceived_ns': 181000000000,
            'paperEarlierReceived_ns': (121000000000, 61000000000),
            'nna': [{'value': 1}, {'value': float('nan')}], 'nnaReady': False,
            'missingGeneralIndicators': ['0_DMIxADX_0', 'PRIVATE_KEY'],
            'strategyInputsReady': {'MMACDDEFAULT': False, 'PRIVATE_KEY': True},
            'paperTiming': {'openTime': 120, 'generation_ms': float('nan'),
                'dataTypes': {'K': {'apiToAnalyzer_ms': 3, 'password': 'PRIVATE_KEY'}},
                'password': 'PRIVATE_KEY'}, 'apiKey': 'PRIVATE_KEY'}]}
        measurement = {'exists': True, 'status': 'ACTIVE', 'runtimeToken': 'PRIVATE_TOKEN',
            'assets': {'USDT': {'walletBalance': 54321}}, 'positions': {},
            'measurement': {'armed': False, 'risk_halted': True,
                'virtual_observations': {'requests': 7, 'fees': 123, 'realized_profit': 456}}}
        with patch('pathlib.Path.open', mock_open()) as opened, \
                patch('pathlib.Path.exists', return_value=False), \
                patch('paper_sampling.time.time', return_value=1767225601), \
                patch('paper_sampling.os.fsync') as synced:
            sampler.record(Mock(), outcome='ok', reason='sample', missing=1, completed=2,
                analyzer={'nAnalyzers': 10, 'nRunningAnalyzers': 9},
                diagnostic=diagnostic, measurement=measurement)
        encoded = opened.return_value.write.call_args.args[0]
        report = json.loads(encoded)
        self.assertEqual(report['epoch'], 1767225600)
        self.assertEqual(report['observedEpochSeconds'], 1767225601)
        self.assertEqual(report['accounts'][0]['nPendingHandlers'], 2)
        self.assertEqual(report['accounts'][0]['pendingSymbols'], ['XRPUSDT'])
        self.assertIsNone(report['accounts'][1]['nOpenPositions'])
        self.assertEqual(report['analysis'][0]['paperEarlierReceived_ns'], [121000000000, 61000000000])
        self.assertEqual(report['analysis'][0]['nnaValueReadyCount'], 1)
        self.assertEqual(report['analysis'][0]['missingGeneralIndicators'], ['0_DMIxADX_0'])
        self.assertIsNone(report['analysis'][0]['paperTiming']['generation_ms'])
        self.assertEqual(report['measurement']['observations']['requests'], 7)
        for forbidden in (b'PRIVATE', b'walletBalance', b'entryPrice', b'realized_profit', b'fees'):
            self.assertNotIn(forbidden, encoded)
        synced.assert_called_once()
        opened.return_value.flush.assert_called_once()
        self.assertEqual(account['assets']['USDT']['walletBalance'], 12345)

    def test_budget_refuses_append_and_keeps_existing_data(self):
        from paper_sampling import MAX_LOGS
        sampler = self.sampler()
        sampler.budget.return_value = MAX_LOGS
        with patch('pathlib.Path.open', mock_open()) as opened, \
                patch('pathlib.Path.exists', return_value=False), self.assertRaisesRegex(RuntimeError, 'budget'):
            sampler.record(Mock(), outcome='skipped', reason='read_only_query_timeout', missing=1, completed=0)
        opened.assert_not_called()
        sampler.budget.return_value = 0
        with patch('pathlib.Path.open', mock_open()) as opened, \
                patch('pathlib.Path.exists', return_value=True), \
                patch('pathlib.Path.stat', return_value=Mock(st_size=512*1024*1024)), \
                self.assertRaisesRegex(RuntimeError, 'budget'):
            sampler.record(Mock(), outcome='skipped', reason='read_only_query_timeout', missing=1, completed=0)
        opened.assert_not_called()

    def test_singleton_contention_closes_only_own_handle(self):
        from paper_sampling import PaperSampler
        fcntl = Mock(LOCK_EX=2, LOCK_NB=4)
        fcntl.flock.side_effect = BlockingIOError()
        with patch.dict('sys.modules', {'fcntl': fcntl}), \
                patch('pathlib.Path.is_dir', return_value=True), \
                patch('pathlib.Path.open', mock_open()) as opened, \
                self.assertRaisesRegex(RuntimeError, 'singleton'):
            PaperSampler(ROOT, 1, 100, ['XRPUSDT'], Mock())
        fcntl.flock.assert_called_once()
        opened.return_value.close.assert_called_once()

    def test_process_cpu_delta_and_unavailable_gpu_are_explicit(self):
        from paper_sampling import Resources
        process = MagicMock()
        process.pid = 1
        process.create_time.return_value = 100.0
        process.children.return_value = []
        process.cpu_times.side_effect = [Mock(user=1.0, system=0.0), Mock(user=3.0, system=0.0)]
        process.memory_info.return_value = Mock(rss=200)
        process.memory_full_info.return_value = Mock(uss=100)
        psutil = Mock()
        psutil.Error = RuntimeError
        psutil.virtual_memory.return_value = Mock(total=1000, used=500, percent=50)
        psutil.cpu_percent.return_value = 33
        psutil.sensors_temperatures.return_value = {}
        client = Mock(process=process, psutil=psutil, pid=1, created=100.0)
        resources = Resources()
        with patch('paper_sampling.time.monotonic', side_effect=[10, 12]), \
                patch('paper_sampling.subprocess.run', side_effect=FileNotFoundError):
            first, second = resources.sample(client), resources.sample(client)
        self.assertIsNone(first['host']['cpuPercent'])
        self.assertIsNone(first['processes'][0]['cpuPercent'])
        self.assertEqual(second['host']['cpuPercent'], 33)
        self.assertEqual(second['processes'][0]['cpuPercent'], 100)
        self.assertEqual(second['processes'][0]['privateBytes'], 100)
        self.assertEqual(second['gpu'], {'status': 'unavailable', 'devices': []})


class ServerResumeTests(unittest.TestCase):
    def environment(self):
        return dict(ATM_PAPER='confirm', ATM_PAPER_MODE='resume_virtual_only',
                    ATM_PAPER_SERVER_RESUME='confirm', ATM_PAPER_CONFIRM_VIRTUAL_RESUME='confirm',
                    ATM_MULTI_EXTRA_RKLB='confirm', ATM_PAPER_TARGET_PID='20', ATM_PAPER_TARGET_CREATED='100')

    def test_server_resume_requires_each_guard_and_linux(self):
        environment = self.environment()
        with patch(__name__+'.os.name', 'posix'), patch(__name__+'.sys.platform', 'linux'):
            self.assertTrue(server_resume_mode('resume_virtual_only', environment))
            for key in environment:
                changed = dict(environment)
                changed.pop(key)
                with self.subTest(missing=key):
                    if key == 'ATM_PAPER_SERVER_RESUME':
                        self.assertFalse(server_resume_mode('resume_virtual_only', changed))
                    else:
                        with self.assertRaises(ValueError):
                            server_resume_mode('resume_virtual_only', changed)
            for mode in ('monitor', 'account_status', 'accounts', 'resume_accounts', None):
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    server_resume_mode(mode, environment)
            for changes in ({'ATM_PAPER_SERVER_RESUME': ''}, {'ATM_PAPER_TARGET_PID': '0'},
                            {'ATM_PAPER_TARGET_CREATED': 'nan'}, {'ATM_MULTI_EXTRA_RKLB': ''},
                            {'ATM_PAPER_ALLOW_MIXED_READ_ONLY': 'confirm'}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    server_resume_mode('resume_virtual_only', dict(environment, **changes))
        with patch(__name__+'.os.name', 'nt'), self.assertRaises(ValueError):
            server_resume_mode('resume_virtual_only', environment)

    def test_server_collection_requires_exact_original_fifty_plus_rklb(self):
        symbols = ['T%02dUSDT' % index for index in range(50)]
        settings = {symbol: dict(collectingStream=True, collectingHistorical=True) for symbol in symbols}
        with patch(__name__+'.os.name', 'posix'), patch(__name__+'.sys.platform', 'linux'):
            self.assertFalse(collection_matches(settings, symbols, 'resume_virtual_only', self.environment()))
            settings['RKLBUSDT'] = dict(collectingStream=True, collectingHistorical=True)
            self.assertTrue(collection_matches(settings, symbols, 'resume_virtual_only', self.environment()))
            settings['RKLBUSDT']['collectingHistorical'] = False
            self.assertFalse(collection_matches(settings, symbols, 'resume_virtual_only', self.environment()))
            settings['RKLBUSDT']['collectingHistorical'] = True
            settings['EXTRAUSDT'] = dict(collectingStream=True, collectingHistorical=True)
            self.assertFalse(collection_matches(settings, symbols, 'resume_virtual_only', self.environment()))

    def fixture(self, outcome):
        from types import SimpleNamespace
        from paper_accounts import ACCOUNT_IDS, _expected_positions, trade_configurations
        symbols = ['KAVAUSDT', 'EGLDUSDT']+['T%02dUSDT' % index for index in range(48)]
        accounts, stored = [], []
        for index, name in enumerate(ACCOUNT_IDS):
            positions = {symbol: dict(currencyAnalysisCode=code, tradeConfigurationCode=trade,
                                     assumedRatio=ratio, maxAllocatedBalance=balance,
                                     tradable=True, tradeStatus=True, quantity=7)
                         for symbol, (code, trade, ratio, balance) in _expected_positions(index, symbols).items()}
            accounts.append(dict(id=name, virtual=True, virtualServerConfirmed=True, status='ACTIVE',
                                 enabledOutsideSelection=0, tradeStatus=False, positions=positions,
                                 assets={'USDT': dict(crossWalletBalance=1000, allocationRatio=1.0)}))
            stored.append(dict(id=name, positions=[dict(symbol=symbol, tradeStatus=1,
                currencyAnalysisCode=position['currencyAnalysisCode'],
                tradeConfigurationCode=position['tradeConfigurationCode']) for symbol, position in positions.items()]))
        analysis = [dict(code='PAPER_'+symbol, symbol=symbol, configurationCode='PAPER_A%02d' % index)
                    for index, symbol in enumerate(symbols, 1)]
        configs = trade_configurations()
        if outcome == 'position_off':
            accounts[0]['positions']['KAVAUSDT']['tradeStatus'] = False
            stored[0]['positions'][0]['tradeStatus'] = 0
        elif outcome == 'stored_mismatch':
            stored[0]['positions'][0]['tradeStatus'] = 0
        elif outcome == 'analysis_changed':
            analysis[0]['configurationCode'] = 'OTHER'
        elif outcome == 'strategy_changed':
            configs['PAPER_T01']['leverage'] += 1
        elif outcome == 'real_account':
            accounts[0]['virtual'] = False
        elif outcome == 'already_on':
            accounts[0]['tradeStatus'] = True
        elif outcome == 'wrong_binding':
            accounts[0]['positions']['KAVAUSDT']['tradeConfigurationCode'] = 'OTHER'
        elif outcome == 'outside_enabled':
            stored[0]['positions'].append(dict(symbol='EXTRAUSDT', tradeStatus=1,
                currencyAnalysisCode='PAPER_EXTRAUSDT', tradeConfigurationCode='PAPER_T01'))
        client = LiveClient.__new__(LiveClient)
        client.pid, client.created, client.mode = 20, 100.0, 'resume_virtual_only'
        client.symbols, client.resume_virtual_only = symbols, True
        client.failed, client.read_only, client.allow_mixed_read_only = False, False, False
        client.resumed_requests, client.attempted_mutations = set(), 0
        client.config = {'requestTimeout_s': .01}
        client.validate = lambda: None
        client.pump = lambda: None
        client.ipc = SimpleNamespace(_FAR_TIMEOUT='timeout', _FAR_INVALIDFUNCTIONID='invalid',
                                    _FAR_DELIVERYFAILED='failed', _FAR_DELIVERYUNKNOWN='unknown')
        mutations = []

        def send(**request):
            params = request['functionParams']
            if request['functionID'] == 'getPaperTestStatus':
                self.assertEqual(params, dict(symbols=symbols, allowMixedReadOnly=True))
                reply = dict(result=True, analysis=copy.deepcopy(analysis), accounts=dict(
                    result=True, items=copy.deepcopy(accounts), tradeConfigurations=copy.deepcopy(configs)))
            else:
                self.assertEqual(request['functionID'], 'setAccountTradeStatus')
                mutations.append((params['localID'], params['newStatus']))
                if outcome == 'uncertain':
                    return None
                reply = dict(result=outcome != 'rejected')
                if reply['result']:
                    accounts[ACCOUNT_IDS.index(params['localID'])]['tradeStatus'] = True
                    if outcome == 'changed_after_first':
                        accounts[1]['positions']['EGLDUSDT']['tradeStatus'] = False
            request['farrHandler']('live-core/TRADEMANAGER', 1, reply)
            return 1

        client.gui = SimpleNamespace(sendFAR=send)
        return client, symbols, accounts, stored, mutations

    def test_server_resume_only_three_master_requests_and_no_retries(self):
        from paper_accounts import ACCOUNT_IDS, PaperCallError, PaperSafetyError
        for outcome in ('accepted', 'uncertain', 'rejected', 'position_off', 'stored_mismatch',
                        'analysis_changed', 'strategy_changed', 'real_account', 'already_on', 'wrong_binding',
                        'outside_enabled', 'server_flag_missing', 'changed_after_first'):
            with self.subTest(outcome=outcome):
                client, symbols, accounts, stored, mutations = self.fixture(outcome)
                original = copy.deepcopy(accounts)
                environment = self.environment()
                if outcome == 'server_flag_missing':
                    environment.pop('ATM_PAPER_SERVER_RESUME')
                with patch.dict(os.environ, environment, clear=True), \
                     patch(__name__+'.os.name', 'posix'), patch(__name__+'.sys.platform', 'linux'), \
                     patch('paper_accounts._Vault') as vault, patch(__name__+'.emit'), \
                     patch('paper_accounts._read_database', return_value=dict(result=True, databaseReadOnly=True, accounts=stored)):
                    vault.return_value.state = dict(accounts={name: dict(password='synthetic-only', funding='complete') for name in ACCOUNT_IDS})
                    if outcome == 'accepted':
                        resume_virtual_only(client, symbols)
                        self.assertEqual(mutations, [(name, True) for name in ACCOUNT_IDS])
                        for before, after in zip(original, accounts):
                            self.assertEqual(before['positions'], after['positions'])
                            self.assertEqual(before['assets'], after['assets'])
                        for name in (*ACCOUNT_IDS, 'ATM_PAPER_04'):
                            with self.assertRaises(ValueError):
                                client.call('setAccountTradeStatus', localID=name, password='synthetic-only', newStatus=True)
                        vault.return_value.save.assert_not_called()

                    else:
                        with self.assertRaises((PaperCallError, PaperSafetyError)):
                            resume_virtual_only(client, symbols)
                        self.assertEqual(len(mutations), 1 if outcome in ('uncertain', 'rejected', 'changed_after_first') else 0)
                        self.assertTrue(client.failed)
                        with self.assertRaises(RuntimeError):
                            client.call('setAccountTradeStatus', localID='ATM_PAPER_02', password='synthetic-only', newStatus=True)
                        vault.return_value.save.assert_not_called()

    def test_server_identity_mismatch_stops_before_vault_or_storage_reads(self):
        from paper_accounts import PaperSafetyError
        client, symbols, _, _, mutations = self.fixture('accepted')
        client.pid = 21
        with patch.dict(os.environ, self.environment(), clear=True), \
             patch(__name__+'.os.name', 'posix'), patch(__name__+'.sys.platform', 'linux'), \
             patch('paper_accounts._Vault') as vault, patch('paper_accounts._read_database') as database:
            with self.assertRaises(PaperSafetyError):
                resume_virtual_only(client, symbols)
            vault.assert_not_called()
            database.assert_not_called()
        self.assertEqual(mutations, [])


class LivePaperTests(unittest.TestCase):
    def test_fresh_attachment_authorization_is_explicit_and_bounded(self):
        environment = dict(ATM_PAPER_CONFIRM_ATTACH='confirm', ATM_MULTI_EXTRA_RKLB='confirm',
                           ATM_PAPER_TARGET_PID='20', ATM_PAPER_TARGET_CREATED='100')
        for mode in ATTACH_MODES:
            self.assertEqual(attach_target(mode, environment),
                             dict(main=20, created=100.0, selection_count=50))
        for mode in ('monitor', 'account_status', 'resume_virtual_only', 'model_prepare', 'analysis_configure'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                attach_target(mode, environment)
        for changes in ({'ATM_PAPER_CONFIRM_ATTACH': ''}, {'ATM_MULTI_EXTRA_RKLB': ''},
                        {'ATM_PAPER_TARGET_PID': '0'}, {'ATM_PAPER_TARGET_PID': '1.5'},
                        {'ATM_PAPER_TARGET_CREATED': 'nan'},
                        {'ATM_PAPER_ALLOW_MIXED_READ_ONLY': 'confirm'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                attach_target('accounts', dict(environment, **changes))
        for missing in ('ATM_PAPER_TARGET_PID', 'ATM_PAPER_TARGET_CREATED'):
            incomplete = dict(environment)
            incomplete.pop(missing)
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                attach_target('accounts', incomplete)
        self.assertIsNone(attach_target('status', {}))

    def test_fresh_attachment_requires_exact_fifty_plus_rklb_collection(self):
        symbols = ['T%02dUSDT' % index for index in range(50)]
        settings = {symbol: dict(collectingStream=True, collectingHistorical=True) for symbol in symbols}
        environment = dict(ATM_PAPER_CONFIRM_ATTACH='confirm', ATM_MULTI_EXTRA_RKLB='confirm')
        for mode in ATTACH_MODES:
            self.assertFalse(collection_matches(settings, symbols, mode, environment))
        settings['RKLBUSDT'] = dict(collectingStream=True, collectingHistorical=True)
        for mode in ATTACH_MODES:
            self.assertTrue(collection_matches(settings, symbols, mode, environment))
        settings['RKLBUSDT']['collectingHistorical'] = False
        self.assertFalse(collection_matches(settings, symbols, 'accounts', environment))
        settings['RKLBUSDT']['collectingHistorical'] = True
        settings['EXTRAUSDT'] = dict(collectingStream=True, collectingHistorical=True)
        self.assertFalse(collection_matches(settings, symbols, 'accounts', environment))
        observation = dict(ATM_MULTI_EXTRA_RKLB='confirm')
        settings.pop('EXTRAUSDT')
        self.assertTrue(collection_matches(settings, symbols, 'monitor', observation))
        settings.pop('RKLBUSDT')
        self.assertTrue(collection_matches(settings, symbols, 'monitor', observation))
        with self.assertRaises(ValueError):
            collection_matches(settings, symbols, 'accounts', observation)

    def test_linux_main_requires_python_executable_prefix(self):
        from types import SimpleNamespace
        client = LiveClient.__new__(LiveClient)
        client.created = 100.0
        client.process = Mock()
        client.process.is_running.return_value = True
        client.process.create_time.return_value = 100.0
        with patch.dict(LiveClient.validate.__globals__, os=SimpleNamespace(name='posix')):
            for executable in ('123', '3.12', 'notpython3'):
                client.process.cmdline.return_value = [executable]
                with self.subTest(executable=executable), self.assertRaisesRegex(RuntimeError, '^Target is not Python MAIN$'):
                    client.validate()
            for executable in ('python', 'python3', 'python3.12'):
                client.process.cmdline.return_value = [executable]
                with self.subTest(executable=executable), self.assertRaisesRegex(RuntimeError, '^Target script unavailable$'):
                    client.validate()

    def test_virtual_resume_explicit_target_and_request_limits(self):
        environment = dict(ATM_PAPER_CONFIRM_VIRTUAL_RESUME='confirm',
                           ATM_PAPER_TARGET_PID='20', ATM_PAPER_TARGET_CREATED='100')
        self.assertEqual(virtual_resume_target(environment)['main'], 20)
        for changes in ({'ATM_PAPER_CONFIRM_VIRTUAL_RESUME': ''},
                        {'ATM_PAPER_TARGET_PID': '0'}, {'ATM_PAPER_TARGET_CREATED': 'nan'},
                        {'ATM_PAPER_ALLOW_MIXED_READ_ONLY': 'confirm'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                virtual_resume_target(dict(environment, **changes))
        with self.assertRaises(ValueError):
            virtual_resume_target({'ATM_PAPER_CONFIRM_VIRTUAL_RESUME': 'confirm'})
        with self.assertRaises(ValueError):
            manual_target('resume_virtual_only', environment)
        with self.assertRaises(ValueError):
            mixed_observation('resume_virtual_only', {'ATM_PAPER_ALLOW_MIXED_READ_ONLY': 'confirm'})
        client = LiveClient.__new__(LiveClient)
        client.failed, client.resume_virtual_only = False, True
        client.symbols, client.resumed_requests = ['TESTUSDT'], {'ATM_PAPER_01'}
        for function, parameters in (
                ('getAnalyzerStatus', {}), ('verifyPassword', {'localID': 'ATM_PAPER_02'}),
                ('getPaperTestStatus', {'symbols': [], 'allowMixedReadOnly': True}),
                ('setAccountTradeStatus', {'localID': 'ACTUAL', 'password': 'fixture', 'newStatus': True}),
                ('setAccountTradeStatus', {'localID': 'ATM_PAPER_02', 'password': 'fixture', 'newStatus': False}),
                ('setAccountTradeStatus', {'localID': 'ATM_PAPER_01', 'password': 'fixture', 'newStatus': True}),
                ('setAccountTradeStatus', {'localID': 'ATM_PAPER_02', 'password': 'fixture', 'newStatus': True, 'extra': 1})):
            with self.subTest(function=function, keys=sorted(parameters)), self.assertRaises(ValueError):
                client._call(function, **parameters)
        with self.assertRaises(ValueError):
            client.read_prd('accounts')

    def test_virtual_resume_preserves_stops_and_aborts_without_retry(self):
        from types import SimpleNamespace
        from paper_accounts import ACCOUNT_IDS, _expected_positions, trade_configurations, PaperCallError, PaperSafetyError
        symbols = ['KAVAUSDT', 'EGLDUSDT'] + ['T%02dUSDT' % i for i in range(48)]
        environment = dict(ATM_PAPER_CONFIRM_VIRTUAL_RESUME='confirm',
                           ATM_PAPER_TARGET_PID='20', ATM_PAPER_TARGET_CREATED='100')
        for outcome in ('accepted', 'rejected', 'uncertain', 'protected_enabled', 'switch_changed', 'outside_enabled'):
            with self.subTest(outcome=outcome):
                accounts, stored = [], []
                for index, name in enumerate(ACCOUNT_IDS):
                    positions = {s: dict(currencyAnalysisCode=c, tradeConfigurationCode=t, assumedRatio=r,
                                         maxAllocatedBalance=b, tradable=True,
                                         tradeStatus=s not in ('EGLDUSDT', 'T00USDT') and
                                         not (index == 0 and s == 'KAVAUSDT'))
                                 for s, (c, t, r, b) in _expected_positions(index, symbols).items()}
                    accounts.append(dict(id=name, virtual=True, virtualServerConfirmed=True, status='ACTIVE',
                                         enabledOutsideSelection=0, tradeStatus=False, positions=positions,
                                         assets={'USDT': dict(crossWalletBalance=1000, allocationRatio=1.0)}))
                    stored.append(dict(id=name, positions=[dict(symbol=s, tradeStatus=int(p['tradeStatus']),
                                       currencyAnalysisCode=p['currencyAnalysisCode'],
                                       tradeConfigurationCode=p['tradeConfigurationCode']) for s, p in positions.items()]))
                    stored[-1]['positions'].extend(dict(symbol='EXTRA%03dUSDT' % n, tradeStatus=0,
                                                       currencyAnalysisCode=None, tradeConfigurationCode=None)
                                                   for n in range(913))
                    stored[-1]['positions'][-2]['symbol'] = 'ETHBTC'
                    stored[-1]['positions'][-1]['symbol'] = '\uac70\ub798\uc18c\uc885\ubaa9'
                if outcome == 'protected_enabled':
                    accounts[0]['positions']['KAVAUSDT']['tradeStatus'] = True
                    stored[0]['positions'][0]['tradeStatus'] = 1
                if outcome == 'outside_enabled':
                    stored[0]['positions'][-1]['tradeStatus'] = 1
                client = LiveClient.__new__(LiveClient)
                client.pid, client.created = 20, 100.0
                client.symbols, client.resume_virtual_only = symbols, True
                client.failed, client.read_only, client.allow_mixed_read_only = False, False, False
                client.resumed_requests, client.attempted_mutations = set(), 0
                client.config = {'requestTimeout_s': 0.01}
                client.validate = lambda: None
                client.pump = lambda: None
                client.ipc = SimpleNamespace(_FAR_TIMEOUT='timeout', _FAR_INVALIDFUNCTIONID='invalid',
                                            _FAR_DELIVERYFAILED='failed', _FAR_DELIVERYUNKNOWN='unknown')
                mutations = []
                def send(**request):
                    params = request['functionParams']
                    if request['functionID'] == 'getPaperTestStatus':
                        self.assertEqual(params, dict(symbols=symbols, allowMixedReadOnly=True))
                        reply = dict(result=True, analysis=[dict(code='PAPER_'+s, symbol=s) for s in symbols],
                                     accounts=dict(result=True, items=copy.deepcopy(accounts),
                                                   tradeConfigurations=trade_configurations()))
                    else:
                        mutations.append((request['functionID'], params['localID'], params['newStatus']))
                        if outcome == 'uncertain':
                            return None
                        reply = dict(result=outcome != 'rejected')
                        if reply['result']:
                            accounts[ACCOUNT_IDS.index(params['localID'])]['tradeStatus'] = True
                            if outcome == 'switch_changed':
                                accounts[0]['positions']['T00USDT']['tradeStatus'] = True
                    request['farrHandler']('live-core/TRADEMANAGER', 1, reply)
                    return 1
                client.gui = SimpleNamespace(sendFAR=send)
                with patch.dict(os.environ, environment, clear=True), \
                        patch('paper_accounts._read_database', return_value=dict(result=True, databaseReadOnly=True, accounts=stored)) as database, \
                        patch('paper_accounts._Vault') as vault, patch(__name__+'.emit'):
                    vault.return_value.state = dict(accounts={name: dict(password='fixture', funding='complete') for name in ACCOUNT_IDS})
                    if outcome == 'accepted':
                        resume_virtual_only(client, symbols)
                        self.assertEqual(mutations, [('setAccountTradeStatus', name, True) for name in ACCOUNT_IDS])
                        self.assertTrue(all(a['positions']['T00USDT']['tradeStatus'] is False for a in accounts))
                        self.assertTrue(all(a['positions']['EGLDUSDT']['tradeStatus'] is False for a in accounts))
                        self.assertIs(accounts[0]['positions']['KAVAUSDT']['tradeStatus'], False)
                        with self.assertRaises(ValueError):
                            client.call('setAccountTradeStatus', localID='ATM_PAPER_01', password='fixture', newStatus=True)
                    else:
                        with self.assertRaises((PaperCallError, PaperSafetyError)):
                            resume_virtual_only(client, symbols)
                        self.assertEqual(len(mutations), 0 if outcome in ('protected_enabled', 'outside_enabled') else 1)
                        self.assertTrue(client.failed)
                        with self.assertRaises(RuntimeError):
                            client.call('getPaperTestStatus', symbols=symbols, allowMixedReadOnly=True)
                    for call in database.call_args_list:
                        self.assertEqual(call.args, (ROOT,))
                        self.assertEqual(call.kwargs, {'allow_mixed_read_only': True})

    def test_resume_keeps_protected_paper_positions_disabled(self):
        from io import StringIO
        from types import SimpleNamespace
        from paper_accounts import ACCOUNT_IDS, _expected_positions, PaperSafetyError
        symbols = ['T%02dUSDT' % i for i in range(50)]
        now = time.time()
        target = dict(main=20, created=now-2, previous=10, launch_epoch=now-3)
        accounts, prior, storage = [], [], []
        for index, name in enumerate(ACCOUNT_IDS):
            settings = _expected_positions(index, symbols)
            flags = {s: dict(tradeStatus=(s != symbols[index])) for s in symbols}
            metadata = dict(id=name, virtual=True, status='ACTIVE', virtualServerConfirmed=True, enabledOutsideSelection=0)
            prior.append(dict(metadata, tradeStatus=True, positions=flags))
            storage.append(dict(id=name, positions=[dict(symbol=s, **f) for s, f in flags.items()]))
            positions = {s: dict(flags[s], tradable=True, currencyAnalysisCode=c, tradeConfigurationCode=t,
                                 assumedRatio=r, maxAllocatedBalance=b) for s, (c, t, r, b) in settings.items()}
            accounts.append(dict(metadata, tradeStatus=False, positions=positions,
                                 assets={'USDT': dict(crossWalletBalance=1000, allocationRatio=1.0)}))
        records = [dict(event='paper_target_validated', pid=10, observerEpochSeconds=now-10),
                   dict(event='paper_account_evidence', result=True, observerEpochSeconds=now-8, runtime=dict(items=prior))]
        calls = []
        def call(method, **params):
            if method == 'getPaperTestStatus':
                items = [a for a in accounts if params.get('code', a['id']) == a['id']]
                return dict(result=True, accounts=dict(result=True, items=items),
                            analysis=[dict(code='PAPER_'+s, symbol=s) for s in symbols])
            calls.append((method, params['localID'], params['newStatus']))
            accounts[ACCOUNT_IDS.index(params['localID'])]['tradeStatus'] = True
            return dict(result=True)
        def read(path, *args, **kwargs):
            return StringIO(json.dumps(target) if path.suffix == '.json' else '\n'.join(map(json.dumps, records)))
        client = SimpleNamespace(pid=20, created=now-2, call=call)
        with patch.object(Path, 'open', read), \
                patch('paper_accounts.preflight_accounts', return_value=dict(accounts=storage)), \
                patch('paper_accounts._Vault') as vault, patch(__name__+'.emit'):
            vault.return_value.state = dict(accounts={name: dict(password='fixture', funding='complete') for name in ACCOUNT_IDS})
            accounts[2]['positions'][symbols[2]]['tradeStatus'] = True
            with self.assertRaises(PaperSafetyError):
                resume_accounts(client, symbols, 2)
            self.assertEqual(calls, [])
            accounts[2]['positions'][symbols[2]]['tradeStatus'] = False
            resume_accounts(client, symbols, 2)
            self.assertEqual(calls, [('setAccountTradeStatus', name, True) for name in ACCOUNT_IDS])
            self.assertTrue(all(not a['positions'][symbols[i]]['tradeStatus'] for i, a in enumerate(accounts)))

    def test_monitor_sample_preserves_missing_general_indicators(self):
        class OfflineClient:
            log_size = 123

            def call(self, function, **kwargs):
                return {'result': True, 'sampleEpochSeconds': 1,
                        'accounts': {'result': True, 'items': []},
                        'analysis': [{'code': 'PAPER_TEST', 'generalIndicatorCount': 1,
                                      'generalIndicatorsReady': 1, 'missingGeneralIndicators': [],
                                      'paperPrevReceived_ns': 303000000000,
                                      'paperEarlierReceived_ns': [302000000000, 301000000000]},
                                     {'code': 'PAPER_TEST_2', 'generalIndicatorCount': 1,
                                      'generalIndicatorsReady': 0,
                                      'missingGeneralIndicators': ['2_DMIxADX_0']}]}

        with patch(__name__ + '.emit') as output:
            monitor_sample(OfflineClient(), ['TEST'], {'nAnalyzers': 1, 'nRunningAnalyzers': 1})
        analysis = output.call_args.kwargs['analysis']
        self.assertEqual(len(analysis), 2)
        self.assertEqual(analysis[0]['generalIndicatorCount'], 1)
        self.assertEqual(analysis[0]['missingGeneralIndicators'], [])
        self.assertEqual(analysis[0]['paperPrevReceived_ns'], 303000000000)
        self.assertEqual(analysis[0]['paperEarlierReceived_ns'], [302000000000, 301000000000])
        self.assertIsNone(analysis[1]['paperEarlierReceived_ns'])
        self.assertEqual(analysis[1]['missingGeneralIndicators'], ['2_DMIxADX_0'])

    def test_mixed_database_excludes_only_exact_valid_virtual_four_without_real_uid_read(self):
        import sqlite3
        from paper_accounts import ACCOUNT_IDS, PaperSafetyError, _read_database

        cases = [
            ([('ATM_PAPER_04', 'VIRTUAL', None)], True, True),
            ([('ATM_PAPER_04', 'ACTUAL', 'private-real-uid')], True, False),
            ([('ATM_PAPER_04', 'VIRTUAL', 'invalid-uid')], True, False),
            ([('atm_paper_04', 'VIRTUAL', None)], True, False),
            ([('atm_paper_04', 'ACTUAL', 'private-real-uid')], True, False),
            ([('ATM_PAPER_04', 'VIRTUAL', None)] * 2, True, False),
            ([('ATM_PAPER_04', 'VIRTUAL', None)], False, False),
        ]
        for extra, mixed, accepted in cases:
            with self.subTest(extra=extra, mixed=mixed):
                connection = sqlite3.connect(':memory:')
                connection.execute('CREATE TABLE accountDescriptions '
                    '(localID TEXT,accountType TEXT,buid TEXT,assetsTableName TEXT,'
                    'positionsTableName TEXT,tradeLogsTableName TEXT)')
                rows = [(name, 'VIRTUAL', None) for name in ACCOUNT_IDS] + extra
                if mixed:
                    rows.append(('REAL_PRIVATE', 'ACTUAL', 'private-real-uid'))
                for name, kind, uid in rows:
                    connection.execute('INSERT INTO accountDescriptions VALUES (?,?,?,?,?,?)',
                        (name, kind, uid, 'aat_' + name, 'apt_' + name, 'atlt_' + name))
                for name in ACCOUNT_IDS:
                    connection.execute('CREATE TABLE "apt_' + name + '" '
                        '(symbol TEXT,tradeStatus INTEGER,quantity REAL,'
                        'currencyAnalysisCode TEXT,tradeConfigurationCode TEXT)')
                connection.commit()
                queries = []
                connection.set_trace_callback(queries.append)
                with patch('paper_accounts._database') as database, \
                        patch('paper_accounts.sqlite3.connect', return_value=connection):
                    database.return_value.resolve.return_value.is_file.return_value = True
                    database.return_value.resolve.return_value.as_uri.return_value = 'file:///synthetic-only'
                    if accepted:
                        result = _read_database(ROOT, allow_mixed_read_only=mixed)
                        self.assertEqual([row['id'] for row in result['accounts']], list(ACCOUNT_IDS))
                    else:
                        with self.assertRaises(PaperSafetyError):
                            _read_database(ROOT, allow_mixed_read_only=mixed)
                if mixed:
                    uid_queries = [query for query in queries if 'buid' in query.lower()]
                    self.assertTrue(all('WHERE' in query and 'REAL_PRIVATE' not in query for query in uid_queries))
                    if any(kind == 'ACTUAL' and name == 'ATM_PAPER_04' for name, kind, uid in extra):
                        self.assertEqual(uid_queries, [])

    def test_explicit_live_paper(self):
        if os.environ.get('ATM_PAPER') != 'confirm':
            self.skipTest('ATM_PAPER=confirm required')
        client = None
        sampler = None
        mode = os.environ.get('ATM_PAPER_MODE', 'status')
        started = time.monotonic()
        operation = 'input_validation'
        stage = 'input/target validation'
        missing_samples = 0
        completed_samples = 0
        try:
            if mode not in MODES:
                raise ValueError('Unknown ATM_PAPER_MODE')
            if mode == 'resume_virtual_only':
                virtual_resume_target()
            elif attach_target(mode) is None:
                manual_target(mode)
            allow_mixed_read_only = mixed_observation(mode)
            from paper_sampling import inspection_enabled, PaperSampler
            inspect = inspection_enabled(mode)
            symbols = selection()
            if mode == 'preflight':
                from paper_accounts import run_accounts
                run_accounts(None, emit, symbols, 'preflight', repository_root=ROOT, log_dir=LOG_DIR)
                emit('paper_run_complete', mode=mode, attempted_mutations=0, shutdown=False)
                return
            operation = 'initial_connect'
            stage = 'initial target/config validation and IPC setup'
            client = LiveClient(symbols, connect=mode != 'monitor', mode=mode,
                                allow_mixed_read_only=allow_mixed_read_only)
            if inspect:
                sampler = PaperSampler(ROOT, client.pid, client.created, symbols, log_bytes)
            if mode == 'scale':
                scale(client)
            elif mode == 'analysis_attach':
                attach_analyses(client, symbols)
            elif mode in ('model_prepare', 'analysis_configure', 'analysis_status'):
                from paper_models import run_models
                limit = int(os.environ.get('ATM_PAPER_LIMIT', '1'))
                if not 1 <= limit <= 50:
                    raise ValueError('ATM_PAPER_LIMIT must be 1..50')
                run_models(client, emit, symbols, mode, limit)
            elif mode == 'resume_accounts':
                resume_accounts(client, symbols, int(os.environ['ATM_PAPER_LAUNCH']))
            elif mode == 'resume_virtual_only':
                resume_virtual_only(client, symbols)
            elif mode in ('accounts', 'account_status'):
                from paper_accounts import run_accounts
                run_accounts(client, emit, symbols, 'start' if mode == 'accounts' else 'status',
                             repository_root=ROOT, log_dir=LOG_DIR,
                             allow_mixed_read_only=allow_mixed_read_only)
            elif mode == 'history_switch':
                from paper_accounts import run_history_switch
                run_history_switch(client, emit, symbols, repository_root=ROOT, log_dir=LOG_DIR,
                                   reconnect=lambda: LiveClient(symbols))
            elif mode == 'history_inspect':
                from paper_accounts import run_history_inspect
                run_history_inspect(client, emit, symbols, repository_root=ROOT)
            elif mode == 'monitor':
                seconds = int(os.environ.get('ATM_PAPER_MONITOR_SECONDS', '0'))
                if not 0 <= seconds <= 86400:
                    raise ValueError('ATM_PAPER_MONITOR_SECONDS must be 0 (until target exits) or 1..86400')
                interval = int(os.environ.get('ATM_PAPER_MONITOR_INTERVAL', '30'))
                if not 5 <= interval <= 60:
                    raise ValueError('ATM_PAPER_MONITOR_INTERVAL must be 5..60')
                deadline = time.monotonic() + seconds if seconds else math.inf
                identity = (client.pid, client.created)
                next_sample = time.monotonic()
                measurement_token = None
                emit('paper_monitor_started', pid=client.pid, created=client.created,
                     interval_seconds=interval, missing_samples=0, completed_samples=0)
                if client.observe_measurement:
                    emit('paper_monitor_measurement_enabled', separate_monitor_allowed=False,
                         instruction='Do not run the separate virtual04 monitor concurrently')
                while True:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(min(max(0, next_sample-time.monotonic()), max(0, deadline-time.monotonic())))
                    if time.monotonic() >= deadline:
                        break
                    if not client.process.is_running():
                        emit('paper_monitor_complete', pid=client.pid, reason='original_target_exited',
                             missing_samples=missing_samples, completed_samples=completed_samples)
                        break
                    if not client.assistants:
                        operation = 'monitor_reconnect'
                        stage = 'monitor reconnect target/config validation and IPC setup'
                        try:
                            client = LiveClient(symbols, mode=mode, allow_mixed_read_only=allow_mixed_read_only)
                        except OSError as error:
                            if not checked_monitor_contention(error, client):
                                raise
                            missing_samples += 1
                            next_sample = time.monotonic() + interval
                            emit('paper_monitor_sample_skipped', pid=client.pid,
                                 stage=getattr(error, '_paper_stage', stage), operation=operation,
                                 missing_samples=missing_samples, completed_samples=completed_samples,
                                 skip_reason='checked_loopback_gui_listener_contention',
                                 next_sample_delay_seconds=interval, mutation_retry=False,
                                 **safe_error(error))
                            if sampler is not None:
                                sampler.record(client, outcome='skipped', reason='checked_loopback_gui_listener_contention',
                                               missing=missing_samples, completed=completed_samples)
                                next_sample = time.monotonic() + interval - time.time() % interval
                            continue
                        if (client.pid, client.created) != identity:
                            raise RuntimeError('Monitor target launch identity changed')
                    operation = 'monitor_sample'
                    sample_started = time.monotonic()
                    diagnostic, analyzer, measurement = None, None, None
                    try:
                        analyzer = analyzer_status(client)
                        diagnostic = monitor_sample(client, symbols, analyzer, missing_samples, completed_samples,
                                                    allow_mixed_read_only=allow_mixed_read_only)
                        if client.observe_measurement:
                            evidence = []
                            measurement_token = measurement_monitor_sample(client, measurement_token,
                                state_sink=evidence.append if sampler is not None else None)
                            measurement = evidence[0] if evidence else None
                    except ReadOnlyQueryTimeout as error:
                        if client.attempted_mutations != 0:
                            raise
                        timed_out_operation = client.operation
                        timed_out_stage = client.stage
                        # Revalidate before accepting a missing read sample. A
                        # dead/replaced target or changed collection flags fails.
                        client.validate()
                        missing_samples += 1
                        client.close()
                        next_sample = time.monotonic() + interval
                        emit('paper_monitor_sample_skipped', pid=client.pid,
                             stage=timed_out_stage, operation=timed_out_operation,
                             missing_samples=missing_samples, completed_samples=completed_samples,
                             skip_reason='read_only_query_timeout',
                             sample_elapsed_ms=(time.monotonic()-sample_started)*1000,
                             next_sample_delay_seconds=interval, mutation_retry=False,
                             **safe_error(error))
                        if sampler is not None:
                            sampler.record(client, outcome='skipped', reason='read_only_query_timeout',
                                missing=missing_samples, completed=completed_samples,
                                elapsed=(time.monotonic()-sample_started)*1000,
                                analyzer=analyzer, diagnostic=diagnostic, measurement=measurement)
                            next_sample = time.monotonic() + interval - time.time() % interval
                        continue
                    completed_samples += 1
                    emit('paper_monitor_sample_timing', sample_elapsed_ms=(time.monotonic()-sample_started)*1000,
                         missing_samples=missing_samples, completed_samples=completed_samples)
                    # Yield the live-gui listener between low-load samples so a
                    # separate explicit controller can inspect or stop paper trading.
                    client.close()
                    if sampler is not None:
                        sampler.record(client, outcome='ok', reason='sample', missing=missing_samples,
                            completed=completed_samples, elapsed=(time.monotonic()-sample_started)*1000,
                            analyzer=analyzer, diagnostic=diagnostic, measurement=measurement)
                    next_sample = time.monotonic() + interval
                    if sampler is not None:
                        next_sample -= time.time() % interval
            else:
                analyzer_status(client)
            emit('paper_run_complete', mode=mode, pid=client.pid,
                 attempted_mutations=client.attempted_mutations,
                 missing_samples=missing_samples, completed_samples=completed_samples,
                 elapsed_seconds=time.monotonic()-started, shutdown=False)
        except Exception as error:
            if sampler is not None and client is not None:
                client.close()
                try:
                    sampler.record(client, outcome='failure', reason='monitor_failure',
                                   missing=missing_samples, completed=completed_samples)
                except Exception:
                    emit('paper_inspection_write_error', reason='bounded_sample_unavailable', retry=False)
            if (mode == 'monitor' and client is not None and isinstance(error, client.psutil.NoSuchProcess) and
                    getattr(error, 'pid', None) == client.pid and not client.process.is_running()):
                emit('paper_monitor_complete', pid=client.pid, reason='original_target_exited',
                     missing_samples=missing_samples, completed_samples=completed_samples)
                return
            emit('paper_run_error', mode=mode,
                 stage=getattr(error, '_paper_stage', stage if operation == 'monitor_reconnect' or client is None else client.stage),
                 operation=getattr(error, '_paper_operation', operation if operation == 'monitor_reconnect' or client is None else client.operation),
                 attempted_mutations=client.attempted_mutations if client is not None else 0,
                 missing_samples=missing_samples, completed_samples=completed_samples,
                 retry=False, **safe_error(error))
            self.fail('Live paper runner failed: ' + type(error).__name__ + '; no retry')
        finally:
            if client is not None:
                client.close()
            if sampler is not None:
                sampler.close()
