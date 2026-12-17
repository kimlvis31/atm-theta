"""Opt-in ATM_PAPER_04 provisioning via existing authenticated GUI APIs only.

Run through tests/run_tests.py test_live_measurement_paper. Default: offline
guard tests only. Live opt-in requires ATM_MEASUREMENT_PAPER=confirm, explicit
ATM_MEASUREMENT_PID / ATM_MEASUREMENT_CREATED, and a single MODE of status,
create, fund, configure, start, monitor. Each mutation mode separately requires
ATM_MEASUREMENT_CONFIRM_<MODE>=confirm. Never retries uncertain mutations.
The encrypted receipt is a durable authorized log, not an automatic recovery
mechanism. Existing accounts without matching receipt require manual review.
"""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import queue
import secrets
import time
import unittest
from unittest.mock import Mock, patch

import test_live_paper as paper
from paper_accounts import _dpapi, PaperSafetyError

ROOT = Path(__file__).resolve().parents[2]
ACCOUNT = 'ATM_PAPER_04'
SYMBOLS = ('XRPUSDT', 'RKLBUSDT')
ANALYSES = {'XRPUSDT': 'PAPER_XRPUSDT', 'RKLBUSDT': 'MEASUREMENT_RKLB_ANALYSIS'}
ANALYSIS_CONFIGS = {'XRPUSDT': 'PAPER_A04', 'RKLBUSDT': 'SMA20'}
CODES = {'XRPUSDT': 'PAPER04_MEASUREMENT_XRP', 'RKLBUSDT': 'PAPER04_MEASUREMENT_RKLB'}
TEMPLATE_CODES = {'XRPUSDT': 'MEASUREMENT_XRP_DISABLED', 'RKLBUSDT': 'MEASUREMENT_RKLB_DISABLED'}
MODES = {'status', 'create', 'fund', 'configure', 'start', 'monitor'}


def authorization(environment):
    mode = environment.get('ATM_MEASUREMENT_MODE', 'status')
    if environment.get('ATM_MEASUREMENT_PAPER') != 'confirm' or mode not in MODES:
        raise PaperSafetyError('Explicit measurement paper authorization required')
    if mode not in ('status', 'monitor') and environment.get('ATM_MEASUREMENT_CONFIRM_' + mode.upper()) != 'confirm':
        raise PaperSafetyError('Explicit confirmation required for this single setup phase')
    try:
        pid = int(environment['ATM_MEASUREMENT_PID'])
        created = float(environment['ATM_MEASUREMENT_CREATED'])
    except (KeyError, TypeError, ValueError, OverflowError):
        raise PaperSafetyError('Explicit Live PID and creation time required') from None
    if pid <= 0 or not math.isfinite(created) or created <= 0:
        raise PaperSafetyError('Invalid Live process identity')
    return mode, pid, created


def guarded_status(state, token=None, stopped=False, flat=False):
    if (not isinstance(state, dict) or state.get('result') is not True or
            state.get('exists') is not True or state.get('id') != ACCOUNT or
            any(state.get(key) is not True for key in ('virtual', 'uidAbsent', 'virtualServerConfirmed')) or
            state.get('status') != 'ACTIVE' or type(state.get('tradeStatus')) is not bool or
            not isinstance(state.get('runtimeToken'), str) or not state['runtimeToken'] or
            any(state.get(key) != 0 for key in ('enabledOutsideSelection', 'nonzeroOutsideSelection', 'unknownOutsideSelection', 'pendingOutsideSelection')) or
            set(state.get('positions', {})) != set(SYMBOLS)):
        raise PaperSafetyError('Exact fourth virtual account identity/state not proven')
    if token is not None and state['runtimeToken'] != token:
        raise PaperSafetyError('Account runtime identity changed; manual review required')
    if stopped and state['tradeStatus'] is not False:
        raise PaperSafetyError('Setup requires stopped fourth virtual account')
    if flat and any(p.get('quantity') != 0 or p.get('orderRequestPending') is not False or
                    p.get('pendingHandlers') != 0 for p in state['positions'].values()):
        raise PaperSafetyError('Setup requires confirmed flat, idle positions')
    return state


class Receipt:
    def __init__(self):
        directory = ROOT / 'logs/live/core'
        if not directory.is_dir():
            raise PaperSafetyError('Existing authorized log directory required')
        self.path = directory / 'measurement_paper04.dpapi'
        try:
            self.state = json.loads(_dpapi(self.path.read_bytes(), decrypt=True)) if self.path.exists() else {
                'version': 1, 'id': ACCOUNT, 'steps': {}, 'password': secrets.token_urlsafe(32)}
        except Exception:
            raise PaperSafetyError('Protected receipt unavailable; manual review required') from None
        if self.state.get('version') != 1 or self.state.get('id') != ACCOUNT:
            raise PaperSafetyError('Receipt identity mismatch')

    def save(self):
        protected = _dpapi(json.dumps(self.state).encode('utf-8'))
        with self.path.open('wb') as stream:
            stream.write(protected)
            stream.flush()
            os.fsync(stream.fileno())

    def begin(self, name):
        if name in self.state['steps']:
            raise PaperSafetyError('Phase already attempted; inspect evidence, never reissue automatically')
        self.state['steps'][name] = 'intent'
        self.save()

    def complete(self, name):
        self.state['steps'][name] = 'complete'
        self.save()


class MeasurementClient(paper.LiveClient):
    """Own fixed-account allowlist; reuse process/listener identity validation."""
    def __init__(self, pid, created):
        import psutil
        from common.comm import ipc
        from common.program_config import normalizeProgramConfig
        self.pid, self.created, self.psutil, self.ipc = pid, created, psutil, ipc
        self.process = psutil.Process(pid)
        self.assistants, self.failed = [], False
        self.stage, self.operation = 'measurement connection', 'connect'
        self.symbols = paper.selection()
        with (ROOT / 'sys/configs/common/system.config').open(encoding='utf-8') as stream:
            shared = json.load(stream)
        self.config = normalizeProgramConfig(shared, 'live-gui', shared['IPC']['authKey'])['IPC']
        self.validate()
        # Never disturb another observer's GUI listener. startRemote owns the
        # existing IPC exclusivity guard and rejection aborts this client.
        queues = {name: queue.Queue() for name in ('MAIN', 'GUI')}
        try:
            for name in ('MAIN', 'GUI'):
                assistant = ipc.IPCAssistant(name, queues, programID='live-gui', socketConfig=self.config, remoteReady=False)
                assistant._IPCAssistant__logger = lambda *args, **kwargs: None
                self.assistants.append(assistant)
            self.main, self.gui = self.assistants
            if not self.main.startRemote() or not self.gui.startRemote():
                raise PaperSafetyError('GUI IPC listener busy; stop and coordinate observers')
            self.validate()
        except BaseException:
            self.close()
            raise

    def collection_matches(self, settings):
        original = set(self.symbols)
        if (len(self.symbols) != 50 or len(original) != 50 or
                'XRPUSDT' not in original or 'RKLBUSDT' in original):
            raise PaperSafetyError('Original fifty-symbol selection must remain unchanged')
        expected = original | {'RKLBUSDT'}
        if not isinstance(settings, dict) or any(not isinstance(row, dict) or
                any(type(row.get(key, False)) is not bool for key in ('collectingStream', 'collectingHistorical'))
                for row in settings.values()):
            raise PaperSafetyError('Invalid collection flags')
        return all({symbol for symbol, row in settings.items() if row.get(key, False)} == expected
                   for key in ('collectingStream', 'collectingHistorical'))

    def call(self, function_id, **params):
        read = function_id == 'getMeasurementPaperStatus'
        allowed = {'addAccount', 'verifyPassword', 'transferBalance', 'updateAllocationRatio',
                   'updatePositionTraderParams', 'updatePositionTradeStatus', 'setAccountTradeStatus', 'addTradeConfiguration'}
        if self.failed or (not read and function_id not in allowed):
            raise PaperSafetyError('Request prohibited or previous result uncertain')
        if read and params:
            raise PaperSafetyError('Measurement status takes no account selector')
        if not read:
            if function_id == 'addTradeConfiguration':
                if set(params) != {'tradeConfigurationCode', 'tradeConfiguration'} or params['tradeConfigurationCode'] not in CODES.values():
                    raise PaperSafetyError('Only fourth-account measurement configuration codes allowed')
                config = params['tradeConfiguration']
                if (config.get('strategyType') != 'two_symbol_measurement' or
                        config.get('strategyParams') != {'enabled': True, 'virtualOnly': True} or
                        config.get('leverage') != 1 or config.get('isolated') is not True):
                    raise PaperSafetyError('Only isolated virtual-only measurement settings allowed')
            elif params.get('localID') != ACCOUNT:
                raise PaperSafetyError('Only fourth virtual account allowed')
            if function_id == 'addAccount' and (params.get('accountType') != 'VIRTUAL' or params.get('buid', 'missing') is not None):
                raise PaperSafetyError('Only virtual account without exchange UID allowed')
            if any(key.lower().replace('_', '') in ('apikey', 'secretkey', 'apisecret', 'encryption') for key in params):
                raise PaperSafetyError('Exchange credentials forbidden')
            if function_id == 'transferBalance' and (params.get('asset') != 'USDT' or params.get('amount') != 50.0):
                raise PaperSafetyError('Only the single initial synthetic 50 USDT funding allowed')
            if function_id in ('updatePositionTraderParams', 'updatePositionTradeStatus') and params.get('positionSymbol') not in SYMBOLS:
                raise PaperSafetyError('Only the two measurement positions allowed')
            if function_id == 'setAccountTradeStatus' and params.get('newStatus') is not True:
                raise PaperSafetyError('Only explicit initial paper04 start allowed')
        self.validate()
        response = []
        def receive(responder, request_id, result):
            if responder != 'live-core/TRADEMANAGER':
                self.failed = True
                response.append(None)
            else:
                response.append(result)
        request = self.gui.sendFAR(targetProcess='live-core/TRADEMANAGER', functionID=function_id,
                                   functionParams=params, farrHandler=receive)
        if request is None:
            self.failed = True
            raise PaperSafetyError('Dispatch uncertain; manual review, no retry')
        deadline = time.monotonic() + self.config['requestTimeout_s'] + 2
        while not response and time.monotonic() < deadline:
            self.pump()
            time.sleep(.01)
        if not response or not isinstance(response[0], dict) or response[0].get('result') is not True:
            self.gui.cancelFAR(request)
            self.failed = True
            raise PaperSafetyError('Response rejected or uncertain; manual review, no retry')
        return response[0]


def runtime_status(client, receipt=None, stopped=False, flat=False):
    return guarded_status(client.call('getMeasurementPaperStatus'),
                          None if receipt is None else receipt.state.get('runtimeToken'), stopped, flat)


def wait_status(client, receipt, predicate):
    deadline = time.monotonic() + 30
    while True:
        state = runtime_status(client, receipt)
        if predicate(state):
            return state
        if time.monotonic() >= deadline:
            raise PaperSafetyError('State confirmation timed out; manual review, no retry')
        time.sleep(.5)


def provision(client, mode, receipt):
    if any(value != 'complete' for value in receipt.state['steps'].values()):
        raise PaperSafetyError('Unfinished prior intent; manual review, no retry')
    if mode == 'create':
        if client.call('getMeasurementPaperStatus').get('exists') is not False:
            raise PaperSafetyError('Fourth account already exists; never recreate')
        receipt.begin('create')
        started = time.time()
        client.call('addAccount', localID=ACCOUNT, buid=None, accountType='VIRTUAL', password=receipt.state['password'])
        deadline = time.monotonic() + 30
        while True:
            state = client.call('getMeasurementPaperStatus')
            try:
                state = guarded_status(state, stopped=True, flat=True)
                break
            except PaperSafetyError:
                if state.get('exists') and (state.get('virtual') is not True or state.get('uidAbsent') is not True):
                    raise
                if time.monotonic() >= deadline:
                    raise PaperSafetyError('New virtual account readiness uncertain; manual review, no recreate') from None
                time.sleep(.5)
        receipt.state.update(runtimeToken=state['runtimeToken'], runtimeObservedAt=state['runtimeObservedAt'],
                             creationAcknowledgedAt=time.time(), creationRequestAt=started)
        verification = client.call('verifyPassword', localID=ACCOUNT, password=receipt.state['password'])
        if verification.get('result_detailed', {}).get('isPasswordCorrect') is not True:
            raise PaperSafetyError('New fourth account password not confirmed; manual review')
        receipt.complete('create')
        return
    if receipt.state['steps'].get('create') != 'complete' or not receipt.state.get('creationAcknowledgedAt'):
        raise PaperSafetyError('Acknowledged creation receipt required')
    state = runtime_status(client, receipt, stopped=True, flat=True)
    verification = client.call('verifyPassword', localID=ACCOUNT, password=receipt.state['password'])
    if verification.get('result_detailed', {}).get('isPasswordCorrect') is not True:
        raise PaperSafetyError('Fourth account local password rejected')
    def mutate(step, function, **params):
        runtime_status(client, receipt, stopped=True, flat=True)
        receipt.begin(step)
        result = client.call(function, **params)
        receipt.complete(step)
        return result
    password = receipt.state['password']
    if mode == 'fund':
        if state['assets']['USDT']['crossWalletBalance'] != 0:
            raise PaperSafetyError('Funding requires exact zero balance; never top up or repeat')
        mutate('fund', 'transferBalance', localID=ACCOUNT, password=password, asset='USDT', amount=50.0)
        wait_status(client, receipt, lambda value: value['assets']['USDT']['crossWalletBalance'] == 50.0)
    elif mode == 'configure':
        if receipt.state['steps'].get('fund') != 'complete' or state['assets']['USDT']['crossWalletBalance'] != 50:
            raise PaperSafetyError('Confirmed initial 50 USDT required')
        actual = {row.get('code'): row for row in state.get('analysis', [])}
        for symbol, code in ANALYSES.items():
            row = actual.get(code, {})
            if (row.get('symbol') != symbol or row.get('configurationCode') != ANALYSIS_CONFIGS[symbol]
                    or row.get('chronologicalStatus') != 'current'):
                raise PaperSafetyError('Both exact analyses must be current before account setup')
        template = json.loads((ROOT / 'scripts/live/two_symbol_measurement.json').read_text(encoding='utf-8'))
        for symbol in SYMBOLS:
            code = CODES[symbol]
            config = deepcopy(template['tradeConfigurations'][TEMPLATE_CODES[symbol]])
            config['strategyParams'].update(enabled=True, virtualOnly=True)
            existing = state.get('tradeConfigurations', {}).get(code)
            if existing is not None and existing != config:
                raise PaperSafetyError('Existing measurement trade configuration differs')
            if existing is None:
                mutate('config_' + symbol, 'addTradeConfiguration', tradeConfigurationCode=code, tradeConfiguration=config)
            mutate('params_' + symbol, 'updatePositionTraderParams', localID=ACCOUNT, password=password,
                   positionSymbol=symbol, newCurrencyAnalysisCode=ANALYSES[symbol], newTradeConfigurationCode=code,
                   newAssumedRatio=.5, newMaxAllocatedBalance=10.0)
        mutate('allocation', 'updateAllocationRatio', localID=ACCOUNT, password=password, asset='USDT', newAllocationRatio=1.0)
        wait_status(client, receipt, lambda value: all(value['positions'][s].get('tradable') is True and
            value['positions'][s].get('leverage') == 1 and value['positions'][s].get('isolated') is True for s in SYMBOLS))
        for symbol in SYMBOLS:
            mutate('enable_' + symbol, 'updatePositionTradeStatus', localID=ACCOUNT, password=password,
                   positionSymbol=symbol, newTradeStatus=True)
        receipt.state['configured'] = True
        receipt.save()
    elif mode == 'start':
        if receipt.state.get('configured') is not True or state['assets']['USDT']['crossWalletBalance'] != 50:
            raise PaperSafetyError('Exact initial configured fourth account required')
        actual = {row.get('code'): row for row in state.get('analysis', [])}
        if any(actual.get(ANALYSES[s], {}).get('chronologicalStatus') != 'current' or
               actual.get(ANALYSES[s], {}).get('configurationCode') != ANALYSIS_CONFIGS[s] for s in SYMBOLS):
            raise PaperSafetyError('Both exact analyses must still be current at initial start')
        for symbol, position in state['positions'].items():
            if (position.get('currencyAnalysisCode') != ANALYSES[symbol] or position.get('tradeConfigurationCode') != CODES[symbol]
                    or position.get('maxAllocatedBalance') != 10 or position.get('leverage') != 1 or
                    position.get('isolated') is not True or position.get('tradeStatus') is not True):
                raise PaperSafetyError('Fourth account position settings changed')
        mutate('start', 'setAccountTradeStatus', localID=ACCOUNT, password=password, newStatus=True)
        wait_status(client, receipt, lambda value: value['tradeStatus'] is True and value.get('measurement', {}).get('armed') is True)


def emit_status(state):
    # Runtime identity token, password, receipt and arbitrary error text excluded.
    def diagnostic(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: diagnostic(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [diagnostic(item) for item in value]
        return value
    print(json.dumps(diagnostic({'event': 'measurement_paper04', 'observerEpochSeconds': time.time(),
        'id': ACCOUNT, 'exists': state.get('exists'),
        'tradeStatus': state.get('tradeStatus'), 'assets': state.get('assets'),
        'analysis': [{key: row.get(key) for key in (
            'code', 'symbol', 'configurationCode', 'status', 'chronologicalStatus',
            'lastReceived', 'generalIndicatorCount', 'generalIndicatorsReady')}
            for row in state.get('analysis', []) if isinstance(row, dict) and row.get('code') in ANALYSES.values()],
        'positions': state.get('positions'), 'measurement': state.get('measurement')}), allow_nan=False), flush=True)


class MeasurementPaperRunnerTests(unittest.TestCase):
    def test_status_analysis_output_contains_only_expected_codes_and_fields(self):
        fields = {'code', 'symbol', 'configurationCode', 'status', 'chronologicalStatus',
                  'lastReceived', 'generalIndicatorCount', 'generalIndicatorsReady'}
        state = {'analysis': [
            {'code': ANALYSES[symbol], 'symbol': symbol, 'configurationCode': ANALYSIS_CONFIGS[symbol],
             'status': 'RUNNING', 'chronologicalStatus': 'stale', 'lastReceived': 123,
             'generalIndicatorCount': 1, 'generalIndicatorsReady': 0,
             'appliedAccounts': ['PRIVATE_ACCOUNT'], 'apiKey': 'PRIVATE_KEY'} for symbol in SYMBOLS] +
            [{'code': 'PRIVATE_OTHER_ANALYSIS', 'symbol': 'OTHERUSDT'}]}
        with patch('builtins.print') as output:
            emit_status(state)
        encoded = output.call_args.args[0]
        report = json.loads(encoded)
        self.assertEqual({row['code'] for row in report['analysis']}, set(ANALYSES.values()))
        self.assertTrue(all(set(row) == fields for row in report['analysis']))
        self.assertEqual(report['analysis'][0]['chronologicalStatus'], 'stale')
        self.assertEqual(report['analysis'][0]['lastReceived'], 123)
        self.assertNotIn('PRIVATE', encoded)
        self.assertEqual(state['analysis'][0]['apiKey'], 'PRIVATE_KEY')

    def test_status_nonfinite_diagnostics_are_null_without_changing_source(self):
        state = {'exists': True, 'runtimeToken': 'PRIVATE_TOKEN', 'password': 'PRIVATE_PASSWORD',
                 'assets': {'USDT': {'availableBalance': float('inf'), 'walletBalance': 50.0}},
                 'positions': {'XRPUSDT': {'liquidationPrice': float('-inf'), 'quantity': 0.0}},
                 'measurement': {'samples': [float('nan'), 1.0], 'armed': False}}
        with patch('builtins.print') as output:
            emit_status(state)
        encoded = output.call_args.args[0]
        report = json.loads(encoded)
        self.assertIsNone(report['assets']['USDT']['availableBalance'])
        self.assertIsNone(report['positions']['XRPUSDT']['liquidationPrice'])
        self.assertEqual(report['measurement']['samples'], [None, 1.0])
        self.assertEqual(report['assets']['USDT']['walletBalance'], 50.0)
        self.assertTrue(math.isinf(state['assets']['USDT']['availableBalance']))
        self.assertTrue(math.isnan(state['measurement']['samples'][0]))
        self.assertNotIn('PRIVATE', encoded)
        self.assertIn('observerEpochSeconds', report)

    def test_fourth_client_requires_exact_original_fifty_plus_rklb_both_flags(self):
        client = MeasurementClient.__new__(MeasurementClient)
        client.symbols = ['XRPUSDT'] + ['OFFLINE%02dUSDT' % i for i in range(49)]
        original = set(client.symbols)
        settings = {s: {'collectingStream': True, 'collectingHistorical': True}
                    for s in original | {'RKLBUSDT'}}
        self.assertTrue(client.collection_matches(settings))
        for key in ('collectingStream', 'collectingHistorical'):
            missing = deepcopy(settings)
            missing['RKLBUSDT'][key] = False
            self.assertFalse(client.collection_matches(missing))
            changed = deepcopy(settings)
            changed['OFFLINE00USDT'][key] = False
            changed['UNAUTHORIZEDUSDT'] = {'collectingStream': True, 'collectingHistorical': True}
            self.assertFalse(client.collection_matches(changed))
        client.symbols.append('RKLBUSDT')
        with self.assertRaises(PaperSafetyError):
            client.collection_matches(settings)

    def test_authorization_is_explicit_and_phase_specific(self):
        with self.assertRaises(PaperSafetyError):
            authorization({})
        environment = dict(ATM_MEASUREMENT_PAPER='confirm', ATM_MEASUREMENT_MODE='create',
                           ATM_MEASUREMENT_PID='123', ATM_MEASUREMENT_CREATED='100')
        with self.assertRaises(PaperSafetyError):
            authorization(environment)
        environment['ATM_MEASUREMENT_CONFIRM_CREATE'] = 'confirm'
        self.assertEqual(authorization(environment), ('create', 123, 100.0))

    def test_wrong_account_or_uid_cannot_pass_guard(self):
        for state in ({}, {'result': True, 'exists': True, 'id': 'ACTUAL'},
                      {'result': True, 'exists': True, 'id': ACCOUNT, 'virtual': False}):
            with self.assertRaises(PaperSafetyError):
                guarded_status(state)

    def test_explicit_live_measurement_paper(self):
        if os.environ.get('ATM_MEASUREMENT_PAPER') != 'confirm':
            self.skipTest('ATM_MEASUREMENT_PAPER=confirm required')
        mode, pid, created = authorization(os.environ)
        client = MeasurementClient(pid, created)
        try:
            if mode in ('status', 'monitor'):
                seconds = int(os.environ.get('ATM_MEASUREMENT_SECONDS', '300'))
                if not 1 <= seconds <= 86400:
                    raise PaperSafetyError('Monitor duration must be 1..86400 seconds')
                deadline = time.monotonic() + seconds
                while True:
                    state = client.call('getMeasurementPaperStatus')
                    if state.get('exists'):
                        guarded_status(state)
                    emit_status(state)
                    if mode == 'status' or time.monotonic() >= deadline:
                        break
                    time.sleep(min(30, max(0, deadline-time.monotonic())))
            else:
                provision(client, mode, Receipt())
                emit_status(client.call('getMeasurementPaperStatus'))
        finally:
            client.close()


class MeasurementPaperReadOnlyGuardTests(unittest.TestCase):
    def fixture(self, virtual=True, uid=None):
        import test_master_trade_orders as master
        cls = master.production_class('src/live/core/trading/accounts/accounts.py', 'Accounts')
        owner = cls.__new__(cls)
        target = Mock()
        target.isVirtual.return_value = virtual
        target.getAccountDescription.return_value = {
            'accountType': 'VIRTUAL' if virtual else 'ACTUAL', 'buid': uid,
            'status': 'ACTIVE', 'tradeStatus': False, 'assets': {'USDT': {'crossWalletBalance': 50.0}},
            'positions': {s: {'quantity': 0.0, 'tradeStatus': False} for s in SYMBOLS}}
        target.getTwoSymbolMeasurementStatus.return_value = {'armed': False}
        real = Mock()
        real.getAccountDescription.side_effect = AssertionError('Unrelated account must never be inspected')
        owner._Accounts__accounts = {ACCOUNT: target, 'PRIVATE_REAL_ACCOUNT': real}
        owner._Accounts__virtualServer = Mock()
        return owner, target, real

    def test_status_reads_only_fixed_virtual_and_preserves_runtime_identity(self):
        owner, target, real = self.fixture()
        first = owner.getMeasurementPaperStatus()
        second = owner.getMeasurementPaperStatus()
        self.assertTrue(first['result'])
        self.assertTrue(first['uidAbsent'])
        self.assertEqual(first['runtimeToken'], second['runtimeToken'])
        self.assertNotIn('hashedPassword', json.dumps(first))
        self.assertNotIn('PRIVATE_REAL_ACCOUNT', json.dumps(first))
        real.getAccountDescription.assert_not_called()
        target.transferBalance.assert_not_called()

    def test_actual_uid_collision_and_missing_virtual_server_are_rejected(self):
        for virtual, uid in ((False, None), (True, 'EXCHANGE_UID')):
            owner, _, _ = self.fixture(virtual, uid)
            self.assertFalse(owner.getMeasurementPaperStatus()['result'])
        owner, _, _ = self.fixture()
        owner._Accounts__virtualServer.getAccount.return_value = None
        self.assertFalse(owner.getMeasurementPaperStatus()['result'])
        owner, target, _ = self.fixture()
        owner._Accounts__accounts['atm_paper_04'] = target
        self.assertFalse(owner.getMeasurementPaperStatus()['result'])

    def test_unknown_outside_quantity_is_reported_separately_and_blocks_setup(self):
        owner, target, _ = self.fixture()
        target.getAccountDescription.return_value['positions']['UNRELATEDUSDT'] = {
            'quantity': None, 'tradeStatus': False}
        state = owner.getMeasurementPaperStatus()
        self.assertEqual(state['nonzeroOutsideSelection'], 0)
        self.assertEqual(state['unknownOutsideSelection'], 1)
        with self.assertRaises(PaperSafetyError):
            guarded_status(state, stopped=True, flat=True)

    def test_read_only_handler_serves_market_preparation_without_fourth_account(self):
        import test_master_trade_orders as master
        cls = master.production_class('src/live/core/trading/trade_manager.py', 'TradeManager')
        manager = cls.__new__(cls)
        manager.ipcA = Mock()
        manager.ipcA.requesterMatches.return_value = True
        manager._TradeManager__accounts = Mock()
        manager._TradeManager__accounts.getMeasurementPaperStatus.return_value = {
            'result': True, 'exists': False, 'id': ACCOUNT}
        manager._TradeManager__currencyAnalyses = Mock()
        manager._TradeManager__currencyAnalyses.getPaperTestStatus.return_value = []
        manager._TradeManager__tradeConfigurations = Mock()
        manager._TradeManager__tradeConfigurations.getConfiguration.return_value = None
        manager._TradeManager__currencyAnalysisConfigurations = Mock()
        manager._TradeManager__currencyAnalysisConfigurations.getConfiguration.return_value = None
        manager._TradeManager__currencies = {}
        state = manager._TradeManager__far_getMeasurementPaperStatus('live-gui/GUI')
        self.assertFalse(state['exists'])
        self.assertEqual(state['marketPreparation'], {'configuration': None, 'analysis': None, 'collecting': None})
        self.assertFalse(manager._TradeManager__far_getMeasurementPaperStatus('MAIN')['result'])
