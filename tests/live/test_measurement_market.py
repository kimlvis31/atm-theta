"""Opt-in RKLB-only market preparation, preserving the original fifty symbols.

Run through tests/run_tests.py. Without ATM_MEASUREMENT_MARKET=confirm only
offline unit tests run. No accounts, login, process launch or order functions.
"""
import json
import os
import time
import unittest
from unittest.mock import Mock

from test_live_paper import LiveClient, ROOT, LOG_DIR, selection, collection_matches


SYMBOL = 'RKLBUSDT'
ANALYSIS = 'MEASUREMENT_RKLB_ANALYSIS'
CONFIGURATION = 'SMA20'


def target(environment, launch):
    if environment.get('ATM_MEASUREMENT_MARKET') != 'confirm':
        raise ValueError('Explicit market preparation confirmation required')
    if (environment.get('ATM_MEASUREMENT_TARGET_PID') != str(launch.get('main'))
            or environment.get('ATM_MEASUREMENT_TARGET_CREATED') != str(launch.get('created'))
            or launch.get('selection_count') != 50):
        raise ValueError('Explicit launch_38 PID and creation time required')


def preserved(settings, original):
    if len(original) != 50 or len(set(original)) != 50 or SYMBOL in original:
        raise ValueError('The unchanged original fifty-symbol selection is required')
    if not isinstance(settings, dict):
        raise ValueError('Collection state unavailable')
    enabled = []
    for field in ('collectingStream', 'collectingHistorical'):
        active = set()
        for symbol, row in settings.items():
            if not isinstance(row, dict) or type(row.get(field, False)) is not bool:
                raise ValueError('Invalid collection state')
            if row.get(field, False):
                active.add(symbol)
        if active not in (set(original), set(original) | {SYMBOL}):
            raise ValueError('Only RKLB may extend the original fifty-symbol selection')
        enabled.append(active)
    if enabled[0] != enabled[1]:
        raise ValueError('Existing collection modes disagree; manual review required')
    return SYMBOL in enabled[0]


class MarketClient(LiveClient):
    def __init__(self, original):
        with (LOG_DIR / 'launch_38.json').open(encoding='utf-8-sig') as source:
            self.expectedLaunch = json.load(source)
        target(os.environ, self.expectedLaunch)
        self.original = tuple(original)
        super().__init__(list(original))

    def validate(self):
        if (self.pid, self.created) != (self.expectedLaunch['main'], self.expectedLaunch['created']):
            raise RuntimeError('Only the manually restarted launch_38 is permitted')
        target(os.environ, self.expectedLaunch)
        with (ROOT / 'sys/configs/live/core/dmConfig_cSymbols.config').open(encoding='utf-8') as source:
            settings = json.load(source)
        preserved(settings, self.original)
        super().validate()  # Existing process and port checks remain unchanged.

    def collection_matches(self, settings):
        preserved(settings, self.original)
        return True

    def _call(self, functionID, **params):
        if self.failed:
            raise RuntimeError('An uncertain request prohibits further requests')
        allowed = {'getMeasurementPaperStatus', 'setMarketDataCollection',
                   'addCurrencyAnalysisConfiguration', 'addCurrencyAnalysis'}
        if functionID not in allowed:
            raise ValueError('Outside market preparation allowlist')
        if functionID == 'setMarketDataCollection' and params != {'symbols': [SYMBOL], 'mode': (True, True)}:
            raise ValueError('Only RKLB realtime and historical collection is permitted')
        if functionID == 'addCurrencyAnalysisConfiguration' and (
                set(params) != {'currencyAnalysisConfigurationCode', 'currencyAnalysisConfiguration'}
                or params['currencyAnalysisConfigurationCode'] != CONFIGURATION
                or params['currencyAnalysisConfiguration'] != expected_configuration()):
            raise ValueError('Only the exact SMA20 configuration is permitted')
        if functionID == 'addCurrencyAnalysis' and params != dict(currencySymbol=SYMBOL,
                currencyAnalysisCode=ANALYSIS, currencyAnalysisConfigurationCode=CONFIGURATION):
            raise ValueError('Only the dedicated RKLB analysis is permitted')
        if functionID == 'getMeasurementPaperStatus' and params:
            raise ValueError('Status query takes no overrides')
        self.validate()
        destination = 'live-core/DATAMANAGER' if functionID == 'setMarketDataCollection' else 'live-core/TRADEMANAGER'
        responses = []
        def receive(responder, requestID, functionResult):
            responses.append(functionResult if responder == destination else None)
        try:
            request = self.gui.sendFAR(targetProcess=destination, functionID=functionID,
                functionParams=params, farrHandler=receive)
            if request is None:
                raise RuntimeError('Dispatch not confirmed; no retry')
            deadline = time.monotonic()+self.config['requestTimeout_s']+2
            while not responses and time.monotonic() < deadline:
                self.pump()
                time.sleep(.01)
            if not responses or not isinstance(responses[0], dict) or responses[0].get('result') is not True:
                self.gui.cancelFAR(request)
                raise RuntimeError('Response rejected or uncertain; no retry')
            return responses[0]
        except BaseException:
            self.failed = True
            raise


def expected_configuration():
    from live.core.cli.launch import validateConfiguration
    with (ROOT / 'scripts/live/analysis/sma20.json').open(encoding='utf-8') as source:
        return validateConfiguration(json.load(source))


def preparation(client, expected):
    result = client.call('getMeasurementPaperStatus')
    state = result.get('marketPreparation')
    if result.get('result') is not True or not isinstance(state, dict):
        raise RuntimeError('Required preparation evidence unavailable')
    if not {'configuration', 'analysis', 'collecting'} <= set(state):
        raise RuntimeError('Incomplete preparation evidence')
    configuration, analysis = state['configuration'], state['analysis']
    if configuration is not None and configuration != expected:
        raise RuntimeError('Existing SMA20 configuration differs; stopped')
    if analysis is not None and (not isinstance(analysis, dict) or
            (analysis.get('code'), analysis.get('symbol'), analysis.get('configurationCode')) !=
            (ANALYSIS, SYMBOL, CONFIGURATION)):
        raise RuntimeError('Existing analysis differs; stopped')
    if state['collecting'] not in ([False, False], [True, True], (False, False), (True, True)):
        raise RuntimeError('RKLB collection evidence unavailable or conflicting')
    return state


def prepare(client):
    expected = expected_configuration()
    state = preparation(client, expected)
    # Read all conflicts before the first mutation. Each mutation is sent once.
    if state['collecting'] in ([False, False], (False, False)):
        client.call('setMarketDataCollection', symbols=[SYMBOL], mode=(True, True))
        state = wait_collection(client, expected)
    if state['configuration'] is None:
        client.call('addCurrencyAnalysisConfiguration', currencyAnalysisConfigurationCode=CONFIGURATION,
                    currencyAnalysisConfiguration=expected)
        state = preparation(client, expected)
        if state['configuration'] != expected:
            raise RuntimeError('Configuration update not confirmed; no retry')
    if state['analysis'] is None:
        client.call('addCurrencyAnalysis', currencySymbol=SYMBOL, currencyAnalysisCode=ANALYSIS,
                    currencyAnalysisConfigurationCode=CONFIGURATION)
        state = preparation(client, expected)
    return {'prepared': state['analysis'] is not None, 'ready': bool(state['analysis'] and
            state['analysis'].get('ready') is True), 'originalSelectionPreserved': True}


def wait_collection(client, expected, *, clock=time.monotonic, pause=time.sleep, timeout=30):
    deadline = clock()+timeout
    while True:
        state = preparation(client, expected)
        if state['collecting'] in ([True, True], (True, True)):
            return state
        if clock() >= deadline:
            client.failed = True
            raise RuntimeError('Collection propagation not confirmed; mutation is never retried')
        pause(.25)


class MeasurementMarketUnitTests(unittest.TestCase):
    def test_original_fifty_preserved_and_only_rklb_added(self):
        original = [f'TEST{i}USDT' for i in range(50)]
        settings = {symbol: dict(collectingStream=True, collectingHistorical=True) for symbol in original}
        self.assertFalse(preserved(settings, original))
        settings[SYMBOL] = dict(collectingStream=True, collectingHistorical=True)
        self.assertTrue(preserved(settings, original))
        settings['OTHERUSDT'] = dict(collectingStream=True, collectingHistorical=True)
        with self.assertRaises(ValueError):
            preserved(settings, original)
        del settings['OTHERUSDT']
        settings[original[0]]['collectingStream'] = False
        with self.assertRaises(ValueError):
            preserved(settings, original)

    def test_explicit_launch_identity_required(self):
        launch = dict(main=38, created=100.0, selection_count=50)
        environment = dict(ATM_MEASUREMENT_MARKET='confirm', ATM_MEASUREMENT_TARGET_PID='38',
                           ATM_MEASUREMENT_TARGET_CREATED='100.0')
        target(environment, launch)
        for field in environment:
            with self.assertRaises(ValueError):
                target({key: value for key, value in environment.items() if key != field}, launch)

    def test_matching_setup_is_idempotent_and_conflict_never_mutates(self):
        expected = expected_configuration()
        state = dict(configuration=expected, collecting=[True, True], analysis=dict(code=ANALYSIS,
            symbol=SYMBOL, configurationCode=CONFIGURATION, ready=True))
        client = Mock()
        client.call.return_value = dict(result=True, marketPreparation=state)
        self.assertTrue(prepare(client)['ready'])
        self.assertEqual([call.args[0] for call in client.call.call_args_list], ['getMeasurementPaperStatus'])
        state['configuration'] = {}
        with self.assertRaises(RuntimeError):
            prepare(client)
        self.assertTrue(all(call.args[0] == 'getMeasurementPaperStatus' for call in client.call.call_args_list))

    def test_transport_blocks_accounts_other_symbols_and_uncertain_retries(self):
        client = MarketClient.__new__(MarketClient)
        client.failed = False
        client.validate = Mock(side_effect=AssertionError('must reject before transport'))
        for function, parameters in (
                ('setAccountTradeStatus', {'localID': 'ATM_PAPER_04', 'newStatus': True}),
                ('setMarketDataCollection', {'symbols': ['XRPUSDT'], 'mode': (True, True)}),
                ('addCurrencyAnalysis', dict(currencySymbol='XRPUSDT', currencyAnalysisCode='PAPER_XRPUSDT',
                    currencyAnalysisConfigurationCode=CONFIGURATION))):
            with self.assertRaises(ValueError):
                client._call(function, **parameters)
        client.validate.assert_not_called()
        client.failed = True
        with self.assertRaises(RuntimeError):
            client._call('getMeasurementPaperStatus')

    def test_dispatch_uses_existing_datamanager_endpoint(self):
        client = MarketClient.__new__(MarketClient)
        client.failed = False
        client.validate = Mock()
        client.gui = Mock()
        client.config = {'requestTimeout_s': 1}
        def dispatch(**parameters):
            self.assertEqual(parameters['targetProcess'], 'live-core/DATAMANAGER')
            self.assertEqual(parameters['functionParams'], {'symbols': [SYMBOL], 'mode': (True, True)})
            parameters['farrHandler']('live-core/DATAMANAGER', 'stub', {'result': True})
            return 'stub'
        client.gui.sendFAR.side_effect = dispatch
        self.assertTrue(client._call('setMarketDataCollection', symbols=[SYMBOL], mode=(True, True))['result'])
        client.gui.sendFAR.assert_called_once()

    def test_collection_propagation_polls_reads_without_repeating_mutation(self):
        expected = expected_configuration()
        client = Mock()
        base = dict(configuration=expected, analysis=None)
        client.call.side_effect = [dict(result=True, marketPreparation=dict(base, collecting=flags))
                                   for flags in ([False, False], [False, False], [True, True])]
        now = [0]
        def pause(delay):
            now[0] += delay
        state = wait_collection(client, expected, clock=lambda: now[0], pause=pause)
        self.assertEqual(state['collecting'], [True, True])
        self.assertEqual([call.args[0] for call in client.call.call_args_list], ['getMeasurementPaperStatus']*3)

    def test_extra_symbol_flag_is_optional_and_limited_to_three_modes(self):
        original = [f'TEST{i}USDT' for i in range(50)]
        settings = {symbol: dict(collectingStream=True, collectingHistorical=True) for symbol in original}
        self.assertTrue(collection_matches(settings, original, 'monitor', {}))
        settings[SYMBOL] = dict(collectingStream=True, collectingHistorical=True)
        self.assertFalse(collection_matches(settings, original, 'monitor', {}))
        environment = {'ATM_MULTI_EXTRA_RKLB': 'confirm'}
        for mode in ('monitor', 'account_status', 'resume_virtual_only'):
            self.assertTrue(collection_matches(settings, original, mode, environment))
        for mode in ('accounts', 'status', 'resume_accounts', None):
            with self.assertRaises(ValueError):
                collection_matches(settings, original, mode, environment)
        settings['OTHERUSDT'] = settings[SYMBOL].copy()
        self.assertFalse(collection_matches(settings, original, 'monitor', environment))
        del settings['OTHERUSDT']
        settings[original[0]]['collectingHistorical'] = False
        self.assertFalse(collection_matches(settings, original, 'monitor', environment))


class MeasurementMarketOptIn(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_MEASUREMENT_MARKET') == 'confirm', 'explicit market opt-in required')
    def test_prepare(self):
        client = MarketClient(selection())
        try:
            print(json.dumps({'event': 'measurement_market_prepared', **prepare(client)}), flush=True)
        finally:
            client.close()
