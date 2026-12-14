"""Explicit opt-in control of BTCUSDT history on an already running Live Core.

Run only through tests/run_tests.py test_live_history_control with
ATM_BTC_HISTORY=on or ATM_BTC_HISTORY=off. Both modes preserve streaming.
No command is retried, including after an ambiguous delivery outcome.
AggTradeRestartRecoveryTests runs offline with an in-memory Worker and recording
IPC boundary. It opens no connections, writes no settings and starts no threads.
"""

import json
import os
from pathlib import Path
import queue
import time
import unittest


class LiveHistoryControlTests(unittest.TestCase):
    def testBTCUSDTHistoryControl(self):
        action = os.environ.get('ATM_BTC_HISTORY')
        if action is None:
            self.skipTest('Requires explicit ATM_BTC_HISTORY=on or off')
        self.assertIn(action, ('on', 'off'), 'ATM_BTC_HISTORY must be exactly on or off')

        from common.comm import ipc
        from common.program_config import normalizeProgramConfig

        root = Path(__file__).resolve().parents[2]
        # Read existing configuration only; loadProgramConfig may migrate/write it.
        try:
            with (root / 'sys/configs/common/system.config').open(encoding='utf-8') as stream:
                shared = json.load(stream)
            existingKey = shared['IPC']['authKey']
            config = normalizeProgramConfig(shared, 'live-gui', existingKey)['IPC']
        except Exception as error:
            raise self.failureException(
                f'Existing IPC configuration unavailable or invalid ({type(error).__name__}); no request sent') from None

        with (root / 'sys/configs/live/core/dmConfig_cSymbols.config').open(encoding='utf-8') as stream:
            symbols = json.load(stream)
        self.assertIsInstance(symbols, dict)
        self.assertTrue(all(isinstance(flags, dict) for flags in symbols.values()),
                        'Collection symbol settings must be objects')
        activeSymbols = {symbol for symbol, flags in symbols.items()
                         if flags.get('collectingStream') or flags.get('collectingHistorical')}
        self.assertEqual(activeSymbols, {'BTCUSDT'}, 'Only BTCUSDT may have active collection flags')
        self.assertIs(symbols['BTCUSDT'].get('collectingStream'), True,
                      'BTCUSDT streaming must already be enabled')
        self.assertIsInstance(symbols['BTCUSDT'].get('collectingHistorical'), bool)
        if symbols['BTCUSDT']['collectingHistorical'] is (action == 'on'):
            print(f'BTCUSDT history {action}: saved flags already match; no request sent.', flush=True)
            return

        queues = {name: queue.Queue() for name in ('MAIN', 'GUI')}
        assistants = []
        responses = []

        def receive(responder, requestID, result):
            responses.append((responder, result))

        try:
            main = ipc.IPCAssistant('MAIN', queues, programID='live-gui',
                                    socketConfig=config, remoteReady=False)
            assistants.append(main)
            gui = ipc.IPCAssistant('GUI', queues, programID='live-gui',
                                   socketConfig=config, remoteReady=False)
            assistants.append(gui)
            # Production SocketBridge exclusively binds the configured GUI port.
            # A running GUI causes failure here, before any command is sent.
            try:
                self.assertTrue(main.startRemote())
            except Exception as error:
                raise self.failureException(
                    f'GUI IPC listener unavailable ({type(error).__name__}); no request sent') from None
            self.assertTrue(gui.startRemote())
            requestID = gui.sendFAR(
                targetProcess='live-core/DATAMANAGER',
                functionID='setMarketDataCollection',
                functionParams={'symbols': ['BTCUSDT'], 'mode': (True, action == 'on')},
                farrHandler=receive)
            self.assertIsNotNone(requestID, 'Request dispatch failed; do not retry automatically')
            deadline = time.monotonic() + config['requestTimeout_s'] + 2
            while not responses and time.monotonic() < deadline:
                gui.processFARRs()
                if not responses:
                    time.sleep(0.05)
            self.assertTrue(responses, 'No confirmed response; outcome unknown, do not retry automatically')
            responder, result = responses[0]
            self.assertEqual(responder, 'live-core/DATAMANAGER')
            self.assertIsInstance(result, dict, 'Unconfirmed delivery; do not retry automatically')
            self.assertIs(result.get('result'), True, 'Core did not confirm a collection flag update')
            print(f'BTCUSDT history {action}: Live Core confirmed; streaming remains enabled.', flush=True)
        finally:
            for assistant in reversed(assistants):
                assistant.terminate()


class AggTradeRestartRecoveryTests(unittest.TestCase):
    T = 1797227400

    def fixture(self, available=None, collecting=(True, True)):
        from live.core.market_data import market

        class RecordingIPC:
            def __init__(self):
                self.calls = []

            def sendFAR(self, **params):
                self.calls.append(params)
                return len(self.calls)

            def sendPRDEDIT(self, **params):
                pass

        worker = market.Worker.__new__(market.Worker)
        worker._Worker__ipcA = RecordingIPC()
        worker._Worker__dmConfig = {'print_Warning': False, 'print_Error': False, 'print_Update': False}
        targets = ('kline', 'depth', 'aggTrade', 'metric')
        requests = {'active': {target: {} for target in targets},
                    'pending': {target: set() for target in targets},
                    'validBufferLength': 0, 'pauseRequested': False}
        worker._Worker__fetchRequests = requests
        worker._Worker__initializeFetchDispatchState()
        worker._Worker__fetchStatus = {f'fetchSpeed_{target}': None for target in targets}
        state = {'collecting': collecting, 'aggTrade_firstOpenTS': None,
                 'aggTrades_availableRanges': available, 'aggTrades_dummyRanges': None,
                 '_stream_aggTrades': {'aggTrades': [], 'ranges': [], 'firstOpenTS': None, 'lastOpenTS': None}}
        for kind in ('fill', 'refetch', 'import'):
            state[f'_fetch_aggTrades_{kind}'] = {'data': [], 'availableRanges': None, 'dummyRanges': None}
        worker._Worker__marketData = {'BTCUSDT': state}
        return market, worker, requests, state

    def row(self, market, minute, source=None, closed=True):
        return (minute, minute+59, 2, 3, 4, 5, 6, 7, closed,
                market.FORMATTEDDATATYPE_STREAMED if source is None else source)

    def receive(self, worker, row):
        worker._Worker__th_onDataStreamReceival({'params': {'symbol': 'BTCUSDT',
                                                         'streamType': 'aggTrade', 'streamedData': row}})

    def test_restart_gap_before_first_live_minute_without_first_open_discovery(self):
        market, worker, requests, state = self.fixture([[self.T-60, self.T-1]])
        live = self.row(market, self.T+120)
        self.receive(worker, live)
        self.assertEqual(requests['recovery'][('BTCUSDT', 'aggTrade')]['ranges'], [[self.T, self.T+119]])
        self.assertFalse(requests['pending']['aggTrade'])
        self.assertEqual(state['_stream_aggTrades']['aggTrades'], [live])
        self.assertEqual(state['aggTrades_availableRanges'], [[self.T-60, self.T-1]])
        self.assertIsNone(state['aggTrades_dummyRanges'])
        self.assertFalse(worker._Worker__ipcA.calls)
        self.assertTrue(worker._Worker__dispatchMarketRecoveries())
        call = worker._Worker__ipcA.calls[0]
        self.assertEqual(call['functionParams'], {'symbol': 'BTCUSDT', 'target': 'aggTrade',
                                                 'fetchTargetRanges': [[self.T, self.T+119]]})
        self.assertEqual(len(requests['active']['aggTrade']), 1)
        self.assertFalse(worker._Worker__dispatchMarketRecoveries())
        self.assertEqual(len(worker._Worker__ipcA.calls), 1)

    def test_new_symbol_disabled_history_and_open_rows_do_not_seed_recovery(self):
        for available, collecting, closed in ((None, (True, True), True),
                                               ([[self.T-60, self.T-1]], (True, False), True),
                                               ([[self.T-60, self.T-1]], (True, True), False)):
            with self.subTest(available=available, collecting=collecting, closed=closed):
                market, worker, requests, state = self.fixture(available, collecting)
                self.receive(worker, self.row(market, self.T+120, closed=closed))
                self.assertFalse(requests.get('recovery'))
                self.assertFalse(worker._Worker__ipcA.calls)

    def test_restart_gap_excludes_already_buffered_minutes(self):
        for archivedEmpty in (False, True):
            with self.subTest(archived_empty=archivedEmpty):
                market, worker, requests, state = self.fixture([[self.T-60, self.T-1]])
                buffered = ((self.T, self.T+59, None, None, None, None, None, None, True, market.FORMATTEDDATATYPE_EMPTY)
                            if archivedEmpty else self.row(market, self.T, market.FORMATTEDDATATYPE_FETCHED))
                state['_fetch_aggTrades_fill']['data'].append(buffered)
                self.receive(worker, self.row(market, self.T+120))
                self.assertEqual(requests['recovery'][('BTCUSDT', 'aggTrade')]['ranges'], [[self.T+60, self.T+119]])
                self.assertFalse(worker._Worker__dispatchMarketRecoveries())
                self.assertFalse(worker._Worker__ipcA.calls)

    def test_existing_request_and_pause_block_duplicate_dispatch(self):
        for blocked in ('active', 'paused'):
            with self.subTest(blocked=blocked):
                market, worker, requests, state = self.fixture([[self.T-60, self.T-1]])
                if blocked == 'active':
                    requests['active']['aggTrade'][91] = {'symbol': 'BTCUSDT', 'type': 'FILL',
                                                          'fetchedRanges': [], 'fetchTargetRanges': [[self.T, self.T+119]]}
                else:
                    requests['pauseRequested'] = True
                self.receive(worker, self.row(market, self.T+120))
                self.assertFalse(worker._Worker__dispatchMarketRecoveries())
                self.assertFalse(worker._Worker__ipcA.calls)
                self.assertIn(('BTCUSDT', 'aggTrade'), requests['recovery'])

    def test_long_restart_gap_uses_existing_one_day_dispatch_budget(self):
        market, worker, requests, state = self.fixture([[self.T-60, self.T-1]])
        self.receive(worker, self.row(market, self.T+3*86400))
        self.assertTrue(worker._Worker__dispatchMarketRecoveries())
        selected = worker._Worker__ipcA.calls[0]['functionParams']['fetchTargetRanges']
        self.assertEqual(selected, [[self.T, self.T+86400-1]])
        self.assertEqual(requests['recovery'][('BTCUSDT', 'aggTrade')]['ranges'], [[self.T, self.T+3*86400-1]])

    def test_unpublished_dummy_stays_uncovered_and_archive_empty_is_authoritative(self):
        market, worker, requests, state = self.fixture([[self.T-60, self.T-1]])
        self.receive(worker, self.row(market, self.T+120))
        self.assertTrue(worker._Worker__dispatchMarketRecoveries())
        requestID = next(iter(requests['active']['aggTrade']))
        dummy = (self.T, self.T+59, None, None, None, None, None, None, True, market.FORMATTEDDATATYPE_DUMMY)
        empty = (self.T+60, self.T+119, None, None, None, None, None, None, True, market.FORMATTEDDATATYPE_EMPTY)
        worker._Worker__th_saveDataFetchResult({'params': {'requestID': requestID, 'target': 'aggTrade',
                                                         'fetchedRange': [self.T, self.T+119],
                                                         'status': 'complete', 'data': [dummy, empty]}})
        self.assertEqual(state['_fetch_aggTrades_refetch']['data'], [empty])
        self.assertEqual(worker._Worker__uncoveredFetchRanges('BTCUSDT', 'aggTrade', [[self.T, self.T+119]]),
                         [[self.T, self.T+59]])
        self.assertIsNone(state['aggTrades_dummyRanges'])
        self.assertEqual(state['aggTrades_availableRanges'], [[self.T-60, self.T-1]])

    def test_tail_hook_does_not_reinterpret_preexisting_interior_holes(self):
        # Such older holes remain the existing history discovery's responsibility.
        market, worker, requests, state = self.fixture([[self.T-60, self.T-1], [self.T+120, self.T+179]])
        self.receive(worker, self.row(market, self.T+180))
        self.assertFalse(requests.get('recovery'))
        self.assertFalse(worker._Worker__ipcA.calls)
