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


class RestartArchiveTaskRoutingTests(unittest.TestCase):
    """Reproduce conditional task routing; this does not verify observed input files."""

    def test_timestamp_tasks_without_archive_and_with_aggtrade_archive(self):
        from datetime import datetime, timezone
        from live.core.exchange.binance_api import BinanceAPIManager

        api = BinanceAPIManager.__new__(BinanceAPIManager)
        restart = 1797300300  # Reproduction input: 2026-12-15 11:05 KST (02:05 UTC).
        ranges = [[restart, restart + 59]]

        for target in ('aggTrade', 'depth'):
            with self.subTest(target=target, archive=False):
                tasks = api._BinanceAPIManager__generateFetchTasks(target, [], 'timestamp', ranges)
                self.assertEqual(len(tasks), 1)
                self.assertEqual(tasks[0]['source'], 'VISION')
                self.assertTrue(tasks[0]['dummyFill'])

        kline = api._BinanceAPIManager__generateFetchTasks('kline', [], 'timestamp', ranges)
        self.assertEqual([(task['source'], task['fetchTarget']) for task in kline], [('REST', ranges[0])])

        date = datetime.fromtimestamp(restart, timezone.utc).strftime('%Y-%m-%d')
        archive = [f'data/futures/um/daily/aggTrades/DASHUSDT/DASHUSDT-aggTrades-{date}.zip']
        with self.subTest(target='aggTrade', archive=True):
            tasks = api._BinanceAPIManager__generateFetchTasks('aggTrade', archive, 'timestamp', ranges)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]['source'], 'VISION')
            self.assertFalse(tasks[0]['dummyFill'])

        recent = int(time.time()) // 300 * 300
        metric = api._BinanceAPIManager__generateFetchTasks('metric', [], 'timestamp', [[recent, recent + 299]])
        self.assertEqual([(task['source'], task['fetchTarget']) for task in metric], [('REST', (recent, recent + 299))])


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


class MetricRecentRecoveryTests(unittest.TestCase):
    T = 1797227400

    def setUp(self):
        from unittest.mock import patch
        clock = patch('live.core.market_data.market.time.time', return_value=self.T+600)
        clock.start()
        self.addCleanup(clock.stop)

    def fixture(self, available=None, dummy=None, collecting=(True, True)):
        from live.core.market_data import market
        from types import SimpleNamespace
        worker = market.Worker.__new__(market.Worker)
        targets = ('kline', 'depth', 'aggTrade', 'metric')
        requests = {'active': {target: {} for target in targets},
                    'pending': {target: set() for target in targets},
                    'validBufferLength': 0, 'pauseRequested': False}
        worker._Worker__fetchRequests = requests
        worker._Worker__initializeFetchDispatchState()
        state = {'collecting': collecting, 'metric_firstOpenTS': None,
                 'metrics_availableRanges': available, 'metrics_dummyRanges': dummy,
                 '_stream_metrics': {'metrics': [], 'ranges': [], 'firstOpenTS': None, 'lastOpenTS': None}}
        for kind in ('fill', 'refetch', 'import'):
            state[f'_fetch_metrics_{kind}'] = {'data': [], 'availableRanges': None, 'dummyRanges': None}
        worker._Worker__marketData = {'BTCUSDT': state}
        calls, logs = [], []
        def send(**params):
            calls.append(params)
            return len(calls)
        worker._Worker__ipcA = SimpleNamespace(sendFAR=send)
        worker._Worker__logger = lambda **params: logs.append(params['message'])
        return market, worker, requests, state, calls, logs

    def receive(self, market, worker, minute):
        worker._Worker__th_onDataStreamReceival({'params': {'symbol': 'BTCUSDT', 'streamType': 'metric',
            'streamedData': (minute, minute+59, 1, 2, 3, True, market.FORMATTEDDATATYPE_STREAMED)}})

    def dispatch(self, worker):
        return worker._Worker__dispatchMarketRecoveries()

    def test_restart_registers_recent_tail_without_first_open_discovery(self):
        market, worker, requests, state, calls, logs = self.fixture([[self.T-60, self.T-1]])
        self.receive(market, worker, self.T+120)
        self.assertTrue(self.dispatch(worker))
        self.assertEqual(calls[0]['functionParams'], {'symbol': 'BTCUSDT', 'target': 'metric',
                         'fetchTargetRanges': [[self.T, self.T+119]], 'recentRecovery': True})
        self.assertIsNone(state['metric_firstOpenTS'])
        self.assertEqual(state['metrics_availableRanges'], [[self.T-60, self.T-1]])

    def test_exchange_not_ready_preserves_recovery_heap_and_pending(self):
        from copy import deepcopy
        market, worker, requests, state, calls, logs = self.fixture([[self.T-60, self.T-1]])
        worker._Worker__binanceFetchReady = False
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[self.T, self.T+59]], immediate=True)
        requests['pending']['metric'].add('BTCUSDT')
        before = deepcopy(requests)
        self.assertFalse(self.dispatch(worker))
        worker._Worker__pp_sendFetchRequests()
        self.assertEqual(requests, before)
        self.assertFalse(calls)

    def test_authenticated_exchange_signals_release_first_dispatch(self):
        for signal in ('register', 'info', 'kline', 'depth', 'aggTrade', 'metric'):
            with self.subTest(signal=signal):
                market, worker, requests, state, calls, logs = self.fixture([[self.T-60, self.T-1]])
                worker._Worker__binanceFetchReady = False
                worker._Worker__taskQueue = queue.Queue()
                worker._Worker__taskQueue_stream = queue.Queue()
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[self.T, self.T+59]], immediate=True)
                if signal == 'register':
                    handler = worker._Worker__far_registerCurrency
                elif signal == 'info':
                    handler = worker._Worker__far_onCurrencyInfoUpdate
                else:
                    handler = getattr(worker, '_Worker__far_on'+{'kline': 'Kline', 'depth': 'Depth',
                                      'aggTrade': 'AggTrade', 'metric': 'Metric'}[signal]+'StreamReceival')
                handler('GUI', 'BTCUSDT', {})
                self.assertFalse(worker._Worker__binanceFetchReady)
                self.assertFalse(self.dispatch(worker))
                self.assertTrue(worker._Worker__taskQueue.empty())
                self.assertTrue(worker._Worker__taskQueue_stream.empty())
                handler('BINANCEAPI', 'BTCUSDT', {})
                self.assertTrue(worker._Worker__binanceFetchReady)
                self.assertTrue(self.dispatch(worker))
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(requests['active']['metric']), 1)

    def test_uninitialized_offline_worker_keeps_dispatch_compatibility(self):
        market, worker, requests, state, calls, logs = self.fixture([[self.T-60, self.T-1]])
        self.assertFalse(hasattr(worker, '_Worker__binanceFetchReady'))
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[self.T, self.T+59]], immediate=True)
        self.assertTrue(self.dispatch(worker))

    def test_persisted_recent_interior_gap_dispatches_before_first_live(self):
        market, worker, requests, state, calls, logs = self.fixture(
            [[self.T-180, self.T-121], [self.T-60, self.T-1]])
        worker._Worker__scheduleMetricRecentRecovery('BTCUSDT')
        worker._Worker__scheduleMetricRecentRecovery('BTCUSDT')
        self.assertTrue(self.dispatch(worker))
        self.assertEqual(calls[0]['functionParams']['fetchTargetRanges'], [[self.T-120, self.T-61]])
        self.assertIs(calls[0]['functionParams'].get('recentRecovery'), True)
        self.assertIsNone(state['_stream_metrics']['firstOpenTS'])
        self.assertEqual(len(requests['active']['metric']), 1)

    def test_recent_partial_and_interior_gap_precede_historical_dummy(self):
        old = self.T-100*86400
        market, worker, requests, state, calls, logs = self.fixture(
            [[old, old+59], [self.T-180, self.T-121], [self.T-60, self.T-1]],
            [[old, old+59], [self.T-60, self.T-1]])
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        self.receive(market, worker, self.T)
        self.assertTrue(self.dispatch(worker))
        params = calls[0]['functionParams']
        self.assertIs(params.get('recentRecovery'), True)
        self.assertEqual(params['fetchTargetRanges'], [[self.T-120, self.T-1]])
        self.assertTrue(any(begin <= old <= end for begin, end in requests['recovery'][('BTCUSDT', 'metric')]['ranges']))

    def test_fresh_and_history_disabled_symbols_do_not_invent_restart_gap(self):
        for available, collecting in ((None, (True, True)), ([[self.T-60, self.T-1]], (True, False))):
            with self.subTest(available=available, collecting=collecting):
                market, worker, requests, state, calls, logs = self.fixture(available, collecting=collecting)
                self.receive(market, worker, self.T+120)
                self.assertFalse(self.dispatch(worker))
                self.assertFalse(calls)

    def test_recent_retry_allows_historical_rotation(self):
        from unittest.mock import patch
        old = self.T-100*86400
        market, worker, requests, state, calls, logs = self.fixture(
            [[old, old+59], [self.T-60, self.T-1]], [[old, old+59], [self.T-60, self.T-1]])
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        self.receive(market, worker, self.T)
        self.assertTrue(self.dispatch(worker))
        self.assertIs(calls[0]['functionParams'].get('recentRecovery'), True)
        # The first request finished without repairing either range.
        requests['active']['metric'].clear()
        deadline = requests['recovery'][('BTCUSDT', 'metric')]['deadline']
        with patch('live.core.market_data.market.time.time', return_value=deadline):
            self.assertTrue(self.dispatch(worker))
        params = calls[1]['functionParams']
        self.assertNotIn('recentRecovery', params)
        self.assertTrue(any(begin <= old <= end for begin, end in params['fetchTargetRanges']))

    def test_fifty_symbols_keep_existing_four_dispatch_tick_budget(self):
        from copy import deepcopy
        market, worker, requests, state, calls, logs = self.fixture([[self.T-60, self.T-1]])
        for index in range(50):
            symbol = f'TEST{index}USDT'
            worker._Worker__marketData[symbol] = deepcopy(state)
            worker._Worker__scheduleMarketRecovery(symbol, 'metric', [[self.T, self.T+59]], immediate=True)
        self.assertTrue(self.dispatch(worker))
        self.assertLessEqual(len(calls), 4)
        for call in calls:
            ranges = call['functionParams']['fetchTargetRanges']
            self.assertLessEqual(len(ranges), 16)
            self.assertLessEqual(sum(end-begin+1 for begin, end in ranges), 86400)

    def test_recent_cursor_advances_past_an_unrepaired_day(self):
        from unittest.mock import patch
        begin = self.T-3*86400
        market, worker, requests, state, calls, logs = self.fixture(
            [[begin, self.T-1]], [[begin, self.T-1]])
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        self.receive(market, worker, self.T)
        self.assertTrue(self.dispatch(worker))
        first = calls[0]['functionParams']['fetchTargetRanges']
        requests['active']['metric'].clear()
        deadline = requests['recovery'][('BTCUSDT', 'metric')]['lanes']['recent']['deadline']
        with patch('live.core.market_data.market.time.time', return_value=deadline):
            self.assertTrue(self.dispatch(worker))
        second = calls[1]['functionParams']['fetchTargetRanges']
        self.assertGreater(second[0][0], first[-1][1])
        self.assertIs(calls[1]['functionParams'].get('recentRecovery'), True)

    def test_growing_recent_tail_revisits_unresolved_ranges_within_one_rotation(self):
        from unittest.mock import patch
        for parallel, initialCount in ((parallel, count) for parallel in (False, True) for count in (2, 17, 18)):
            with self.subTest(parallel=parallel, initialCount=initialCount):
                first = self.T-86400
                initial = [[first+index*120, first+index*120+59] for index in range(initialCount)]
                market, worker, requests, state, calls, logs = self.fixture(
                    [[first, initial[-1][1]]], initial)
                occupied = [[first-100*86400, first-1]]
                if parallel:
                    requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'FILL', 'automatic': True,
                        'fetchedRanges': [], 'fetchTargetRanges': occupied}
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', initial, immediate=True)
                now, revisited, newSelected, oldSelections = self.T+600, False, False, 0
                firstAdded = first+initialCount*120
                for turn in range(8):
                    with patch('live.core.market_data.market.time.time', return_value=now):
                        self.assertTrue(self.dispatch(worker))
                        requestID = next(key for key in requests['active']['metric'] if key != 91)
                        selected = calls[-1]['functionParams']['fetchTargetRanges']
                        self.assertIs(calls[-1]['functionParams'].get('recentRecovery'), True)
                        self.assertLessEqual(len(selected), 16)
                        self.assertLessEqual(sum(end-begin+1 for begin, end in selected), 86400)
                        self.assertTrue(all(end < occupied[0][0] or begin > occupied[0][1]
                                            for begin, end in selected))
                        if turn and any(begin <= first <= end for begin, end in selected):
                            revisited = True
                        if any(begin < firstAdded for begin, end in selected):
                            oldSelections += 1
                            if oldSelections == 3:
                                self.assertTrue(revisited, 'New groups must preserve the older group rotation')
                        if any(begin <= firstAdded <= end for begin, end in selected):
                            newSelected = True
                        worker._Worker__th_saveDataFetchResult({'params': {'requestID': requestID,
                            'target': 'metric', 'fetchedRange': None, 'status': 'complete', 'data': []}})
                        newBegin = first+(initialCount+turn)*120
                        added = [[newBegin, newBegin+59]]
                        state['metrics_dummyRanges'] = state['metrics_dummyRanges']+added
                        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', added)
                        deadline = requests['recovery'][('BTCUSDT', 'metric')]['deadline']
                        self.assertGreaterEqual(deadline, now)
                    if deadline > now:
                        with patch('live.core.market_data.market.time.time', return_value=deadline-1):
                            count = len(calls)
                            self.assertFalse(self.dispatch(worker))
                            self.assertEqual(len(calls), count)
                    now = deadline
                    if revisited and newSelected:
                        break
                self.assertTrue(revisited, 'New groups must not indefinitely postpone an older unresolved minute')
                self.assertTrue(newSelected, 'New gaps must enter a subsequent rotation')

    def test_recent_rotation_cursor_stays_unchanged_when_ipc_dispatch_fails(self):
        from unittest.mock import patch
        begin = self.T-3*86400
        market, worker, requests, state, calls, logs = self.fixture(
            [[begin, self.T-1]], [[begin, self.T-1]])
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        self.assertTrue(self.dispatch(worker))
        recovery = requests['recovery'][('BTCUSDT', 'metric')]
        lane = recovery['lanes']['recent']['groups'][0]
        cursor, ceiling = lane['nextTS'], lane['cycleEndTS']
        deadline = lane['deadline']
        requests['active']['metric'].clear()
        worker._Worker__ipcA.sendFAR = lambda **unused: None
        with patch('live.core.market_data.market.time.time', return_value=deadline):
            self.assertFalse(self.dispatch(worker))
        self.assertEqual(lane['nextTS'], cursor)
        self.assertEqual(lane['cycleEndTS'], ceiling)
        self.assertGreater(lane['deadline'], deadline)

    def test_active_buffer_pause_and_shutdown_preserve_dispatch_guards(self):
        for blocked in ('active', 'buffer', 'pause', 'shutdown'):
            with self.subTest(blocked=blocked):
                market, worker, requests, state, calls, logs = self.fixture([[self.T-60, self.T-1]])
                self.receive(market, worker, self.T+120)
                if blocked == 'active':
                    requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'REFETCH',
                        'fetchedRanges': [], 'fetchTargetRanges': [[self.T, self.T+119]]}
                elif blocked == 'buffer':
                    state['_fetch_metrics_refetch']['data'] = [(self.T, self.T+59, 1, 2, 3, True, market.FORMATTEDDATATYPE_FETCHED)]
                elif blocked == 'pause':
                    requests['pauseRequested'] = True
                else:
                    worker._Worker__shuttingDown = True
                self.assertFalse(self.dispatch(worker))
                self.assertFalse(calls)
                if blocked != 'shutdown':
                    self.assertIn(('BTCUSDT', 'metric'), requests['recovery'])

    def test_nonoverlapping_recent_recovery_runs_beside_automatic_fill(self):
        market, worker, requests, state, calls, logs = self.fixture(
            [[self.T, self.T+59]], [[self.T, self.T+59]])
        requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'FILL', 'automatic': True,
            'fetchedRanges': [], 'fetchTargetRanges': [[self.T-100*86400, self.T-1]]}
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        self.assertTrue(self.dispatch(worker))
        self.assertEqual(calls[0]['functionParams']['fetchTargetRanges'], [[self.T, self.T+59]])
        self.assertIs(calls[0]['functionParams'].get('recentRecovery'), True)
        self.assertIn(91, requests['active']['metric'])
        self.assertEqual(len(requests['active']['metric']), 2)
        self.assertFalse(self.dispatch(worker))
        self.assertEqual(len(calls), 1)

    def test_automatic_fill_ranges_are_subtracted_before_recent_dispatch(self):
        market, worker, requests, state, calls, logs = self.fixture(
            [[self.T, self.T+179]], [[self.T, self.T+179]])
        requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'FILL', 'automatic': True,
            'fetchedRanges': [], 'fetchTargetRanges': [[self.T-100*86400, self.T+59]]}
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        self.assertTrue(self.dispatch(worker))
        self.assertEqual(calls[0]['functionParams']['fetchTargetRanges'], [[self.T+60, self.T+179]])
        self.assertEqual(requests['recovery'][('BTCUSDT', 'metric')]['ranges'], [[self.T, self.T+179]])

    def test_entirely_overlapping_recent_range_stays_queued(self):
        market, worker, requests, state, calls, logs = self.fixture(
            [[self.T, self.T+59]], [[self.T, self.T+59]])
        requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'FILL', 'automatic': True,
            'fetchedRanges': [], 'fetchTargetRanges': [[self.T-100*86400, self.T+59]]}
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        self.assertFalse(self.dispatch(worker))
        self.assertFalse(calls)
        self.assertEqual(requests['recovery'][('BTCUSDT', 'metric')]['ranges'], [[self.T, self.T+59]])

    def test_fill_buffer_ranges_are_excluded_but_other_buffers_still_block(self):
        for kind in ('fill', 'refetch', 'import'):
            with self.subTest(kind=kind):
                market, worker, requests, state, calls, logs = self.fixture(
                    [[self.T, self.T+119]], [[self.T, self.T+119]])
                requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'FILL', 'automatic': True,
                    'fetchedRanges': [], 'fetchTargetRanges': [[self.T-100*86400, self.T-1]]}
                state[f'_fetch_metrics_{kind}']['data'] = [
                    (self.T, self.T+59, 1, 2, None, True, market.FORMATTEDDATATYPE_INCOMPLETE)]
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
                self.assertEqual(self.dispatch(worker), kind == 'fill')
                if kind == 'fill':
                    self.assertEqual(calls[0]['functionParams']['fetchTargetRanges'], [[self.T+60, self.T+119]])
                else:
                    self.assertFalse(calls)

    def test_failed_parallel_recovery_preserves_fill_pending_and_retry_delay(self):
        market, worker, requests, state, calls, logs = self.fixture(
            [[self.T, self.T+59]], [[self.T, self.T+59]])
        worker._Worker__updateFetchStatus = lambda **unused: None
        requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'FILL', 'automatic': True,
            'fetchedRanges': [], 'fetchTargetRanges': [[self.T-100*86400, self.T-1]]}
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        self.assertTrue(self.dispatch(worker))
        requests['pending']['metric'].add('BTCUSDT')
        state['metric_firstOpenTS'] = self.T-100*86400
        state['_stream_metrics']['firstOpenTS'] = self.T
        worker._Worker__handleDataFetchFailure(1, 'test failure')
        self.assertIn(91, requests['active']['metric'])
        self.assertEqual(requests['pending']['metric'], {'BTCUSDT'})
        self.assertEqual(requests['recovery'][('BTCUSDT', 'metric')]['ranges'], [[self.T, self.T+59]])
        self.assertGreaterEqual(requests['recovery'][('BTCUSDT', 'metric')]['lanes']['recent']['deadline'], self.T+660)

    def test_manual_or_refetch_request_still_blocks_parallel_recovery(self):
        for kind, automatic in (('FILL', False), ('REFETCH', True), ('REFETCH', False)):
            with self.subTest(kind=kind, automatic=automatic):
                market, worker, requests, state, calls, logs = self.fixture(
                    [[self.T, self.T+59]], [[self.T, self.T+59]])
                requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': kind, 'automatic': automatic,
                    'fetchedRanges': [], 'fetchTargetRanges': [[self.T-100*86400, self.T-1]]}
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
                self.assertFalse(self.dispatch(worker))
                self.assertFalse(calls)

    def test_blocked_metric_rechecks_without_inheriting_attempt_backoff(self):
        from unittest.mock import patch
        market, worker, requests, state, calls, logs = self.fixture(
            [[self.T, self.T+59]], [[self.T, self.T+59]])
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        recovery = requests['recovery'][('BTCUSDT', 'metric')]
        recovery['lanes']['recent']['attempts'] = 6
        recovery['lanes']['recent']['groups'][0]['attempts'] = 6
        requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'REFETCH',
            'fetchedRanges': [], 'fetchTargetRanges': [[self.T, self.T+59]]}
        self.assertFalse(self.dispatch(worker))
        self.assertEqual(recovery['lanes']['recent']['attempts'], 6)
        self.assertLessEqual(recovery['deadline'], self.T+601)
        requests['active']['metric'].clear()
        with patch('live.core.market_data.market.time.time', return_value=self.T+601):
            self.assertTrue(self.dispatch(worker))
        self.assertEqual(len(calls), 1)

    def test_failed_recent_request_keeps_its_backoff_while_new_range_waits_sixty_seconds(self):
        from unittest.mock import patch
        market, worker, requests, state, calls, logs = self.fixture(
            [[self.T, self.T+59]], [[self.T, self.T+59]])
        worker._Worker__updateFetchStatus = lambda **unused: None
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        self.assertTrue(self.dispatch(worker))
        worker._Worker__handleDataFetchFailure(1, 'test failure')
        recovery = requests['recovery'][('BTCUSDT', 'metric')]
        self.assertGreaterEqual(recovery['lanes']['recent']['deadline'], self.T+660)
        failed = dict(recovery['lanes']['recent']['groups'][0])
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[self.T+60, self.T+119]], immediate=True)
        self.assertEqual(recovery['lanes']['recent']['groups'][0], failed)
        with patch('live.core.market_data.market.time.time', return_value=self.T+601):
            self.assertFalse(self.dispatch(worker))
        self.assertEqual(len(calls), 1)


class MetricIndependentRetryTests(unittest.TestCase):
    T = MetricRecentRecoveryTests.T
    setUp = MetricRecentRecoveryTests.setUp

    def fixture(self, ranges=None):
        values = MetricRecentRecoveryTests.fixture(self, ranges, ranges)
        values[1]._Worker__updateFetchStatus = lambda **unused: None
        return values

    def dispatch_at(self, worker, now):
        from unittest.mock import patch
        with patch('live.core.market_data.market.time.time', return_value=now):
            return worker._Worker__dispatchMarketRecoveries()

    def complete_empty(self, worker, requestID):
        worker._Worker__th_saveDataFetchResult({'params': {'requestID': requestID, 'target': 'metric',
            'fetchedRange': None, 'status': 'complete', 'data': []}})

    def test_each_lane_uses_its_own_retry_sequence_and_cap(self):
        for mode, begin, delays in (
                ('recent', self.T, (60, 120, 240, 480, 600, 600, 600)),
                ('historical', self.T-100*86400, (120, 240, 480, 960, 1800, 1800, 1800))):
            with self.subTest(mode=mode):
                market, worker, requests, state, calls, logs = self.fixture([[begin, begin+59]])
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[begin, begin+59]], immediate=True)
                now = self.T+600
                for turn, delay in enumerate(delays, 1):
                    self.assertTrue(self.dispatch_at(worker, now))
                    recovery = requests['recovery'][('BTCUSDT', 'metric')]
                    lane = recovery['lanes'][mode]
                    self.assertEqual(lane['attempts'], min(turn, 6))
                    self.assertEqual(lane['deadline'], now+delay)
                    self.assertEqual(calls[-1]['functionParams'].get('recentRecovery', False), mode == 'recent')
                    self.assertEqual(len(requests['active']['metric']), 1)
                    self.complete_empty(worker, next(iter(requests['active']['metric'])))
                    self.assertFalse(self.dispatch_at(worker, now+delay-1))
                    self.assertEqual(len(calls), turn)
                    now += delay

    def test_new_opposite_lane_starts_without_inheriting_old_attempts_or_deadline(self):
        from copy import deepcopy
        from unittest.mock import patch
        old = self.T-100*86400
        for original, begin, added in (('historical', old, self.T), ('recent', self.T, old)):
            with self.subTest(original=original):
                market, worker, requests, state, calls, logs = self.fixture([[begin, begin+59]])
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[begin, begin+59]], immediate=True)
                now = self.T+600
                for unused in range(4):
                    self.assertTrue(self.dispatch_at(worker, now))
                    self.complete_empty(worker, next(iter(requests['active']['metric'])))
                    lane = requests['recovery'][('BTCUSDT', 'metric')]['lanes'][original]
                    now = lane['deadline']
                recovery = requests['recovery'][('BTCUSDT', 'metric')]
                before = deepcopy(recovery['lanes'][original])
                other = 'recent' if original == 'historical' else 'historical'
                registered = now-1
                with patch('live.core.market_data.market.time.time', return_value=registered):
                    worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[added, added+59]])
                self.assertEqual(recovery['lanes'][original], before)
                self.assertEqual(recovery['lanes'][other]['attempts'], 0)
                self.assertEqual(recovery['lanes'][other]['deadline'], registered+60)

    def test_duplicate_registration_preserves_each_attempt_and_deadline(self):
        from copy import deepcopy
        old = self.T-100*86400
        ranges = [[old, old+59], [self.T, self.T+59]]
        market, worker, requests, state, calls, logs = self.fixture(ranges)
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', ranges, immediate=True)
        self.assertTrue(self.dispatch_at(worker, self.T+600))
        recovery = requests['recovery'][('BTCUSDT', 'metric')]
        before = deepcopy(recovery['lanes'])
        for unused in range(5):
            worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', ranges, immediate=True)
        self.assertEqual(recovery['lanes'], before)
        self.assertFalse(self.dispatch_at(worker, self.T+600))
        self.assertEqual(len(calls), 1)

    def test_pause_and_active_request_poll_without_changing_lane_backoff(self):
        from copy import deepcopy
        for blocked in ('pause', 'refetch'):
            with self.subTest(blocked=blocked):
                market, worker, requests, state, calls, logs = self.fixture([[self.T, self.T+59]])
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
                self.assertTrue(self.dispatch_at(worker, self.T+600))
                recovery = requests['recovery'][('BTCUSDT', 'metric')]
                before = deepcopy(recovery['lanes']['recent'])
                if blocked == 'pause':
                    self.complete_empty(worker, 1)
                    requests['pauseRequested'] = True
                now = before['deadline']
                self.assertFalse(self.dispatch_at(worker, now))
                self.assertEqual(recovery['lanes']['recent'], before)
                self.assertLessEqual(recovery['deadline'], now+1)
                requests['pauseRequested'] = False
                if blocked == 'refetch':
                    self.complete_empty(worker, 1)
                self.assertTrue(self.dispatch_at(worker, now+1))
                self.assertEqual(recovery['lanes']['recent']['attempts'], 2)
                self.assertEqual(recovery['lanes']['recent']['deadline'], now+121)

    def test_recent_lane_restarts_after_repair_while_history_keeps_its_backoff(self):
        from copy import deepcopy
        from unittest.mock import patch
        old = self.T-100*86400
        ranges = [[old, old+59], [self.T, self.T+59]]
        market, worker, requests, state, calls, logs = self.fixture(ranges)
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', ranges, immediate=True)
        self.assertTrue(self.dispatch_at(worker, self.T+600))
        self.complete_empty(worker, 1)
        recovery = requests['recovery'][('BTCUSDT', 'metric')]
        state['metrics_dummyRanges'] = [[old, old+59]]
        self.assertTrue(self.dispatch_at(worker, recovery['deadline']))
        self.complete_empty(worker, next(iter(requests['active']['metric'])))
        self.assertNotIn('recent', recovery['lanes'])
        before = deepcopy(recovery['lanes']['historical'])
        with patch('live.core.market_data.market.time.time', return_value=self.T+610):
            worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[self.T+60, self.T+119]])
        self.assertEqual(recovery['lanes']['historical'], before)
        self.assertEqual(recovery['lanes']['recent']['attempts'], 0)
        self.assertEqual(recovery['lanes']['recent']['deadline'], self.T+670)

    def test_crossing_twenty_eight_day_boundary_splits_ranges_without_overlap(self):
        market, worker, requests, state, calls, logs = self.fixture()
        now = self.T+600
        cutoff = market.auxiliaries.getNextIntervalTickTimestamp(intervalID=market.constants.KLINTERVAL_METRICS,
                    timestamp=now-28*86400, mrktReg=None, nTicks=0)
        crossing = [[cutoff-60, cutoff+59]]
        state['metrics_availableRanges'] = crossing
        state['metrics_dummyRanges'] = crossing
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', crossing, immediate=True)
        recovery = requests['recovery'][('BTCUSDT', 'metric')]
        self.assertEqual(recovery['ranges'], crossing)
        for lane in recovery['lanes'].values():
            self.assertEqual((lane['attempts'], lane['deadline']), (0, now))
        self.assertTrue(self.dispatch_at(worker, now))
        self.assertEqual(calls[0]['functionParams']['fetchTargetRanges'], [[cutoff, cutoff+59]])
        self.assertEqual(recovery['lanes']['recent']['deadline'], now+60)
        self.assertEqual(recovery['lanes']['historical']['deadline'], now)
        self.assertFalse(self.dispatch_at(worker, now))
        self.assertEqual(len(calls), 1, 'An active recent recovery must still block history')
        self.complete_empty(worker, 1)
        self.assertTrue(self.dispatch_at(worker, now+1))
        self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], [[cutoff-60, cutoff-1]])
        self.assertNotIn('recentRecovery', calls[-1]['functionParams'])
        self.assertEqual(recovery['lanes']['recent']['deadline'], now+60)
        self.assertEqual(recovery['lanes']['historical']['deadline'], now+121)

    def test_restarted_recent_lane_keeps_pause_fill_overlap_and_failure_guards(self):
        from unittest.mock import patch
        old = self.T-100*86400
        ranges = [[old, old+59], [self.T, self.T+59]]
        for blocked in ('pause', 'fill_overlap', 'refetch', 'send_failure'):
            with self.subTest(blocked=blocked):
                market, worker, requests, state, calls, logs = self.fixture(ranges)
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', ranges, immediate=True)
                self.assertTrue(self.dispatch_at(worker, self.T+600))
                self.complete_empty(worker, 1)
                state['metrics_dummyRanges'] = [[old, old+59]]
                recovery = requests['recovery'][('BTCUSDT', 'metric')]
                self.assertTrue(self.dispatch_at(worker, recovery['deadline']))
                self.complete_empty(worker, next(iter(requests['active']['metric'])))
                added = [[self.T+60, self.T+119]]
                with patch('live.core.market_data.market.time.time', return_value=self.T+610):
                    worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', added)
                lane = recovery['lanes']['recent']
                self.assertEqual((lane['attempts'], lane['deadline']), (0, self.T+670))
                send = worker._Worker__ipcA.sendFAR
                if blocked == 'pause':
                    requests['pauseRequested'] = True
                elif blocked == 'send_failure':
                    worker._Worker__ipcA.sendFAR = lambda **unused: None
                else:
                    requests['active']['metric'][91] = {'symbol': 'BTCUSDT',
                        'type': 'FILL' if blocked == 'fill_overlap' else 'REFETCH', 'automatic': True,
                        'fetchedRanges': [], 'fetchTargetRanges': added}
                self.assertFalse(self.dispatch_at(worker, self.T+670))
                self.assertNotIn(None, requests['active']['metric'])
                self.assertEqual(lane['attempts'], 1 if blocked == 'send_failure' else 0)
                self.assertEqual(lane['deadline'], self.T+(730 if blocked == 'send_failure' else 670))
                requests['pauseRequested'] = False
                requests['active']['metric'].clear()
                requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'FILL', 'automatic': True,
                    'fetchedRanges': [], 'fetchTargetRanges': [[old, old+59]]}
                worker._Worker__ipcA.sendFAR = send
                if blocked == 'send_failure':
                    self.assertFalse(self.dispatch_at(worker, self.T+729))
                    due = self.T+730
                else:
                    due = self.T+671
                self.assertTrue(self.dispatch_at(worker, due))
                self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], added)
                self.assertIs(calls[-1]['functionParams'].get('recentRecovery'), True)

    def test_failure_extends_only_the_failed_lane_and_keeps_the_other_request(self):
        from copy import deepcopy
        from unittest.mock import patch
        old = self.T-100*86400
        for mode in ('recent', 'historical'):
            with self.subTest(failed=mode):
                market, worker, requests, state, calls, logs = self.fixture([[old, old+59]])
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[old, old+59]], immediate=True)
                self.assertTrue(self.dispatch_at(worker, self.T+600))
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[self.T, self.T+59]])
                self.assertTrue(self.dispatch_at(worker, self.T+660))
                recovery = requests['recovery'][('BTCUSDT', 'metric')]
                other = 'historical' if mode == 'recent' else 'recent'
                failed = next(key for key, request in requests['active']['metric'].items()
                              if request['recoveryMode'] == mode)
                retained = {key: deepcopy(request) for key, request in requests['active']['metric'].items()
                            if key != failed}
                before = deepcopy(recovery['lanes'][other])
                attempts = recovery['lanes'][mode]['attempts']
                requests['pending']['metric'].add('BTCUSDT')
                state['metric_firstOpenTS'] = old
                state['_stream_metrics']['firstOpenTS'] = self.T
                with patch('live.core.market_data.market.time.time', return_value=self.T+670):
                    worker._Worker__handleDataFetchFailure(failed, 'test failure')
                self.assertEqual(requests['active']['metric'], retained)
                self.assertEqual(requests['pending']['metric'], {'BTCUSDT'})
                self.assertEqual(recovery['lanes'][other], before)
                self.assertEqual(recovery['lanes'][mode]['attempts'], attempts)
                self.assertEqual(recovery['lanes'][mode]['deadline'], self.T+670+(60 if mode == 'recent' else 120))

    def test_aged_recent_range_enters_history_without_postponing_existing_history(self):
        from copy import deepcopy
        market, worker, requests, state, calls, logs = self.fixture()
        now = self.T+600
        cutoff = market.auxiliaries.getNextIntervalTickTimestamp(intervalID=market.constants.KLINTERVAL_METRICS,
                    timestamp=now-28*86400, mrktReg=None, nTicks=0)
        ranges = [[cutoff-600, cutoff-541], [cutoff, cutoff+59]]
        state['metrics_availableRanges'] = ranges
        state['metrics_dummyRanges'] = ranges
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', ranges, immediate=True)
        self.assertTrue(self.dispatch_at(worker, now))
        self.complete_empty(worker, 1)
        recovery = requests['recovery'][('BTCUSDT', 'metric')]
        history = deepcopy(recovery['lanes']['historical'])
        self.assertTrue(self.dispatch_at(worker, now+300))
        self.assertNotIn('recent', recovery['lanes'])
        lane = recovery['lanes']['historical']
        self.assertEqual(recovery['ranges'], ranges)
        self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], ranges)
        self.assertEqual(lane['attempts'], history['attempts']+1)
        self.assertEqual(lane['deadline'], now+420)
        self.assertNotIn('recentRecovery', calls[-1]['functionParams'])


class HistoricalMetricParallelTests(unittest.TestCase):
    T = MetricRecentRecoveryTests.T
    setUp = MetricRecentRecoveryTests.setUp

    def prepared(self):
        old = self.T-60*86400
        market, worker, requests, state, calls, logs = MetricRecentRecoveryTests.fixture(
            self, [[old, old+59]], [[old, old+59]])
        worker._Worker__updateFetchStatus = lambda **unused: None
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        self.assertTrue(worker._Worker__dispatchMarketRecoveries())
        self.assertEqual(requests['active']['metric'][1]['recoveryMode'], 'historical')
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[self.T, self.T+59]])
        return market, worker, requests, state, calls

    def dispatch_due(self, worker, requests):
        from unittest.mock import patch
        deadline = requests['recovery'][('BTCUSDT', 'metric')]['deadline']
        with patch('live.core.market_data.market.time.time', return_value=deadline):
            return worker._Worker__dispatchMarketRecoveries()

    def test_due_recent_runs_once_beside_identified_historical_recovery(self):
        from copy import deepcopy
        from unittest.mock import patch
        market, worker, requests, state, calls = self.prepared()
        history = deepcopy(requests['active']['metric'][1])
        deadline = requests['recovery'][('BTCUSDT', 'metric')]['deadline']
        with patch('live.core.market_data.market.time.time', return_value=deadline-1):
            self.assertFalse(worker._Worker__dispatchMarketRecoveries())
        self.assertTrue(self.dispatch_due(worker, requests))
        self.assertEqual(requests['active']['metric'][1], history)
        recent = requests['active']['metric'][2]
        self.assertTrue(recent['parallelHistory'])
        self.assertFalse(recent['parallelFill'])
        self.assertEqual(recent['recoveryMode'], 'recent')
        self.assertNotIn('proofFloorTS', recent)
        self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], [[self.T, self.T+59]])
        self.assertIs(calls[-1]['functionParams']['recentRecovery'], True)
        self.assertFalse(self.dispatch_due(worker, requests))
        self.assertEqual(len(calls), 2)

    def test_manual_aged_recent_mixed_ranges_and_multiple_requests_stay_blocked(self):
        from live.core.market_data import market as module
        cutoff = module.auxiliaries.getNextIntervalTickTimestamp(intervalID=module.constants.KLINTERVAL_METRICS,
                    timestamp=self.T+600-28*86400, mrktReg=None, nTicks=0)
        for invalid in ('manual', 'legacy', 'stale', 'aged_recent', 'mixed', 'boundary', 'empty', 'multiple', 'pause', 'buffer', 'import', 'fill', 'shutdown', 'inactive'):
            with self.subTest(invalid=invalid):
                market, worker, requests, state, calls = self.prepared()
                history = requests['active']['metric'][1]
                if invalid == 'manual':
                    history.pop('recoverySerial')
                elif invalid == 'legacy':
                    history.pop('recoveryMode')
                elif invalid == 'stale':
                    history['recoverySerial'] += 1
                elif invalid == 'aged_recent':
                    history['recoveryMode'] = 'recent'
                elif invalid in ('mixed', 'boundary'):
                    history['fetchTargetRanges'].append([cutoff, cutoff+59 if invalid == 'mixed' else cutoff])
                elif invalid == 'empty':
                    history['fetchTargetRanges'] = []
                elif invalid == 'multiple':
                    requests['active']['metric'][91] = dict(history)
                elif invalid == 'pause':
                    requests['pauseRequested'] = True
                elif invalid == 'shutdown':
                    worker._Worker__shuttingDown = True
                elif invalid == 'inactive':
                    state['collecting'] = (True, False)
                else:
                    kind = invalid if invalid in ('fill', 'import') else 'refetch'
                    state[f'_fetch_metrics_{kind}']['data'] = [(self.T, self.T+59, 1, 2, None, True, market.FORMATTEDDATATYPE_INCOMPLETE)]
                self.assertFalse(self.dispatch_due(worker, requests))
                self.assertEqual(len(calls), 1)

    def test_shared_buffer_accepts_either_response_order_without_fresh_fill_privilege(self):
        for order in ((1, 2), (2, 1)):
            with self.subTest(order=order):
                market, worker, requests, state, calls = self.prepared()
                self.assertTrue(self.dispatch_due(worker, requests))
                for requestID in order:
                    selected = requests['active']['metric'][requestID]['fetchTargetRanges'][0]
                    worker._Worker__th_saveDataFetchResult({'params': {'requestID': requestID, 'target': 'metric',
                        'fetchedRange': selected, 'status': 'complete',
                        'data': [(selected[0], selected[1], 1, 2, 3, True, market.FORMATTEDDATATYPE_FETCHED)]}})
                self.assertEqual(len(state['_fetch_metrics_refetch']['data']), 2)
                self.assertFalse(requests['active']['metric'])
                recovery = requests['recovery'][('BTCUSDT', 'metric')]
                self.assertNotIn('parallelCommitProof', recovery)
                self.assertNotIn('freshAfterTS', recovery)

    def test_either_failure_preserves_other_request_and_shared_pending(self):
        for failed in (1, 2):
            with self.subTest(failed=failed):
                market, worker, requests, state, calls = self.prepared()
                self.assertTrue(self.dispatch_due(worker, requests))
                requests['pending']['metric'].add('BTCUSDT')
                state['metric_firstOpenTS'] = self.T-100*86400
                state['_stream_metrics']['firstOpenTS'] = self.T
                worker._Worker__handleDataFetchFailure(failed, 'test failure')
                self.assertEqual(set(requests['active']['metric']), {3-failed})
                self.assertEqual(requests['pending']['metric'], {'BTCUSDT'})


class FreshMetricSuccessTests(unittest.TestCase):
    T = MetricRecentRecoveryTests.T
    setUp = MetricRecentRecoveryTests.setUp

    def test_repaired_request_restarts_recent_retry_for_missing_minute_added_in_flight(self):
        from unittest.mock import patch
        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                initial = [[self.T, self.T+479]]
                added = [[self.T+480, self.T+539]]
                market, worker, requests, state, calls, logs = MetricRecentRecoveryTests.fixture(
                    self, initial, initial)
                worker._Worker__updateFetchStatus = lambda **unused: None
                if parallel:
                    requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'FILL',
                        'automatic': True, 'fetchedRanges': [],
                        'fetchTargetRanges': [[self.T-100*86400, self.T-1]]}
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', initial, immediate=True)
                recovery = requests['recovery'][('BTCUSDT', 'metric')]
                recovery['lanes']['recent']['attempts'] = 4
                recovery['lanes']['recent']['groups'][0]['attempts'] = 4
                self.assertTrue(worker._Worker__dispatchMarketRecoveries())
                self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], initial)
                lane = recovery['lanes']['recent']['groups'][0]
                self.assertEqual((lane['attempts'], lane['deadline']), (5, self.T+1200))

                # The next missing minute arrives while the fifth request is active.
                state['metrics_availableRanges'] = [[self.T, self.T+539]]
                state['metrics_dummyRanges'] = [[self.T, self.T+539]]
                worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', added)
                new = recovery['lanes']['recent']['groups'][1]
                self.assertEqual((new['attempts'], new['deadline']), (0, self.T+660))
                rows = [(stamp, stamp+59, 1, 2, 3, True, market.FORMATTEDDATATYPE_FETCHED)
                        for stamp in range(self.T, self.T+480, 60)]
                worker._Worker__th_saveDataFetchResult({'params': {'requestID': 1, 'target': 'metric',
                    'fetchedRange': initial[0], 'status': 'complete', 'data': rows}})
                worker._Worker__confirmRecentMetricRecovery('BTCUSDT')
                self.assertEqual((lane['attempts'], lane['deadline']), (5, self.T+1200),
                                 'Buffered rows must not reset retry state before the DB commit')

                # Apply the committed DB ranges, then run the production confirmation hook.
                state['_fetch_metrics_refetch']['data'].clear()
                state['_fetch_metrics_refetch']['availableRanges'] = None
                state['metrics_dummyRanges'] = added
                with patch('live.core.market_data.market.time.time', return_value=self.T+610):
                    worker._Worker__confirmRecentMetricRecovery('BTCUSDT')
                lane = recovery['lanes']['recent']['groups'][0]
                self.assertEqual((lane['attempts'], lane['deadline']), (0, self.T+660))
                self.assertNotIn('nextTS', lane)
                self.assertNotIn('cycleEndTS', lane)
                with patch('live.core.market_data.market.time.time', return_value=self.T+659):
                    self.assertFalse(worker._Worker__dispatchMarketRecoveries())
                with patch('live.core.market_data.market.time.time', return_value=self.T+660):
                    self.assertTrue(worker._Worker__dispatchMarketRecoveries())
                self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], added)
                self.assertIs(calls[-1]['functionParams']['recentRecovery'], True)
                self.assertEqual((lane['attempts'], lane['deadline']), (1, self.T+720))
                if parallel:
                    self.assertIn(91, requests['active']['metric'])
                self.assertTrue(any('modeAttempts=1' in message and f'nextRetry={self.T+720}' in message
                                    for message in logs))

    def test_completed_selection_keeps_backoff_when_dispatch_time_missing_ranges_remain(self):
        worker, requests, state, calls, recovery, original = self.prepared()
        worker._Worker__confirmRecentMetricRecovery('BTCUSDT')
        lane = recovery['lanes']['recent']['groups'][0]
        self.assertEqual((lane['attempts'], lane['deadline'], lane.get('nextTS'), lane.get('cycleEndTS')), original)
        self.assertEqual(state['metrics_dummyRanges'], [[self.T-180, self.T-121]])

    def prepared(self, complete=True, committed=True, newRanges=None):
        market, worker, requests, state, calls, logs = MetricRecentRecoveryTests.fixture(
            self, [[self.T-180, self.T-1]], [[self.T-180, self.T-121], [self.T-60, self.T-1]])
        worker._Worker__updateFetchStatus = lambda **unused: None
        requests['active']['metric'][91] = {'symbol': 'BTCUSDT', 'type': 'FILL', 'automatic': True,
            'fetchedRanges': [], 'fetchTargetRanges': [[self.T-100*86400, self.T-61]]}
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', state['metrics_dummyRanges'], immediate=True)
        recovery = requests['recovery'][('BTCUSDT', 'metric')]
        recovery['lanes']['recent']['attempts'] = 4
        recovery['lanes']['recent']['groups'][0]['attempts'] = 4
        self.assertTrue(worker._Worker__dispatchMarketRecoveries())
        lane = recovery['lanes']['recent']['groups'][0]
        original = (lane['attempts'], lane['deadline'], lane.get('nextTS'), lane.get('cycleEndTS'))
        self.assertEqual(original[:2], (5, self.T+1200))
        row = (self.T-60, self.T-1, 1, 2, 3 if complete else None, True,
               market.FORMATTEDDATATYPE_FETCHED if complete else market.FORMATTEDDATATYPE_INCOMPLETE)
        worker._Worker__th_saveDataFetchResult({'params': {'requestID': 1, 'target': 'metric',
            'fetchedRange': [self.T-60, self.T-1], 'status': 'complete', 'data': [row]}})
        if committed:
            state['_fetch_metrics_refetch']['data'].clear()
            state['_fetch_metrics_refetch']['availableRanges'] = None
            if complete:
                state['metrics_dummyRanges'] = [[self.T-180, self.T-121]]
            worker._Worker__confirmRecentMetricRecovery('BTCUSDT')
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric',
            [[self.T, self.T+59]] if newRanges is None else newRanges)
        return worker, requests, state, calls, recovery, original

    def test_committed_parallel_success_gives_only_new_ranges_a_sixty_second_opportunity(self):
        from unittest.mock import patch
        worker, requests, state, calls, recovery, original = self.prepared()
        with patch('live.core.market_data.market.time.time', return_value=self.T+659):
            self.assertFalse(worker._Worker__dispatchMarketRecoveries())
        with patch('live.core.market_data.market.time.time', return_value=self.T+660):
            self.assertTrue(worker._Worker__dispatchMarketRecoveries())
        self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], [[self.T, self.T+59]])
        self.assertIs(calls[-1]['functionParams']['recentRecovery'], True)
        lane = recovery['lanes']['recent']['groups'][0]
        self.assertEqual((lane['attempts'], lane['deadline'], lane.get('nextTS'), lane.get('cycleEndTS')), original)
        self.assertIn(91, requests['active']['metric'])
        self.assertEqual(len(recovery['lanes']['recent']['groups']), 2)
        self.assertEqual(sum(entry[1] == recovery['serial'] for entry in requests['recoveryQueue']), 1)

    def test_uncommitted_buffer_blocks_new_group_and_partial_commit_keeps_original_wait(self):
        from unittest.mock import patch
        for complete, committed in ((True, False), (False, True)):
            with self.subTest(complete=complete, committed=committed):
                worker, requests, state, calls, recovery, original = self.prepared(complete, committed)
                with patch('live.core.market_data.market.time.time', return_value=self.T+660):
                    self.assertEqual(worker._Worker__dispatchMarketRecoveries(), committed)
                self.assertEqual(len(calls), 2 if committed else 1)
                if committed:
                    self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], [[self.T, self.T+59]])
                self.assertEqual(recovery['lanes']['recent']['groups'][0]['deadline'], original[1])

    def test_pause_preserves_new_group_and_send_failure_delays_only_that_group(self):
        from unittest.mock import patch
        worker, requests, state, calls, recovery, original = self.prepared()
        requests['pauseRequested'] = True
        with patch('live.core.market_data.market.time.time', return_value=self.T+660):
            self.assertFalse(worker._Worker__dispatchMarketRecoveries())
        new = recovery['lanes']['recent']['groups'][1]
        self.assertEqual((new['attempts'], new['deadline']), (0, self.T+660))
        requests['pauseRequested'] = False
        worker._Worker__ipcA.sendFAR = lambda **unused: None
        with patch('live.core.market_data.market.time.time', return_value=self.T+661):
            self.assertFalse(worker._Worker__dispatchMarketRecoveries())
        self.assertEqual((new['attempts'], new['deadline']), (1, self.T+721))
        self.assertEqual(recovery['lanes']['recent']['groups'][0]['deadline'], original[1])
        self.assertEqual(set(requests['active']['metric']), {91})

    def test_duplicate_old_or_fill_overlapping_ranges_do_not_gain_early_dispatch(self):
        from unittest.mock import patch
        for old in (False, True):
            with self.subTest(old=old):
                worker, requests, state, calls, recovery, original = self.prepared(
                    newRanges=[[self.T-180, self.T-121]] if old else None)
                if not old:
                    requests['active']['metric'][91]['fetchTargetRanges'].append([self.T, self.T+59])
                with patch('live.core.market_data.market.time.time', return_value=self.T+660):
                    self.assertFalse(worker._Worker__dispatchMarketRecoveries())
                self.assertEqual(len(calls), 1)
                self.assertEqual(recovery['lanes']['recent']['groups'][0]['deadline'], original[1])

    def test_new_request_failure_preserves_old_backoff_and_further_new_group(self):
        from copy import deepcopy
        from unittest.mock import patch
        worker, requests, state, calls, recovery, original = self.prepared()
        with patch('live.core.market_data.market.time.time', return_value=self.T+660):
            self.assertTrue(worker._Worker__dispatchMarketRecoveries())
            worker._Worker__handleDataFetchFailure(2, 'test failure')
            worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', [[self.T+60, self.T+119]])
        old, failed, added = recovery['lanes']['recent']['groups']
        self.assertEqual(old['deadline'], original[1])
        self.assertEqual((failed['attempts'], failed['deadline']), (1, self.T+720))
        self.assertEqual((added['attempts'], added['deadline']), (0, self.T+720))
        with patch('live.core.market_data.market.time.time', return_value=self.T+720):
            self.assertTrue(worker._Worker__dispatchMarketRecoveries())
        self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], [[self.T, self.T+59]])
        self.assertEqual(len(calls), 3)
        self.assertEqual(set(requests['active']['metric']), {3, 91})
        self.assertEqual(old['deadline'], original[1])
        beforeOld, beforeFailed = deepcopy(old), deepcopy(failed)
        with patch('live.core.market_data.market.time.time', return_value=self.T+720):
            worker._Worker__th_saveDataFetchResult({'params': {'requestID': 3, 'target': 'metric',
                'fetchedRange': None, 'status': 'complete', 'data': []}})
        with patch('live.core.market_data.market.time.time', return_value=self.T+721):
            self.assertTrue(worker._Worker__dispatchMarketRecoveries())
        self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], [[self.T+60, self.T+119]])
        self.assertEqual((added['attempts'], added['deadline']), (1, self.T+781))
        self.assertEqual(old, beforeOld)
        self.assertEqual(failed, beforeFailed)
        self.assertEqual(len(calls), 4)
        self.assertEqual(set(requests['active']['metric']), {4, 91})


class MetricGapRetryGroupTests(unittest.TestCase):
    T = MetricRecentRecoveryTests.T
    setUp = MetricRecentRecoveryTests.setUp
    dispatch_at = MetricIndependentRetryTests.dispatch_at
    complete_empty = MetricIndependentRetryTests.complete_empty

    def prepared(self, completeLast=True):
        from unittest.mock import patch
        # Both permanent holes are still inside the same recent 28-day window.
        old = [[self.T-23*86400, self.T-23*86400+59],
               [self.T-4*86400, self.T-4*86400+59]]
        market, worker, requests, state, calls, logs = MetricRecentRecoveryTests.fixture(self, old, old)
        worker._Worker__updateFetchStatus = lambda **unused: None
        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', old, immediate=True)
        now = self.T+600
        for turn in range(6):
            with patch('live.core.market_data.market.time.time', return_value=now):
                self.assertTrue(worker._Worker__dispatchMarketRecoveries())
                self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], old)
                if turn < 5 or completeLast:
                    self.complete_empty(worker, next(iter(requests['active']['metric'])))
            recovery = requests['recovery'][('BTCUSDT', 'metric')]
            group = recovery['lanes']['recent']['groups'][0]
            if turn < 5:
                now = group['deadline']
        self.assertEqual((group['attempts'], group['deadline']), (6, now+600))
        return market, worker, requests, state, calls, recovery, group, now

    def test_new_gap_and_adjacent_extension_retry_independently_of_saturated_holes(self):
        from copy import deepcopy
        from unittest.mock import patch
        for adjacent in (False, True):
            with self.subTest(adjacent=adjacent):
                market, worker, requests, state, calls, recovery, old, now = self.prepared()
                before = deepcopy(old)
                begin = old['ranges'][-1][1]+1 if adjacent else self.T
                added = [[begin, begin+59]]
                with patch('live.core.market_data.market.time.time', return_value=now+10):
                    worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', added, immediate=True)
                new = recovery['lanes']['recent']['groups'][1]
                self.assertEqual((new['ranges'], new['attempts'], new['deadline']), (added, 0, now+70))
                self.assertEqual(old, before)
                with patch('live.core.market_data.market.time.time', return_value=now+11):
                    for unused in range(3):
                        worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric',
                            old['ranges']+added, immediate=True)
                self.assertEqual(len(recovery['lanes']['recent']['groups']), 2)
                self.assertEqual((new['attempts'], new['deadline']), (0, now+70))
                self.assertFalse(self.dispatch_at(worker, now+69))
                self.assertTrue(self.dispatch_at(worker, now+70))
                self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], added)
                self.assertEqual(old, before)
                with patch('live.core.market_data.market.time.time', return_value=now+70):
                    self.complete_empty(worker, next(iter(requests['active']['metric'])))
                self.assertFalse(self.dispatch_at(worker, now+129))
                self.assertTrue(self.dispatch_at(worker, now+130))
                self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], added)
                self.assertEqual((new['attempts'], new['deadline']), (2, now+250))
                self.assertEqual(old, before)

    def test_gap_registered_during_active_old_request_waits_only_for_that_request(self):
        from copy import deepcopy
        from unittest.mock import patch
        market, worker, requests, state, calls, recovery, old, now = self.prepared(completeLast=False)
        before = deepcopy(old)
        oldRequest = next(iter(requests['active']['metric']))
        added = [[self.T, self.T+59]]
        with patch('live.core.market_data.market.time.time', return_value=now+10):
            worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', added)
            worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', added, immediate=True)
        self.assertFalse(self.dispatch_at(worker, now+70))
        self.assertEqual(len(calls), 6)
        self.assertEqual(old, before)
        with patch('live.core.market_data.market.time.time', return_value=now+75):
            self.complete_empty(worker, oldRequest)
        self.assertTrue(self.dispatch_at(worker, now+76))
        self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], added)
        self.assertEqual(len(recovery['lanes']['recent']['groups']), 2)
        self.assertEqual(old, before)

    def test_partial_response_removes_only_committed_complete_minutes_from_new_group(self):
        from copy import deepcopy
        from unittest.mock import patch
        market, worker, requests, state, calls, recovery, old, now = self.prepared()
        before = deepcopy(old)
        added = [[self.T, self.T+119]]
        with patch('live.core.market_data.market.time.time', return_value=now+10):
            worker._Worker__scheduleMarketRecovery('BTCUSDT', 'metric', added)
        self.assertTrue(self.dispatch_at(worker, now+70))
        new = recovery['lanes']['recent']['groups'][1]
        requestID = next(iter(requests['active']['metric']))
        rows = [(self.T, self.T+59, 1, 2, 3, True, market.FORMATTEDDATATYPE_FETCHED),
                (self.T+60, self.T+119, 1, None, 3, True, market.FORMATTEDDATATYPE_INCOMPLETE)]
        with patch('live.core.market_data.market.time.time', return_value=now+71):
            worker._Worker__th_saveDataFetchResult({'params': {'requestID': requestID, 'target': 'metric',
                'fetchedRange': added[0], 'status': 'complete', 'data': rows}})
            worker._Worker__confirmRecentMetricRecovery('BTCUSDT')
        self.assertEqual(new['ranges'], added, 'Uncommitted complete rows must retain their retry group')
        self.assertEqual(old, before)
        state['_fetch_metrics_refetch']['data'].clear()
        state['_fetch_metrics_refetch']['availableRanges'] = None
        state['metrics_availableRanges'] = old['ranges']+added
        state['metrics_dummyRanges'] = old['ranges']+[[self.T+60, self.T+119]]
        with patch('live.core.market_data.market.time.time', return_value=now+72):
            worker._Worker__confirmRecentMetricRecovery('BTCUSDT')
        self.assertEqual(new['ranges'], [[self.T+60, self.T+119]])
        self.assertEqual((new['attempts'], new['deadline']), (1, now+130))
        self.assertEqual(old, before)
        self.assertFalse(self.dispatch_at(worker, now+129))
        self.assertTrue(self.dispatch_at(worker, now+130))
        self.assertEqual(calls[-1]['functionParams']['fetchTargetRanges'], [[self.T+60, self.T+119]])
        self.assertEqual(old, before)


class MarketWorkerMemoryDiagnosticsTests(unittest.TestCase):
    def fixture(self):
        from live.core.market_data.market import Worker
        from types import SimpleNamespace
        worker = Worker.__new__(Worker)
        requests = {'queuedRows': 11, 'bufferedRows': 22, 'validBufferLength': 20,
                    'pauseRequested': True, 'lastProcessTime_ns': 98_000_000_000,
                    'active': {'metric': {7: object()}}, 'pending': {'metric': {'BTCUSDT'}},
                    'recovery': {('BTCUSDT', 'metric'): object()}, 'recoveryQueue': [object()]}
        worker._Worker__fetchRequests = requests
        worker._Worker__fetchStatus = {'lastFetched': ('BTCUSDT', 'metric', 195)}
        worker._Worker__fetchStatus.update(fetchSpeed_kline=1.25, fetchSpeed_depth=None,
                                          fetchSpeed_aggTrade=2.5, fetchSpeed_metric=3.75)
        worker._Worker__lastFetchDispatchID = 9
        worker._Worker__diagnosticProcess = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1000, vms=2000))
        for suffix in ('', '_priority', '_stream', '_fetch'):
            setattr(worker, '_Worker__taskQueue'+suffix, queue.Queue())
        worker._Worker__taskQueue_fetch.put(object())
        class UnreadableRows:
            def __iter__(self):
                raise AssertionError('Diagnostic must not traverse market rows')
            def values(self):
                raise AssertionError('Diagnostic must not traverse market states')
        worker._Worker__marketData = UnreadableRows()
        logs = []
        worker._Worker__logger = lambda **params: logs.append(params['message'])
        return worker, requests, logs

    def test_periodic_snapshot_is_bounded_and_preserves_fetch_state(self):
        from unittest.mock import patch
        worker, requests, logs = self.fixture()
        with patch('live.core.market_data.market.time.perf_counter', return_value=100), \
             patch('live.core.market_data.market.time.perf_counter_ns', return_value=100_000_000_000), \
             patch('live.core.market_data.market.time.time', return_value=200):
            worker._Worker__pp_memoryDiagnostic()
            worker._Worker__pp_memoryDiagnostic()
        self.assertEqual(len(logs), 1)
        for fragment in ('rssBytes=1000', 'vmsBytes=2000', 'queuedRows=11', 'bufferedRows=22',
                         'pause=True', 'active=(0, 0, 0, 1)', 'pending=(0, 0, 0, 1)',
                         "'fetch': 1", 'lastDispatchID=9', 'fetchAge_s=5', 'saveAge_s=2'):
            self.assertIn(fragment, logs[0])
        self.assertIn('fetchSpeeds=(1.25, None, 2.5, 3.75)', logs[0])
        self.assertEqual(requests['queuedRows'], 11)
        self.assertEqual(requests['bufferedRows'], 22)
        self.assertEqual(worker._Worker__taskQueue_fetch.qsize(), 1)
        with patch('live.core.market_data.market.time.perf_counter', return_value=130):
            worker._Worker__pp_memoryDiagnostic()
        self.assertEqual(len(logs), 2)

    def test_unavailable_os_and_queue_metrics_do_not_interrupt_worker(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        worker, requests, logs = self.fixture()
        def unavailable(**unused):
            raise OSError('Unavailable diagnostic metric')
        worker._Worker__diagnosticProcess = SimpleNamespace(memory_info=unavailable)
        worker._Worker__taskQueue_fetch = SimpleNamespace(qsize=unavailable)
        with patch('live.core.market_data.market.time.perf_counter', return_value=100):
            worker._Worker__pp_memoryDiagnostic()
        self.assertEqual(len(logs), 1)
        self.assertIn('rssBytes=None', logs[0])
        self.assertIn("'fetch': None", logs[0])
        worker._Worker__logger = unavailable
        with patch('live.core.market_data.market.time.perf_counter', return_value=130):
            worker._Worker__pp_memoryDiagnostic()


class ShutdownStorageDiagnosticsTests(unittest.TestCase):
    def fixture(self):
        from live.core.market_data import market
        worker = market.Worker.__new__(market.Worker)
        worker._Worker__shuttingDown = True
        state = {}
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            state[f'_stream_{target}s'] = {f'{target}s': [], 'ranges': []}
            for kind in ('fill', 'refetch', 'import'):
                state[f'_fetch_{target}s_{kind}'] = {'data': [], 'availableRanges': None}
        worker._Worker__marketData = {'BTCUSDT': state}
        logs = []
        worker._Worker__logger = lambda **params: logs.append(params['message'])
        return market, worker, state, logs

    def test_shutdown_reports_fetch_and_stream_separately_with_bounded_samples(self):
        market, worker, state, logs = self.fixture()
        class LargeRows:
            reads = 0
            def __len__(self):
                return 1_000_000
            def __getitem__(self, index):
                self.reads += 1
                if self.reads > 32:
                    raise AssertionError('Unbounded shutdown row scan')
                return (index*60, index*60+59, 1, 2, 3, True, market.FORMATTEDDATATYPE_FETCHED)
        rows = LargeRows()
        state['_fetch_metrics_fill'] = {'data': rows, 'availableRanges': [[0, 59_999_999]]}
        state['_stream_metrics'] = {'metrics': [(60, 119, 1, None, 3, True, market.FORMATTEDDATATYPE_INCOMPLETE)],
                                     'ranges': [[60, 119]]}
        worker._Worker__recordShutdownStorage('fetch', 'called')
        worker._Worker__recordShutdownStorage('fetch', 'busySkip')
        worker._Worker__recordShutdownStorage('stream', 'called')
        worker._Worker__recordShutdownStorage('stream', 'sqlAttempt')
        worker._Worker__recordShutdownStorage('stream', 'committed')
        worker._Worker__logShutdownStorage()
        self.assertEqual(len(logs), 2)
        self.assertIn('kind=fetch', logs[0])
        self.assertIn('remainingRows=1000000', logs[0])
        self.assertIn("'busySkip': 1", logs[0])
        self.assertIn("'sampleRows': 32", logs[0])
        self.assertIn('kind=stream', logs[1])
        self.assertIn("'committed': 1", logs[1])
        self.assertIn('remainingRows=1', logs[1])
        self.assertEqual(rows.reads, 32)

    def test_shutdown_events_are_inert_during_normal_work_and_hide_error_contents(self):
        market, worker, state, logs = self.fixture()
        worker._Worker__shuttingDown = False
        worker._Worker__recordShutdownStorage('fetch', 'called')
        worker._Worker__logShutdownStorage()
        self.assertFalse(hasattr(worker, '_Worker__shutdownStorageDiagnostics'))
        self.assertFalse(logs)
        worker._Worker__shuttingDown = True
        error = ValueError('sensitive SQL payload')
        worker._Worker__recordShutdownStorage('fetch', 'sqlException', error)
        worker._Worker__logShutdownStorage()
        self.assertIn('ValueError', logs[0])
        self.assertNotIn('sensitive SQL payload', ''.join(logs))
        self.assertEqual(len(logs), 2)

    def test_shutdown_diagnostic_failure_does_not_suppress_other_kind(self):
        market, worker, state, logs = self.fixture()
        class UnreadableRows:
            def __len__(self):
                return 1
            def __getitem__(self, index):
                raise ValueError('Diagnostic sampling unavailable')
        state['_fetch_metrics_fill']['data'] = UnreadableRows()
        worker._Worker__logShutdownStorage()
        self.assertEqual(len(logs), 2)
        self.assertIn('diagnosticUnavailable=ValueError', logs[0])
        self.assertIn('kind=stream', logs[1])


class FinalStorageBusyHintTests(unittest.TestCase):
    def fixture(self, final=False, queryError=False, writeError=False):
        from types import SimpleNamespace
        import psycopg2
        market, worker, state, logs = ShutdownStorageDiagnosticsTests.fixture(self)
        state.update(collecting=(True, False), _subscribers=set())
        for target in ('kline', 'depth', 'aggTrade', 'metric'):
            state[f'{target}s_availableRanges'] = None
            state[f'{target}s_dummyRanges'] = None
        state['_stream_metrics'] = {'metrics': [(0, 59, 1, 2, 3, True, market.FORMATTEDDATATYPE_STREAMED)],
                                     'ranges': [[0, 59]]}
        state['_fetch_metrics_fill'] = {'data': [(60, 119, 1, 2, 3, True, market.FORMATTEDDATATYPE_FETCHED)],
                                       'availableRanges': [[60, 119]], 'dummyRanges': None}
        class Connection:
            commits = 0
            rollbacks = 0
            def commit(self):
                self.commits += 1
            def rollback(self):
                self.rollbacks += 1
        class Cursor:
            def execute(self, *unused):
                if queryError:
                    raise psycopg2.DatabaseError('Read failure')
            def fetchone(self):
                return (True,)
            def executemany(self, *unused):
                if writeError:
                    raise psycopg2.DatabaseError('Write failure')
        connection = Connection()
        worker._Worker__pgConn_write = connection
        worker._Worker__pgCursor_write = Cursor()
        worker._Worker__fetchRequests = {'validBufferLength': 1, 'pauseRequested': False, 'lastProcessTime_ns': None}
        worker._Worker__initializeFetchDispatchState()
        worker._Worker__shuttingDown = final
        worker._Worker__finalStorageDrain = final
        worker._Worker__periodicProcess_lastStreamDataSaved_s = 0
        worker._Worker__ipcA = SimpleNamespace(sendPRDEDIT=lambda **unused: None, sendFAR=lambda **unused: None)
        worker._Worker__decompressStorageChunks = lambda *unused: []
        worker._Worker__recompressStorageChunks = lambda *unused: None
        worker._Worker__writeStorageRows = lambda cursor, target, rows, *unused: rows
        worker._Worker__refreshMetricDummyRanges = lambda *unused: None
        worker._Worker__updateFetchStatus = lambda **unused: None
        return worker, state, connection

    def test_normal_collection_keeps_existing_global_io_skip(self):
        worker, state, connection = self.fixture()
        worker._Worker__pp_saveStreamedData()
        worker._Worker__pp_saveFetchedData()
        self.assertEqual(connection.commits, 0)
        self.assertEqual(len(state['_stream_metrics']['metrics']), 1)
        self.assertEqual(len(state['_fetch_metrics_fill']['data']), 1)

    def test_final_drain_commits_both_buffers_despite_other_session_io(self):
        worker, state, connection = self.fixture(final=True)
        worker._Worker__pp_saveStreamedData()
        worker._Worker__pp_saveFetchedData()
        self.assertEqual(connection.commits, 2)
        self.assertFalse(state['_stream_metrics']['metrics'])
        self.assertFalse(state['_fetch_metrics_fill']['data'])

    def test_final_drain_preserves_buffers_on_query_or_write_error(self):
        for queryError in (False, True):
            with self.subTest(queryError=queryError):
                worker, state, connection = self.fixture(final=True, queryError=queryError, writeError=not queryError)
                worker._Worker__pp_saveStreamedData()
                worker._Worker__pp_saveFetchedData()
                self.assertEqual(connection.commits, 0)
                self.assertEqual(len(state['_stream_metrics']['metrics']), 1)
                self.assertEqual(len(state['_fetch_metrics_fill']['data']), 1)
                events = worker._Worker__shutdownStorageDiagnostics
                for kind in ('fetch', 'stream'):
                    self.assertEqual(events[kind].get('busyCheckError' if queryError else 'sqlException'), 1)


class NormalStreamWorkerComparisonTests(unittest.TestCase):
    """Opt-in, offline d05e042/current comparison; never opens a DB or socket.

    ATM_NORMAL_STREAM_BENCH=1 through tests/run_tests.py test_live_history_control.
    The full original market modules run without replacing Worker methods, clocks
    or intervals. Only the external SQL/IPC boundaries record calls in memory.
    The pipeline timing includes FAR callbacks, real queue ingress/egress, stream
    receipt, SQL row preparation, range updates, notifications and commit calls.
    It excludes IPC transport, worker scheduling waits and actual database I/O.
    """

    @unittest.skipUnless(os.environ.get('ATM_NORMAL_STREAM_BENCH') == '1',
                         'Opt-in offline normal stream Worker comparison')
    def test_fifty_symbol_normal_stream_worker_comparison(self):
        import hashlib
        import pickle
        import statistics
        import subprocess
        import types
        from unittest.mock import patch

        root = Path(__file__).resolve().parents[2]
        relative = 'src/live/core/market_data/market.py'
        baseline_revision = subprocess.check_output(
            ['git', 'rev-parse', 'd05e042'], cwd=root, text=True).strip()
        sources = {
            'd05e042': subprocess.check_output(
                ['git', 'show', baseline_revision+':'+relative], cwd=root),
            'current': (root / relative).read_bytes(),
        }
        modules = {}
        for label, source in sources.items():
            module = types.ModuleType('_normal_stream_bench_'+label)
            module.__file__ = str(root / relative)
            exec(compile(source, label+':'+relative, 'exec'), module.__dict__)
            modules[label] = module
        self.assertEqual(modules['d05e042'].FORMATTEDDATATYPE_STREAMED,
                         modules['current'].FORMATTEDDATATYPE_STREAMED)
        targets = ('kline', 'depth', 'aggTrade', 'metric')
        symbols = tuple(f'BENCH{index:02d}USDT' for index in range(50))
        minutes = 180
        # Recent, already-closed continuous minutes avoid compression and repair
        # scenarios. Both revisions receive the exact same immutable row tuples.
        begin = int(time.time())//60*60-(minutes+1)*60
        source = modules['current'].FORMATTEDDATATYPE_STREAMED
        rows = {}
        for index in range(minutes):
            stamp = begin+index*60
            rows[index] = {
                'kline': (stamp, stamp+59, 100., 103., 98., 101., 5, 2., 201., 1., 100., True, source),
                'depth': (stamp, stamp+59, *tuple(float(value) for value in range(1, 13)), True, source),
                'aggTrade': (stamp, stamp+59, 2., 3., 4, 5, 200., 300., True, source),
                'metric': (stamp, stamp+59, 10., 1000., 1.2, True, source),
            }
        tasks = {target: [
            {'type': 'onDataStreamReceival', 'requester': 'BINANCEAPI', 'requestID': None,
             'params': {'symbol': symbol, 'streamType': target, 'streamedData': rows[index][target]}}
            for index in range(minutes) for symbol in symbols] for target in targets}
        mixed = [tasks[target][index*len(symbols)+symbol_index]
                 for index in range(minutes) for symbol_index in range(len(symbols)) for target in targets]

        class RecordingIPC:
            def __init__(self):
                self.calls = []

            def sendFAR(self, **params):
                self.calls.append(('FAR', params))
                return len(self.calls)

            def sendPRDEDIT(self, **params):
                self.calls.append(('PRDEDIT', params))

        class RecordingConnection:
            def __init__(self):
                self.commits = 0
                self.rollbacks = 0

            def commit(self):
                self.commits += 1

            def rollback(self):
                self.rollbacks += 1

        class RecordingCursor:
            def __init__(self):
                self.calls = []
                self.rowcount = 0

            def execute(self, query, params=None):
                if 'pg_stat_activity' not in query and not query.startswith(('SAVEPOINT ', 'RELEASE SAVEPOINT ')):
                    raise AssertionError('Unexpected SQL in normal no-conflict benchmark: '+str(query))
                self.calls.append(('execute', query, params))

            def fetchone(self):
                return (False,)  # External boundary reports an idle database.

            def executemany(self, query, params):
                self.calls.append(('executemany', query, tuple(params)))

        def record_values(cur, sql, argslist, template=None, page_size=100):
            if not sql.lstrip().startswith('INSERT INTO '):
                raise AssertionError('Unexpected bulk query in normal no-conflict benchmark: '+str(sql))
            cur.calls.append(('execute_values', sql, tuple(argslist), template, page_size))
            cur.rowcount = len(argslist)

        def prepare(module):
            worker = module.Worker.__new__(module.Worker)
            worker._Worker__ipcA = RecordingIPC()
            worker._Worker__dmConfig = {f'print_{kind}': False for kind in ('Update', 'Warning', 'Error')}
            worker._Worker__fetchRequests = {
                'active': {target: {} for target in targets},
                'pending': {target: set() for target in targets},
                'validBufferLength': 0, 'pauseRequested': False}
            worker._Worker__initializeFetchDispatchState()
            worker._Worker__pgConn_write = RecordingConnection()
            worker._Worker__pgCursor_write = RecordingCursor()
            # Constructor-equivalent initial state: first normal save is eligible.
            worker._Worker__periodicProcess_lastStreamDataSaved_s = 0
            worker._Worker__marketData = {}
            for symbol in symbols:
                state = {'collecting': (True, True), '_subscribers': {'BENCH_OBSERVER'}}
                for target in targets:
                    state[f'{target}_firstOpenTS'] = begin-60
                    state[f'{target}s_availableRanges'] = [[begin-60, begin-1]]
                    state[f'{target}s_dummyRanges'] = None
                    state[f'_stream_{target}s'] = {
                        target+'s': [], 'ranges': [], 'firstOpenTS': None, 'lastOpenTS': None}
                    for kind in ('fill', 'refetch', 'import'):
                        state[f'_fetch_{target}s_{kind}'] = {
                            'data': [], 'availableRanges': None, 'dummyRanges': None}
                worker._Worker__marketData[symbol] = state
            return worker

        def run(module, scenario):
            worker = prepare(module)
            receive = worker._Worker__th_onDataStreamReceival
            pipeline = scenario == 'pipeline_all_types'
            selected = mixed if pipeline else tasks[scenario.removeprefix('receive_')]
            callbacks = {target: getattr(worker, '_Worker__far_on'+target[0].upper()+target[1:]+'StreamReceival')
                         for target in targets}
            with patch.object(module, 'execute_values', record_values):
                started = time.perf_counter()
                if pipeline:
                    for task in selected:
                        params = task['params']
                        callbacks[params['streamType']]('BINANCEAPI', params['symbol'], params['streamedData'])
                    for unused in selected:
                        receive(worker._Worker__taskQueue_stream.get_nowait())
                    worker._Worker__pp_saveStreamedData()
                else:
                    for task in selected:
                        receive(task)
                elapsed = time.perf_counter()-started
            # Assertions and fingerprints are outside the reported timings.
            selected_targets = targets if pipeline else (scenario.removeprefix('receive_'),)
            for state in worker._Worker__marketData.values():
                for target in selected_targets:
                    stream = state[f'_stream_{target}s']
                    self.assertEqual(stream['firstOpenTS'], begin)
                    self.assertEqual(stream['lastOpenTS'], begin+(minutes-1)*60)
                    self.assertEqual(stream[target+'s'], [] if pipeline else [rows[i][target] for i in range(minutes)])
                    self.assertEqual(stream['ranges'], [] if pipeline else [[begin, begin+minutes*60-1]])
                    self.assertEqual(state[f'{target}s_availableRanges'],
                                     [[begin-60, begin+minutes*60-1]] if pipeline else [[begin-60, begin-1]])
                    self.assertIsNone(state[f'{target}s_dummyRanges'])
            self.assertTrue(worker._Worker__taskQueue_stream.empty())
            self.assertFalse(worker._Worker__fetchRequests.get('recovery'))
            self.assertEqual(worker._Worker__pgConn_write.commits, int(pipeline))
            self.assertEqual(worker._Worker__pgConn_write.rollbacks, int(pipeline))
            self.assertEqual(len(worker._Worker__ipcA.calls), 350 if pipeline else 0)
            if pipeline:
                inserts = [call for call in worker._Worker__pgCursor_write.calls if call[0] == 'execute_values']
                self.assertEqual(len(inserts), len(targets))
                self.assertEqual(sum(len(call[2]) for call in inserts), len(mixed))
                for target, call in zip(targets, inserts):
                    expected = [(rows[index][target][0], symbol, *rows[index][target][:-2], source)
                                for symbol in symbols for index in range(minutes)]
                    self.assertEqual(list(call[2]), expected)
            snapshot = (worker._Worker__marketData, worker._Worker__fetchRequests,
                        worker._Worker__pgCursor_write.calls, worker._Worker__ipcA.calls)
            return elapsed, snapshot

        observations = {}
        for scenario in (*('receive_'+target for target in targets), 'pipeline_all_types'):
            samples = {label: [] for label in modules}
            fingerprint = None
            for repeat in range(11):
                order = ('d05e042', 'current') if repeat % 2 == 0 else ('current', 'd05e042')
                snapshots = {}
                for label in order:
                    elapsed, snapshots[label] = run(modules[label], scenario)
                    if repeat >= 2:
                        samples[label].append(elapsed)
                self.assertEqual(snapshots['d05e042'], snapshots['current'])
                fingerprint = hashlib.sha256(pickle.dumps(snapshots['current'])).hexdigest()
            result = {label: {'raw_seconds': values, 'mean_seconds': statistics.mean(values),
                              'median_seconds': statistics.median(values)} for label, values in samples.items()}
            result['mean_change_percent'] = 100*(result['current']['mean_seconds']/result['d05e042']['mean_seconds']-1)
            result['median_change_percent'] = 100*(result['current']['median_seconds']/result['d05e042']['median_seconds']-1)
            result['equal_output_sha256'] = fingerprint
            observations[scenario] = result
            print('ATM_NORMAL_STREAM_BENCH_CASE '+json.dumps({scenario: result}, sort_keys=True), flush=True)
        print('ATM_NORMAL_STREAM_BENCH_JSON '+json.dumps({
            'baseline_revision': baseline_revision,
            'source_sha256': {label: hashlib.sha256(value).hexdigest() for label, value in sources.items()},
            'symbols': len(symbols), 'minutes_per_symbol': minutes, 'types': targets,
            'rows_per_type': len(tasks['metric']), 'pipeline_rows': len(mixed),
            'warmups_per_revision': 2, 'samples_per_revision': 9, 'alternating_revision_order': True,
            'observations': observations,
            'scope': 'Unmodified original Worker methods; receive per type and synchronous FAR/real queue/receive/save/SQL preparation/range updates/notifications/commit boundary. '
                     'External SQL and IPC calls record in memory; no actual DB I/O, IPC transport, loop scheduling or periodic waits. '
                     'Preparation and output equality checks are outside timing; clocks and stream save interval are unchanged.',
        }, sort_keys=True), flush=True)
