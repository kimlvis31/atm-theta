"""Explicit opt-in control of BTCUSDT history on an already running Live Core.

Run only through tests/run_tests.py test_live_history_control with
ATM_BTC_HISTORY=on or ATM_BTC_HISTORY=off. Both modes preserve streaming.
No command is retried, including after an ambiguous delivery outcome.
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
