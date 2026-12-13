"""Explicit final checkpoint shutdown of the already identified Live Core.

Run only via tests/run_tests.py test_live_multisymbol_end, with ATM_MULTI_END=confirm,
ATM_MULTI_PID (actual Python MAIN PID), ATM_MULTI_CREATED (create_time float epoch),
and ATM_MULTI_SYMBOLS (the fixed 50 comma-separated symbols). No automatic retry,
forced termination, settings changes, collector startup or database access.
"""
import ipaddress
import json
import math
import os
from pathlib import Path
import queue
import time
import unittest


def emit(event, **values):
    print(json.dumps({'event': event, **values}, ensure_ascii=True), flush=True)


class LiveMultisymbolEnd(unittest.TestCase):
    def test_explicit_final_checkpoint_shutdown(self):
        if os.environ.get('ATM_MULTI_END') != 'confirm':
            self.skipTest('ATM_MULTI_END=confirm required')
        assistants = []
        attempted = False
        stage = 'input/configuration validation'
        started = time.monotonic()
        try:
            import psutil
            from common.comm import ipc
            from common.program_config import normalizeProgramConfig

            root = Path(__file__).resolve().parents[2]
            pid = int(os.environ['ATM_MULTI_PID'])
            created = float(os.environ['ATM_MULTI_CREATED'])
            self.assertTrue(pid > 0 and math.isfinite(created) and created > 0,
                            'Explicit PID and creation epoch required')
            symbols = os.environ.get('ATM_MULTI_SYMBOLS', '').split(',')
            self.assertTrue(len(symbols) == 50 and len(set(symbols)) == 50 and all(
                0 < len(symbol) <= 64 and all(character.isprintable() and
                    not character.isspace() and character != ',' for character in symbol)
                for symbol in symbols), 'Exactly 50 explicit symbols required')
            with (root / 'sys/configs/common/system.config').open(encoding='utf-8') as stream:
                shared = json.load(stream)
            config = normalizeProgramConfig(shared, 'live-gui', shared['IPC']['authKey'])['IPC']
            process = psutil.Process(pid)

            def validate_target():
                nonlocal stage
                stage = 'target PID and creation epoch validation'
                self.assertTrue(process.is_running() and abs(process.create_time()-created) <= 0.1,
                                'Target process identity mismatch; no request sent')
                command = process.cmdline()
                stage = 'target Python script path validation'
                self.assertTrue(command and Path(command[0]).stem.lower() in ('python', 'pythonw'),
                                'Target must be a Python MAIN process')
                arguments = command[1:]
                allowed = {'-u', '-B', '-E', '-I', '-s', '-S', '-O', '-OO', '-q'}
                while arguments and arguments[0] in allowed:
                    arguments = arguments[1:]
                self.assertTrue(arguments, 'Target script unavailable')
                script = Path(arguments[0])
                if not script.is_absolute():
                    script = Path(process.cwd()) / script
                self.assertEqual(script.resolve(), (root / 'src/live/core/main.py').resolve(),
                                 'Target is not this repository Live Core MAIN')
                stage = 'target Live Core loopback listener ownership validation'
                self.assertTrue(any(
                    connection.status == psutil.CONN_LISTEN and connection.laddr and
                    connection.laddr.port == config['ports']['live-core'] and
                    connection.laddr.ip == ('127.0.0.1' if config['host'] == 'localhost' else config['host']) and
                    ipaddress.ip_address(connection.laddr.ip).is_loopback
                    for connection in process.net_connections(kind='tcp')),
                    'Target does not own the Live Core listening port')
                stage = 'fixed 50 active collection flags validation'
                with (root / 'sys/configs/live/core/dmConfig_cSymbols.config').open(encoding='utf-8') as stream:
                    settings = json.load(stream)
                self.assertIsInstance(settings, dict)
                self.assertTrue(all(isinstance(value, dict) and all(
                    isinstance(value.get(key, False), bool)
                    for key in ('collectingStream', 'collectingHistorical'))
                    for value in settings.values()), 'Invalid collection flags')
                for key in ('collectingStream', 'collectingHistorical'):
                    self.assertEqual({symbol for symbol, value in settings.items() if value.get(key, False)},
                                     set(symbols), 'Active flags differ from the fixed 50 symbols')

            validate_target()
            stage = 'live-gui IPC listener setup'
            queues = {name: queue.Queue() for name in ('MAIN', 'GUI')}
            main = ipc.IPCAssistant('MAIN', queues, programID='live-gui',
                                    socketConfig=config, remoteReady=False)
            assistants.append(main)
            gui = ipc.IPCAssistant('GUI', queues, programID='live-gui',
                                   socketConfig=config, remoteReady=False)
            assistants.append(gui)
            self.assertTrue(main.startRemote(), 'GUI IPC listener unavailable; no request sent')
            self.assertTrue(gui.startRemote(), 'GUI IPC remote unavailable; no request sent')
            validate_target()
            stage = 'single graceful shutdown request'
            attempted = True
            gui.sendFAR(targetProcess='live-core/MAIN',
                        functionID='TERMINATEPROGRAM', functionParams={},
                        farrHandler=None)
            emit('final_checkpoint_shutdown_request', pid=pid, attempted=True,
                 dispatch_confirmed=False, retry=False,
                 reason='No-handler FAR intentionally has no acknowledgement; observe process exit')
            stage = 'target process exit observation (300 second limit)'
            try:
                exit_code = process.wait(timeout=300)
            except psutil.TimeoutExpired:
                self.fail('Target has not exited within 300 seconds; no retry or forced termination')
            emit('final_checkpoint_shutdown_observed', pid=pid, exited=True,
                 exit_code=exit_code, elapsed_seconds=time.monotonic()-started,
                 limitation='Observed original process exit after one graceful request; '
                            'final database persistence requires separate read-only verification.')
            stage = 'target zero exit code verification'
            self.assertEqual(exit_code, 0, 'Target exited with a nonzero or unavailable exit code')
        except Exception as error:
            emit('final_checkpoint_shutdown_error', error_type=type(error).__name__,
                 stage=stage,
                 request_attempted=attempted, retry=False,
                 reason='Validation, dispatch or exit verification failed; sensitive details omitted')
            self.fail(f'Final checkpoint shutdown failed: {type(error).__name__}; no retry')
        finally:
            for assistant in reversed(assistants):
                assistant.terminate()
