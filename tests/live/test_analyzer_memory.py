"""Opt-in idle Analyzer memory measurement using the production spawn entry point."""

import multiprocessing
import queue
import secrets
import statistics
import time
import unittest

import psutil


class AnalyzerMemoryTests(unittest.TestCase):
    def waitUntil(self, process, condition, description, timeout_s = 60):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if condition():
                return
            self.assertTrue(process.is_alive(),
                            f'Analyzer exited while waiting for {description}: {process.exitcode}')
            time.sleep(0.01)
        self.fail(f'Timed out waiting for {description}')

    def testAnalyzerMemory(self):
        from common.comm import ipc
        from common.program_config import normalizeProgramConfig
        from live.core.main import managerProcess

        context = multiprocessing.get_context('spawn')
        processNames = ('MAIN', 'DATAMANAGER', 'BINANCEAPI', 'TRADEMANAGER', 'ANALYZER0')
        ipcQueues = {name: context.Queue() for name in processNames}
        socketConfig = normalizeProgramConfig({}, 'live-core', secrets.token_hex(32))['IPC']
        assistant = None
        process = context.Process(target = managerProcess,
                                  args = ('ANALYZER0', ipcQueues, socketConfig, ['ANALYZER0']))
        try:
            assistant = ipc.IPCAssistant('MAIN', ipcQueues, programID = 'live-core',
                                         socketConfig = socketConfig, remoteReady = False)
            process.start()
            self.assertTrue(assistant.sendPRDEDIT('ANALYZER0', '_INITIALIZEMANAGER', True))
            self.waitUntil(process,
                           lambda: assistant.getPRD('ANALYZER0', '_MANAGERINITIALIZED') is True,
                           'manager initialization')
            self.assertTrue(assistant.sendPRDEDIT('ANALYZER0', '_STARTPROCESSLOOP', True))

            def receivedSummary():
                try:
                    sender, messageType, content = ipcQueues['TRADEMANAGER'].get_nowait()
                except queue.Empty:
                    return False
                self.assertEqual(sender, 'ANALYZER0')
                self.assertEqual(messageType, ipc._MESSAGETYPE_PRDEDIT)
                self.assertEqual(content[0], 'ANALYZERSUMMARY')
                self.assertIsInstance(content[1], dict)
                return True

            self.waitUntil(process, receivedSummary, 'Analyzer.start summary')
            time.sleep(2)
            child = psutil.Process(process.pid)
            samples = []
            sampleStart = time.monotonic()
            for index in range(10):
                time.sleep(max(0, sampleStart + index / 3 - time.monotonic()))
                self.assertTrue(process.is_alive(), 'Analyzer exited during memory sampling')
                samples.append(child.memory_full_info())

            print(f'\nIdle Analyzer memory: PID={process.pid}, samples={len(samples)}, '
                  'warmup=2s, sample window=3s', flush = True)
            for field, label in (('rss', 'RSS'), ('uss', 'USS'),
                                 ('private', 'Windows private committed'), ('peak_wset', 'Peak working set')):
                values = [getattr(sample, field) / (1024 ** 2) for sample in samples
                          if hasattr(sample, field)]
                if values:
                    print(f'  {label} MiB: median={statistics.median(values):.2f}, '
                          f'min={min(values):.2f}, max={max(values):.2f}', flush = True)
                else:
                    print(f'  {label}: unavailable on this platform', flush = True)

            assistant.sendFAR('ANALYZER0', 'TERMINATEMANAGER', None)
            process.join(10)
            self.assertFalse(process.is_alive(), 'Analyzer did not stop after termination FAR')
            self.assertEqual(process.exitcode, 0)
        finally:
            if process.pid is not None:
                if process.is_alive():
                    if assistant is not None:
                        assistant.sendFAR('ANALYZER0', 'TERMINATEMANAGER', None)
                    process.join(3)
                if process.is_alive():
                    process.terminate()
                    process.join(5)
                if process.is_alive():
                    process.kill()
                    process.join(5)
                if not process.is_alive():
                    process.close()
            if assistant is not None:
                assistant.terminate()
                assistant.processFARRs()
            for ipcQueue in ipcQueues.values():
                ipcQueue.cancel_join_thread()
                ipcQueue.close()
