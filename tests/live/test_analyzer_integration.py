"""Opt-in real Analyzer process/queue integration, with no network or persisted files."""
import multiprocessing
import queue
import secrets
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from common.comm import ipc
from common.comm.core_messaging import CoreIPC
from common.program_config import normalizeProgramConfig
from live.core.market_analysis.analyzer_pool import AnalyzerMailbox, AnalyzerPool
from live.core.market_analysis.currency_analyses import CurrencyAnalyses
from live.core.trading.analyzer_control import AnalyzerControl


class AnalyzerIntegrationTests(unittest.TestCase):
    def setUp(self):
        context = multiprocessing.get_context('spawn')
        self.queues = {name: context.Queue() for name in ('TRADEMANAGER', 'BINANCEAPI', 'DATAMANAGER', 'MAIN')}
        self.queues.update({f'ANALYZER{i}': AnalyzerMailbox(context) for i in range(2)})
        socketConfig = normalizeProgramConfig({}, 'live-core', secrets.token_hex(32))['IPC']
        self.pool = AnalyzerPool(self.queues, socketConfig, timeout_s = 60, stopTimeout_s = 2)
        self.rawIPC = ipc.IPCAssistant('TRADEMANAGER', self.queues, programID = 'live-core',
                                     socketConfig = socketConfig, remoteReady = False)
        self.pool.setIPC(CoreIPC(self.rawIPC))
        self.addCleanup(self.close)
        self.pool.start(['ANALYZER0'])
        configs = Mock()
        configs.getConfiguration.side_effect = lambda **kwargs: {}
        self.project = str(Path(__file__).resolve().parents[2])
        self.fileRead = patch.object(CurrencyAnalyses, '_CurrencyAnalyses__readCurrencyAnalysisList')
        self.fileWrite = patch.object(CurrencyAnalyses, '_CurrencyAnalyses__saveCurrencyAnalysisList')
        self.saveCount = patch('live.core.trading.analyzer_control.saveAnalyzerCount')
        for patcher in (self.fileRead, self.fileWrite, self.saveCount):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.analyses = CurrencyAnalyses(self.project, CoreIPC(self.rawIPC),
            {'print_Update': False, 'print_Warning': False, 'print_Error': False}, self.pool.names,
            {'BTCUSDT': {'info_server': {'status': 'TRADING'}}}, configs)
        self.control = AnalyzerControl(self.project, self.pool, self.analyses)
        self.messages = []
        self.requestID = 0

    def close(self):
        self.pool.close()
        self.rawIPC.terminate()
        self.rawIPC.processFARRs()
        for mailbox in self.queues.values():
            mailbox.cancel_join_thread()
            mailbox.close()

    def pump(self):
        self.rawIPC.processFARs()
        self.rawIPC.processFARRs()
        self.control.process()
        for name in ('BINANCEAPI', 'DATAMANAGER'):
            while True:
                try:
                    message = self.queues[name].get_nowait()
                    self.messages.append((name, message))
                    sender, kind, body = message
                    if kind == ipc._MESSAGETYPE_FAR and body[0] == 'cleanupAnalyzerSubscriptions':
                        self.queues[sender].put((name, ipc._MESSAGETYPE_FARR, ({'result': True}, body[2], True)))
                except queue.Empty:
                    break

    def waitFor(self, predicate, message, timeout = 70):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.pump()
            if predicate():
                return
            time.sleep(0.01)
        self.fail(message + ': ' + str(self.control.status()))

    def finishOperation(self, acceptance):
        self.assertTrue(acceptance['result'], acceptance)
        self.waitFor(lambda: not self.control.status()['busy'], 'Analyzer operation did not complete')
        result = self.control.status()['lastResult']
        self.assertTrue(result['result'], result)
        return result

    def subscriptionCount(self, owner, functionID):
        return sum(target == 'BINANCEAPI' and sender == owner and kind == ipc._MESSAGETYPE_FAR and body[0] == functionID
                   for target, (sender, kind, body) in self.messages)

    def command(self, functionID, **params):
        # Exercise both the original request and the final manager reply on the queues.
        self.requestID += 1
        self.queues['TRADEMANAGER'].put(('MAIN', ipc._MESSAGETYPE_FAR, (functionID, params, self.requestID)))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            self.pump()
            try:
                sender, kind, body = self.queues['MAIN'].get(timeout = 0.001)
            except queue.Empty:
                continue
            self.assertEqual((sender, kind, body[1], body[2]),
                             ('TRADEMANAGER', ipc._MESSAGETYPE_FARR, self.requestID, True))
            return body[0]
        self.fail('No final response for ' + functionID)

    def owners(self):
        return {code: ca.allocatedAnalyzer for code, ca in self.analyses._CurrencyAnalyses__currencyAnalyses.items()}

    def testRealGrowthRebalanceShrinkAndSlotReuse(self):
        for code in ('CA1', 'CA2'):
            result = self.command('addCurrencyAnalysis', currencySymbol = 'BTCUSDT', currencyAnalysisCode = code,
                                  currencyAnalysisConfigurationCode = 'CONFIG')
            self.assertTrue(result['result'], result)
        self.waitFor(lambda: self.subscriptionCount('ANALYZER0', 'registerStreamSubscription') == 1,
                     'Initial live analysis subscription was not received')
        self.assertEqual(self.owners(), {'CA1': 0, 'CA2': 0})

        growth = self.finishOperation(self.control.setCount(2))
        self.assertEqual(growth['moved'], [])
        self.assertEqual(self.owners(), {'CA1': 0, 'CA2': 0})
        generation = self.queues['ANALYZER1'].generation.value
        receivers = {code: Mock() for code in ('CA1', 'CA2')}
        buffers = self.analyses._CurrencyAnalyses__linearizedAnalyses
        for code, receiver in receivers.items():
            self.analyses.attachAccount(code, 'account', receiver)
            buffers[code]['data'][1] = {'OPENTIME': 1}
            buffers[code]['timestamps'].append(1)
            buffers[code]['lastReceived'] = 1
        balanced = self.finishOperation(self.control.rebalance())
        self.assertEqual(len(balanced['moved']), 1)
        movedCode = balanced['moved'][0]
        receivers[movedCode].assert_called_once_with(currencyAnalysisCode = movedCode, symbol = 'BTCUSDT', linearizedAnalysis = None)
        self.assertEqual(buffers[movedCode]['data'], {})
        self.assertEqual(list(buffers[movedCode]['timestamps']), [])
        self.assertIsNone(buffers[movedCode]['lastReceived'])
        self.assertTrue(self.analyses.isAttached(movedCode, 'account'))
        retainedCode = next(code for code in receivers if code != movedCode)
        receivers[retainedCode].assert_not_called()
        self.assertEqual(buffers[retainedCode]['lastReceived'], 1)
        self.assertEqual(sorted(self.owners().values()), [0, 1])
        self.waitFor(lambda: self.subscriptionCount('ANALYZER1', 'registerStreamSubscription') == 1,
                     'Destination Analyzer did not subscribe')

        shrink = self.finishOperation(self.control.setCount(1))
        self.assertEqual(len(shrink['moved']), 1)
        self.assertEqual(self.owners(), {'CA1': 0, 'CA2': 0})
        self.assertEqual(self.pool.names, ['ANALYZER0'])
        self.waitFor(lambda: self.subscriptionCount('ANALYZER1', 'unregisterStreamSubscription') == 1,
                     'Retired owner did not release its subscription')
        reset = Mock()
        movedCode = shrink['moved'][0]
        self.analyses.attachAccount(movedCode, 'account', reset)
        restart = self.command('restartCurrencyAnalysis', currencyAnalysisCode = movedCode)
        self.assertTrue(restart['result'], restart)
        reset.assert_called_once_with(currencyAnalysisCode = movedCode, symbol = 'BTCUSDT', linearizedAnalysis = None)

        self.finishOperation(self.control.setCount(2))
        self.assertGreater(self.queues['ANALYZER1'].generation.value, generation)
        self.finishOperation(self.control.rebalance())
        self.assertEqual(sorted(self.owners().values()), [0, 1])
        self.waitFor(lambda: self.subscriptionCount('ANALYZER1', 'registerStreamSubscription') == 2,
                     'Reused Analyzer slot did not subscribe after real move acknowledgment')
        self.assertFalse(self.analyses.getAnalyzerMoveStatus()['busy'])

    def testNormalSameSymbolRemovalThenImmediateShrinkAndReuse(self):
        self.finishOperation(self.control.setCount(2))
        for code in ('CA1', 'CA2', 'CA3', 'CA4'):
            result = self.command('addCurrencyAnalysis', currencySymbol = 'BTCUSDT', currencyAnalysisCode = code,
                                  currencyAnalysisConfigurationCode = 'CONFIG')
            self.assertTrue(result['result'], result)
        self.finishOperation(self.control.rebalance())
        retired = [code for code, owner in self.owners().items() if owner == 1]
        self.assertEqual(len(retired), 2)
        removed = self.command('removeCurrencyAnalysis', currencyAnalysisCode = retired[0])
        self.assertTrue(removed['result'], removed)
        self.finishOperation(self.control.setCount(1))
        self.assertEqual(set(self.owners().values()), {0})
        self.assertTrue(any(target in ('BINANCEAPI', 'DATAMANAGER') and body[0] == 'cleanupAnalyzerSubscriptions'
                            and body[1]['analyzerProcess'] == 'ANALYZER1'
                            for target, (sender, kind, body) in self.messages if kind == ipc._MESSAGETYPE_FAR))
        self.finishOperation(self.control.setCount(2))
        self.finishOperation(self.control.rebalance())
        self.assertEqual(set(self.owners().values()), {0, 1})

    def testUnexpectedIdleOwnerExitPurgesAndRestartsAnalysisOnSurvivor(self):
        self.finishOperation(self.control.setCount(2))
        for code in ('CA1', 'CA2'):
            result = self.command('addCurrencyAnalysis', currencySymbol = 'BTCUSDT', currencyAnalysisCode = code,
                                  currencyAnalysisConfigurationCode = 'CONFIG')
            self.assertTrue(result['result'], result)
        self.finishOperation(self.control.rebalance())
        affected = next(code for code, owner in self.owners().items() if owner == 1)
        receiver = Mock()
        self.analyses.attachAccount(affected, 'account', receiver)
        with patch('live.core.trading.analyzer_control.saveAnalyzerCount') as saving:
            # Stop only the child owned by this isolated test; leave its assignment in place.
            self.pool.children['ANALYZER1']['stop'].set()
            self.waitFor(lambda: self.owners()[affected] is None
                         and 'ANALYZER1' in self.pool.purges
                         and not self.pool.purges['ANALYZER1']['waiting'],
                         'Exited idle owner was not failed and externally purged')
            self.assertEqual(self.pool.names, ['ANALYZER0'])
            self.assertIsNone(self.pool.purges['ANALYZER1']['error'])
            self.assertEqual(self.analyses._CurrencyAnalyses__currencyAnalyses[affected].status, 'ERROR')
            receiver.assert_called_once_with(currencyAnalysisCode = affected, symbol = 'BTCUSDT', linearizedAnalysis = None)
            restart = self.command('restartCurrencyAnalysis', currencyAnalysisCode = affected)
            self.assertTrue(restart['result'], restart)
            self.assertEqual(self.owners()[affected], 0)
            generation = self.analyses._CurrencyAnalyses__currencyAnalyses[affected].generationID
            allocator = self.analyses._CurrencyAnalyses__allocator
            self.assertFalse(allocator.isOwner('ANALYZER1', affected, generation))
            self.assertTrue(allocator.isOwner('ANALYZER0', affected, generation))
            self.assertFalse(self.control.status()['busy'])
            saving.assert_not_called()
