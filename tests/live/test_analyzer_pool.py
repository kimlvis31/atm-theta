"""Pool lifecycle tests use spawned lightweight workers, never exchanges or databases."""
import multiprocessing
import os
import queue
import threading
import time
import unittest
from unittest import mock

from live.core.market_analysis.analyzer_pool import AnalyzerMailbox, AnalyzerPool, MAX_ANALYZERS, _REQUEST_STRIDE
from common.comm.ipc import _MESSAGETYPE_FARR


def idleAnalyzer(name, queues, socketConfig, ready, stop, generation, diagnosticsChannel = None):
    ready.set()
    stop.wait()


def failedAnalyzer(name, queues, socketConfig, ready, stop, generation, diagnosticsChannel = None):
    if name == 'ANALYZER1':
        return
    ready.set()
    stop.wait()


def abandonedMailboxAnalyzer(mailbox, ready):
    mailbox.lock.acquire()
    ready.set()
    os._exit(1)


class CleanupIPC:
    def __init__(self):
        self.requests = []
        self.canceled = []

    def sendFAR(self, **request):
        self.requests.append(request)
        return len(self.requests)

    def cancelFAR(self, requestID):
        self.canceled.append(requestID)

    def acknowledge(self, index, result = True):
        request = self.requests[index]
        request['farrHandler'](request['targetProcess'], index + 1, {'result': result})


class AnalyzerPoolTests(unittest.TestCase):
    def setUp(self):
        self.context = multiprocessing.get_context('spawn')
        self.queues = {f'ANALYZER{index}': AnalyzerMailbox(self.context) for index in range(3)}
        self.pool = AnalyzerPool(self.queues, None, timeout_s = 5, stopTimeout_s = 0.2,
                                 processTarget = idleAnalyzer)

    def tearDown(self):
        self.pool.close()
        for mailbox in self.queues.values():
            mailbox.cancel_join_thread()
            mailbox.close()

    def completeResize(self, count, timeout_s = 10):
        results = []
        self.pool.resize(count, results.append)
        deadline = time.monotonic() + timeout_s
        while not results and time.monotonic() < deadline:
            self.pool.process()
            time.sleep(0.01)
        self.assertTrue(results, 'Resize did not complete within its deadline')
        return results[0]

    def testSpawnShrinkAndReuse(self):
        self.pool.start(['ANALYZER0'])
        self.assertEqual(self.pool.names, ['ANALYZER0'])
        self.assertTrue(self.completeResize(2)['result'])
        firstGeneration = self.queues['ANALYZER1'].generation.value
        self.assertTrue(self.completeResize(1)['result'])
        self.assertFalse(self.queues['ANALYZER1'].active.value)
        self.assertTrue(self.completeResize(2)['result'])
        self.assertGreater(self.queues['ANALYZER1'].generation.value, firstGeneration)
        self.assertEqual(self.pool.actualCount, 2)

    def testFailedIncreaseRollsBackOnlyNewChildren(self):
        self.pool.processTarget = failedAnalyzer
        self.pool.start(['ANALYZER0'])
        result = self.completeResize(2)
        self.assertFalse(result['result'])
        self.assertEqual(result['nAnalyzers'], 1)
        self.assertEqual(self.pool.names, ['ANALYZER0'])
        self.assertFalse(self.queues['ANALYZER1'].active.value)

    def testInactiveAndOldResponsesAreDiscarded(self):
        mailbox = self.queues['ANALYZER0']
        mailbox.put(('DM', 0, 'inactive'))
        oldGeneration = mailbox.activate()
        mailbox.put(('DM', 0, 'old queued message'))
        mailbox.deactivate()
        generation = mailbox.activate()
        mailbox.readerGeneration = generation
        mailbox.put(('DM', _MESSAGETYPE_FARR, ('late fetch', oldGeneration * _REQUEST_STRIDE, True)))
        mailbox.put(('DM', _MESSAGETYPE_FARR, ('current fetch', generation * _REQUEST_STRIDE, True)))
        self.assertEqual(mailbox.get(timeout = 2)[2][0], 'current fetch')
        with self.assertRaises(queue.Empty):
            mailbox.get(timeout = 0.05)

    def testResizeValidationDoesNotSpawn(self):
        for count in (0, 21, True, '2'):
            result = self.completeResize(count)
            self.assertFalse(result['result'])
            self.assertEqual(self.pool.actualCount, 0)

    def testCloseCancelsPartialStartup(self):
        self.pool.resize(2, lambda result: None)
        self.pool.process()
        self.pool.close()
        self.assertEqual(self.pool.actualCount, 0)
        self.assertEqual(self.pool.children, {})

    def testUpperBoundSpawnAndNumericOrder(self):
        for index in range(3, MAX_ANALYZERS):
            self.queues[f'ANALYZER{index}'] = AnalyzerMailbox(self.context)
        self.pool.timeout_s = 60
        self.pool.stopTimeout_s = 3
        self.pool.start(['ANALYZER0'])
        result = self.completeResize(MAX_ANALYZERS, timeout_s = 70)
        self.assertTrue(result['result'], result['message'])
        self.assertEqual(result['nAnalyzers'], MAX_ANALYZERS)
        self.assertEqual(self.pool.names, [f'ANALYZER{index}' for index in range(MAX_ANALYZERS)])
        self.assertTrue(all(child['process'].is_alive() for child in self.pool.children.values()))
        result = self.completeResize(1, timeout_s = 15)
        self.assertTrue(result['result'], result['message'])
        self.assertEqual(result['nAnalyzers'], 1)
        self.assertEqual(self.pool.names, ['ANALYZER0'])
        self.assertTrue(all(not self.queues[f'ANALYZER{index}'].active.value
                            for index in range(1, MAX_ANALYZERS)))

    def testEventCreationFailureDeactivatesSlot(self):
        results = []
        self.pool.resize(1, results.append)
        with mock.patch.object(self.pool.context, 'Event', side_effect = OSError('event creation failed')):
            self.pool.process()
        self.pool.process()
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0]['result'])
        self.assertIn('event creation failed', results[0]['message'])
        self.assertFalse(self.queues['ANALYZER0'].active.value)
        self.assertEqual(self.pool.children, {})

    def testExpiredStartDoesNotCreateChildren(self):
        results = []
        self.pool.resize(2, results.append)
        self.pool.pending['deadline'] = time.monotonic() - 1
        self.pool.process()
        self.pool.process()
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0]['result'])
        self.assertEqual(self.pool.children, {})
        self.assertTrue(all(not mailbox.active.value for mailbox in self.queues.values()))

    def testAbandonedMailboxLockCannotHangRetirement(self):
        mailbox = self.queues['ANALYZER0']
        mailbox.activate()
        ready = self.context.Event()
        process = self.context.Process(target = abandonedMailboxAnalyzer, args = (mailbox, ready))
        process.start()
        try:
            self.assertTrue(ready.wait(5))
            process.join(5)
            self.assertFalse(process.is_alive())
            started = time.monotonic()
            self.assertFalse(mailbox.deactivate())
            self.assertLess(time.monotonic() - started, 1)
            self.assertTrue(mailbox.poisoned.value)
            self.assertFalse(mailbox.active.value)
            with self.assertRaises(RuntimeError):
                mailbox.activate()
        finally:
            if process.is_alive():
                process.kill()
                process.join(5)
            process.close()

    def testProducerDoesNotWaitBehindMailboxReader(self):
        mailbox = self.queues['ANALYZER0']
        mailbox.activate()
        entered, release = threading.Event(), threading.Event()
        def holdLock():
            with mailbox.lock:
                entered.set()
                release.wait(5)
        thread = threading.Thread(target = holdLock)
        thread.start()
        try:
            self.assertTrue(entered.wait(2))
            mailbox.put(('DM', 0, 'payload'))
        finally:
            release.set()
            thread.join(2)
        self.assertEqual(mailbox.get(timeout = 2)[2], 'payload')

    def testBlockedDrainIsBoundedAndPreventsReuse(self):
        mailbox = self.queues['ANALYZER0']
        release = threading.Event()
        def blockedGet():
            release.wait(5)
            raise queue.Empty
        try:
            with mock.patch.object(mailbox.queue, 'get_nowait', side_effect = blockedGet):
                started = time.monotonic()
                self.assertFalse(self.pool._drain('ANALYZER0'))
                self.assertLess(time.monotonic() - started, 1)
                self.assertTrue(mailbox.poisoned.value)
                with self.assertRaises(RuntimeError):
                    mailbox.activate()
        finally:
            release.set()

    def testShrinkRejectsMissingSurvivor(self):
        self.pool.start(['ANALYZER0', 'ANALYZER1'])
        results = []
        self.pool.resize(1, results.append)
        survivor = self.pool.children['ANALYZER0']['process']
        survivor.kill()
        survivor.join(5)
        deadline = time.monotonic() + 5
        while not results and time.monotonic() < deadline:
            self.pool.process()
            time.sleep(0.01)
        self.assertTrue(results)
        self.assertFalse(results[0]['result'])
        self.assertIn('survivor set', results[0]['message'])
        self.assertEqual(results[0]['nAnalyzers'], 0)

    def testShrinkWaitsForBothCleanupAcknowledgements(self):
        self.pool.start(['ANALYZER0', 'ANALYZER1'])
        assistant = CleanupIPC()
        self.pool.setIPC(assistant)
        results = []
        self.pool.resize(1, results.append)
        deadline = time.monotonic() + 5
        while not assistant.requests and time.monotonic() < deadline:
            self.pool.process()
            time.sleep(0.01)
        self.assertEqual(len(assistant.requests), 2)
        self.assertEqual(results, [])
        self.assertNotIn('ANALYZER1', self.pool.children)
        self.assertTrue(all(request['functionParams'] == {'analyzerProcess': 'ANALYZER1'}
                            for request in assistant.requests))
        assistant.acknowledge(0)
        self.pool.process()
        self.assertEqual(results, [])
        assistant.acknowledge(1)
        self.pool.process()
        self.assertTrue(results[0]['result'])
        self.assertTrue(self.completeResize(2)['result'])

    def testCleanupTimeoutCancelsCallbacksAndBlocksReuse(self):
        self.pool.start(['ANALYZER0', 'ANALYZER1'])
        assistant = CleanupIPC()
        self.pool.setIPC(assistant)
        results = []
        self.pool.resize(1, results.append)
        deadline = time.monotonic() + 5
        while not assistant.requests and time.monotonic() < deadline:
            self.pool.process()
            time.sleep(0.01)
        self.assertEqual(len(assistant.requests), 2)
        self.pool.purges['ANALYZER1']['deadline'] = time.monotonic() - 1
        self.pool.process()
        self.assertFalse(results[0]['result'])
        self.assertEqual(set(assistant.canceled), {1, 2})
        self.assertFalse(self.completeResize(2)['result'])
        self.assertEqual(self.pool.names, ['ANALYZER0'])

    def testFailedStartupDoesNotWaitForUnassignedSlotCleanup(self):
        assistant = CleanupIPC()
        self.pool.setIPC(assistant)
        self.pool.processTarget = failedAnalyzer
        self.pool.start(['ANALYZER0'])
        result = self.completeResize(2)
        self.assertFalse(result['result'])
        self.assertEqual(assistant.requests, [])


class SubscriptionCleanupTests(unittest.TestCase):
    def testBinanceRegistrationIsIdempotentAndCleanupRemovesLegacyDuplicates(self):
        from live.core.exchange import binance_api
        manager = object.__new__(binance_api.BinanceAPIManager)
        assistant = mock.Mock()
        manager.ipcA = assistant
        symbolData = {'subscriptions': [], 'fetchPriority': 2}
        for meta in binance_api._BINANCE_TWM_ANNOUNCE_META.values():
            symbolData[meta['container']] = {'lastInterval': None}
        manager._BinanceAPIManager__binance_TWM_StreamingData = {'BTCUSDT': symbolData}
        manager._BinanceAPIManager__binance_fetchRequests_SymbolsByPriority = {0: set(), 1: set(), 2: set()}
        manager._BinanceAPIManager__binance_fetchRequests = {}
        register = manager._BinanceAPIManager__far_registerStreamSubscription
        register('ANALYZER1', 'CA1', 'BTCUSDT')
        register('ANALYZER1', 'CA1', 'BTCUSDT')
        self.assertEqual(len(symbolData['subscriptions']), 1)
        symbolData['subscriptions'].append(dict(symbolData['subscriptions'][0]))
        register('ANALYZER0', 'CA0', 'BTCUSDT')
        result = manager._BinanceAPIManager__far_cleanupAnalyzerSubscriptions('TRADEMANAGER', 'ANALYZER1')
        self.assertTrue(result['result'])
        self.assertEqual([entry['subscriber'] for entry in symbolData['subscriptions']], ['ANALYZER0'])
        self.assertEqual(symbolData['fetchPriority'], 0)
        assistant.sendFAR.assert_not_called()

    def testBinanceCleanupAcceptsActualIPCRequestIDAndKeywordParameters(self):
        from live.core.exchange import binance_api
        for request_id in (77, None):
            with self.subTest(request_id=request_id):
                manager = object.__new__(binance_api.BinanceAPIManager)
                manager.ipcA = mock.Mock()
                symbol_data = {'subscriptions': [], 'fetchPriority': 2}
                for meta in binance_api._BINANCE_TWM_ANNOUNCE_META.values():
                    symbol_data[meta['container']] = {'lastInterval': None}
                manager._BinanceAPIManager__binance_TWM_StreamingData = {'BTCUSDT': symbol_data}
                manager._BinanceAPIManager__binance_fetchRequests_SymbolsByPriority = {0: set(), 1: set(), 2: set()}
                manager._BinanceAPIManager__binance_fetchRequests = {}
                register = manager._BinanceAPIManager__far_registerStreamSubscription
                register('ANALYZER1', 'CA1', 'BTCUSDT')
                register('ANALYZER0', 'CA0', 'BTCUSDT')
                # Match IPC's args/kwargs assembly, with and without a response ID.
                args = ['TRADEMANAGER']
                if request_id is not None:
                    args.append(request_id)
                params = {'analyzerProcess': 'ANALYZER1'}
                result = manager._BinanceAPIManager__far_cleanupAnalyzerSubscriptions(*args, **params)
                self.assertTrue(result['result'])
                self.assertEqual([entry['subscriber'] for entry in symbol_data['subscriptions']], ['ANALYZER0'])
                self.assertEqual(symbol_data['fetchPriority'], 0)
                manager.ipcA.sendFAR.assert_not_called()

    def testDataManagerCleanupAcknowledgesAfterQueuedRegistration(self):
        from live.core.market_data import market
        worker = object.__new__(market.Worker)
        assistant = mock.Mock()
        worker._Worker__ipcA = assistant
        worker._Worker__taskQueue_priority = queue.Queue()
        symbolData = {key: None for key in market._MARKETDATA_ANNOUNCEMENT_KEYS}
        symbolData['_subscribers'] = set()
        worker._Worker__marketData = {'BTCUSDT': symbolData,
                                     'ETHUSDT': {'_subscribers': {'ANALYZER0', 'ANALYZER1'}}}
        worker._Worker__far_registerCurrecnyInfoSubscription('ANALYZER1', 'BTCUSDT')
        worker._Worker__far_cleanupAnalyzerSubscriptions('TRADEMANAGER', 77, 'ANALYZER1')
        assistant.sendFARR.assert_not_called()
        tasks = worker._Worker__taskQueue_priority
        worker._Worker__th_registerCurrencyInfoSubscription(tasks.get_nowait())
        self.assertIn('ANALYZER1', worker._Worker__marketData['BTCUSDT']['_subscribers'])
        worker._Worker__th_cleanupAnalyzerSubscriptions(tasks.get_nowait())
        self.assertEqual(worker._Worker__marketData['BTCUSDT']['_subscribers'], set())
        self.assertEqual(worker._Worker__marketData['ETHUSDT']['_subscribers'], {'ANALYZER0'})
        assistant.sendFARR.assert_called_once_with(targetProcess = 'TRADEMANAGER',
                                                   functionResult = {'result': True},
                                                   requestID = 77, complete = True)
