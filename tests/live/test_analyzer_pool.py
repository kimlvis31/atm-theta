"""Pool lifecycle tests use spawned lightweight workers, never exchanges or databases."""
import multiprocessing
import queue
import time
import unittest
from unittest import mock

from live.core.market_analysis.analyzer_pool import AnalyzerMailbox, AnalyzerPool, MAX_ANALYZERS, _REQUEST_STRIDE
from common.comm.ipc import _MESSAGETYPE_FARR


def idleAnalyzer(name, queues, socketConfig, ready, stop, generation):
    ready.set()
    stop.wait()


def failedAnalyzer(name, queues, socketConfig, ready, stop, generation):
    if name == 'ANALYZER1':
        return
    ready.set()
    stop.wait()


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
