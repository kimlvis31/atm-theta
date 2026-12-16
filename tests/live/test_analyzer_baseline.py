"""Opt-in CurrencyAnalyses I/O and latency checkpoints. See tests/run_tests.py."""
import json
import os
import platform
import statistics
import time
import unittest
from collections import deque
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_analyzer_integration as integration
from paper_models import _defaults
from live.core.market_analysis import currency_analyses as manager
from live.core.market_analysis.analyzer import Analyzer
from live.core.market_analysis.currency_analysis_configurations import CurrencyAnalysisConfigurations


SYMBOL = 'BTCUSDT'
CODE = 'CA0'
START = 1767225600
CLOCK = time.perf_counter_ns
REPEATS = 63


def record(kind, **data):
    print('CHECKPOINT ' + json.dumps({'kind': kind, **data}, sort_keys = True), flush = True)


class Endpoint:
    """Transport boundary only. Dispatch through the registered production handlers."""
    def __init__(self, name, pending):
        self.name = name
        self.pending = pending
        self.handlers = {}
        self.responses = {}
        self.callbacks = {}
        self.serial = 0

    def addFARHandler(self, name, handler, **options):
        self.handlers[name] = handler

    def sendFAR(self, targetProcess, functionID, functionParams, farrHandler):
        requestID = None
        if farrHandler is not None:
            self.serial += 1
            requestID = self.serial
            self.callbacks[requestID] = farrHandler
        self.pending.append((self.name, targetProcess, functionID, functionParams, requestID))
        return requestID

    def cancelFAR(self, requestID):
        return self.callbacks.pop(requestID, None) is not None

    def sendFARR(self, targetProcess, functionResult, requestID, complete = True):
        if requestID in self.responses:
            raise AssertionError('Duplicate final response')
        self.responses[requestID] = functionResult
        return True

    def getPRD(self, processName, prdAddress):
        return {'info_server': {'status': 'TRADING'}}

    def sendPRDEDIT(self, **params):
        pass

    def sendPRDREMOVE(self, **params):
        pass


class AnalyzerBaselineTests(unittest.TestCase):
    def setUp(self):
        self.reference = {}
        if path := os.getenv('ATM_ANALYZER_REFERENCE'):
            with open(path, encoding = 'utf-8-sig') as source:
                for line in source:
                    item = json.loads(line)
                    if item.get('kind') in ('io', 'speed'):
                        self.reference[item['case']] = item

    def check(self, case, inputs, expected, actual):
        record('io', case = case, input = inputs, expected = expected, actual = actual,
               match = expected == actual)
        self.assertEqual(expected, actual, case)
        if self.reference:
            self.assertEqual(self.reference[case]['input'], inputs)
            self.assertEqual(self.reference[case]['actual'], actual)

    def measure(self, case, samples, batch):
        # Retain every measured batch. Compare only equal workloads and units.
        perCall = [ns / batch for ns in samples]
        mean = statistics.mean(perCall)
        median = statistics.median(perCall)
        changes = {}
        if self.reference:
            before = self.reference[case]
            self.assertEqual((batch, len(samples)), (before['batch'], len(before['samples_ns'])))
            changes = {key: (value / before[key] - 1) * 100
                       for key, value in (('mean_ns', mean), ('median_ns', median))}
        record('speed', case = case, batch = batch, samples_ns = samples, mean_ns = mean,
               median_ns = median, change_pct = changes, python = platform.python_version(),
               review = any(change >= 10 for change in changes.values()))

    def prepare(self):
        # Keep JSON formatting, configuration lookups and all business logic intact.
        # No project config or account files are read/written.
        self.enterContext(patch.object(manager, 'open', new = lambda path, mode, **kw:
                                      StringIO('{}' if mode == 'r' else ''), create = True))
        self.enterContext(patch.object(Path, 'mkdir', new = lambda *args, **kw: None))
        self.enterContext(patch.object(Path, 'glob', new = lambda *args, **kw: iter(())))
        self.pending = deque()
        self.tm = Endpoint('TRADEMANAGER', self.pending)
        self.endpoints = {self.tm.name: self.tm}
        names = ['ANALYZER0', 'ANALYZER1']
        for index, name in enumerate(names):
            self.endpoints[name] = Endpoint(name, self.pending)
            Analyzer('', self.endpoints[name], index)
        options = {'print_Update': False, 'print_Warning': False, 'print_Error': False}
        configs = CurrencyAnalysisConfigurations('', self.tm, options)
        self.configuration = {0: _defaults()}
        self.assertTrue(configs._CurrencyAnalysisConfigurations__addConfiguration('CFG', self.configuration, True)['result'])
        self.configs = configs
        currencies = {SYMBOL: {'info_server': {'status': 'TRADING'}}}
        self.ca = manager.CurrencyAnalyses('', self.tm, options, names, currencies, configs)
        self.events = []
        self.pending.clear()

    def drain(self):
        while self.pending:
            sender, target, name, params, rid = self.pending.popleft()
            if target in self.endpoints:
                handler = self.endpoints[target].handlers[name]
                if rid is None:
                    handler(requester = sender, **params)
                else:
                    reply = handler(sender, rid, **params)
                    self.endpoints[sender].callbacks.pop(rid)(target, rid, reply)
            if target != 'GUI':
                self.events.append(name)

    def command(self, name, *args):
        self.tm.handlers[name + 'CurrencyAnalysis']('MAIN', 1, *args)
        self.drain()
        return self.tm.responses.pop(1)['result']

    def add(self, code = CODE):
        return self.command('add', SYMBOL, code, 'CFG')

    def testLocalCheckpoints(self):
        self.prepare()
        self.check('create', [SYMBOL, CODE, 'CFG'],
                   [True, 'ANALYZER0', 'WAITINGSTREAM', ['addCurrencyAnalysis',
                    'registerStreamSubscription', 'registerCurrecnyInfoSubscription']],
                   [self.add(), self.ca.getStatus(CODE)[0]['analyzer'],
                    self.ca.getStatus(CODE)[0]['status'], list(self.events)])
        self.check('duplicate', [SYMBOL, CODE, 'CFG'], [False, 1],
                   [self.add(), len(self.ca.getStatus())])
        self.check('missing', ['unknown'], [None, False, []],
                   [self.ca.getCurrencyAnalysisSymbol('unknown'), self.ca.exists('unknown'),
                    self.ca.getStatus('unknown')])
        notify = self.tm.handlers['onAnalysisGeneration']
        status = self.tm.handlers['onCurrencyAnalysisStatusUpdate']
        generation = self.ca._CurrencyAnalyses__currencyAnalyses[CODE].generationID
        received = []
        def receiver(**params):
            received.append(params['linearizedAnalysis'])

        self.ca.attachAccount(CODE, 'A', receiver)
        self.check('attached_remove', [CODE, 'A'], [False, True],
                   [self.command('remove', CODE), self.ca.isAttached(CODE, 'A')])
        times = [START, START, START - 60, START + 60]
        for ts in times:
            notify('ANALYZER0', CODE, {'OPENTIME': ts}, generationID = generation)
        expected = [{'OPENTIME': START}, {'OPENTIME': START + 60}]
        self.check('delivery', times, [expected, expected],
                   [list(received), list(self.ca.getLinearizedAnalysis(CODE))])
        status('ANALYZER0', CODE, manager.caWorker.STATUS_ANALYZING, generationID = generation)
        self.check('status', [CODE, manager.caWorker.STATUS_ANALYZING], 'ANALYZING',
                   self.ca.getStatus(CODE)[0]['status'])
        self.events.clear()
        self.check('restart', [CODE], [True, 'WAITINGSTREAM', None, [], True],
                   [self.command('restart', CODE), self.ca.getStatus(CODE)[0]['status'],
                    received[-1], list(self.ca.getLinearizedAnalysis(CODE)), self.ca.isAttached(CODE, 'A')])
        self.ca.detachAccount(CODE, 'A')
        self.events.clear()
        self.check('remove', [CODE], [True, False, ['removeCurrencyAnalysis',
                   'unregisterStreamSubscription', 'unregisterCurrecnyInfoSubscription']],
                   [self.command('remove', CODE), self.ca.exists(CODE), list(self.events)])

        # One warm-up batch. Assertions and event cleanup stay outside the timer.
        samples = {key: [] for key in ('create_local', 'restart_local', 'remove_local', 'cycle_local')}
        batch = 100
        for iteration in range(REPEATS + 1):
            totals = dict.fromkeys(samples, 0)
            for _ in range(batch):
                t0 = CLOCK()
                added = self.add()
                t1 = CLOCK()
                restarted = self.command('restart', CODE)
                t2 = CLOCK()
                removed = self.command('remove', CODE)
                t3 = CLOCK()
                self.assertTrue(added and restarted and removed)
                totals['create_local'] += t1 - t0
                totals['restart_local'] += t2 - t1
                totals['remove_local'] += t3 - t2
                totals['cycle_local'] += t3 - t0
                self.ca.getUpdates()
                self.events.clear()
            if iteration:
                for key in samples:
                    samples[key].append(totals[key])
        for key in samples:
            self.measure(key, samples[key], batch)

        self.assertTrue(self.add())
        generation = self.ca._CurrencyAnalyses__currencyAnalyses[CODE].generationID
        self.ca.attachAccount(CODE, 'A', receiver)
        batch = 1000
        for name in ('status_update', 'account_attach_detach', 'result_to_account', 'get_status'):
            samples = []
            for iteration in range(REPEATS + 1):
                first = START + iteration * batch * 60
                rows = [{'OPENTIME': first + i * 60} for i in range(batch)]
                start = CLOCK()
                if name == 'result_to_account':
                    for row in rows:
                        notify('ANALYZER0', CODE, row, generationID = generation)
                elif name == 'status_update':
                    for i in range(batch):
                        status('ANALYZER0', CODE, manager.caWorker.STATUS_ANALYZING, generationID = generation)
                elif name == 'account_attach_detach':
                    for i in range(batch):
                        self.ca.attachAccount(CODE, 'B', receiver)
                        self.ca.detachAccount(CODE, 'B')
                else:
                    for i in range(batch):
                        self.ca.getStatus(CODE)
                elapsed = CLOCK() - start
                if iteration:
                    samples.append(elapsed)
                if name == 'result_to_account':
                    self.assertEqual(received, rows)
                self.drain()
                self.events.clear()
                received.clear()
            self.measure(name, samples, batch)

    def testPlacementCheckpoints(self):
        self.prepare()
        times = {'rebalance_32': [], 'shrink_32': []}
        names = ['ANALYZER0', 'ANALYZER1']
        for iteration in range(REPEATS + 1):
            for i in range(32):
                self.assertTrue(self.add('CA' + str(i)))
            results = []
            start = CLOCK()
            self.ca.rebalanceAnalyzers(results.append)
            self.drain()
            balanced = CLOCK() - start
            self.assertTrue(results[0]['result'])
            count = sum(item['analyzer'] == names[1] for item in self.ca.getStatus())
            start = CLOCK()
            self.ca.resizeAnalyzers(names[:1], results.append)
            self.drain()
            reduced = CLOCK() - start
            self.assertTrue(results[1]['result'])
            observed = [count, len(results[0]['moved']), len(results[1]['moved']),
                        sum(item['analyzer'] == names[0] for item in self.ca.getStatus())]
            if iteration == 0:
                self.check('placement', [32, 2, 1], [16, 16, 16, 32], observed)
            else:
                self.assertEqual(observed, [16, 16, 16, 32])
                times['rebalance_32'].append(balanced)
                times['shrink_32'].append(reduced)
            self.ca.resizeAnalyzers(names, results.append)
            self.drain()
            self.assertTrue(results[-1]['result'])
            for i in range(32):
                self.assertTrue(self.command('remove', 'CA' + str(i)))
            self.ca.getUpdates()
            self.events.clear()
        for key in times:
            self.measure(key, times[key], 1)

    def testDeferredConfiguration(self):
        # Use the real configuration registry, placement state machine and both
        # Analyzers. A configuration removed before replay must not be dispatched.
        self.prepare()
        self.enterContext(patch.object(Path, 'unlink', new = lambda *args, **kw: None))
        self.configs.getUpdates()
        self.assertTrue(self.add('A') and self.add('B'))
        self.assertTrue(self.command('add', SYMBOL, 'C', 'LATE'))
        self.assertEqual(self.ca.getStatus('C')[0]['status'], 'CONFIGNOTFOUND')
        completed = []
        self.ca.rebalanceAnalyzers(completed.append)
        self.assertTrue(self.ca.getAnalyzerMoveStatus()['busy'])
        self.assertTrue(self.configs._CurrencyAnalysisConfigurations__addConfiguration('LATE', self.configuration, True)['result'])
        for update in self.configs.getUpdates():
            self.ca.onNewCurrencyAnalysisConfiguration(update['code'])
        self.assertTrue(self.configs._CurrencyAnalysisConfigurations__removeConfiguration('LATE')['result'])
        error = None
        try:
            self.drain()
        except AttributeError as exception:
            error = str(exception)
        self.assertTrue(completed[0]['result'])
        status = self.ca.getStatus('C')[0]
        actual = [status['status'], status['analyzer'], error]
        expected = ['CONFIGNOTFOUND', None, None]
        record('diagnostic', case = 'remove_configuration_during_move',
               input = ['A', 'B', 'C', 'rebalance', 'add LATE', 'defer', 'remove LATE', 'replay'],
               expected = expected, actual = actual, match = expected == actual)
        self.assertEqual(expected, actual)

    def testQueueLifecycle(self):
        # The existing isolated fixture launches an actual Analyzer. Observe both
        # subscription endpoints on real queues, without connecting to the exchange.
        fixture = integration.AnalyzerIntegrationTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        ca = fixture.analyses
        def request(operation, *args):
            # Match the original manager entry point and await its terminal response.
            fixture.requestID += 1
            handler = getattr(ca, '_CurrencyAnalyses__far_' + operation + 'CurrencyAnalysis')
            handler('MAIN', fixture.requestID, *args)
            deadline = time.monotonic() + 5
            while CODE in ca._CurrencyAnalyses__commands:
                fixture.pump()
                if time.monotonic() >= deadline:
                    self.fail(operation + ' did not complete')
                if CODE in ca._CurrencyAnalyses__commands:
                    time.sleep(0.0005)

        def waitFor(function, count):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                fixture.pump()
                if fixture.subscriptionCount('ANALYZER0', function) == count:
                    return
                time.sleep(0.0005)
            self.fail(function + ' did not arrive')

        samples = []
        for iteration in range(REPEATS + 1):
            start = CLOCK()
            request('add', SYMBOL, CODE, 'CFG')
            waitFor('registerStreamSubscription', 1)
            request('restart', CODE)
            request('remove', CODE)
            waitFor('unregisterStreamSubscription', 1)
            elapsed = CLOCK() - start
            # Keep the caller's read outside the timed manager → Analyzer path.
            replies = []
            for rid in range(fixture.requestID - 2, fixture.requestID + 1):
                sender, kind, body = fixture.queues['MAIN'].get(timeout = 2)
                self.assertEqual((sender, kind, body[1], body[2]),
                                 ('TRADEMANAGER', integration.ipc._MESSAGETYPE_FARR, rid, True))
                replies.append(body[0]['result'])
            observed = [*replies, ca.exists(CODE),
                        fixture.subscriptionCount('ANALYZER0', 'registerStreamSubscription'),
                        fixture.subscriptionCount('ANALYZER0', 'unregisterStreamSubscription')]
            if iteration == 0:
                self.check('queue_subscription', [SYMBOL, CODE, 'CFG'], [True, True, True, False, 1, 1], observed)
            else:
                self.assertEqual(observed, [True, True, True, False, 1, 1])
                samples.append(elapsed)
            fixture.messages.clear()
            ca.getUpdates()
        self.measure('queue_cycle_to_unsubscribe', samples, 1)
